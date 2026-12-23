"""Talk to the agent by typing, with no LiveKit account and no audio.

You play the borrower. The same agents, tools and policy layer as main.py answer in text.
Only an LLM is needed: either LiveKit Inference (LIVEKIT_* keys) or any OpenAI-compatible
server (LLM_BASE_URL, LLM_MODEL, LLM_API_KEY).

    .venv/bin/python scripts/text_call.py              # account ACC-1001, US
    .venv/bin/python scripts/text_call.py ACC-2001     # Indonesian account
    .venv/bin/python scripts/text_call.py PRIZE-VN     # inbound prize line (PRIZE-US: English)

Account flags and contact history go to a throwaway folder, so a practice run never blocks
a real call later. The call log is kept in logs/calls/ like a real call.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from livekit.agents import AgentSession, ChatMessage  # noqa: E402

from collections_agent.accounts import AccountStore, ContactLog  # noqa: E402
from collections_agent.agent import VerifyAgent, attach_logging, new_call_state  # noqa: E402
from collections_agent.prize import PrizeAgent, attach_prize_logging, new_prize_state  # noqa: E402
from collections_agent.providers import build_llm  # noqa: E402
from collections_agent.rules import can_call  # noqa: E402

load_dotenv(ROOT / ".env.local")


def show(role: str, text: str) -> None:
    print(f"{role:>6}> {text}", flush=True)


async def main(account_id: str) -> None:
    if account_id.startswith("PRIZE-"):
        state = new_prize_state(account_id.split("-", 1)[1])
        await converse(state, PrizeAgent(state), attach_prize_logging)
        return
    scratch = Path(tempfile.mkdtemp(prefix="text_call_"))
    state = new_call_state(
        account_id,
        store=AccountStore(state=scratch / "state.json"),
        contacts=ContactLog(path=scratch / "contacts.jsonl"),
    )
    decision = can_call(state.account, state.market, datetime.now(timezone.utc), [])
    show("rules", f"{decision.summary()}  (shown only; a text run is not a call)")
    await converse(state, VerifyAgent(state), attach_logging)


async def converse(state, agent, attach) -> None:
    """Greeting first, then one typed (or piped) line per turn until the call ends."""
    seen_policy = 0
    closed = asyncio.Event()
    greeted = asyncio.Event()

    async with AgentSession(llm=build_llm(), userdata=state) as session:
        attach(session, state)

        @session.on("conversation_item_added")
        def _print(ev) -> None:
            item = ev.item
            if isinstance(item, ChatMessage) and item.role == "assistant":
                show("maya", (item.text_content or "").strip())
                greeted.set()

        session.on("close", lambda _: closed.set())
        await session.start(agent)
        try:  # the greeting first, then the caller
            await asyncio.wait_for(greeted.wait(), timeout=10)
        except asyncio.TimeoutError:
            pass

        loop = asyncio.get_running_loop()
        while not closed.is_set():
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:  # end of input
                break
            line = line.strip()
            if not line:
                continue
            if not sys.stdin.isatty():
                show("you", line)  # echo piped input so the transcript reads in order
            await session.run(user_input=line)
            for ev in state.log.of_kind("policy")[seen_policy:]:
                show("policy", f"blocked [{ev['rule']}]: {ev['raw']}")
            seen_policy = len(state.log.of_kind("policy"))
            await asyncio.sleep(0.2)  # let a hang-up land before reading the next line

    show("end", f"disposition={state.disposition or 'hung_up'}  log={state.log.path}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "ACC-1001"))
