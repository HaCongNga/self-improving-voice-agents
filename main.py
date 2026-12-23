"""Entry point.

    .venv/bin/python main.py dev        # connect to LiveKit and wait for calls
    .venv/bin/python main.py download-files   # once: fetch VAD / turn-detector weights

The account to call comes from the job metadata ({"account_id": "ACC-1001"}) or DEMO_ACCOUNT.
{"scenario": "prize", "market": "VN"} starts the inbound prize line instead
(collections_agent/prize.py).
A practice call ({"practice": true}, see scripts/browser_token.py --practice) still runs the
rules engine and logs its answer, but calls anyway and keeps flags and contact history in a
throwaway folder, so practising never blocks a real call later.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from livekit import agents
from livekit.agents import AgentServer, AgentSession, JobContext, JobProcess, room_io

from collections_agent import scripts
from collections_agent.accounts import AccountStore, ContactLog
from collections_agent.agent import VerifyAgent, attach_logging, new_call_state
from collections_agent.prize import PrizeAgent, attach_prize_logging, new_prize_state
from collections_agent.providers import build_models, build_turn_handling, build_vad, on_livekit_cloud
from collections_agent.rules import can_call

load_dotenv(".env.local")
log = logging.getLogger("collections-demo")


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = build_vad()


server = AgentServer(setup_fnc=prewarm)


def _noise_cancellation():
    """Background voice cancellation (Krisp): removes noise and other people's voices.
    LiveKit Cloud only. The plugin is imported only there: once loaded, it asks every server
    for a cloud licence and logs errors against a self-hosted one."""
    if not on_livekit_cloud():
        return None
    from livekit.plugins import noise_cancellation

    return noise_cancellation.BVC()


async def prize_entry(ctx: JobContext, meta: dict) -> None:
    """Inbound prize line ({"scenario": "prize", "market": "VN" or "US"}). The caller rings
    in, so no calling-hours rules apply."""
    state = new_prize_state(meta.get("market", "VN"))
    stt, llm, tts = build_models(state.market, stt_hint=f"{state.lottery.company}, {scripts.AGENT_NAME}.")
    session = AgentSession(
        userdata=state,
        stt=stt,
        llm=llm,
        tts=tts,
        vad=ctx.proc.userdata["vad"],
        turn_handling=build_turn_handling(state.market),
    )
    attach_prize_logging(session, state)
    session.on("close", lambda _: ctx.shutdown(reason="call ended"))
    await session.start(
        room=ctx.room,
        agent=PrizeAgent(state),
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(noise_cancellation=_noise_cancellation()),
        ),
    )
    log.info("prize line call %s (%s) started, log: %s", state.call_id, state.market.code, state.log.path)


@server.rtc_session(agent_name="collections-demo")
async def entry(ctx: JobContext) -> None:
    meta = json.loads(ctx.job.metadata or "{}")
    if meta.get("scenario") == "prize":
        await prize_entry(ctx, meta)
        return
    account_id = meta.get("account_id") or os.getenv("DEMO_ACCOUNT", "ACC-1001")
    practice = bool(meta.get("practice"))
    if practice:
        scratch = Path(tempfile.mkdtemp(prefix="practice_call_"))
        state = new_call_state(
            account_id,
            store=AccountStore(state=scratch / "state.json"),
            contacts=ContactLog(path=scratch / "contacts.jsonl"),
        )
    else:
        state = new_call_state(account_id)

    # The dialer asks the rules engine first. The LLM never decides whether a call is allowed.
    decision = can_call(
        state.account,
        state.market,
        datetime.now(timezone.utc),
        state.contacts.history(account_id),
    )
    state.log.event(
        "call_rules", decision=decision.summary(), local_times=decision.local_times, practice=practice
    )
    if not decision.allowed:
        if practice:
            log.warning("practice call: calling anyway (%s)", decision.summary())
        elif os.getenv("DEMO_IGNORE_CALL_RULES") == "1":
            log.warning("DEMO_IGNORE_CALL_RULES=1: calling anyway (%s)", decision.summary())
        else:
            log.warning("call to %s blocked: %s", account_id, decision.summary())
            ctx.shutdown(reason="call blocked by rules engine")
            return
    state.contacts.add(account_id, "attempt")

    stt, llm, tts = build_models(state.market, stt_hint=scripts.stt_hint(state.account, state.market))
    session = AgentSession(
        userdata=state,
        stt=stt,
        llm=llm,
        tts=tts,
        vad=ctx.proc.userdata["vad"],
        turn_handling=build_turn_handling(state.market),
    )
    attach_logging(session, state)
    session.on("close", lambda _: ctx.shutdown(reason="call ended"))

    await session.start(
        room=ctx.room,
        agent=VerifyAgent(state),
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(noise_cancellation=_noise_cancellation()),
        ),
    )
    log.info("call %s to %s started, log: %s", state.call_id, account_id, state.log.path)


if __name__ == "__main__":
    agents.cli.run_app(server)
