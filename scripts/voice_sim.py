"""A whole phone call through the real voice pipeline, with no browser and no call server.

A scripted borrower speaks (audio from the TTS server, paced in real time like a phone line).
The agent hears it through VAD, the turn detector and STT, answers with the LLM, and speaks
through TTS. Nothing is mocked except the phone line itself.

Output: the call as a stereo WAV (left: borrower, right: agent), the call log, and the
voice-to-voice gap for each turn: from the moment the borrower stops talking to the first
sound of the agent's answer. That is the delay a caller actually feels.

    .venv/bin/python scripts/voice_sim.py ACC-2001 selfhost/borrower_id.txt
"""

from __future__ import annotations

import asyncio
import collections
import json
import statistics
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx2 as httpx  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from livekit import rtc  # noqa: E402
from livekit.agents import AgentSession, ChatMessage  # noqa: E402
from livekit.agents.voice import io  # noqa: E402

from collections_agent import scripts  # noqa: E402
from collections_agent.accounts import AccountStore, ContactLog  # noqa: E402
from collections_agent.agent import VerifyAgent, attach_logging, new_call_state  # noqa: E402
from collections_agent.providers import build_models, build_turn_handling, build_vad  # noqa: E402

load_dotenv(ROOT / ".env.local")
RATE = 24000
FRAME = 480  # 20 ms
OUT = ROOT / "selfhost" / "calls"


VOICED_RMS = 300  # int16 RMS of a 20 ms frame, about -40 dBFS: above it counts as speech


class Timeline:
    """Everything said on the call, by whom and when, for the final recording."""

    def __init__(self) -> None:
        self.t0 = time.monotonic()
        self.parts: list[tuple[float, int, np.ndarray]] = []

    def add(self, channel: int, pcm: np.ndarray, at: float) -> None:
        self.parts.append((at - self.t0, channel, pcm))

    def save(self, path: Path) -> None:
        end = max((s + len(p) / RATE for s, _, p in self.parts), default=0)
        out = np.zeros((int(end * RATE) + RATE, 2), np.int16)
        for start, ch, pcm in self.parts:
            i = int(start * RATE)
            out[i : i + len(pcm), ch] = pcm[: len(out) - i]
        with wave.open(str(path), "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(out.tobytes())


class LineIn(io.AudioInput):
    """The borrower's microphone: 20 ms frames in real time, silence between lines."""

    def __init__(self, timeline: Timeline) -> None:
        super().__init__(label="sim-line-in")
        self._q: collections.deque = collections.deque()
        self._next: float | None = None
        self._tl = timeline

    def say(self, pcm: np.ndarray) -> asyncio.Future:
        """Queue a line; the future resolves when its last *voiced* frame is sent. TTS clips end
        with silence, and timing from the end of the clip would flatter the agent."""
        done: asyncio.Future = asyncio.get_running_loop().create_future()
        pcm = np.concatenate([pcm, np.zeros((-len(pcm)) % FRAME, np.int16)])
        n = len(pcm) // FRAME
        rms = [np.sqrt(np.mean(pcm[i * FRAME : (i + 1) * FRAME].astype(np.float32) ** 2)) for i in range(n)]
        last_voiced = max([i for i, r in enumerate(rms) if r > VOICED_RMS], default=n - 1)
        for i in range(n):
            self._q.append((pcm[i * FRAME : (i + 1) * FRAME], pcm if i == 0 else None, done if i == last_voiced else None))
        return done

    async def __anext__(self) -> rtc.AudioFrame:
        now = time.monotonic()
        self._next = (self._next or now) + FRAME / RATE
        if self._next > now:
            await asyncio.sleep(self._next - now)
        chunk = np.zeros(FRAME, np.int16)
        if self._q:
            chunk, whole, done = self._q.popleft()
            if whole is not None:
                self._tl.add(0, whole, time.monotonic())
            if done is not None:
                done.set_result(time.monotonic())
        return rtc.AudioFrame(data=chunk.tobytes(), sample_rate=RATE, num_channels=1, samples_per_channel=FRAME)


class LineOut(io.AudioOutput):
    """The borrower's earpiece: plays the agent's audio in real time, notes when it starts."""

    def __init__(self, timeline: Timeline) -> None:
        super().__init__(label="sim-line-out", capabilities=io.AudioOutputCapabilities(pause=False), sample_rate=RATE)
        self._tl = timeline
        self._pushed = 0.0
        self._start = 0.0
        self._buf: list[np.ndarray] = []
        self._free_at = 0.0  # when the line is quiet again
        self._interrupt = asyncio.Event()
        self.starts: list[float] = []  # first-frame time of each agent segment
        self.voiced: list[float] = []  # first *voiced* frame of each segment (TTS clips open with silence)
        self._voiced_found = False

    async def capture_frame(self, frame: rtc.AudioFrame) -> None:
        await super().capture_frame(frame)
        if not self._pushed:
            self._start = max(time.monotonic(), self._free_at)
            self.starts.append(self._start)
            self._voiced_found = False
            self.on_playback_started(created_at=time.time())
        if not self._voiced_found:
            pcm = np.frombuffer(frame.data, np.int16).astype(np.float32)
            if np.sqrt(np.mean(pcm**2)) > VOICED_RMS:
                self.voiced.append(self._start + self._pushed)
                self._voiced_found = True
        self._pushed += frame.duration
        self._free_at = self._start + self._pushed  # expected end of what is queued so far
        self._buf.append(np.frombuffer(frame.data, np.int16).copy())

    def flush(self) -> None:
        super().flush()
        if not self._pushed:
            return
        self._tl.add(1, np.concatenate(self._buf), self._start)
        start, dur = self._start, self._pushed
        self._free_at = start + dur
        self._pushed, self._buf = 0.0, []
        self._interrupt.clear()
        asyncio.create_task(self._playout(start, dur))

    async def _playout(self, start: float, dur: float) -> None:
        try:
            await asyncio.wait_for(self._interrupt.wait(), timeout=max(0.0, start + dur - time.monotonic()))
            interrupted = True
        except asyncio.TimeoutError:
            interrupted = False
        pos = min(dur, max(0.0, time.monotonic() - start))
        if interrupted:
            self._free_at = time.monotonic()
        self.on_playback_finished(playback_position=pos, interrupted=interrupted)

    def clear_buffer(self) -> None:
        self._interrupt.set()

    def quiet_for(self) -> float:
        if self._pushed:  # a segment is still arriving
            return 0.0
        return time.monotonic() - self._free_at


async def synth(text: str, lang: str) -> np.ndarray:
    base = "http://127.0.0.1:8302/v1"
    body = {"input": text, "response_format": "pcm"}
    body |= {
        "id": {"model": "mms-tts-ind", "voice": "id"},
        "vi": {"model": "mms-tts-vie", "voice": "vi"},
    }.get(lang, {"model": "kokoro", "voice": "am_michael"})
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(f"{base}/audio/speech", json=body)
        r.raise_for_status()
    return np.frombuffer(r.content, np.int16).copy()


async def wait_until_agent_done(out: LineOut, closed: asyncio.Event, quiet: float = 1.5, cap: float = 60) -> None:
    """Wait for the agent to finish its turn: the line quiet for `quiet` seconds."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < cap and not closed.is_set():
        if out.starts and out.quiet_for() >= quiet:
            return
        await asyncio.sleep(0.05)


async def main(account_id: str, lines_file: str) -> None:
    lines = [ln.strip() for ln in Path(lines_file).read_text().splitlines() if ln.strip()]
    scratch = Path(tempfile.mkdtemp(prefix="voice_sim_"))
    state = new_call_state(
        account_id,
        store=AccountStore(state=scratch / "state.json"),
        contacts=ContactLog(path=scratch / "contacts.jsonl"),
    )
    lang = scripts.lang_of(state.market)
    stt, llm, tts = build_models(state.market, stt_hint=scripts.stt_hint(state.account, state.market))
    tl = Timeline()
    line_in, line_out = LineIn(tl), LineOut(tl)
    session = AgentSession(
        userdata=state, stt=stt, llm=llm, tts=tts, vad=build_vad(),
        turn_handling=build_turn_handling(state.market),
    )
    session.input.audio = line_in
    session.output.audio = line_out
    attach_logging(session, state)
    closed = asyncio.Event()
    session.on("close", lambda _: closed.set())

    @session.on("conversation_item_added")
    def _show(ev) -> None:
        item = ev.item
        if isinstance(item, ChatMessage) and item.role in ("user", "assistant"):
            who = "heard" if item.role == "user" else "maya"
            print(f"{time.monotonic() - tl.t0:6.1f}s {who:>5}> {(item.text_content or '').strip()}", flush=True)

    await session.start(agent=VerifyAgent(state), record=False)
    await wait_until_agent_done(line_out, closed)

    gaps: list[tuple[str, float | None]] = []
    for text in lines:
        if closed.is_set():
            break
        pcm = await synth(text, lang)
        print(f"{time.monotonic() - tl.t0:6.1f}s   you> {text}", flush=True)
        stopped_at = await line_in.say(pcm)
        first = None
        t0 = time.monotonic()
        while time.monotonic() - t0 < 30 and not closed.is_set():
            after = [s for s in line_out.voiced if s > stopped_at]
            if after:
                first = after[0]
                break
            await asyncio.sleep(0.02)
        gaps.append((text, None if first is None else first - stopped_at))
        await wait_until_agent_done(line_out, closed)

    await asyncio.sleep(1.0)
    if not closed.is_set():
        await session.aclose()

    OUT.mkdir(parents=True, exist_ok=True)
    wav = OUT / f"{state.call_id}_{account_id}.wav"
    tl.save(wav)
    print("\nvoice-to-voice gap (borrower's last speech -> agent's first speech, silence excluded):")
    for text, g in gaps:
        print(f"  {'no reply' if g is None else f'{g * 1000:6.0f} ms'}  {text[:60]}")
    real = [g for _, g in gaps if g is not None]
    if real:
        print(f"  median {statistics.median(real) * 1000:.0f} ms, max {max(real) * 1000:.0f} ms over {len(real)} turns")
    lat = state.log.latency_summary()
    rt = state.log.of_kind("reply_timing")

    def med(key: str) -> str:
        vals = [r[key] for r in rt if key in r]
        return f"{statistics.median(vals):.0f} ms" if vals else "-"

    def p50(key: str) -> str:
        return f"{lat[key]['p50_ms']} ms" if key in lat else "-"

    print("where the time goes (medians):")
    print(f"  end of speech -> turn committed   {p50('end_of_turn_delay')}  (of which STT {p50('transcription_delay')})")
    print(f"  LLM call -> first token           {med('first_token_ms')}")
    print(f"  LLM call -> first sentence passed {med('first_sentence_ms')}  (guardrail waits for a whole sentence)")
    print(f"  TTS -> first audio                {p50('tts_node_ttfb')}")
    print(f"  LiveKit end-to-end                {p50('e2e_latency')}")
    call_s = time.monotonic() - tl.t0
    usage = {"call_seconds": round(call_s, 1), "models": []}
    for u in session.usage.model_usage:
        d = u.model_dump() if hasattr(u, "model_dump") else dict(vars(u))
        usage["models"].append({k: v for k, v in d.items() if v})
    (OUT / f"{state.call_id}_{account_id}_usage.json").write_text(json.dumps(usage, indent=1))
    print(f"usage over {call_s:.0f} s of call (what vendors bill on):")
    for m in usage["models"]:
        print("  ", m)
    print(f"recording: {wav}\ncall log:  {state.log.path}\ndisposition: {state.disposition}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2]))
