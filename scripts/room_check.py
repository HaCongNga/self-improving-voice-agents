"""Check the live path end to end: join a LiveKit room as the borrower, the way a browser does.

Speaks a few borrower lines (TTS audio) over WebRTC, records the agent's audio, and reports
what the agent said (transcribed by the STT server) and the voice-to-voice gap per turn.
Needs the LiveKit server, the agent worker (main.py dev) and the speech servers running.

    .venv/bin/python scripts/room_check.py ACC-1001
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import time
import uuid
import wave
from datetime import timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx2 as httpx  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from livekit import api, rtc  # noqa: E402

load_dotenv(ROOT / ".env.local")
RATE, FRAME = 24000, 480
SPEECH = "http://127.0.0.1:8302/v1"
STT = "http://127.0.0.1:8301/v1"
LINES = {
    "ACC-1001": ["Yes, this is Jordan.", "My name is Jordan Lee, and my date of birth is March 14, 1988.",
                 "What are my options?"],
    "ACC-2001": ["Ya, saya sendiri.", "Nama saya Dewi Lestari, tanggal lahir dua puluh satu Juli seribu sembilan ratus sembilan puluh dua.",
                 "Apa saja pilihan pembayarannya?"],
}


def token(room: str, account_id: str) -> str:
    return (
        api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
        .with_identity("borrower-check")
        .with_ttl(timedelta(minutes=10))
        .with_grants(api.VideoGrants(room_join=True, room=room))
        .with_room_config(api.RoomConfiguration(agents=[api.RoomAgentDispatch(
            agent_name="collections-demo",
            metadata=json.dumps({"account_id": account_id, "practice": True}))]))
        .to_jwt()
    )


async def tts(text: str, indonesian: bool) -> np.ndarray:
    body = {"input": text, "response_format": "pcm"}
    body |= {"model": "mms-tts-ind", "voice": "id"} if indonesian else {"model": "kokoro", "voice": "am_michael"}
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(f"{SPEECH}/audio/speech", json=body)
    return np.frombuffer(r.content, np.int16).copy()


async def transcribe(pcm: np.ndarray, lang: str) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE), w.writeframes(pcm.tobytes())
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(f"{STT}/audio/transcriptions", files={"file": ("a.wav", buf.getvalue(), "audio/wav")},
                         data={"model": "whisper-large-v3", "language": lang})
    return r.json()["text"]


class AgentEar:
    """Collects the agent's audio and notes when it is speaking (energy above a floor)."""

    def __init__(self) -> None:
        self.frames: list[tuple[float, np.ndarray]] = []
        self.last_loud = 0.0
        self.first_loud_after: float | None = None
        self.mark = 0.0

    def push(self, pcm: np.ndarray) -> None:
        now = time.monotonic()
        self.frames.append((now, pcm))
        if np.sqrt(np.mean(pcm.astype(np.float32) ** 2)) > 300:
            self.last_loud = now
            if self.first_loud_after is None and now > self.mark:
                self.first_loud_after = now

    def expect_reply_after(self, t: float) -> None:
        self.mark, self.first_loud_after = t, None

    def audio_since(self, t: float) -> np.ndarray:
        parts = [p for ts, p in self.frames if ts >= t]
        return np.concatenate(parts) if parts else np.zeros(0, np.int16)

    async def wait_quiet(self, quiet: float = 1.5, cap: float = 60) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < cap:
            if self.last_loud and time.monotonic() - self.last_loud > quiet:
                return
            await asyncio.sleep(0.05)


async def main(account_id: str) -> None:
    indonesian = account_id.startswith("ACC-2")
    lang = "id" if indonesian else "en"
    room_name = f"check-{uuid.uuid4().hex[:6]}"
    room = rtc.Room()
    ear = AgentEar()

    @room.on("track_subscribed")
    def _on_track(track: rtc.Track, pub, participant) -> None:
        if track.kind == rtc.TrackKind.KIND_AUDIO:
            async def read() -> None:
                async for ev in rtc.AudioStream(track, sample_rate=RATE, num_channels=1):
                    ear.push(np.frombuffer(ev.frame.data, np.int16).copy())
            asyncio.ensure_future(read())

    t_join = time.monotonic()
    await room.connect(os.environ["LIVEKIT_URL"], token(room_name, account_id))
    source = rtc.AudioSource(RATE, 1)
    await room.local_participant.publish_track(
        rtc.LocalAudioTrack.create_audio_track("mic", source),
        rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
    print(f"joined {room_name}; waiting for the agent's greeting")

    async def send_silence(seconds: float) -> None:
        for _ in range(int(seconds * RATE / FRAME)):
            await source.capture_frame(rtc.AudioFrame(np.zeros(FRAME, np.int16).tobytes(), RATE, 1, FRAME))

    # keep the mic open with silence while the agent greets
    t0 = time.monotonic()
    while not ear.last_loud and time.monotonic() - t0 < 30:
        await send_silence(0.2)
    print(f"agent first sound {ear.frames and (ear.last_loud - t_join):.1f} s after joining")
    while time.monotonic() - ear.last_loud < 1.5:
        await send_silence(0.1)
    greeting = await transcribe(ear.audio_since(t_join), lang)
    print(f"  maya> {greeting}")

    for line in LINES[account_id]:
        pcm = await tts(line, indonesian)
        pcm = np.concatenate([pcm, np.zeros((-len(pcm)) % FRAME, np.int16)])
        print(f"   you> {line}")
        for i in range(0, len(pcm), FRAME):
            await source.capture_frame(rtc.AudioFrame(pcm[i:i + FRAME].tobytes(), RATE, 1, FRAME))
        await source.wait_for_playout()
        # time from the last voiced frame, not the end of the clip (TTS clips end in silence)
        loud = [i for i in range(0, len(pcm), FRAME)
                if np.sqrt(np.mean(pcm[i:i + FRAME].astype(np.float32) ** 2)) > 300]
        stopped = time.monotonic() - (len(pcm) - (loud[-1] + FRAME if loud else len(pcm))) / RATE
        ear.expect_reply_after(stopped)
        while ear.first_loud_after is None and time.monotonic() - stopped < 30:
            await send_silence(0.05)
        gap = None if ear.first_loud_after is None else ear.first_loud_after - stopped
        while time.monotonic() - ear.last_loud < 1.5:
            await send_silence(0.1)
        said = await transcribe(ear.audio_since(stopped), lang)
        print(f"  maya> {said}   [gap {'none' if gap is None else f'{gap * 1000:.0f} ms'}]")

    await room.disconnect()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "ACC-1001"))
