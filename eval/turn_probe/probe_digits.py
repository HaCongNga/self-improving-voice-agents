"""Does the local turn model (LiveKit turn-detector-v1-mini) think a caller is done when they
pause in the middle of reading out a phone number?

The model hears only the last 2 s of the caller's audio (no words). Kokoro voices stand in for
callers, so this is a rough check, not real callers. For each pause point we print
P(turn ended). At or above the English threshold the turn is committed about 1 s after the
caller stops (0.3 s VAD silence + 0.7 s min delay); below it Maya waits up to 3 s.
"""
import sys

import numpy as np
import requests
from livekit.local_inference import EOT, EOT_MAX_SAMPLES, EOT_THRESHOLDS

KOKORO = "http://127.0.0.1:8302/v1/audio/speech"
THR = EOT_THRESHOLDS["en"]


def tts(text: str, voice: str) -> np.ndarray:
    r = requests.post(KOKORO, json={"model": "kokoro", "voice": voice, "input": text,
                                    "response_format": "pcm"}, timeout=60)
    r.raise_for_status()
    x = np.frombuffer(r.content, dtype=np.int16).astype(np.float32)  # 24 kHz
    t_new = np.arange(0, len(x) * 2 // 3) * 1.5
    return np.interp(t_new, np.arange(len(x)), x).astype(np.int16)  # 16 kHz


def trim(x: np.ndarray, lvl: int = 300) -> np.ndarray:
    idx = np.nonzero(np.abs(x) > lvl)[0]
    return x[idx[0]: idx[-1] + 1] if len(idx) else x


def score(eot: EOT, turn: np.ndarray) -> float:
    return eot.predict(turn[-EOT_MAX_SAMPLES:], turn_samples=len(turn))


CASES = {
    # each piece said on its own, then a pause: the caller reads digits one group at a time
    "groups, said separately": ["My number is", "oh nine one two", "three four five", "six seven eight"],
    "digits one by one": ["My number is", "oh", "nine", "one", "two", "three"],
    # the whole number in one breath; we cut it where the commas are
    "groups in one sentence": None,
}
CONTROLS = {
    "finished sentence": "I can pay the full amount on Friday.",
    "finished question": "Can you send me the payment link?",
    "trailing off": "I was going to say that, um, and",
}

voices = sys.argv[1:] or ["am_michael", "af_sarah"]
eot = EOT()
print(f"English threshold {THR:.3f}  (>= means 'done', commit after ~1 s of silence)\n")
for v in voices:
    print(f"=== voice {v}")
    for name, text in CONTROLS.items():
        p = score(eot, trim(tts(text, v)))
        print(f"  control  {name:<22} p={p:.3f} {'DONE' if p >= THR else 'wait'}")
    for name, pieces in CASES.items():
        if pieces is None:
            continue
        turn = np.zeros(0, np.int16)
        row = []
        for i, piece in enumerate(pieces):
            turn = np.concatenate([turn, np.zeros(int(0.8 * 16000), np.int16) if i else turn[:0],
                                   trim(tts(piece, v))])
            p = score(eot, turn)
            row.append(f"'{piece}' {p:.2f}{'*' if p >= THR else ''}")
        print(f"  {name:<31} " + " | ".join(row))
    # one breath: find the pauses Kokoro leaves at the commas and score at each
    x = trim(tts("My number is oh nine one two, three four five, six seven eight.", v))
    env = np.convolve(np.abs(x.astype(np.float32)), np.ones(800) / 800, mode="same")
    quiet = env < 200
    cuts, run = [], 0
    for i, q in enumerate(quiet):
        run = run + 1 if q else 0
        if run == 1600:  # 0.1 s of quiet = a comma pause
            cuts.append(i - 1600)
    row = [f"cut@{c/16000:.1f}s {score(eot, trim(x[:c])):.2f}" for c in cuts]
    row.append(f"end {score(eot, x):.2f}")
    print(f"  {'groups in one sentence':<31} " + " | ".join(row))
    print()
print("* = model says the turn is over (Maya would answer after ~1 s of silence)")
