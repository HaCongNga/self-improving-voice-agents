"""Replay LiveKit's Silero VAD rule on the noisy clips (run with the main .venv, CPU).

Same model file and rule as livekit-plugins-silero 1.9: 32 ms windows at 16 kHz, probability
smoothed with ExpFilter(alpha=0.35); speech when p >= 0.5, or p > 0.35 while already speaking;
speech starts after 0.05 s of speech, ends after 0.3 s of silence (this agent's VAD_MIN_SILENCE).

Each noisy clip is 1.0 s of noise, the sentence, then 1.5 s of noise. Measured:
- false_start: the VAD reports speech during the first 1.0 s (only noise there), so a real
  agent would think the caller started talking (and would stop talking itself);
- ended: the VAD reports end of speech within the 1.5 s after the sentence, so the turn can end.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from livekit.agents.utils import ExpFilter
from livekit.plugins.silero import onnx_model

DATA = Path(__file__).resolve().parent / "data"
OUT = Path(__file__).resolve().parent / "results"
SR, WIN = 16000, 512


def replay(audio: np.ndarray, lead_s: float, speech_s: float) -> dict:
    model = onnx_model.OnnxModel(onnx_session=SESSION, sample_rate=SR)
    filt = ExpFilter(alpha=0.35)
    win_s = WIN / SR
    speaking, sp, si = False, 0.0, 0.0
    starts, ends = [], []
    for k in range(len(audio) // WIN):
        p = filt.apply(exp=1.0, sample=model(audio[k * WIN:(k + 1) * WIN]))
        t = (k + 1) * win_s
        is_speech = p >= 0.5 or (speaking and p > 0.35)
        if is_speech:
            sp, si = sp + win_s, 0.0
            if not speaking and sp >= 0.05:
                speaking = True
                starts.append(round(t - sp, 2))
        else:
            si, sp = si + win_s, 0.0
            if speaking and si >= 0.3:
                speaking = False
                ends.append(round(t, 2))
    speech_end = lead_s + speech_s
    return {
        "false_start": any(s < lead_s - 0.1 for s in starts),
        "ended": any(speech_end < e <= speech_end + 1.5 for e in ends),
        "end_delay_s": next((round(e - speech_end, 2) for e in ends if e > speech_end), None),
        "starts": starts, "ends": ends,
    }


def main() -> None:
    nmeta = json.loads((DATA / "noisy.json").read_text())
    noisy = np.load(DATA / "noisy.npz")
    meta = {m["id"]: m for m in json.loads((DATA / "clips.json").read_text(encoding="utf-8"))}
    clips = np.load(DATA / "clips.npz")
    rows = []
    for cid, m in meta.items():  # clean: digital silence around the sentence
        if m["lang"] == "id":
            continue
        a = np.concatenate([np.zeros(SR, np.float32), clips[cid], np.zeros(int(1.5 * SR), np.float32)])
        rows.append({"id": cid, "lang": m["lang"], "noise": "clean", "snr": None} | replay(a, 1.0, len(clips[cid]) / SR))
    for nm in nmeta:
        rows.append({"id": nm["id"], "lang": nm["lang"], "noise": nm["noise"], "snr": nm["snr"]}
                    | replay(noisy[nm["key"]], nm["lead_s"], nm["speech_s"]))
    OUT.mkdir(exist_ok=True)
    (OUT / "vad.json").write_text(json.dumps(rows, indent=1))
    print(f"vad: {len(rows)} clips done")


SESSION = onnx_model.new_inference_session(force_cpu=True)

if __name__ == "__main__":
    main()
