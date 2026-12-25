"""Speed of the three engines in ONE process, taking turns clip by clip, so the other job on
the shared GPU slows all of them alike. Same model (Whisper large-v3-turbo), same 16 kHz
arrays, greedy decoding on single sentences, beam 5 on the long recordings.

    run with selfhost/.venv-bench (PyTorch cu128 from the trm env + faster-whisper), see run_interleaved.sh
"""

from __future__ import annotations

import json
import statistics as st
import time
from pathlib import Path

import numpy as np
import torch  # first, so its CUDA 12 libraries are the ones loaded
import whisper
from faster_whisper import WhisperModel

HERE = Path(__file__).resolve().parent
SR = 16000


def main() -> None:
    meta = json.loads((HERE / "data/clips.json").read_text(encoding="utf-8"))
    clips = np.load(HERE / "data/clips.npz")
    ow = whisper.load_model("turbo", device="cuda")
    fw16 = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    fw8 = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8_float16")

    def run(name: str, a: np.ndarray, lang: str, beam: int = 1) -> float:
        t0 = time.perf_counter()
        if name == "openai":
            ow.transcribe(a, language=lang, temperature=0.0, fp16=True, beam_size=beam if beam > 1 else None)
        else:
            m = fw16 if name == "fw-fp16" else fw8
            segs, _ = m.transcribe(a, language=lang, beam_size=beam, temperature=0.0, vad_filter=False)
            list(segs)
        return (time.perf_counter() - t0) * 1000

    names = ["openai", "fw-fp16", "fw-int8"]
    for m in meta[:4]:
        for n in names:
            run(n, clips[m["id"]], m["lang"])
    short = {n: [] for n in names}
    for k, m in enumerate(meta):
        best = {n: [] for n in names}
        for rep in range(3):
            order = names[(k + rep) % 3:] + names[:(k + rep) % 3]  # rotate who goes first
            for n in order:
                best[n].append(run(n, clips[m["id"]], m["lang"]))
        for n in names:
            short[n].append(min(best[n]))
    long = {n: [] for n in names}
    for lang in ("en", "vi"):
        gap = np.zeros(int(0.6 * SR), np.float32)
        a = np.concatenate([x for m in meta if m["lang"] == lang for x in (clips[m["id"]], gap)])
        for rep in range(2):
            for n in (names if rep == 0 else names[::-1]):
                long[n].append((lang, run(n, a, lang, beam=5)))
    out = {"short_ms": short, "long_ms": long, "clip_ids": [m["id"] for m in meta]}
    (HERE / "results/speed_interleaved.json").write_text(json.dumps(out, indent=1))

    print("one sentence (78 clips, best of 3 each):")
    for n in names:
        xs = sorted(short[n])
        print(f"  {n:8} median {st.median(xs):6.0f} ms   p90 {xs[int(len(xs) * .9)]:6.0f} ms")
    for n in ("fw-fp16", "fw-int8"):
        r = [o / f for o, f in zip(short["openai"], short[n])]
        print(f"  openai / {n}: median per-clip ratio {st.median(r):.2f}x  (faster on {sum(x > 1 for x in r)}/{len(r)} clips)")
    print("long recordings, beam 5 (best of 2):")
    for n in names:
        b = {lg: min(ms for l, ms in long[n] if l == lg) for lg in ("en", "vi")}
        print(f"  {n:8} en {b['en']:7.0f} ms   vi {b['vi']:7.0f} ms")
    for n in ("fw-fp16", "fw-int8"):
        o = sum(min(ms for l, ms in long['openai'] if l == lg) for lg in ("en", "vi"))
        f = sum(min(ms for l, ms in long[n] if l == lg) for lg in ("en", "vi"))
        print(f"  openai / {n}: {o / f:.2f}x on the long recordings")


if __name__ == "__main__":
    main()
