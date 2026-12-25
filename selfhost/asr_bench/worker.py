"""One ASR engine, one task, one process (so its GPU memory can be read on its own).

    worker.py ENGINE TASK TAG
    ENGINE: openai (OpenAI's whisper package, fp16) | fw-fp16 | fw-int8 (faster-whisper)
    TASK:   speed | lang | noise

Same model everywhere: Whisper large-v3-turbo. Same input: 16 kHz float32 arrays, so no
audio decoding is timed. Greedy decoding (beam 1, temperature 0) on single sentences, as in
the live agent; beam 5 on the long recordings, as in faster-whisper's own benchmark.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE / "results"
SR = 16000


def gpu_mb() -> int:
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        pid, mb = [x.strip() for x in line.split(",")]
        if pid == str(os.getpid()):
            return int(mb)
    return -1


class Engine:
    def __init__(self, name: str):
        self.name = name
        t0 = time.perf_counter()
        if name == "openai":
            import torch
            import whisper
            self.torch = torch
            self.m = whisper.load_model("turbo", device="cuda")
        else:
            from faster_whisper import WhisperModel
            ct = {"fw-fp16": "float16", "fw-int8": "int8_float16"}[name]
            self.m = WhisperModel("large-v3-turbo", device="cuda", compute_type=ct)
        self.load_s = time.perf_counter() - t0

    def run(self, audio: np.ndarray, lang: str | None, beam: int = 1) -> tuple[str, float, dict]:
        t0 = time.perf_counter()
        info = {}
        if self.name == "openai":
            r = self.m.transcribe(audio, language=lang, temperature=0.0, fp16=True,
                                  beam_size=beam if beam > 1 else None, verbose=None)
            text = r["text"]
            info = {"language": r.get("language")}
        else:
            segs, i = self.m.transcribe(audio, language=lang, beam_size=beam, temperature=0.0, vad_filter=False)
            text = "".join(s.text for s in segs)
            info = {"language": i.language, "language_probability": round(i.language_probability, 3)}
        return text.strip(), (time.perf_counter() - t0) * 1000, info


def main(engine: str, task: str, tag: str) -> None:
    OUT.mkdir(exist_ok=True)
    meta = json.loads((DATA / "clips.json").read_text(encoding="utf-8"))
    clips = np.load(DATA / "clips.npz")
    smoke = bool(os.getenv("SMOKE"))
    if smoke:  # a few clips across the languages, to check the code before the real run
        meta = [m for i, m in enumerate(meta) if i % 13 == 0]
    e = Engine(engine)
    res = {"engine": engine, "task": task, "tag": tag, "load_s": round(e.load_s, 1), "items": []}
    for m in meta[:3]:  # warm up
        e.run(clips[m["id"]], m["lang"])

    if task == "speed":
        for m in meta:
            a = clips[m["id"]]
            times, text = [], None
            for _ in range(3):
                t, ms, _ = e.run(a, m["lang"])
                times.append(ms)
                text = text or t
            res["items"].append({"id": m["id"], "lang": m["lang"], "ms": [round(x, 1) for x in times], "text": text})
        res["long"] = []
        for lang in ("en", "vi"):
            gap = np.zeros(int(0.6 * SR), np.float32)
            parts = [x for m in meta if m["lang"] == lang for x in (clips[m["id"]], gap)]
            long = np.concatenate(parts)
            times, text = [], None
            for _ in range(2):
                t, ms, _ = e.run(long, lang, beam=5)
                times.append(ms)
                text = text or t
            res["long"].append({"lang": lang, "audio_s": round(len(long) / SR, 1),
                                "ms": [round(x, 1) for x in times], "text": text})
    elif task == "lang":
        for m in meta:
            t, ms, info = e.run(clips[m["id"]], None)
            res["items"].append({"id": m["id"], "lang": m["lang"], "ms": round(ms, 1), "text": t} | info)
    elif task == "noise":
        nmeta = json.loads((DATA / "noisy.json").read_text())
        nmeta = nmeta[:4] if smoke else nmeta
        noisy = np.load(DATA / "noisy.npz")
        for m in meta:  # clean baseline, same window as the noisy ones get
            if m["lang"] == "id":
                continue
            a = np.concatenate([np.zeros(int(0.5 * SR), np.float32), clips[m["id"]], np.zeros(int(0.3 * SR), np.float32)])
            t, ms, _ = e.run(a, m["lang"])
            res["items"].append({"key": f"{m['id']}_clean", "id": m["id"], "lang": m["lang"], "noise": "clean",
                                 "snr": None, "text": t})
        for nm in nmeta:
            a = noisy[nm["key"]]
            # the window the live agent's VAD would hand to Whisper: 0.5 s before speech, 0.3 s after
            s0 = int((nm["lead_s"] - 0.5) * SR)
            s1 = int((nm["lead_s"] + nm["speech_s"] + 0.3) * SR)
            t, ms, _ = e.run(a[s0:s1], nm["lang"])
            res["items"].append({"key": nm["key"], "id": nm["id"], "lang": nm["lang"], "noise": nm["noise"],
                                 "snr": nm["snr"], "text": t})
    res["gpu_mb"] = gpu_mb()
    tag = tag + ("_smoke" if smoke else "")
    (OUT / f"{engine}_{task}_{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{engine} {task} {tag}: done, GPU {res['gpu_mb']} MB, load {res['load_s']} s")


if __name__ == "__main__":
    main(*sys.argv[1:4])
