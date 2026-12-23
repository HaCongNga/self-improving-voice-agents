"""How many calls at once can the speech servers carry? A saturation test.

For each concurrency level, that many workers send requests back to back for a fixed time:
STT gets the borrower clips (as wav), TTS gets the agent's sentences from a real call log.
Reported per level: requests per second, and p50 / p95 latency. Turn that into calls with the
per-call demand from a voice_sim usage file (requests per call-minute).

    selfhost/.venv/bin/python selfhost/load_test.py stt http://127.0.0.1:8303/v1 --levels 1 2 4 8
    selfhost/.venv/bin/python selfhost/load_test.py tts http://127.0.0.1:8302/v1 --levels 1 2 4 8 16
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import threading
import time
from pathlib import Path

from bench_stt import TTS, post_json, transcribe

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def agent_sentences() -> list[str]:
    """Agent sentences from the newest English call log: what TTS really gets asked to say."""
    for log in sorted((ROOT / "logs" / "calls").glob("*.jsonl"), reverse=True):
        rows = [json.loads(line) for line in log.open()]
        said = [r["text"] for r in rows if r.get("kind") == "turn" and r.get("role") == "assistant" and r.get("text")]
        if said and all(t.isascii() for t in said):
            return [s for t in said for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]
    raise SystemExit("no English call log found; run scripts/voice_sim.py first")


def borrower_clips() -> list[bytes]:
    lines = [ln.strip() for ln in (HERE / "borrower_us.txt").open() if ln.strip()]
    return [post_json(TTS, {"model": "kokoro", "voice": "am_michael", "input": t, "response_format": "wav"}) for t in lines]


def run_level(job, items: list, workers: int, seconds: float) -> dict:
    lat: list[float] = []
    lock = threading.Lock()
    stop = time.monotonic() + seconds

    def worker(k: int) -> None:
        i = k
        while time.monotonic() < stop:
            t0 = time.perf_counter()
            job(items[i % len(items)])
            with lock:
                lat.append((time.perf_counter() - t0) * 1000)
            i += workers

    t0 = time.monotonic()
    threads = [threading.Thread(target=worker, args=(k,)) for k in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.monotonic() - t0
    lat.sort()
    return {"workers": workers, "requests": len(lat), "req_per_s": round(len(lat) / wall, 2),
            "p50_ms": round(statistics.median(lat)), "p95_ms": round(lat[int(0.95 * (len(lat) - 1))])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("service", choices=["stt", "tts"])
    ap.add_argument("base_url")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--seconds", type=float, default=15)
    a = ap.parse_args()

    if a.service == "stt":
        items = borrower_clips()
        job = lambda wav: transcribe(a.base_url, wav, "en")  # noqa: E731
    else:
        items = agent_sentences()
        job = lambda text: post_json(f"{a.base_url}/audio/speech",  # noqa: E731
                                     {"model": "kokoro", "voice": "af_heart", "input": text, "response_format": "pcm"})
    job(items[0])  # warm
    print(f"{a.service} at {a.base_url}: {len(items)} distinct inputs, {a.seconds:.0f} s per level")
    out = []
    for w in a.levels:
        r = run_level(job, items, w, a.seconds)
        out.append(r)
        print(f"  {w:3d} at once: {r['req_per_s']:6.2f} req/s   p50 {r['p50_ms']:5d} ms   p95 {r['p95_ms']:5d} ms", flush=True)
    path = HERE / "calls" / f"load_{a.service}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
