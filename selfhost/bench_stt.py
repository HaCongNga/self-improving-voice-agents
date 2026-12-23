"""Compare STT servers on the same clips: speed and word error rate (WER).

Clips are the borrower lines in selfhost/borrower_*.txt, spoken by the TTS server.
Numbers are written out as words on both sides before scoring, so "21" and "twenty-one"
count as the same.

    selfhost/.venv/bin/python selfhost/bench_stt.py http://127.0.0.1:8301/v1 http://127.0.0.1:8303/v1
"""

from __future__ import annotations

import json
import re
import statistics
import sys
import time
import urllib.request
import uuid
from pathlib import Path

from num2words import num2words

HERE = Path(__file__).resolve().parent
TTS = "http://127.0.0.1:8302/v1/audio/speech"


def post_json(url: str, body: dict) -> bytes:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=120).read()


def transcribe(base: str, wav: bytes, lang: str) -> tuple[str, float]:
    b = uuid.uuid4().hex
    parts = [
        f'--{b}\r\nContent-Disposition: form-data; name="model"\r\n\r\nwhisper\r\n'.encode(),
        f'--{b}\r\nContent-Disposition: form-data; name="language"\r\n\r\n{lang}\r\n'.encode(),
        f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
        + wav + b"\r\n",
        f"--{b}--\r\n".encode(),
    ]
    req = urllib.request.Request(f"{base}/audio/transcriptions", b"".join(parts),
                                 {"Content-Type": f"multipart/form-data; boundary={b}"})
    t0 = time.perf_counter()
    text = json.loads(urllib.request.urlopen(req, timeout=120).read())["text"]
    return text, (time.perf_counter() - t0) * 1000


def words(text: str, lang: str) -> list[str]:
    text = text.lower().replace("rp", " ")
    text = re.sub(r"(\d)[.,](\d{3})", r"\1\2", text)
    text = re.sub(r"\d+", lambda m: " " + num2words(int(m.group()), lang=lang) + " ", text)
    return re.sub(r"[^\w\s]", " ", text).split()


def wer(ref: list[str], hyp: list[str]) -> tuple[int, int]:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)], len(ref)


def main(servers: list[str], repeats: int = 3) -> None:
    clips = []
    for lang, f, body in (("en", "borrower_us.txt", {"model": "kokoro", "voice": "am_michael"}),
                          ("id", "borrower_id.txt", {"model": "mms-tts-ind", "voice": "id"})):
        for line in (HERE / f).read_text().splitlines():
            if line.strip():
                wav = post_json(TTS, body | {"input": line, "response_format": "wav"})
                clips.append((lang, line, wav))
    for base in servers:
        for lang in ("en", "id"):
            ms, errs, total, misses = [], 0, 0, []
            for clip_lang, ref, wav in clips:
                if clip_lang != lang:
                    continue
                for _ in range(repeats):
                    hyp, t = transcribe(base, wav, lang)
                    ms.append(t)
                e, n = wer(words(ref, lang), words(hyp, lang))
                errs, total = errs + e, total + n
                if e:
                    misses.append(hyp)
            print(f"{base:28} {lang}  median {statistics.median(ms):5.0f} ms  p90 "
                  f"{sorted(ms)[int(len(ms) * 0.9)]:5.0f} ms  WER {errs / total:6.1%}  ({errs}/{total} words)")
            for m in misses:
                print(f"{'':32}miss: {m}")


if __name__ == "__main__":
    main(sys.argv[1:])
