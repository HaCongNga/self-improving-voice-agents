"""Build the clips for the ASR tests (run with selfhost/.venv-bench/bin/python).

Texts, disclosed:
- borrower lines: selfhost/borrower_{us,vi,id}.txt, written by hand for the voice tests;
- agent lines: Maya's replies from the development calls in logs/calls (Gemma 4 31B output).
Every text is spoken by the self-hosted TTS (:8302), so the "caller" is a synthetic voice.

Noise, also synthetic (no labelled restaurant recording could be fetched without a login):
- babble: 8 talkers at once, 4 English Kokoro voices and 4 Vietnamese MMS voices (pitch-shifted),
  reading other agent replies that are not in the test set: the "other tables talking" part;
- pink: steady pink noise, a stand-in for room hum.
Dish clatter and music are not included. Mixed at fixed speech-to-noise ratios (SNR).
"""

from __future__ import annotations

import glob
import hashlib
import json
import re
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "data"
TTS = "http://127.0.0.1:8302/v1/audio/speech"
SR = 16000
VI_CHARS = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.I)
ID_WORDS = re.compile(r"\b(anda|saya|terima kasih|pembayaran|bisa|untuk|dengan|bapak|ibu)\b", re.I)
VOICE = {"en": {"model": "kokoro", "voice": "af_heart"}, "vi": {"model": "mms-tts-vie", "voice": "vi"},
         "id": {"model": "mms-tts-ind", "voice": "id"}}
BORROWER_VOICE = {"en": {"model": "kokoro", "voice": "am_michael"}}
PER_LANG_AGENT = 20


def lang_of(text: str) -> str:
    if VI_CHARS.search(text):
        return "vi"
    if ID_WORDS.search(text):
        return "id"
    return "en"


def agent_lines(test: bool = True) -> dict[str, list[str]]:
    seen, out = set(), {"en": [], "vi": [], "id": []}
    for f in sorted(glob.glob(str(ROOT / "logs/calls/*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind") != "turn" or r.get("role") != "assistant":
                continue
            t = " ".join((r.get("text") or "").split())
            n = len(t.split())
            if not t or "[" in t or n < 4 or n > 45 or t in seen:
                continue
            seen.add(t)
            out[lang_of(t)].append(t)
    # a fixed, spread-out pick: sort by hash, keep the first N
    ordered = {k: sorted(v, key=lambda s: hashlib.sha1(s.encode()).hexdigest()) for k, v in out.items()}
    return {k: (v[:PER_LANG_AGENT] if test else v[PER_LANG_AGENT:]) for k, v in ordered.items()}


def tts(text: str, body: dict) -> np.ndarray:
    req = urllib.request.Request(TTS, json.dumps(body | {"input": text, "response_format": "wav"}).encode(),
                                 {"Content-Type": "application/json"})
    audio, sr = sf.read(BytesIO(urllib.request.urlopen(req, timeout=120).read()), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        g = np.gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    return audio


def trim(a: np.ndarray, db: float = -40) -> np.ndarray:
    """Cut the TTS clip's built-in leading and trailing silence."""
    thr = np.abs(a).max() * 10 ** (db / 20)
    idx = np.flatnonzero(np.abs(a) > thr)
    return a[max(0, idx[0] - 160): idx[-1] + 160] if idx.size else a


def speech_power(a: np.ndarray) -> float:
    frames = a[: len(a) // 320 * 320].reshape(-1, 320)
    p = (frames ** 2).mean(axis=1)
    return float(p[p > p.max() * 1e-3].mean())


def stream(lines: list[str], body: dict, rng, seconds: float, rate: float = 1.0) -> np.ndarray:
    """One background talker: sentences with short pauses, looped to the length wanted."""
    parts, total, i = [], 0, 0
    while total < seconds * SR:
        a = trim(tts(lines[i % len(lines)], body))
        if rate != 1.0:  # resampling shifts pitch and speed together: a different-sounding talker
            a = resample_poly(a, 100, int(round(100 * rate))).astype(np.float32)
        gap = np.zeros(int(rng.uniform(0.1, 0.6) * SR), np.float32)
        parts += [a, gap]
        total += len(a) + len(gap)
        i += 1
    s = np.concatenate(parts)[: int(seconds * SR)]
    return s / np.sqrt((s ** 2).mean())


def babble(rng, seconds: float = 60) -> np.ndarray:
    rest = agent_lines(test=False)
    en, vi = rest["en"] or agent_lines()["en"], rest["vi"] or agent_lines()["vi"]
    talkers = []
    for k, v in enumerate(("af_bella", "am_adam", "bf_emma", "bm_george")):
        talkers.append(stream(en[k::4] or en, {"model": "kokoro", "voice": v}, rng, seconds))
    for k, rate in enumerate((0.88, 0.95, 1.06, 1.14)):
        talkers.append(stream(vi[k::4] or vi, VOICE["vi"], rng, seconds, rate))
    talkers = [np.roll(t, int(rng.integers(0, len(t)))) for t in talkers]
    return np.sum(talkers, axis=0).astype(np.float32)


def pink(rng, n: int) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1 / SR)
    spec = (rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))) / np.sqrt(np.maximum(f, 20))
    x = np.fft.irfft(spec, n)
    return (x / np.sqrt((x ** 2).mean())).astype(np.float32)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta, arrays = [], {}
    sources = []
    for lang, f in (("en", "borrower_us.txt"), ("vi", "borrower_vi.txt"), ("id", "borrower_id.txt")):
        for t in (ROOT / "selfhost" / f).read_text(encoding="utf-8").splitlines():
            if t.strip():
                sources.append((lang, t.strip(), "borrower_script_handwritten", BORROWER_VOICE.get(lang, VOICE[lang])))
    for lang, lines in agent_lines().items():
        for t in lines:
            sources.append((lang, t, "agent_reply_gemma", VOICE[lang]))
    for i, (lang, text, src, voice) in enumerate(sources):
        a = trim(tts(text, voice))
        cid = f"c{i:03d}"
        arrays[cid] = a
        meta.append({"id": cid, "lang": lang, "text": text, "source": src, "voice": voice["voice"],
                     "seconds": round(len(a) / SR, 2)})
    np.savez(OUT / "clips.npz", **arrays)
    (OUT / "clips.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(meta)} clips:", {l: sum(m['lang'] == l for m in meta) for l in ('en', 'vi', 'id')})

    # noisy versions: lead and tail of noise around the speech, as a caller in a room would be
    rng = np.random.default_rng(0)
    noises = {"babble": babble(rng), "pink": pink(rng, 60 * SR)}
    for name, n in noises.items():
        sf.write(OUT / f"noise_{name}.wav", n / np.abs(n).max() * 0.5, SR)
    noisy, nmeta = {}, []
    for m in meta:
        if m["lang"] == "id":
            continue
        s = arrays[m["id"]]
        ps = speech_power(s)
        lead, tail = int(1.0 * SR), int(1.5 * SR)
        for name, n in noises.items():
            start = int(rng.integers(0, len(n) - (len(s) + lead + tail)))
            seg = n[start: start + len(s) + lead + tail].copy()
            pn = float((seg ** 2).mean())
            for snr in (20, 10, 5, 0):
                g = np.sqrt(ps / (pn * 10 ** (snr / 10)))
                mix = g * seg
                mix[lead: lead + len(s)] += s
                peak = np.abs(mix).max()
                if peak > 0.99:
                    mix = mix / peak * 0.99
                key = f"{m['id']}_{name}_{snr}"
                noisy[key] = mix.astype(np.float32)
                nmeta.append({"key": key, "id": m["id"], "lang": m["lang"], "noise": name, "snr": snr,
                              "lead_s": 1.0, "speech_s": round(len(s) / SR, 2), "tail_s": 1.5})
    if noisy:
        np.savez(OUT / "noisy.npz", **noisy)
        (OUT / "noisy.json").write_text(json.dumps(nmeta, indent=1), encoding="utf-8")
    print(f"{len(nmeta)} noisy clips from noise types {list(noises)}")


if __name__ == "__main__":
    main()
