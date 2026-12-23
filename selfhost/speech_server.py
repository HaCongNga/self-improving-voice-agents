"""Open-source speech for the demo, behind an OpenAI-compatible API.

    STT  POST /v1/audio/transcriptions   faster-whisper large-v3 (GPU)
    TTS  POST /v1/audio/speech           Kokoro-82M for English, MMS-TTS for Indonesian (CPU)

The agent talks to it with LiveKit's OpenAI plugin (base_url=...), so switching back to a
commercial vendor is a settings change. One process per role:

    CUDA_VISIBLE_DEVICES=5 selfhost/.venv/bin/python selfhost/speech_server.py stt --port 8301
    CUDA_VISIBLE_DEVICES=  selfhost/.venv/bin/python selfhost/speech_server.py tts --port 8302

Open TTS models do not read numbers well, and MMS cannot read digits at all, so the TTS side
normalises money, digits and dates into words first (commercial TTS does this for you).
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import re
import time
from math import gcd

import numpy as np
import soundfile as sf
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel
from scipy.signal import resample_poly

log = logging.getLogger("speech")
OUT_RATE = 24000  # what LiveKit's OpenAI TTS client expects for response_format="pcm"


def resample(audio: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return audio
    g = gcd(src, dst)
    return resample_poly(audio, dst // g, src // g).astype(np.float32)


def _base_app() -> FastAPI:
    app = FastAPI()

    @app.get("/v1/")
    def ping() -> str:  # LiveKit's OpenAI client warms the connection with GET /
        return "ok"

    return app


# --- STT ----------------------------------------------------------------------------------


def stt_app(model_id: str, compute_type: str = "float16") -> FastAPI:
    from faster_whisper import WhisperModel

    whisper = WhisperModel(model_id, device="cuda", compute_type=compute_type)
    whisper.transcribe(np.zeros(16000, dtype=np.float32), language="en")  # warm up
    app = _base_app()

    @app.post("/v1/audio/transcriptions")
    def transcribe(
        file: UploadFile = File(...),
        model: str = Form("whisper-large-v3"),
        language: str | None = Form(None),
        prompt: str | None = Form(None),
        response_format: str = Form("json"),
    ) -> dict:
        audio, sr = sf.read(io.BytesIO(file.file.read()), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = resample(audio, sr, 16000)
        t0 = time.perf_counter()
        segments, info = whisper.transcribe(
            audio,
            language=(language or None),
            initial_prompt=prompt or None,
            beam_size=1,
            vad_filter=False,  # LiveKit's VAD already cut the speech
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        # Whisper invents text ("Thank you.") on noise; drop segments it thinks are silence
        kept = [s.text.strip() for s in segments if not (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0)]
        text = " ".join(kept).strip()
        log.info("stt %.0f ms, %.1f s audio, lang=%s: %r",
                 (time.perf_counter() - t0) * 1000, len(audio) / 16000, info.language, text)
        out: dict = {"text": text}
        if response_format == "verbose_json":
            out |= {"language": info.language, "duration": len(audio) / 16000}
        return out

    return app


# --- TTS text normalisation ---------------------------------------------------------------

_ID_MONTHS = "Januari Februari Maret April Mei Juni Juli Agustus September Oktober November Desember"


def _words(n: int, lang: str) -> str:
    from num2words import num2words

    return num2words(n, lang=lang)


def normalise_id(text: str) -> str:
    """Indonesian, for MMS: every number becomes words; MMS has no digits in its alphabet."""
    # Rp 4.750.000 / Rp4.750.000,50 -> "empat juta ... rupiah"
    def rupiah(m: re.Match) -> str:
        whole = int(m.group(1).replace(".", ""))
        return f"{_words(whole, 'id')} rupiah"

    text = re.sub(r"Rp\.?\s?(\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?", rupiah, text)
    text = re.sub(r"(\d{1,3}(?:\.\d{3})+)", lambda m: _words(int(m.group(1).replace(".", "")), "id"), text)
    text = re.sub(r"\d+", lambda m: _words(int(m.group(0)), "id"), text)
    text = text.replace("%", " persen").replace("&", " dan ")
    return text


_VI_DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()


def _vi_under_1000(n: int, full: bool) -> list[str]:
    """0-999. full=True inside a bigger number: 84 000 -> "không trăm tám mươi tư nghìn"."""
    h, t, u = n // 100, n // 10 % 10, n % 10
    out: list[str] = []
    if h or full:
        out += [_VI_DIGITS[h], "trăm"]
    if t == 0:
        if u:
            out += (["lẻ"] if out else []) + [_VI_DIGITS[u]]
    elif t == 1:
        out += ["mười"] + ([{5: "lăm"}.get(u, _VI_DIGITS[u])] if u else [])
    else:
        out += [_VI_DIGITS[t], "mươi"] + ([{1: "mốt", 4: "tư", 5: "lăm"}.get(u, _VI_DIGITS[u])] if u else [])
    return out


def vi_number(n: int) -> str:
    """Vietnamese reading of a whole number. num2words drops "không trăm" (3.084.000 comes out
    as "ba triệu tám mươi bốn nghìn"), so it is written out here."""
    if n == 0:
        return "không"
    groups = []
    while n:
        n, g = divmod(n, 1000)
        groups.append(g)
    names = ["", "nghìn", "triệu", "tỷ", "nghìn tỷ", "triệu tỷ"]
    words: list[str] = []
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if g == 0:
            continue
        words += _vi_under_1000(g, full=bool(words)) + ([names[i]] if names[i] else [])
    return " ".join(words)


def normalise_vi(text: str) -> str:
    """Vietnamese, for MMS: every number becomes words, phone numbers digit by digit."""
    import unicodedata

    text = unicodedata.normalize("NFC", text)

    def digits(m: re.Match) -> str:
        return " ".join(vi_number(int(d)) for d in re.sub(r"\D", "", m.group(0)))

    # phone-like: groups of digits split by spaces or dashes, 6+ digits in all ("1800 0000 99")
    text = re.sub(r"\b\d+(?:[ -]\d+)+\b",
                  lambda m: digits(m) if len(re.sub(r"\D", "", m.group(0))) >= 6 else m.group(0), text)
    # 26/12 or 26/12/2026 -> "ngày 26 tháng 12 năm 2026" (numbers become words below)
    text = re.sub(r"\b(?:ngày )?(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b",
                  lambda m: f"ngày {m.group(1)} tháng {m.group(2)}" + (f" năm {m.group(3)}" if m.group(3) else ""),
                  text)
    # 1.250.000 đồng / 500.000đ
    text = re.sub(r"(\d{1,3}(?:\.\d{3})+|\d+)\s?(?:đồng|đ|VNĐ|VND)\b",
                  lambda m: f"{vi_number(int(m.group(1).replace('.', '')))} đồng", text)
    text = re.sub(r"(\d{1,3}(?:\.\d{3})+)", lambda m: vi_number(int(m.group(1).replace(".", ""))), text)
    text = re.sub(r"\d{7,}", digits, text)  # long codes: digit by digit
    text = re.sub(r"(\d+),(\d+)", lambda m: f"{vi_number(int(m.group(1)))} phẩy "
                  + " ".join(vi_number(int(d)) for d in m.group(2)), text)  # 1,5 -> một phẩy năm
    text = re.sub(r"\d+", lambda m: vi_number(int(m.group(0))), text)
    text = re.sub(r"\bAI\b", "ây ai", text)
    text = text.replace("%", " phần trăm").replace("&", " và ")
    return text


def normalise_en(text: str) -> str:
    """English, for Kokoro: money and spaced digits; Kokoro reads plain numbers itself."""
    def dollars(m: re.Match) -> str:
        whole = int(m.group(1).replace(",", ""))
        cents = int(m.group(2) or 0)
        s = f"{_words(whole, 'en')} dollar{'s' if whole != 1 else ''}"
        return s + (f" and {_words(cents, 'en')} cents" if cents else "")

    text = re.sub(r"\$(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{2}))?", dollars, text)
    # "ending in 4 4 7 1": keep it slow and digit by digit
    text = re.sub(r"\b(\d)(?= \d\b)", lambda m: _words(int(m.group(1)), "en") + ",", text)
    return text


# --- TTS ----------------------------------------------------------------------------------


def trim_silence(audio: np.ndarray, sr: int, lead: float = 0.05, tail: float = 0.2) -> np.ndarray:
    """Cut the silence TTS models put around a clip. Kokoro opens every clip with ~0.35 s of
    silence and the caller hears it as extra delay; its 0.6 s tail makes long pauses between
    sentences. Keep a short lead so soft onsets ("f", "h") are not clipped."""
    hop = sr // 100  # 10 ms
    n = len(audio) // hop
    if n == 0:
        return audio
    rms = np.sqrt(np.mean(audio[: n * hop].reshape(n, hop) ** 2, axis=1))
    voiced = np.flatnonzero(rms > 0.01)  # about -40 dBFS
    if voiced.size == 0:
        return audio
    a = max(0, voiced[0] * hop - int(lead * sr))
    b = min(len(audio), (voiced[-1] + 1) * hop + int(tail * sr))
    return audio[a:b]


class SpeechRequest(BaseModel):
    model: str = "kokoro"
    input: str
    voice: str = "af_heart"
    response_format: str = "pcm"
    speed: float = 1.0


def tts_app(threads: int) -> FastAPI:
    import torch
    from kokoro import KPipeline
    from transformers import AutoTokenizer, VitsModel

    torch.set_num_threads(threads)
    kokoro = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")  # American English
    # MMS voices (CC-BY-NC 4.0: demo use only), one per non-English language
    mms_ids = {"id": "facebook/mms-tts-ind", "vi": "facebook/mms-tts-vie"}
    mms_tok = {k: AutoTokenizer.from_pretrained(v) for k, v in mms_ids.items()}
    mms = {k: VitsModel.from_pretrained(v).eval() for k, v in mms_ids.items()}
    mms_alphabet = {k: set(t.get_vocab()) for k, t in mms_tok.items()}
    normalise = {"id": normalise_id, "vi": normalise_vi}

    def say_en(text: str, voice: str, speed: float) -> tuple[np.ndarray, int]:
        parts = [a.numpy() if hasattr(a, "numpy") else np.asarray(a)
                 for _, _, a in kokoro(normalise_en(text), voice=voice, speed=speed)]
        return (np.concatenate(parts) if parts else np.zeros(0, np.float32)), 24000

    def say_mms(text: str, lang: str) -> tuple[np.ndarray, int]:
        clean = "".join(c for c in normalise[lang](text).lower() if c in mms_alphabet[lang] or c == " ")
        clean = re.sub(r"\s{2,}", " ", clean).strip()
        inputs = mms_tok[lang](clean, return_tensors="pt")
        with torch.no_grad():
            wav = mms[lang](**inputs).waveform[0].numpy()
        return wav.astype(np.float32), mms[lang].config.sampling_rate

    say_en("Hello.", "af_heart", 1.0)  # first call compiles and loads lazily
    say_mms("Halo.", "id")
    say_mms("Xin chào.", "vi")

    app = _base_app()

    @app.post("/v1/audio/speech")
    def speech(req: SpeechRequest) -> Response:
        t0 = time.perf_counter()
        # "mms-tts-vie" / voice "vi" -> Vietnamese; "mms-tts-ind" / voice "id" -> Indonesian
        if req.model == "mms-tts-vie" or req.voice.startswith("vi"):
            lang = "vi"
        elif req.model.startswith("mms") or req.voice.startswith("id"):
            lang = "id"
        else:
            lang = "en"
        audio, sr = say_en(req.input, req.voice, req.speed) if lang == "en" else say_mms(req.input, lang)
        if audio.size == 0:
            raise HTTPException(400, "nothing to say")
        audio = trim_silence(resample(audio, sr, OUT_RATE), OUT_RATE)
        log.info("tts %s %.0f ms for %.1f s audio: %r", lang,
                 (time.perf_counter() - t0) * 1000, len(audio) / OUT_RATE, req.input[:60])
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
        if req.response_format == "pcm":
            return Response(pcm.tobytes(), media_type="audio/pcm")
        buf = io.BytesIO()
        sf.write(buf, pcm, OUT_RATE, format="WAV", subtype="PCM_16")
        return Response(buf.getvalue(), media_type="audio/wav")

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=["stt", "tts"])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--stt-model", default="Systran/faster-whisper-large-v3")
    ap.add_argument("--stt-compute", default="float16", help="float16 or int8_float16 (half the memory)")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    app = stt_app(a.stt_model, a.stt_compute) if a.role == "stt" else tts_app(a.threads)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
