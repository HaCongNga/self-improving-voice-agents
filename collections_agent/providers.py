"""Model choice, from environment variables, so a vendor swap is a config change.

Default: LiveKit Inference (needs only LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET;
LiveKit bills the STT, LLM and TTS vendors). Set LLM_BASE_URL to use any
OpenAI-compatible server instead, such as a self-hosted vLLM.
"""

from __future__ import annotations

import os

from livekit.agents import inference
from livekit.agents.types import NOT_GIVEN
from livekit.plugins import openai

from . import scripts
from .markets import Market

# Per-market defaults, picked from the language tables in the prep doc:
# Deepgram Nova-3 and Cartesia Sonic both cover English, Indonesian and Tagalog
# (Vietnamese not checked for these vendors).
DEFAULTS = {
    "stt": "deepgram/nova-3",
    "llm": "openai/gpt-4.1-mini",
    "tts": "cartesia/sonic-3",
}


def _speech_lang(market: Market) -> str:
    # Speak the language the scripts are written in. The Philippines pack has no Tagalog
    # lines yet, so PH calls run in English until they exist.
    return scripts.lang_of(market)


# Self-hosted, open-source defaults (selfhost/speech_server.py), per script language.
SELF_HOSTED = {
    "en": {"stt": "whisper-large-v3", "tts": "kokoro", "voice": "af_heart"},
    "id": {"stt": "whisper-large-v3", "tts": "mms-tts-ind", "voice": "id"},
    "vi": {"stt": "whisper-large-v3", "tts": "mms-tts-vie", "voice": "vi"},
}


def _env(name: str, code: str) -> str | None:
    return os.getenv(f"{name}_{code}") or os.getenv(name)


def on_livekit_cloud() -> bool:
    """Cloud-only extras (Krisp noise cancellation, hosted turn model) need a cloud project."""
    return "livekit.cloud" in os.getenv("LIVEKIT_URL", "")


def build_models(market: Market, stt_hint: str | None = None):
    """stt_hint: names the borrower is likely to say (their own name, the lender, us). STT
    gets names wrong more than anything else, and the right-party check depends on them."""
    code = market.code
    lang = _speech_lang(market)
    own = SELF_HOSTED.get(lang, SELF_HOSTED["en"])

    if base := os.getenv("STT_BASE_URL"):
        stt = openai.STT(
            base_url=base,
            api_key="none",
            model=_env("STT_MODEL", code) or own["stt"],
            language=lang,
            use_realtime=False,  # Whisper is not streaming: LiveKit cuts turns with VAD
            prompt=stt_hint or NOT_GIVEN,  # Whisper's prompt steers the spelling of names
        )
    else:
        stt = inference.STT(model=_env("STT_MODEL", code) or DEFAULTS["stt"], language=lang)

    voice = _env("TTS_VOICE", code)
    if base := os.getenv("TTS_BASE_URL"):
        tts = openai.TTS(
            base_url=base,
            api_key="none",
            model=_env("TTS_MODEL", code) or own["tts"],
            voice=voice or own["voice"],
            response_format="pcm",
        )
    else:
        tts_model = _env("TTS_MODEL", code) or DEFAULTS["tts"]
        tts = (
            inference.TTS(model=tts_model, voice=voice, language=lang)
            if voice
            else inference.TTS(model=tts_model, language=lang)
        )
    return stt, build_llm(), tts


def build_turn_detector(market: Market | None = None):
    """Semantic end of turn. Off LiveKit Cloud, use the local model at once instead of trying
    the hosted one and waiting for it to time out on every turn. The local model knows 14
    languages and not Vietnamese; for those it is left out and the turn ends on silence
    alone (VAD + ENDPOINT_MIN_DELAY), rather than scoring text in a language it never saw."""
    if on_livekit_cloud():
        return inference.TurnDetector()
    if market is not None:
        from livekit.local_inference import EOT_THRESHOLDS

        if market.language.split("-")[0] not in EOT_THRESHOLDS:
            return "vad"
    return inference.TurnDetector(version="v1-mini")


def build_llm():
    """The LLM alone. The text runner (scripts/text_call.py) needs only this."""
    if os.getenv("LLM_BASE_URL"):
        return openai.LLM(
            model=os.environ["LLM_MODEL"],
            base_url=os.environ["LLM_BASE_URL"],
            api_key=os.getenv("LLM_API_KEY", "none"),
        )
    return inference.LLM(model=os.getenv("LLM_MODEL") or DEFAULTS["llm"])


# --- Latency settings ----------------------------------------------------------------------
# Each can be overridden by an environment variable, so experiments need no code change.


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def build_vad():
    """Silence (s) before the voice detector calls the speech over. A non-streaming STT only
    starts after this, so it sits directly in the reply delay. LiveKit's default is 0.55; 0.3
    starts STT 0.25 s sooner. It splits sentences at normal pauses (0.4-0.6 s), which is fine
    as long as ENDPOINT_MIN_DELAY waits for the last piece's transcript."""
    from livekit.plugins import silero

    return silero.VAD.load(min_silence_duration=_f("VAD_MIN_SILENCE", 0.3))


def build_turn_handling(market: Market | None = None) -> dict:
    handling: dict = {
        "turn_detection": build_turn_detector(market),
        # time since the last speech before the turn may end; the semantic turn model
        # extends it when the sentence sounds unfinished. It must cover VAD silence + STT
        # time, or the turn is committed before the last piece is transcribed and the agent
        # answers half a sentence (seen at 0.3). Preemptive drafting hides this wait.
        "endpointing": {"min_delay": _f("ENDPOINT_MIN_DELAY", 0.7)},
        # draft the reply (LLM and TTS) before the turn is confirmed; dropped if the
        # caller keeps talking
        "preemptive_generation": {"preemptive_tts": os.getenv("PREEMPTIVE_TTS", "1") == "1"},
    }
    if not on_livekit_cloud():
        # LiveKit's ML interruption model is hosted on LiveKit Cloud; off the cloud, say so
        # up front instead of letting it fail and fall back on the first call.
        handling["interruption"] = {"mode": "vad"}
    return handling
