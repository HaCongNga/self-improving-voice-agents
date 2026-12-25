# Code map

[Back to the main page](../README.md)


| File | Role |
|---|---|
| `main.py` | LiveKit worker: picks the account, asks the rules engine, starts the session; or starts the inbound prize line |
| `collections_agent/rules.py` | May we call now? Hours, days, holidays, frequency caps, flags |
| `collections_agent/markets.py` | Per-country rules and money format (US, Indonesia, Philippines, Vietnam) |
| `collections_agent/accounts.py` | Synthetic accounts, identity check, contact history |
| `collections_agent/agent.py` | VerifyAgent, CollectAgent and their tools; the per-sentence screen |
| `collections_agent/scripts.py` | Fixed legal lines in English, Indonesian and Vietnamese |
| `collections_agent/plans.py` | Payment plans and promise checks, in integer minor units |
| `collections_agent/sentences.py` | Splits the LLM stream into sentences for screening |
| `collections_agent/policy.py` | The sentence rules and PII masking for logs |
| `collections_agent/providers.py` | STT, LLM, TTS, VAD and turn settings, from environment variables |
| `collections_agent/calllog.py` | Call log and latency summary (p50, p95, max) |
| `collections_agent/prize.py` | The inbound prize line: ticket check, tax, booking, fixed lines and its sentence screen |
| `selfhost/speech_server.py` | OpenAI-compatible STT (faster-whisper) and TTS (Kokoro, MMS) server with number readers |
| `selfhost/web_phone.py` | Browser page and WebSocket-to-LiveKit audio bridge |
| `scripts/voice_sim.py` | A whole call through the real audio pipeline, with latency per turn |
| `scripts/text_call.py` | A typed call against any OpenAI-compatible LLM |
