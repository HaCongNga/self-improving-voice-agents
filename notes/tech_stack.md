# Tech stack: every choice, why, and what else was considered

[Back to the main page](../README.md)


| Component | Choice | Why | Also considered |
|---|---|---|---|
| Pipeline shape | Separate STT, LLM and TTS steps | The reply exists as text between the model and the speaker, so every sentence can be checked before it is spoken and every turn is logged as text | Speech-to-speech models: lower latency, but nothing to check before the caller hears it |
| Voice framework | LiveKit Agents 1.9.4 (Python), self-hosted LiveKit server 1.14 | Open source. Handles audio transport, VAD, turn-taking, interruptions and agent handoffs. Its `llm_node` hook lets code sit between the LLM and TTS | Pipecat (similar). Hosted platforms (Vapi, Retell) do not expose the text between LLM and TTS |
| LLM | Gemma 4 31B (bf16) on vLLM 0.22, OpenAI-compatible API | Open weights, so it runs in-house and call data stays on the machine. Does tool calling through vLLM. Any OpenAI-compatible endpoint can replace it with one setting | Hosted models through LiveKit Inference (the code supports them; not used for the numbers here) |
| Speech-to-text | Whisper large-v3-turbo, int8, faster-whisper 1.2 | Multilingual (English, Vietnamese, Indonesian). Turbo had the same errors as large-v3 on our 12 test clips and is faster: 4 decoder layers instead of 32, 1.5 GB of GPU memory. Its prompt carries the expected names, so "Dewi Lestari" is not heard as "Dewi Dastari" | Whisper large-v3 (slower). Deepgram Nova-3 (cloud path) |
| Text-to-speech, English | Kokoro-82M 0.9 | Apache 2.0, 82M parameters, runs on CPU (4 sentences/s with 24 threads) | Cartesia Sonic (cloud path) |
| Text-to-speech, Vietnamese and Indonesian | MMS-TTS (VITS), via transformers | The only open model found that covers both | Its licence is non-commercial (CC-BY-NC 4.0) and the voice is rough: demo only, see [Limitations](roadmap.md#limitations) |
| Number reading | Own normaliser in the speech server | Open TTS models misread digits and MMS cannot say them at all. num2words gets Vietnamese wrong: 3.084.000 must be "ba triệu không trăm tám mươi tư nghìn" | - |
| End of turn | Silero VAD + LiveKit's local turn model (v1-mini) | The local turn model listens to the last 2 s of the caller's audio (how the voice ends), not the words. It has no Vietnamese, so a Vietnamese turn ends on silence alone (0.3 s VAD + 0.7 s wait) | LiveKit Cloud's turn model, which also reads the transcript (cloud only) |
| Compliance checks | Plain Python and regular expressions | Deterministic, unit-tested, and about 20 µs per sentence, which fits a voice latency budget | An LLM judge inside the call: too slow and not repeatable. It belongs in offline evaluation (milestone 2) |
| Laptop access | aiohttp WebSocket bridge (`selfhost/web_phone.py`) | Through VS Code port forwarding every WebRTC ICE check failed. The bridge sends 24 kHz PCM over one WebSocket and joins the LiveKit room on the server | - |
| Tests | pytest, with a scripted LLM driving a real `AgentSession` | Conversation-level tests with no GPU, no keys and no network | - |
