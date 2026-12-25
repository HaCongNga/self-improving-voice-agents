# Cost per minute

[Back to the main page](../README.md)


**Usage.** One self-hosted English call (116 s), from LiveKit's own usage counters, used
per minute:

- 7,400 LLM input tokens and 170 output tokens;
- 700 TTS characters;
- about 13 s of caller speech.

**Vendor prices.** List prices read from vendor pricing pages on 17 Dec 2026, per call
minute, for a US call, telephony not included:

| Stack | Per minute | What is in it |
|---|---|---|
| LiveKit Cloud + Deepgram Nova-3 + GPT-5.4 mini + Cartesia Sonic 3 | ~$0.05 | $0.01 session + $0.0048 STT + ~$0.002-0.006 LLM (our tokens) + $0.03 TTS |
| Retell AI, pay as you go | ~$0.07 | $0.055 platform + LLM + $0.015 TTS |
| Deepgram Voice Agent API | $0.075 | all in |
| Vapi, pay as you go | ~$0.08 | $0.05 platform + STT, LLM, TTS at cost |
| ElevenLabs Agents | ~$0.08 | $0.08 + LLM |
| Bland AI | $0.12-0.14 | all in |

**Self-hosted.** The cost is the rented machine divided by the calls it carries at once:

- Formula: cost per minute = GPU price per hour / 60 / concurrent calls.
- An H200 at $5.29/h (RunPod on-demand) is $0.088 per GPU-minute.
- 10 calls at once gives $0.009/min and 50 gives $0.002/min. It matches LiveKit Cloud at 2
  calls at once.

**Caveats:**

- Telephony is extra either way (Twilio: $0.014/min to a US number).
- The LLM's concurrent-call capacity is not measured yet, so 10 and 50 are assumptions.
- Left out: engineering and on-call time, spare capacity, idle hours outside calling windows,
  and licences.
