# Towards self-improving voice agents for regulated industries

Maya is a phone agent for regulated calls (debt collection and lottery prize claims) in
English and Vietnamese. It is a cascaded pipeline (VAD, turn model, Whisper, LLM, a sentence
screen, TTS) on LiveKit Agents. Every model runs self-hosted on one GPU server, with no
third-party speech or LLM API. The long-term goal is an agent that learns from its own calls
without touching the rules ([roadmap](notes/roadmap.md)). All data is made up, and Maya says
she is an AI.

## See it work

[![Start of a real call to the English prize line, on the browser web phone](docs/demo/prize_line_call_en_start.png)](docs/demo/README.md)

**[The whole 199-second call, with what to look for →](docs/demo/README.md)**

In this call, the caller reads a ticket code digit by digit, and Whisper returns it whole. The
caller then gives one answer in four pieces ("14." / "PM." / "And." / "And on Thursday."). Maya
drafts and drops a reply after each of the first three, then answers once. The reply delay was a
median 1.38 s (Gemma 4 31B bf16).

## How it works

```
browser mic --24 kHz PCM16 over a WebSocket--> LiveKit room --> agent (LiveKit Agents 1.9)

caller audio -> Silero VAD (0.3 s silence) -> turn model (last 2 s of audio) -> Whisper large-v3-turbo
                                                                                   | text (+ name hint)
             tools (amounts, plans, booking) <--tool calls-- Gemma 4 31B on vLLM, streamed
                                                                                   |
             thinking-block filter -> sentence splitter -> policy screen (19 us) -> number reader
                                                                                   | one sentence at a time
                                          Kokoro-82M (EN) / MMS-TTS (VI) -> 24 kHz audio to the caller
```

**Is it streaming?** Partly. Whisper is not: the VAD cuts the caller's speech into segments,
and each segment is transcribed whole at the pause (127 ms median per sentence). The LLM
streams. Its text is cut into sentences, and each sentence goes to TTS as soon as it passes
the screen, so Maya starts speaking after the first sentence, not the whole reply. The LLM and
TTS also start before the turn is confirmed (pre-emptive generation); the draft is dropped if
the caller keeps talking.

**How does it know the caller has finished?** Silero VAD calls the speech over after 0.3 s of
silence. LiveKit's local turn model then scores the last 2 s of audio. It listens to how the
voice ends, not to the words. If it says "finished" (P ≥ 0.25), Maya answers after 0.7 s; if
not, she waits up to 3 s. There is no turn model for Vietnamese, so Vietnamese turns end on
silence alone. Weak spot: a caller reading a phone number with pauses sounds finished after
every digit group ([turn-model probe](eval/turn_probe/README.md)).

**Can the caller interrupt?** Yes (barge-in). 0.5 s of caller speech pauses Maya's audio. If no
words follow within 2 s, it was noise and she resumes. The AI notice and the legal disclosures
cannot be interrupted.

**Names, numbers and spelling.** Whisper's prompt carries the names the caller is likely to
say. This fixed "Dewi Lestari" being heard as "Dewi Dastari". Open TTS models misread digits, so
the speech server turns amounts, dates and phone numbers into words. For example, 3.084.000 đồng
becomes "ba triệu không trăm tám mươi tư nghìn". Spelled letters with no hint are the weakest
point in the whole pipeline (τ-Voice, below).

**Language.** Set per market. With the language left unset, Whisper picked the right one for 78
of 78 test sentences, including all 5 of four words or fewer.

**Noise.** Steady noise is fine: English word error rate is 2.0% with pink noise at 0 dB.
Background talkers are the problem. With babble at 10 dB, the VAD fires on the babble in 51 of
52 clips, and the turn ends in time in only 6. Whisper's invented lines on noise ("Thank you.")
are dropped by a no-speech filter.

**What happens to the LLM's text before TTS?**
- Gemma writes empty thinking blocks even with thinking off; a stream filter removes them.
- A sentence already spoken in the same turn is dropped.
- Each sentence then passes a deterministic screen: regular expressions, 19 µs median. Amounts
  must come from a tool, threats are blocked, and card numbers are never read out
  ([compliance design](notes/compliance.md)).
- TTS leading silence is trimmed (Kokoro adds 0.35 s).

## Tech stack

| Part | Choice | Why |
|---|---|---|
| Pipeline | Separate STT, LLM and TTS | Every sentence exists as text before it is spoken, so it can be checked and logged. Speech-to-speech models skip that step |
| Voice framework | LiveKit Agents 1.9.4, self-hosted LiveKit server 1.14 | Open source; VAD, turn-taking and barge-in built in; the `llm_node` hook puts code between the LLM and TTS |
| VAD and end of turn | Silero VAD + LiveKit turn-detector v1-mini (local, audio-only) | Runs on CPU inside the agent |
| STT | Whisper large-v3-turbo, int8, faster-whisper 1.2 | Same errors as large-v3 on our clips; 4 decoder layers instead of 32; 1.5 GB of GPU memory |
| LLM | Gemma 4 31B bf16 on vLLM 0.22 (OpenAI-compatible) | Open weights with tool calling, so call data stays on the server. Any OpenAI-compatible model can replace it |
| TTS | Kokoro-82M (English), MMS-TTS VITS (Vietnamese) | Kokoro: Apache 2.0, runs on CPU. MMS: the only open model found for Vietnamese (non-commercial, rough voice) |
| Browser access | WebSocket audio bridge (`selfhost/web_phone.py`) | WebRTC ICE failed through port forwarding |

Each choice, with the alternatives considered: [notes/tech_stack.md](notes/tech_stack.md).

## Evaluation and current performance

All numbers come from H200 GPUs shared with other jobs, in December 2026.

### Voice-to-voice latency (LLM: Gemma 4 31B bf16)

`scripts/voice_sim.py` sends a scripted caller's TTS audio through the real pipeline in real
time. The gap is measured from the caller's last speech to Maya's first audio.

| Call | Median gap (max) | Turns without a tool call | Turns with a tool call |
|---|---|---|---|
| English, LiveKit defaults | 3.6 s (5.5 s) | - | - |
| English, tuned | 2.5 s (3.1 s) | 1.0 to 1.1 s | 1.7 to 3.1 s |
| Vietnamese, tuned | 2.4 s (4.4 s) | - | - |

**Where the time goes** (Vietnamese call, medians):
- End of speech to turn committed: 701 ms, of which Whisper is 387 ms.
- LLM first token: 84 ms.
- First whole sentence through the screen: 862 ms.
- MMS-TTS first audio: 851 ms.

The steps overlap, so they don't add up to the gap.

**What the tuning was:**
- Flush each sentence to TTS as soon as it is screened (about 0.3 s).
- Trim TTS leading silence (about 0.35 s).
- VAD silence from 0.55 s to 0.3 s (about 0.25 s).
- Keep the endpoint wait at 0.7 s. At 0.3 s, turns were committed before the last words were
  transcribed, and Maya answered half a sentence.

### Speech recognition ([selfhost/asr_bench](selfhost/asr_bench/RESULTS.md))

Whisper large-v3-turbo, 26 sentences per language. The callers are synthetic: Kokoro and
MMS-TTS voices, not real phone audio.

| Engine | One sentence, median | 160 s of English | GPU memory | Word error rate en / vi / id |
|---|---|---|---|---|
| openai-whisper, fp16 | 136 ms | 15.0 s | 6.4 GB | 0.0% / 11.7% / 8.0% |
| faster-whisper, fp16 | 93 ms | 6.7 s | 2.3 GB | 0.0% / 11.9% / 8.0% |
| faster-whisper, int8 (live) | 127 ms | 6.2 s | 1.5 GB | 0.0% / 11.4% / 8.0% |

faster-whisper is 2.2 to 2.4 times faster on long audio, but only 1.1 to 1.3 times faster on
the single sentences a call is made of. Turbo's decoder is already small.

### τ-Voice, a real-time voice benchmark ([eval/tau_voice](eval/tau_voice/README.md))

τ-Voice is from Sierra and Princeton. A simulated customer phones Maya, and Maya must use tools
and follow a retail policy. A call passes only if the database ends up right and, where the task
asks, Maya told the customer the right facts (graded by a judge LLM). Only the LLM changes between
rows. This is a pilot: 20 retail tasks, clean audio, one run each, with Gemma 4 31B bf16 as the
customer and the judge.

| Maya's LLM | Tasks passed | Database right | First lookup failed | Reply delay, median | Replies cut off |
|---|---|---|---|---|---|
| Gemma 4 31B bf16 | 13/20 | 17/20 | 1/20 calls | 2.80 s | 26% |
| Gemma 4 26B-A4B NVFP4 | 12/20 | 14/20 | 10/20 calls | 2.06 s | 9% |
| Gemma 4 31B NVFP4 | 10/20 | 11/20 | 0/20 calls | 3.36 s | 35% |
| Qwen3.5-9B bf16 | 3/20 | 5/19 | 10/20 calls | 2.87 s | 45% |

- **Hardest part: spelled names and emails.** Whisper mishears spelled letters: "Y-U-S-U-F"
  became "Youssef", "KOVACS" became "KOVDCS", and "um, mia dot garcia" became "ummia.garcia".
  Both 31B models ask the caller to spell the name letter by letter before looking it up, which
  costs turns but almost never fails.
- **The top three are close.** With one run of 20 tasks the gaps are within noise: the 31B bf16
  and the 26B agree on 13 tasks and differ on 7.
- **A right database is not enough.** The 31B bf16 left the database right in 17 tasks but passed
  13. In 3 it said there are 12 t-shirt options (12 are listed, 10 in stock), and in 1 it quoted a
  saving of $40.09 instead of $41.64 (it priced the second-cheapest pet bed).
- **Reply delays are not comparable between rows:** each run shared the machine with other jobs
  by a different amount.
- **Not comparable to the leaderboard,** which uses a GPT-4.1 customer, ElevenLabs voices, all
  278 tasks and a preset with noise and interruptions.
- **Next step: this is the evaluation set for self-improvement.** Maya will learn from her failed
  τ-Voice calls, starting with spelled names and emails. A change is kept only if τ-Voice
  improves and the rules engine and compliance tests still pass, so learning can change how
  Maya talks, never what the rules allow ([roadmap](notes/roadmap.md)).
- **Five harness problems were found and fixed before any number counted.** Each would have made
  one model look worse for reasons unrelated to the model. Two examples: vLLM streaming a Gemma
  tool call as plain text, and vLLM turning prompt caching off for Qwen.

### Offline tests

110 tests run in about 1 s, with no GPU or keys. They cover the rules engine, the policy
screen and the stream filters, plus whole conversations through a real LiveKit `AgentSession`
driven by a scripted LLM.

## Run it

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python -m pytest -q                     # 110 tests, no GPU or keys
.venv/bin/python scripts/text_call.py PRIZE-US    # typed call, needs an OpenAI-compatible LLM
selfhost/run_stack.sh start                       # full voice stack, then open the web phone on :8090
```

Full setup, the web phone, demo accounts and test tickets: [notes/running.md](notes/running.md).

## More

- [Compliance design](notes/compliance.md): the rules engine, identity check, policy screen,
  and US and Vietnam rules.
- [What real-model calls found](notes/findings.md), and the fixes.
- [Cost per minute](notes/cost.md): self-hosted against hosted voice platforms.
- [Roadmap and limitations](notes/roadmap.md).
- [Code map](notes/code_map.md).

## Licences

The code in this repo is under the MIT licence ([LICENSE](LICENSE)). It holds no model weights;
the models keep their own licences:

- Gemma 4: Gemma terms of use.
- Whisper: MIT.
- Kokoro-82M: Apache 2.0.
- MMS-TTS: CC-BY-NC 4.0 (non-commercial).
- LiveKit: Apache 2.0.
