# τ-Voice with Maya's voice stack

[Back to the main page](../../README.md)

[τ-Voice](https://arxiv.org/abs/2603.13686) (Sierra and Princeton) is a voice benchmark: a simulated
customer phones the agent and talks to it in real time, the agent must use tools and follow a
company policy, and a call counts only if the database ends up right (plus any written checks).
Audio moves in 200 ms ticks at 8 kHz μ-law, as on a phone line.

This folder plugs Maya in as a τ-Voice agent. Only the LLM changes between runs; the rest is
Maya's real pipeline: Silero VAD, LiveKit's turn model, Whisper large-v3-turbo, the sentence
path, Kokoro-82M, inside a real LiveKit `AgentSession`.

## Pilot results (retail, 20 tasks)

Retail tasks 0-19, preset `control` (no customer interruptions or noise), 4 calls at a time,
one run each, 25 Dec 2026. Customer and judge: **Gemma 4 31B bf16** for every agent model.
The customer speaks with Kokoro voices.

| Agent LLM (Maya) | Tasks passed (pass^1) | Database right | Read / write tool calls right | Customer had to ask "are you still there?" | Replies cut off | Reply delay, median (p90) | LLM first token, median |
|---|---|---|---|---|---|---|---|
| Gemma 4 26B-A4B NVFP4 | **12/20 (0.60)** | 14/20 | 74% / 78% | 0/20 calls | 9% | 2.06 s (4.95 s) | 0.58 s |
| Qwen3.5-9B bf16 | 3/20 (0.15) | 5/19 | 58% / 20% | 4/20 calls | 45% | 2.87 s (5.27 s) | 1.57 s |

Reply delay is LiveKit's own measure: from the end of the customer's speech to Maya's first
audio. Both models ran on one shared H200 that other jobs kept busy.

**The biggest speech problem: spelled names and emails.** Every task starts with finding the
customer by name and zip code, or by email, which the customer spells out. In 10 of 20 calls,
for both models, Maya's first lookup failed because a spelled name or email was misheard:

| Customer said | Lookup Maya sent |
|---|---|
| Y-U-S-U-F, R-O-S-S-I | "Yousaf" / "Youssef" / "Yusus" Rossi, "Yusuf Ross", "YUSUFR OSSI" |
| M-E-I, K-O-V-A-C-S | "Amei Covax", "Mei Kovdcs", "MEI COVAX" |
| mia dot garcia 2723 at example dot com | "ummia.garcia2723@example.com", "amia.garcia2723@example.com" |

All of these are Whisper's, and the LLM passes them on as heard:
- It glues a filler onto the spelled word: "uh, Mei" becomes "A-M-E-I", and "um, mia" becomes
  "ummia.garcia2723".
- It hears letters wrong: "KOVDCS".
- It splits a spelled run at the wrong letter: "YUSUFR OSSI".

Maya's own calls
avoid much of this with a name hint in Whisper's prompt (the expected caller's name). τ-Voice
gives no such hint, which is the realistic case for an inbound call. Gemma 4 26B more often
recovered by asking the customer to spell again; 20 of its 38 lookups failed, against 15 of
Qwen's 33.

**Model errors** (read from the calls with `show_call.py`):

- **Gemma 4 26B-A4B NVFP4:** in two tasks the database was right but a written check failed. In
  one it gave the wrong count of t-shirt options (the check wants 10 in stock); in the other it
  did not state the $41.64 price difference. In the other six failed tasks the final database
  was wrong.
- **Qwen3.5-9B:** it often says "Let me look up your user ID" and ends its turn without calling
  the tool. The customer waits, asks if Maya is still there, and the call drifts. It also
  speaks before almost every tool call, so the customer cuts in far more often (45% of replies).

**Not comparable to the τ-Voice leaderboard.** The leaderboard uses GPT-4.1 as the customer,
ElevenLabs voices, all 278 tasks and a harder preset. For reference only, its retail scores are
44.7% (gpt-realtime-1.5), 38.6% (xAI realtime) and 29.8% (Gemini Live 2.5 Flash). A fair
comparison needs the same customer, which needs paid keys. Within this table the comparison is
fair: same tasks, customer, judge, voices and pipeline.

**Not run yet:** Gemma 4 31B bf16 and 31B NVFP4 as Maya, the airline and telecom domains, the
presets with interruptions and noise, and more than one run per task. When the 31B bf16 is
tested as Maya, the customer is the same model.

## Five harness problems found before any number counted

Each one would have made a model look worse for a reason that has nothing to do with the model.

| Problem | What it looked like | Fix |
|---|---|---|
| Barge-in stall: after an interruption, the audio output reported only the segments that had started as finished | Maya went silent after her first tool call: LiveKit waited 5 s per interruption ("speech not done in time") | Report every queued segment as finished, and drop late frames of a cancelled segment |
| vLLM 0.22.1's Gemma 4 reasoning parser, with thinking off, hands a **streamed** reply to the tool parser only after an end-of-thinking token | When Gemma went straight to a tool call, the call streamed out as text and Maya read "call:get_order_details{...}" aloud (2 of 4 check calls). The same turn parses fine without streaming (`replay_turn.py`) | Serve without `--reasoning-parser`; Maya's text filter drops stray thinking blocks |
| Qwen's official chat template rejects a system message that is not first | LiveKit adds a system note mid-call when the caller talked over a tool result; every Qwen call stalled there (52 errors in 20 calls) | One-line template change: render the note in place, as Gemma's template does (`qwen3.5-9b.midsystem.patch`) |
| vLLM turns prefix caching off by default for hybrid models such as Qwen3.5 | Cache hit rate 0% (Gemma: 95%), each turn re-read the whole prompt, replies came too late and customers hung up | `--enable-prefix-caching`, checked with `speed_check.py` before every run |
| The customer model's empty thinking blocks reached its TTS | The customer said "channel thought" aloud | Strip thinking blocks from customer replies (`TAU2_STRIP_THINKING=1`) |

## How to run it

1. Get τ-Voice and apply the patch (adds the `maya` provider, Kokoro voices for the customer, a
   selectable judge, and thinking-block stripping):

   ```bash
   git clone -b dev/tau3 https://github.com/sierra-research/tau2-bench eval/tau_voice/tau2-bench
   cd eval/tau_voice/tau2-bench && git checkout 17e07b1 && git apply ../tau2_maya.patch
   ```

   Install it in its own environment (see its README), plus this repo's `collections_agent`
   dependencies. The adapter is `src/tau2/voice/audio_native/maya/discrete_time_adapter.py`.
2. Start Maya's speech servers (`selfhost/run_stack.sh start`; STT and TTS URLs come from
   `.env.local`) and the models: `serve_model.sh` for the agent model, any OpenAI-compatible
   server for the customer and the judge.
3. Check the agent server is fast enough: `TAU2_DIR=... python speed_check.py URL MODEL` (the
   second call should be well under the first).
4. Run: `USER_URL=... USER_MODEL=... JUDGE_URL=... JUDGE_MODEL=... ./run_pilot.sh NAME AGENT_URL AGENT_MODEL`.
   Results land in `tau2-bench/data/simulations/NAME/`; per call, Maya's LiveKit log and chat
   history with per-turn latency land in `calls/NAME/`.
5. Read them: `python show_call.py calls/NAME/<call>.history.json` (one call, turn by turn) and
   `python latency.py calls/NAME` (reply delay, first token, TTS first audio, end-of-turn wait).

**Settings fixed for every run:** agent and customer temperature 0, customer replies capped at
1024 tokens, thinking off everywhere, no hallucination re-runs, judge temperature 0 in JSON mode.
`run_tau.sh` refuses to start without a judge, so τ's paid default judge is never called.
