# τ-Voice with Maya's voice stack

[Back to the main page](../../README.md)

[τ-Voice](https://arxiv.org/abs/2603.13686) (Sierra and Princeton) is a voice benchmark: a simulated
customer phones the agent and talks to it in real time, the agent must use tools and follow a
company policy, and a call counts only if the database ends up right and, where the task asks,
the agent told the customer the right facts (written checks, graded by a judge LLM).
Audio moves in 200 ms ticks at 8 kHz μ-law, as on a phone line.

This folder plugs Maya in as a τ-Voice agent. Only the LLM changes between runs; the rest is
Maya's real pipeline: Silero VAD, LiveKit's turn model, Whisper large-v3-turbo, the sentence
path, Kokoro-82M, inside a real LiveKit `AgentSession`.

## Pilot results (retail, 20 tasks)

Retail tasks 0-19, preset `control` (no customer interruptions or noise), 4 calls at a time,
one run each, 25-26 Dec 2026. Customer and judge: **Gemma 4 31B bf16** for every agent model.
The customer speaks with Kokoro voices.

| Agent LLM (Maya) | Tasks passed (pass^1) | Database right | Read / write tool calls right | Customer had to ask "are you still there?" | Replies cut off | Reply delay, median (p90) | LLM first token, median |
|---|---|---|---|---|---|---|---|
| Gemma 4 31B bf16 | **13/20 (0.65)** | 17/20 | 75% / 83% | 1/20 calls | 26% | 2.80 s (6.54 s) | 0.90 s |
| Gemma 4 26B-A4B NVFP4 | 12/20 (0.60) | 14/20 | 74% / 78% | 0/20 calls | 9% | 2.06 s (4.95 s) | 0.58 s |
| Gemma 4 31B NVFP4 | 10/20 (0.50) | 11/20 | 77% / 61% | 5/20 calls | 35% | 3.36 s (7.48 s) | 1.09 s |
| Qwen3.5-9B bf16 | 3/20 (0.15) | 5/19 | 58% / 20% | 4/20 calls | 45% | 2.87 s (5.27 s) | 1.57 s |

**One run of 20 tasks cannot separate the top three.** Per task, the 31B bf16 and the 26B both
pass 9 and both fail 4; 4 pass only with the 31B bf16 and 3 only with the 26B. The two 31B
versions differ on 9 tasks (6 only bf16, 3 only NVFP4), so the NVFP4 gap may be a quantization
cost or may be noise.

Reply delay is LiveKit's own measure: from the end of the customer's speech to Maya's first
audio. Every run shared the machine with other jobs, by a different amount each time (the 31B
bf16 had its GPU to itself; the 31B NVFP4 shared one with another job), so **compare delays
within a run, not between rows.** Some of the 31B's extra delay is the model: it is dense, while
the 26B-A4B uses about 4B parameters per token.

Every Maya server runs with the same settings (`serve_model.sh`, no reasoning parser) and Google's
current Gemma 4 chat template (2026-07-09). The customer's server uses the checkpoint's older
template, which renders 89 of the 343 Maya prompts in the 26B run differently (it leaves Maya's turn open when
the customer speaks right after a tool result), so the 31B bf16 ran as Maya on a server of its
own, not on the customer's. The older template does not reach the results through the
customer or the judge: the customer has no tools, so the tool-result bug cannot occur, and the
judge's one-message prompt renders the same under both. The only difference left is when the
customer speaks twice with no reply between (the older template puts a stray end-of-turn mark
between the two), the same for every row. With the 31B bf16, Maya, the customer and the judge
are the same model, which may flatter it.

**The biggest speech problem: spelled names and emails.** Every task starts with finding the
customer by name and zip code, or by email, which the customer spells out. With the 26B and the
Qwen, Maya's first lookup failed in 10 of 20 calls because a spelled name or email was misheard:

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

**Both 31B models get around it.** They ask the customer to spell the name letter by letter and
look it up only once the spelling is clean: the first lookup failed in 1 of 20 calls (bf16, 2 of
its 20 lookups failed) and 0 of 20 (NVFP4). It costs turns. In one 31B NVFP4 call Whisper heard
"OYUSUFROSSI", Maya asked again, heard "YUSUF ... R OSSI", asked again (the customer: "I just
did"), and then found the account with "YUSUF ROSSI".

**Model errors** (read from the calls with `show_call.py`):

- **Gemma 4 31B bf16:** the database was right in 17 tasks, but 4 of them failed a written check.
  In 3 the customer asked how many t-shirt options there are: the tool lists 12 variants, 10 of
  them in stock, and Maya said 12 (the check wants 10). In 1 it quoted a saving of $40.09 instead
  of $41.64: it priced the second-cheapest pet bed ($182.48) instead of the cheapest in stock
  ($180.93). The database was still right there because the policy allows only one action on
  that order and the expected one is the return, which Maya did; her exchange after it was
  refused and changed nothing. We checked the judge against the tool outputs: it was right in
  all 4.
- **Gemma 4 31B NVFP4:** in 9 tasks the database was wrong. Its replies were the slowest
  (median 3.36 s, on a GPU shared with another job); the customer asked if Maya was still there
  in 5 calls and talked over 35% of her replies.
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

**Not run yet:** the airline and telecom domains, the presets with noise and interruptions
(`control_audio`, `control_behavior`, `regular`), and more than one run per task.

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
