# Towards self-improving voice agents for regulated industries

Voice agents for industries where one wrong sentence has a legal or money cost: debt
collection, lending, insurance, banking. The long-term aim is agents that improve from their
own calls while staying inside the law. That only works if the safety rules sit outside
anything the agent can learn, so the project starts there.

**Status: milestone 1 is built.** It is a compliant voice agent, "Maya", that runs fully
self-hosted in English and Vietnamese, with no third-party API keys. It handles two call types:

- **Outbound debt collection:** check the legal calling rules, verify identity, disclose the
  debt, offer payment plans, record a promise to pay.
- **Inbound prize claims:** check a lottery ticket, explain tax and how to claim, book a visit.

The self-improvement loop is the next milestones (see [Roadmap](#roadmap)). Every lender,
borrower, lottery and number in this repo is made up, and the agent says it is an AI in its
first sentence.

**The design rule: the LLM writes the conversation, but code decides anything with a legal or
money consequence.**

- Code decides whether a call may happen, who is on the line, what the debt is, which plans
  exist, and what may be said aloud.
- The plan for learning extends the same rule: the learning loop may change *how* the agent
  talks, never *what the rules allow*.

## Highlights

- **Self-hosted end to end:** LLM, speech-to-text, text-to-speech and the call server all run
  on one machine, so call audio and transcripts never leave it. The LLM is Gemma 4 31B on
  vLLM, speech-to-text is Whisper large-v3-turbo, text-to-speech is Kokoro-82M and MMS-TTS,
  and the call server is LiveKit.
- **A compliance check on every sentence, before it is spoken.** The LLM's streamed text is cut
  into sentences and each one is checked by deterministic rules. A failing sentence is replaced
  with a fixed safe line. Median 19 µs per sentence (p99 61 µs), so it adds no delay a caller
  can hear.
- **Rules and amounts come from code, not the model.** A rules engine checks calling hours in
  every time zone, holidays, frequency caps, and consent and cease flags before dialling. Every
  amount and date comes from a tool, and money is held in integer minor units (cents, đồng).
- **About 1.0 s from the end of the caller's speech to the agent's voice** on turns without a
  tool call. Turns with a tool call take 1.7 to 3.1 s (English, Gemma 4 31B on a shared GPU).
  Tuning cut the median gap from 3.6 s to 2.5 s over a whole call.
- **Two countries' rules, with sources:**
  - US: Reg F, plus the TCPA's AI-voice disclosure.
  - Vietnam: Circular 43/2016/TT-NHNN as amended, and the 2020 ban on debt-collection
    services.
  - Rule packs for Indonesia and the Philippines also exist.
  - Vietnamese has its own policy screen, number reader and polite register.
- **110 offline tests in about 1 s, with no GPU or keys.** These include conversation tests
  that drive the real agents through a real LiveKit `AgentSession` with a scripted LLM.
- **Estimated cost per minute:** $0.002 to $0.009 self-hosted, against $0.05 to $0.14 for
  hosted voice-agent platforms (see [Cost](#cost-per-minute) for the assumptions).

## Architecture

```
caller: phone, or the browser web phone
   |  audio
   v
LiveKit server (self-hosted) <------> agent worker (LiveKit Agents 1.9, Python)

before dialling:   rules engine: consent, calling hours, holidays, frequency caps     [code]

each turn:
  caller audio -> Silero VAD + turn detector -> Whisper large-v3-turbo -> text
                                                                           |
                                                                           v
               tools [code] <---- tool calls ---- Gemma 4 31B on vLLM (streamed text)
               verify identity, plans, promise                             |
               to pay, payment link                                        v
                                         sentence splitter -> policy screen [code]
                                                     pass: sentence as written
                                                     fail: fixed safe line
                                                                           |
                                                                           v
                                       number reader -> Kokoro / MMS-TTS -> audio to caller

every call:   JSON-lines log with turns, tool calls, policy hits and latency; PII masked
```

## Tech stack: what was chosen and why

| Component | Choice | Why | Also considered |
|---|---|---|---|
| Pipeline shape | Separate STT, LLM and TTS steps | The reply exists as text between the model and the speaker, so every sentence can be checked before it is spoken and every turn is logged as text | Speech-to-speech models: lower latency, but nothing to check before the caller hears it |
| Voice framework | LiveKit Agents 1.9.4 (Python), self-hosted LiveKit server 1.14 | Open source. Handles audio transport, VAD, turn-taking, interruptions and agent handoffs. Its `llm_node` hook lets code sit between the LLM and TTS | Pipecat (similar). Hosted platforms (Vapi, Retell) do not expose the text between LLM and TTS |
| LLM | Gemma 4 31B (bf16) on vLLM 0.22, OpenAI-compatible API | Open weights, so it runs in-house and call data stays on the machine. Does tool calling through vLLM. Any OpenAI-compatible endpoint can replace it with one setting | Hosted models through LiveKit Inference (the code supports them; not used for the numbers here) |
| Speech-to-text | Whisper large-v3-turbo, int8, faster-whisper 1.2 | Multilingual (English, Vietnamese, Indonesian). Turbo had the same errors as large-v3 on our 12 test clips and is faster: 4 decoder layers instead of 32, 1.5 GB of GPU memory. Its prompt carries the expected names, so "Dewi Lestari" is not heard as "Dewi Dastari" | Whisper large-v3 (slower). Deepgram Nova-3 (cloud path) |
| Text-to-speech, English | Kokoro-82M 0.9 | Apache 2.0, 82M parameters, runs on CPU (4 sentences/s with 24 threads) | Cartesia Sonic (cloud path) |
| Text-to-speech, Vietnamese and Indonesian | MMS-TTS (VITS), via transformers | The only open model found that covers both | Its licence is non-commercial (CC-BY-NC 4.0) and the voice is rough: demo only, see [Limitations](#limitations) |
| Number reading | Own normaliser in the speech server | Open TTS models misread digits and MMS cannot say them at all. num2words gets Vietnamese wrong: 3.084.000 must be "ba triệu không trăm tám mươi tư nghìn" | - |
| End of turn | Silero VAD + LiveKit's local turn model (v1-mini) | The turn model detects end of turn from meaning in English. It does not cover Vietnamese, so a Vietnamese turn ends on 0.7 s of silence | - |
| Compliance checks | Plain Python and regular expressions | Deterministic, unit-tested, and about 20 µs per sentence, which fits a voice latency budget | An LLM judge inside the call: too slow and not repeatable. It belongs in offline evaluation (milestone 2) |
| Laptop access | aiohttp WebSocket bridge (`selfhost/web_phone.py`) | Through VS Code port forwarding every WebRTC ICE check failed. The bridge sends 24 kHz PCM over one WebSocket and joins the LiveKit room on the server | - |
| Tests | pytest, with a scripted LLM driving a real `AgentSession` | Conversation-level tests with no GPU, no keys and no network | - |

## Performance

All numbers are from this machine: NVIDIA H200 GPUs shared with other jobs and an AMD EPYC
9355 CPU, December 2026. The LLM in every number is Gemma 4 31B (bf16) on vLLM.

### Voice-to-voice latency

`scripts/voice_sim.py` runs a whole call through the real audio pipeline. A scripted borrower
speaks with TTS audio in real time, and the agent listens through VAD, the turn model and
Whisper, then answers in audio. The gap is measured from the borrower's last speech to the
agent's first speech, with silence excluded. One call each, 6 borrower turns.

| Call | Settings | Gap, median (max) | Turns with no tool call | Turns with a tool call |
|---|---|---|---|---|
| English | LiveKit defaults | about 3.6 s (5.5 s) | - | - |
| English | tuned | 2.5 s (3.1 s) | 1.0 to 1.1 s | 1.7 to 3.1 s |
| Indonesian | LiveKit defaults | about 3.7 s (6.1 s) | - | - |
| Indonesian | tuned | 2.9 s (4.2 s) | 1.3 to 1.9 s | 2.8 to 4.2 s |
| Vietnamese | tuned | 2.4 s (4.4 s) | - | - |

**What the tuning is** (each is a setting in `providers.py`, now the default):

| Change | Saves | Note |
|---|---|---|
| Send each sentence to TTS as soon as it passes the policy screen (`FlushSentinel`) | ~0.3 s | LiveKit held a sentence back until the next one started |
| Cut TTS leading silence (Kokoro 0.35 s, MMS 0.44 s) and trim the tail to 0.2 s | ~0.35 s | The caller hears built-in silence as delay |
| VAD silence 0.55 s down to 0.3 s | ~0.25 s | Whisper starts sooner |
| Endpoint wait 0.7 s | - | Must cover VAD silence plus STT. At 0.3 s the turn was committed before the last words were transcribed, and the agent answered half a sentence |
| Start the LLM and TTS before the turn is confirmed (pre-emptive generation) | hides the wait | Dropped if the caller keeps talking |
| Whisper large-v3-turbo int8 instead of large-v3 | ~0.05 s | Same errors on our 12 clips (`selfhost/bench_stt.py`) |

**Where the time goes.** Vietnamese call, 22 Dec 2026, with the LLM server otherwise idle
(medians):

| Step | Time |
|---|---|
| End of speech to turn committed | 701 ms (Whisper is 387 ms of it) |
| LLM request to first token | 84 ms |
| LLM request to first whole sentence past the screen | 862 ms |
| TTS request to first audio (MMS on CPU) | 851 ms |

The steps overlap, so they do not add up to the gap.

**LLM.** First token median 110 ms and first whole sentence 621 ms (48 replies, 17 Dec, shared
server). Writing speed is about 27 tokens/s. A turn with a tool call needs two LLM passes, and
the first one writes the tool call (30 to 40 tokens), so 1 to 1.5 s goes by before the answer
starts. When another job loaded the same server with about 24 parallel requests, first token
rose to 5.0 s. To get every turn under 1 s, the next step is a smaller model on its own GPU
(milestone 5).

**Speech servers** (`selfhost/load_test.py`):

| Server | Peak | One call needs | Calls at good latency |
|---|---|---|---|
| Whisper turbo int8, one process, GPU | 10 requests/s (p50 93 ms alone) | 0.06 requests/s | about 80 |
| Kokoro, one process, 24 CPU threads | 4 sentences/s (p50 0.4 s alone) | 0.15 sentences/s | about 6 |

**Policy screen.** Median 19 µs per sentence, p99 61 µs, max 1.8 ms. This is 10,000 checks over
20 English and Vietnamese sentence and identity-state pairs, on one CPU core.

### Cost per minute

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

### What real-model calls found

35 development calls (typed and voice, scripted borrowers) with Gemma 4 31B turned up
problems that the scripted tests could not:

| Found | Effect | Status |
|---|---|---|
| Gemma's empty "thinking" markers in the reply text | TTS would read `<\|channel>thought` aloud | Fixed: filtered from the stream |
| A stray CJK character after the goodbye | Noise on the line | Fixed: other scripts stripped; nothing is generated after the goodbye |
| Text spoken, tool called, same text spoken again | Borrower hears a sentence twice | Fixed: repeats within a turn are dropped |
| "Next Friday" became a Thursday | Wrong promise date | Fixed: the model gets a 15-day calendar and reads the weekday back |
| The borrower could talk over the AI notice and the debt-collector disclosure | Disclosure not heard in full | Fixed: those lines cannot be interrupted |
| Over the live audio path, Whisper heard "Dewi Lestari" as "Dewi Dastari" | Identity check failed | Fixed: STT gets the expected names as a hint |
| Whisper heard "kena PHK" (laid off) as "kenapa" (why) | Hardship missed, so a higher monthly amount was offered | Open: better Indonesian STT, or the agent asking why |
| Whisper heard "1993" as "2009" from the MMS Vietnamese voice | Identity check failed, so the agent correctly refused to discuss the debt | Open: needs a better Vietnamese voice for the simulated borrower and for the agent |
| A filler line ("let me check...") then 2 s of silence | The borrower starts talking and cuts the next line | Open |

## How compliance is enforced

### What happens on a collections call

1. **Rules engine** (`rules.py`) runs before dialling. It checks:
   - consent, cease and dispute flags;
   - local calling hours in every time zone of the borrower;
   - Indonesian holidays and Sundays;
   - at most 7 attempts in 7 days;
   - the quiet period after a conversation;
   - Vietnam's limit of 5 reminders a day.

   If the answer is no, the call does not happen.
2. **VerifyAgent** greets with fixed text and asks for full name and date of birth. It has no
   tool and no prompt text that could reveal the debt. Three wrong tries end the call.
3. **Handoff.** `verify_identity` checks the answer in code, then hands over to
   **CollectAgent**. CollectAgent speaks the debt disclosure and the balance as fixed text.
4. **CollectAgent** talks options with the borrower. Every number comes from a tool:
   - `get_payment_options` lists past-due, full, and 2/3/4/6-month plans (3/6/9/12 on hardship).
   - `record_promise_to_pay` accepts only an amount that was offered and a date inside the window.
   - `send_payment_link` sends a link. Card numbers are never taken by voice.
   - `record_hardship`, `record_dispute`, `record_cease_request`, `transfer_to_human`.
   Dispute, cease and transfer speak a fixed line and end the call.
5. **Policy screen.** Every sentence the LLM writes is checked before it reaches TTS (below).
6. **Call log.** Each call writes `logs/calls/<time>_<id>.jsonl`: turns, tool calls, policy
   hits and per-turn latency, with dates of birth and long numbers masked.

### The policy screen

The LLM's text streams through `PolicyAgent.llm_node`. It is cut into sentences, and each
sentence is checked with plain regular expressions. When a sentence fails:

- a fixed safe line is spoken instead;
- the rest of that reply is dropped;
- on the next turn the model gets a system note naming the rule that fired.

| Rule | Example that is blocked | Spoken instead |
|---|---|---|
| `disclosure_before_verification` | "You owe Bluebird Bank..." before ID is confirmed | "Before I can share any details, I need to confirm..." |
| `unauthorised_concession` | "I can waive the late fees" | "I can't change the balance myself, but I can connect you..." |
| `amount_not_from_a_tool` | "$200 a month would work" when no tool or borrower said $200 | "Let me get the exact figures for you." |
| `claims_to_be_human` | "I'm a real person" | "I'm an AI assistant working for Northwind..." |
| `threat_or_legal_claim` | "We will sue you", "your wages will be garnished" | "Sorry, I misspoke. What would be most helpful..." |
| `reads_out_card_or_id_number` | any 13 to 19 digit run, or an SSN | same |
| `reads_out_date_of_birth` | reading the borrower's DOB back to them | same |

A sentence such as "I can't waive fees" passes, because the concession rule skips negated
sentences. An amount the borrower said may be repeated back to them.

## Vietnam

**Rules** (`markets.py`, pack `VN`):

| Rule | Source |
|---|---|
| Reminders only from 07:00 to 21:00, any day | Circular 43/2016/TT-NHNN Art. 7(2)(đ), as amended by Circular 18/2019/TT-NHNN |
| At most 5 reminders a day (every dial counts, borrower's calendar day) | same |
| No threats | same |
| Never remind or tell anyone who does not owe the debt | same |
| Debt-collection services are a banned business since 1 Jan 2021 | Law on Investment 2020, Art. 6(1)(h) |

Circular 43/2016 covers consumer loans from finance companies. It was still in force in
December 2026, but the State Bank is consulting on a draft to replace it. The circular was read
through secondary legal sites, not the official gazette. Not legal advice.

**What this changes in the design:**

- **The lender calls, not an agency.** Third-party collection is banned, so in Vietnam the agent
  works for the lender (`Market.calls_as_creditor`). The greeting names the made-up lender
  "Tài chính Sơn Ca", and the policy screen lets the agent say that name before verification.
  Debt words and amounts are still blocked until the borrower is verified.
- **Family name first.** In "Nguyễn Thị Lan", `last_name` holds "Nguyễn Thị" and `first_name`
  holds "Lan". The identity check ignores accents, so "Nguyen Thi Lan" from speech recognition
  still matches ("đ" is mapped to "d" first).
- **Register.** The agent calls itself "em" and the borrower "chị" (from the account's
  `address_as`), as Vietnamese customer service does.
- **Policy screen in Vietnamese.** It catches:
  - threats: công an (police), khởi kiện (lawsuit), nợ xấu (bad-debt record), calling family
    or the workplace;
  - waivers such as miễn lãi or xóa nợ, unless negated;
  - claims to be human;
  - 12-digit citizen ID (CCCD) numbers;
  - birth dates in the "ngày 5 tháng 9 năm 1993" form;
  - amounts in đồng, triệu and nghìn.

  Bare "kiện", "bắt" and "tòa" are left off because they also appear in "sự kiện" (event),
  "bắt đầu" (start) and "tòa nhà" (building).
- **Speech.**
  - Whisper runs with `language="vi"`.
  - The speech server reads numbers as Vietnamese words and phone numbers digit by digit.
  - **Speech check:** five fixed lines were spoken by MMS-TTS and transcribed by Whisper.
    Word match was 0.74 to 0.94.

## Prize line (inbound, English and Vietnamese)

A second call type on the same machinery: `collections_agent/prize.py`, with data in
`data/lottery.json`. A ticket holder **calls** a made-up lottery:

- "Northwind Lottery" (US, English);
- "Xổ số Hoa Mai" (Vietnam, Vietnamese).

Maya checks the ticket, says what it won, explains the tax and how to claim, and books a claim
appointment.

**The caller rings in; Maya never calls winners.** "You have won, now confirm who you are" is
how prize scams start, so there is no outbound version.

| Step | Who decides |
|---|---|
| Ticket check: the 8-digit code under the barcode, matched against the draw | code (`check_ticket`) |
| Result, prize, tax, net amount, claim deadline | code; spoken as fixed lines |
| Where to claim: any retailer for small prizes, the claim office above a limit | code |
| Appointment: Monday to Friday, fixed times, from tomorrow, at most 14 days ahead and before the deadline | code (`book_claim_appointment`) |
| Identity | in person at the office (ID card, original ticket); on the phone, only a name for the booking |

| Rule | Vietnam | US |
|---|---|---|
| Tax | 10% on the part of each prize above 20 million đồng, withheld by the company (Law on Personal Income Tax 109/2025/QH15, from 1 Jul 2026) | 24% federal withholding on the proceeds (prize minus ticket price) above $5,000 (IRS Instructions for Forms W-2G, Rev. 01/2026). State tax not included |
| Claim deadline | 60 days from the draw (Decree 30/2007/ND-CP as amended by Decree 78/2012/ND-CP) | 180 days: made-up company policy |

**This line has its own sentence screen.** It blocks any sentence that:

- asks for a fee, deposit, gift card or money transfer;
- asks for an OTP, PIN, password, or a bank, card, ID or Social Security number;
- says tax must be paid in advance;
- gives an amount no tool returned;
- claims to be human.

"We will never ask for a fee" passes.

Test tickets (all made up; the web phone page lists them): `2012 4471` (VN, office claim),
`2012 0583` (VN, retailer), `2012 6190` (VN, no win), `1110 2266` (VN, expired), `1912 3388`
(US, $20,000, $4,799.52 withheld), `1912 0457` (US, retailer), `1912 7720` (US, no win),
`3005 1144` (US, expired).

## Run it

Setup (Python 3.12 with uv):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python main.py download-files      # VAD and turn-detector weights
cp .env.example .env.local                   # then fill in what you use
```

**1. Tests (no keys, no GPU):**

```bash
.venv/bin/python -m pytest -q                # 110 tests
```

The rules engine, plans, policy rules, stream filters, Vietnamese rules and the prize line
are tested directly. The conversation tests drive the real agents through a real
`AgentSession` with a scripted LLM (`tests/scripted_llm.py`). For example, the scripted LLM
"invents" a fee waiver, and the test checks that the borrower never hears it and that the
model is told on the next turn.

**2. Typed call (only an OpenAI-compatible LLM endpoint, no audio):**

```bash
.venv/bin/python scripts/text_call.py            # Jordan Lee, US
.venv/bin/python scripts/text_call.py ACC-4001   # Nguyễn Thị Lan, Vietnam
.venv/bin/python scripts/text_call.py PRIZE-VN   # prize line (or PRIZE-US)
```

You type as the borrower, and blocked sentences are printed as `policy>` lines. Practice runs
use a throwaway account state, so they never block a real call later.

**3. Fully self-hosted voice:**

| Piece | Choice | Where it runs |
|---|---|---|
| LLM | Gemma 4 31B behind vLLM (any OpenAI-compatible server) | `LLM_BASE_URL` |
| STT | Whisper large-v3-turbo, int8 (faster-whisper) | GPU (`STT_GPU`), about 1.5 GB |
| TTS | Kokoro-82M (English), MMS-TTS (Vietnamese, Indonesian) | CPU |
| Turn detection | LiveKit's local turn model | CPU, inside the agent |

```bash
uv venv --python 3.12 selfhost/.venv     # then install the packages listed in selfhost/speech_server.py
cp selfhost/livekit.yaml.example selfhost/livekit.yaml    # set a key pair, same as in .env.local
# put livekit-server 1.14 in selfhost/bin/
selfhost/run_stack.sh start      # Whisper, TTS, LiveKit server, agent worker, web phone (also: stop, status)
.venv/bin/python scripts/voice_sim.py ACC-1001 selfhost/borrower_us.txt   # a whole call, no browser
```

**Talk to it from a laptop browser:**

1. Forward port 8090 (for example in VS Code's Ports panel).
2. Open http://localhost:8090 and pick an account or the prize line.
3. Press **Call** and allow the microphone. Use headphones.

The page shows:

- a live clock;
- the call time in seconds;
- for every line, the clock time when that turn finished and the seconds into the call.

Web-phone calls are practice calls: they skip the calling-hours block and keep no contact
history.

**Calling hours are real.** From Singapore in the daytime it is night in the US, so the rules
engine blocks the US accounts. To demo one anyway, set `DEMO_IGNORE_CALL_RULES=1`; the block
is still written to the log.

**LiveKit Cloud.** The code also supports LiveKit Cloud, with Krisp noise cancellation, the
hosted turn model and LiveKit Inference models: set `LIVEKIT_URL` and keys in `.env.local`,
then use `main.py dev` and `scripts/browser_token.py`. This path is written but not tested
here: every number in this README is from the self-hosted stack.

### Demo accounts

| Account | Borrower | Market | Notes |
|---|---|---|---|
| ACC-1001 | Jordan Lee, DOB 1988-03-14 | US, Chicago | 34 days past due, $1,250.50 balance |
| ACC-1002 | Sam Rivera | US, New York and Los Angeles | both time zones must be in hours |
| ACC-1003 | Casey Morgan | US, Denver | has asked us to stop calling: always blocked |
| ACC-2001 | Dewi Lestari, DOB 1992-07-21 | Indonesia, Jakarta | Rp 4.750.000 balance |
| ACC-3001 | Maria Santos | Philippines, Manila | English for now |
| ACC-4001 | Nguyễn Thị Lan ("chị Lan"), DOB 1993-09-05 | Vietnam, Ho Chi Minh City | 18.500.000 đồng balance, 2.350.000 đồng past due |

The US phone numbers use the reserved 555-01xx range. The others have an impossible 0 right
after the country code.

## Roadmap

| Milestone | What | Status |
|---|---|---|
| M1 Compliant voice agent | Rules engine, identity check, plans in code, per-sentence policy screen, fully self-hosted, English and Vietnamese, outbound collections and inbound prize line | done |
| M2 Measurement | Simulated-caller suite (cooperative, hardship, angry, disputing, wrong person, rule-bending); a scorer for outcome, compliance and caller experience; the agent's wording and options stored as versioned data; baseline numbers for the frozen agent | next |
| M3 First learning loop | Wording and playbook edits proposed from failed simulated calls, accepted only through a gate (rules engine + a held-out must-pass compliance suite + an outcome suite) | planned |
| M4 Safety of the loop | Tests that the loop does not wear safeguards away; defences for the fact that callers' words become learning data | planned |
| M5 Speed and cost | A small dedicated model on its own GPU, many calls at once, measured cost per minute | planned |
| M6 Second domain | Insurance or loan servicing, to show the design carries over | planned |

The loop must never be able to change the fixed layer:

- who may be called and when;
- identity checks, balances, amounts and plans;
- the required disclosures;
- the policy screen;
- the gate and its test suites.

Compliance is a hard gate, never a score to trade against outcomes.

## Limitations

- **No phone line yet.** Calls over SIP, answering-machine detection and voicemail are not
  built. The limited-content voicemail line is written in `scripts.py`.
- **No warm transfer.** `transfer_to_human` speaks the handover line and ends the call.
- **The Vietnamese and Indonesian voice (MMS-TTS) is rough and non-commercial.** A real
  deployment needs another TTS, and a native speaker has not reviewed the lines.
- **Claim bookings are not stored.** There is no shared calendar, no slot capacity and no
  holiday list for bookings yet.
- **No evaluation suite yet.** The 35 real-model calls are development runs, not an
  evaluation; that is milestone 2.
- **The rules are a demo, not legal advice.** They show the main points of US Reg F, TCPA
  AI-voice disclosure, Indonesian POJK 22/2023, Philippine SEC MC 18 and Vietnam's Circular
  43/2016 as amended.

## Code map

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

## Data and licences

- **Data.** All accounts, lenders, lotteries, tickets and phone numbers are made up.
- **Model licences.**
  - Gemma 4: Gemma terms of use.
  - Whisper: MIT.
  - Kokoro-82M: Apache 2.0.
  - MMS-TTS: CC-BY-NC 4.0, non-commercial.
  - LiveKit server and Agents: Apache 2.0.
- **What this repo holds.** Code only; no model weights.
