# Roadmap and limitations

[Back to the main page](../README.md)

## Roadmap

| Milestone | What | Status |
|---|---|---|
| M1 Compliant voice agent | Rules engine, identity check, plans in code, per-sentence policy screen, fully self-hosted, English and Vietnamese, outbound collections and inbound prize line | done |
| M2 Measurement | τ-Voice as the outcome evaluation set, run through the live voice pipeline (harness and 20-task pilot done: [eval/tau_voice](../eval/tau_voice/README.md)); a must-pass compliance suite of simulated collections callers (cooperative, hardship, angry, disputing, wrong person, rule-bending); the agent's wording and options stored as versioned data; baseline numbers for the frozen agent | in progress |
| M3 First learning loop | Edits to wording and playbook proposed from failed τ-Voice calls, starting with spelled names and emails. An edit is accepted only through a gate: the rules engine and a held-out must-pass compliance suite must still pass, and τ-Voice must improve | next |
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
