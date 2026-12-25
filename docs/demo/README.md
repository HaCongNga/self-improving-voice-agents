# Demo: a call to the English prize line

[Back to the main page](../../README.md)

A real 199-second call, 22 Dec 2026, made from a laptop browser through the web phone
(`selfhost/web_phone.py`). The caller rings the made-up Northwind Lottery, checks a test ticket,
hears the prize and tax, books a claim appointment and asks whether the office is open on
Christmas Eve. Nothing was scripted on the caller's side.

**Models:** Gemma 4 31B bf16 on vLLM (LLM), Whisper large-v3-turbo int8 (STT), Kokoro-82M (TTS),
Silero VAD and LiveKit's local turn model, all on the same server.

![The whole call on the web phone](prize_line_call_en_full.png)

Each line shows the clock time (SGT) when that line finished and the seconds into the call.

## What to look for

- **Digits read one at a time.** The caller reads the ticket code digit by digit; Whisper writes
  "19123388" and the `check_ticket` tool matches it.
- **One answer spoken in four pieces.** "I would say 14." / "PM." / "And." / "And on Thursday."
  came in as four transcripts. Maya drafted a reply after each of the first three pieces
  (pre-emptive generation), and each draft was dropped unspoken when the caller went on. She
  answered once, after the last piece: "Just to confirm, that is Thursday, December 24th at
  14:00."
- **Amounts from code.** The prize, the 24% withholding ($4,799.52) and the net amount
  ($15,200.48) come from the ticket tool and are spoken as fixed lines; the LLM never writes
  them.
- **A question outside the script.** "Is that public holiday? In the USA." also came in two
  pieces and got one answer.

## Timing, from the call log

| Measure | Median | Range |
|---|---|---|
| Caller stops speaking → Maya's first audio (LiveKit's e2e metric, 7 turns) | 1.38 s | 0.94 to 1.68 s |
| LLM request → first token (11 replies) | 70 ms | 61 to 92 ms |
| LLM request → first whole sentence through the screen (11 replies) | 352 ms | 178 to 504 ms |
