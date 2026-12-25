# Does the turn model cut in when a caller reads out a number?

[Back to the main page](../../README.md)

Maya ends a caller's turn with Silero VAD plus LiveKit's local turn model (`turn-detector-v1-mini`).
That model hears only the **last 2 s of the caller's audio** (how the voice ends, plus the turn's
length). It never sees the words. Its output is P(turn ended); the English threshold is 0.25.

- Pause under 0.7 s: never the end of the turn.
- Longer pause, P at or above 0.25: Maya answers after about 1 s of silence (0.3 s VAD + 0.7 s).
- Longer pause, P below 0.25: Maya waits up to 3 s.
- Vietnamese has no turn model, so a Vietnamese turn always ends after about 1 s of silence.

`probe_digits.py` makes Kokoro voices read a phone number with 0.8 s gaps and scores every gap.
Run 25 Dec 2026.

| What was said | Male voice (am_michael) | Female voice (af_sarah) |
|---|---|---|
| "I can pay the full amount on Friday." (control) | 0.90, done | 0.83, done |
| "I was going to say that, um, and" (control) | 0.02, wait | 0.04, wait |
| "My number is … oh nine one two … three four five … six seven eight" | 0.52 to 0.60 at each gap: all "done" | 0.28 to 0.72 at each gap: all "done" |
| "… oh … nine … one … two … three", one digit at a time | 3 of 5 gaps "done" | 2 of 5 gaps "done" |

**So the turn model would often let Maya cut in mid-number** when the caller pauses about 1 s
between groups. Each group sounds finished on its own. If she does, the caller's next digits
interrupt her (barge-in) and the LLM gets the number in two pieces.

**Caveat:** Kokoro is not a real caller. Real people often keep their pitch up between digit
groups ("list intonation"), which may score lower. This is a rough check.

**What helps** (not built): a longer wait for the one answer right after Maya asks for a number,
a digit count (a phone number that is too short means "keep listening"), and reading the number
back. In τ-Voice, the customer is told to read every ID as "one, two, three", so the benchmark
includes this case (see [../tau_voice](../tau_voice/README.md)).
