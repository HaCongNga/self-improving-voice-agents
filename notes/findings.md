# What real-model calls found

[Back to the main page](../README.md)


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
