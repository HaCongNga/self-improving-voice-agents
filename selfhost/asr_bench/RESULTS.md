# ASR tests (Whisper large-v3-turbo)

## Speed, memory, accuracy

| Engine | One sentence, median ms (each round) | p90 ms | Long recording, beam 5, ms (en / vi) | GPU memory | Word error rate en / vi / id |
|---|---|---|---|---|---|
| OpenAI whisper, fp16 | 392 / 148 | 861 | 14356 / 24438 | 6,386 MB | 0.0% / 11.7% / 8.0% |
| faster-whisper, fp16 | 130 / 248 | 415 | 6554 / 9206 | 2,284 MB | 0.0% / 11.9% / 8.0% |
| faster-whisper, int8 (live agent) | 142 / 558 | 879 | 6888 / 9067 | 1,486 MB | 0.0% / 11.4% / 8.0% |

Speed-up against OpenAI's code (median of rounds; long = en + vi together):

- faster-whisper, fp16: one sentence 1.43x, long recording 2.46x
- faster-whisper, int8 (live agent): one sentence 0.77x, long recording 2.43x

Long recordings: all clips of a language joined with 0.6 s gaps (159.7 s English, 220.4 s Vietnamese). Times are the best of the runs; one-sentence times are each clip's best of 3, then the median over clips.

## Language left unset (auto-detect), faster-whisper int8

| Language | Detected right | Wrong guesses | WER with auto-detect | WER with language set |
|---|---|---|---|---|
| English | 26/26 | - | 0.0% | 0.0% |
| Vietnamese | 26/26 | - | 11.4% | 11.4% |
| Indonesian | 26/26 | - | 8.0% | 8.0% |

Sentences of 4 words or fewer: 5/5 detected right.

## Background noise, faster-whisper int8 + LiveKit's Silero VAD rule

| Noise | SNR | WER en | WER vi | VAD: false start (en+vi) | VAD: turn ended in 1.5 s |
|---|---|---|---|---|---|
| clean | - | 0.0% | 11.0% | 0/52 | 52/52 |
| pink | 20 dB | 0.0% | 10.5% | 0/52 | 52/52 |
| pink | 10 dB | 0.4% | 12.5% | 0/52 | 52/52 |
| pink | 5 dB | 0.4% | 17.8% | 0/52 | 52/52 |
| pink | 0 dB | 2.0% | 29.6% | 0/52 | 52/52 |
| babble | 20 dB | 0.4% | 10.6% | 35/52 | 51/52 |
| babble | 10 dB | 1.2% | 13.9% | 51/52 | 6/52 |
| babble | 5 dB | 1.4% | 24.4% | 52/52 | 0/52 |
| babble | 0 dB | 12.8% | 110.2% | 51/52 | 1/52 |

Examples at babble 5 dB:
- said: "Yes, this is Jordan."
  heard: "Yes, this is your show."
- said: "My name is Jordan Lee, and my date of birth is March 14, 1988."
  heard: "My name is Jordan Lick, and my date of birth is March 14, 1988."
- said: "The smallest monthly payment is $105 for 12 months, with the final payment being $95.50. Would you like to set that up?"
  heard: "The smallest monthly payment is $105 for 12 months, with the final payment being $95.50. Would you like to set that up?"
- said: "It was a pleasure helping you, Mr. Jackson. Goodbye and good luck!"
  heard: "It was a pleasure helping you, Mr. Jackson. Goodbye and good luck."
- said: "I've sent that link to your phone. We've agreed to a monthly payment of $105 starting this Friday, December 18th. Thank you for your time, and have a good day. Goodbye."
  heard: "I've sent that link to your phone. We've agreed to a monthly payment of $105 starting this Friday, December 18th. Thank you for your time and have a good day. Goodbye."

## Speed again, engines taking turns in one process (use these numbers)

Run 23 Dec 2026, 21:05-21:12 SGT, GPU 5 (H200) shared with another job at 55-77% use. The
separate-process rounds above disagree by 2-4x for one-sentence times because of that job, so
the one-sentence comparison was redone with all three engines in one process, taking turns on
every clip (`speed_interleaved.py`).

| Engine | One sentence, median (p90) | Long recordings, beam 5 (160 s en / 220 s vi) | GPU memory (separate runs) |
|---|---|---|---|
| OpenAI whisper, fp16 | 136 ms (280) | 15.0 s / 24.5 s | 6.4 GB |
| faster-whisper, fp16 | 93 ms (229) | 6.7 s / 11.6 s | 2.3 GB |
| faster-whisper, int8 (live agent) | 127 ms (271) | 6.2 s / 10.1 s | 1.5 GB |

- faster-whisper vs OpenAI's code: 2.2x (fp16) and 2.4x (int8) faster on long recordings;
  1.3x (fp16) and 1.1x (int8) on single sentences, the live agent's case. Not the "up to 4x"
  of faster-whisper's README (measured there on large-v2, whose decoder has 32 layers;
  turbo's has 4).
- Same accuracy: word error rate equal across the three engines.

## Caveats

- The caller is synthetic: every clip is TTS speech (Kokoro for English, MMS-TTS for
  Vietnamese and Indonesian). 6 lines per language are hand-written borrower lines
  (`selfhost/borrower_*.txt`); 20 per language are Maya's replies from development calls
  (Gemma 4 31B). Real voices, accents and phone lines are not tested.
- The babble is synthetic too: 8 TTS talkers (4 English, 4 Vietnamese) reading other replies.
  No dish clatter or music. Pink noise stands in for steady room noise.
- One run, 26 clips per language.
