# ASR tests (Whisper large-v3-turbo)

## Speed, memory, accuracy

| Engine | One sentence, median ms (each round) | p90 ms | Long recording, beam 5, ms (en / vi) | GPU memory | Word error rate en / vi / id |
|---|---|---|---|---|---|
| OpenAI whisper, fp16 | 376 | 1472 | 2669 / 9385 | 5,744 MB | 0.0% / 14.1% / 3.4% |
| faster-whisper, fp16 | 116 | 540 | 970 / 1524 | 2,284 MB | 0.0% / 14.1% / 3.4% |
| faster-whisper, int8 (live agent) | 285 | 749 | 327 / 3066 | 1,454 MB | 0.0% / 14.1% / 3.4% |

Speed-up against OpenAI's code (median of rounds; long = en + vi together):

- faster-whisper, fp16: one sentence 3.22x, long recording 4.83x
- faster-whisper, int8 (live agent): one sentence 1.32x, long recording 3.55x

Long recordings: all clips of a language joined with 0.6 s gaps (12.4 s English, 20.8 s Vietnamese). Times are the best of the runs; one-sentence times are each clip's best of 3, then the median over clips.

## Language left unset (auto-detect), faster-whisper int8

| Language | Detected right | Wrong guesses | WER with auto-detect | WER with language set |
|---|---|---|---|---|
| English | 2/2 | - | 0.0% | 0.0% |
| Vietnamese | 2/2 | - | 14.1% | 14.1% |
| Indonesian | 2/2 | - | 3.4% | 3.4% |

Sentences of 4 words or fewer: 1/1 detected right.

## Background noise, faster-whisper int8 + LiveKit's Silero VAD rule

| Noise | SNR | WER en | WER vi | VAD: false start (en+vi) | VAD: turn ended in 1.5 s |
|---|---|---|---|---|---|
| clean | - | 0.0% | 15.6% | - | - |
| babble | 20 dB | 0.0% | 0.0% | - | - |
| babble | 10 dB | 0.0% | 0.0% | - | - |
| babble | 5 dB | 50.0% | 0.0% | - | - |
| babble | 0 dB | 25.0% | 0.0% | - | - |

Examples at babble 5 dB:
- said: "Yes, this is Jordan."
  heard: "Yes, this is your show."
