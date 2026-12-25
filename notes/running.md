# Running it

[Back to the main page](../README.md)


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
here: every number in this repo is from the self-hosted stack.

## Demo accounts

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
