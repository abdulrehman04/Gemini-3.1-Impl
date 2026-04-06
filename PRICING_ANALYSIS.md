# Gemini 3.1 Flash Live — Pricing Analysis

## Published Rates

Google publishes two pricing formats for Gemini 3.1 Flash Live:

| | Per 1M Tokens | Per Minute |
|---|---|---|
| Audio Input | $3.00 | $0.005/min |
| Audio Output | $12.00 | $0.018/min |
| Text Input | $0.75 | — |
| Text Output | $4.50 | — |

The per-minute rate is a simplified view. The per-token rate is what Google actually charges. This analysis determines how these two methods compare in practice.

## Test Setup

We built a Python client that connects to the Gemini 3.1 Flash Live API via WebSocket. The client:

- Captures microphone audio (16kHz, 16-bit PCM)
- Uses **Silero VAD** (ONNX) for client-side voice activity detection
- Streams audio to Gemini and plays back model audio responses
- Captures API-reported token counts (broken down by modality: audio/text, input/output)
- Calculates cost using both methods: API tokens and duration-based flat rate
- Logs full session data including token snapshots over time

The client supports two VAD modes:
- **Client VAD** — Silero VAD filters silence locally; only speech audio is sent to the server. Server-side VAD is disabled; turn-taking is managed via `activity_start`/`activity_end` signals.
- **Server VAD** — All audio (speech + silence) is sent to the server. Google's built-in VAD handles turn-taking.

Context window compression (sliding window, 10K target tokens) was enabled to allow sessions beyond the default 15-minute limit.

## Experiment 1: Client VAD vs Server VAD

**Question:** Does client-side VAD save money by not sending silence?

We ran two pairs of tests — 2-minute and 5-minute sessions — one with each VAD mode:

### 2-Minute Comparison

| | Client VAD | Server VAD |
|---|---|---|
| Duration | 126s (2.1min) | 122s (2.0min) |
| Speech sent | 40.7s | 120.2s |
| Silence | 82.4s | 68.7s |
| Prompt audio tokens | 2,340 | 2,286 |
| API total cost | $0.027630 | $0.022585 |

### 5-Minute Comparison

| | Client VAD | Server VAD |
|---|---|---|
| Duration | 343s (5.7min) | 304s (5.1min) |
| Speech sent | 197.0s | 302.5s |
| Silence | 143.0s | 152.7s |
| Prompt audio tokens | 6,713 | 6,565 |
| API total cost | $0.050710 | $0.059508 |

### Finding

**Prompt audio tokens are nearly identical regardless of VAD mode.** Client VAD sent only speech (40.7s and 197.0s), while server VAD sent everything (120.2s and 302.5s), yet both were charged ~2,300 and ~6,600 prompt audio tokens respectively.

**Conclusion: Google's server-side VAD does not charge for silence.** It filters silence before tokenizing. Client-side VAD provides no billing advantage on the input side. The small cost differences between tests are due to different conversation dynamics (model response length varies).

## Experiment 2: Token Cost vs Duration Cost

**Question:** How does the actual token-based cost compare to the published per-minute flat rate?

We ran four sessions with client-side VAD at varying lengths:

| Session | Duration | Speech | Output | API Cost | Duration Cost | Multiplier |
|---|---|---|---|---|---|---|
| 2.1min | 126s | 40.7s | 66.4s | $0.027630 | $0.023316 | **1.19x** |
| 5.7min | 343s | 197.0s | 93.8s | $0.050710 | $0.044559 | **1.14x** |
| 10.1min | 604s | 251.3s | 291.0s | $0.129733 | $0.108245 | **1.20x** |
| 9.9min | 594s | 242.2s | 296.9s | $0.130130 | $0.109264 | **1.19x** |

Where:
- **API Cost** = actual tokens reported by API × per-1M-token rates
- **Duration Cost** = `(speech_minutes × $0.005) + (output_minutes × $0.018)`
- **Multiplier** = API Cost / Duration Cost

### Finding

The multiplier is **remarkably consistent at ~1.2x** across all session lengths (1.14x to 1.20x). It does not grow with session duration, thanks to the sliding window context compression capping token accumulation.

The 20% premium over the flat rate is due to:
1. **System instruction** — ~134 text tokens charged at $0.75/1M, constant per session
2. **Context accumulation** — the model re-processes conversation history each turn, adding to prompt tokens beyond raw audio duration
3. **Text token overhead** — conversation context stored as text grows with each turn

## Extrapolation Formula

To estimate the real cost of a session:

```
Real Cost = Flat Rate Cost × 1.2
```

Where:

```
Flat Rate Cost = (speech_minutes × $0.005) + (output_minutes × $0.018)
```

### Example: 4-Hour Session

Assuming typical ratios from our tests (~40% speech, ~30% model output, ~30% silence):

| | Calculation | Cost |
|---|---|---|
| Speech | 240min × 40% = 96min × $0.005 | $0.48 |
| Output | 240min × 30% = 72min × $0.018 | $1.30 |
| Flat rate total | | $1.78 |
| **Real cost (×1.2)** | | **$2.14** |

Adjust the speech/output/silence percentages to match your actual conversation pattern.

## Key Observations

- **Output token rate:** Consistent at **~25.5 tokens/sec** across all sessions. The $0.018/min flat rate is accurate for output.
- **Output text transcription is free:** The API returns text transcripts of model speech at 0 text output tokens.
- **Input text transcription costs extra:** When enabled, it generates text tokens of user speech at $0.75/1M. We disabled it since it was unnecessary.
- **Server VAD does not charge for silence:** Sending continuous audio vs speech-only results in the same prompt token count.
- **Context window compression works:** The 1.2x multiplier stays flat even in 10-minute sessions, preventing cost from growing superlinearly.

## Verification

For definitive cost verification, check **aistudio.google.com/spend** (up to 24h delay) to compare actual Google charges against these estimates.
