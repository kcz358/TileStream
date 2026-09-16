# Aero Realtime WebSocket demo

This demo runs two independent services plus a client that connects to both:

- **Aero realtime server** (`server.py`, vLLM environment): keeps one
  `AsyncOmni.generate` request alive for the whole session. Each `input.chunk`
  appends one audio slot and may carry a video frame or text instruction.
  Generated token IDs are fed back into the next slot.
- **Qwen3-TTS server** (`tts_server.py`, Qwen3-TTS environment): accepts text
  incrementally and streams back PCM audio frames.
- **Client** (`client.py`): streams the video to the Aero server, and forwards
  every non-silence Aero token as text to the TTS server. Audio frames come back
  directly from the TTS server.

The two servers run as separate processes because Aero (vLLM) and Qwen3-TTS need
incompatible Python environments. The Aero server advertises its
`silence_token_id` in `session.created`; the client drops those tokens instead of
sending them to the TTS server, so silence stays silent.

## Start the Qwen3-TTS server

The TTS service needs its own environment: `qwen-tts` pins a different
`transformers`/`torch` stack than the Aero (vLLM) environment, so install it
separately instead of adding it to the Aero dependencies.

```bash
python -m venv .venv-tts && source .venv-tts/bin/activate
pip install "qwen-tts @ git+https://github.com/kcz358/Qwen3-TTS-streaming.git@main"
```

Then run this with that Qwen3-TTS environment:

```bash
python examples/online/tts_server.py \
  --model /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --device cuda:1 \
  --port 8091
```

## Start the Aero server

Run this with the vLLM environment:

```bash
python examples/online/server.py \
  --model /path/to/aero-checkpoint \
  --deploy-config /path/to/vllm_omni/deploy/aero_realtime.yaml \
  --port 8090
```

On B200, add `--mm-encoder-attn-backend TRITON_ATTN`. For tensor parallel
inference, add `--tensor-parallel-size N`.

## Stream a video

```bash
python examples/online/client.py --video assets/demo.mp4 --audio-out results/demo.wav
```

Use `--url` and `--tts-url` when the servers run elsewhere.

## Protocol

Client to Aero:

```json
{"type":"input.chunk","timestamp":0.0,"audio":"BASE64_PCM16","video":"OPTIONAL_BASE64_JPEG","text":"OPTIONAL_TEXT"}
{"type":"input.done"}
{"type":"ping"}
```

Aero to client:

```json
{"type":"session.created","audio_format":"pcm16","sample_rate_hz":16000,"silence_token_id":151673}
{"type":"input.ack","timestamp":0.0}
{"type":"response.text.delta","delta":"...","token_ids":[123]}
{"type":"response.done"}
{"type":"error","message":"..."}
```

Client to TTS:

```json
{"type":"text","text":"..."}
{"type":"finish"}
{"type":"ping"}
```

TTS to client:

```json
{"type":"audio","audio":"BASE64_PCM16","sample_rate_hz":24000}
{"type":"error","message":"..."}
```

## TTS lagging / RTF benchmark (no Aero service)

`scripts/benchmark_realtime/run_audio.py` measures how far the TTS audio lags the
text timeline as the utterance grows. It runs **without** the Aero server: a dummy
text emitter sends one already-tokenized text token every `--token-interval-ms`
(default 80ms, i.e. one Aero token = 80ms of audio). The TTS server must be
started with `--emit-every-frames 1` so that each codec frame is returned as soon
as it is produced (partial text -> partial audio) instead of being batched.

For each pair it records:

- `lag_s`: send time of token `k+1` -> arrival time of the `k`-th returned audio
  frame (the prefill token produces no frame; the `finish` tail frames are ignored).
- `lag_tokens`: `lag_s / token_interval`.
- `service_rtf`: `lag_s / token_interval`, the per-frame decode cost relative to the
  80ms of audio it produces (< 1 means TTS keeps up in real time).
- `rtf_cumulative`: wall time so far / audio timeline returned so far.
- `rtf_incremental`: wall time between consecutive frames / token_interval.

Start the TTS server:

```bash
# Qwen3-TTS environment
python examples/online/tts_server.py \
  --model /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --device cuda:0 \
  --port 8091 \
  --emit-every-frames 1
```

Run the benchmark (vLLM / aero-realtime environment, no Aero server needed):

```bash
python scripts/benchmark_realtime/run_audio.py \
  --tts-url ws://127.0.0.1:8091/v1/tts/stream \
  --text "Hi, I am Qwen. This is a streaming text token benchmark." \
  --output results/tts_lag.jsonl \
  --audio-out results/tts_lag.wav
```

Use `--token-file` (one Qwen token ID per line) to stream an exact token stream, or
`--no-real-time` to feed the whole text as fast as possible (throughput mode).
Outputs `*.jsonl`, `*.summary.json`, `*.csv` via `ResultWriter`.

### Extended TTS protocol used by the benchmark

Client to TTS:

```json
{"type":"tokenize","text":"..."}          // -> {"type":"tokens","token_ids":[...]}
{"type":"token_ids","token_ids":[123]}    // one text token; each yields >=1 audio frame
{"type":"text","text":"..."}
{"type":"finish"}
```

TTS to client:

```json
{"type":"tokens","token_ids":[123,456]}
{"type":"audio","audio":"BASE64_PCM16","sample_rate_hz":24000,"seq":0}
{"type":"ack"}    // emitted after a token_ids/text message has been fully consumed
{"type":"done"}   // emitted after finish
```
