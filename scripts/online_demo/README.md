# Aero Realtime WebSocket demo

This wrapper keeps one `AsyncOmni.generate` request alive for the whole WebSocket
session. Each `input.chunk` appends one audio slot and may carry a video frame or
text instruction. Generated token IDs are fed back into the next slot.

## Start the server

```bash
python scripts/online_demo/server.py \
  --model /path/to/aero-checkpoint \
  --deploy-config /path/to/vllm_omni/deploy/aero_realtime.yaml \
  --port 8090
```

On B200, add `--mm-encoder-attn-backend TRITON_ATTN`. For tensor parallel
inference, add `--tensor-parallel-size N`.

## Stream a video

```bash
python scripts/online_demo/client.py --video /path/to/video.mp4
```

## Protocol

Client events:

```json
{"type":"input.chunk","timestamp":0.0,"audio":"BASE64_PCM16","video":"OPTIONAL_BASE64_JPEG","text":"OPTIONAL_TEXT"}
{"type":"input.done"}
{"type":"ping"}
```

Server events:

```json
{"type":"session.created","audio_format":"pcm16","sample_rate_hz":16000}
{"type":"input.ack","timestamp":0.0}
{"type":"response.text.delta","delta":"...","token_ids":[123]}
{"type":"response.done"}
{"type":"error","message":"..."}
```
