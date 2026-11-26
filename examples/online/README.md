# Proactive Stream Demo

This is the `tilestream` demo over plain vLLM, without Omni or TTS.

Set `TILESTREAM_MODEL` to your `tilestream` checkpoint or model ID, then
run from the repository root with `.venv-eval`:

```bash
CUDA_VISIBLE_DEVICES=0 .venv-eval/bin/python -m tilestream.online \
  --model "$TILESTREAM_MODEL" --video assets/demo.mp4 \
  --fps 8 --max-model-len 262144 --port 8090
```

Open `http://127.0.0.1:8090` and choose the fixed FPS before starting. The
bundled demo video is the default input.

Use `--parquet "$TILESTREAM_PARQUET" --data-folder "$TILESTREAM_DATA_FOLDER"` instead
of `--video` to select your caption dataset. Select a row before starting.
Reference captions are displayed only; assistant annotations are never
provided to inference. Timed user text from the row and messages typed during
a session are appended to the next available model window.

Use `--video` to select another standalone video. Camera mode captures
microphone audio and JPEG frames in the browser and requires localhost or
HTTPS. For a remote host, use an SSH
forward to the loopback-bound server; do not expose this unauthenticated demo
directly to the Internet.

Each input window covers one second. Codec merge uses a closed GOP per window,
fixed FPS, and the installed codec library's bitcost allocation and pooling.
This differs from the training pipeline's whole-clip adaptive GOP grouping.
Encoding and inference add latency after the one-second capture interval.
The model samples `rt_pad` or one of its configured text-rate tokens, with no
forced captions. `--temperature`, `--top-p`, and `--top-k` control sampling.

One resumable request retains the session KV cache. Before each decision,
vLLM renders the multimodal prompt; the expanded video/audio tokens and all
prior decisions, generated tokens, fills, and EOS count against the context
budget. The runner reserves the largest configured body plus decision/EOS,
and stops before admitting a window that would exceed `--max-model-len`.
The cap is therefore measured in tokens, not a fixed number of seconds.
No context rollover or silent media dropping is performed. A backlog larger
than three windows terminates with an explicit error.

## WebSocket

Connect to `/v1/tilestream/realtime` and wait for `session.created`.

```json
{"type":"session.start","source":"file","row":0,"fps":8}
{"type":"input.text","text":"What changed?"}
{"type":"input.done"}
```

For camera mode, start with `source: "camera"`, then send consecutive windows:

```json
{"type":"input.window","second":0,"audio":"BASE64_PCM16","frames":[{"timestamp":0.0,"jpeg":"BASE64_JPEG"}]}
```

Audio must be exactly 16000 mono PCM16 samples per window. Frame timestamps
use session-relative seconds and must lie inside that window. Stop capture
when `input.stopped` arrives. `response.text.delta` carries incremental text;
`window.decision` reports silence/rate, `window.done` contains the finalized
text, tokens, context usage, and latency. `session.done` reports the reason
(`input_done` or `context_limit`). Disconnecting aborts the engine request.
