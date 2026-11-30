# Offline Demo

Run from the repository root in the evaluation environment. Set
`TILESTREAM_MODEL` to a TileStream checkpoint or HF model ID with
`model_type=tilestream`; older Aero Realtime checkpoints are not compatible.

```bash
CUDA_VISIBLE_DEVICES=0 .venv-eval/bin/python examples/offline/demo.py \
  --model "$TILESTREAM_MODEL" --video assets/demo.mp4 \
  --question "Describe what is happening." --fps 8
```

The bundled video is the default. The demo preprocesses the video with the
packaged evaluation codec configuration and runs one resumable request through
`TileStreamModel`, without a web server. It prints one timestamped line per
generated window, including empty output for silent windows.

Use `--ask-second 4` to prefill the first four seconds and inject the question
at second 4. `--max-duration 10` limits video input to ten seconds. If the
question comes after the video, intervening windows contain no video and use
silence for audio-enabled models.

`--max-model-len`, `--tensor-parallel-size`, `--gpu-memory-utilization`, and
`--enforce-eager` configure the engine. `--temperature`, `--top-p`, and
`--top-k` configure model sampling. The configured frame budget may lower the
effective FPS for long videos. No context rollover is performed.
