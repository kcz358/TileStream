# Sandbox evaluation example

Run OVO-Bench through the sandbox eval runtime against an OpenAI-compatible
endpoint, with no GPU and no model weights. Install the `eval` extra first.

Chunked OVO videos are expected under `$HF_HOME/ovobench/chunked_videos`; set
`HF_HOME` (and preferably `HF_HUB_OFFLINE=1`) so the pre-extracted videos are
reused instead of downloaded.

## Two-terminal usage

Start the CPU-only dummy OpenAI-compatible server in the first terminal:

```bash
HF_HOME=/sn-post/kckczhang/.cache/huggingface \
  python examples/eval/dummy_oai_server.py --port 8000
```

Run a limited OVO evaluation from the second terminal:

```bash
HF_HOME=/sn-post/kckczhang/.cache/huggingface HF_HUB_OFFLINE=1 \
  python examples/eval/run_ovobench.py \
    --base-url http://127.0.0.1:8000/v1 \
    --model dummy-ovo \
    --tasks ovo_realtime,ovo_backward,ovo_forward \
    --limit 2 \
    --output-dir results/ovobench-sandbox
```

`--data-dir` overrides the pre-extracted chunked-video directory. Use
`--api-key` when the endpoint requires authentication.

## Output files

Under `--output-dir`:

- `<task>.samples.jsonl` — one JSONL record per sandbox (state, raw output,
  metrics, error, timing), appended and flushed incrementally;
- `aggregate.json` — final per-task summary with upstream aggregation metrics;
- `submissions/` — OVO aggregation files (`*_acc_results.json`,
  `*_acc_scores.json`) written by the upstream LMMs-Eval aggregators.

## Scope

This example exercises the runtime, HTTP backend, and result processing with a
deterministic dummy server.

`AeroVLLMBackend` (`aero_realtime.eval.backends.aero_vllm`) is implemented as a
separate in-process backend that uses vLLM's `AsyncLLM`/`StreamingInput` APIs
directly. Its vLLM imports are lazy, so importing `aero_realtime.eval` and using
the OpenAI-compatible path never requires vLLM.

### Deferred GPU validation

Real Aero generation, memory behavior, throughput, and streaming correctness of
`AeroVLLMBackend` are **unverified** in this milestone. The backend is
implemented and covered by no-GPU structural tests only; it has not run on a
GPU with real weights. GPU validation is deferred until GPU capacity is
available.

