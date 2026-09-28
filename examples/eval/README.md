# Sandbox evaluation

Run benchmarks through the sandbox eval runtime against an OpenAI-compatible
endpoint, with no GPU and no model weights. Install the `eval` extra first.

Two entry points exist:

- `python -m aero_realtime.eval` — the packaged Hydra entry point that selects
  any benchmark from YAML and drives it through the shared scheduler. This is
  the supported path for OVO-Bench plus StreamingBench, StreamArena,
  ProactiveVideoQA, and OmniMMI.
- `examples/eval/run_ovobench.py` — a small standalone OVO-Bench example runner
  with its own CLI arguments. It is documented separately at the end.

Chunked OVO videos are expected under `$HF_HOME/ovobench/chunked_videos`; set
`HF_HOME` (and preferably `HF_HUB_OFFLINE=1`) so the pre-extracted videos are
reused instead of downloaded.

## Packaged Hydra entry point

The default configuration is `src/aero_realtime/configs/eval_config.yaml`. Its
`defaults` list selects `backend=openai_compatible`, `task=ovobench`, then
`_self_`; `runtime` and `output` are defined in the same file.

```bash
PYTHONPATH=src .venv-eval/bin/python -m aero_realtime.eval --cfg job --resolve
```

This prints the fully resolved configuration without running an evaluation.

### Config groups

Two config groups are selectable on the command line:

```text
backend=openai_compatible | aero_vllm | aero_vllm_codec
task=ovobench | streamingbench | streamarena | proactive_video_qa | omnimmi
```

- `src/aero_realtime/configs/backend/openai_compatible.yaml` — HTTP backend.
  `model_args.model` and `model_args.timeout`, plus `replicas` entries with
  `replica_id`, `base_url`, `api_key`, and `max_concurrency`.
- `src/aero_realtime/configs/backend/aero_vllm.yaml` — in-process vLLM backend.
  `model_args` are vLLM engine arguments (`tensor_parallel_size`,
  `max_model_len`, `gpu_memory_utilization`, `max_num_seqs`, `enforce_eager`,
  `limit_mm_per_prompt`, `mm_processor_cache_gb`); replicas carry only
  `replica_id` and `max_concurrency`.
- `src/aero_realtime/configs/backend/aero_vllm_codec.yaml` — in-process codec
  model. It selects `model_variant: codec`, enables `enable_mm_embeds`, and uses
  the codec example's `max_model_len: 131072` default.

For known history and media before a question, AeroVLLM fuses media chunks
into one prefill, then streams silence chunks to decode the answer. Proactive
requests that must decide whether to speak still use successive 80 ms chunks.
Videos without an audio track use silent audio.
It also accepts `stream` requests with an async `payload["chunks"]` iterator.
Each chunk contains a 16 kHz mono float32 `audio` waveform and may
contain `timestamp`, `text`, and `video`. The `video` value is the sparse patch
mapping produced by the codec preprocessing step in vLLM's
`examples/generate/multimodal/aero_realtime/codec_utils.py` (`CodecVideo.items`):
`pixel_values_videos`, `video_patch_positions`,
`video_frame_patch_counts`, `video_source_grid_hw`, `video_frame_pts`,
`video_num_patches`, and `video_num_frames`. Raw frames and clip paths are not
codec stream inputs. Chat requests may include multiple video ranges.

An external config tree can be used with the standard Hydra flags:

```bash
PYTHONPATH=src .venv-eval/bin/python -m aero_realtime.eval \
  --config-path /path/to/configs --config-name eval_config \
  task=streamingbench
```

### Dotted overrides

Any resolved key can be replaced with a dotted CLI override. Common ones:

```bash
PYTHONPATH=src .venv-eval/bin/python -m aero_realtime.eval \
  task=proactive_video_qa \
  'eval_config.task.names=[proactive_video_qa_web]' \
  eval_config.task.limit=1 \
  eval_config.task.sandbox.data_dir=/scratch/pvqa-cache \
  eval_config.backend.model_args.model=dummy-model \
  eval_config.backend.replicas.0.base_url=http://127.0.0.1:8000/v1 \
  eval_config.runtime.max_in_flight_requests=8 \
  eval_config.output.dir=results/pvqa
```

Run-level overrides may replace the model, local data roots, limits, runtime
capacity, and exposed generation settings. They must not silently change
official benchmark semantics; the benchmark's own task YAML remains the source
of dataset, prompt, sandbox, and metric behavior.

### Runtime scheduling

`eval_config.runtime` bounds preparation and inference independently:

```yaml
eval_config:
  runtime:
    prepare_workers: 4          # bounded sandbox-preparation workers
    max_prepared_sandboxes: 16  # prepared sandbox pool bound
    max_ready_requests: 16      # requests waiting for dispatch
    max_in_flight_requests: 16  # concurrent model executions
    fail_fast: false
```

A sandbox has at most one request in flight, while different sandboxes prepare,
wait, and run inference concurrently. `max_in_flight_requests` is the scheduler
dispatch bound and backend replica `max_concurrency` is the final bound; the
scheduler does not require `prepare_workers >= max_in_flight_requests` to
saturate the model.

### Outputs

Under `eval_config.output.dir` (default `results/eval`):

- `eval_config.yaml` — the resolved effective run configuration written at
  startup. Secret values (`api_key`, `token`, `access_token`) are redacted to
  `***`; other fields are preserved.
- `<task>.samples.jsonl` — one JSONL record per finished or failed sandbox
  (`task`, `doc_id`, `sandbox_id`, `split`, `state`, `output`, `metadata`,
  `metrics`, `error`, `duration_seconds`, `timestamp`), appended and flushed
  immediately when `output.log_samples` is true.
- `aggregate.json` — final per-task summary: `config` path, then one entry per
  task with `task`, `completed`, `failed`, `errors`, `elapsed_seconds`, and the
  task's aggregation `metrics`.
- `submissions/` — upstream LMMs-Eval aggregation files, produced only by
  benchmarks whose upstream aggregators write submissions. Currently only OVO
  does (for example OVO `*_acc_results.json` / `*_acc_scores.json`); the other
  benchmarks emit no `submissions/` files.

## Task and judge configuration

### Task names

`eval_config.task.names` lists one or more LMMs-Eval task or group names. Each
LMMs-Eval group is defined beside its sandbox under
`src/aero_realtime/eval/tasks/<benchmark>/<benchmark>.yaml`; the run-level Hydra
group that selects it is `src/aero_realtime/configs/task/<group>.yaml`.

| `task=` Hydra group (`configs/task/<group>.yaml`) | Default `names` (all subtasks) | LMMs-Eval group YAML (`eval/tasks/<benchmark>/`) |
| --- | --- | --- |
| `ovobench` | `ovo_realtime`, `ovo_backward`, `ovo_forward` | `tasks/ovobench/ovobench.yaml` |
| `streamingbench` | `real_time_visual_understanding`, `sequential_question_answering`, `contextual_understanding`, `omni_source_understanding`, `proactive_output` | `tasks/streamingbench/streamingbench.yaml` |
| `streamarena` | `streamarena` (one complete video session per sandbox) | `tasks/streamarena/streamarena.yaml` |
| `proactive_video_qa` | `proactive_video_qa_web`, `proactive_video_qa_ego`, `proactive_video_qa_tv`, `proactive_video_qa_vad` | `tasks/proactive_video_qa/proactive_video_qa.yaml` |
| `omnimmi` | `action_prediction`, `dynamic_state_grounding`, `multiturn_dependency_reasoning`, `speaker_identification`, `proactive_alerting`, `proactive_turntaking` | `tasks/omnimmi/omnimmi.yaml` |

A group's subtasks can be narrowed with
`eval_config.task.names=[<name>, ...]`, and `eval_config.task.limit` /
`eval_config.task.offset` bound how many sandbox specs run.

### Sandbox data and archive overrides

The run-level Hydra keys `eval_config.task.sandbox.data_dir` and
`eval_config.task.sandbox.archive_dir` are forwarded to each task's
`configure_sandbox` when the signature accepts them.

| Benchmark | `sandbox.data_dir` | `sandbox.archive_dir` |
| --- | --- | --- |
| OVO-Bench | pre-extracted chunked-video directory | not accepted |
| StreamingBench | writable extraction/clip cache | not accepted |
| StreamArena | writable extraction/clip cache | directory of `<video_id>.tar` archives |
| ProactiveVideoQA | writable extraction/clip cache | directory of `<domain>/videos.zip` |
| OmniMMI | writable clip cache | directory containing released `clips/` and `videos/` |

Media preparation is lazy, idempotent, and lock-protected. For the four
streaming benchmarks, when `data_dir` is null the cache defaults to
`$HF_HOME/<benchmark>` (`streamingbench`, `streamarena`, `proactive_video_qa`,
`omnimmi`). OVO-Bench has no `$HF_HOME/<benchmark>` fallback: it never extracts
media itself and instead reads the pre-extracted chunked videos from
`data_dir`, so that path must point at `$HF_HOME/ovobench/chunked_videos`.
Extracted videos and generated clips are written only into the writable cache,
never into the immutable Hugging Face snapshot, and source archives are never
deleted.

Two further keys are read from the benchmark task YAML sandbox block rather
than the Hydra config group: `cache_dir` (same meaning as the resolved cache
root) and `media_root` (OmniMMI media override, equivalent to `archive_dir`).
They are not reachable through `eval_config.task.sandbox`; edit the benchmark
YAML under `src/aero_realtime/eval/tasks/<benchmark>/` to change them.

LMMs-Eval detects when `$HF_HOME/datasets` is on a remote filesystem such as
Lustre and redirects the processed Hugging Face datasets cache to node-local
scratch (`/tmp/lmms_eval_hf_datasets/$USER` by default). This does not move
the Hub cache under `$HF_HOME/hub` or benchmark media under `$HF_HOME/<task>`.
To reuse an existing processed datasets cache on Lustre, set:

```bash
export LMMS_EVAL_DATASETS_CACHE="$HF_HOME/datasets"
```

### Tested-model replicas

The tested model is `eval_config.backend`. Every OpenAI-compatible replica
shares `backend.model_args` (for example `model`, `timeout`) and adds
`base_url`, optional `api_key`, and `max_concurrency`:

```yaml
eval_config:
  backend:
    type: openai_compatible
    model_args:
      model: dummy-ovo
      timeout: 60.0
    replicas:
      - replica_id: openai-0
        base_url: http://127.0.0.1:8000/v1
        api_key: null
        max_concurrency: 8
```

`model_args.model` is required. Add more `replicas` entries to add capacity;
`max_concurrency` caps concurrent executions per replica.

### Result processors and judge

After all sandbox interaction finishes, an optional per-task result processor
runs as a separate scoring phase. `eval_config.task.result_processor` names a
`factory` and optional `args`; each task group ships a default factory:

| Group | `result_processor.factory` |
| --- | --- |
| `ovobench` | `null` (no post-processing) |
| `streamingbench` | `aero_realtime.eval.tasks.streamingbench.sandbox.StreamingBenchResultProcessor` |
| `streamarena` | `aero_realtime.eval.tasks.streamarena.sandbox.StreamArenaResultProcessor` |
| `proactive_video_qa` | `aero_realtime.eval.tasks.proactive_video_qa.sandbox.ProactiveVideoQAResultProcessor` |
| `omnimmi` | `aero_realtime.eval.tasks.omnimmi.sandbox.OmniMMIResultProcessor` |

The judge is a separate OpenAI-compatible model configured under
`result_processor.backend`, independent of the tested-model backend. It is
commented out by default; without it the processor runs without a judge
(deterministic timing/answer scoring is preserved for StreamingBench, and
unjudged records are handled per task). Enable it by uncommenting the `backend`
block in the group YAML, or supply it with CLI overrides.

Because the `backend` block is absent from the composed struct until enabled,
each new key needs the Hydra `+` append prefix, and the `replicas` list must be
supplied whole (a nested `+...replicas.0.key=` append resolves to a mapping, not
the list the backend builder expects):

```bash
PYTHONPATH=src .venv-eval/bin/python -m aero_realtime.eval \
  task=streamingbench \
  'eval_config.task.names=[proactive_output]' \
  +eval_config.task.result_processor.backend.type=openai_compatible \
  +eval_config.task.result_processor.backend.model_args.model=judge-model \
  '+eval_config.task.result_processor.backend.replicas=[{replica_id: judge-0, base_url: "http://127.0.0.1:9000/v1", api_key: null, max_concurrency: 8}]'
```

The judge receives completed predictions plus reference data; the tested model
never receives judge prompts, and a judge failure is a scoring error, never a
sandbox model answer.

## Validation boundaries

The dummy OpenAI-compatible server validates control flow and result shape, not
model quality. It has no model weights and is intentionally not special-cased
inside the backend.

StreamArena's external tool providers are not exercised by this stage's
acceptance coverage. The GPU `AeroVLLMBackend` path is implemented but
unverified on a GPU with real weights; validation there is deferred.

## OVO example runner

`examples/eval/run_ovobench.py` is a standalone OVO-Bench runner that does not
use the Hydra config groups. It takes its own CLI arguments and drives
`OVOBenchTask` sandboxes through the same runtime.

### Two-terminal usage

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

### Output files

Under `--output-dir`:

- `<task>.samples.jsonl` — one JSONL record per sandbox (state, raw output,
  metrics, error, timing), appended and flushed incrementally;
- `aggregate.json` — final per-task summary with upstream aggregation metrics;
- `submissions/` — OVO aggregation files (`*_acc_results.json`,
  `*_acc_scores.json`) written by the upstream LMMs-Eval aggregators.

### Scope

This example exercises the runtime, HTTP backend, and result processing with a
deterministic dummy server.

`AeroVLLMBackend` (`aero_realtime.eval.backends.aero_vllm`) is implemented as a
separate in-process backend that uses vLLM's `AsyncLLM`/`StreamingInput` APIs
directly. Its vLLM imports are lazy, so importing `aero_realtime.eval` and using
the OpenAI-compatible path never requires vLLM.

#### Deferred GPU validation

Real Aero generation, memory behavior, throughput, and streaming correctness of
`AeroVLLMBackend` are **unverified** in this milestone. The backend is
implemented and covered by no-GPU structural tests only; it has not run on a
GPU with real weights. GPU validation is deferred until GPU capacity is
available.
