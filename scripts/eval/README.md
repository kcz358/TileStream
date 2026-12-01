# Evaluation

## Setup

Complete [Evaluation Setup](../../README.md#evaluation-setup) from the repository
root: install the TileStream vLLM fork and LMMs-Eval with
`scripts/install/install_eval.sh`, then install `hydra-core`, the media
dependencies, and the `codec-video-prep` native wheel in `.venv-eval`.
Do not install the training stack into this environment.

```bash
source .venv-eval/bin/activate
export TILESTREAM_MODEL=/path/to/tilestream-checkpoint
export HF_HOME=/path/to/storage/huggingface
export CODEC_CACHE=/path/to/storage/tilestream-codec-cache
```

Set `HF_HOME` before starting Python, and use the same value during cache
preparation and inference. Each benchmark task uses its LMMs-Eval dataset and
media loader; first use may download and extract large archives. Accept any
required dataset terms and use `hf auth login` for gated datasets. Evaluation
does not require the training parquet or `scripts/data/download.py`.

## Prepare Codec Cache

The codec cache contains CPU-preprocessed visual tiles, their positions and
frame timestamps, and audio waveforms. It is separate from the Hugging Face
download cache and from the model's GPU KV cache. Building it does not load a
TileStream checkpoint or start vLLM inference; the evaluation dependencies and
native codec library must still be installed.

### Export the Exact Configuration

The packaged backend defaults to `mode=select` and `max_frames=4096`. Set merge
mode and a 256-frame cap explicitly, then save Hydra's resolved config so cache
preparation and inference use the same complete codec mapping:

```bash
mkdir -p .cache
python -m tilestream.eval --cfg job --resolve \
  task=ovobench \
  eval_config.backend.model="$TILESTREAM_MODEL" \
  eval_config.backend.codec.mode=merge \
  eval_config.backend.codec.max_frames=256 \
  eval_config.backend.codec_cache_root="$CODEC_CACHE" \
  > .cache/ovobench-eval.yaml
```

`--cfg job --resolve` only prints the configuration; it does not run evaluation.
Add any other codec overrides before exporting. `--codec-config` accepts this
full resolved config, a backend YAML containing `codec`, or a codec-only YAML.
Do not pass the training YAML unless evaluation uses exactly that codec mapping.

### Prepare Benchmark Media and Cache

```bash
python scripts/eval/prepare_codec_cache.py "$CODEC_CACHE" \
  --codec-config .cache/ovobench-eval.yaml \
  --tasks ovo_realtime,ovo_backward,ovo_forward \
  --num-workers 8
```

The script calls each task's `items` and `build` methods to resolve its media
and enumerate the exact video intervals and audio requests that inference will
use. Original media is downloaded/resolved by the task; preprocessed files are
written under `$CODEC_CACHE/<sha256(codec)>/`. Whole-video filenames hash the
absolute source path; bounded intervals also include a hash of their start/end.
Audio-only requests use separate `_audio.safetensors` files.

Use individual task names with `--tasks`, not Hydra group names such as
`ovobench` or `streamingbench`:

| Hydra `task=` group | Cache preparation `--tasks` |
| --- | --- |
| `ovobench` | `ovo_realtime,ovo_backward,ovo_forward` |
| `streamingbench` | `real_time_visual_understanding,sequential_question_answering,contextual_understanding,omni_source_understanding` |
| `videomme` | `videomme` |
| `videomme_v2` | `videomme_v2` |
| `dailyomni` | `dailyomni` |
| `worldsense` | `worldsense` |

For another benchmark, export its config with the corresponding `task=` value
and filename, then prepare the listed tasks with that config. Multiple tasks
can share the same cache root when their codec settings and source paths match.

For a small smoke run, add `--limit 2 --num-workers 1`; `--limit` and `--offset`
apply per task, not per video. Remove the limit for the full cache. Existing
entries are skipped by default, so rerunning resumes preparation. `--force`
recomputes and overwrites existing entries. The command prints a failure summary
and exits nonzero when preprocessing fails.

`--video-list /path/to/videos.txt` accepts one source video path per line, but
only prepares whole-video requests. It is not a substitute for task-based
caching: StreamingBench samples each question's `[0, question_timestamp)` prefix,
and OVO and other tasks can also request explicit video end bounds. A whole-video
cache does not satisfy a differently bounded request.

### Evaluate Using That Cache

Single GPU:

```bash
python -m tilestream.eval \
  --config-path "$PWD/.cache" --config-name ovobench-eval
```

One model replica per GPU:

```bash
torchrun --nproc_per_node=8 -m tilestream.eval \
  --config-path "$PWD/.cache" --config-name ovobench-eval
```

Alternatively, `run_dp.sh` reads the cache root from `CODEC_CACHE`; pass the
same overrides used when preparing the cache:

```bash
CODEC_CACHE="$CODEC_CACHE" NPROC=8 BATCH=1 \
  bash scripts/eval/run_dp.sh "$TILESTREAM_MODEL" ovobench \
  eval_config.backend.codec.mode=merge \
  eval_config.backend.codec.max_frames=256
```

Keep the full codec mapping identical, including mode, frame sampling, frame
cap, pixel budget, and merge/GOP settings. The fingerprint uses the resolved
mapping, not YAML formatting. Changing media locations (including `HF_HOME` or
container mount paths) changes the per-video key, so prepare and evaluate using
the same absolute paths. If source content changes at the same path, explicitly
rebuild the affected cache; the key does not hash file contents.

A cache miss falls back to decoding and codec preprocessing on the fly; inference
does not automatically write the missing entry back to disk. The `recent_video`
baseline bypasses normal video caches because it uses different sampling bounds.

## Video benchmarks

Use `task=videobench` to run VideoMME, LVBench, VideoMME-v2, TimeLens
(ActivityNet, Charades, QVHighlights), and JumpScore. Each task loads its
LMMs-Eval YAML directly and reuses its dataset, prompts, and scoring.

```bash
NPROC=8 BATCH=1 scripts/eval/run_dp.sh "$TILESTREAM_MODEL" videobench
```

Individual task groups are `videomme`, `lvbench`, `videomme_v2`, `timelens`,
and `jumpscore`. Select a subset with
`'eval_config.task.names=[videomme,lvbench]'`.

## Omni benchmarks

Use `task=worldsense` for the LMMs-Eval WorldSense task and `task=dailyomni`
for Daily-Omni. Both answer after streaming the full video and audio; Daily-Omni
uses the official prompt and choice-letter parser with the released WAV audio.

```bash
NPROC=8 BATCH=1 scripts/eval/run_dp.sh "$TILESTREAM_MODEL" worldsense
NPROC=8 BATCH=1 scripts/eval/run_dp.sh "$TILESTREAM_MODEL" dailyomni
```

Media is cached under `$HF_HOME/WorldSense` and `$HF_HOME/Daily-Omni`.

## Audio-clocked Aero Realtime

Use `backend=aero_realtime_vllm` for the older `aero_realtime` checkpoints.
Inference follows vLLM's `aero_realtime/offline.py` training-aligned mode:
Video and audio are combined into one prefill with `rt_pad` feedback; no
tokens are generated during the media prefix. The QA tail generates one
answer token per 80 ms silent audio chunk. Task prompts and scoring stay
unchanged.

```bash
NPROC=8 BATCH=1 scripts/eval/run_dp.sh "$AERO_MODEL_PATH" \
  ovobench backend=aero_realtime_vllm
```

Cached frames are restored and uniformly limited to 128; sparse select/merge
patches are not used as dense video. A cache miss uses existing preprocessing.
`eval_config.backend.max_tokens` controls the answer budget (default 128).

## Native Qwen with vLLM

Use `backend=qwen_vllm` for native Qwen3.5 inference over the same task prompts,
video bounds, frame times, and resized full frames as TileStream evaluation. The
default budget is 256 frames, with thinking disabled. SQA keeps previous
generated answers as text; Forward runs independent rounds. Qwen3.5 consumes
video and text, so audio-dependent questions receive visual input only.

```bash
NPROC=8 BATCH=1 scripts/eval/run_dp.sh Qwen/Qwen3.5-9B ovobench backend=qwen_vllm
NPROC=8 BATCH=1 scripts/eval/run_dp.sh Qwen/Qwen3.5-9B streamingbench backend=qwen_vllm
```

Generation uses Qwen3.5 defaults (`temperature=0.7`, `top_p=0.8`, `top_k=20`)
with a 128-token answer budget. These options remain backend Hydra overrides.
vLLM receives pre-sampled frames with resizing and frame sampling disabled.
Its video processor retains native temporal patching and timestamp handling.

Use `backend=joyai_vllm` for JoyAI-VL-Interaction and
`backend=mage_transformers` for Mage-VL. Both retain Qwen's 256-frame full
sampling, pixel budget, task prompts, and generation settings. JoyAI uses
native Qwen3-VL inference in vLLM with bfloat16 weights. Mage uses the
checkpoint's Transformers frame processor and model, preserving source frame
indices and timestamps while disabling additional resizing. Mage's context
limit is 131072 because it encodes each frame without temporal pairing.

```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn NPROC=8 BATCH=1 scripts/eval/run_dp.sh \
  jdopensource/JoyAI-VL-Interaction ovobench backend=joyai_vllm
NPROC=8 BATCH=1 scripts/eval/run_dp.sh \
  microsoft/Mage-VL ovobench backend=mage_transformers
```

## Video interval sampling

StreamingBench ordinary questions sample their own `[0, question_timestamp)`
prefix with the configured frame budget. SQA also resamples that prefix for each
round in a fresh request, carrying earlier questions and generated answers as
text. OVO uses its released chunk clips, each with its own frame budget.

The codec fingerprint stays unchanged when its settings stay unchanged.
Interval cache filenames include a hash of `start/end`; whole-clip filenames
remain compatible with existing caches. Rebuild StreamingBench interval caches
using `prepare_codec_cache.py --tasks`, which collects the task's exact bounds.
The `--video-list` option still prepares whole videos.
Audio-only requests use separate waveform files with a fallback to existing
whole-video caches, so obsolete whole-video tensors can be removed after
preserving their audio.

## Recent-video baseline

Set `eval_config.backend.codec.mode=full` and
`eval_config.backend.codec.max_frames=256` to retain complete frames without
patch selection or merging. This uses the same time sampling and resolution
as codec evaluation and has its own cache fingerprint.

The stream runner can preprocess only the last `seconds` before each video's
`video_end`, uniformly sampling up to `frames` source frames with the selected
codec. Enable it with Hydra overrides:

```bash
python -m tilestream.eval task=streamingbench \
  eval_config.backend.model="$TILESTREAM_MODEL" \
  'eval_config.task.names=[real_time_visual_understanding,contextual_understanding,omni_source_understanding]' \
  eval_config.backend.recent_video.enabled=true \
  eval_config.backend.recent_video.seconds=1 \
  eval_config.backend.recent_video.frames=4
```

The setting defaults to disabled; enabling it defaults to 1 second and 4 frames.
StreamingBench uses the question timestamp as `video_end`; all OVO splits
use each clip's video duration. The codec receives
`start=max(0, video_end-seconds)`, `end=video_end`, and uniform-count sampling.
Frame timestamps remain on the original stream timeline. Recent-video inputs
are preprocessed from the source, since full-video codec caches use a different
frame sample and grouping. Audio and question schedules keep their existing
behavior. SQA and proactive keep their existing preprocessing.

For the last 4 seconds at 1 fps (up to 4 frames), set `seconds=4`, `frames=4`,
and `eval_config.backend.recent_video.fps=1`. When `fps` is null, sampling uses
uniform count. With `fps` set, shorter prefixes contain fewer frames at that
rate.
