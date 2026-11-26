# Evaluation

## Video benchmarks

Use `task=videobench` to run VideoMME, LVBench, VideoMME-v2, TimeLens
(ActivityNet, Charades, QVHighlights), and JumpScore. Each task loads its
LMMs-Eval YAML directly and reuses its dataset, prompts, and scoring.

```bash
source /frankweiliu/kckczhang/.cache/eval_cache_env.sh
NPROC=8 BATCH=1 scripts/eval/run_dp.sh "$TILESTREAM_MODEL_PATH" videobench
```

Individual task groups are `videomme`, `lvbench`, `videomme_v2`, `timelens`,
and `jumpscore`. Select a subset with
`'eval_config.task.names=[videomme,lvbench]'`.

## Omni benchmarks

Use `task=worldsense` for the LMMs-Eval WorldSense task and `task=dailyomni`
for Daily-Omni. Both answer after streaming the full video and audio; Daily-Omni
uses the official prompt and choice-letter parser with the released WAV audio.

```bash
source /frankweiliu/kckczhang/.cache/eval_cache_env.sh
NPROC=8 BATCH=1 scripts/eval/run_dp.sh "$TILESTREAM_MODEL_PATH" worldsense
NPROC=8 BATCH=1 scripts/eval/run_dp.sh "$TILESTREAM_MODEL_PATH" dailyomni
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
source /frankweiliu/kckczhang/.cache/eval_cache_env.sh
export HF_HOME=/sn-post/kckczhang/.cache/huggingface
CODEC_CACHE=/frankweiliu/kckczhang/.cache/aero_codec_eval NPROC=8 BATCH=1 \
  scripts/eval/run_dp.sh \
  /frankweiliu/kckczhang/output/aero_realtime_vl4b_128frames_128k/checkpoint-2000-merged \
  ovobench backend=aero_realtime_vllm
```

The default full-frame codec settings match the existing `e9a29c32` cache.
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
  /frankweiliu/kckczhang/checkpoints/JoyAI-VL-Interaction ovobench backend=joyai_vllm
NPROC=8 BATCH=1 scripts/eval/run_dp.sh \
  /frankweiliu/kckczhang/checkpoints/Mage-VL ovobench backend=mage_transformers
```

## Legacy Aero Shards

The following launcher is retained only for older non-stream Aero checkpoints.
It launches independent dataset shards, pins each shard to its own GPU
group, and aggregates their sample JSONL files without rerunning inference.

The environment must provide `lmms-eval`, `vllm-omni`, and `accelerate`.
LMMs-Eval and LMMs-Engine Aero support are available on their respective main
branches.

```bash
export AERO_MODEL_PATH=kcz358/aero-realtime-4B
export AERO_OUTPUT_DIR=$PWD/results/ovobench
export AERO_LMMS_EVAL_DIR=/path/to/lmms-eval
export AERO_DEPLOY_CONFIG=/path/to/vllm-omni/vllm_omni/deploy/aero_realtime.yaml

bash scripts/eval/launch.sh
```

Defaults use 8 independent single-GPU shards, batch size 4, 256 frames, and run
OVOBench Realtime, Backward, then Forward. Override any `AERO_*` environment
variable for other hardware or tasks. For example, a 4-GPU TP model can use
`AERO_NUM_SHARDS=2 AERO_TP=4` on an 8-GPU node.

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
  eval_config.backend.model="$TILESTREAM_MODEL_PATH" \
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
