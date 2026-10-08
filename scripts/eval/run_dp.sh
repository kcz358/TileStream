#!/bin/bash
# Data-parallel Aero stream evaluation.
#
# One model replica per GPU (torchrun). Results land under
#   $OUT_ROOT/<sanitized-model>/<group>/   (group = task group name)
# with <ts>_config.yaml, submissions/, <ts>_results.json and
# <ts>_samples_<task>.jsonl.
#
# The codec cache is read from $CODEC_CACHE when set (build it first with
# scripts/eval/prepare_codec_cache.py); otherwise codec runs on the fly.
#
# Usage:
#   scripts/eval/run_dp.sh <model> <group> [hydra overrides...]
#   scripts/eval/run_dp.sh /path/to/model ovobench eval_config.task.batch_size=8
#
# Environment:
#   NPROC        GPUs / ranks            (default 8)
#   PORT         torchrun master port    (default 29600)
#   BATCH        eval_config.task.batch_size   (optional)
#   PREFETCH     pipeline.prefetch_factor      (default 1)
#   WORKERS      pipeline.num_workers          (default 4)
#   CODEC_CACHE  eval_config.backend.codec_cache_root   (optional)
#   OUT_ROOT     results base dir        (default results)
#   GROUP        task group (configs/task/<group>.yaml)  (default ovobench)
set -uo pipefail

MODEL="${1:?usage: run_dp.sh <model> <group> [overrides...]}"
GROUP="${2:-${GROUP:-ovobench}}"
shift 2 || true

NPROC="${NPROC:-8}"
PORT="${PORT:-29600}"
PREFETCH="${PREFETCH:-1}"
WORKERS="${WORKERS:-4}"
OUT_ROOT="${OUT_ROOT:-results}"
shift_count=$(( $# ))
# Allow passing overrides positionally; end of args.
OVERRIDES=("$@")

cd "$(dirname "$0")/../.." || exit 1
PY=.venv-eval/bin/torchrun

ARGS=(
  --nproc_per_node="$NPROC" --master_port="$PORT" -m aero_realtime.eval
  eval_config.backend.model="$MODEL"
  task="$GROUP"
  eval_config.output.dir="$OUT_ROOT"
  eval_config.pipeline.prefetch_factor="$PREFETCH"
  eval_config.pipeline.num_workers="$WORKERS"
)
[[ -n "${BATCH:-}" ]] && ARGS+=(eval_config.task.batch_size="$BATCH")
[[ -n "${CODEC_CACHE:-}" ]] && ARGS+=(eval_config.backend.codec_cache_root="$CODEC_CACHE")
ARGS+=("${OVERRIDES[@]}")

echo "===== START $GROUP $(date -u +%H:%M:%S) ====="
echo "model=$MODEL nproc=$NPROC out=$OUT_ROOT/$GROUP batch=${BATCH:-default} cache=${CODEC_CACHE:-none}"
"$PY" "${ARGS[@]}"
rc=$?
echo "===== END $GROUP rc=$rc $(date -u +%H:%M:%S) ====="
exit $rc
