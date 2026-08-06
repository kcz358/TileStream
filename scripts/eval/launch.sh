#!/bin/bash
set -euo pipefail

: "${AERO_MODEL_PATH:?Set AERO_MODEL_PATH to the merged Aero checkpoint}"
: "${AERO_OUTPUT_DIR:?Set AERO_OUTPUT_DIR to the result directory}"
: "${AERO_LMMS_EVAL_DIR:?Set AERO_LMMS_EVAL_DIR to the LMMs-Eval checkout}"
: "${AERO_DEPLOY_CONFIG:?Set AERO_DEPLOY_CONFIG to aero_realtime.yaml}"

export AERO_TASKS="${AERO_TASKS:-ovo_realtime,ovo_backward,ovo_forward}"
export AERO_NUM_SHARDS="${AERO_NUM_SHARDS:-8}"
export AERO_TP="${AERO_TP:-1}"
export AERO_BATCH_SIZE="${AERO_BATCH_SIZE:-4}"
export AERO_MODE="${AERO_MODE:-prefill_decode}"
export AERO_VIDEO_MAX_FRAMES="${AERO_VIDEO_MAX_FRAMES:-256}"
export AERO_AUDIO_CHUNK_MS="${AERO_AUDIO_CHUNK_MS:-80}"
export AERO_MAX_MODEL_LEN="${AERO_MAX_MODEL_LEN:-262144}"
export AERO_GPU_MEM_UTIL="${AERO_GPU_MEM_UTIL:-0.85}"
export AERO_ENFORCE_EAGER="${AERO_ENFORCE_EAGER:-false}"
if [[ -z "${AERO_LIMIT_MM:-}" ]]; then
    export AERO_LIMIT_MM='{"audio":32768,"video":512}'
fi
export AERO_LIMIT="${AERO_LIMIT:-}"
export AERO_EXTRA_MODEL_ARGS="${AERO_EXTRA_MODEL_ARGS:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/run_shards.sh"
