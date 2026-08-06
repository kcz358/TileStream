#!/bin/bash
# =============================================================================
# Aero Realtime multi-GPU evaluation shard runner.
#
# Reads its config from AERO_* environment variables.
# For each task in $AERO_TASKS:
#   1. probe dataset size via lmms-eval Task API
#   2. split into $AERO_NUM_SHARDS contiguous slices (--offset/--limit per shard)
#   3. fan out one ``python -m lmms_eval`` subprocess per shard, each pinned
#      to its own slice of GPUs ($AERO_TP cards/shard)
#   4. wait + assert exit codes
#   5. merge per-shard ``*_samples_<task>.jsonl`` files and re-run aggregation
#
# Outputs land in $AERO_OUTPUT_DIR/<task>/{shards/<k>/, merged/results.json,
# merged/<task>_samples.jsonl}.
# =============================================================================
set -euo pipefail

: "${AERO_MODEL_PATH:?}"
: "${AERO_TASKS:?}"
: "${AERO_NUM_SHARDS:?}"
: "${AERO_TP:?}"
: "${AERO_BATCH_SIZE:?}"
: "${AERO_MODE:?}"
: "${AERO_VIDEO_MAX_FRAMES:?}"
: "${AERO_AUDIO_CHUNK_MS:?}"
: "${AERO_MAX_MODEL_LEN:?}"
: "${AERO_GPU_MEM_UTIL:?}"
: "${AERO_ENFORCE_EAGER:?}"
: "${AERO_LIMIT_MM:?}"
: "${AERO_OUTPUT_DIR:?}"
AERO_LIMIT="${AERO_LIMIT:-}"
AERO_EXTRA_MODEL_ARGS="${AERO_EXTRA_MODEL_ARGS:-}"
AERO_OUTPUT_DIR="$(python -c 'import os; print(os.path.abspath(os.environ["AERO_OUTPUT_DIR"]))')"
export AERO_OUTPUT_DIR

# Force the decord reader to avoid optional torchcodec/FFmpeg dependencies.
export FORCE_QWENVL_VIDEO_READER="${FORCE_QWENVL_VIDEO_READER:-decord}"

: "${AERO_LMMS_EVAL_DIR:?Set AERO_LMMS_EVAL_DIR to the LMMs-Eval checkout}"
: "${AERO_DEPLOY_CONFIG:?Set AERO_DEPLOY_CONFIG to aero_realtime.yaml}"
REPO="${AERO_LMMS_EVAL_DIR}"
DEPLOY="${AERO_DEPLOY_CONFIG}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "${REPO}"

# Total visible GPUs must accommodate NUM_SHARDS × TP.
ALL_GPUS=$(python -c 'import torch; print(torch.cuda.device_count())')
NEED=$(( AERO_NUM_SHARDS * AERO_TP ))
if [[ "${ALL_GPUS}" -lt "${NEED}" ]]; then
    echo "[run_shards] ERROR: have ${ALL_GPUS} GPUs but need NUM_SHARDS(${AERO_NUM_SHARDS}) × TP(${AERO_TP}) = ${NEED}" >&2
    exit 2
fi

# ── Build common model_args (everything except per-shard offsets) ─────────────
MODEL_ARGS="pretrained=${AERO_MODEL_PATH}"
MODEL_ARGS+=",deploy_config=${DEPLOY}"
MODEL_ARGS+=",audio_chunk_ms=${AERO_AUDIO_CHUNK_MS}"
MODEL_ARGS+=",video_max_frames=${AERO_VIDEO_MAX_FRAMES}"
MODEL_ARGS+=",mode=${AERO_MODE}"
MODEL_ARGS+=",enforce_eager=${AERO_ENFORCE_EAGER}"
MODEL_ARGS+=",gpu_memory_utilization=${AERO_GPU_MEM_UTIL}"
MODEL_ARGS+=",max_model_len=${AERO_MAX_MODEL_LEN}"
MODEL_ARGS+=",limit_mm_per_prompt=${AERO_LIMIT_MM}"
if [[ "${AERO_TP}" -gt 1 ]]; then
    MODEL_ARGS+=",tensor_parallel_size=${AERO_TP}"
fi
if [[ -n "${AERO_EXTRA_MODEL_ARGS}" ]]; then
    MODEL_ARGS+=",${AERO_EXTRA_MODEL_ARGS}"
fi

# Hard-coded dataset sizes per supported task. Probing via lmms-eval's task
# API at runtime is fragile -- importing lmms_eval pulls in torch/NCCL banners
# that pollute the $() capture, and the API can crash on partial installs.
# Add a row here when you support a new task.
declare -A TASK_SIZE=(
    [videomme]=2700
    [ovo_backward]=631
    [ovo_forward]=172
    [ovo_realtime]=837
    [streamingbench_real]=2500
    [streamingbench_omni]=1000
    [streamingbench_contextual]=500
    [streamingbench_sequential]=250
    [streamingbench_proactive]=250
    [qivd]=2900
)

# ── Iterate tasks ─────────────────────────────────────────────────────────────
IFS=',' read -ra TASK_LIST <<< "${AERO_TASKS}"

for TASK in "${TASK_LIST[@]}"; do
    TASK="$(echo "${TASK}" | xargs)"
    [[ -z "${TASK}" ]] && continue

    TASK_OUT="${AERO_OUTPUT_DIR}/${TASK}"
    SHARD_DIR="${TASK_OUT}/shards"
    MERGED_DIR="${TASK_OUT}/merged"
    if [[ -d "${TASK_OUT}" ]] && [[ -n "$(find "${TASK_OUT}" -mindepth 1 -print -quit)" ]]; then
        echo "[run_shards] ERROR: output directory is not empty: ${TASK_OUT}" >&2
        exit 5
    fi
    mkdir -p "${SHARD_DIR}" "${MERGED_DIR}"

    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "  Task: ${TASK}"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    # 1) Look up dataset size from the table; honor AERO_LIMIT if set.
    if [[ -z "${TASK_SIZE[$TASK]+x}" ]]; then
        echo "[run_shards] ERROR: task '${TASK}' missing from TASK_SIZE table" >&2
        exit 3
    fi
    TOTAL="${TASK_SIZE[$TASK]}"
    if [[ -n "${AERO_LIMIT}" ]]; then
        if (( AERO_LIMIT < TOTAL )); then
            TOTAL="${AERO_LIMIT}"
        fi
    fi
    echo "[run_shards] ${TASK}: total samples = ${TOTAL}"

    # 2) Compute contiguous shard slices. Use ceil-division so last shard may
    #    be slightly smaller than the others.
    PER_SHARD=$(( (TOTAL + AERO_NUM_SHARDS - 1) / AERO_NUM_SHARDS ))
    echo "[run_shards] ${TASK}: ${AERO_NUM_SHARDS} shards × up to ${PER_SHARD} samples"

    # 3) Fan out subprocesses.
    declare -a PIDS=()
    declare -a SHARD_TAGS=()
    for ((k=0; k<AERO_NUM_SHARDS; k++)); do
        OFFSET=$(( k * PER_SHARD ))
        if [[ "${OFFSET}" -ge "${TOTAL}" ]]; then
            break
        fi
        REMAINING=$(( TOTAL - OFFSET ))
        SHARD_LIMIT=$(( PER_SHARD < REMAINING ? PER_SHARD : REMAINING ))

        GPU_START=$(( k * AERO_TP ))
        GPU_END=$(( GPU_START + AERO_TP - 1 ))
        DEVICES=$(seq -s, "${GPU_START}" "${GPU_END}")

        K_DIR="${SHARD_DIR}/${k}"
        mkdir -p "${K_DIR}"

        echo "[run_shards] launching shard ${k}: GPUs=${DEVICES} offset=${OFFSET} limit=${SHARD_LIMIT}"
        (
            # Each shard owns its own process group and port.
            unset MASTER_ADDR MASTER_PORT RANK LOCAL_RANK WORLD_SIZE \
                  LOCAL_WORLD_SIZE NODE_RANK GROUP_RANK
            CUDA_VISIBLE_DEVICES="${DEVICES}" \
            accelerate launch \
                --num_processes 1 \
                --num_machines 1 \
                --machine_rank 0 \
                --main_process_port $(( 29500 + k )) \
                -m lmms_eval \
                --model aero_realtime_vllm \
                --model_args "${MODEL_ARGS}" \
                --tasks "${TASK}" \
                --batch_size "${AERO_BATCH_SIZE}" \
                --output_path "${K_DIR}" \
                --log_samples \
                --offset "${OFFSET}" \
                --limit "${SHARD_LIMIT}" \
                > "${K_DIR}/stdout.log" 2>&1
            python - "${K_DIR}" "${TASK}" <<'PY'
import pathlib
import sys

output_dir = pathlib.Path(sys.argv[1])
task = sys.argv[2]
if not list(output_dir.rglob(f"*_samples_{task}.jsonl")):
    raise SystemExit(f"No '*_samples_{task}.jsonl' produced under {output_dir}")
PY
        ) &
        PIDS+=($!)
        SHARD_TAGS+=("shard-${k}")
    done

    # 4) Wait + assert exit codes.
    echo "[run_shards] ${TASK}: waiting for ${#PIDS[@]} shard(s) at $(date -u +%H:%M:%S) UTC"
    FAILED=0
    for i in "${!PIDS[@]}"; do
        pid="${PIDS[i]}"
        if wait "${pid}"; then
            rc=0
        else
            rc=$?
        fi
        echo "[run_shards] ${SHARD_TAGS[i]} (pid=${pid}) exited rc=${rc} at $(date -u +%H:%M:%S) UTC"
        if [[ "${rc}" -ne 0 ]]; then
            echo "[run_shards] ERROR: ${SHARD_TAGS[i]} failed (see ${SHARD_DIR}/${i}/stdout.log)" >&2
            FAILED=1
        fi
    done
    if [[ "${FAILED}" -ne 0 ]]; then
        echo "[run_shards] ${TASK}: aborting due to shard failure(s)" >&2
        exit 4
    fi

    # 5) Merge shard jsonl files + recompute aggregation.
    echo "[run_shards] ${TASK}: aggregating shards"
    python "${SCRIPT_DIR}/aggregate_shards.py" \
        --task "${TASK}" \
        --shard-dir "${SHARD_DIR}" \
        --output-dir "${MERGED_DIR}"

done

echo "[run_shards] all done"
