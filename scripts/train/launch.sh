#!/bin/bash
set -euo pipefail

if [[ -n "${PYTORCH_CUDA_ALLOC_CONF:-}" ]]; then
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF},expandable_segments:True"
else
    export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
fi

STAGE="${1:-}"
if [[ -n "${STAGE}" ]]; then
    shift
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOG_DIR="${REPO_DIR}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${STAGE}_$(date +%Y%m%d_%H%M%S)_$$.log"

run_training() {
    echo "Logging to ${LOG_FILE}"
    "$@" 2>&1 | tee "${LOG_FILE}"
}

case "${STAGE}" in
    stage1|stage2)
        NGPUS="${NGPUS:-8}"
        : "${AERO_WORKSPACE:?Set AERO_WORKSPACE to the directory containing data/, pretrained_models/, and output/}"
        if [[ "${STAGE}" == "stage2" ]]; then
            : "${AERO_STAGE1_MODEL:?Set AERO_STAGE1_MODEL to the merged Stage 1 checkpoint}"
        fi
        run_training torchrun --nproc_per_node="${NGPUS}" \
            -m lmms_engine.launch.cli \
            --config-path "${SCRIPT_DIR}" \
            --config-name "${STAGE}" \
            "$@"
        ;;
    codec|codec_debug)
        NGPUS="${NGPUS:-8}"
        CONFIG_PATH="${SCRIPT_DIR}"
        CONFIG_NAME="codec_debug"
        if [[ $# -gt 0 && ( "$1" == *.yaml || "$1" == *.yml ) ]]; then
            CONFIG_FILE="$(realpath "$1")"
            if [[ ! -f "${CONFIG_FILE}" ]]; then
                echo "Config does not exist: ${CONFIG_FILE}" >&2
                exit 2
            fi
            CONFIG_PATH="$(dirname "${CONFIG_FILE}")"
            CONFIG_NAME="$(basename "${CONFIG_FILE}")"
            CONFIG_NAME="${CONFIG_NAME%.*}"
            shift
        fi
        run_training torchrun --nproc_per_node="${NGPUS}" \
            -m aero_realtime.train \
            --config-path "${CONFIG_PATH}" \
            --config-name "${CONFIG_NAME}" \
            "$@"
        ;;
    *)
        echo "Usage: AERO_WORKSPACE=/path/to/workspace $0 {stage1|stage2} [overrides...]" >&2
        echo "       $0 codec [CONFIG.yaml] [overrides...]" >&2
        exit 2
        ;;
esac
