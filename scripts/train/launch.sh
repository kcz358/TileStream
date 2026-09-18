#!/bin/bash
set -euo pipefail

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
        run_training torchrun --nproc_per_node="${NGPUS}" \
            -m aero_realtime.train \
            --config-path "${SCRIPT_DIR}" \
            --config-name codec_debug \
            "$@"
        ;;
    *)
        echo "Usage: AERO_WORKSPACE=/path/to/workspace $0 {stage1|stage2} [overrides...]" >&2
        echo "       $0 codec [overrides...]" >&2
        exit 2
        ;;
esac
