#!/bin/bash
set -euo pipefail

STAGE="${1:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "${STAGE}" in
    stage1|stage2)
        NGPUS="${NGPUS:-8}"
        : "${AERO_WORKSPACE:?Set AERO_WORKSPACE to the directory containing data/, pretrained_models/, and output/}"
        if [[ "${STAGE}" == "stage2" ]]; then
            : "${AERO_STAGE1_MODEL:?Set AERO_STAGE1_MODEL to the merged Stage 1 checkpoint}"
        fi
        torchrun --nproc_per_node="${NGPUS}" \
            -m lmms_engine.launch.cli \
            --config-path "${SCRIPT_DIR}" \
            --config-name "${STAGE}"
        ;;
    codec_debug)
        : "${AERO_CODEC_WORKSPACE:?Set AERO_CODEC_WORKSPACE to the directory containing data/ and checkpoints/}"
        NGPUS="${NGPUS:-1}"
        torchrun --nproc_per_node="${NGPUS}" \
            -m aero_realtime.train \
            --config-path "${SCRIPT_DIR}" \
            --config-name codec_debug
        ;;
    *)
        echo "Usage: AERO_WORKSPACE=/path/to/workspace $0 {stage1|stage2}" >&2
        echo "       AERO_CODEC_WORKSPACE=/path/to/workspace $0 codec_debug" >&2
        exit 2
        ;;
esac
