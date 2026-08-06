#!/bin/bash
set -euo pipefail

STAGE="${1:-}"
NGPUS="${NGPUS:-8}"

if [[ "${STAGE}" != "stage1" && "${STAGE}" != "stage2" ]]; then
    echo "Usage: AERO_WORKSPACE=/path/to/workspace $0 {stage1|stage2}" >&2
    exit 2
fi
: "${AERO_WORKSPACE:?Set AERO_WORKSPACE to the directory containing data/, pretrained_models/, and output/}"
if [[ "${STAGE}" == "stage2" ]]; then
    : "${AERO_STAGE1_MODEL:?Set AERO_STAGE1_MODEL to the merged Stage 1 checkpoint}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

torchrun --nproc_per_node="${NGPUS}" \
    -m lmms_engine.launch.cli \
    --config-path "${SCRIPT_DIR}" \
    --config-name "${STAGE}"
