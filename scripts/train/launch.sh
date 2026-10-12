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
CONFIG_PATH="${SCRIPT_DIR}"
CONFIG_NAME="${STAGE}"

# Multi-node settings. Defaults reproduce single-node behavior; set WORLD_SIZE,
# RANK, MASTER_ADDR, MASTER_PORT and GPU_NUM_PER_NODE to launch across nodes.
export MASTER_ADDR="${MASTER_ADDR:-localhost}"
export MASTER_PORT="${MASTER_PORT:-23456}"
NNODES="${WORLD_SIZE:-1}"
NODE_RANK="${RANK:-0}"
GPU_PER_NODE="${GPU_NUM_PER_NODE:-${NGPUS:-$(nvidia-smi -L | wc -l)}}"

run_training() {
    local run_name timestamp console_tee
    run_name="$("${PYTHON_EXEC:-python}" - "${CONFIG_PATH}" "${CONFIG_NAME}" "$@" <<'PY'
import sys

import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

config_path, config_name, *overrides = sys.argv[1:]
with initialize_config_dir(version_base=None, config_dir=config_path):
    config = compose(config_name=config_name, overrides=overrides)
    config_yaml = OmegaConf.select(config, "config_yaml")
    if config_yaml:
        with open(config_yaml) as source:
            config.update(yaml.safe_load(source))
    run_name = OmegaConf.select(config, "trainer_args.run_name") or config_name
    print(str(run_name).replace("/", "_").replace("\\", "_"))
PY
    )"
    timestamp="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
    LOG_DIR="${REPO_DIR}/logs/${run_name}_${timestamp}"
    NODE_LOG_DIR="${LOG_DIR}/world_size_$((NNODES * GPU_PER_NODE))/node_rank_${NODE_RANK}"
    mkdir -p "${NODE_LOG_DIR}"
    console_tee="0"
    if [[ "${NODE_RANK}" == "0" ]]; then
        console_tee="0:3"
    fi
    echo "Logging to ${LOG_DIR}"
    torchrun_dist \
        --log-dir="${NODE_LOG_DIR}" \
        --redirects=3 \
        --tee="${console_tee}" \
        -m "${TRAIN_MODULE}" \
        --config-path "${CONFIG_PATH}" \
        --config-name "${CONFIG_NAME}" \
        "$@" 2>&1 | tee -a "${NODE_LOG_DIR}/launcher.log"
}

torchrun_dist() {
    torchrun \
        --nnodes="${NNODES}" \
        --node_rank="${NODE_RANK}" \
        --master_addr="${MASTER_ADDR}" \
        --master_port="${MASTER_PORT}" \
        --nproc_per_node="${GPU_PER_NODE}" \
        "$@"
}

case "${STAGE}" in
    stage1|stage2)
        : "${AERO_WORKSPACE:?Set AERO_WORKSPACE to the directory containing data/, pretrained_models/, and output/}"
        if [[ "${STAGE}" == "stage2" ]]; then
            : "${AERO_STAGE1_MODEL:?Set AERO_STAGE1_MODEL to the merged Stage 1 checkpoint}"
        fi
        TRAIN_MODULE="lmms_engine.launch.cli"
        run_training "$@"
        ;;
    codec|codec_debug)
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
        TRAIN_MODULE="aero_realtime.train"
        run_training "$@"
        ;;
    *)
        echo "Usage: AERO_WORKSPACE=/path/to/workspace $0 {stage1|stage2} [overrides...]" >&2
        echo "       $0 codec [CONFIG.yaml] [overrides...]" >&2
        echo "" >&2
        echo "Multi-node: set WORLD_SIZE=<nodes> RANK=<node_index> MASTER_ADDR=<host0> \\" >&2
        echo "            MASTER_PORT=<port> GPU_NUM_PER_NODE=<gpus> on every node." >&2
        exit 2
        ;;
esac
