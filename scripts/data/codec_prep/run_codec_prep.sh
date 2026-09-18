#!/bin/bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 7 ]]; then
    echo "Usage: $0 VIDEO_LIST DATA_FOLDER PROCESSOR_NAME [NUM_WORKERS] [THREADS_PER_WORKER] [MAX_SHARD_GB] [CODEC_CONFIG_JSON]" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON="${AERO_PYTHON:-${REPO_ROOT}/.venv/bin/python}"

COMMAND=(
    "${PYTHON}" "${SCRIPT_DIR}/prepare.py"
    "$(realpath "$1")"
    "$(realpath -m "$2")"
    "$(realpath "$3")"
    --num-workers "${4:-32}"
    --threads-per-worker "${5:-2}"
    --max-shard-gb "${6:-10}"
)

if [[ -n "${7:-}" ]]; then
    COMMAND+=(--codec-config "$(realpath "$7")")
fi

exec "${COMMAND[@]}"
