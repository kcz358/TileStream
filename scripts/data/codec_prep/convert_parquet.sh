#!/bin/bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: $0 INPUT_PARQUET SOURCE_DATA_FOLDER CODEC_DATA_FOLDER OUTPUT_PARQUET" >&2
    exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON="${AERO_PYTHON:-${REPO_ROOT}/.venv/bin/python}"

exec "${PYTHON}" "${SCRIPT_DIR}/convert_parquet.py" "$1" "$2" "$3" "$4"
