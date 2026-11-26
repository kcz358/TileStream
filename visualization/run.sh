#!/bin/bash
# Serve the Aero Realtime parquet visualizer.
#
#   visualization/run.sh [PORT] [PARQUET]
#
# Then open http://<host>:<PORT> and enter the parquet path, data folder and
# model type. Click "Generate video" to run the real stream/codec processor.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${TILESTREAM_PYTHON:-${REPO_ROOT}/.venv/bin/python}"

PORT="${1:-8000}"
PARQUET="${2:-}"

exec "${PYTHON}" "${SCRIPT_DIR}/server.py" --port "$PORT" --parquet "$PARQUET"
