#!/bin/bash
set -euo pipefail

# LLaVA-Video streaming QA pipeline. Modes map to the pipeline doc:
#   extract  -> steps 1-2 (index annotations, build evidence table)
#   refill   -> step 3 (vision model dense-captions the requested interval)
#   generate -> step 4 (text model writes A/B/C QA + caption) + step 5 program checks
#   check    -> step 6 (run stream/codec processors, inspect labels)
#
# Usage:
#   run.sh MODE MODEL BASE_URL [extra args...]
#
# CodeBuddy example:
#   export CODEBUDDY_API_KEY=...
#   run.sh extract  deepseek-v4.1-flash https://copilot.tencent.com/v2 \
#       --output-dir work/llava_video --target-videos work/llava_video/targets.txt
#   run.sh refill   deepseek-v4.1-flash https://copilot.tencent.com/v2 \
#       --evidence-dir work/llava_video
#   run.sh generate deepseek-v4.1-flash https://copilot.tencent.com/v2 \
#       --evidence-dir work/llava_video --output-parquet work/llava_video/qa.parquet
#   run.sh check    deepseek-v4.1-flash https://copilot.tencent.com/v2 \
#       --output-parquet work/llava_video/qa.parquet

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON="${TILESTREAM_PYTHON:-${REPO_ROOT}/.venv/bin/python}"

MODE="${1:?mode (extract|refill|generate|check)}"
MODEL="${2:-deepseek-v4.1-flash}"
BASE_URL="${3:-https://copilot.tencent.com/v2}"
shift 3 || true

exec "${PYTHON}" "${SCRIPT_DIR}/llava_video.py" \
    --mode "$MODE" --model "$MODEL" --base-url "$BASE_URL" \
    --api-key "${CODEBUDDY_API_KEY:-${OPENAI_API_KEY:-}}" "$@"
