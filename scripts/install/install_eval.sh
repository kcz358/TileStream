#!/usr/bin/env bash
#
# install_eval.sh
# ---------------------------------------------------------------------------
# Create a dedicated evaluation environment and install the `eval` extra:
#   - lmms-eval from GitHub main
#   - the TileStream vLLM fork from GitHub, reusing the official precompiled CUDA
#     wheel so only the fork's Python changes are installed (no CUDA rebuild)
#
# The training stack is never installed. The venv is separate from the training
# `.venv` so neither environment can break the other.
#
# Usage:
#   bash scripts/install/install_eval.sh                 # defaults
#   TILESTREAM_EVAL_VENV=.venv-eval bash scripts/install/install_eval.sh
#
# Environment overrides:
#   TILESTREAM_EVAL_VENV            venv path (default: <repo>/.venv-eval)
#   TILESTREAM_VLLM_DIR             TileStream vLLM checkout (default: <repo>/third_party/vllm if present, else <repo>/../vllm)
#   VLLM_PRECOMPILED_WHEEL_COMMIT  base commit with a precompiled wheel
#   VLLM_PRECOMPILED_WHEEL_VARIANT cu129 | cu130 (default: cu129)
# ---------------------------------------------------------------------------
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

TILESTREAM_EVAL_VENV="${TILESTREAM_EVAL_VENV:-${REPO_ROOT}/.venv-eval}"
if [[ -z "${TILESTREAM_VLLM_DIR:-}" ]]; then
    if [[ -f "${REPO_ROOT}/third_party/vllm/setup.py" ]]; then
        TILESTREAM_VLLM_DIR="${REPO_ROOT}/third_party/vllm"
    else
        TILESTREAM_VLLM_DIR="$(cd "${REPO_ROOT}/.." && pwd)/vllm"
    fi
fi

# Base commit of the fork that has an official precompiled wheel. The fork HEAD
# is a feature commit the nightly builder never saw, so the precompiled install
# must resolve kernels from this ancestor instead. Verified reachable at
# https://wheels.vllm.ai/<commit>/<variant>/vllm/metadata.json.
VLLM_PRECOMPILED_WHEEL_COMMIT="${VLLM_PRECOMPILED_WHEEL_COMMIT:-98dff2a81d747d1dba01a47f939f48c3526d4206}"
VLLM_PRECOMPILED_WHEEL_VARIANT="${VLLM_PRECOMPILED_WHEEL_VARIANT:-cu129}"

info() { printf '\033[1;34m[info]\033[0m  %s\n' "$*"; }
error() { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; }

if ! command -v uv >/dev/null 2>&1; then
    error "uv not found. Install it first: curl -LsSf https://astral.sh/uv/install.sh | sh"
    exit 1
fi
if [[ ! -f "${TILESTREAM_VLLM_DIR}/setup.py" ]]; then
    error "TileStream vLLM checkout not found at ${TILESTREAM_VLLM_DIR}. Set TILESTREAM_VLLM_DIR."
    exit 1
fi

export VIRTUAL_ENV="${TILESTREAM_EVAL_VENV}"
export PATH="${TILESTREAM_EVAL_VENV}/bin:${PATH}"

info "Creating evaluation venv at ${TILESTREAM_EVAL_VENV}"
if [[ ! -x "${TILESTREAM_EVAL_VENV}/bin/python" ]]; then
    uv venv --python 3.12 --seed "${TILESTREAM_EVAL_VENV}"
fi

info "Installing the TileStream vLLM fork (editable, precompiled kernels)"
info "  repo:    ${TILESTREAM_VLLM_DIR}"
info "  commit:  ${VLLM_PRECOMPILED_WHEEL_COMMIT} (${VLLM_PRECOMPILED_WHEEL_VARIANT})"
# Reuse the official precompiled CUDA wheel for the base commit and only install
# the fork's Python changes. --python is passed explicitly so this never lands
# in the vLLM checkout's own .venv.
META_URL="https://wheels.vllm.ai/${VLLM_PRECOMPILED_WHEEL_COMMIT}/${VLLM_PRECOMPILED_WHEEL_VARIANT}/vllm/metadata.json"
if command -v curl >/dev/null 2>&1; then
    HTTP_CODE="$(curl -s -o /dev/null -w '%{http_code}' -m 30 "${META_URL}" || echo 000)"
    if [[ "${HTTP_CODE}" != "200" ]]; then
        error "No precompiled wheel at ${META_URL} (HTTP ${HTTP_CODE})."
        exit 1
    fi
fi
(
    cd "${TILESTREAM_VLLM_DIR}"
    VLLM_USE_PRECOMPILED=1 \
        VLLM_PRECOMPILED_WHEEL_VARIANT="${VLLM_PRECOMPILED_WHEEL_VARIANT}" \
        VLLM_PRECOMPILED_WHEEL_COMMIT="${VLLM_PRECOMPILED_WHEEL_COMMIT}" \
        uv pip install --python "${TILESTREAM_EVAL_VENV}/bin/python" \
        --editable . --torch-backend=auto
)

info "Installing lmms-eval and the project (eval extra)"
# vLLM is already installed editable above, so it is installed separately here
# and excluded from the project resolution to avoid re-fetching the git fork and
# rebuilding it. lmms-eval comes from GitHub main.
uv pip install "lmms-eval[core] @ git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git@main"
uv pip install -e "${REPO_ROOT}" --no-deps

info "Verifying imports"
"${TILESTREAM_EVAL_VENV}/bin/python" - <<'PY'
from importlib.metadata import version
from lmms_eval.api.task import ConfigurableMessagesTask
import vllm
print("lmms_eval:", version("lmms_eval"))
print("vllm:", vllm.__version__)
PY

info "Done. Activate with: source ${TILESTREAM_EVAL_VENV}/bin/activate"
