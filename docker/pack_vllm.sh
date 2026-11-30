#!/bin/bash
# Snapshot the vLLM fork working tree (incl. uncommitted changes) into docker/wheels/vllm-aero.tar.gz.
set -euo pipefail
SRC="${1:?usage: pack_vllm.sh <vllm-checkout>}"
OUT="$(cd "$(dirname "$0")" && pwd)/wheels/vllm-aero.tar.gz"
REF=$(git -C "$SRC" stash create)
git -C "$SRC" archive --format=tar.gz -o "$OUT.tmp" "${REF:-HEAD}"
mv "$OUT.tmp" "$OUT"
echo "packed $(git -C "$SRC" rev-parse --short HEAD)${REF:+ +uncommitted} -> $OUT"
