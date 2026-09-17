#!/usr/bin/env python
# coding=utf-8
"""Prepare the initialized Aero Realtime Codec 8B checkpoint.

Grafts Qwen3-VL-8B vision/language/LM-head weights, Qwen2-Audio conv weights and
Qwen3-Omni audio transformer/norm weights onto a codec model, initializes the
audio projector, expands the tokenizer with the Aero realtime tokens, and saves
the model, tokenizer and processor.

Every shard named by each source checkpoint's safetensors index is verified to
exist *before* any model is allocated.

    python scripts/models/prepare_aero_realtime_codec.py \
        --vision_model /sn-post/kckczhang/checkpoints/Qwen3-VL-8B-Instruct \
        --qwen2_audio_model /sn-post/kckczhang/checkpoints/Qwen2-Audio-7B-Instruct \
        --qwen3_omni_model /sn-post/kckczhang/checkpoints/Qwen3-Omni-30B-A3B-Instruct \
        --output_dir /sn-post/kckczhang/checkpoints/aero-realtime-codec-8B-init
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Reuse the battle-tested Aero init helpers from the engine tools directory.
sys.path.insert(0, "/sn-post/kckczhang/lmms-engine/tools/prepare_init_weight")


def verify_checkpoint_shards(model_dir: str) -> None:
    """Fail before allocation if any indexed shard is missing."""
    import json

    d = Path(model_dir)
    if not d.exists():
        raise FileNotFoundError(f"checkpoint directory does not exist: {model_dir}")
    index = d / "model.safetensors.index.json"
    missing = []
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        for shard in sorted(set(weight_map.values())):
            if not (d / shard).exists():
                missing.append(str((d / shard).resolve()))
    else:
        # Single-file checkpoint: require at least one .safetensors.
        if not list(d.glob("*.safetensors")):
            missing.append(str((d / "*.safetensors").resolve()))
    if missing:
        print("MISSING shards:", file=sys.stderr)
        for m in missing:
            print("  " + m, file=sys.stderr)
        raise SystemExit(2)
    print(f"  verified shards for {model_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Aero Realtime Codec initial weights")
    parser.add_argument("--vision_model", required=True)
    parser.add_argument("--qwen2_audio_model", required=True)
    parser.add_argument("--qwen3_omni_model", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--backbone_family", default="qwen3_vl")
    parser.add_argument("--audio_padding_mode", default="symmetric", choices=["causal", "symmetric"])
    parser.add_argument("--downsample_factor", type=int, default=4)
    parser.add_argument("--skip_weights", action="store_true")
    args = parser.parse_args()

    # ---- Step 1: verify every referenced shard before allocating anything ----
    print("Verifying source checkpoints...")
    for d in (args.vision_model, args.qwen2_audio_model, args.qwen3_omni_model):
        verify_checkpoint_shards(d)

    # ---- Delegate to the codec-aware preparation routine ----
    import os, sys as _sys
    _sys.path.insert(0, os.path.join(REPO_ROOT, "scripts", "models"))
    from codec_prep.prepare_codec import prepare_init

    return prepare_init(
        vision_model_id=args.vision_model,
        qwen2_audio_model_id=args.qwen2_audio_model,
        qwen3_omni_model_id=args.qwen3_omni_model,
        output_dir=args.output_dir,
        backbone_family=args.backbone_family,
        audio_padding_mode=args.audio_padding_mode,
        downsample_factor=args.downsample_factor,
        skip_weights=args.skip_weights,
    )


if __name__ == "__main__":
    raise SystemExit(main())
