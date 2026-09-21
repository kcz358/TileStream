# coding=utf-8
"""CLI entry point for the Aero Realtime Codec checkpoint merger.

Usage:
    python -m aero_realtime.merger --checkpoint_path checkpoint-800 --output_path merged
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .fsdp2 import AeroRealtimeCodecMerger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge Aero Realtime Codec FSDP2 sharded checkpoints")
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the sharded checkpoint directory (e.g. checkpoint-800)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Where to save the merged checkpoint. Defaults to checkpoint_path",
    )
    parser.add_argument(
        "--checkpoint_type",
        type=str,
        default="regular",
        choices=["regular", "ema"],
        help="Type of checkpoint to merge: 'regular' or 'ema'",
    )
    parser.add_argument(
        "--model_general_type",
        type=str,
        default=None,
        choices=["causal_lm", "masked_lm", "image_text_to_text", "general"],
        help="Override the AutoModel class used to instantiate the merged model.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")

    output_path = Path(args.output_path) if args.output_path else None

    print(f"Merging {args.checkpoint_type} checkpoint from {checkpoint_path}")
    merger = AeroRealtimeCodecMerger(checkpoint_type=args.checkpoint_type)
    result_path = merger.merge(
        checkpoint_path,
        output_path=output_path,
        model_general_type=args.model_general_type,
    )
    print(f"Merged checkpoint saved to: {result_path}")


if __name__ == "__main__":
    main()
