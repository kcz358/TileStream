from __future__ import annotations

import asyncio
import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.benchmark_realtime.run_aero import build_parser, run


def parse_args() -> argparse.Namespace:
    parser = build_parser(
        default_video=ROOT / "assets" / "demo.mp4",
        default_output=ROOT / "results" / "offline_demo.jsonl",
    )
    parser.description = "Run Aero Realtime on the bundled offline video"
    parser.set_defaults(max_duration=60.0)
    return parser.parse_args()


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
