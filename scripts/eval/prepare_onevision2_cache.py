#!/usr/bin/env python
"""Precompute OneVision-2 / Mage-VL codec canvases for eval tasks (cv-preinfer)."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from prepare_codec_cache import _collect_tasks


def _build(args: tuple) -> tuple[str, str | None]:
    from aero_realtime.eval.models.onevision2_vllm import OneVision2Codec

    (path, start, end), model, cache_dir, max_pixels = args
    try:
        OneVision2Codec(model, cache_dir, max_pixels).prepare(path, start, end)
        return path, None
    except Exception as exc:
        return path, f"{type(exc).__name__}: {str(exc)[-500:]}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("cache_dir")
    parser.add_argument("--tasks", required=True)
    parser.add_argument("--max-pixels", type=int, default=150000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=32)
    args = parser.parse_args()

    names = [name.strip() for name in args.tasks.split(",") if name.strip()]
    requests = [r for r in _collect_tasks(names, args.limit, 0) if r[1] is not None]
    print(f"[ov2-cache] {len(requests)} requests -> {args.cache_dir}", flush=True)
    work = [(r, args.model, args.cache_dir, args.max_pixels) for r in requests]
    from tqdm import tqdm

    with mp.get_context("spawn").Pool(args.num_workers) as pool:
        results = list(tqdm(pool.imap_unordered(_build, work, chunksize=1), total=len(work)))
    failures = [(path, error) for path, error in results if error]
    for path, error in failures:
        print(f"[ov2-cache] FAIL {path}: {error}", flush=True)
    print(f"[ov2-cache] done: {len(work) - len(failures)} ok, {len(failures)} failed")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
