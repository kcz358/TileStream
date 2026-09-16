#!/usr/bin/env python
# coding=utf-8
"""Phase A worker: run codec-video-prep over each unique video.

Runs ONLY in the ``codec-video-prep`` environment (numpy<2).  It never imports
torch/transformers.  Videos are processed with a multiprocessing pool; failures
are recorded and do not abort the run.

    <codec-python> scripts/data/_codec_worker.py \
        --codec-args <out>/codec_args.json \
        --videos-file <out>/videos_to_process.json \
        --artifacts-root <out>/raw
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Optional

def _video_key(abs_path: str) -> str:
    return hashlib.sha1(abs_path.encode("utf-8")).hexdigest()[:16]


def _codec_args(codec: Dict[str, Any]) -> Dict[str, Any]:
    c = codec
    return dict(
        frame_sampling_mode=str(c.get("frame_sampling_mode", "fps")),
        sample_fps=float(c.get("sample_fps", 30.0)),
        grouping_mode=str(c.get("grouping_mode", "fixed")),
        group_size=int(c.get("group_size", 32)),
        images_per_group=int(c.get("images_per_group", 4)),
        patch=int(c.get("patch_size", 16)),
        block_size=int(c.get("block_size", 2)),
        max_pixels=int(c.get("max_pixels", 360448)),
        max_dim=int(c.get("max_dim", 672)),
        canvas_format=str(c.get("canvas_format", "jpg")),
        avoid_keyframes=bool(c.get("avoid_keyframes", False)),
    )


def _process_one(args_tuple) -> Dict[str, Any]:
    video_path, artifact_dir, codec_kwargs = args_tuple
    os.makedirs(artifact_dir, exist_ok=True)
    try:
        # Imported here so the module stays importable without the wheel.
        from codec_video_prep.api import run_bitcost_readiness, BitcostReadinessConfig

        cfg = BitcostReadinessConfig(video=video_path, out_dir=artifact_dir, **codec_kwargs)
        result = run_bitcost_readiness(cfg)
        return {
            "video_path": video_path,
            "artifact_dir": artifact_dir,
            "ok": True,
            "meta_path": str(result.meta_path),
            "num_canvases": len(result.canvas_files),
        }
    except Exception as e:  # noqa: BLE001 - recorded, not raised
        return {
            "video_path": video_path,
            "artifact_dir": artifact_dir,
            "ok": False,
            "exception": type(e).__name__,
            "message": str(e),
            "traceback": traceback.format_exc(),
        }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--codec-args", required=True, help="JSON file of codec kwargs")
    parser.add_argument("--videos-file", required=True)
    parser.add_argument("--artifacts-root", required=True)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--threads-per-worker", type=int, default=0)
    args = parser.parse_args(argv)

    with open(args.codec_args, "r", encoding="utf-8") as f:
        codec_cfg = json.load(f)
    with open(args.videos_file, "r", encoding="utf-8") as f:
        videos = json.load(f)

    codec_kwargs = _codec_args(codec_cfg.get("codec", {}))
    num_workers = args.num_workers or int(codec_cfg.get("num_workers", max(1, (os.cpu_count() or 4) // 2)))
    threads = args.threads_per_worker or int(codec_cfg.get("threads_per_worker", 2))
    # Keep each worker's native decode threads modest: total = workers * threads.
    os.environ.setdefault("CV_READER_FAST_THREAD_COUNT", str(max(1, threads)))

    os.makedirs(args.artifacts_root, exist_ok=True)
    jobs = []
    for v in videos:
        vp = v["video_path"]
        adir = os.path.join(args.artifacts_root, _video_key(vp))
        jobs.append((vp, adir, codec_kwargs))

    print(f"[phase A] processing {len(jobs)} unique videos with {num_workers} workers")
    results: List[Dict[str, Any]] = []
    if num_workers <= 1:
        for j in jobs:
            r = _process_one(j)
            results.append(r)
            print(("  ok  " if r["ok"] else "  FAIL") + f" {r['video_path']}")
    else:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=num_workers) as pool:
            for r in pool.imap_unordered(_process_one, jobs):
                results.append(r)
                print(("  ok  " if r["ok"] else "  FAIL") + f" {r['video_path']}")

    failures = [r for r in results if not r["ok"]]
    summary = {
        "total": len(results),
        "ok": len(results) - len(failures),
        "failed": len(failures),
        "jobs": results,
    }
    with open(os.path.join(args.artifacts_root, "phase_a_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[phase A] ok={summary['ok']} failed={summary['failed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
