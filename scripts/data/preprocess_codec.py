#!/usr/bin/env python
# coding=utf-8
"""Codec debug preprocessing CLI (Phase A + Phase B).

Phase A runs in the ``codec-video-prep`` environment (numpy<2) and produces one
raw artifact directory per unique video.  Phase B runs in this (training)
environment: it restores sparse frames, caches audio features, and writes the
manifest + shards.

Both phases are driven from a single YAML config; the codec interpreter is
selected with ``--codec-python`` (or the ``codec_python`` config field).

    python scripts/data/preprocess_codec.py --config scripts/data/codec_debug.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

from omegaconf import OmegaConf


def _load_yaml(path: str) -> Dict[str, Any]:
    """Load YAML with OmegaConf so ``${var}`` interpolation resolves."""
    return OmegaConf.to_container(OmegaConf.load(path), resolve=True)


def _resolve(path: str) -> str:
    return os.path.abspath(os.path.expanduser(os.path.expandvars(path)))


def _phase_a_command(
    codec_python: str,
    codec_args_file: str,
    videos_file: str,
    artifacts_root: str,
) -> List[str]:
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_codec_worker.py")
    return [
        codec_python,
        script,
        "--codec-args", codec_args_file,
        "--videos-file", videos_file,
        "--artifacts-root", artifacts_root,
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Codec debug preprocessing")
    parser.add_argument("--config", required=True, help="YAML config path")
    parser.add_argument("--codec-python", default=None, help="Interpreter for Phase A")
    parser.add_argument("--skip-phase-a", action="store_true", help="Reuse existing artifacts")
    parser.add_argument("--skip-phase-b", action="store_true", help="Only run codec extraction")
    args = parser.parse_args(argv)

    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(here, "..", ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, os.path.join(repo_root, "src"))

    cfg = _load_yaml(args.config)
    output_root = _resolve(cfg["output_root"])
    artifacts_root = _resolve(cfg.get("artifacts_root", os.path.join(output_root, "raw")))
    codec_python = args.codec_python or cfg.get("codec_python") or sys.executable
    os.makedirs(output_root, exist_ok=True)
    os.makedirs(artifacts_root, exist_ok=True)

    # ----- dataset selection (dedup by video key) -------------------------
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from codec_prep.select import select_debug_samples

    selection = select_debug_samples(cfg)
    videos_file = os.path.join(output_root, "videos_to_process.json")
    with open(videos_file, "w", encoding="utf-8") as f:
        json.dump(selection.unique_videos, f, ensure_ascii=False, indent=2)
    print(
        f"[select] samples={len(selection.samples)} unique_videos={len(selection.unique_videos)}"
    )
    print(f"[select] categories={selection.category_counts}")

    # ----- Phase A: codec extraction over unique videos -------------------
    codec_args_file = os.path.join(output_root, "codec_args.json")
    with open(codec_args_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "codec": cfg["codec"],
                "num_workers": int(cfg.get("num_workers", 8)),
                "threads_per_worker": int(cfg.get("threads_per_worker", 2)),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    if not args.skip_phase_a:
        t0 = time.time()
        cmd = _phase_a_command(codec_python, codec_args_file, videos_file, artifacts_root)
        print(f"[phase A] {' '.join(cmd)}")
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"[phase A] exited with {rc}", file=sys.stderr)
            return rc
        print(f"[phase A] done in {time.time() - t0:.1f}s")

    if args.skip_phase_b:
        return 0

    # ----- Phase B: artifacts -> manifest + shards ------------------------
    from codec_prep.preprocess import run_phase_b

    rc = run_phase_b(
        cfg=cfg,
        selection=selection,
        artifacts_root=artifacts_root,
        output_root=output_root,
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
