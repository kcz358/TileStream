#!/usr/bin/env python
# coding=utf-8
"""Precompute the eval codec cache offline.

Reuses each task's own media resolution (``Task.items`` / ``Task.build``) to
enumerate the exact video intervals the evaluation will request, then writes
safetensors under ``<cache_root>/<sha256(codec)>``. The eval
runtime reads those directly, so ``AeroStreamModel.preprocess`` no longer decodes
video on the fly for prefetched units.

The codec config must match ``eval_config.backend.codec`` byte for byte because
the cache key is its canonical ``sha256`` (defaults to the packaged backend).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from aero_realtime.eval.models.codec_utils import (
    CodecVideo,
    codec_audio_cache_file,
    codec_cache_file,
    codec_fingerprint,
    codec_video_bounds,
    preprocess_codec_video,
    load_cached_audio,
    save_audio_cache,
    save_codec_cache,
)


class _PathCollector:
    """Model stand-in that records the videos a task declares, decoding nothing."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, float | None, float | None]] = []
        self.seen: set[tuple[str, float | None, float | None]] = set()

    def _record(self, path: str, start: float | None = 0.0, end: float | None = None):
        request = (path, start, end)
        if request not in self.seen:
            self.seen.add(request)
            self.requests.append(request)

    def video_duration(self, video_path: str) -> float:
        from aero_realtime.eval.models.aero_stream_vllm import AeroStreamModel

        return AeroStreamModel.video_duration(self, video_path)

    def _dummy(self) -> CodecVideo:
        return CodecVideo(
            patches=torch.zeros((0, 2, 3, 16, 16), dtype=torch.float32),
            positions=torch.zeros((0, 3), dtype=torch.long),
            frame_pts=[],
            frame_patch_counts=[],
            source_grid_hw=[],
        )

    def preprocess(
        self, video_path: str, *, max_duration: float | None = None,
        video_start: float = 0.0, video_end: float | None = None,
        recent_video: bool = True,
    ) -> CodecVideo:
        start, end = codec_video_bounds(
            video_path, start=video_start, end=video_end, max_duration=max_duration,
        )
        self._record(video_path, start, end)
        return self._dummy()

    def load_audio(self, video_path: str) -> np.ndarray:
        self._record(video_path, None)
        return np.zeros(0, dtype=np.float32)


def _load_codec_config(path: str) -> dict[str, Any]:
    from omegaconf import OmegaConf

    loaded = OmegaConf.load(path)
    if not OmegaConf.is_dict(loaded):
        raise ValueError(f"codec config must be a mapping: {path}")
    codec = loaded
    for key in (
        "codec",
        "eval_config.backend.codec",
        "backend.codec",
        "dataset_config.extra_kwargs.codec",
    ):
        selected = OmegaConf.select(loaded, key)
        if selected is not None:
            codec = selected
            break
    codec = OmegaConf.to_container(codec, resolve=True)
    if not isinstance(codec, dict) or not codec:
        raise ValueError(f"no codec settings found in {path}")
    return codec


def _collect_tasks(
    task_names: list[str], limit: int | None, offset: int,
) -> list[tuple[str, float | None, float | None]]:
    from lmms_eval.tasks import TaskManager

    from aero_realtime.eval.task import Task

    tasks_dir = ROOT / "src" / "aero_realtime" / "eval" / "tasks"
    manager = TaskManager(include_path=str(tasks_dir), include_defaults=False)
    collector = _PathCollector()
    for name in task_names:
        task = manager.load_task_or_group(name)[name]
        if not isinstance(task, Task):
            raise TypeError(f"{name!r} did not resolve to a stream task")
        for unit_id in task.items(rank=0, world_size=1, limit=limit, offset=offset):
            task.build(unit_id, collector)
        print(f"[codec-cache] resolved {name}", flush=True)
    return collector.requests


def _build_one(args: tuple) -> tuple[str, str | None]:
    request, codec_config, cache_root, skip_existing = args
    video_path, start, end = request
    label = f"{video_path} [{start}, {end}]"
    target = (
        codec_audio_cache_file(cache_root, codec_config, video_path)
        if start is None
        else codec_cache_file(cache_root, codec_config, video_path, start=start, end=end)
    )
    if skip_existing and os.path.exists(target):
        return label, None
    try:
        from aero_realtime.eval.models.codec_utils import load_video_audio

        if start is None:
            audio = load_cached_audio(video_path, codec_config=codec_config, cache_root=cache_root)
            if audio is None:
                audio = load_video_audio(video_path)
            save_audio_cache(video_path, audio, codec_config=codec_config, cache_root=cache_root)
            return label, None
        video = preprocess_codec_video(video_path, codec_config=codec_config, start=start, end=end)
        audio = load_video_audio(video_path) if start == 0.0 and end is None else None
        save_codec_cache(
            video_path, video, audio, codec_config=codec_config, cache_root=cache_root,
            start=start, end=end,
        )
        return label, None
    except Exception as error:  # noqa: BLE001 - reported, not fatal
        return label, f"{type(error).__name__}: {error}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Precompute the eval codec cache")
    parser.add_argument("cache_root")
    parser.add_argument(
        "--codec-config",
        default=str(
            ROOT
            / "src"
            / "aero_realtime"
            / "configs"
            / "backend"
            / "aero_stream_vllm.yaml"
        ),
    )
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--tasks", help="comma-separated task names")
    sources.add_argument("--video-list", help="text file with one video path per line")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="recompute cached videos")
    args = parser.parse_args()

    codec_config = _load_codec_config(args.codec_config)
    fingerprint = codec_fingerprint(codec_config)
    cache_root = os.path.abspath(os.path.expanduser(args.cache_root))
    if args.video_list:
        paths = list(
            dict.fromkeys(
                line.strip()
                for line in Path(args.video_list).read_text().splitlines()
                if line.strip()
            )
        )
        paths = paths[
            args.offset : args.offset + args.limit if args.limit is not None else None
        ]
        requests = [(path, 0.0, None) for path in paths]
    else:
        task_names = [name.strip() for name in args.tasks.split(",") if name.strip()]
        requests = _collect_tasks(task_names, args.limit, args.offset)
    print(f"[codec-cache] {len(requests)} unique requests -> {cache_root}/{fingerprint}")

    work = [(request, codec_config, cache_root, not args.force) for request in requests]
    from tqdm import tqdm

    if args.num_workers <= 1:
        results = [_build_one(item) for item in tqdm(work, desc="codec-cache")]
    else:
        with mp.get_context("spawn").Pool(args.num_workers) as pool:
            results = list(
                tqdm(
                    pool.imap_unordered(_build_one, work, chunksize=1),
                    total=len(work),
                    desc="codec-cache",
                )
            )

    failures = [(path, error) for path, error in results if error]
    for path, error in failures:
        print(f"[codec-cache] FAIL {path}: {error}", flush=True)
    print(
        f"[codec-cache] done: {len(requests) - len(failures)} ok, {len(failures)} failed"
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
