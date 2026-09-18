#!/usr/bin/env python
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import traceback
from typing import Any, Dict, List

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.dirname(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, os.path.dirname(SCRIPT_DIR))

from codec_prep.codec_adapter import restore_sparse_frames
from codec_prep.preprocess import (
    SCHEMA_VERSION,
    SizeShardWriter,
    VideoAsset,
    build_assets_index,
    extract_full_waveform,
)


def _video_key(video_path: str) -> str:
    return hashlib.sha1(video_path.encode("utf-8")).hexdigest()[:16]


def _fingerprint(codec: Dict[str, Any]) -> str:
    blob = json.dumps(codec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _probe_duration(video_path: str) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            video_path,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    duration = float(result.stdout.strip())
    if duration <= 0:
        raise ValueError(f"invalid video duration {duration} for {video_path}")
    return duration


def _sample_fps(codec: Dict[str, Any], duration: float) -> float:
    schedule = codec.get("sample_fps_by_duration")
    if not schedule:
        return float(codec.get("sample_fps", 30.0))
    for tier in schedule:
        limit = tier.get("max_duration_sec")
        if limit is None or duration <= float(limit):
            return float(tier["sample_fps"])
    raise ValueError("sample_fps_by_duration requires a final tier without max_duration_sec")


def _codec_args(codec: Dict[str, Any], duration: float, threads: int) -> Dict[str, Any]:
    return {
        "frame_sampling_mode": str(codec.get("frame_sampling_mode", "fps")),
        "sample_fps": _sample_fps(codec, duration),
        "grouping_mode": str(codec.get("grouping_mode", "fixed")),
        "group_size": int(codec.get("group_size", 32)),
        "images_per_group": int(codec.get("images_per_group", 2)),
        "patch": int(codec.get("patch_size", codec.get("patch", 16))),
        "block_size": int(codec.get("block_size", 2)),
        "max_pixels": int(codec.get("max_pixels", 360448)),
        "avoid_keyframes": bool(codec.get("avoid_keyframes", False)),
        "thread_count": int(codec.get("thread_count", threads)),
        "decode_backend": str(codec.get("decode_backend", "cv_reader_pixels")),
    }


def _frame_pts(frame_ids: List[int], fps: float) -> List[float]:
    if not frame_ids:
        return []
    if fps <= 0:
        fps = 24.0
    base = min(frame_ids)
    return [(frame_id - base) / fps for frame_id in frame_ids]


def _audio_sampling_rate(processor_name: str) -> int:
    config_path = os.path.join(processor_name, "processor_config.json")
    if not os.path.exists(config_path):
        return 16000
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return int((config.get("feature_extractor") or {}).get("sampling_rate", 16000))


def _process_chunk(args_tuple: tuple) -> Dict[str, Any]:
    worker_id, videos, output_root, namespace, codec, audio_sr, max_shard_bytes, threads = args_tuple
    from codec_video_prep import run_preinfer_memory

    writer = SizeShardWriter(
        output_root,
        worker_id,
        max_shard_bytes,
        shard_namespace=namespace,
    )
    failures = []
    completed = 0
    fingerprint = _fingerprint(codec)
    for video_path in videos:
        try:
            duration = _probe_duration(video_path)
            codec_args = _codec_args(codec, duration, threads)
            result = run_preinfer_memory(video_path, **codec_args)
            hb, wb = (int(value) for value in result.summary["hb_wb"])
            fps = float(result.summary.get("fps") or 0.0)
            frame_ids = [int(value) for value in result.frame_ids.tolist()]
            sparse = restore_sparse_frames(
                canvases=np.asarray(result.canvases_rgb).transpose(0, 3, 1, 2),
                src_positions=np.asarray(result.src_patch_positions),
                frame_ids=frame_ids,
                frame_pts=_frame_pts(frame_ids, fps),
                grid_hw=[(hb, wb)] * len(frame_ids),
                gop_ids=[0] * len(frame_ids),
                images_per_group=int(codec_args["images_per_group"]),
                patch_size=int(codec_args["patch"]),
                block_size=int(codec_args["block_size"]),
            )
            writer.add(
                VideoAsset(
                    video_key=_video_key(video_path),
                    video_path=video_path,
                    sparse=sparse,
                    audio_waveform=extract_full_waveform(video_path, audio_sr),
                    fps=fps,
                    codec_fingerprint=fingerprint,
                    audio_sampling_rate=audio_sr,
                    extra={
                        "duration_sec": duration,
                        "sample_fps": codec_args["sample_fps"],
                    },
                )
            )
            completed += 1
            print(f"[codec prep] ok {video_path}", flush=True)
        except Exception as error:
            failures.append(
                {
                    "video_path": video_path,
                    "video_key": _video_key(video_path),
                    "exception": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                }
            )
            print(f"[codec prep] FAIL {video_path}: {error}", flush=True)
    writer.finalize()
    return {"completed": completed, "failures": failures}


def _read_videos(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        return []
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        loaded = None
    if isinstance(loaded, dict):
        entries = loaded.get("videos")
        if not isinstance(entries, list):
            raise ValueError("JSON object must contain a 'videos' list")
    elif isinstance(loaded, list):
        entries = loaded
    else:
        entries = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                entries.append(line)
    videos = []
    seen = set()
    for entry in entries:
        video_path = entry.get("video_path") if isinstance(entry, dict) else entry
        if not video_path:
            raise ValueError(f"missing video_path in entry: {entry!r}")
        video_path = os.path.abspath(os.path.expandvars(os.path.expanduser(str(video_path))))
        if video_path not in seen:
            videos.append(video_path)
            seen.add(video_path)
    return videos


def _merge_indexes(output_root: str, codec: Dict[str, Any], audio_sr: int) -> int:
    import pyarrow.parquet as pq

    lock_path = os.path.join(output_root, ".assets_index.lock")
    with open(lock_path, "w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        rows_by_video = {}
        for name in sorted(os.listdir(output_root)):
            if not name.startswith("index-") or not name.endswith(".jsonl"):
                continue
            with open(os.path.join(output_root, name), "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        rows_by_video[row["video_path"]] = row
        rows = [rows_by_video[path] for path in sorted(rows_by_video)]
        build_assets_index(
            output_root,
            rows,
            {
                "schema_version": SCHEMA_VERSION,
                "codec_config": codec,
                "codec_fingerprint": _fingerprint(codec),
                "audio_sampling_rate": audio_sr,
                "num_assets": len(rows),
            },
        )
        index_path = os.path.join(output_root, "assets_index.parquet")
        pq.read_table(index_path)
        return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Video to training-ready codec safetensors")
    parser.add_argument("video_list")
    parser.add_argument("output_root")
    parser.add_argument("processor_name")
    parser.add_argument("--num-workers", type=int, default=32)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    parser.add_argument("--max-shard-gb", type=float, default=10.0)
    parser.add_argument("--codec-config")
    parser.add_argument("--task-id")
    args = parser.parse_args()

    videos = _read_videos(args.video_list)
    if not videos:
        raise ValueError(f"video list is empty: {args.video_list}")
    if args.codec_config:
        with open(args.codec_config, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        codec = loaded.get("codec", loaded)
    else:
        codec = {
            "frame_sampling_mode": "fps",
            "sample_fps": 30,
            "sample_fps_by_duration": [
                {"max_duration_sec": 120, "sample_fps": 30},
                {"max_duration_sec": 540, "sample_fps": 8},
                {"max_duration_sec": 1800, "sample_fps": 2},
                {"sample_fps": 1},
            ],
            "grouping_mode": "fixed",
            "group_size": 32,
            "images_per_group": 2,
            "patch_size": 16,
            "block_size": 2,
            "max_pixels": 360448,
            "avoid_keyframes": False,
            "decode_backend": "cv_reader_pixels",
        }

    output_root = os.path.abspath(args.output_root)
    os.makedirs(os.path.join(output_root, "shards"), exist_ok=True)
    raw_task_id = args.task_id or f"{os.environ.get('SLURM_ARRAY_JOB_ID', os.environ.get('SLURM_JOB_ID', 'local'))}-{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}-{os.getpid()}"
    namespace = re.sub(r"[^A-Za-z0-9_.-]+", "-", raw_task_id).strip("-")
    num_workers = max(1, min(args.num_workers, len(videos)))
    chunks = [videos[index::num_workers] for index in range(num_workers)]
    audio_sr = _audio_sampling_rate(args.processor_name)
    worker_args = [
        (
            worker_id,
            chunk,
            output_root,
            namespace,
            codec,
            audio_sr,
            int(args.max_shard_gb * 1024**3),
            args.threads_per_worker,
        )
        for worker_id, chunk in enumerate(chunks)
    ]
    print(f"[codec prep] videos={len(videos)} workers={num_workers} task={namespace}")
    if num_workers == 1:
        results = [_process_chunk(worker_args[0])]
    else:
        with mp.get_context("spawn").Pool(num_workers) as pool:
            results = pool.map(_process_chunk, worker_args)

    failures = [failure for result in results for failure in result["failures"]]
    failure_path = os.path.join(output_root, f"failures-{namespace}.jsonl")
    with open(failure_path, "w", encoding="utf-8") as f:
        for failure in failures:
            f.write(json.dumps(failure, ensure_ascii=False) + "\n")
    num_assets = _merge_indexes(output_root, codec, audio_sr)
    completed = sum(result["completed"] for result in results)
    print(f"[codec prep] completed={completed} failed={len(failures)} total_assets={num_assets}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
