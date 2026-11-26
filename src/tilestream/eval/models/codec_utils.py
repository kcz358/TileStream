# coding=utf-8
"""Codec select/merge preprocessing for the stream model."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import av
import numpy as np
import torch
from vllm.multimodal.media.audio import load_audio

SAMPLE_RATE = 16000


@dataclass
class CodecVideo:
    patches: torch.Tensor
    positions: torch.Tensor
    frame_pts: list[float]
    frame_patch_counts: list[int]
    source_grid_hw: list[tuple[int, int]]

    def item(self, frame_index: int) -> dict[str, torch.Tensor]:
        return self.items(frame_index, frame_index + 1)

    def items(self, start_frame: int, end_frame: int) -> dict[str, torch.Tensor]:
        start = sum(self.frame_patch_counts[:start_frame])
        counts = self.frame_patch_counts[start_frame:end_frame]
        count = sum(counts)
        positions = self.positions[start : start + count].clone()
        if positions.numel():
            # Frame ordinal is recomputed from the patch counts, matching the
            # training processor and the vLLM codec model (source frame ids are
            # not part of the sparse MRoPE contract).
            local = torch.repeat_interleave(
                torch.arange(len(counts)), torch.tensor(counts, dtype=torch.long)
            )
            positions[:, 0] = local.to(positions.dtype)
        return {
            "pixel_values_videos": self.patches[start : start + count],
            "video_patch_positions": positions,
            "video_frame_patch_counts": torch.tensor(counts),
            "video_source_grid_hw": torch.tensor(
                self.source_grid_hw[start_frame:end_frame]
            ),
            "video_frame_pts": torch.tensor(
                self.frame_pts[start_frame:end_frame]
            ),
            "video_num_patches": torch.tensor([count]),
            "video_num_frames": torch.tensor([end_frame - start_frame]),
        }


def _video_fps(path: str) -> float:
    with av.open(path) as container:
        return float(container.streams.video[0].average_rate or 24.0)


def _video_duration(path: str) -> float:
    with av.open(path) as container:
        return float(container.duration or 0) / av.time_base


def codec_video_bounds(
    path: str,
    *,
    start: float = 0.0,
    end: float | None = None,
    max_duration: float | None = None,
) -> tuple[float, float | None]:
    if not math.isfinite(start) or start < 0:
        raise ValueError("video_start must be finite and nonnegative")
    for value in (end, max_duration):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("video_end and max_duration must be finite and positive")
    start = float(start)
    if start == 0.0 and end is None and max_duration is None:
        return start, None
    with av.open(path) as container:
        stream = container.streams.video[0]
        duration = (
            float(stream.duration * stream.time_base)
            if stream.duration is not None
            else float(container.duration or 0) / av.time_base
        )
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("video duration must be finite and positive")
    stop = min(float(value) for value in (duration, end, max_duration) if value is not None)
    if stop <= start:
        raise ValueError("video bounds select an empty clip")
    return start, None if stop == duration else stop


@lru_cache(maxsize=1)
def _configure_merge_reader() -> None:
    from codec_video_prep import cv_reader_fast

    read_segment = cv_reader_fast.read_video_fast_selected_segment

    def read_with_guard(path, frame_ids, seek_frame, end_frame, **kwargs):
        frames = read_segment(path, frame_ids, seek_frame, end_frame, **kwargs)
        if {int(frame["frame_idx"]) for frame in frames} != set(frame_ids):
            guard = max(1, math.ceil(_video_fps(path) * 2))
            frames = read_segment(
                path, frame_ids, max(0, seek_frame - guard), end_frame + guard,
                **kwargs,
            )
        return frames

    cv_reader_fast.read_video_fast_selected_segment = read_with_guard


def codec_args(
    config: dict[str, Any],
    duration: float,
    *,
    sampling_duration: float | None = None,
    source_fps: float | None = None,
) -> dict[str, Any]:
    """Resolve sampling and select options with the training FPS policy."""
    sample_fps = float(config.get("sample_fps", 30.0))
    schedule = config.get("sample_fps_by_duration")
    max_frames = config.get("max_frames")
    strategy = config.get(
        "fps_strategy",
        "legacy_duration" if schedule and max_frames is None else "max_frames",
    )
    if strategy not in ("max_frames", "legacy_duration"):
        raise ValueError("fps_strategy must be max_frames or legacy_duration")
    if strategy == "legacy_duration" and schedule:
        for tier in schedule:
            maximum = tier.get("max_duration_sec")
            if maximum is None or duration <= float(maximum):
                sample_fps = float(tier["sample_fps"])
                break
        else:
            raise ValueError("sample_fps_by_duration requires a final open-ended tier")
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("sample_fps must be finite and positive")
    if strategy == "max_frames" and max_frames is not None:
        if (
            not math.isfinite(float(max_frames))
            or float(max_frames) < 1
            or int(max_frames) != float(max_frames)
        ):
            raise ValueError("max_frames must be a positive integer")
        if config.get("frame_sampling_mode", "fps") != "fps":
            raise ValueError("max_frames requires frame_sampling_mode=fps")
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("max_frames requires a finite positive video duration")
        budget_duration = duration if sampling_duration is None else sampling_duration
        if not math.isfinite(budget_duration) or budget_duration <= 0:
            raise ValueError("max_frames requires a finite positive sampling duration")
        sample_fps = min(
            sample_fps, math.nextafter(int(max_frames) / budget_duration, 0.0)
        )
    if source_fps is not None:
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("source FPS must be finite and positive")
        sample_fps = min(sample_fps, source_fps)
    args = {
        "frame_sampling_mode": str(config.get("frame_sampling_mode", "fps")),
        "sample_fps": sample_fps,
        "grouping_mode": str(config.get("grouping_mode", "fixed")),
        "group_size": int(config.get("group_size", 32)),
        "images_per_group": int(config.get("images_per_group", 2)),
        "patch": int(config.get("patch_size", 16)),
        "block_size": int(config.get("block_size", 2)),
        "max_pixels": int(config.get("max_pixels", 360448)),
        "avoid_keyframes": bool(config.get("avoid_keyframes", False)),
        "thread_count": int(config.get("thread_count", 1)),
        "decode_backend": str(config.get("decode_backend", "cv_reader_pixels")),
    }
    if "score_source" in config:
        args["score_source"] = str(config["score_source"])
    if "retain_ratio" in config:
        ratio = config["retain_ratio"]
        args["retain_ratio"] = float(ratio) if ratio is not None else None
    if "motion_weight" in config:
        args["motion_weight"] = float(config["motion_weight"])
    if "motion_compensate" in config:
        args["motion_compensate"] = str(config["motion_compensate"])
    return args


def codec_fingerprint(codec_config: dict[str, Any]) -> str:
    """Stable ``sha256`` of a codec config, matching the training prep key."""
    blob = json.dumps(codec_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def video_cache_key(path: str) -> str:
    """Per-video key: ``sha1`` of the absolute source path, matching prep."""
    return hashlib.sha1(os.path.abspath(path).encode("utf-8")).hexdigest()[:16]


def codec_cache_file(
    cache_root: str, codec_config: dict[str, Any], path: str,
    *, start: float = 0.0, end: float | None = None,
) -> str:
    """Keep the codec fingerprint; distinguish sampled intervals in the filename."""
    key = video_cache_key(path)
    if start != 0.0 or end is not None:
        bounds = json.dumps([float(start), float(end) if end is not None else None])
        key += "_" + hashlib.sha256(bounds.encode("utf-8")).hexdigest()[:16]
    return os.path.join(
        os.path.expanduser(cache_root),
        codec_fingerprint(codec_config),
        f"{key}.safetensors",
    )


def save_codec_cache(
    path: str,
    video: CodecVideo,
    audio: np.ndarray | None,
    *,
    codec_config: dict[str, Any],
    cache_root: str,
    start: float = 0.0,
    end: float | None = None,
) -> str:
    """Persist one video's sparse codec tensors plus its audio waveform.

    The sparse layout mirrors the training prep assets: uint8 patches,
    ``int32`` patch positions (frame ordinal, h, w), and per-frame timing
    tables.
    """
    from safetensors.torch import save_file

    target = codec_cache_file(cache_root, codec_config, path, start=start, end=end)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tensors = {
        "patches": video.patches[:, 0].to(torch.uint8).contiguous(),
        "patch_positions": video.positions.to(torch.int32).contiguous(),
        "frame_pts": torch.tensor(video.frame_pts, dtype=torch.float32),
        "frame_patch_counts": torch.tensor(video.frame_patch_counts, dtype=torch.int64),
        "source_grid_hw": torch.tensor(video.source_grid_hw, dtype=torch.int32),
    }
    if audio is not None:
        tensors["audio_waveform"] = torch.from_numpy(np.asarray(audio, dtype=np.float32)).contiguous()
    tmp = target + ".tmp"
    save_file(tensors, tmp, metadata={
        "codec_fingerprint": codec_fingerprint(codec_config),
        "source_path": os.path.abspath(path),
        "video_start": str(start), "video_end": str(end),
    })
    os.replace(tmp, target)
    return target


def codec_audio_cache_file(cache_root: str, codec_config: dict[str, Any], path: str) -> str:
    target = codec_cache_file(cache_root, codec_config, path)
    return target.removesuffix(".safetensors") + "_audio.safetensors"


def save_audio_cache(
    path: str, audio: np.ndarray, *, codec_config: dict[str, Any], cache_root: str,
) -> str:
    from safetensors.torch import save_file

    target = codec_audio_cache_file(cache_root, codec_config, path)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    save_file(
        {"audio_waveform": torch.from_numpy(np.asarray(audio, dtype=np.float32)).contiguous()},
        target + ".tmp",
        metadata={"codec_fingerprint": codec_fingerprint(codec_config), "source_path": os.path.abspath(path)},
    )
    os.replace(target + ".tmp", target)
    return target


def load_cached_codec_video(
    path: str, *, codec_config: dict[str, Any], cache_root: str,
    start: float = 0.0, end: float | None = None,
) -> CodecVideo | None:
    """Load a cached :class:`CodecVideo`, or ``None`` on a cache miss."""
    target = codec_cache_file(cache_root, codec_config, path, start=start, end=end)
    if not os.path.exists(target):
        return None
    return _read_codec_cache(target)


def load_cached_audio(
    path: str, *, codec_config: dict[str, Any], cache_root: str
) -> np.ndarray | None:
    """Load only the cached waveform, or ``None`` on a cache miss."""
    target = codec_audio_cache_file(cache_root, codec_config, path)
    if not os.path.exists(target):
        target = codec_cache_file(cache_root, codec_config, path)
    if not os.path.exists(target):
        return None
    from safetensors import safe_open

    with safe_open(target, framework="pt", device="cpu") as handle:
        if "audio_waveform" not in handle.keys():
            return None
        return handle.get_tensor("audio_waveform").numpy().astype(np.float32)


def _read_codec_cache(target: str) -> CodecVideo:
    from safetensors import safe_open

    with safe_open(target, framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        if not {"patches", "patch_positions", "frame_pts", "frame_patch_counts", "source_grid_hw"} <= keys:
            raise ValueError(f"incomplete codec cache: {target}")
        patches = handle.get_tensor("patches")
        positions = handle.get_tensor("patch_positions")
        frame_pts = handle.get_tensor("frame_pts").tolist()
        counts = handle.get_tensor("frame_patch_counts").tolist()
        grids = handle.get_tensor("source_grid_hw").tolist()
    expanded = patches.unsqueeze(1).expand(-1, 2, -1, -1, -1)
    return CodecVideo(
        patches=expanded,
        positions=positions.to(torch.long),
        frame_pts=[float(value) for value in frame_pts],
        frame_patch_counts=[int(value) for value in counts],
        source_grid_hw=[(int(h), int(w)) for h, w in grids],
    )


def preprocess_codec_video(
    path: str,
    *,
    codec_config: dict[str, Any],
    max_duration: float | None = None,
    start: float = 0.0,
    end: float | None = None,
    num_frames: int | None = None,
    sample_fps: float | None = None,
) -> CodecVideo:
    mode = codec_config.get("mode", "select")
    if mode not in ("select", "merge", "full"):
        raise ValueError("codec mode must be select, merge, or full")
    if start != 0.0 or end is not None or num_frames is not None or sample_fps is not None:
        try:
            return _preprocess(
                path, codec_config, max_duration=max_duration,
                start=start, end=end, num_frames=num_frames, sample_fps=sample_fps,
            )
        except RuntimeError as exc:
            if mode not in ("merge", "full") or "native decoder did not return every sampled source frame" not in str(exc):
                raise
            with av.open(path) as container:
                start_time = container.streams.video[0].start_time or 0
            if not start_time:
                raise
            return _preprocess_with_normalized_timestamps(
                path, codec_config, max_duration,
                start=start, end=end, num_frames=num_frames, sample_fps=sample_fps,
            )
    if mode in ("merge", "full"):
        with av.open(path) as container:
            start_time = container.streams.video[0].start_time or 0
        if start_time:
            return _preprocess_with_normalized_timestamps(
                path, codec_config, max_duration
            )
        return _preprocess(path, codec_config, max_duration=max_duration)
    if max_duration is not None:
        return _preprocess_with_transcode(path, codec_config, max_duration)
    try:
        return _preprocess(path, codec_config)
    except RuntimeError as exc:
        if "missing bitcost data" not in str(exc):
            raise
    return _preprocess_with_transcode(path, codec_config, max_duration)


def _preprocess_with_normalized_timestamps(
    path: str, codec_config: dict[str, Any], max_duration: float | None,
    **sampling: Any,
) -> CodecVideo:
    with tempfile.TemporaryDirectory(prefix="tilestream-merge-") as directory:
        converted = f"{directory}/video.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-n",
                "-loglevel",
                "error",
                "-i",
                path,
                "-map",
                "0:v:0",
                "-c:v",
                "copy",
                "-an",
                "-bsf:v",
                # Separate PTS/DTS origins preserve the final reordered frame.
                "setts=pts=PTS-STARTPTS:dts=DTS-STARTPTS",
                "-avoid_negative_ts",
                "disabled",
                converted,
            ],
            check=True,
        )
        return _preprocess(converted, codec_config, max_duration=max_duration, **sampling)


def _preprocess_with_transcode(
    path: str, codec_config: dict[str, Any], max_duration: float | None
) -> CodecVideo:
    with tempfile.TemporaryDirectory(prefix="tilestream-") as directory:
        converted = f"{directory}/video.mp4"
        command = ["ffmpeg", "-y", "-loglevel", "error", "-i", path]
        if max_duration is not None:
            command.extend(["-t", str(max_duration)])
        command.extend(
            ["-c:v", "libx264", "-preset", "ultrafast", "-c:a", "copy", converted]
        )
        subprocess.run(command, check=True)
        return _preprocess(converted, codec_config)


def _preprocess(
    path: str,
    codec_config: dict[str, Any],
    *,
    max_duration: float | None = None,
    start: float = 0.0,
    end: float | None = None,
    num_frames: int | None = None,
    sample_fps: float | None = None,
) -> CodecVideo:
    from codec_video_prep import run_preinfer_memory

    duration = _video_duration(path)
    if not math.isfinite(start) or start < 0 or (
        end is not None and (not math.isfinite(end) or end <= start)
    ):
        raise ValueError("video bounds must be finite with 0 <= start < end")
    if end is not None:
        duration = min(duration, end)
    if max_duration is not None:
        if not math.isfinite(max_duration) or max_duration <= 0:
            raise ValueError("max_duration must be finite and positive")
        duration = min(duration, max_duration)
    if duration <= start:
        raise ValueError("video bounds select an empty clip")
    if num_frames is not None and (num_frames < 1 or int(num_frames) != num_frames):
        raise ValueError("num_frames must be a positive integer")
    if sample_fps is not None and (not math.isfinite(sample_fps) or sample_fps <= 0):
        raise ValueError("sample_fps must be finite and positive")
    meta = None
    sampling_duration = None
    if codec_config.get("frame_sampling_mode", "fps") == "fps" or (
        codec_config.get("max_frames") is not None
        and codec_config.get("fps_strategy") != "legacy_duration"
    ):
        from codec_selector.core.probe import probe_video

        meta = probe_video(path)
        if not math.isfinite(meta.fps) or meta.fps <= 0 or meta.total_frames <= 0:
            raise ValueError("FPS sampling requires valid source FPS and frame count")
        end_frame = (
            min(meta.total_frames, math.ceil(duration * meta.fps))
            if max_duration is not None
            else meta.total_frames
        )
        first_frame = min(meta.total_frames, math.ceil(start * meta.fps))
        if end is not None:
            end_frame = min(meta.total_frames, math.ceil(duration * meta.fps))
        sampling_duration = (end_frame - first_frame) / meta.fps
    sampling_config = codec_config
    if num_frames is not None:
        sampling_config = {
            **codec_config, "frame_sampling_mode": "uniform_count", "max_frames": None,
        }
    if sample_fps is not None:
        fps_frame_budget = max(1, math.ceil((duration - start) * sample_fps))
        if num_frames is not None:
            fps_frame_budget = min(fps_frame_budget, num_frames)
        sampling_config = {
            **codec_config, "frame_sampling_mode": "fps", "sample_fps": sample_fps,
            "fps_strategy": "max_frames", "max_frames": fps_frame_budget,
        }
    args = codec_args(
        sampling_config,
        duration - start,
        sampling_duration=sampling_duration,
        source_fps=meta.fps if meta is not None else None,
    )
    if max_duration is not None or start > 0 or end is not None:
        args.update(start=start, end=duration)
    if num_frames is not None and sample_fps is None:
        args["num_sampled_frames"] = int(num_frames)
    if codec_config.get("mode") == "full":
        return _preprocess_full_video(path, args)
    if codec_config.get("mode", "select") == "merge":
        from codec_video_prep import CodecMergeConfig

        _configure_merge_reader()
        if (args["patch"], args["block_size"]) != (16, 2):
            raise ValueError("codec merge mode requires patch_size=16 and block_size=2")
        merge_config = CodecMergeConfig(
            **{
                "max_pixels": args["max_pixels"],
                "thread_count": args["thread_count"],
                **dict(codec_config.get("merge") or {}),
            }
        )
        sampling = {
            key: args[key]
            for key in ("frame_sampling_mode", "sample_fps", "start", "end", "num_sampled_frames")
            if key in args
        }
        try:
            result = run_preinfer_memory(path, merge_config=merge_config, **sampling)
        except RuntimeError as exc:
            if "native decoder did not return every sampled source frame" not in str(
                exc
            ):
                raise
            from dataclasses import replace
            from codec_selector.core.probe import probe_video

            total_frames = (meta or probe_video(path)).total_frames
            result = run_preinfer_memory(
                path,
                merge_config=replace(
                    merge_config,
                    decode_chunk_frames=max(
                        total_frames, merge_config.decode_chunk_frames
                    ),
                ),
                **sampling,
            )
    else:
        try:
            result = run_preinfer_memory(path, **args)
        except RuntimeError as exc:
            if (
                "no canvases produced" in str(exc)
                and (
                    args["group_size"] == args["images_per_group"]
                    or args["grouping_mode"] == "readiness"
                )
            ):
                return _preprocess_short_full_video(path, args)
            try:
                result = run_preinfer_memory(
                    path, **{**args, "disable_target_only": True}
                )
            except RuntimeError as retry_exc:
                if (
                    "no canvases produced" in str(retry_exc)
                    and args["group_size"] == args["images_per_group"]
                ):
                    return _preprocess_short_full_video(path, args)
                raise
    return _restore_codec_video(result, path, args)


def _restore_codec_video(result, path: str, args: dict[str, Any]) -> CodecVideo:
    grid_h, grid_w = (int(value) for value in result.summary["hb_wb"])
    patch_size, block_size = args["patch"], args["block_size"]
    if grid_h % block_size or grid_w % block_size:
        raise ValueError("codec canvas grid does not align with block_size")
    canvases = np.asarray(result.canvases_rgb).transpose(0, 3, 1, 2)
    source_positions = np.asarray(result.src_patch_positions)
    frame_ids = list(dict.fromkeys(int(value) for value in result.frame_ids))
    if source_positions.shape != (len(canvases) * grid_h * grid_w, 3):
        raise ValueError("codec positions do not align with canvas slots")
    canvas_positions = source_positions.reshape(-1, grid_h, grid_w, 3)
    local = np.array([(dh, dw) for dh in range(block_size) for dw in range(block_size)])
    by_frame: dict[int, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]] = {}
    for canvas_index, canvas in enumerate(canvases):
        for canvas_h in range(0, grid_h, block_size):
            for canvas_w in range(0, grid_w, block_size):
                positions = canvas_positions[
                    canvas_index,
                    canvas_h : canvas_h + block_size,
                    canvas_w : canvas_w + block_size,
                ].reshape(-1, 3)
                valid = (positions >= 0).all(axis=1)
                if not valid.any():
                    continue
                if not valid.all():
                    raise ValueError("incomplete codec block")
                frame_id, source_h, source_w = (int(value) for value in positions[0])
                if not (positions[:, 0] == frame_id).all() or not np.array_equal(
                    positions[:, 1:], positions[0, 1:] + local
                ):
                    raise ValueError("invalid codec block")
                y0, x0 = canvas_h * patch_size, canvas_w * patch_size
                size = block_size * patch_size
                patches = (
                    canvas[:, y0 : y0 + size, x0 : x0 + size]
                    .reshape(3, block_size, patch_size, block_size, patch_size)
                    .transpose(1, 3, 0, 2, 4)
                    .reshape(-1, 3, patch_size, patch_size)
                )
                by_frame.setdefault(frame_id, {}).setdefault(
                    (source_h, source_w), (patches, positions)
                )

    all_patches: list[np.ndarray] = []
    all_positions: list[np.ndarray] = []
    counts: list[int] = []
    for ordinal, frame_id in enumerate(frame_ids):
        frame = by_frame.get(frame_id, {})
        for anchor in sorted(frame):
            patches, positions = frame[anchor]
            positions = positions.copy()
            positions[:, 0] = ordinal
            all_patches.append(patches)
            all_positions.append(positions)
        counts.append(len(frame) * block_size**2)

    fps = float(result.summary.get("fps") or _video_fps(path))
    tensor = (
        torch.from_numpy(np.concatenate(all_patches))
        if all_patches
        else torch.zeros((0, 3, patch_size, patch_size), dtype=torch.uint8)
    )
    tensor = tensor.unsqueeze(1).expand(-1, 2, -1, -1, -1).contiguous()
    return CodecVideo(
        patches=tensor,
        positions=torch.from_numpy(np.concatenate(all_positions)).long()
        if all_positions
        else torch.zeros((0, 3), dtype=torch.long),
        frame_pts=[frame_id / fps for frame_id in frame_ids],
        frame_patch_counts=counts,
        source_grid_hw=[(grid_h, grid_w)] * len(frame_ids),
    )


def _preprocess_full_video(path: str, args: dict[str, Any]) -> CodecVideo:
    from codec_selector.core.config import BitcostReadinessConfig
    from codec_selector.core.probe import probe_video
    from codec_selector.plugins.samplers.basic import sample_frames
    from codec_selector.codec_patch_gop.utils import smart_resize
    from codec_video_prep import cv_reader_fast

    config = BitcostReadinessConfig(
        video=path, out_dir="", **{key: value for key, value in args.items() if key != "thread_count"}
    ).normalized()
    meta = probe_video(path)
    frame_ids, _ = sample_frames(meta, config)
    frame_ids = list(dict.fromkeys(frame_ids))
    height, width = smart_resize(
        meta.height, meta.width, factor=config.patch * config.block_size,
        max_pixels=config.max_pixels,
    )
    _configure_merge_reader()
    items = cv_reader_fast.read_video_fast_selected_segment(
        path, frame_ids, frame_ids[0], frame_ids[-1],
        thread_count=args["thread_count"], export_pixels=1,
        out_w=width, out_h=height,
    )
    if [int(item["frame_idx"]) for item in items] != frame_ids:
        raise RuntimeError("native decoder did not return every sampled source frame")
    pixels = torch.from_numpy(
        np.stack([item["pixels"] for item in items])[..., ::-1].copy()
    ).permute(0, 3, 1, 2)
    grid_h, grid_w = pixels.shape[-2] // config.patch, pixels.shape[-1] // config.patch
    block = config.block_size
    patches = pixels.reshape(len(items), 3, grid_h // block, block, config.patch,
                             grid_w // block, block, config.patch)
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7).reshape(-1, 3, config.patch, config.patch)
    positions = [(ordinal, h + dh, w + dw) for ordinal in range(len(items))
                 for h in range(0, grid_h, block) for w in range(0, grid_w, block)
                 for dh in range(block) for dw in range(block)]
    return CodecVideo(
        patches=patches.unsqueeze(1).expand(-1, 2, -1, -1, -1),
        positions=torch.tensor(positions, dtype=torch.long),
        frame_pts=[
            (frame_id if args.get("start") is not None else frame_id - frame_ids[0]) / meta.fps
            for frame_id in frame_ids
        ],
        frame_patch_counts=[grid_h * grid_w] * len(items),
        source_grid_hw=[(grid_h, grid_w)] * len(items),
    )


def _preprocess_short_full_video(path: str, args: dict[str, Any]) -> CodecVideo:
    from codec_selector.core.config import BitcostReadinessConfig
    from codec_selector.core.frame_ops import prepare_frames, resolve_prepared_frame_geometry
    from codec_selector.core.probe import probe_video
    from codec_selector.plugins.samplers.basic import sample_frames
    from codec_selector.codec_patch_gop.video_processor import cv_reader_fetch_bitcost

    config = BitcostReadinessConfig(
        video=path, out_dir="", **{key: value for key, value in args.items() if key != "thread_count"}
    ).normalized()
    meta = probe_video(path)
    frame_ids, _ = sample_frames(meta, config)
    frame_ids = list(dict.fromkeys(frame_ids))
    if len(frame_ids) >= config.group_size:
        raise RuntimeError("no canvases produced for a complete full-frame group")
    geometry = dict(patch=config.patch, max_dim=config.max_dim,
                    block_size=config.block_size, max_pixels=config.max_pixels)
    *_, height, width = resolve_prepared_frame_geometry(meta.height, meta.width, **geometry)
    items = cv_reader_fetch_bitcost(path, frame_ids, bitcost_grid=config.bitcost_grid,
                                   export_pixels=1, out_w=width, out_h=height)
    frames, *_ = prepare_frames([item["pixels"] for item in items], **geometry)
    pixels = torch.from_numpy(np.stack(frames)[..., ::-1].copy()).permute(0, 3, 1, 2)
    grid_h, grid_w = pixels.shape[-2] // config.patch, pixels.shape[-1] // config.patch
    block = config.block_size
    patches = pixels.reshape(len(frames), 3, grid_h // block, block, config.patch,
                             grid_w // block, block, config.patch)
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7).reshape(-1, 3, config.patch, config.patch)
    positions = [(ordinal, h + dh, w + dw) for ordinal in range(len(frames))
                 for h in range(0, grid_h, block) for w in range(0, grid_w, block)
                 for dh in range(block) for dw in range(block)]
    return CodecVideo(
        patches=patches.unsqueeze(1).expand(-1, 2, -1, -1, -1).float().contiguous(),
        positions=torch.tensor(positions, dtype=torch.long),
        frame_pts=[
            (frame_id if args.get("start") is not None else frame_id - frame_ids[0]) / meta.fps
            for frame_id in frame_ids
        ],
        frame_patch_counts=[grid_h * grid_w] * len(frames),
        source_grid_hw=[(grid_h, grid_w)] * len(frames),
    )


def load_video_audio(path: str) -> np.ndarray:
    try:
        audio, _ = load_audio(path, sr=SAMPLE_RATE, mono=True)
    except ValueError as exc:
        if "Invalid or unsupported audio file" not in str(exc):
            raise
        return _silence_for(path)
    return audio.astype(np.float32)


def _silence_for(path: str) -> np.ndarray:
    """Return silence matching the video duration when no audio track exists."""
    return np.zeros(max(0, round(_video_duration(path) * SAMPLE_RATE)), dtype=np.float32)


__all__ = [
    "SAMPLE_RATE",
    "CodecVideo",
    "codec_args",
    "codec_audio_cache_file",
    "codec_cache_file",
    "codec_fingerprint",
    "codec_video_bounds",
    "load_cached_audio",
    "load_cached_codec_video",
    "load_video_audio",
    "preprocess_codec_video",
    "save_codec_cache",
    "save_audio_cache",
    "video_cache_key",
]
