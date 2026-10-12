# coding=utf-8
"""Codec video preprocessing shared by the stream model.

Ported from ``vllm/examples/generate/multimodal/aero_realtime/codec_utils.py``
with the configurable codec arguments (including ``sample_fps_by_duration``) and
the ``max_duration`` ffmpeg fallback from ``stream_offline.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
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


def codec_args(config: dict[str, Any], duration: float) -> dict[str, Any]:
    """Resolve ``run_preinfer_memory`` arguments for a video ``duration``.

    ``sample_fps_by_duration`` is a list of ``{max_duration_sec, sample_fps}``
    tiers; the first tier whose ``max_duration_sec`` is null or ``>= duration``
    wins, matching the training codec schedule.
    """
    sample_fps = float(config.get("sample_fps", 30.0))
    schedule = config.get("sample_fps_by_duration")
    if schedule:
        for tier in schedule:
            maximum = tier.get("max_duration_sec")
            if maximum is None or duration <= float(maximum):
                sample_fps = float(tier["sample_fps"])
                break
        else:
            raise ValueError("sample_fps_by_duration requires a final open-ended tier")
    max_frames = config.get("max_frames")
    if max_frames and duration > 0:
        sample_fps = min(sample_fps, float(max_frames) / duration)
    return {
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


def codec_fingerprint(codec_config: dict[str, Any]) -> str:
    """Stable ``sha256`` of a codec config, matching the training prep key."""
    blob = json.dumps(codec_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def video_cache_key(path: str) -> str:
    """Per-video key: ``sha1`` of the absolute source path, matching prep."""
    return hashlib.sha1(os.path.abspath(path).encode("utf-8")).hexdigest()[:16]


def codec_cache_file(cache_root: str, codec_config: dict[str, Any], path: str) -> str:
    """Cache path ``<root>/<codec sha>/<video key>.safetensors``."""
    return os.path.join(
        os.path.expanduser(cache_root),
        codec_fingerprint(codec_config),
        f"{video_cache_key(path)}.safetensors",
    )


def save_codec_cache(
    path: str,
    video: CodecVideo,
    audio: np.ndarray,
    *,
    codec_config: dict[str, Any],
    cache_root: str,
) -> str:
    """Persist one video's sparse codec tensors plus its audio waveform.

    The sparse layout mirrors the training prep assets: uint8 patches,
    ``int32`` patch positions (frame ordinal, h, w), and per-frame timing
    tables.
    """
    from safetensors.torch import save_file

    target = codec_cache_file(cache_root, codec_config, path)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tensors = {
        "patches": video.patches[:, 0].to(torch.uint8).contiguous(),
        "patch_positions": video.positions.to(torch.int32).contiguous(),
        "frame_pts": torch.tensor(video.frame_pts, dtype=torch.float32),
        "frame_patch_counts": torch.tensor(video.frame_patch_counts, dtype=torch.int64),
        "source_grid_hw": torch.tensor(video.source_grid_hw, dtype=torch.int32),
        "audio_waveform": torch.from_numpy(np.asarray(audio, dtype=np.float32)).contiguous(),
    }
    tmp = target + ".tmp"
    save_file(tensors, tmp, metadata={"codec_fingerprint": codec_fingerprint(codec_config), "source_path": os.path.abspath(path)})
    os.replace(tmp, target)
    return target


def load_cached_codec_video(
    path: str, *, codec_config: dict[str, Any], cache_root: str
) -> CodecVideo | None:
    """Load a cached :class:`CodecVideo`, or ``None`` on a cache miss."""
    target = codec_cache_file(cache_root, codec_config, path)
    if not os.path.exists(target):
        return None
    return _read_codec_cache(target)


def load_cached_audio(
    path: str, *, codec_config: dict[str, Any], cache_root: str
) -> np.ndarray | None:
    """Load only the cached waveform, or ``None`` on a cache miss."""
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
) -> CodecVideo:
    if max_duration is not None:
        return _preprocess_with_transcode(path, codec_config, max_duration)
    try:
        return _preprocess(path, codec_config)
    except RuntimeError as exc:
        if "missing bitcost data" not in str(exc):
            raise
    return _preprocess_with_transcode(path, codec_config, max_duration)


def _preprocess_with_transcode(
    path: str, codec_config: dict[str, Any], max_duration: float | None
) -> CodecVideo:
    with tempfile.TemporaryDirectory(prefix="aero-stream-") as directory:
        converted = f"{directory}/video.mp4"
        command = ["ffmpeg", "-y", "-loglevel", "error", "-i", path]
        if max_duration is not None:
            command.extend(["-t", str(max_duration)])
        command.extend(
            ["-c:v", "libx264", "-preset", "ultrafast", "-c:a", "copy", converted]
        )
        subprocess.run(command, check=True)
        return _preprocess(converted, codec_config)


def _preprocess(path: str, codec_config: dict[str, Any]) -> CodecVideo:
    from codec_video_prep import run_preinfer_memory

    args = codec_args(codec_config, _video_duration(path))
    try:
        result = run_preinfer_memory(path, **args)
    except RuntimeError as exc:
        if "no canvases produced" in str(exc) and args["group_size"] == args["images_per_group"]:
            return _preprocess_short_full_video(path, args)
        try:
            result = run_preinfer_memory(path, **{**args, "disable_target_only": True})
        except RuntimeError as retry_exc:
            if "no canvases produced" in str(retry_exc) and args["group_size"] == args["images_per_group"]:
                return _preprocess_short_full_video(path, args)
            raise
    grid_h, grid_w = (int(value) for value in result.summary["hb_wb"])
    canvases = np.asarray(result.canvases_rgb).transpose(0, 3, 1, 2)
    source_positions = np.asarray(result.src_patch_positions)
    frame_ids = list(dict.fromkeys(int(value) for value in result.frame_ids))
    slots = grid_h * grid_w
    by_frame: dict[int, dict[tuple[int, int], np.ndarray]] = {}
    for canvas_index, canvas in enumerate(canvases):
        for slot in range(slots):
            frame_id, source_h, source_w = (
                int(value) for value in source_positions[canvas_index * slots + slot]
            )
            if min(frame_id, source_h, source_w) < 0:
                continue
            canvas_h, canvas_w = divmod(slot, grid_w)
            y0, x0 = canvas_h * 16, canvas_w * 16
            by_frame.setdefault(frame_id, {}).setdefault(
                (source_h, source_w), canvas[:, y0 : y0 + 16, x0 : x0 + 16]
            )

    patches: list[np.ndarray] = []
    positions: list[tuple[int, int, int]] = []
    counts: list[int] = []
    for ordinal, frame_id in enumerate(frame_ids):
        frame = by_frame.get(frame_id, {})
        before = len(patches)
        for h in range(0, grid_h, 2):
            for w in range(0, grid_w, 2):
                block = [(h, w), (h, w + 1), (h + 1, w), (h + 1, w + 1)]
                if all(coord in frame for coord in block):
                    for coord in block:
                        patches.append(frame[coord])
                        positions.append((ordinal, *coord))
        counts.append(len(patches) - before)

    fps = float(result.summary.get("fps") or _video_fps(path))
    first = frame_ids[0]
    tensor = torch.from_numpy(np.stack(patches)).to(torch.float32)
    tensor = tensor.unsqueeze(1).expand(-1, 2, -1, -1, -1).contiguous()
    return CodecVideo(
        patches=tensor,
        positions=torch.tensor(positions, dtype=torch.long),
        frame_pts=[(frame_id - first) / fps for frame_id in frame_ids],
        frame_patch_counts=counts,
        source_grid_hw=[(grid_h, grid_w)] * len(frame_ids),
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
        frame_pts=[(frame_id - frame_ids[0]) / meta.fps for frame_id in frame_ids],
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
    "codec_cache_file",
    "codec_fingerprint",
    "load_cached_audio",
    "load_cached_codec_video",
    "load_video_audio",
    "preprocess_codec_video",
    "save_codec_cache",
    "video_cache_key",
]
