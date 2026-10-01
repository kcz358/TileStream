# coding=utf-8
"""Codec video preprocessing shared by the stream model.

Ported from ``vllm/examples/generate/multimodal/aero_realtime/codec_utils.py``
with the configurable codec arguments (including ``sample_fps_by_duration``) and
the ``max_duration`` ffmpeg fallback from ``stream_offline.py``.
"""

from __future__ import annotations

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
    frame_ids: list[int]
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
        frame_map = {
            frame_id: index
            for index, frame_id in enumerate(self.frame_ids[start_frame:end_frame])
        }
        if positions.numel():
            positions[:, 0] = torch.tensor(
                [frame_map[int(value)] for value in positions[:, 0]]
            )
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
    except RuntimeError:
        result = run_preinfer_memory(path, **{**args, "disable_target_only": True})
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
    for frame_id in frame_ids:
        frame = by_frame.get(frame_id, {})
        before = len(patches)
        for h in range(0, grid_h, 2):
            for w in range(0, grid_w, 2):
                block = [(h, w), (h, w + 1), (h + 1, w), (h + 1, w + 1)]
                if all(coord in frame for coord in block):
                    for coord in block:
                        patches.append(frame[coord])
                        positions.append((frame_id, *coord))
        counts.append(len(patches) - before)

    fps = float(result.summary.get("fps") or _video_fps(path))
    first = frame_ids[0]
    tensor = torch.from_numpy(np.stack(patches)).to(torch.float32)
    tensor = tensor.unsqueeze(1).expand(-1, 2, -1, -1, -1).contiguous()
    return CodecVideo(
        patches=tensor,
        positions=torch.tensor(positions, dtype=torch.long),
        frame_ids=frame_ids,
        frame_pts=[(frame_id - first) / fps for frame_id in frame_ids],
        frame_patch_counts=counts,
        source_grid_hw=[(grid_h, grid_w)] * len(frame_ids),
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
    "load_video_audio",
    "preprocess_codec_video",
]
