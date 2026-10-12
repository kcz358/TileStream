# coding=utf-8
"""Iterable dataset over prepared codec assets or source videos.

Assets are per-VIDEO: a safetensors prefix holds the video's sparse patches, its
per-frame timing tables, and the WHOLE video's audio waveform (read from the
video exactly like Aero Realtime does).  Several manifest rows can reference the
same asset.

The dataset slices the waveform to the row's clip and hands it to the processor,
which runs the audio feature extractor and builds the chunked LM audio tokens.
The default safetensors path never imports ``codec_video_prep`` or decodes
videos.  The optional on-the-fly path reads the original parquet rows and
builds the same processor inputs directly from the source video.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from torch.utils.data import get_worker_info

from lmms_engine.datasets.iterable.aero_realtime_iterable_dataset import (
    AeroRealtimeIterableDataset,
)
from lmms_engine.datasets.packing import build_online_packer
from lmms_engine.mapping_func import register_dataset
from lmms_engine.utils.data_utils import DataUtilities


def _load_parquet(path: str) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


@register_dataset("aero_realtime_stream_iterable")
class AeroRealtimeStreamIterableDataset(AeroRealtimeIterableDataset):
    """Yields processed stream samples from prepared video-level assets."""

    def __init__(self, config) -> None:
        super().__init__(config)

    def _build_from_config(self) -> None:
        extra_kwargs = getattr(self.config, "extra_kwargs", {})
        self.codec_backend = extra_kwargs.get("codec_backend", "safetensors")
        if self.codec_backend not in ("safetensors", "on_the_fly"):
            raise ValueError("codec_backend must be safetensors or on_the_fly")
        self.codec_config = dict(extra_kwargs.get("codec", {}))
        dataset_format = getattr(self.config, "dataset_format", "arrow")
        if dataset_format == "yaml":
            if not self.config.datasets:
                raise ValueError("codec yaml datasets require inline datasets")
            self.rows, self.data_folders = DataUtilities.load_inline_datasets(self.config.datasets)
        elif dataset_format == "arrow":
            data_root = getattr(self.config, "dataset_path", None)
            if data_root is None:
                raise ValueError("legacy codec arrow mode requires dataset_path")
            manifest_path = os.path.join(data_root, "manifest.parquet")
            if not os.path.exists(manifest_path):
                raise FileNotFoundError(f"missing manifest: {manifest_path}")
            self.rows = _load_parquet(manifest_path)
            self.data_folders = [data_root] * len(self.rows)
        else:
            raise ValueError("codec dataset_format must be yaml or legacy arrow")

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        from safetensors.torch import load_file

        indices = list(range(len(self.rows)))
        if self.config.shuffle:
            random.Random(self.config.data_seed).shuffle(indices)

        indices = indices[self.rank::self.world_size]

        worker_info = get_worker_info()
        if worker_info is not None:
            indices = indices[worker_info.id :: worker_info.num_workers]

        shard_cache: Dict[str, Dict[str, torch.Tensor]] = {}
        packer = None
        if self.config.packing:
            packer = build_online_packer(
                self.config.packing_strategy or "first_fit",
                self.config.packing_length,
                **getattr(self.config, "extra_kwargs", {}).get("packing_kwargs", {}),
            )

        if not getattr(self, "_resuming", False):
            self.cur_idx = 0
        self._resuming = False

        while self.cur_idx < len(indices):
            index = indices[self.cur_idx]
            row = self.rows[index]
            data_folder = self.data_folders[index]
            if self.codec_backend == "on_the_fly":
                try:
                    sample = self._process_on_the_fly(row, data_folder)
                except Exception as error:
                    print(
                        f"[codec-on-the-fly] skipping row {index}: "
                        f"{type(error).__name__}: {error}",
                        flush=True,
                    )
                    self.cur_idx += 1
                    continue
            else:
                shard_rel = row["tensor_shard"]
                shard_path = shard_rel if os.path.isabs(shard_rel) else os.path.join(data_folder, shard_rel)
                if shard_path not in shard_cache:
                    shard_cache = {shard_path: load_file(shard_path)}
                shard = shard_cache[shard_path]
                p = row["tensor_prefix"]
                waveform = shard[f"{p}.audio_waveform"]
                waveform = _slice_waveform(
                    waveform,
                    int(row.get("audio_sampling_rate") or 16000),
                    float(row.get("clip_start_sec") or 0.0),
                    float(row.get("clip_end_sec") or 0.0),
                )
                sample = self.processor.process_prepared(
                    messages_json=row["messages_json"],
                    realtime=bool(row["realtime"]),
                    sparse_patches=shard[f"{p}.patches"],
                    sparse_positions=shard[f"{p}.patch_positions"],
                    frame_pts=shard[f"{p}.frame_pts"].tolist(),
                    frame_patch_counts=shard[f"{p}.frame_patch_counts"].tolist(),
                    frame_grid_hw=shard[f"{p}.frame_grid_hw"].tolist(),
                    frame_gop_ids=shard[f"{p}.frame_gop_ids"].tolist(),
                    audio_waveform=waveform,
                    audio_sampling_rate=int(row.get("audio_sampling_rate") or 16000),
                    text_hz=row.get("text_hz"),
                )
            self.cur_idx += 1
            if packer is None:
                yield sample
                continue

            sample_length = int(sample["input_ids"].shape[-1])
            if sample_length > self.config.packing_length:
                if self.config.filter_overlong:
                    continue
                yield from packer.flush()
                yield [sample]
                continue
            yield from packer.add(sample, sample_length)

        if packer is not None:
            yield from packer.flush()

    def get_collator(self):
        from .collator import AeroRealtimeStreamCollator

        return AeroRealtimeStreamCollator(self.processor)

    def _process_on_the_fly(self, row: Dict[str, Any], data_folder: str) -> Dict[str, Any]:
        messages, messages_json = _messages(row)
        video_url, clip_start, clip_end = _video_request(messages, row.get("duration"))
        video_path = video_url if os.path.isabs(video_url) else os.path.join(data_folder or "", video_url)
        duration = float(
            AeroRealtimeIterableDataset._probe_video_duration(video_path)
            or row.get("duration")
            or 0.0
        )
        sparse = preprocess_video(video_path, self.codec_config, duration)
        sparse = _slice_sparse_video(sparse, clip_start, clip_end)
        sampling_rate = int(self.processor.sampling_rate)
        clip_duration = clip_end - clip_start if clip_end is not None else None
        waveform = AeroRealtimeIterableDataset._extract_audio_from_video(
            self,
            video_path,
            target_sr=sampling_rate,
            offset=clip_start,
            duration=clip_duration,
        )
        if row.get("user_audio"):
            waveform = AeroRealtimeIterableDataset._mix_user_audio_onto_track(
                base=waveform,
                user_audio_entries=row["user_audio"],
                target_sr=sampling_rate,
                data_folder=data_folder,
            )
        realtime = bool(row.get("realtime")) if row.get("realtime") is not None else _is_realtime(messages)
        return self.processor.process_prepared(
            messages_json=messages_json,
            realtime=realtime,
            sparse_patches=sparse.patches,
            sparse_positions=sparse.patch_positions,
            frame_pts=sparse.frame_pts,
            frame_patch_counts=sparse.frame_patch_counts,
            frame_grid_hw=sparse.frame_grid_hw,
            frame_gop_ids=sparse.frame_gop_ids,
            audio_waveform=waveform,
            audio_sampling_rate=sampling_rate,
            text_hz=row.get("text_hz"),
        )

    @staticmethod
    def _probe_video_duration(video_path: str) -> Optional[float]:
        return AeroRealtimeIterableDataset._probe_video_duration(video_path)


def _slice_waveform(
    waveform: torch.Tensor,
    sampling_rate: int,
    clip_start_sec: float,
    clip_end_sec: float,
) -> torch.Tensor:
    """Slice a whole-track waveform to ``[clip_start_sec, clip_end_sec]``.

    ``clip_end_sec <= 0`` means "to the end".
    """
    total = int(waveform.numel())
    start = max(0, int(round(float(clip_start_sec) * int(sampling_rate))))
    if clip_end_sec is None or float(clip_end_sec) <= 0:
        end = total
    else:
        end = min(total, int(round(float(clip_end_sec) * int(sampling_rate))))
    if end <= start:
        return waveform
    return waveform[start:end]


def _messages(row: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
    value = row.get("messages_json", row.get("messages"))
    if isinstance(value, str):
        return json.loads(value), value
    if not isinstance(value, list):
        raise ValueError("row must contain messages or messages_json")
    return value, json.dumps(value, ensure_ascii=False)


def _video_request(
    messages: List[Dict[str, Any]], duration: Optional[float]
) -> Tuple[str, float, Optional[float]]:
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "video_url":
                continue
            value = item.get("video_url")
            if isinstance(value, dict):
                url = value.get("url")
                start = value.get("video_start", item.get("video_start", 0.0))
                end = value.get("video_end", item.get("video_end", duration))
            else:
                url = value
                start = item.get("video_start", 0.0)
                end = item.get("video_end", duration)
            if not url:
                break
            return str(url), float(start or 0.0), float(end) if end is not None else None
    raise ValueError("sample has no video_url")


def _is_realtime(messages: List[Dict[str, Any]]) -> bool:
    return any(
        message.get("role") in ("user", "assistant") and message.get("time") is not None
        for message in messages
    )


def _codec_args(config: Dict[str, Any], duration: float) -> Dict[str, Any]:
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


def preprocess_video(video_path: str, config: Dict[str, Any], duration: float):
    import numpy as np
    from codec_video_prep import run_preinfer_memory

    codec = _codec_args(config, duration)
    try:
        result = run_preinfer_memory(video_path, **codec)
    except RuntimeError:
        result = run_preinfer_memory(video_path, **{**codec, "disable_target_only": True})

    grid_h, grid_w = (int(value) for value in result.summary["hb_wb"])
    frame_ids = [int(value) for value in result.frame_ids.tolist()]
    group_specs = result.summary.get("group_specs") or []
    gop_ids = [None] * len(frame_ids)
    for group_idx, group in enumerate(group_specs):
        start, end = int(group["start"]), int(group["end"])
        gop_id = int(group.get("group_idx", group_idx))
        if start < 0 or end > len(gop_ids) or start >= end:
            raise ValueError(f"invalid codec GOP frame range: {(start, end)}")
        for frame_index in range(start, end):
            if gop_ids[frame_index] is not None:
                raise ValueError(f"overlapping codec GOP range at frame {frame_index}")
            gop_ids[frame_index] = gop_id
    if any(gop_id is None for gop_id in gop_ids):
        raise ValueError("codec result is missing GOP metadata for sampled frames")

    return _restore_sparse_frames(
        canvases=np.asarray(result.canvases_rgb).transpose(0, 3, 1, 2),
        src_positions=result.src_patch_positions,
        frame_ids=frame_ids,
        frame_pts=_frame_pts_from_ids(frame_ids, float(result.summary.get("fps") or 0.0)),
        grid_hw=[(grid_h, grid_w)] * len(frame_ids),
        gop_ids=gop_ids,
        images_per_group=int(codec["images_per_group"]),
        patch_size=int(codec["patch"]),
        block_size=int(codec["block_size"]),
    )


def _slice_sparse_video(sparse, clip_start: float, clip_end: Optional[float]):
    if clip_start <= 0 and clip_end is None:
        return sparse
    counts = [int(count) for count in sparse.frame_patch_counts]
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    keep = [
        index
        for index, pts in enumerate(sparse.frame_pts)
        if float(pts) >= clip_start and (clip_end is None or float(pts) < clip_end)
    ]
    patch_indices = [
        patch_index
        for frame_index in keep
        for patch_index in range(offsets[frame_index], offsets[frame_index + 1])
    ]
    sparse.patches = sparse.patches[patch_indices]
    sparse.patch_positions = sparse.patch_positions[patch_indices]
    sparse.frame_pts = [float(sparse.frame_pts[index]) - clip_start for index in keep]
    sparse.frame_patch_counts = [counts[index] for index in keep]
    sparse.frame_grid_hw = [sparse.frame_grid_hw[index] for index in keep]
    sparse.frame_gop_ids = [sparse.frame_gop_ids[index] for index in keep]
    sparse.frame_ids = [sparse.frame_ids[index] for index in keep]
    sparse.validate()
    return sparse


@dataclass
class _SparseVideo:
    patches: torch.Tensor
    patch_positions: torch.Tensor
    frame_pts: List[float]
    frame_patch_counts: List[int]
    frame_grid_hw: List[Tuple[int, int]]
    frame_gop_ids: List[int]
    frame_ids: List[int]

    def validate(self) -> None:
        if sum(self.frame_patch_counts) != int(self.patches.shape[0]):
            raise ValueError("frame patch counts do not match restored patches")
        if tuple(self.patch_positions.shape) != (int(self.patches.shape[0]), 3):
            raise ValueError("restored patch positions have an invalid shape")
        lengths = {
            len(self.frame_pts),
            len(self.frame_patch_counts),
            len(self.frame_grid_hw),
            len(self.frame_gop_ids),
            len(self.frame_ids),
        }
        if len(lengths) != 1:
            raise ValueError("restored frame metadata lengths do not match")


def _frame_pts_from_ids(frame_ids: List[int], fps: float) -> List[float]:
    if not frame_ids:
        return []
    effective_fps = fps if fps > 0 else 24.0
    return [(int(frame_id) - int(frame_ids[0])) / effective_fps for frame_id in frame_ids]


def _restore_sparse_frames(
    *,
    canvases,
    src_positions,
    frame_ids: List[int],
    frame_pts: List[float],
    grid_hw: List[Tuple[int, int]],
    gop_ids: List[int],
    images_per_group: int,
    patch_size: int,
    block_size: int,
) -> _SparseVideo:
    import numpy as np

    canvases = np.asarray(canvases)
    src_positions = np.asarray(src_positions)
    grid_h, grid_w = grid_hw[0]
    slots_per_canvas = int(grid_h) * int(grid_w)
    if src_positions.shape != (int(canvases.shape[0]) * slots_per_canvas, 3):
        raise ValueError("codec positions do not align with canvas slots")
    if int(canvases.shape[0]) % int(images_per_group):
        raise ValueError("codec canvas count does not align with images_per_group")

    patches_by_frame: Dict[int, Dict[Tuple[int, int], Any]] = {}
    for canvas_index, canvas in enumerate(canvases):
        base = canvas_index * slots_per_canvas
        for slot in range(slots_per_canvas):
            frame_id, source_h, source_w = (int(x) for x in src_positions[base + slot])
            if min(frame_id, source_h, source_w) < 0:
                continue
            canvas_h, canvas_w = divmod(slot, int(grid_w))
            y0, x0 = canvas_h * patch_size, canvas_w * patch_size
            patches_by_frame.setdefault(frame_id, {}).setdefault(
                (source_h, source_w),
                canvas[:, y0 : y0 + patch_size, x0 : x0 + patch_size],
            )

    unique_frame_ids = list(dict.fromkeys(int(frame_id) for frame_id in frame_ids))
    all_patches = []
    all_positions = []
    frame_patch_counts = []
    for frame_id in unique_frame_ids:
        frame_patches = patches_by_frame.get(frame_id, {})
        ordered = []
        for h0 in range(0, int(grid_h), int(block_size)):
            for w0 in range(0, int(grid_w), int(block_size)):
                block = [
                    (h0 + dh, w0 + dw)
                    for dh in range(int(block_size))
                    for dw in range(int(block_size))
                ]
                present = [coord in frame_patches for coord in block]
                if any(present) and not all(present):
                    raise ValueError(f"incomplete codec block at {(h0, w0)}")
                if all(present):
                    ordered.extend(block)
        for h, w in ordered:
            all_patches.append(frame_patches[(h, w)])
            all_positions.append((frame_id, h, w))
        frame_patch_counts.append(len(ordered))

    first_indices = [frame_ids.index(frame_id) for frame_id in unique_frame_ids]
    if all_patches:
        patches = torch.from_numpy(np.stack(all_patches).astype(np.uint8))
        positions = torch.tensor(all_positions, dtype=torch.int32)
    else:
        patches = torch.zeros((0, 3, patch_size, patch_size), dtype=torch.uint8)
        positions = torch.zeros((0, 3), dtype=torch.int32)
    sparse = _SparseVideo(
        patches=patches,
        patch_positions=positions,
        frame_pts=[float(frame_pts[index]) for index in first_indices],
        frame_patch_counts=frame_patch_counts,
        frame_grid_hw=[grid_hw[index] for index in first_indices],
        frame_gop_ids=[gop_ids[index] for index in first_indices],
        frame_ids=unique_frame_ids,
    )
    sparse.validate()
    return sparse
