# coding=utf-8
"""Iterable dataset that decodes source video and optional audio on the fly."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import signal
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


@register_dataset("aero_realtime_stream_iterable")
class AeroRealtimeStreamIterableDataset(AeroRealtimeIterableDataset):
    """Yields processed stream samples from source videos."""

    def __init__(self, config) -> None:
        super().__init__(config)

    def _build_from_config(self) -> None:
        extra_kwargs = getattr(self.config, "extra_kwargs", {})
        if extra_kwargs.get("codec_backend", "on_the_fly") != "on_the_fly":
            raise ValueError("codec_backend must be on_the_fly")
        self.codec_config = dict(extra_kwargs.get("codec", {}))
        if self.config.dataset_format != "yaml":
            raise ValueError("codec dataset_format must be yaml")
        if not self.config.datasets:
            raise ValueError("codec yaml datasets require inline datasets")
        self.rows, self.data_folders = DataUtilities.load_inline_datasets(self.config.datasets)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        indices = list(range(len(self.rows)))
        if self.config.shuffle:
            random.Random(self.config.data_seed).shuffle(indices)

        indices = indices[self.rank::self.world_size]

        worker_info = get_worker_info()
        if worker_info is not None:
            indices = indices[worker_info.id :: worker_info.num_workers]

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
        sparse = preprocess_video(
            video_path, self.codec_config, duration, start=clip_start, end=clip_end
        )
        audio_kwargs = {}
        if self.processor.enable_audio:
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
            audio_kwargs = {"audio_waveform": waveform, "audio_sampling_rate": sampling_rate}
        realtime = bool(row.get("realtime")) if row.get("realtime") is not None else _is_realtime(messages)
        video_end = min(duration, clip_end) if clip_end is not None else duration
        return self.processor.process_prepared(
            messages_json=messages_json,
            realtime=realtime,
            sparse_patches=sparse.patches,
            sparse_positions=sparse.patch_positions,
            frame_pts=sparse.frame_pts,
            frame_patch_counts=sparse.frame_patch_counts,
            frame_grid_hw=sparse.frame_grid_hw,
            frame_gop_ids=sparse.frame_gop_ids,
            video_duration=max(0.0, video_end - clip_start),
            text_hz=row.get("text_hz"),
            **audio_kwargs,
        )

    @staticmethod
    def _probe_video_duration(video_path: str) -> Optional[float]:
        return AeroRealtimeIterableDataset._probe_video_duration(video_path)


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


def _codec_args(
    config: Dict[str, Any], duration: float, *,
    sampling_duration: Optional[float] = None, source_fps: Optional[float] = None
) -> Dict[str, Any]:
    sample_fps = float(config.get("sample_fps", 30.0))
    schedule = config.get("sample_fps_by_duration")
    max_frames = config.get("max_frames")
    strategy = config.get(
        "fps_strategy", "legacy_duration" if schedule and max_frames is None else "max_frames"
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
        if not math.isfinite(float(max_frames)) or float(max_frames) < 1 or int(max_frames) != float(max_frames):
            raise ValueError("max_frames must be a positive integer")
        if config.get("frame_sampling_mode", "fps") != "fps":
            raise ValueError("max_frames requires frame_sampling_mode=fps")
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("max_frames requires a finite positive video duration")
        budget_duration = duration if sampling_duration is None else sampling_duration
        if not math.isfinite(budget_duration) or budget_duration <= 0:
            raise ValueError("max_frames requires a finite positive sampling duration")
        capped_fps = math.nextafter(int(max_frames) / budget_duration, 0.0)
        sample_fps = min(sample_fps, capped_fps)
    if source_fps is not None:
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("source FPS must be finite and positive")
        sample_fps = min(sample_fps, source_fps)
    codec = {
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
        codec["score_source"] = str(config["score_source"])
    if "retain_ratio" in config:
        ratio = config["retain_ratio"]
        codec["retain_ratio"] = float(ratio) if ratio is not None else None
    if "motion_weight" in config:
        codec["motion_weight"] = float(config["motion_weight"])
    if "motion_compensate" in config:
        codec["motion_compensate"] = str(config["motion_compensate"])
    return codec


def preprocess_video(
    video_path: str,
    config: Dict[str, Any],
    duration: float,
    *,
    start: float = 0.0,
    end: Optional[float] = None,
):
    import numpy as np

    if not math.isfinite(start) or start < 0 or (
        end is not None and (not math.isfinite(end) or end <= start)
    ):
        raise ValueError("video bounds must be finite with 0 <= start < end")
    clip_end = min(end, duration) if end is not None and duration > 0 else end
    clip_duration = (clip_end if clip_end is not None else duration) - start
    if (end is not None or duration > 0) and clip_duration <= 0:
        raise ValueError("video bounds select an empty clip")
    sampling_duration = None
    meta = None
    if config.get("frame_sampling_mode", "fps") == "fps" or (
        config.get("max_frames") is not None and config.get("fps_strategy") != "legacy_duration"
    ):
        from codec_selector.core.probe import probe_video

        meta = probe_video(video_path)
        if not math.isfinite(meta.fps) or meta.fps <= 0 or meta.total_frames <= 0:
            raise ValueError("FPS sampling requires valid source FPS and frame count")
        first_frame = min(meta.total_frames, math.ceil(start * meta.fps))
        end_frame = min(meta.total_frames, math.ceil(clip_end * meta.fps)) if clip_end is not None else meta.total_frames
        sampling_duration = (end_frame - first_frame) / meta.fps
    codec = _codec_args(
        config, clip_duration, sampling_duration=sampling_duration,
        source_fps=meta.fps if meta is not None else None,
    )
    if start > 0 or end is not None:
        codec["start"] = start
        codec["end"] = clip_end
    mode = config.get("mode", "select")
    if mode not in ("select", "merge"):
        raise ValueError("codec mode must be select or merge")
    if mode == "merge":
        from codec_video_prep import CodecMergeConfig, run_preinfer_memory

        if (codec["patch"], codec["block_size"]) != (16, 2):
            raise ValueError("codec merge mode requires patch_size=16 and block_size=2")
        options = dict(config.get("merge") or {})
        merge_config = CodecMergeConfig(**{
            "max_pixels": codec["max_pixels"],
            "thread_count": codec["thread_count"],
            **options,
        })
        sampling = {
            key: codec[key]
            for key in ("frame_sampling_mode", "sample_fps", "start", "end")
            if key in codec
        }
        result = run_preinfer_memory(video_path, merge_config=merge_config, **sampling)
        codec["images_per_group"] = merge_config.images_per_group
    else:
        result = _run_select_in_subprocess(video_path, codec, config)

    grid_h, grid_w = (int(value) for value in result.summary["hb_wb"])
    frame_ids = [int(value) for value in result.frame_ids.tolist()]
    group_specs = result.summary.get("group_specs") or []
    gop_ids = [None] * len(frame_ids)
    for group_idx, group in enumerate(group_specs):
        group_start, group_end = int(group["start"]), int(group["end"])
        gop_id = int(group.get("group_idx", group_idx))
        if group_start < 0 or group_end > len(gop_ids) or group_start >= group_end:
            raise ValueError(f"invalid codec GOP frame range: {(group_start, group_end)}")
        for frame_index in range(group_start, group_end):
            if gop_ids[frame_index] is not None:
                raise ValueError(f"overlapping codec GOP range at frame {frame_index}")
            gop_ids[frame_index] = gop_id
    if any(gop_id is None for gop_id in gop_ids):
        raise ValueError("codec result is missing GOP metadata for sampled frames")

    sparse = _restore_sparse_frames(
        canvases=np.asarray(result.canvases_rgb).transpose(0, 3, 1, 2),
        src_positions=result.src_patch_positions,
        frame_ids=frame_ids,
        frame_pts=_frame_pts_from_ids(
            frame_ids, float(result.summary.get("fps") or 0.0), origin=0.0
        ),
        grid_hw=[(grid_h, grid_w)] * len(frame_ids),
        gop_ids=gop_ids,
        images_per_group=int(codec["images_per_group"]),
        patch_size=int(codec["patch"]),
        block_size=int(codec["block_size"]),
    )
    return _slice_sparse_video(sparse, start, clip_end)


def _run_select_in_subprocess(video_path: str, codec: Dict[str, Any], config: Dict[str, Any]):
    timeout = float(config.get("timeout_sec", 1800.0))
    if timeout <= 0:
        raise ValueError("codec timeout_sec must be positive")
    context = mp.get_context("fork")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_run_select_worker, args=(send, video_path, codec))
    parent_process = context.current_process()
    was_daemon = parent_process.daemon
    parent_process.daemon = False
    try:
        process.start()
    finally:
        parent_process.daemon = was_daemon
    send.close()
    previous_handler = signal.getsignal(signal.SIGCHLD)
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    try:
        if not receive.poll(timeout):
            process.terminate()
            process.join()
            raise RuntimeError(f"codec select timed out after {timeout:g}s")
        try:
            status, payload = receive.recv()
        except EOFError as error:
            process.join()
            raise RuntimeError(
                f"codec select worker exited with code {process.exitcode}"
            ) from error
    finally:
        receive.close()
        process.join()
        signal.signal(signal.SIGCHLD, previous_handler)
    if process.exitcode is None:
        raise RuntimeError("codec select did not exit")
    if process.exitcode != 0:
        raise RuntimeError(f"codec select worker exited with code {process.exitcode}")
    if status == "error":
        raise RuntimeError(f"codec select failed: {payload}")
    return payload


def _run_select_worker(send, video_path: str, codec: Dict[str, Any]):
    from codec_video_prep import run_preinfer_memory

    try:
        try:
            result = run_preinfer_memory(video_path, **codec)
        except RuntimeError:
            result = run_preinfer_memory(video_path, **{**codec, "disable_target_only": True})
    except BaseException as error:
        send.send(("error", f"{type(error).__name__}: {error}"))
    else:
        send.send(("ok", result))
    finally:
        send.close()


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


def _frame_pts_from_ids(
    frame_ids: List[int], fps: float, *, origin: Optional[float] = None
) -> List[float]:
    if not frame_ids:
        return []
    effective_fps = fps if fps > 0 else 24.0
    if origin is None:
        origin = int(frame_ids[0]) / effective_fps
    return [int(frame_id) / effective_fps - origin for frame_id in frame_ids]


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
    if grid_h % block_size or grid_w % block_size:
        raise ValueError("codec canvas grid does not align with block_size")
    slots_per_canvas = int(grid_h) * int(grid_w)
    if src_positions.shape != (int(canvases.shape[0]) * slots_per_canvas, 3):
        raise ValueError("codec positions do not align with canvas slots")
    if int(canvases.shape[0]) % int(images_per_group):
        raise ValueError("codec canvas count does not align with images_per_group")

    blocks_by_frame: Dict[int, Dict[Tuple[int, int], Any]] = {}
    local = np.array([
        (dh, dw) for dh in range(block_size) for dw in range(block_size)
    ])
    canvas_positions = src_positions.reshape(-1, grid_h, grid_w, 3)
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
                    raise ValueError(f"incomplete codec block at canvas {(canvas_index, canvas_h, canvas_w)}")
                frame_id, source_h, source_w = (int(x) for x in positions[0])
                if not (positions[:, 0] == frame_id).all() or not np.array_equal(
                    positions[:, 1:], positions[0, 1:] + local
                ):
                    raise ValueError(f"invalid codec block at canvas {(canvas_index, canvas_h, canvas_w)}")
                y0, x0 = canvas_h * patch_size, canvas_w * patch_size
                size = block_size * patch_size
                patches = (
                    canvas[:, y0 : y0 + size, x0 : x0 + size]
                    .reshape(3, block_size, patch_size, block_size, patch_size)
                    .transpose(1, 3, 0, 2, 4)
                    .reshape(-1, 3, patch_size, patch_size)
                )
                blocks_by_frame.setdefault(frame_id, {}).setdefault(
                    (source_h, source_w), (patches, positions)
                )

    unique_frame_ids = list(dict.fromkeys(int(frame_id) for frame_id in frame_ids))
    all_patches = []
    all_positions = []
    frame_patch_counts = []
    for frame_id in unique_frame_ids:
        frame_blocks = blocks_by_frame.get(frame_id, {})
        for anchor in sorted(frame_blocks):
            patches, positions = frame_blocks[anchor]
            all_patches.append(patches)
            all_positions.append(positions)
        frame_patch_counts.append(len(frame_blocks) * block_size ** 2)

    first_indices = [frame_ids.index(frame_id) for frame_id in unique_frame_ids]
    if all_patches:
        patches = torch.from_numpy(np.concatenate(all_patches).astype(np.uint8))
        positions = torch.from_numpy(np.concatenate(all_positions).astype(np.int32))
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
