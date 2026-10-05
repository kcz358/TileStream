# coding=utf-8
"""Explicit sparse MRoPE position ids for the codec language sequence.

Each selected block keeps the original Qwen3-VL per-frame THW coordinate: a
frame's visual span starts at the running sequence cursor ``start``, and a block
at merged grid coordinate ``(h, w)`` takes ``(start, h + start, w + start)``.
After a frame's span the cursor advances by that frame's full merged grid extent
``max(grid_h, grid_w) // block_size``, exactly as dense ``get_vision_position_ids``
does.  Frames that contribute no selected block emit no tokens and are skipped,
so training and vLLM stay consistent.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch


def build_sparse_mrope_position_ids(
    *,
    input_ids: torch.Tensor,
    video_token_positions: Sequence[int],
    video_block_coords: Sequence[Tuple[int, int]],
    video_frame_block_counts: Sequence[int],
    frame_grid_hw: Sequence[Sequence[int]],
    block_size: int = 2,
) -> torch.Tensor:
    """Build ``[3, L]`` position ids for one sample.

    Text tokens advance a monotonic counter; each visual block uses its frame's
    span start on the temporal axis and ``(h, w) + start`` on the spatial axes.
    A frame's span start advances by its full merged grid extent, matching dense
    Qwen3-VL.  Zero-block frames carry no tokens and do not advance the cursor.
    """
    L = int(input_ids.shape[0])
    n_vis = len(video_token_positions)
    if n_vis != len(video_block_coords):
        raise ValueError(
            f"{n_vis} video placeholders but "
            f"{len(video_block_coords)} block coordinates"
        )
    if sum(int(c) for c in video_frame_block_counts) != n_vis:
        raise ValueError("frame block counts do not sum to the visual token count")

    n_frames = len(video_frame_block_counts)
    if len(frame_grid_hw) != n_frames:
        raise ValueError("frame grid hw length does not match the frame count")

    token_frame: List[int] = []
    for f, c in enumerate(video_frame_block_counts):
        token_frame.extend([f] * int(c))
    if len(token_frame) != n_vis:
        raise ValueError("token_frame length mismatch")

    vis_by_pos: Dict[int, Tuple[int, int, int]] = {}
    for i, p in enumerate(video_token_positions):
        h, w = video_block_coords[i]
        vis_by_pos[int(p)] = (token_frame[i], int(h), int(w))

    # Per-frame advance = full source grid extent divided by the merger.
    frame_extent = [max(int(h), int(w)) // int(block_size) for h, w in frame_grid_hw]

    temporal = torch.zeros(L, dtype=torch.long)
    height = torch.zeros(L, dtype=torch.long)
    width = torch.zeros(L, dtype=torch.long)

    cursor = 0
    active_frame = None
    span_start = 0
    for i in range(L):
        entry = vis_by_pos.get(i)
        if entry is not None:
            f, h, w = entry
            if f != active_frame:
                if active_frame is not None:
                    cursor += frame_extent[active_frame]
                active_frame = f
                span_start = cursor
            temporal[i] = span_start
            height[i] = h + span_start
            width[i] = w + span_start
        else:
            if active_frame is not None:
                cursor += frame_extent[active_frame]
                active_frame = None
            temporal[i] = cursor
            height[i] = cursor
            width[i] = cursor
            cursor += 1

    return torch.stack([temporal, height, width], dim=0)
