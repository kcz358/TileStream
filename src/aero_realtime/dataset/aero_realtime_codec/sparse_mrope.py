# coding=utf-8
"""Explicit sparse MRoPE position ids for the codec language sequence.

Each visual token takes the original merged coordinate ``(h//block, w//block)``
of its source block; its temporal axis follows the source frame's timestamp
ordering.  The text counter is advanced past each frame's reserved merged-grid
extent, so sparse compaction never makes distant blocks adjacent and later text
never lands inside an earlier visual span.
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
    frame_pts: Sequence[float],
) -> torch.Tensor:
    """Build ``[3, L]`` position ids for one sample.

    Text tokens advance a monotonic counter; visual tokens use their block's
    original merged ``(h, w)`` and their frame's temporal coordinate.  After a
    frame's visual span, the text counter jumps to that frame's grid extent so
    later tokens are never placed before the reserved coordinates.
    """
    L = int(input_ids.shape[0])
    n_vis = len(video_token_positions)
    if n_vis != len(video_block_coords):
        raise ValueError(
            f"{n_vis} video placeholders but {len(video_block_coords)} block coordinates"
        )
    if sum(int(c) for c in video_frame_block_counts) != n_vis:
        raise ValueError("frame block counts do not sum to the visual token count")

    token_frame: List[int] = []
    for f, c in enumerate(video_frame_block_counts):
        token_frame.extend([f] * int(c))
    if len(token_frame) != n_vis:
        raise ValueError("token_frame length mismatch")

    vis_by_pos: Dict[int, Tuple[int, int, int]] = {}
    for i, p in enumerate(video_token_positions):
        h, w = video_block_coords[i]
        vis_by_pos[int(p)] = (token_frame[i], int(h), int(w))

    # Per-frame reserved extent = max merged coordinate + 1 across that frame.
    frame_extent: Dict[int, int] = {}
    for i, p in enumerate(video_token_positions):
        f = token_frame[i]
        h, w = video_block_coords[i]
        frame_extent[f] = max(frame_extent.get(f, 0), int(h) + 1, int(w) + 1)

    temporal = torch.zeros(L, dtype=torch.long)
    height = torch.zeros(L, dtype=torch.long)
    width = torch.zeros(L, dtype=torch.long)

    cursor = 0
    for i in range(L):
        if i in vis_by_pos:
            f, h, w = vis_by_pos[i]
            temporal[i] = int(round(float(frame_pts[f]) * 1000)) if frame_pts else 0
            height[i] = h
            width[i] = w
            # Advance the text cursor past this frame's full merged-grid extent.
            cursor = max(cursor, frame_extent.get(f, 0))
        else:
            temporal[i] = cursor
            height[i] = cursor
            width[i] = cursor
            cursor += 1

    return torch.stack([temporal, height, width], dim=0)
