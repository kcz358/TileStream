# coding=utf-8
"""Original-coordinate spatial positions for sparse codec video.

Dense Qwen3-VL video lays patches out as a contiguous ``t*h*w`` grid.  Codec
video keeps only selected ``2x2`` blocks per source frame, so the sparse encoder
must place those blocks at their ORIGINAL spatial coordinates:

* absolute position embeddings are interpolated over the *complete* source grid
  and then gathered at the selected coordinates;
* vision RoPE uses the original ``(h, w)`` of each selected patch;
* the language-model MRoPE gives every merged visual token the original merged
  coordinate ``(h//block, w//block)`` and reserves the full grid extent so that
  distant sparse blocks never become adjacent.

This module computes those coordinates and the per-frame attention segments; it
holds no parameters and is safe to unit test directly.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch


def build_frame_cu_seqlens(
    frame_patch_counts: Sequence[int],
    device: torch.device | None = None,
    dtype: torch.dtype = torch.int32,
) -> torch.Tensor:
    """``cu_seqlens`` with one FlashAttention segment per source frame.

    Empty (zero-patch) frames contribute a zero-length segment, which is the
    correct isolation: no frame attends to another frame's patches.
    """
    counts = torch.tensor([int(c) for c in frame_patch_counts], dtype=torch.int64)
    cu = torch.zeros(counts.numel() + 1, dtype=torch.int64)
    cu[1:] = torch.cumsum(counts, dim=0)
    return cu.to(device=device, dtype=dtype)


def patch_grid_coords(
    patch_positions: torch.Tensor,
    num_patches: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Split ``[N, 3]`` ``(frame_ordinal, h, w)`` into ``(h, w)`` tensors.

    ``patch_positions`` column 0 is the compact frame ordinal (position within
    ``frame_pts``); columns 1 and 2 are the original patch coordinates.
    """
    if num_patches is not None and int(patch_positions.shape[0]) != int(num_patches):
        raise ValueError(
            f"expected {num_patches} patches, got {patch_positions.shape[0]}"
        )
    h = patch_positions[:, 1].to(torch.long)
    w = patch_positions[:, 2].to(torch.long)
    return h, w


def gather_full_grid_positions(
    full_grid_pos_embed: torch.Tensor,
    selected_hw: torch.Tensor,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    """Gather selected absolute position embeddings from the full-grid ones.

    Args:
        full_grid_pos_embed: ``[grid_h*grid_w, D]`` embeddings for the complete
            source grid, laid out row-major (``h`` outer, ``w`` inner).
        selected_hw: ``[N, 2]`` original ``(h, w)`` of the selected patches.
        grid_h: full source grid height in patch cells.
        grid_w: full source grid width in patch cells.

    Returns:
        ``[N, D]`` embeddings at the selected coordinates.
    """
    if full_grid_pos_embed.shape[0] != grid_h * grid_w:
        raise ValueError(
            f"full grid has {full_grid_pos_embed.shape[0]} entries, "
            f"expected {grid_h * grid_w}"
        )
    h = selected_hw[:, 0].to(torch.long)
    w = selected_hw[:, 1].to(torch.long)
    flat = h * grid_w + w
    return full_grid_pos_embed.index_select(0, flat.to(full_grid_pos_embed.device))


def vision_rope_from_original_coords(
    rotary_emb: torch.Tensor,
    selected_hw: torch.Tensor,
) -> torch.Tensor:
    """Vision RoPE from original ``(h, w)``, never compacted sparse indices.

    Args:
        rotary_emb: ``[max_grid, dim//2]`` frequency table (the Qwen vision
            rotary embedding evaluated up to the largest grid dimension).
        selected_hw: ``[N, 2]`` original patch coordinates.

    Returns:
        ``[N, 2 * (dim//2)]`` concatenated ``(h-freq, w-freq)`` embeddings.
    """
    h = selected_hw[:, 0].to(torch.long)
    w = selected_hw[:, 1].to(torch.long)
    if int(h.max().item() if h.numel() else 0) >= rotary_emb.shape[0] or (
        int(w.max().item() if w.numel() else 0) >= rotary_emb.shape[0]
    ):
        raise ValueError(
            f"selected coords exceed rotary table size {rotary_emb.shape[0]}"
        )
    emb_h = rotary_emb.index_select(0, h.to(rotary_emb.device))
    emb_w = rotary_emb.index_select(0, w.to(rotary_emb.device))
    return torch.cat((emb_h, emb_w), dim=-1)


def visual_mrope_positions(
    patch_positions: torch.Tensor,
    frame_timestamps: torch.Tensor,
    grid_hw: torch.Tensor,
    block_size: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Original-coordinate MRoPE coordinates for the merged visual tokens.

    For each selected ``2x2`` block, the merged token takes the block's original
    merged coordinate ``(h//block_size, w//block_size)``.  The temporal axis is
    per-frame so all tokens of one frame share that frame's temporal coordinate.

    Args:
        patch_positions: ``[N, 3]`` ``(frame_ordinal, h, w)``; ``N`` is a
            multiple of ``block_size**2`` and patches are grouped by block.
        frame_timestamps: ``[F]`` temporal coordinate (e.g. timestamp token
            ordinal) for each source frame.
        grid_hw: ``[F, 2]`` full source grid per frame, used to report the grid
            extent the caller must reserve for each frame's visual span.
        block_size: spatial merger side (2 for Qwen3-VL).

    Returns:
        ``(temporal, height, width)`` long tensors of shape ``[M]`` where
        ``M = N // block_size**2`` is the number of merged visual tokens.
    """
    if patch_positions.shape[0] % (block_size * block_size) != 0:
        raise ValueError(
            f"patch count {patch_positions.shape[0]} not a multiple of "
            f"block_size^2={block_size * block_size}"
        )
    frame_ord = patch_positions[:, 0].to(torch.long)
    h = patch_positions[:, 1].to(torch.long)
    w = patch_positions[:, 2].to(torch.long)

    # One merged token per 2x2 block; take the block's top-left patch identity.
    n_patches = int(patch_positions.shape[0])
    keep = torch.arange(0, n_patches, block_size * block_size, device=patch_positions.device)
    merged_frame = frame_ord.index_select(0, keep)
    merged_h = (h.index_select(0, keep) // block_size).to(torch.long)
    merged_w = (w.index_select(0, keep) // block_size).to(torch.long)

    temporal = frame_timestamps.to(patch_positions.device).index_select(0, merged_frame)
    return temporal, merged_h, merged_w


def frame_grid_extent(grid_hw: torch.Tensor, block_size: int = 2) -> torch.Tensor:
    """Merged ``(rows, cols)`` extent of each frame's full source grid.

    Used to reserve each visual span's full MRoPE range so sparse compaction
    cannot make distant patches adjacent or overlap later text positions.
    """
    merged = torch.div(grid_hw.to(torch.long), int(block_size), rounding_mode="floor")
    return merged
