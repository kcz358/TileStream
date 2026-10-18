# coding=utf-8
"""Frame-isolated sparse Qwen3-VL vision encoder for codec patches.

Reuses every Qwen3-VL vision weight (patch embedding, absolute position
embedding, vision blocks, merger) but changes how the input is assembled:

* the input is the selected patches only, each duplicated along the temporal
  axis to size two (never pairing two source frames into one temporal patch);
* absolute spatial embeddings are interpolated over the COMPLETE source grid and
  gathered at each patch's original coordinate;
* vision RoPE is computed from the original ``(h, w)`` coordinates;
* FlashAttention ``cu_seqlens`` has one segment per source frame, so no frame
  can attend to another frame's patches.

Only the final merger output is returned; DeepStack feature injection into the
language model is intentionally not used (a spec non-goal).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionModel,
    Qwen3VLVisionRotaryEmbedding,
)

from .sparse_positions import (
    build_frame_cu_seqlens,
    gather_full_grid_positions,
    patch_grid_coords,
    vision_rope_from_original_coords,
)


@dataclass
class SparseVisionOutput:
    last_hidden_state: torch.Tensor  # [N, hidden]
    merged: torch.Tensor  # [N // unit, out_hidden]


def _fast_pos_embed_for_grid(pos_embed: nn.Embedding, num_grid_per_side: int, grid_h: int, grid_w: int) -> torch.Tensor:
    """Absolute position embeddings interpolated for a full ``(grid_h, grid_w)`` grid.

    Mirrors ``Qwen3VLVisionModel.fast_pos_embed_interpolate`` for a single frame
    and a temporal size of one, returning ``[grid_h*grid_w, D]`` in row-major
    ``(h, w)`` order (patch layout, before any block permutation).
    """
    device = pos_embed.weight.device
    h_idxs = torch.linspace(0, num_grid_per_side - 1, int(grid_h), device=device)
    w_idxs = torch.linspace(0, num_grid_per_side - 1, int(grid_w), device=device)

    h_floor = h_idxs.int()
    w_floor = w_idxs.int()
    h_ceil = (h_idxs.int() + 1).clip(max=num_grid_per_side - 1)
    w_ceil = (w_idxs.int() + 1).clip(max=num_grid_per_side - 1)

    dh = h_idxs - h_floor
    dw = w_idxs - w_floor
    base_h = h_floor * num_grid_per_side
    base_h_ceil = h_ceil * num_grid_per_side

    indices = [
        (base_h[None].T + w_floor[None]).flatten(),
        (base_h[None].T + w_ceil[None]).flatten(),
        (base_h_ceil[None].T + w_floor[None]).flatten(),
        (base_h_ceil[None].T + w_ceil[None]).flatten(),
    ]
    weights = [
        ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
        ((1 - dh)[None].T * dw[None]).flatten(),
        (dh[None].T * (1 - dw)[None]).flatten(),
        (dh[None].T * dw[None]).flatten(),
    ]
    idx_tensor = torch.stack(indices).to(device)
    weight_tensor = torch.stack(weights).to(dtype=pos_embed.weight.dtype, device=device)
    gathered = pos_embed(idx_tensor) * weight_tensor[:, :, None]
    return gathered.sum(0)


class AeroRealtimeSparseVisionModel(Qwen3VLVisionModel):
    """Qwen3-VL vision tower adapted to sparse, per-frame codec patches."""

    def forward(  # type: ignore[override]
        self,
        pixel_values: torch.Tensor,
        video_patch_positions: torch.Tensor,
        video_frame_patch_counts: torch.Tensor,
        video_source_grid_hw: torch.Tensor,
        **kwargs,
    ) -> SparseVisionOutput:
        """Encode sparse patches with per-frame attention isolation.

        Args:
            pixel_values: ``[N, C, temporal_patch_size, patch, patch]`` patches in
                merger order.  ``N`` is the total number of selected patches and
                is a multiple of ``spatial_merge_unit`` (4 for Qwen3-VL).
            video_patch_positions: ``[N, 3]`` ``(frame_ordinal, h, w)`` original
                coordinates for each patch.
            video_frame_patch_counts: ``[F]`` patches per source frame (may
                contain zeros for frames with no selected blocks).
            video_source_grid_hw: ``[F, 2]`` padded source grid per frame.

        Returns:
            :class:`SparseVisionOutput` with the final merged features; one
            feature per selected ``2x2`` block.
        """
        if pixel_values.numel() == 0:
            out_hidden = int(self.merger.linear_fc2.out_features)
            return SparseVisionOutput(
                last_hidden_state=pixel_values.new_zeros((0, self.config.hidden_size)),
                merged=pixel_values.new_zeros((0, out_hidden)),
            )

        n_patches = int(pixel_values.shape[0])
        if n_patches % self.spatial_merge_unit != 0:
            raise ValueError(
                f"patch count {n_patches} is not a multiple of spatial_merge_unit "
                f"{self.spatial_merge_unit}"
            )
        if video_patch_positions.shape[0] != n_patches:
            raise ValueError(
                f"got {n_patches} patches but {video_patch_positions.shape[0]} positions"
            )
        if int(video_frame_patch_counts.sum().item()) != n_patches:
            raise ValueError(
                f"frame patch counts sum to {int(video_frame_patch_counts.sum().item())}, "
                f"expected {n_patches}"
            )

        device = pixel_values.device
        # ---- 1. patch embedding (temporal duplication is already encoded) ----
        # Flatten to ``[N, C*T*P*P]`` in the transformers convention so the tower
        # works with either the stock conv3d patch embed or the linear-ised
        # ``patch_embed_forward`` monkey patch (a key training speedup).
        if pixel_values.dim() == 5:
            pixel_values = pixel_values.reshape(pixel_values.shape[0], -1)
        hidden_states = self.patch_embed(pixel_values)

        # ---- 2. absolute embeddings from the COMPLETE source grid, gathered ----
        h, w = patch_grid_coords(video_patch_positions, num_patches=n_patches)
        selected_hw = torch.stack((h, w), dim=-1).to(device)
        frame_ids = video_patch_positions[:, 0].to(torch.long)
        patch_grid_hw = video_source_grid_hw.index_select(0, frame_ids)
        gathered_pos = hidden_states.new_empty(hidden_states.shape)
        for grid_hw in torch.unique(patch_grid_hw, dim=0):
            grid_h, grid_w = (int(v.item()) for v in grid_hw)
            grid_mask = (patch_grid_hw == grid_hw).all(dim=-1)
            grid_indices = grid_mask.nonzero(as_tuple=False).reshape(-1)
            grid_selected_hw = selected_hw.index_select(0, grid_indices)
            full_pos = _fast_pos_embed_for_grid(
                self.pos_embed, self.num_grid_per_side, grid_h, grid_w
            )
            grid_pos = gather_full_grid_positions(
                full_pos, grid_selected_hw, grid_h, grid_w
            )
            gathered_pos.index_copy_(0, grid_indices, grid_pos.to(gathered_pos.dtype))
        hidden_states = hidden_states + gathered_pos.to(hidden_states.dtype)

        # ---- 3. vision RoPE from ORIGINAL coordinates ----
        # The rotary table is indexed by absolute patch row/col, so it must cover
        # the largest grid dimension.  Using original coords (not compacted sparse
        # indices) preserves the true spatial relationship between patches.
        max_hw = int(video_source_grid_hw.max().item())
        rotary_table = self.rotary_pos_emb(max_hw)
        rotary = vision_rope_from_original_coords(rotary_table, selected_hw)
        emb = torch.cat((rotary, rotary), dim=-1)
        position_embeddings = (emb.cos().to(hidden_states.dtype), emb.sin().to(hidden_states.dtype))

        # ---- 4. one attention segment per source frame ----
        cu_seqlens = build_frame_cu_seqlens(
            video_frame_patch_counts.tolist(), device=device
        )

        for blk in self.blocks:
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        merged = self.merger(hidden_states)
        return SparseVisionOutput(last_hidden_state=hidden_states, merged=merged)
