# coding=utf-8
"""Restore codec-selected sparse patches back to their original source frames.

A ``codec-video-prep`` run turns a video into a sequence of *canvases*.  Each
canvas is a ``16*H x 16*W`` RGB collage of 16x16 patches, laid out **row-major**
(``h`` outer, ``w`` inner).  The run also writes
``src_patch_position.npy[i] = [source_frame_id, h, w]`` flat over
``(canvas, slot)`` as ``i = canvas_idx * S_full + h * W + w`` (``S_full = H*W``),
so a canvas and its slice of ``src_patch_position`` line up slot for slot.  ``h``
and ``w`` are patch indices in the resized-and-padded source frame grid; padding
slots carry ``[-1, -1, -1]``.

Pixels are read from the canvas images themselves.  Canvases are stored the way
the codec wrote them (JPEG by default), which is the same pixels the offline
preprocessing is meant to persist -- training never re-decodes the source video.

The model never sees a canvas: it sees patches grouped by their original source
frame, in the original ``2x2`` block order the Qwen spatial merger expects.

This module is import-safe in the *training* environment: it consumes the codec
artifacts (numpy arrays + canvas image files) but never imports
``codec_video_prep``.

Coordinate conventions
---------------------
* ``h``/``w`` are patch indices in the **resized and padded** source frame grid
  (``patch_size`` pixels per cell).  Padded grid height/width are divisible by
  ``block_size`` so every complete block exists.
* ``src_patch_position.npy`` is flat over ``(canvas, slot)``: index
  ``i = canvas_idx * S_full + h * grid_w + w``, with ``S_full = grid_h*grid_w``.
* This module accepts already-decoded canvases (``uint8 [K,3,H,W]``) so it stays
  image-backend agnostic; the preprocessing module loads the files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


class SparseBlockError(ValueError):
    """Raised when codec output cannot form a valid merger block."""


def canvas_slot_coords(grid_h: int, grid_w: int) -> List[Tuple[int, int]]:
    """Patch ``(h, w)`` coordinates in the canvas row-major slot order.

    ``codec-video-prep`` stores each canvas as patch cells laid out row-major
    (``h`` outer, ``w`` inner), and re-indexes ``src_patch_position.npy`` to the
    matching flat order ``img_idx * S_full + h * grid_w + w``.  Slot ``j`` of a
    canvas therefore holds the patch for coordinate ``(j // grid_w, j % grid_w)``.
    """
    gh, gw = int(grid_h), int(grid_w)
    if gh <= 0 or gw <= 0:
        raise SparseBlockError(f"invalid grid {(gh, gw)}")
    return [(h, w) for h in range(gh) for w in range(gw)]


@dataclass
class SparseVideo:
    """Patches grouped by original frame and ordered for the Qwen merger."""

    patches: torch.Tensor  # uint8 [N, 3, 16, 16]
    patch_positions: torch.Tensor  # int32 [N, 3]: source frame id, h, w
    frame_pts: List[float]
    frame_patch_counts: List[int]
    frame_grid_hw: List[Tuple[int, int]]
    frame_gop_ids: List[int]
    frame_ids: List[int] = field(default_factory=list)

    @property
    def num_patches(self) -> int:
        return int(self.patches.shape[0])

    @property
    def num_frames(self) -> int:
        return len(self.frame_pts)

    def validate(self) -> None:
        n = self.num_patches
        if self.patches.ndim != 4 or tuple(self.patches.shape[1:]) != (3, 16, 16):
            raise SparseBlockError(
                f"patches must be [N,3,16,16], got {tuple(self.patches.shape)}"
            )
        if tuple(self.patch_positions.shape) != (n, 3):
            raise SparseBlockError(
                f"patch_positions must be [N,3], got {tuple(self.patch_positions.shape)}"
            )
        if sum(self.frame_patch_counts) != n:
            raise SparseBlockError(
                f"sum(frame_patch_counts)={sum(self.frame_patch_counts)} != N={n}"
            )
        for name, seq in (
            ("frame_pts", self.frame_pts),
            ("frame_patch_counts", self.frame_patch_counts),
            ("frame_grid_hw", self.frame_grid_hw),
            ("frame_gop_ids", self.frame_gop_ids),
            ("frame_ids", self.frame_ids),
        ):
            if len(seq) != self.num_frames:
                raise SparseBlockError(
                    f"{name} has length {len(seq)}, expected {self.num_frames}"
                )


@dataclass
class PreparedCodecSample:
    """One training sample after codec preprocessing."""

    sample_id: str
    messages_json: str
    realtime: bool
    clip_start_sec: float
    clip_end_sec: float
    sparse: SparseVideo
    audio_features: torch.Tensor
    audio_attention_mask: torch.Tensor
    estimated_length: int
    category: str = "ordinary_qa"
    video_key: str = ""
    video_path: str = ""          # absolute path to the source video
    data_folder: str = ""        # dataset root the relative url resolves against
    extra: Dict[str, Any] = field(default_factory=dict)


def order_blocks_for_frame(
    coords: Sequence[Tuple[int, int]],
    frame_grid_hw: Tuple[int, int],
    block_size: int = 2,
) -> torch.Tensor:
    """Sort one frame's selected patch coords into merger block order.

    Each complete ``block_size x block_size`` block is emitted row-major
    (top-left, top-right, bottom-left, bottom-right); blocks are emitted in
    row-major ``(h0, w0)`` order.

    Raises:
        SparseBlockError: on duplicates, out-of-grid coords, or an incomplete
            block.
    """
    grid_h, grid_w = int(frame_grid_hw[0]), int(frame_grid_hw[1])
    b = int(block_size)
    if grid_h % b or grid_w % b:
        raise SparseBlockError(
            f"frame grid {(grid_h, grid_w)} not divisible by block_size={b}"
        )
    coord_set = set()
    for h, w in coords:
        h, w = int(h), int(w)
        if not (0 <= h < grid_h and 0 <= w < grid_w):
            raise SparseBlockError(
                f"patch coord ({h},{w}) outside grid {(grid_h, grid_w)}"
            )
        if (h, w) in coord_set:
            raise SparseBlockError(f"duplicate patch coord ({h},{w}) in one frame")
        coord_set.add((h, w))

    blocks: List[List[Tuple[int, int]]] = []
    for h0 in range(0, grid_h, b):
        for w0 in range(0, grid_w, b):
            expected = [(h0 + dh, w0 + dw) for dh in range(b) for dw in range(b)]
            present = [c in coord_set for c in expected]
            if not any(present):
                continue
            if not all(present):
                raise SparseBlockError(
                    f"incomplete {b}x{b} block at ({h0},{w0}); "
                    f"present={[c for c, p in zip(expected, present) if p]}"
                )
            blocks.append(expected)

    flat = [c for blk in blocks for c in blk]
    return torch.tensor(flat, dtype=torch.int32).reshape(-1, 2)


def restore_sparse_frames(
    canvases: np.ndarray,
    src_positions: np.ndarray,
    frame_ids: Sequence[int],
    frame_pts: Sequence[float],
    grid_hw: Sequence[Tuple[int, int]],
    gop_ids: Sequence[int],
    images_per_group: int,
    patch_size: int = 16,
    block_size: int = 2,
) -> SparseVideo:
    """Group codec canvases into per-source-frame patches in merger order.

    Args:
        canvases: ``uint8 [K, 3, H, W]`` decoded canvases, in file order.
        src_positions: ``int32 [K*S_full, 3]`` flat ``[source_frame_id, h, w]``
            array (``S_full = grid_h*grid_w`` of one group's frame grid).
        frame_ids: sampled source frame indices, one per *sampled frame*
            (length = number of frames in timing metadata), in time order.
        frame_pts: per sampled frame time in seconds (normalized to clip start).
        grid_hw: one ``(grid_h, grid_w)`` per sampled frame (patch cells).
        gop_ids: one GOP index per sampled frame.
        images_per_group: canvases produced per codec group.
        patch_size: spatial side of one patch in pixels (16 here).
        block_size: merger block side (2 for Qwen3-VL).

    Returns:
        :class:`SparseVideo` with patches grouped by **source frame id**, and a
        per-sampled-frame timing table.  Frames with zero selected patches keep
        a ``frame_patch_counts`` entry of 0 and contribute no visual tokens.

    Notes:
        The codec sampler occasionally repeats a source frame index inside one
        group.  Repeated frame ids are collapsed to their first occurrence, and
        any repeated ``(frame_id, h, w)`` patch is kept once; the timing table is
        trimmed to the collapsed frame list so it stays aligned with
        ``frame_pts`` / ``frame_grid_hw`` / ``frame_gop_ids``.
    """
    canvases = np.asarray(canvases)
    src_positions = np.asarray(src_positions)
    frame_ids = [int(x) for x in frame_ids]
    num_frames = len(frame_ids)

    if len(frame_pts) != num_frames or len(grid_hw) != num_frames or len(gop_ids) != num_frames:
        raise SparseBlockError(
            "frame_ids/frame_pts/grid_hw/gop_ids must have equal length"
        )
    if canvases.ndim != 4 or canvases.shape[1] != 3:
        raise SparseBlockError(f"canvases must be [K,3,H,W], got {canvases.shape}")
    if src_positions.ndim != 2 or src_positions.shape[1] != 3:
        raise SparseBlockError(
            f"src_positions must be [N,3], got {src_positions.shape}"
        )

    grid_h, grid_w = int(grid_hw[0][0]), int(grid_hw[0][1])
    s_full = grid_h * grid_w
    if s_full <= 0:
        raise SparseBlockError("empty source grid")
    if canvases.shape[0] % images_per_group:
        raise SparseBlockError(
            f"canvas count {canvases.shape[0]} not a multiple of images_per_group={images_per_group}"
        )
    num_groups = canvases.shape[0] // images_per_group
    if src_positions.shape[0] != canvases.shape[0] * s_full:
        raise SparseBlockError(
            f"src_positions rows {src_positions.shape[0]} != canvases {canvases.shape[0]} * S_full {s_full}"
        )
    # Every group uses the same padded frame grid here (codec resizes uniformly).
    for gh, gw in grid_hw:
        if int(gh) != grid_h or int(gw) != grid_w:
            raise SparseBlockError(
                "all codec groups must share one padded grid; got "
                f"mixed grids including {(grid_h, grid_w)} and {(int(gh), int(gw))}"
            )

    slots = canvas_slot_coords(grid_h, grid_w)  # slot index -> pixel (h,w)

    # Group retained patches by source frame id.  The *pixel* for slot ``j`` sits
    # at ``slots[j]`` (row-major) in the canvas image; the patch's ORIGINAL
    # source coordinate comes from ``src_patch_position``.  Anchor canvases make
    # these coincide, packed canvases do not.
    per_frame_coords: Dict[int, List[Tuple[int, int]]] = {}
    per_frame_patches: Dict[int, List[np.ndarray]] = {}
    for canvas_idx in range(canvases.shape[0]):
        canvas = canvases[canvas_idx]
        canvas_h, canvas_w = int(canvas.shape[1]), int(canvas.shape[2])
        base = canvas_idx * s_full
        for slot_j, (ph, pw) in enumerate(slots):
            fid, sh, sw = (
                int(src_positions[base + slot_j, 0]),
                int(src_positions[base + slot_j, 1]),
                int(src_positions[base + slot_j, 2]),
            )
            if fid < 0 or sh < 0 or sw < 0:
                continue  # padding slot
            if not (0 <= sh < grid_h and 0 <= sw < grid_w):
                raise SparseBlockError(
                    f"canvas {canvas_idx} slot {slot_j} source coord {(sh, sw)} "
                    f"outside grid {(grid_h, grid_w)}"
                )
            y0, x0 = ph * patch_size, pw * patch_size
            if y0 + patch_size > canvas_h or x0 + patch_size > canvas_w:
                raise SparseBlockError(
                    f"slot {(ph, pw)} out of canvas {canvas_idx} bounds "
                    f"{(canvas_h, canvas_w)}"
                )
            per_frame_coords.setdefault(fid, []).append((sh, sw))
            per_frame_patches.setdefault(fid, []).append(
                canvas[:, y0 : y0 + patch_size, x0 : x0 + patch_size]
            )

    # The codec sampler can emit the same source frame index twice inside one
    # group (its refill/dedup step repeats an index).  That would duplicate the
    # frame in the timing table, so collapse repeats to the first occurrence.
    seen_frames: set = set()
    unique_frames: List[int] = []
    for fid in frame_ids:
        if fid in seen_frames:
            continue
        seen_frames.add(fid)
        unique_frames.append(fid)

    # A repeated frame index can also duplicate a retained (frame_id, h, w)
    # patch.  Keep the first occurrence; the copies are the same source patch.
    deduped_coords: Dict[int, List[Tuple[int, int]]] = {}
    deduped_patches: Dict[int, List[np.ndarray]] = {}
    for fid, coords in per_frame_coords.items():
        keep_c: List[Tuple[int, int]] = []
        keep_p: List[np.ndarray] = []
        seen_coords: set = set()
        for c, p in zip(coords, per_frame_patches[fid]):
            key = (int(c[0]), int(c[1]))
            if key in seen_coords:
                continue
            seen_coords.add(key)
            keep_c.append(key)
            keep_p.append(p)
        deduped_coords[fid] = keep_c
        deduped_patches[fid] = keep_p

    # Convert to padded, normalized sparse arrays in sampled-frame order.
    frame_pts = [float(x) for x in frame_pts]
    grid_hw = [(int(a), int(b)) for a, b in grid_hw]
    gop_ids = [int(x) for x in gop_ids]

    all_patches: List[np.ndarray] = []
    all_positions: List[Tuple[int, int, int]] = []
    frame_patch_counts: List[int] = []
    for fid in unique_frames:
        coords = deduped_coords.get(fid, [])
        if not coords:
            frame_patch_counts.append(0)
            continue
        ordered = order_blocks_for_frame(coords, (grid_h, grid_w), block_size)
        patches = deduped_patches[fid]
        coord_to_patch = {tuple(c): p for c, p in zip(coords, patches)}
        for h, w in ordered.tolist():
            all_patches.append(coord_to_patch[(h, w)])
            all_positions.append((fid, h, w))
        frame_patch_counts.append(int(ordered.shape[0]))

    # Trim the timing table to the collapsed frame list.
    keep_idx = [frame_ids.index(f) for f in unique_frames]
    frame_pts = [frame_pts[i] for i in keep_idx]
    grid_hw = [grid_hw[i] for i in keep_idx]
    gop_ids = [gop_ids[i] for i in keep_idx]
    frame_ids = unique_frames

    if all_patches:
        patches = torch.from_numpy(np.stack(all_patches, axis=0).astype(np.uint8))
        patch_positions = torch.tensor(all_positions, dtype=torch.int32).reshape(-1, 3)
    else:
        patches = torch.zeros((0, 3, patch_size, patch_size), dtype=torch.uint8)
        patch_positions = torch.zeros((0, 3), dtype=torch.int32)

    sparse = SparseVideo(
        patches=patches,
        patch_positions=patch_positions,
        frame_pts=frame_pts,
        frame_patch_counts=frame_patch_counts,
        frame_grid_hw=grid_hw,
        frame_gop_ids=gop_ids,
        frame_ids=frame_ids,
    )
    sparse.validate()
    return sparse
