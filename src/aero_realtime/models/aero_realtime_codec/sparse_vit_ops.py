# coding=utf-8
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.distributed as dist
from torch.distributed._functional_collectives import (
    all_gather_tensor_autograd,
    all_to_all_single,
    all_to_all_single_autograd,
)

from lmms_engine.parallel.vit_parallel.balance import lpt_balance


def _cp_frame_range(num_frames: int, cp_rank: int, cp_size: int) -> Tuple[int, int]:
    per_rank = (num_frames + cp_size - 1) // cp_size
    start = min(cp_rank * per_rank, num_frames)
    return start, min(start + per_rank, num_frames)


def _frame_permutation(counts: torch.Tensor, frame_order: torch.Tensor) -> torch.Tensor:
    if frame_order.numel() == 0:
        return counts.new_empty(0)
    starts = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
    return torch.cat(
        [torch.arange(starts[index], starts[index + 1], device=counts.device) for index in frame_order.tolist()]
    )


def _all_gather_variable_dim0(x: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    world_size = dist.get_world_size(group=group)
    local_length = x.shape[0]
    lengths = [None for _ in range(world_size)]
    dist.all_gather_object(lengths, local_length, group=group)
    max_length = max(lengths)
    if local_length < max_length:
        padding = x.new_zeros((max_length - local_length, *x.shape[1:]))
        x = torch.cat((x, padding), dim=0)
    gathered = all_gather_tensor_autograd(x, gather_dim=0, group=group)
    return torch.cat(
        [chunk[:length] for chunk, length in zip(gathered.split(max_length, dim=0), lengths)],
        dim=0,
    )


def input_dispatch(
    self,
    pixel_values: torch.Tensor,
    video_patch_positions: torch.Tensor,
    video_frame_patch_counts: torch.Tensor,
    video_source_grid_hw: torch.Tensor,
    *,
    group: dist.ProcessGroup,
    cp_group: Optional[dist.ProcessGroup] = None,
    **kwargs,
) -> Tuple[Tuple, Dict[str, Any], Dict[str, Any]]:
    world_size = dist.get_world_size(group=group)
    rank = dist.get_rank(group=group)
    cp_rank = dist.get_rank(group=cp_group) if cp_group is not None else 0
    cp_size = dist.get_world_size(group=cp_group) if cp_group is not None else 1

    counts = video_frame_patch_counts.reshape(-1).to(torch.long)
    grids = video_source_grid_hw.reshape(-1, 2)
    frame_start, frame_end = _cp_frame_range(counts.numel(), cp_rank, cp_size)
    patch_start = int(counts[:frame_start].sum().item())
    local_counts = counts[frame_start:frame_end].contiguous()
    local_grids = grids[frame_start:frame_end].contiguous()
    local_patch_count = int(local_counts.sum().item())
    local_pixels = pixel_values[patch_start : patch_start + local_patch_count].contiguous()
    local_positions = video_patch_positions[patch_start : patch_start + local_patch_count].contiguous()

    loads_by_rank = [None for _ in range(world_size)]
    frames_by_rank = [None for _ in range(world_size)]
    local_loads = local_counts.tolist()
    dist.all_gather_object(loads_by_rank, local_loads, group=group)
    dist.all_gather_object(frames_by_rank, local_counts.numel(), group=group)
    global_loads = [load for rank_loads in loads_by_rank for load in rank_loads]
    assignment, load_per_rank = lpt_balance(
        global_loads,
        num_ranks=world_size,
        frames_per_rank=frames_by_rank,
    )

    global_start = sum(frames_by_rank[:rank])
    local_assignment = assignment[global_start : global_start + local_counts.numel()]
    input_patch_splits = [0] * world_size
    input_frame_splits = [0] * world_size
    for count, destination in zip(local_loads, local_assignment):
        input_patch_splits[destination] += count
        input_frame_splits[destination] += 1

    output_patch_splits = [0] * world_size
    output_frame_splits = [0] * world_size
    cursor = 0
    for source in range(world_size):
        for frame_index in range(cursor, cursor + frames_by_rank[source]):
            if assignment[frame_index] == rank:
                output_patch_splits[source] += global_loads[frame_index]
                output_frame_splits[source] += 1
        cursor += frames_by_rank[source]

    device = pixel_values.device
    if local_counts.numel() > 0:
        send_order = torch.argsort(
            torch.tensor(local_assignment, dtype=torch.long, device=device),
            stable=True,
        )
        patch_order = _frame_permutation(local_counts.to(device), send_order)
        send_pixels = local_pixels.index_select(0, patch_order).contiguous()
        send_positions = local_positions.index_select(0, patch_order).contiguous()
        send_counts = local_counts.to(device).index_select(0, send_order).contiguous()
        send_grids = local_grids.to(device).index_select(0, send_order).contiguous()
    else:
        send_order = torch.empty(0, dtype=torch.long, device=device)
        send_pixels = pixel_values.new_zeros((0, *pixel_values.shape[1:]))
        send_positions = video_patch_positions.new_zeros((0, 3))
        send_counts = counts.new_zeros(0, device=device)
        send_grids = grids.new_zeros((0, 2), device=device)

    recv_pixels = all_to_all_single(
        send_pixels,
        output_split_sizes=output_patch_splits,
        input_split_sizes=input_patch_splits,
        group=group,
    )
    recv_positions = all_to_all_single(
        send_positions,
        output_split_sizes=output_patch_splits,
        input_split_sizes=input_patch_splits,
        group=group,
    )
    recv_counts = all_to_all_single(
        send_counts,
        output_split_sizes=output_frame_splits,
        input_split_sizes=input_frame_splits,
        group=group,
    )
    recv_grids = all_to_all_single(
        send_grids,
        output_split_sizes=output_frame_splits,
        input_split_sizes=input_frame_splits,
        group=group,
    )
    recv_positions = recv_positions.clone()
    recv_positions[:, 0] = torch.repeat_interleave(
        torch.arange(recv_counts.numel(), device=device, dtype=recv_positions.dtype),
        recv_counts,
    )
    from .flops import record_sparse_vision_work

    record_sparse_vision_work(recv_counts.detach().cpu().tolist())

    context = {
        "group": group,
        "cp_group": cp_group,
        "return_patch_input_splits": output_patch_splits,
        "return_patch_output_splits": input_patch_splits,
        "send_order": send_order,
        "local_counts": local_counts.to(device),
        "load_per_rank": load_per_rank,
        "merge_scale": int(self.spatial_merge_unit),
    }
    return (
        (self, recv_pixels, recv_positions, recv_counts, recv_grids),
        kwargs,
        context,
    )


def _return_and_restore_order(
    tensor: torch.Tensor,
    *,
    input_splits: list[int],
    output_splits: list[int],
    send_order: torch.Tensor,
    local_counts: torch.Tensor,
    scale: int,
    group: dist.ProcessGroup,
    cp_group: Optional[dist.ProcessGroup],
) -> torch.Tensor:
    tensor = all_to_all_single_autograd(
        tensor,
        output_split_sizes=[size // scale for size in output_splits],
        input_split_sizes=[size // scale for size in input_splits],
        group=group,
    )
    if send_order.numel() > 0:
        inverse_order = torch.empty_like(send_order)
        inverse_order[send_order] = torch.arange(send_order.numel(), device=send_order.device)
        ordered_counts = local_counts.index_select(0, send_order) // scale
        tensor_order = _frame_permutation(ordered_counts, inverse_order)
        tensor = tensor.index_select(0, tensor_order)
    if cp_group is not None and dist.get_world_size(group=cp_group) > 1:
        tensor = _all_gather_variable_dim0(tensor, cp_group)
    return tensor


def output_dispatch(output, context):
    common = {
        "input_splits": context["return_patch_input_splits"],
        "output_splits": context["return_patch_output_splits"],
        "send_order": context["send_order"],
        "local_counts": context["local_counts"],
        "group": context["group"],
        "cp_group": context["cp_group"],
    }
    output.last_hidden_state = _return_and_restore_order(
        output.last_hidden_state,
        scale=1,
        **common,
    )
    output.merged = _return_and_restore_order(
        output.merged,
        scale=context["merge_scale"],
        **common,
    )
    return output
