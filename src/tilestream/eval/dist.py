# coding=utf-8
"""Minimal distributed helpers for data-parallel evaluation.

Each evaluation process owns one data-parallel rank and runs its own model
instance. Ranks are derived from the torchrun environment when present, and the
process falls back to a single rank otherwise. Result gathering is left to the
runtime, which reads every rank's shard from the shared output directory.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DistInfo:
    rank: int
    world_size: int

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def dist_info() -> DistInfo:
    world_size = _env_int("WORLD_SIZE", 1)
    rank = _env_int("RANK", 0)
    if world_size < 1:
        raise ValueError("WORLD_SIZE must be at least 1")
    if not 0 <= rank < world_size:
        raise ValueError(f"RANK {rank} is out of range for WORLD_SIZE {world_size}")
    return DistInfo(rank=rank, world_size=world_size)


def init_dist(info: DistInfo) -> None:
    """Initialize a gloo process group so ranks can barrier. No-op for one rank.

    gloo is used because the runtime only needs cross-rank synchronization, not
    GPU collectives; this avoids binding NCCL to the model's GPUs. The timeout
    is deliberately generous: a task's runtime is the slowest rank's, and a
    single pathological video can make one rank far slower than the rest, so a
    short wait would kill the job while it is still making progress.
    """
    if info.world_size <= 1:
        return
    import datetime

    import torch.distributed as dist

    if dist.is_initialized():
        return
    timeout = datetime.timedelta(
        seconds=float(os.environ.get("TILESTREAM_EVAL_GLOO_TIMEOUT_S", "43200"))
    )
    dist.init_process_group(backend="gloo", timeout=timeout)


def barrier() -> None:
    """Synchronize all data-parallel ranks when a process group is active."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def bind_device(info: DistInfo) -> None:
    """Pin this process to its GPU when more than one device is visible.

    Under torchrun the entry point narrows ``CUDA_VISIBLE_DEVICES`` to a single
    GPU per rank, so nothing more is needed. Otherwise (multi-GPU visible) the
    process is pinned to its ``LOCAL_RANK``.
    """
    if info.world_size <= 1:
        return
    import torch

    if not torch.cuda.is_available():
        return
    if torch.cuda.device_count() > 1:
        torch.cuda.set_device(_env_int("LOCAL_RANK", info.rank))


__all__ = ["DistInfo", "barrier", "bind_device", "dist_info", "init_dist"]
