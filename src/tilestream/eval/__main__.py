# coding=utf-8
"""Hydra entry point for the TileStream evaluation runtime.

Runs under ``torchrun`` for data parallelism: one process per rank, each pinned
to a single GPU. Device pinning must happen before torch/vLLM are imported, so
it is done at module import time and the heavy imports are deferred.
"""

from __future__ import annotations

import os


def _pin_visible_device() -> None:
    """Give each torchrun rank exactly one visible GPU.

    ``CUDA_VISIBLE_DEVICES`` is only narrowed when torchrun set ``LOCAL_RANK``
    and the user has not already chosen devices, so a manual single-process run
    keeps whatever the caller selected.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    local_rank = os.environ.get("LOCAL_RANK")
    if world_size > 1 and local_rank is not None and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = local_rank
        os.environ["LOCAL_RANK"] = "0"


_pin_visible_device()

from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

from tilestream.eval.config import (
    resolved_eval_config,
    resolve_output_dir,
    write_runtime_config,
)
from tilestream.eval.dist import bind_device, dist_info, init_dist

_TASKS_DIR = Path(__file__).resolve().parent / "tasks"


def _build_model(config: dict[str, Any]):
    from tilestream.eval.models.tilestream_vllm import TileStreamModel

    if not config.get("model"):
        raise ValueError("eval_config.backend.model is required")
    name = config.get("name", "tilestream_vllm")
    model_class = TileStreamModel
    extra = {}
    if name == "aero_realtime_vllm":
        from tilestream.eval.models.aero_realtime_vllm import AeroRealtimeVLLMModel

        model_class = AeroRealtimeVLLMModel
        extra = {
            "max_tokens": config.get("max_tokens", 128),
            "frame_limit": config.get("frame_limit", 128),
            "forbid_initial_rt_pad": config.get("forbid_initial_rt_pad", True),
        }
    elif name == "qwen_vllm":
        from tilestream.eval.models.qwen_vllm import QwenVLLMModel

        model_class = QwenVLLMModel
        extra = {
            "max_tokens": config.get("max_tokens", 128),
            "enable_thinking": config.get("enable_thinking", False),
        }
    elif name == "qwen3_omni_vllm":
        from tilestream.eval.models.qwen3_omni_vllm import Qwen3OmniVLLMModel

        model_class = Qwen3OmniVLLMModel
        extra = {
            "max_tokens": config.get("max_tokens", 128),
            "enable_thinking": config.get("enable_thinking", False),
            "enable_audio": config.get("enable_audio", True),
            "frame_limit": config.get("frame_limit"),
        }
    elif name == "minicpmo_vllm":
        from tilestream.eval.models.minicpmo_vllm import MiniCPMOVLLMModel

        model_class = MiniCPMOVLLMModel
        extra = {
            "max_tokens": config.get("max_tokens", 128),
            "enable_thinking": config.get("enable_thinking", False),
            "system_prompt": config.get("system_prompt", ""),
            "frame_limit": config.get("frame_limit"),
        }
    elif name == "internvl_vllm":
        from tilestream.eval.models.internvl_vllm import InternVLVLLMModel

        model_class = InternVLVLLMModel
        extra = {
            "max_tokens": config.get("max_tokens", 128),
            "frame_limit": config.get("frame_limit"),
        }
    elif name == "onevision2_vllm":
        from tilestream.eval.models.onevision2_vllm import OneVision2VLLMModel

        model_class = OneVision2VLLMModel
        extra = {
            "max_tokens": config.get("max_tokens", 128),
            "codec_max_pixels": config.get("codec_max_pixels", 150000),
            "codec_cache_dir": config["codec_cache_dir"],
        }
    elif name == "mage_transformers":
        from tilestream.eval.models.mage_transformers import MageTransformersModel

        model_class = MageTransformersModel
        extra = {
            "max_tokens": config.get("max_tokens", 128),
            "attn_implementation": config.get("attn_implementation", "sdpa"),
        }
    elif name != "tilestream_vllm":
        raise ValueError(f"unknown evaluation backend: {name}")
    return model_class(
        model=config["model"],
        tensor_parallel_size=config.get("tensor_parallel_size", 1),
        max_model_len=config.get("max_model_len", 32768),
        gpu_memory_utilization=config.get("gpu_memory_utilization", 0.8),
        max_num_seqs=config.get("max_num_seqs"),
        enforce_eager=config.get("enforce_eager", True),
        limit_mm_per_prompt=config.get("limit_mm_per_prompt", 4096),
        max_num_batched_tokens=config.get("max_num_batched_tokens"),
        mrope_max_position_embeddings=config.get("mrope_max_position_embeddings", 524288),
        engine_kwargs=config.get("engine_kwargs"),
        temperature=config.get("temperature", 0.7),
        top_k=config.get("top_k", 50),
        top_p=config.get("top_p", 0.95),
        codec=config.get("codec"),
        codec_cache_root=config.get("codec_cache_root"),
        recent_video=config.get("recent_video"),
        **extra,
    )


def _run_task(
    task_name: str,
    config: dict[str, Any],
    model,
    task_manager,
    *,
    datetime_str: str,
) -> dict[str, Any]:
    from tilestream.eval.runtime import run_task
    from tilestream.eval.task import Task

    task = task_manager.load_task_or_group(task_name)[task_name]
    if not isinstance(task, Task):
        raise TypeError(f"{task_name!r} did not resolve to a stream task")

    task_config = config["task"]
    output_config = config["output"]
    pipeline_config = config.get("pipeline", {})
    dist = dist_info()
    report = run_task(
        task,
        model,
        dist,
        task_name=task_name,
        limit=task_config.get("limit"),
        offset=task_config.get("offset", 0),
        batch_size=task_config.get("batch_size"),
        output_dir=output_config["dir"],
        log_samples=output_config.get("log_samples", True),
        prefetch_factor=pipeline_config.get("prefetch_factor", 2),
        num_workers=pipeline_config.get("num_workers", 4),
        datetime_str=datetime_str,
    )
    return {
        "task": report.task,
        "completed": report.completed,
        "errors": report.errors,
        "elapsed_seconds": report.elapsed_seconds,
        "metrics": report.metrics,
    }


def _run(config: dict[str, Any]) -> int:
    from lmms_eval.tasks import TaskManager
    from lmms_eval.utils import get_datetime_str

    from tilestream.eval.runtime import write_results

    model_name = config["backend"].get("model") or ""
    model_args = config["backend"].get("model_args", "")
    # Task groups default the run subdirectory to their own name.
    if not config["output"].get("group"):
        config["output"]["group"] = config["task"].get("group")
    output_dir = resolve_output_dir(config, model_name)
    config["output"]["dir"] = output_dir
    datetime_str = get_datetime_str()
    config_path = write_runtime_config(config, output_dir, datetime_str)
    dist = dist_info()
    init_dist(dist)
    bind_device(dist)
    if dist.is_main:
        print(f"[tilestream-eval] resolved config written to {config_path}")

    task_manager = TaskManager(include_path=str(_TASKS_DIR), include_defaults=False)
    model = _build_model(config["backend"])
    results = []
    try:
        for task_name in config["task"]["names"]:
            results.append(
                _run_task(
                    task_name,
                    config,
                    model,
                    task_manager,
                    datetime_str=datetime_str,
                )
            )
    finally:
        close = getattr(model, "close", None)
        if close is not None:
            close()
    if dist.is_main:
        path = write_results(
            output_dir,
            model_name=model_name,
            model_args=model_args,
            tasks=results,
            datetime_str=datetime_str,
        )
        print(f"[tilestream-eval] results written to {path}")
    return 0 if all(not result["errors"] for result in results) else 1


@hydra.main(version_base=None, config_path="../configs", config_name="eval_config")
def main(config: DictConfig) -> None:
    raise SystemExit(_run(resolved_eval_config(config)))


if __name__ == "__main__":
    main()
