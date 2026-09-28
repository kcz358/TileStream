# coding=utf-8
"""Hydra entry point for sandbox evaluation."""

from __future__ import annotations

import asyncio
import inspect
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import hydra
from lmms_eval.tasks import TaskManager
from omegaconf import DictConfig

from aero_realtime.eval.api.sandbox import SandboxResult, SandboxSpec, SandboxState
from aero_realtime.eval.api.task import SandboxTask
from aero_realtime.eval.backends.aero_vllm import AeroVLLMBackend
from aero_realtime.eval.backends.openai_compatible import OpenAICompatibleBackend
from aero_realtime.eval.clients.pooled import BackendReplica, PooledModelClient
from aero_realtime.eval.config import resolved_eval_config, write_runtime_config
from aero_realtime.eval.runtime.output import SampleWriter, write_aggregate
from aero_realtime.eval.runtime.result_processor import ProcessedSample, load_result_processor
from aero_realtime.eval.runtime.scheduler import RuntimeConfig, SandboxScheduler

_TASKS_DIR = Path(__file__).resolve().parent / "tasks"


def _build_client(config: dict[str, Any]) -> PooledModelClient:
    backend_type = config["type"]
    model_args = dict(config.get("model_args") or {})
    model_variant = config.get("model_variant", "regular")
    codec_sample_fps = config.get("codec_sample_fps", 1.0)
    codec_audio_chunk_ms = config.get("codec_audio_chunk_ms", 80.0)
    model = model_args.pop("model", None)
    if not model:
        raise ValueError("eval_config.backend.model_args.model is required")

    replicas: list[BackendReplica] = []
    for replica_config in config.get("replicas") or []:
        replica = dict(replica_config)
        replica_id = replica.pop("replica_id")
        max_concurrency = replica.pop("max_concurrency", 1)
        if backend_type == "openai_compatible":
            backend = OpenAICompatibleBackend(
                replica_id=replica_id,
                model=model,
                max_concurrency=max_concurrency,
                **model_args,
                **replica,
            )
        elif backend_type == "aero_vllm":
            if replica:
                raise ValueError(
                    f"unsupported AeroVLLM replica settings: {', '.join(sorted(replica))}"
                )
            backend = AeroVLLMBackend(
                replica_id=replica_id,
                model=model,
                max_concurrency=max_concurrency,
                engine_args=model_args,
                model_variant=model_variant,
                codec_sample_fps=codec_sample_fps,
                codec_audio_chunk_ms=codec_audio_chunk_ms,
            )
        else:
            raise ValueError(f"unsupported backend type: {backend_type!r}")
        replicas.append(BackendReplica(replica_id, backend))
    if not replicas:
        raise ValueError("eval_config.backend.replicas must not be empty")
    return PooledModelClient(replicas)


def _aggregate(
    task: SandboxTask,
    payloads: list[dict[str, Any]],
    output_dir: str,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    args = SimpleNamespace(output_path=output_dir)
    for metric, function in task.aggregation().items():
        items = [payload[metric] for payload in payloads if metric in payload]
        if items:
            results[metric] = function(items, args=args)
    return results


async def _run_task(
    task_name: str,
    config: dict[str, Any],
    task_manager: TaskManager,
) -> dict[str, Any]:
    task = task_manager.load_task_or_group(task_name, task_type="chat")[task_name]
    if not isinstance(task, SandboxTask):
        raise TypeError(f"{task_name!r} did not resolve to a sandbox task")

    backend_config = config["backend"]
    task_config = config["task"]
    model = backend_config["model_args"]["model"]
    configure = getattr(task, "configure_sandbox", None)
    if callable(configure):
        sandbox_block = task_config.get("sandbox") or {}
        supported = set(inspect.signature(configure).parameters)
        configure_kwargs: dict[str, Any] = {"model": model, "data_dir": sandbox_block.get("data_dir")}
        if "archive_dir" in supported:
            configure_kwargs["archive_dir"] = sandbox_block.get("archive_dir")
        configure(**configure_kwargs)
    if task.config.generation_kwargs is None:
        task.config.generation_kwargs = {}
    task.config.generation_kwargs.update(task_config.get("generation_kwargs") or {})

    output_config = config["output"]
    output_dir = output_config["dir"]
    writer = None
    if output_config.get("log_samples", True):
        writer = SampleWriter(
            output_dir,
            task_name=task_name,
            file_name=f"{task_name}.samples.jsonl",
        )
    samples: list[ProcessedSample] = []

    def on_sample(spec: SandboxSpec, result: SandboxResult) -> None:
        metrics: dict[str, Any] | None = None
        if result.state is not SandboxState.FAILED:
            metrics = task.process_sandbox_result(spec, result)
        samples.append(ProcessedSample(spec=spec, raw=result, metrics=metrics or {}))
        if writer is not None:
            writer.write(spec, result, metrics)

    runtime_config = RuntimeConfig(**config["runtime"])
    started = time.time()
    try:
        scheduler = SandboxScheduler(
            task,
            _build_client(backend_config),
            runtime_config,
            on_sample=on_sample,
        )
        outcome = await scheduler.run(
            task.sandbox_specs(
                limit=task_config.get("limit"),
                offset=task_config.get("offset", 0),
            )
        )
    finally:
        if writer is not None:
            writer.close()

    payloads = [sample.metrics for sample in samples]
    processor = load_result_processor(
        task_config.get("result_processor"),
        judge_client_factory=_build_client,
    )
    if processor is not None:
        try:
            payloads = await processor.process(samples)
        finally:
            await processor.aclose()

    return {
        "task": task_name,
        "completed": outcome.completed,
        "failed": outcome.failed,
        "errors": outcome.errors,
        "elapsed_seconds": time.time() - started,
        "metrics": _aggregate(task, payloads, output_dir),
    }


async def _run(config: dict[str, Any]) -> int:
    output_dir = config["output"]["dir"]
    config_path = write_runtime_config(config, output_dir)
    print(f"[aero-eval] resolved config written to {config_path}")

    task_manager = TaskManager(include_path=str(_TASKS_DIR), include_defaults=False)
    results = []
    for task_name in config["task"]["names"]:
        results.append(await _run_task(task_name, config, task_manager))
    write_aggregate(output_dir, {"config": str(config_path), "tasks": results})
    return 0 if all(result["failed"] == 0 for result in results) else 1


@hydra.main(version_base=None, config_path="../configs", config_name="eval_config")
def main(config: DictConfig) -> None:
    raise SystemExit(asyncio.run(_run(resolved_eval_config(config))))


if __name__ == "__main__":
    main()
