# coding=utf-8
"""Run OVO-Bench through the sandbox runtime against an OpenAI-compatible server.

Example::

    HF_HOME=/sn-post/kckczhang/.cache/huggingface \\
    python examples/eval/dummy_oai_server.py --port 8000

    HF_HOME=/sn-post/kckczhang/.cache/huggingface \\
    python examples/eval/run_ovobench.py \\
      --base-url http://127.0.0.1:8000/v1 \\
      --model dummy-ovo \\
      --tasks ovo_realtime,ovo_backward,ovo_forward \\
      --limit 2 \\
      --output-dir results/ovobench-sandbox

Tasks are loaded through LMMs-Eval, executed by ``OVOBenchTask`` sandboxes, and
served by ``OpenAICompatibleBackend`` behind a ``PooledModelClient``. Sample
results are written incrementally to ``samples.jsonl`` and the upstream OVO
aggregation functions produce ``aggregate.json`` plus their own submission files.

OVO's LMMs-Eval ``generation_kwargs`` include vLLM-style keys
(``max_new_tokens``, ``do_sample``) that the OpenAI-compatible backend rejects by
design so sampling configuration is never silently dropped. The runner performs
an explicit, logged translation (``max_new_tokens`` -> ``max_tokens``; dropping
``do_sample``) before executing; see :func:`_translate_generation_kwargs`.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from lmms_eval.tasks import TaskManager  # noqa: E402

from aero_realtime.eval.api.sandbox import SandboxResult, SandboxSpec, SandboxState  # noqa: E402
from aero_realtime.eval.backends.openai_compatible import OpenAICompatibleBackend  # noqa: E402
from aero_realtime.eval.clients.pooled import BackendReplica, PooledModelClient  # noqa: E402
from aero_realtime.eval.runtime.output import SampleWriter, write_aggregate  # noqa: E402
from aero_realtime.eval.runtime.scheduler import RuntimeConfig, SandboxScheduler  # noqa: E402
from aero_realtime.eval.tasks.ovobench import OVOBenchTask  # noqa: E402

_HF_HOME_HINT = "/sn-post/kckczhang/.cache/huggingface"

_DROPPED_GENERATION_KEYS = frozenset({"do_sample", "temperature_new"})
_RENAMED_GENERATION_KEYS = {"max_new_tokens": "max_tokens"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run OVO-Bench through the sandbox eval runtime")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default="dummy-ovo")
    parser.add_argument("--tasks", default="ovo_realtime,ovo_backward,ovo_forward")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--prepare-workers", type=int, default=4)
    parser.add_argument("--max-prepared-sandboxes", type=int, default=16)
    parser.add_argument("--max-in-flight-requests", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=None, help="Override translated max_tokens")
    parser.add_argument("--output-dir", default="results/ovobench-sandbox")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--data-dir", default=None, help="Pre-extracted chunked videos directory")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-concurrency", type=int, default=8)
    return parser


def _translate_generation_kwargs(generation: dict[str, Any], *, max_tokens: int | None) -> dict[str, Any]:
    """Map OVO generation kwargs onto OpenAI-compatible kwargs.

    ``max_new_tokens`` becomes ``max_tokens``; the vLLM-only ``do_sample`` and
    ``temperature_new`` keys are dropped because OpenAI-compatible endpoints do
    not accept them. The backend keeps rejecting the upstream keys, so the
    translation is explicit here instead of being silently absorbed.
    """
    translated: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in generation.items():
        if key in _DROPPED_GENERATION_KEYS:
            dropped.append(key)
        elif key in _RENAMED_GENERATION_KEYS:
            translated[_RENAMED_GENERATION_KEYS[key]] = value
        else:
            translated[key] = value
    if max_tokens is not None:
        translated["max_tokens"] = max_tokens
    if dropped:
        print(f"[run_ovobench] dropped unsupported generation keys: {', '.join(sorted(dropped))}")
    return translated


def _prepare_task(task: OVOBenchTask, *, data_dir: str | None, max_tokens: int | None) -> None:
    upstream = task.upstream_task
    if data_dir is not None:
        upstream.lmms_eval_specific_kwargs["data_dir"] = data_dir
    upstream.config.generation_kwargs = _translate_generation_kwargs(
        dict(upstream.config.generation_kwargs or {}),
        max_tokens=max_tokens,
    )


def _aggregate(task: OVOBenchTask, payloads: list[dict[str, Any]], output_dir: str) -> dict[str, Any]:
    aggregations = task.aggregation()
    args = SimpleNamespace(output_path=output_dir)
    results: dict[str, Any] = {}
    for metric, fn in aggregations.items():
        items = [payload[metric] for payload in payloads if metric in payload]
        if not items:
            continue
        results[metric] = fn(items, args=args)
    return results


def _build_client(args: argparse.Namespace) -> PooledModelClient:
    backend = OpenAICompatibleBackend(
        replica_id="openai-0",
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        timeout=args.timeout,
        max_concurrency=args.max_concurrency,
    )
    return PooledModelClient([BackendReplica("openai-0", backend)])


async def _run_task(
    task_name: str,
    *,
    args: argparse.Namespace,
    task_manager: TaskManager,
) -> dict[str, Any]:
    task = OVOBenchTask.from_task_name(task_name, model_name=args.model, task_manager=task_manager)
    _prepare_task(task, data_dir=args.data_dir, max_tokens=args.max_tokens)

    writer = SampleWriter(args.output_dir, task_name=task_name, file_name=f"{task_name}.samples.jsonl")
    payloads: list[dict[str, Any]] = []

    def on_sample(spec: SandboxSpec, result: SandboxResult) -> None:
        metrics: dict[str, Any] | None = None
        if result.state is not SandboxState.FAILED:
            metrics = task.process_sandbox_result(spec, result)
            payloads.append(metrics)
        writer.write(spec, result, metrics)

    config = RuntimeConfig(
        prepare_workers=args.prepare_workers,
        max_prepared_sandboxes=args.max_prepared_sandboxes,
        max_in_flight_requests=args.max_in_flight_requests,
        fail_fast=args.fail_fast,
    )
    started = time.time()
    try:
        scheduler = SandboxScheduler(task, _build_client(args), config, on_sample=on_sample)
        summary = await scheduler.run(task.sandbox_specs(limit=args.limit, offset=args.offset))
    finally:
        writer.close()
    elapsed = time.time() - started

    aggregates = _aggregate(task, payloads, args.output_dir)
    print(f"[run_ovobench] {task_name}: completed={summary.completed} failed={summary.failed} in {elapsed:.2f}s")
    return {
        "task": task_name,
        "completed": summary.completed,
        "failed": summary.failed,
        "errors": summary.errors,
        "elapsed_seconds": elapsed,
        "metrics": aggregates,
    }


async def _main_async(args: argparse.Namespace) -> int:
    if not os.environ.get("HF_HOME"):
        print(f"[run_ovobench] warning: HF_HOME is unset; OVO assets resolve under ~/.cache/huggingface. Set HF_HOME={_HF_HOME_HINT}")

    task_names = [name.strip() for name in args.tasks.split(",") if name.strip()]
    task_manager = TaskManager()

    results: list[dict[str, Any]] = []
    for task_name in task_names:
        results.append(
            await _run_task(task_name, args=args, task_manager=task_manager),
        )

    aggregate_path = write_aggregate(args.output_dir, {"tasks": results})
    print(f"[run_ovobench] aggregate written to {aggregate_path}")
    return 0 if all(result["failed"] == 0 for result in results) else 1


def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(asyncio.run(_main_async(args)))


if __name__ == "__main__":
    main()
