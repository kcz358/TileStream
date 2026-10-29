# coding=utf-8
"""Evaluation runtime: evaluate -> process -> log -> aggregate -> persist.

For each task the runtime asks the task for its work units, runs them through
the stream model, converts outputs into metric records, writes one LMMs-Eval
style sample line per record, and aggregates with the YAML metric functions.
Data-parallel ranks gather their metric records so the main rank aggregates once.

Artifacts live under the run directory (``eval_config.output.dir``), which the
launcher points at ``results/<model>/<group>``::

    <datetime>_config.yaml
    submissions/<task>_acc_{results,scores}.json
    <datetime>_results.json
    <datetime>_samples_<task>.jsonl
"""

from __future__ import annotations

import inspect
import json
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from aero_realtime.eval.dist import DistInfo, barrier
from aero_realtime.eval.task import Task


@dataclass
class TaskReport:
    task: str
    completed: int = 0
    errors: list[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    metrics: dict[str, Any] = field(default_factory=dict)


class SampleWriter:
    """Append LMMs-Eval sample dicts to a JSONL file."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self._path.open("w", encoding="utf-8")

    def write(self, samples: list[dict[str, Any]]) -> None:
        for sample in samples:
            self._handle.write(json.dumps(sample, default=str, ensure_ascii=False))
            self._handle.write("\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def _aggregate(task: Task, records: list[dict[str, Any]], output_dir: str) -> dict[str, Any]:
    """Run the YAML metric aggregations on the main rank only.

    Aggregation functions may write submission files, so they must not run
    concurrently on every rank.
    """
    args = SimpleNamespace(output_path=output_dir)
    results: dict[str, Any] = {}
    for metric, function in task.aggregations().items():
        if function is None:
            continue
        values = [record[metric] for record in records if metric in record]
        if values:
            if "args" in inspect.signature(function).parameters:
                results[metric] = function(values, args=args)
            else:
                results[metric] = function(values)
    return results


def _gather_records(records: list[dict[str, Any]], dist: DistInfo) -> list[dict[str, Any]]:
    """Collect every rank's metric records on the main rank."""
    if dist.world_size <= 1:
        return records
    import torch.distributed as tdist

    gathered: list[list[dict[str, Any]] | None] = [None] * dist.world_size
    tdist.all_gather_object(gathered, records)
    if not dist.is_main:
        return records
    return [record for part in gathered if part for record in part]


def _write_samples(
    task_name: str,
    samples: list[dict[str, Any]],
    dist: DistInfo,
    output_dir: str,
    datetime_str: str,
) -> None:
    """Write this rank's samples; the main rank concatenates them into one file.

    Each rank stages its lines under a hidden ``.samples`` dir, then the main
    rank concatenates after the barrier and removes the staging dir, so the run
    directory ends up with a single ``<datetime>_samples_<task>.jsonl``.
    """
    if dist.world_size <= 1:
        writer = SampleWriter(Path(output_dir) / f"{datetime_str}_samples_{task_name}.jsonl")
        try:
            writer.write(samples)
        finally:
            writer.close()
        return

    staging = Path(output_dir) / ".samples"
    staging.mkdir(parents=True, exist_ok=True)
    Path(staging, f"{task_name}.rank-{dist.rank}.jsonl").write_text(
        "".join(json.dumps(sample, default=str, ensure_ascii=False) + "\n" for sample in samples),
        encoding="utf-8",
    )
    barrier()
    if dist.is_main:
        target = Path(output_dir) / f"{datetime_str}_samples_{task_name}.jsonl"
        with target.open("w", encoding="utf-8") as handle:
            for rank in range(dist.world_size):
                part = Path(staging, f"{task_name}.rank-{rank}.jsonl")
                if part.exists():
                    handle.write(part.read_text(encoding="utf-8"))
        shutil.rmtree(staging, ignore_errors=True)


def run_task(
    task: Task,
    model,
    dist: DistInfo,
    *,
    task_name: str,
    limit: int | None,
    offset: int,
    batch_size: int | None,
    output_dir: str,
    log_samples: bool,
    prefetch_factor: int = 2,
    num_workers: int = 4,
    datetime_str: str | None = None,
) -> TaskReport:
    started = time.time()
    report = TaskReport(task=task_name)
    unit_ids = list(
        task.items(rank=dist.rank, world_size=dist.world_size, limit=limit, offset=offset)
    )

    records: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    try:
        for unit_id, outputs in task.evaluate(
            model,
            unit_ids,
            batch_size=batch_size,
            prefetch_factor=prefetch_factor,
            num_workers=num_workers,
        ):
            try:
                unit_records = task.process(unit_id, outputs)
            except Exception as exc:  # noqa: BLE001 - recorded, not fatal
                report.errors.append(f"{unit_id}: {type(exc).__name__}: {exc}")
                continue
            records.extend(unit_records)
            report.completed += 1
            if log_samples:
                samples.extend(task.logged_samples(unit_id, unit_records))
    finally:
        task.close()

    if log_samples:
        _write_samples(task_name, samples, dist, output_dir, datetime_str or "samples")

    all_records = records
    if dist.world_size > 1:
        barrier()
        all_records = _gather_records(records, dist)

    if dist.is_main:
        report.metrics = _aggregate(task, all_records, output_dir)
    report.elapsed_seconds = time.time() - started
    return report


def write_results(
    output_dir: str,
    *,
    model_name: str,
    model_args: str,
    tasks: list[dict[str, Any]],
    datetime_str: str,
) -> Path:
    """Write aggregated results in the LMMs-Eval layout.

    Lands at ``<output_dir>/<datetime>_results.json`` with the LMMs-Eval
    ``results`` / ``config`` / ``date`` keys, plus the aero per-task reports
    under ``tasks``.
    """
    from lmms_eval.utils import (
        get_git_branch_name,
        get_git_commit_hash,
        get_lmms_eval_version_string,
    )

    results: dict[str, Any] = {
        "results": {report["task"]: report["metrics"] for report in tasks},
        "config": {
            "model": model_name,
            "model_args": model_args,
            "git_hash": get_git_commit_hash(),
            "git_branch": get_git_branch_name(),
            "lmms_eval_version": get_lmms_eval_version_string(),
        },
        "date": datetime_str,
        "tasks": tasks,
    }
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{datetime_str}_results.json"
    path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return path


__all__ = ["TaskReport", "run_task", "write_results"]
