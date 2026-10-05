# coding=utf-8
"""Evaluation runtime: evaluate -> process -> aggregate -> persist.

For each task the runtime asks the task for its work units, runs them through
the stream model, converts outputs into metric records, and aggregates with the
YAML metric functions. Each data-parallel rank writes its own record shard, and
the main rank aggregates across all shards after a barrier.
"""

from __future__ import annotations

import json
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


def _jsonable(value: Any) -> Any:
    from dataclasses import asdict, is_dataclass

    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    return value


class SampleWriter:
    """Append one JSONL record per work unit."""

    def __init__(self, output_dir: str | Path, *, task_name: str) -> None:
        self._path = Path(output_dir) / f"{task_name}.samples.jsonl"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self._path.open("a", encoding="utf-8")

    def write(self, unit_id: int, outputs: Any) -> None:
        record = {"unit_id": unit_id, "outputs": _jsonable(outputs)}
        self._handle.write(json.dumps(record, default=str))
        self._handle.write("\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


def _aggregate(task: Task, records: list[dict[str, Any]], output_dir: str) -> dict[str, Any]:
    args = SimpleNamespace(output_path=output_dir)
    results: dict[str, Any] = {}
    for metric, function in task.aggregations().items():
        if function is None:
            continue
        values = [record[metric] for record in records if metric in record]
        if values:
            results[metric] = function(values, args)
    return results


def _read_shard_records(output_dir: str, task_name: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(Path(output_dir).glob(f"{task_name}.shard-*.json")):
        records.extend(json.loads(path.read_text(encoding="utf-8")))
    return records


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
) -> TaskReport:
    started = time.time()
    report = TaskReport(task=task_name)
    unit_ids = list(
        task.items(rank=dist.rank, world_size=dist.world_size, limit=limit, offset=offset)
    )

    writer = SampleWriter(output_dir, task_name=task_name) if log_samples else None
    records: list[dict[str, Any]] = []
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
            if writer is not None:
                writer.write(unit_id, outputs)
    finally:
        if writer is not None:
            writer.close()

    shard_path = Path(output_dir) / f"{task_name}.shard-{dist.rank}.json"
    shard_path.write_text(json.dumps(records, default=str), encoding="utf-8")

    if dist.world_size > 1:
        barrier()
        if dist.is_main:
            records = _read_shard_records(output_dir, task_name)

    report.metrics = _aggregate(task, records, output_dir)
    report.elapsed_seconds = time.time() - started
    return report


def write_aggregate(output_dir: str, payload: dict[str, Any]) -> Path:
    path = Path(output_dir) / "aggregate.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


__all__ = ["TaskReport", "run_task", "write_aggregate"]
