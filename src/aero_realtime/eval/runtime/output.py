# coding=utf-8
"""Incremental sample and aggregate result serialization.

The runtime keeps output separate from sandboxes and the scheduler: callers hand
finished or failed samples to :class:`SampleWriter`, which appends one JSONL
record per sample and flushes immediately so a run can be inspected after an
interruption. Aggregate JSON serialization is a small standalone helper.

Values that a JSON encoder cannot represent are stringified through
``default=str`` rather than dropping the record.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from aero_realtime.eval.api.sandbox import SandboxResult, SandboxSpec


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    return value


class SampleWriter:
    """Append one JSONL record per finished or failed sandbox."""

    def __init__(self, output_dir: str | Path, *, task_name: str, file_name: str = "samples.jsonl") -> None:
        self._output_dir = Path(output_dir)
        self._task_name = task_name
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._path = self._output_dir / file_name
        self._handle = self._path.open("a", encoding="utf-8")
        self._closed = False

    @property
    def path(self) -> Path:
        return self._path

    def write(
        self,
        spec: SandboxSpec,
        result: SandboxResult,
        metrics: dict[str, Any] | None = None,
        *,
        duration: float | None = None,
    ) -> dict[str, Any]:
        if self._closed:
            raise RuntimeError("SampleWriter is closed")
        record: dict[str, Any] = {
            "task": self._task_name,
            "doc_id": spec.doc_id,
            "sandbox_id": spec.sandbox_id,
            "split": spec.split,
            "state": result.state.value,
            "output": _jsonable(result.output),
            "metadata": _jsonable(result.metadata),
            "metrics": _jsonable(metrics) if metrics is not None else None,
            "error": result.error,
            "duration_seconds": duration,
            "timestamp": time.time(),
        }
        self._handle.write(json.dumps(record, default=str))
        self._handle.write("\n")
        self._handle.flush()
        return record

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._handle.close()

    def __enter__(self) -> SampleWriter:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def write_aggregate(output_dir: str | Path, payload: dict[str, Any], *, file_name: str = "aggregate.json") -> Path:
    """Write the final aggregate JSON and return its path."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / file_name
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


__all__ = ["SampleWriter", "write_aggregate"]
