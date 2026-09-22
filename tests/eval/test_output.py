# coding=utf-8
"""Tests for incremental sample and aggregate serialization."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aero_realtime.eval.api.sandbox import SandboxResult, SandboxSpec, SandboxState
from aero_realtime.eval.runtime.output import SampleWriter, write_aggregate


def _spec(doc_id: int = 0) -> SandboxSpec:
    return SandboxSpec(f"ovo:test:{doc_id}", doc_id, "test")


def _result(output: object, state: SandboxState = SandboxState.FINISHED) -> SandboxResult:
    return SandboxResult(output=output, error=None, metadata={"request_id": "r0"}, state=state)


def test_write_appends_one_jsonl_record_per_call(tmp_path):
    writer = SampleWriter(tmp_path, task_name="ovo_realtime", file_name="samples.jsonl")
    writer.write(_spec(0), _result("A"), {"back_real_acc": 1.0})
    writer.write(_spec(1), _result("B", SandboxState.FAILED), None)
    writer.close()

    records = [json.loads(line) for line in (tmp_path / "samples.jsonl").read_text().splitlines()]
    assert len(records) == 2
    assert set(records[0]) == {
        "task",
        "doc_id",
        "sandbox_id",
        "split",
        "state",
        "output",
        "metadata",
        "metrics",
        "error",
        "duration_seconds",
        "timestamp",
    }
    assert records[0]["task"] == "ovo_realtime"
    assert records[0]["doc_id"] == 0
    assert records[0]["state"] == "finished"
    assert records[0]["metrics"] == {"back_real_acc": 1.0}
    assert records[1]["state"] == "failed"
    assert records[1]["metrics"] is None


def test_write_stringifies_non_serializable_values(tmp_path):
    writer = SampleWriter(tmp_path, task_name="t", file_name="samples.jsonl")
    writer.write(_spec(), _result(object()), {"metric": {1, 2}})
    writer.close()

    record = json.loads((tmp_path / "samples.jsonl").read_text().splitlines()[0])
    assert isinstance(record["output"], str)
    assert isinstance(record["metrics"]["metric"], str)


def test_write_aggregate_writes_valid_json(tmp_path):
    path = write_aggregate(tmp_path, {"tasks": [{"task": "t", "metrics": {"acc": 1.0}}]})

    assert path == tmp_path / "aggregate.json"
    assert json.loads(path.read_text())["tasks"][0]["metrics"]["acc"] == 1.0
