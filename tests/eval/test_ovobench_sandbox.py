# coding=utf-8
"""Tests for the OVO-Bench sandbox and task wiring.

Documents are synthetic and video chunks are empty placeholder files. Real
upstream OVO process functions are imported and invoked so result shapes are
verified against the actual benchmark utilities; the task adapter is faked to
avoid loading the real dataset.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

from lmms_eval.api.task import ConfigurableMessagesTask
from lmms_eval.tasks.ovobench.utils import (
    is_forward_task,
    ovo_back_real_process_results,
    ovo_forward_process_results,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.response import ModelResponse
from aero_realtime.eval.api.sandbox import SandboxSpec, SandboxState
from aero_realtime.eval.task_sandbox.ovobench import OVOBenchSandbox
from aero_realtime.eval.tasks.ovobench import OVOBenchTask


def _run(coro):
    return asyncio.run(coro)


class _Config:
    generation_kwargs = {"max_new_tokens": 128, "temperature": 0, "do_sample": False}


class _FakeUpstreamTask:
    """Minimal upstream-task surface used by the OVO sandbox.

    ``process_results`` delegates to the real OVO processors; ``_build_user_turn``
    is the real LMMs-Eval chat normalizer.
    """

    def __init__(self, docs: list[dict[str, Any]], data_dir: Path) -> None:
        self.dataset = {"test": docs}
        self.config = _Config()
        self.model_name = "fake-model"
        self.lmms_eval_specific_kwargs = {"data_dir": str(data_dir)}
        self.received: list[tuple[dict[str, Any], list[Any]]] = []
        self._build_user_turn = ConfigurableMessagesTask._build_user_turn

    def process_results(self, doc: dict[str, Any], results: list[Any]) -> dict[str, Any]:
        self.received.append((doc, results))
        if is_forward_task(doc):
            return ovo_forward_process_results(doc, results)
        return ovo_back_real_process_results(doc, results)


def _backward_doc(doc_id: int) -> dict[str, Any]:
    return {
        "id": doc_id,
        "task": "EPM",
        "question": "What happened first?",
        "options": ["A", "B", "C"],
        "gt": 1,
    }


def _forward_doc(doc_id: int, rounds: int) -> dict[str, Any]:
    return {
        "id": doc_id,
        "task": "CRR",
        "question": "Is this enough?",
        "test_info": [{"type": "step", "step": f"s{i}"} for i in range(rounds)],
    }


def _backward_dir(tmp_path: Path, doc_id: int) -> Path:
    (tmp_path / f"{doc_id}.mp4").touch()
    return tmp_path


def _forward_dir(tmp_path: Path, doc_id: int, rounds: int) -> Path:
    for i in range(rounds):
        (tmp_path / f"{doc_id}_{i}.mp4").touch()
    return tmp_path


def _spec(doc_id: int = 0) -> SandboxSpec:
    return SandboxSpec(f"ovo:test:{doc_id}", doc_id, "test")


async def _run_episode(sandbox: OVOBenchSandbox, responses: list[str]) -> list[ModelRequest]:
    await sandbox.prepare()
    requests: list[ModelRequest] = []
    for text in responses:
        request = await sandbox.next_request()
        assert request is not None
        requests.append(request)
        await sandbox.apply_response(ModelResponse(request_id=request.request_id, output=text))
    assert sandbox.done()
    return requests


def test_backward_produces_one_request(tmp_path):
    doc = _backward_doc(0)
    task = _FakeUpstreamTask([doc], _backward_dir(tmp_path, 0))
    sandbox = OVOBenchSandbox(task, _spec(), "fake-model")

    requests = _run(_run_episode(sandbox, ["B"]))

    assert len(requests) == 1
    request = requests[0]
    assert request.capability == "chat"
    assert request.payload.keys() == {"messages"}
    assert request.generation == {"max_new_tokens": 128, "temperature": 0, "do_sample": False}
    assert request.generation is not task.config.generation_kwargs
    messages = request.payload["messages"]
    assert messages[0]["role"] == "user"
    assert messages[0]["content"][0] == {"type": "video", "url": str(tmp_path / "0.mp4")}
    assert messages[0]["content"][-1]["type"] == "text"
    assert sandbox.done()
    assert sandbox.state is SandboxState.FINISHED
    assert sandbox.result().output == "B"


def test_backward_result_shape_matches_upstream_processor(tmp_path):
    doc = _backward_doc(0)
    task = _FakeUpstreamTask([doc], _backward_dir(tmp_path, 0))
    sandbox = OVOBenchSandbox(task, _spec(), "fake-model")

    _run(_run_episode(sandbox, ["B"]))

    assert sandbox.result().output == "B"
    metrics = OVOBenchTask(task, model_name="fake-model").process_sandbox_result(_spec(), sandbox.result())
    assert set(metrics) == {"back_real_acc"}
    record = metrics["back_real_acc"]
    assert record["id"] == 0
    assert record["task"] == "EPM"
    assert record["question"] == "What happened first?"
    assert record["response"] == "B"
    assert record["ground_truth"] == "B"


def test_forward_produces_one_request_per_round_in_order(tmp_path):
    rounds = 3
    doc = _forward_doc(1468, rounds)
    task = _FakeUpstreamTask([doc], _forward_dir(tmp_path, 1468, rounds))
    sandbox = OVOBenchSandbox(task, _spec(), "fake-model")

    requests = _run(_run_episode(sandbox, [f"r{i}" for i in range(rounds)]))

    assert len(requests) == rounds
    for i, request in enumerate(requests):
        content = request.payload["messages"][0]["content"]
        assert content[0] == {"type": "video", "url": str(tmp_path / f"1468_{i}.mp4")}
    assert sandbox.done()
    assert sandbox.result().output == ["r0", "r1", "r2"]


def test_forward_result_shape_matches_upstream_processor(tmp_path):
    rounds = 3
    doc = _forward_doc(1468, rounds)
    task = _FakeUpstreamTask([doc], _forward_dir(tmp_path, 1468, rounds))
    sandbox = OVOBenchSandbox(task, _spec(), "fake-model")

    _run(_run_episode(sandbox, [f"r{i}" for i in range(rounds)]))

    metrics = OVOBenchTask(task, model_name="fake-model").process_sandbox_result(_spec(), sandbox.result())
    assert set(metrics) == {"forward_acc"}
    assert [entry["response"] for entry in metrics["forward_acc"]["test_info"]] == ["r0", "r1", "r2"]


def test_forward_does_not_mutate_task_kwargs(tmp_path):
    rounds = 2
    doc = _forward_doc(1468, rounds)
    task = _FakeUpstreamTask([doc], _forward_dir(tmp_path, 1468, rounds))
    sandbox = OVOBenchSandbox(task, _spec(), "fake-model")

    _run(_run_episode(sandbox, ["r0", "r1"]))

    assert "round_idx" not in task.lmms_eval_specific_kwargs


def test_request_has_no_ovo_specific_fields(tmp_path):
    doc = _backward_doc(0)
    task = _FakeUpstreamTask([doc], _backward_dir(tmp_path, 0))
    sandbox = OVOBenchSandbox(task, _spec(), "fake-model")

    requests = _run(_run_episode(sandbox, ["B"]))

    assert set(requests[0].__dataclass_fields__) == {
        "request_id",
        "sandbox_id",
        "model",
        "payload",
        "generation",
        "session_id",
        "capability",
        "metadata",
    }
    assert requests[0].payload == {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "url": str(tmp_path / "0.mp4")},
                    {"type": "text", "text": requests[0].payload["messages"][0]["content"][-1]["text"]},
                ],
            }
        ]
    }


def test_forward_terminal_round_stops_sandbox(tmp_path):
    doc = _forward_doc(1468, 2)
    task = _FakeUpstreamTask([doc], _forward_dir(tmp_path, 1468, 2))
    sandbox = OVOBenchSandbox(task, _spec(), "fake-model")

    _run(_run_episode(sandbox, ["r0", "r1"]))

    assert sandbox.done()
    assert sandbox.state is SandboxState.FINISHED


def test_error_response_marks_failed(tmp_path):
    doc = _backward_doc(0)
    task = _FakeUpstreamTask([doc], _backward_dir(tmp_path, 0))
    sandbox = OVOBenchSandbox(task, _spec(), "fake-model")

    async def scenario():
        await sandbox.prepare()
        request = await sandbox.next_request()
        await sandbox.apply_response(ModelResponse(request_id=request.request_id, output=None, error="boom"))
        return sandbox

    _run(scenario())
    assert sandbox.done()
    assert sandbox.state is SandboxState.FAILED
    assert sandbox.result().error == "boom"


def test_real_upstream_processors_are_used(tmp_path):
    back_doc = _backward_doc(0)
    forward_doc = _forward_doc(1468, 2)
    back_results = ovo_back_real_process_results(back_doc, ["C"])
    forward_results = ovo_forward_process_results(forward_doc, ["yes", "no"])
    assert set(back_results) == {"back_real_acc"}
    assert set(forward_results) == {"forward_acc"}
    assert [entry["response"] for entry in forward_results["forward_acc"]["test_info"]] == ["yes", "no"]
