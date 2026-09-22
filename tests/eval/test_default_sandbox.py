# coding=utf-8
"""Tests for the default single-request sandbox compatibility path."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aero_realtime.eval.api.response import ModelResponse
from aero_realtime.eval.api.sandbox import SandboxResult, SandboxSpec, SandboxState
from aero_realtime.eval.api.task import SandboxTask
from aero_realtime.eval.task_sandbox.default import SingleRequestSandbox


def _run(coro):
    return asyncio.run(coro)


class _Config:
    task = "fake"
    test_split = "test"
    generation_kwargs = {"max_new_tokens": 8, "temperature": 0.0}


class _FakeTask:
    """Minimal configurable-messages surface used by SingleRequestSandbox."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self.dataset = {"test": docs}
        self.config = _Config()
        self.model_name = "fake-model"
        self.received: list[tuple[dict[str, Any], list[str]]] = []

    def doc_to_messages(self, doc: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"role": "user", "content": [{"type": "text", "text": doc["question"]}]}]

    def process_results(self, doc: dict[str, Any], results: list[str]) -> dict[str, Any]:
        self.received.append((doc, results))
        return {"acc": float(results[0] == doc["target"])}


class _FakeSingleRequestTask(SandboxTask):
    """SandboxTask wiring that mirrors SingleRequestSandboxTask without LMMs-Eval init."""

    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self._fake = _FakeTask(docs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._fake, name)

    async def create_sandbox(self, spec: SandboxSpec):
        return SingleRequestSandbox(self._fake, spec, self._fake.model_name)

    def process_sandbox_result(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        doc = self._fake.dataset[spec.split][spec.doc_id]
        output = result.output if result.output is not None else ""
        return self._fake.process_results(doc, [output])


def _spec() -> SandboxSpec:
    return SandboxSpec("fake:test:0", 0, "test")


def test_sandbox_produces_one_chat_request():
    task = _FakeTask([{"question": "Q0", "target": "A"}])
    sandbox = SingleRequestSandbox(task, _spec(), "fake-model")

    async def scenario():
        await sandbox.prepare()
        return await sandbox.next_request()

    request = _run(scenario())
    assert request is not None
    assert request.request_id == "fake:test:0:0"
    assert request.sandbox_id == "fake:test:0"
    assert request.model == "fake-model"
    assert request.capability == "chat"
    assert request.session_id is None
    assert request.payload == {"messages": [{"role": "user", "content": [{"type": "text", "text": "Q0"}]}]}
    assert request.generation == {"max_new_tokens": 8, "temperature": 0.0}
    assert request.generation is not task.config.generation_kwargs


def test_generation_kwargs_are_copied():
    task = _FakeTask([{"question": "Q0", "target": "A"}])
    sandbox = SingleRequestSandbox(task, _spec(), "fake-model")

    async def scenario():
        await sandbox.prepare()
        request = await sandbox.next_request()
        task.config.generation_kwargs["temperature"] = 1.0
        return request

    request = _run(scenario())
    assert request.generation["temperature"] == 0.0


def test_response_finishes_sandbox_and_result_carries_text():
    task = _FakeTask([{"question": "Q0", "target": "A"}])
    sandbox = SingleRequestSandbox(task, _spec(), "fake-model")

    async def scenario():
        await sandbox.prepare()
        request = await sandbox.next_request()
        await sandbox.apply_response(ModelResponse(request_id=request.request_id, output="A"))
        return sandbox

    _run(scenario())
    assert sandbox.done()
    assert sandbox.state is SandboxState.FINISHED
    assert sandbox.result().output == "A"
    assert sandbox.result().error is None


def test_error_response_marks_failed():
    task = _FakeTask([{"question": "Q0", "target": "A"}])
    sandbox = SingleRequestSandbox(task, _spec(), "fake-model")

    async def scenario():
        await sandbox.prepare()
        request = await sandbox.next_request()
        await sandbox.apply_response(ModelResponse(request_id=request.request_id, output=None, error="boom"))
        return sandbox

    _run(scenario())
    assert sandbox.done()
    assert sandbox.state is SandboxState.FAILED
    result = sandbox.result()
    assert result.error == "boom"
    assert result.output is None


def test_process_sandbox_result_feeds_text_to_task_process_results():
    task = _FakeSingleRequestTask([{"question": "Q0", "target": "A"}])
    spec = _spec()

    async def scenario():
        sandbox = await task.create_sandbox(spec)
        await sandbox.prepare()
        request = await sandbox.next_request()
        await sandbox.apply_response(ModelResponse(request_id=request.request_id, output="A"))
        return task.process_sandbox_result(spec, sandbox.result())

    metrics = _run(scenario())
    assert metrics == {"acc": 1.0}
    assert task._fake.received == [({"question": "Q0", "target": "A"}, ["A"])]


def test_process_sandbox_result_handles_failed_output():
    task = _FakeSingleRequestTask([{"question": "Q0", "target": "A"}])
    spec = _spec()
    metrics = task.process_sandbox_result(spec, SandboxResult(output=None, error="boom", state=SandboxState.FAILED))
    assert metrics == {"acc": 0.0}
    assert task._fake.received == [({"question": "Q0", "target": "A"}, [""])]


def test_next_request_after_response_raises():
    task = _FakeTask([{"question": "Q0", "target": "A"}])
    sandbox = SingleRequestSandbox(task, _spec(), "fake-model")

    async def scenario():
        await sandbox.prepare()
        request = await sandbox.next_request()
        await sandbox.apply_response(ModelResponse(request_id=request.request_id, output="A"))

    _run(scenario())
    with pytest.raises(RuntimeError):
        _run(sandbox.next_request())
