# coding=utf-8
"""Contract tests for the sandbox evaluation API."""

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

from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.response import ModelResponse
from aero_realtime.eval.api.sandbox import (
    BaseSandbox,
    SandboxResult,
    SandboxSpec,
    SandboxState,
)
from aero_realtime.eval.api.task import SandboxTask


def _run(coro):
    return asyncio.run(coro)


def test_model_request_defaults_are_benchmark_neutral():
    request = ModelRequest(
        request_id="r0",
        sandbox_id="s0",
        model="m",
        payload={"messages": []},
        generation={"max_new_tokens": 8},
    )
    assert request.session_id is None
    assert request.capability == "chat"
    assert request.metadata == {}
    assert set(vars(request)) == {
        "request_id",
        "sandbox_id",
        "model",
        "payload",
        "generation",
        "session_id",
        "capability",
        "metadata",
    }


def test_model_response_defaults():
    response = ModelResponse(request_id="r0", output="hi")
    assert response.session_id is None
    assert response.usage == {}
    assert response.metadata == {}
    assert response.error is None


class _ScriptedSandbox(BaseSandbox):
    def __init__(self, spec, script):
        super().__init__(spec)
        self._script = list(script)
        self._index = 0
        self._outputs: list[Any] = []

    async def _prepare(self) -> None:
        return None

    async def _next_request(self):
        if self._index >= len(self._script):
            return None
        value = self._script[self._index]
        self._index += 1
        if value is None:
            return None
        return ModelRequest(
            request_id=f"r{self._index}",
            sandbox_id=self.sandbox_id,
            model="m",
            payload=None,
            generation={},
        )

    async def _apply_response(self, response) -> None:
        self._outputs.append(response.output)
        if self._index >= len(self._script):
            self._state = SandboxState.FINISHED

    def _result(self) -> SandboxResult:
        return SandboxResult(output=self._outputs)


def test_double_next_request_raises():
    sandbox = _ScriptedSandbox(SandboxSpec("s0", 0, "test"), ["a"])
    _run(sandbox.prepare())
    assert _run(sandbox.next_request()) is not None
    with pytest.raises(RuntimeError):
        _run(sandbox.next_request())


def test_apply_response_clears_in_flight():
    sandbox = _ScriptedSandbox(SandboxSpec("s0", 0, "test"), ["a", "b"])
    _run(sandbox.prepare())
    _run(sandbox.next_request())
    _run(sandbox.apply_response(ModelResponse(request_id="r1", output="a")))
    assert _run(sandbox.next_request()) is not None


def test_next_request_after_done_raises():
    sandbox = _ScriptedSandbox(SandboxSpec("s0", 0, "test"), ["a"])
    _run(sandbox.prepare())
    _run(sandbox.next_request())
    _run(sandbox.apply_response(ModelResponse(request_id="r1", output="a")))
    assert sandbox.done()
    with pytest.raises(RuntimeError):
        _run(sandbox.next_request())


def test_none_request_is_not_in_flight_and_repeatable():
    sandbox = _ScriptedSandbox(SandboxSpec("s0", 0, "test"), [None, None, "a"])
    _run(sandbox.prepare())
    assert _run(sandbox.next_request()) is None
    assert _run(sandbox.next_request()) is None
    assert _run(sandbox.next_request()) is not None


def test_result_returns_sandbox_result():
    sandbox = _ScriptedSandbox(SandboxSpec("s0", 0, "test"), ["a"])
    _run(sandbox.prepare())
    _run(sandbox.next_request())
    _run(sandbox.apply_response(ModelResponse(request_id="r1", output="a")))
    result = sandbox.result()
    assert isinstance(result, SandboxResult)
    assert result.output == ["a"]


class _FakeSandboxTask(SandboxTask):
    def __init__(self, doc_ids):
        self._doc_ids = list(doc_ids)

    def _selected_doc_ids(self):
        return iter(self._doc_ids)

    def has_test_docs(self) -> bool:
        return True

    @property
    def config(self):
        return type("C", (), {"task": "fake", "test_split": "test"})()


def test_sandbox_specs_sharding_and_limit():
    task = _FakeSandboxTask(range(10))
    specs = list(task.sandbox_specs(rank=0, world_size=2))
    assert [s.doc_id for s in specs] == [0, 2, 4, 6, 8]
    assert all(s.split == "test" and s.sandbox_id == f"fake:test:{s.doc_id}" for s in specs)

    specs = list(task.sandbox_specs(rank=1, world_size=2))
    assert [s.doc_id for s in specs] == [1, 3, 5, 7, 9]

    specs = list(task.sandbox_specs(limit=3, offset=2))
    assert [s.doc_id for s in specs] == [2, 3, 4]
