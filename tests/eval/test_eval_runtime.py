# coding=utf-8
"""Tests for the sandbox scheduler and evaluator using fake sandboxes."""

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

from aero_realtime.eval.api.client import ModelClient
from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.response import ModelResponse
from aero_realtime.eval.api.sandbox import (
    BaseSandbox,
    SandboxResult,
    SandboxSpec,
    SandboxState,
)
from aero_realtime.eval.runtime.evaluator import Evaluator
from aero_realtime.eval.runtime.scheduler import RuntimeConfig, SandboxScheduler


def _run(coro):
    return asyncio.run(coro)


class _FakeClient(ModelClient):
    def __init__(self, *, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls: list[str] = []
        self.max_active = 0
        self.active = 0
        self.closed = False

    async def execute(self, request: ModelRequest) -> ModelResponse:
        self.calls.append(request.request_id)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
        finally:
            self.active -= 1
        return ModelResponse(request_id=request.request_id, output=f"out:{request.request_id}")

    async def close(self) -> None:
        self.closed = True


class _FakeTask:
    def __init__(self, sandboxes: dict[str, BaseSandbox]) -> None:
        self._sandboxes = sandboxes
        self.created: list[str] = []
        self.processed: list[str] = []
        self.prepared_count = 0
        self.max_live = 0
        self._live = 0

    def create_sandbox_inner(self, spec: SandboxSpec) -> BaseSandbox:
        return self._sandboxes[spec.sandbox_id]

    async def create_sandbox(self, spec: SandboxSpec) -> BaseSandbox:
        self.created.append(spec.sandbox_id)
        sandbox = self.create_sandbox_inner(spec)
        self._live += 1
        self.max_live = max(self.max_live, self._live)
        sandbox.on_close = self._on_closed
        return sandbox

    def _on_closed(self) -> None:
        self._live -= 1

    def process_sandbox_result(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        self.processed.append(spec.sandbox_id)
        return {"ok": True}


class _ScriptedSandbox(BaseSandbox):
    """Emits requests from a script; tracks per-sandbox concurrency."""

    def __init__(self, spec: SandboxSpec, steps: list[Any]) -> None:
        super().__init__(spec)
        self._steps = list(steps)
        self._index = 0
        self._outputs: list[Any] = []
        self.in_flight = 0
        self.max_in_flight = 0
        self.closed = False
        self.prepared = False
        self.on_close: Any = None

    async def _prepare(self) -> None:
        self.prepared = True

    async def _next_request(self) -> ModelRequest | None:
        if self._index >= len(self._steps):
            return None
        step = self._steps[self._index]
        self._index += 1
        if step is None:
            return None
        return ModelRequest(
            request_id=f"{self.sandbox_id}:r{self._index}",
            sandbox_id=self.sandbox_id,
            model="m",
            payload=None,
            generation={},
        )

    async def _apply_response(self, response: ModelResponse) -> None:
        self._outputs.append(response.output)
        if self._index >= len(self._steps):
            self._state = SandboxState.FINISHED

    def _result(self) -> SandboxResult:
        return SandboxResult(output=list(self._outputs))

    async def _close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.on_close is not None:
            self.on_close()


def _specs(*ids: str):
    return [SandboxSpec(i, n, "test") for n, i in enumerate(ids)]


def _task(sandboxes: list[BaseSandbox]) -> _FakeTask:
    return _FakeTask({s.sandbox_id: s for s in sandboxes})


def test_single_request_sandbox_completes_and_delivered():
    spec = _specs("s0")[0]
    sandbox = _ScriptedSandbox(spec, ["a"])
    task = _task([sandbox])
    client = _FakeClient()
    records: list[tuple[str, SandboxResult]] = []

    async def scenario():
        scheduler = SandboxScheduler(task, client, on_sample=lambda s, r: records.append((s.sandbox_id, r)))
        return await scheduler.run(_specs("s0"))

    outcome = _run(scenario())
    assert outcome.completed == 1
    assert outcome.failed == 0
    assert len(records) == 1
    assert records[0][0] == "s0"
    assert records[0][1].output == ["out:s0:r1"]
    assert sandbox.closed
    assert client.closed


def test_multiple_cycles_complete_in_order():
    spec = _specs("s0")[0]
    sandbox = _ScriptedSandbox(spec, ["a", "b", "c"])
    task = _task([sandbox])
    client = _FakeClient()

    async def scenario():
        scheduler = SandboxScheduler(task, client)
        return await scheduler.run(_specs("s0"))

    outcome = _run(scenario())
    assert outcome.completed == 1
    assert sandbox._outputs == ["out:s0:r1", "out:s0:r2", "out:s0:r3"]
    assert client.calls == ["s0:r1", "s0:r2", "s0:r3"]
    assert client.max_active == 1


def test_one_in_flight_request_per_sandbox():
    spec = _specs("s0")[0]
    sandbox = _ScriptedSandbox(spec, ["a", "b", "c"])
    task = _task([sandbox])
    client = _FakeClient(delay=0.01)

    async def scenario():
        scheduler = SandboxScheduler(task, client)
        return await scheduler.run(_specs("s0"))

    _run(scenario())
    assert client.max_active == 1
    assert client.calls == ["s0:r1", "s0:r2", "s0:r3"]


def test_prefetch_bounds_respected():
    specs = _specs(*[f"s{i}" for i in range(10)])
    sandboxes = [_ScriptedSandbox(s, ["a"]) for s in specs]
    task = _task(sandboxes)
    client = _FakeClient(delay=0.01)

    async def scenario():
        scheduler = SandboxScheduler(
            task,
            client,
            RuntimeConfig(prepare_workers=2, max_prepared_sandboxes=3),
        )
        return await scheduler.run(specs)

    outcome = _run(scenario())
    assert outcome.completed == 10
    assert task.max_live <= 3
    assert len(task.created) <= 10


def test_not_ready_sandbox_progresses_without_busy_spin():
    spec = _specs("s0")[0]
    sandbox = _ScriptedSandbox(spec, [None, "a"])
    task = _task([sandbox])
    client = _FakeClient()

    async def scenario():
        scheduler = SandboxScheduler(task, client)
        return await scheduler.run(_specs("s0"))

    outcome = _run(scenario())
    assert outcome.completed == 1
    assert sandbox._outputs == ["out:s0:r2"]
    assert client.calls == ["s0:r2"]


class _FailingPrepareSandbox(_ScriptedSandbox):
    async def _prepare(self) -> None:
        raise RuntimeError("prepare boom")


class _FailingNextSandbox(_ScriptedSandbox):
    async def _next_request(self) -> ModelRequest | None:
        raise RuntimeError("next boom")


def test_failure_isolation_without_fail_fast():
    specs = _specs("bad", "good", "bad2")
    sandboxes = [
        _FailingPrepareSandbox(specs[0], ["a"]),
        _ScriptedSandbox(specs[1], ["a"]),
        _FailingNextSandbox(specs[2], ["a"]),
    ]
    task = _task(sandboxes)
    client = _FakeClient()
    records: list[tuple[str, SandboxResult]] = []

    async def scenario():
        scheduler = SandboxScheduler(
            task,
            client,
            RuntimeConfig(fail_fast=False),
            on_sample=lambda s, r: records.append((s.sandbox_id, r)),
        )
        return await scheduler.run(specs)

    outcome = _run(scenario())
    assert outcome.completed == 1
    assert outcome.failed == 2
    states = {sid: r.state for sid, r in records}
    assert states["bad"] is SandboxState.FAILED
    assert states["bad2"] is SandboxState.FAILED
    assert states["good"] is SandboxState.FINISHED
    assert all(s.closed for s in sandboxes)
    assert client.closed


def test_fail_fast_stops_after_first_failure():
    specs = _specs(*[f"s{i}" for i in range(6)])
    sandboxes = [
        _FailingPrepareSandbox(specs[0], ["a"]),
        *[_ScriptedSandbox(s, ["a"]) for s in specs[1:]],
    ]
    task = _task(sandboxes)
    client = _FakeClient()

    async def scenario():
        scheduler = SandboxScheduler(
            task,
            client,
            RuntimeConfig(fail_fast=True, prepare_workers=1),
        )
        return await scheduler.run(specs)

    outcome = _run(scenario())
    assert outcome.failed == 1
    assert outcome.completed == 0
    assert len(task.created) == 1
    created = [s for s in sandboxes if s.sandbox_id in set(task.created)]
    assert all(s.closed for s in created)
    assert client.closed


def test_cleanup_on_cancellation():
    specs = _specs(*[f"s{i}" for i in range(3)])
    sandboxes = [_ScriptedSandbox(s, ["a", "b", "c"]) for s in specs]
    task = _task(sandboxes)
    client = _FakeClient(delay=0.05)

    async def scenario():
        scheduler = SandboxScheduler(task, client, RuntimeConfig(max_prepared_sandboxes=2))
        run_task = asyncio.create_task(scheduler.run(specs))
        await asyncio.sleep(0.02)
        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run_task

    _run(scenario())
    assert client.closed
    assert all(s.closed for s in sandboxes if s.prepared)


def test_evaluator_processes_only_successes():
    specs = _specs("good", "bad")
    good = _ScriptedSandbox(specs[0], ["a"])
    bad = _FailingPrepareSandbox(specs[1], ["a"])
    task = _task([good, bad])
    client = _FakeClient()
    records: list[tuple[str, SandboxResult]] = []

    async def scenario():
        evaluator = Evaluator(
            task,
            client,
            on_sample=lambda s, r: records.append((s.sandbox_id, r)),
        )
        return await evaluator.run(specs)

    summary = _run(scenario())
    assert summary.completed == 1
    assert summary.failed == 1
    assert task.processed == ["good"]
    assert {sid for sid, _ in records} == {"good", "bad"}
    assert client.closed
