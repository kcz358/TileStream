# coding=utf-8
"""Tests for the pooled model client using fake backends."""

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

from aero_realtime.eval.api.backend import BackendCapacity, ModelBackend
from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.response import ModelResponse
from aero_realtime.eval.clients.pooled import (
    SESSION_CLOSE_CAPABILITY,
    BackendReplica,
    NoMatchingReplicaError,
    PooledModelClient,
    ReplicaClosedError,
)


def _run(coro):
    return asyncio.run(coro)


def _request(
    request_id: str = "r0",
    *,
    capability: str = "chat",
    session_id: str | None = None,
) -> ModelRequest:
    return ModelRequest(
        request_id=request_id,
        sandbox_id="s0",
        model="m",
        payload={"messages": []},
        generation={},
        session_id=session_id,
        capability=capability,
    )


class _FakeBackend(ModelBackend):
    def __init__(
        self,
        *,
        capabilities: frozenset[str] = frozenset({"chat"}),
        max_concurrency: int = 1,
        max_active_sessions: int | None = None,
        gate: asyncio.Event | None = None,
        fail: bool = False,
        error_response: bool = False,
    ) -> None:
        self._capabilities = capabilities
        self._capacity = BackendCapacity(max_concurrency, max_active_sessions)
        self._gate = gate
        self._fail = fail
        self._error_response = error_response
        self.calls: list[str] = []
        self.active = 0
        self.max_active = 0
        self.closed = False

    @property
    def capabilities(self) -> frozenset[str]:
        return self._capabilities

    @property
    def capacity(self) -> BackendCapacity:
        return self._capacity

    async def execute(self, request: ModelRequest) -> ModelResponse:
        self.calls.append(request.request_id)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self._gate is not None:
                await self._gate.wait()
            if self._fail:
                raise RuntimeError("backend exploded")
        finally:
            self.active -= 1
        if self._error_response:
            return ModelResponse(request_id=request.request_id, output=None, error="bad")
        return ModelResponse(request_id=request.request_id, output=request.request_id)

    async def close(self) -> None:
        self.closed = True


def test_capability_matching_rejects_unsupported():
    client = PooledModelClient([BackendReplica("a", _FakeBackend())])
    with pytest.raises(NoMatchingReplicaError):
        _run(client.execute(_request(capability="vision")))
    assert client.replicas[0].backend.calls == []


def test_concurrency_limit_serializes_requests():
    gate = asyncio.Event()
    backend = _FakeBackend(max_concurrency=1, gate=gate)
    client = PooledModelClient([BackendReplica("a", backend)])

    async def scenario():
        first = asyncio.create_task(client.execute(_request("r0")))
        await asyncio.sleep(0.01)
        second = asyncio.create_task(client.execute(_request("r1")))
        await asyncio.sleep(0.01)
        assert backend.max_active == 1
        gate.set()
        return await asyncio.gather(first, second)

    responses = _run(scenario())
    assert [r.output for r in responses] == ["r0", "r1"]
    assert backend.max_active == 1


def test_least_loaded_spreads_across_replicas():
    gate = asyncio.Event()
    a = _FakeBackend(max_concurrency=5, gate=gate)
    b = _FakeBackend(max_concurrency=5, gate=gate)
    client = PooledModelClient([BackendReplica("a", a), BackendReplica("b", b)])

    async def scenario():
        tasks = [asyncio.create_task(client.execute(_request(f"r{i}"))) for i in range(4)]
        await asyncio.sleep(0.01)
        gate.set()
        return await asyncio.gather(*tasks)

    _run(scenario())
    assert len(a.calls) == 2
    assert len(b.calls) == 2


def test_session_affinity_is_sticky():
    a = _FakeBackend(max_concurrency=5)
    b = _FakeBackend(max_concurrency=5)
    client = PooledModelClient([BackendReplica("a", a), BackendReplica("b", b)])

    async def scenario():
        for i in range(4):
            await client.execute(_request(f"r{i}", session_id="sess"))
        return client.session_affinity

    affinity = _run(scenario())
    assert len(affinity) == 1
    owner = affinity["sess"]
    assert owner in {"a", "b"}
    assert len(a.calls) + len(b.calls) == 4
    assert len(a.calls) == 4 or len(b.calls) == 4


def test_close_capability_releases_affinity():
    backend = _FakeBackend(max_concurrency=5)
    client = PooledModelClient([BackendReplica("a", backend)])

    async def scenario():
        await client.execute(_request("r0", session_id="sess"))
        assert client.session_affinity == {"sess": "a"}
        await client.execute(
            _request("r1", session_id="sess", capability=SESSION_CLOSE_CAPABILITY)
        )
        return client.session_affinity

    assert _run(scenario()) == {}


def test_max_active_sessions_limits_new_sessions():
    a = _FakeBackend(max_concurrency=5, max_active_sessions=1)
    client = PooledModelClient([BackendReplica("a", a)])

    async def scenario():
        await client.execute(_request("r0", session_id="s1"))
        with pytest.raises(NoMatchingReplicaError):
            await client.execute(_request("r1", session_id="s2"))
        client.release_session("s1")
        await client.execute(_request("r2", session_id="s3"))

    _run(scenario())


def test_release_session_decrements_and_frees_slot():
    a = _FakeBackend(max_concurrency=5, max_active_sessions=1)
    client = PooledModelClient([BackendReplica("a", a)])

    async def scenario():
        await client.execute(_request("r0", session_id="s1"))
        client.release_session("s1")
        assert client.session_affinity == {}
        await client.execute(_request("r1", session_id="s2"))

    _run(scenario())
    assert a.max_active == 1


def test_backend_exception_cleanup_allows_reuse():
    failing = _FakeBackend(max_concurrency=1, fail=True)
    client = PooledModelClient([BackendReplica("a", failing)])

    async def scenario():
        response = await client.execute(_request("r0", session_id="sess"))
        assert response.error is not None
        assert response.request_id == "r0"
        assert response.session_id == "sess"
        assert client.session_affinity == {}

    _run(scenario())
    assert failing.active == 0


def test_error_response_releases_affinity():
    backend = _FakeBackend(max_concurrency=1, error_response=True)
    client = PooledModelClient([BackendReplica("a", backend)])

    async def scenario():
        response = await client.execute(_request("r0", session_id="sess"))
        assert response.error == "bad"
        assert client.session_affinity == {}

    _run(scenario())


def test_close_closes_backends_and_rejects_after_close():
    a = _FakeBackend()
    b = _FakeBackend()
    client = PooledModelClient([BackendReplica("a", a), BackendReplica("b", b)])

    async def scenario():
        await client.execute(_request("r0", session_id="sess"))
        await client.close()
        await client.close()
        assert a.closed and b.closed
        assert client.session_affinity == {}
        with pytest.raises(ReplicaClosedError):
            await client.execute(_request("r1"))

    _run(scenario())


def test_duplicate_replica_ids_rejected():
    with pytest.raises(ValueError):
        PooledModelClient([BackendReplica("a", _FakeBackend()), BackendReplica("a", _FakeBackend())])
