# coding=utf-8
"""Pooled model client with replica routing, concurrency bounds, and affinity."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Sequence

from aero_realtime.eval.api.backend import ModelBackend
from aero_realtime.eval.api.client import ModelClient
from aero_realtime.eval.api.request import ModelRequest, PreparedRequest
from aero_realtime.eval.api.response import ModelResponse

SESSION_CLOSE_CAPABILITY = "session_close"
"""Capability that marks a request as ending its session.

A request carrying this capability (and a non-None ``session_id``) closes the
session after the backend responds successfully, releasing any affinity and
active-session slot for that session. The payload is still forwarded to the
backend like any other request.
"""


class NoMatchingReplicaError(RuntimeError):
    """Raised when no open replica advertises the request capability."""


class ReplicaClosedError(RuntimeError):
    """Raised when a client operation requires a replica that has been closed."""


@dataclass(frozen=True)
class BackendReplica:
    """A registered backend endpoint owned by a :class:`PooledModelClient`."""

    replica_id: str
    backend: ModelBackend


@dataclass
class _ReplicaState:
    replica_id: str
    backend: ModelBackend
    semaphore: asyncio.Semaphore
    in_flight: int = 0
    active_sessions: int = 0
    closed: bool = False
    healthy: bool = True


class PooledModelClient(ModelClient):
    """Routes requests across backend replicas.

    Selection is deterministic: only replicas whose backend advertises the
    request capability are considered, closed or unhealthy replicas are skipped,
    and the least-loaded compatible replica wins. Ties are broken by a rotating
    start index for stable round-robin distribution.

    When a request carries a ``session_id`` the client records
    ``session_id -> replica_id`` once the request succeeds and routes later
    requests for that session to the same replica. Affinity is released by
    :meth:`release_session`, by a successful request using the
    ``session_close`` capability, or automatically when a request for the
    session fails.

    Backend exceptions are caught and returned as a :class:`ModelResponse` with
    ``error`` set, preserving ``request_id`` and ``session_id``; they are never
    propagated as benchmark answers. The only raised errors are
    :class:`NoMatchingReplicaError` when no replica matches the capability and
    :class:`ReplicaClosedError` when the client is already closed.
    """

    def __init__(self, replicas: Sequence[BackendReplica]) -> None:
        self._replicas: list[_ReplicaState] = []
        self._by_id: dict[str, _ReplicaState] = {}
        self._affinity: dict[str, str] = {}
        self._rotation = 0
        self._closed = False
        for replica in replicas:
            if replica.replica_id in self._by_id:
                raise ValueError(f"duplicate replica_id: {replica.replica_id!r}")
            state = _ReplicaState(
                replica_id=replica.replica_id,
                backend=replica.backend,
                semaphore=asyncio.Semaphore(max(1, replica.backend.capacity.max_concurrency)),
            )
            self._replicas.append(state)
            self._by_id[replica.replica_id] = state

    @property
    def replicas(self) -> tuple[BackendReplica, ...]:
        return tuple(BackendReplica(s.replica_id, s.backend) for s in self._replicas)

    @property
    def session_affinity(self) -> dict[str, str]:
        return dict(self._affinity)

    async def prepare_request(self, request: ModelRequest) -> PreparedRequest:
        if self._closed:
            raise ReplicaClosedError("PooledModelClient is closed")
        state, _ = self._select(request, request.session_id)
        prepared = await state.backend.prepare_request(request)
        return PreparedRequest(request=prepared, replica_id=state.replica_id)

    async def execute(self, request: ModelRequest | PreparedRequest) -> ModelResponse:
        if self._closed:
            raise ReplicaClosedError("PooledModelClient is closed")

        prepared = request if isinstance(request, PreparedRequest) else None
        request = prepared.request if prepared is not None else request

        session_id = request.session_id
        close_request = (
            request.capability == SESSION_CLOSE_CAPABILITY and session_id is not None
        )

        if prepared is None:
            state, is_new_session = self._select(request, session_id)
        else:
            state = self._by_id[prepared.replica_id]
            if state.closed or not state.healthy:
                raise ReplicaClosedError(f"replica {state.replica_id!r} is unavailable")
            is_new_session = session_id is not None and session_id not in self._affinity
        await state.semaphore.acquire()
        state.in_flight += 1
        if is_new_session:
            state.active_sessions += 1

        try:
            response = await state.backend.execute(request)
        except Exception as exc:  # noqa: BLE001 - surfaced as a structured error
            self._release_session(session_id, state, is_new_session)
            return ModelResponse(
                request_id=request.request_id,
                output=None,
                session_id=session_id,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            state.in_flight -= 1
            state.semaphore.release()

        if response.error:
            self._release_session(session_id, state, is_new_session)
            return response

        if session_id is not None:
            if close_request:
                self._release_session(session_id, state, is_new_session)
            elif is_new_session:
                self._affinity[session_id] = state.replica_id

        return response

    def release_session(self, session_id: str) -> None:
        state = self._by_id.get(self._affinity.get(session_id, ""))
        self._release_session(session_id, state)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for state in self._replicas:
            state.closed = True
        await asyncio.gather(*(s.backend.close() for s in self._replicas))
        self._affinity.clear()
        for state in self._replicas:
            state.active_sessions = 0

    def _select(self, request: ModelRequest, session_id: str | None) -> tuple[_ReplicaState, bool]:
        if session_id is not None and session_id in self._affinity:
            replica_id = self._affinity[session_id]
            state = self._by_id[replica_id]
            if state.closed or not state.healthy:
                raise ReplicaClosedError(
                    f"replica {replica_id!r} for session {session_id!r} is unavailable"
                )
            return state, False

        candidates = [
            state
            for state in self._replicas
            if not state.closed
            and state.healthy
            and request.capability in state.backend.capabilities
        ]
        if not candidates:
            raise NoMatchingReplicaError(
                f"no replica supports capability {request.capability!r}"
            )

        if session_id is not None:
            candidates = [
                state
                for state in candidates
                if self._session_slot_available(state)
            ]
            if not candidates:
                raise NoMatchingReplicaError(
                    f"no replica has an active-session slot for capability "
                    f"{request.capability!r}"
                )

        start = self._rotation % len(candidates)
        self._rotation += 1
        rotated = candidates[start:] + candidates[:start]
        chosen = min(rotated, key=lambda state: state.in_flight)
        is_new_session = session_id is not None and session_id not in self._affinity
        return chosen, is_new_session

    def _session_slot_available(self, state: _ReplicaState) -> bool:
        limit = state.backend.capacity.max_active_sessions
        return limit is None or state.active_sessions < limit

    def _release_session(
        self,
        session_id: str | None,
        state: _ReplicaState | None,
        acquired_slot: bool = False,
    ) -> None:
        if session_id is None or state is None:
            return
        had_affinity = self._affinity.pop(session_id, None) is not None
        if (had_affinity or acquired_slot) and state.active_sessions > 0:
            state.active_sessions -= 1
