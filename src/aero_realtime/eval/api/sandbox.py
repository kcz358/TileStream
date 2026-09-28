# coding=utf-8
"""Sandbox lifecycle contract.

Concrete sandboxes implement the template hooks on :class:`BaseSandbox`; the
public lifecycle methods enforce at most one in-flight request per sandbox and
forbid requests after completion.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from aero_realtime.eval.api.request import ModelRequest, PreparedRequest
from aero_realtime.eval.api.response import ModelResponse
from aero_realtime.eval.api.client import ModelClient


@dataclass(frozen=True)
class SandboxSpec:
    sandbox_id: str
    doc_id: int
    split: str


class SandboxState(Enum):
    CREATED = "created"
    PREPARING = "preparing"
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"


@dataclass
class SandboxResult:
    output: Any
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    state: SandboxState = SandboxState.FINISHED


class Sandbox(ABC):
    @abstractmethod
    async def prepare(self) -> None: ...

    @abstractmethod
    async def next_request(self) -> ModelRequest | None: ...

    async def prepare_request(self, client: ModelClient) -> ModelRequest | PreparedRequest | None:
        request = await self.next_request()
        if request is None and not self.done():
            ready = getattr(self, "wait_ready", None)
            if callable(ready):
                await ready(timeout=60.0)
            else:
                await asyncio.sleep(0.01)
            request = await self.next_request()
        return await client.prepare_request(request) if request is not None else None

    @abstractmethod
    async def apply_response(self, response: ModelResponse) -> None: ...

    @abstractmethod
    def done(self) -> bool: ...

    @abstractmethod
    def result(self) -> SandboxResult: ...

    @abstractmethod
    async def close(self) -> None: ...


class BaseSandbox(Sandbox):
    def __init__(self, spec: SandboxSpec) -> None:
        self.spec = spec
        self.sandbox_id = spec.sandbox_id
        self._state = SandboxState.CREATED
        self._request_in_flight = False

    @property
    def state(self) -> SandboxState:
        return self._state

    async def prepare(self) -> None:
        if self._state is not SandboxState.CREATED:
            raise RuntimeError(f"sandbox {self.sandbox_id} cannot prepare from state {self._state.value}")
        self._state = SandboxState.PREPARING
        try:
            await self._prepare()
        except Exception:
            self._state = SandboxState.FAILED
            raise
        self._state = SandboxState.RUNNING

    async def next_request(self) -> ModelRequest | None:
        if self.done():
            raise RuntimeError(f"sandbox {self.sandbox_id} cannot produce a request after completion")
        if self._request_in_flight:
            raise RuntimeError(f"sandbox {self.sandbox_id} already has an in-flight request")
        request = await self._next_request()
        if request is not None:
            self._request_in_flight = True
        return request

    async def apply_response(self, response: ModelResponse) -> None:
        if not self._request_in_flight:
            raise RuntimeError(f"sandbox {self.sandbox_id} has no in-flight request to apply")
        self._request_in_flight = False
        await self._apply_response(response)

    def done(self) -> bool:
        if self._state in (SandboxState.FINISHED, SandboxState.FAILED):
            return True
        return self._done()

    def result(self) -> SandboxResult:
        result = self._result()
        if result.state is SandboxState.RUNNING and self.done():
            # The scheduler only calls result() after done() is true, so a
            # still-running sandbox has completed its interaction successfully.
            result.state = SandboxState.FINISHED
        return result

    async def close(self) -> None:
        await self._close()

    async def _prepare(self) -> None:
        return None

    async def _next_request(self) -> ModelRequest | None:
        return None

    async def _apply_response(self, response: ModelResponse) -> None:
        return None

    def _done(self) -> bool:
        return False

    def _result(self) -> SandboxResult:
        raise NotImplementedError(f"sandbox {self.sandbox_id} does not implement _result()")

    async def _close(self) -> None:
        return None
