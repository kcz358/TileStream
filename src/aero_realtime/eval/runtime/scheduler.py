# coding=utf-8
"""Bounded sandbox scheduler driving the generic sandbox lifecycle.

The scheduler owns sandbox construction, preparation, the repeated
``next_request``/``apply_response`` loop, and cleanup. It operates only on the
``Sandbox`` lifecycle and ``ModelClient`` interfaces; it never inspects request
payloads or sandbox subclasses.

A fixed pool of workers consumes specs lazily; ``max_prepared_sandboxes`` bounds
how many sandboxes exist concurrently, ``prepare_workers`` bounds how many are
constructed/prepared at once, and a semaphore bounds total in-flight model
requests. A sandbox never has more than one request in flight: its worker runs
the request/response turn to completion before the next turn.

Readiness is handled by optionally awaiting a ``wait_ready(timeout)`` coroutine
when a sandbox exposes one; otherwise a bounded cooperative sleep/poll avoids
busy-spinning.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import TypeAlias

from aero_realtime.eval.api.client import ModelClient
from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.sandbox import (
    Sandbox,
    SandboxResult,
    SandboxSpec,
    SandboxState,
)
from aero_realtime.eval.api.task import SandboxTask

SandboxSpecSource: TypeAlias = Iterable[SandboxSpec] | Iterator[SandboxSpec]
SampleCallback: TypeAlias = Callable[[SandboxSpec, SandboxResult], Awaitable[None] | None]

_READY_POLL_INTERVAL = 0.01
_READY_TIMEOUT = 60.0


@dataclass
class RuntimeConfig:
    prepare_workers: int = 4
    max_prepared_sandboxes: int = 16
    max_in_flight_requests: int = 16
    fail_fast: bool = False


@dataclass
class RunOutcome:
    completed: int = 0
    failed: int = 0
    errors: list[str] = field(default_factory=list)


class SandboxScheduler:
    def __init__(
        self,
        task: SandboxTask,
        client: ModelClient,
        config: RuntimeConfig | None = None,
        *,
        on_sample: SampleCallback | None = None,
    ) -> None:
        self._task = task
        self._client = client
        self._config = config or RuntimeConfig()
        self._on_sample = on_sample
        self._slots = asyncio.Semaphore(max(1, self._config.max_prepared_sandboxes))
        self._in_flight = asyncio.Semaphore(max(1, self._config.max_in_flight_requests))
        self._sandboxes: list[Sandbox] = []
        self._stop = asyncio.Event()
        self._closed = False

    async def run(self, specs: SandboxSpecSource) -> RunOutcome:
        outcome = RunOutcome()
        try:
            await self._run(specs, outcome)
        finally:
            await self._cleanup()
        return outcome

    async def _run(self, specs: SandboxSpecSource, outcome: RunOutcome) -> None:
        if self._config.max_prepared_sandboxes < 1:
            return
        spec_iter = iter(specs)
        workers = [
            asyncio.create_task(self._worker(spec_iter, outcome))
            for _ in range(max(1, self._config.prepare_workers))
        ]
        try:
            await asyncio.gather(*workers)
        finally:
            for worker in workers:
                worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)

    async def _worker(
        self,
        specs: Iterator[SandboxSpec],
        outcome: RunOutcome,
    ) -> None:
        while not self._stop.is_set():
            try:
                spec = next(specs)
            except StopIteration:
                return
            await self._slots.acquire()
            if self._stop.is_set():
                self._slots.release()
                return
            try:
                await self._execute(spec, outcome)
            finally:
                self._slots.release()
            if self._config.fail_fast and outcome.failed:
                self._stop.set()

    async def _execute(self, spec: SandboxSpec, outcome: RunOutcome) -> None:
        sandbox: Sandbox | None = None
        try:
            try:
                sandbox = await self._task.create_sandbox(spec)
                self._sandboxes.append(sandbox)
                await sandbox.prepare()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                await self._record_failure(spec, f"{type(exc).__name__}: {exc}", outcome)
                return

            while not sandbox.done():
                request = await self._next_request(sandbox)
                if request is None:
                    continue
                async with self._in_flight:
                    response = await self._client.execute(request)
                await sandbox.apply_response(response)

            result = sandbox.result()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await self._record_failure(spec, f"{type(exc).__name__}: {exc}", outcome)
            return
        finally:
            if sandbox is not None:
                with contextlib.suppress(Exception):
                    await sandbox.close()

        if result.state is SandboxState.FAILED:
            await self._record_failure(spec, result.error or "sandbox failed", outcome)
        else:
            await self._emit(spec, result)
            outcome.completed += 1

    async def _next_request(self, sandbox: Sandbox) -> ModelRequest | None:
        request = await sandbox.next_request()
        if request is not None:
            return request
        ready = getattr(sandbox, "wait_ready", None)
        if callable(ready):
            await ready(timeout=_READY_TIMEOUT)
            return await sandbox.next_request()
        await asyncio.sleep(_READY_POLL_INTERVAL)
        return await sandbox.next_request()

    async def _record_failure(
        self,
        spec: SandboxSpec,
        message: str,
        outcome: RunOutcome,
    ) -> None:
        result = SandboxResult(output=None, error=message, state=SandboxState.FAILED)
        await self._emit(spec, result)
        outcome.failed += 1
        outcome.errors.append(f"{spec.sandbox_id}: {message}")

    async def _emit(self, spec: SandboxSpec, result: SandboxResult) -> None:
        if self._on_sample is None:
            return
        maybe = self._on_sample(spec, result)
        if maybe is not None:
            await maybe

    async def _cleanup(self) -> None:
        if self._closed:
            return
        self._closed = True
        for sandbox in self._sandboxes:
            with contextlib.suppress(Exception):
                await sandbox.close()
        await self._client.close()
