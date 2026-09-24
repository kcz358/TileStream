# coding=utf-8
"""Bounded sandbox scheduler decoupling preparation from inference.

The scheduler runs two independent pools over bounded queues::

    spec producer -> prepare workers -> prepared sandbox pool
                  -> ready request queue -> dispatch workers
                  -> apply response -> requeue sandbox or emit result

``prepare_workers`` bounds how many sandboxes are constructed and prepared at
once, ``max_prepared_sandboxes`` bounds how many prepared sandboxes exist
concurrently, ``max_ready_requests`` bounds requests waiting for dispatch, and
``max_in_flight_requests`` bounds concurrent model executions. Inference
concurrency is therefore independent of the preparation pool: the scheduler
does not require ``prepare_workers >= max_in_flight_requests`` to saturate the
model.

A sandbox never has more than one request in flight. A dispatch worker applies
the response before an unfinished sandbox is returned to the back of the
preparation queue, preserving per-sandbox request order and session affinity.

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

_PrepareItem: TypeAlias = tuple[SandboxSpec, Sandbox | None]
_ReadyItem: TypeAlias = tuple[SandboxSpec, Sandbox, ModelRequest]


@dataclass
class RuntimeConfig:
    prepare_workers: int = 4
    max_prepared_sandboxes: int = 16
    max_ready_requests: int = 16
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
        self._prepare_workers = max(1, self._config.prepare_workers)
        self._dispatch_workers = max(1, self._config.max_in_flight_requests)
        self._prepared_slots = asyncio.Semaphore(max(1, self._config.max_prepared_sandboxes))
        self._in_flight = asyncio.Semaphore(max(1, self._config.max_in_flight_requests))
        self._prepare_queue: asyncio.Queue[_PrepareItem] = asyncio.Queue()
        self._ready_queue: asyncio.Queue[_ReadyItem] = asyncio.Queue(
            maxsize=max(1, self._config.max_ready_requests)
        )
        self._sandboxes: list[Sandbox] = []
        self._closed_sandboxes: set[int] = set()
        self._stop = asyncio.Event()
        self._drained = asyncio.Event()
        self._producer_done = False
        self._outstanding = 0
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
        tasks = [asyncio.create_task(self._produce(specs))]
        tasks += [asyncio.create_task(self._prepare_worker(outcome)) for _ in range(self._prepare_workers)]
        tasks += [asyncio.create_task(self._dispatch_worker(outcome)) for _ in range(self._dispatch_workers)]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _produce(self, specs: SandboxSpecSource) -> None:
        try:
            for spec in specs:
                if self._stop.is_set():
                    return
                await self._prepared_slots.acquire()
                if self._stop.is_set():
                    self._prepared_slots.release()
                    return
                self._outstanding += 1
                await self._prepare_queue.put((spec, None))
        finally:
            self._producer_done = True
            self._check_drained()

    async def _prepare_worker(self, outcome: RunOutcome) -> None:
        while not self._drained.is_set():
            item = await self._queue_get(self._prepare_queue)
            if item is None:
                continue
            spec, sandbox = item
            await self._prepare_one(spec, sandbox, outcome)

    async def _prepare_one(
        self,
        spec: SandboxSpec,
        sandbox: Sandbox | None,
        outcome: RunOutcome,
    ) -> None:
        if sandbox is None:
            if self._stop.is_set():
                self._release_slot()
                return
            try:
                sandbox = await self._task.create_sandbox(spec)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                await self._record_failure(spec, f"{type(exc).__name__}: {exc}", outcome)
                self._release_slot()
                return
            self._sandboxes.append(sandbox)
            try:
                await sandbox.prepare()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                await self._record_failure(spec, f"{type(exc).__name__}: {exc}", outcome)
                await self._close_sandbox(sandbox)
                self._release_slot()
                return

        if sandbox.done():
            await self._finish_sandbox(spec, sandbox, outcome)
            return

        try:
            request = await self._produce_request(sandbox)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await self._record_failure(spec, f"{type(exc).__name__}: {exc}", outcome)
            await self._close_sandbox(sandbox)
            self._release_slot()
            return

        if request is None:
            await self._finish_sandbox(spec, sandbox, outcome)
            return

        await self._ready_queue.put((spec, sandbox, request))

    async def _dispatch_worker(self, outcome: RunOutcome) -> None:
        while not self._drained.is_set():
            item = await self._queue_get(self._ready_queue)
            if item is None:
                continue
            spec, sandbox, request = item
            await self._dispatch_one(spec, sandbox, request, outcome)

    async def _dispatch_one(
        self,
        spec: SandboxSpec,
        sandbox: Sandbox,
        request: ModelRequest,
        outcome: RunOutcome,
    ) -> None:
        try:
            async with self._in_flight:
                response = await self._client.execute(request)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await self._record_failure(spec, f"{type(exc).__name__}: {exc}", outcome)
            await self._close_sandbox(sandbox)
            self._release_slot()
            return

        try:
            await sandbox.apply_response(response)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await self._record_failure(spec, f"{type(exc).__name__}: {exc}", outcome)
            await self._close_sandbox(sandbox)
            self._release_slot()
            return

        if sandbox.done():
            await self._finish_sandbox(spec, sandbox, outcome)
            return
        await self._prepare_queue.put((spec, sandbox))

    async def _finish_sandbox(
        self,
        spec: SandboxSpec,
        sandbox: Sandbox,
        outcome: RunOutcome,
    ) -> None:
        try:
            result = sandbox.result()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await self._record_failure(spec, f"{type(exc).__name__}: {exc}", outcome)
            await self._close_sandbox(sandbox)
            self._release_slot()
            return

        if result.state is SandboxState.FAILED:
            await self._record_failure(spec, result.error or "sandbox failed", outcome)
        else:
            await self._emit(spec, result)
            outcome.completed += 1
        await self._close_sandbox(sandbox)
        self._release_slot()

    async def _produce_request(self, sandbox: Sandbox) -> ModelRequest | None:
        while not sandbox.done():
            request = await self._next_request(sandbox)
            if request is not None:
                return request
        return None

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

    async def _queue_get(self, queue: asyncio.Queue) -> object | None:
        getter = asyncio.ensure_future(queue.get())
        drained = asyncio.ensure_future(self._drained.wait())
        try:
            done, _ = await asyncio.wait({getter, drained}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not getter.done():
                getter.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await getter
            drained.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await drained
        if getter in done:
            return getter.result()
        return None

    def _check_drained(self) -> None:
        if self._drained.is_set():
            return
        if self._producer_done and self._outstanding == 0:
            self._drained.set()

    def _release_slot(self) -> None:
        self._outstanding -= 1
        self._prepared_slots.release()
        self._check_drained()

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
        if self._config.fail_fast:
            self._stop.set()

    async def _emit(self, spec: SandboxSpec, result: SandboxResult) -> None:
        if self._on_sample is None:
            return
        maybe = self._on_sample(spec, result)
        if maybe is not None:
            await maybe

    async def _close_sandbox(self, sandbox: Sandbox) -> None:
        key = id(sandbox)
        if key in self._closed_sandboxes:
            return
        self._closed_sandboxes.add(key)
        with contextlib.suppress(Exception):
            await sandbox.close()

    async def _cleanup(self) -> None:
        if self._closed:
            return
        self._closed = True
        for sandbox in self._sandboxes:
            await self._close_sandbox(sandbox)
        await self._client.close()
