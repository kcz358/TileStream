# coding=utf-8
"""Post-sandbox result processing.

After the tested-model scheduler finishes and every raw sample has been logged,
a task may optionally run a semantic judge over the completed predictions.
:class:`ProcessedSample` keeps a sandbox's spec, raw result, and the
deterministic ``process_sandbox_result`` record together. A
:class:`ResultProcessor` consumes those samples and returns the final metric
records that aggregation uses.

Judge client lifecycle
----------------------

``load_result_processor`` builds the judge client through the supplied
``judge_client_factory`` and hands ownership to the caller. Closure is the
caller's job: the returned processor exposes :meth:`ResultProcessor.aclose`,
which closes the judge client attached by ``load_result_processor``.
``aclose`` is idempotent, so a caller can close the judge client exactly once
even when processing raises. If setup fails after the client was built, the
function closes the client itself before re-raising, so no client leaks.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from aero_realtime.eval.api.client import ModelClient
from aero_realtime.eval.api.sandbox import SandboxResult, SandboxSpec


@dataclass
class ProcessedSample:
    """A finished sandbox's spec, raw result, and deterministic metric record."""

    spec: SandboxSpec
    raw: SandboxResult
    metrics: dict[str, Any] = field(default_factory=dict)


class ResultProcessor(ABC):
    """Optional post-interaction phase producing final metric records.

    ``judge_client`` is the separate judge backend client attached by
    ``load_result_processor`` (or set by the factory itself). It is never used
    for tested-model interaction. Judge results must not become sandbox
    responses.
    """

    def __init__(self, judge_client: ModelClient | None = None) -> None:
        self.judge_client = judge_client

    @abstractmethod
    async def process(self, samples: list[ProcessedSample]) -> list[dict[str, Any]]:
        """Return the final metric records consumed by aggregation."""

    async def aclose(self) -> None:
        """Close the attached judge client exactly once."""
        client = self.judge_client
        self.judge_client = None
        if client is not None:
            await client.close()


def load_result_processor(
    config: Mapping[str, Any] | None,
    *,
    judge_client_factory: Callable[[Mapping[str, Any]], ModelClient],
) -> ResultProcessor | None:
    """Build the optional result processor described by ``config``.

    Returns ``None`` when ``config`` is falsy. ``config["factory"]`` is a dotted
    ``package.module.attribute`` path imported lazily. When ``config["backend"]``
    is set, the judge client is built with
    ``judge_client_factory(config["backend"])`` and passed as
    ``judge_client=...``; otherwise ``judge_client=None``. Entries in
    ``config["args"]`` are forwarded as additional keyword arguments.
    """
    if not config:
        return None
    factory_path = config.get("factory")
    if not factory_path:
        raise ValueError("result_processor.factory is required")
    factory = _resolve_callable(factory_path)

    judge_client: ModelClient | None = None
    if config.get("backend") is not None:
        judge_client = judge_client_factory(config["backend"])

    kwargs = dict(config.get("args") or {})
    kwargs["judge_client"] = judge_client
    try:
        processor = factory(**kwargs)
        if not isinstance(processor, ResultProcessor):
            raise TypeError(
                f"result_processor factory {factory_path!r} returned "
                f"{type(processor).__name__!r}, expected a ResultProcessor"
            )
    except BaseException:
        _close_quietly(judge_client)
        raise
    if getattr(processor, "judge_client", None) is None:
        processor.judge_client = judge_client
    return processor


def _close_quietly(client: Any) -> None:
    """Best-effort close of a judge client built but not handed to a processor.

    Safe for both async and sync ``close`` implementations. A coroutine close is
    awaited inline when no event loop is running, and scheduled on the running
    loop otherwise so it cannot mask the setup error being re-raised.
    """
    if client is None:
        return
    close = getattr(client, "close", None)
    if not callable(close):
        return
    try:
        result = close()
    except Exception:
        return
    if not inspect.isawaitable(result):
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(_await_quietly(result))
        return
    loop.create_task(_await_quietly(result))


async def _await_quietly(awaitable: Any) -> None:
    with contextlib.suppress(Exception):
        await awaitable


def _resolve_callable(path: str) -> Callable[..., Any]:
    module_name, _, attr = path.rpartition(".")
    if not module_name or not attr:
        raise ValueError(f"result_processor.factory must be a dotted path, got {path!r}")
    module = importlib.import_module(module_name)
    try:
        target = getattr(module, attr)
    except AttributeError as exc:
        raise ImportError(f"{path!r} does not resolve to an attribute") from exc
    if not callable(target):
        raise TypeError(f"{path!r} is not callable")
    return target


__all__ = ["ProcessedSample", "ResultProcessor", "load_result_processor"]
