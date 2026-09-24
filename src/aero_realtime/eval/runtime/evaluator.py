# coding=utf-8
"""Evaluator tying a sandbox task to the scheduler.

The evaluator iterates a task's sandbox specs, builds sandboxes through
``SandboxTask.create_sandbox``, runs the scheduler, and routes successful
results through ``SandboxTask.process_sandbox_result``. Failed sandboxes are
recorded without invoking the task processor.

Output serialization lives outside this module: the evaluator only delivers one
record at a time through ``on_sample``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aero_realtime.eval.api.client import ModelClient
from aero_realtime.eval.api.sandbox import SandboxResult, SandboxSpec, SandboxState
from aero_realtime.eval.api.task import SandboxTask
from aero_realtime.eval.runtime.result_processor import ProcessedSample
from aero_realtime.eval.runtime.scheduler import (
    RuntimeConfig,
    SampleCallback,
    SandboxScheduler,
    SandboxSpecSource,
)


@dataclass
class EvaluationSummary:
    completed: int = 0
    failed: int = 0
    errors: list[str] | None = None
    samples: list[ProcessedSample] | None = None


class Evaluator:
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
        self._samples: list[ProcessedSample] = []

    async def run(self, specs: SandboxSpecSource) -> EvaluationSummary:
        self._samples = []
        scheduler = SandboxScheduler(
            self._task,
            self._client,
            self._config,
            on_sample=self._handle_sample,
        )
        outcome = await scheduler.run(specs)
        return EvaluationSummary(
            completed=outcome.completed,
            failed=outcome.failed,
            errors=outcome.errors or None,
            samples=list(self._samples),
        )

    async def _handle_sample(self, spec: SandboxSpec, result: SandboxResult) -> None:
        metrics: dict[str, Any] = {}
        if result.state is not SandboxState.FAILED:
            metrics = self._task.process_sandbox_result(spec, result)
        self._samples.append(ProcessedSample(spec=spec, raw=result, metrics=metrics))
        if self._on_sample is not None:
            maybe = self._on_sample(spec, result)
            if maybe is not None:
                await maybe


async def run_evaluation(
    task: SandboxTask,
    client: ModelClient,
    config: RuntimeConfig | None = None,
    *,
    on_sample: SampleCallback | None = None,
    **specs_kwargs: Any,
) -> EvaluationSummary:
    evaluator = Evaluator(task, client, config, on_sample=on_sample)
    return await evaluator.run(task.sandbox_specs(**specs_kwargs))
