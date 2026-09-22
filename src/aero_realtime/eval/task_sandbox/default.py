# coding=utf-8
"""Default single-request sandbox for ordinary configurable-messages tasks.

``SingleRequestSandbox`` is the compatibility path for ``generate_until``
tasks whose whole sample is one chat request. ``SingleRequestSandboxTask``
wires it to LMMs-Eval result processing.
"""

from __future__ import annotations

import copy
from typing import Any

from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.response import ModelResponse
from aero_realtime.eval.api.sandbox import (
    BaseSandbox,
    Sandbox,
    SandboxResult,
    SandboxSpec,
    SandboxState,
)
from aero_realtime.eval.api.task import SandboxTask


class SingleRequestSandbox(BaseSandbox):
    """Emit one chat request built from ``task.doc_to_messages(doc)``.

    ``SandboxResult.output`` is the assistant text (a ``str``), which the task
    wraps into the one-element list ``process_results`` expects for
    ``generate_until``.
    """

    def __init__(self, task: Any, spec: SandboxSpec, model: str) -> None:
        super().__init__(spec)
        self._task = task
        self._model = model
        self._messages: list[Any] = []
        self._request_id = f"{spec.sandbox_id}:0"
        self._output: str | None = None
        self._error: str | None = None
        self._responded = False

    async def _prepare(self) -> None:
        doc = self._task.dataset[self.spec.split][self.spec.doc_id]
        self._messages = list(self._task.doc_to_messages(doc))

    async def _next_request(self) -> ModelRequest | None:
        if self._responded:
            return None
        return ModelRequest(
            request_id=self._request_id,
            sandbox_id=self.sandbox_id,
            model=self._model,
            payload={"messages": self._messages},
            generation=copy.deepcopy(self._task.config.generation_kwargs or {}),
            capability="chat",
            session_id=None,
        )

    async def _apply_response(self, response: ModelResponse) -> None:
        self._responded = True
        if response.error is not None:
            self._error = response.error
            self._state = SandboxState.FAILED
            return
        self._output = response.output
        self._state = SandboxState.FINISHED

    def _done(self) -> bool:
        return self._responded

    def _result(self) -> SandboxResult:
        return SandboxResult(
            output=self._output,
            error=self._error,
            metadata={"request_id": self._request_id},
            state=self._state,
        )


class SingleRequestSandboxTask(SandboxTask):
    """Adapt :class:`SingleRequestSandbox` results to LMMs-Eval scoring."""

    def __init__(self, *args: Any, model_name: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, model_name=model_name, **kwargs)
        self._sandbox_model = model_name

    async def create_sandbox(self, spec: SandboxSpec) -> Sandbox:
        model = self._sandbox_model or self.model_name
        if not model:
            raise ValueError(f"{type(self).__name__} requires a model name to create a sandbox")
        return SingleRequestSandbox(self, spec, model)

    def process_sandbox_result(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        doc = self.dataset[spec.split][spec.doc_id]
        output = result.output if result.output is not None else ""
        return self.process_results(doc, [output])


__all__ = ["SingleRequestSandbox", "SingleRequestSandboxTask"]
