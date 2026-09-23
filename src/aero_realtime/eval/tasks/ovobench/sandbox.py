# coding=utf-8
"""OVO-Bench task and per-sample sandbox."""

from __future__ import annotations

import copy
from typing import Any

from lmms_eval.tasks.ovobench.utils import (
    is_forward_task,
    ovo_back_real_acc,
    ovo_back_real_doc_to_text,
    ovo_back_real_process_results,
    ovo_doc_to_visual,
    ovo_forward_acc,
    ovo_forward_doc_to_text,
    ovo_forward_process_results,
)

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


class OVOBenchTask(SandboxTask):
    def __init__(self, config: dict[str, Any]) -> None:
        task_config = dict(config)
        task_config.pop("class", None)
        super().__init__(config=task_config)
        task_kwargs = dict(self.lmms_eval_specific_kwargs or {})
        self._sandbox_config = dict(task_kwargs.pop("sandbox", {}))
        self.lmms_eval_specific_kwargs = task_kwargs

    @property
    def sandbox_config(self) -> dict[str, Any]:
        return dict(self._sandbox_config)

    def configure_sandbox(
        self,
        *,
        model: str | None = None,
        data_dir: str | None = None,
    ) -> None:
        if model is not None:
            self._sandbox_config["model"] = model
        if data_dir is not None:
            self.lmms_eval_specific_kwargs["data_dir"] = data_dir

    async def create_sandbox(self, spec: SandboxSpec) -> Sandbox:
        model = self._sandbox_config.get("model")
        if not model:
            raise ValueError("OVOBenchTask requires lmms_eval_specific_kwargs.default.sandbox.model")
        return OVOBenchSandbox(self, spec, model)

    def process_sandbox_result(
        self,
        spec: SandboxSpec,
        result: SandboxResult,
    ) -> dict[str, Any]:
        doc = self.dataset[spec.split][spec.doc_id]
        results = list(result.output or []) if is_forward_task(doc) else [result.output or ""]
        return self.process_results(doc, results)


class OVOBenchSandbox(BaseSandbox):
    def __init__(self, task: OVOBenchTask, spec: SandboxSpec, model: str) -> None:
        super().__init__(spec)
        self._task = task
        self._model = model
        self._doc: dict[str, Any] | None = None
        self._forward = False
        self._rounds = 1
        self._round_idx = 0
        self._responses: list[str] = []
        self._error: str | None = None

    async def _prepare(self) -> None:
        self._doc = self._task.dataset[self.spec.split][self.spec.doc_id]
        self._forward = is_forward_task(self._doc)
        self._rounds = len(self._doc["test_info"]) if self._forward else 1

    async def _next_request(self) -> ModelRequest | None:
        if self._forward:
            visuals, text = self._forward_round()
        else:
            visuals = ovo_doc_to_visual(self._doc, self._task.lmms_eval_specific_kwargs)
            text = ovo_back_real_doc_to_text(self._doc, self._task.lmms_eval_specific_kwargs)
        if text is None:
            return None
        return ModelRequest(
            request_id=self._request_id(),
            sandbox_id=self.sandbox_id,
            model=self._model,
            payload={"messages": self._task._build_user_turn(visuals, text)},
            generation=copy.deepcopy(self._task.config.generation_kwargs or {}),
            capability="chat",
        )

    def _forward_round(self) -> tuple[list[str] | None, str | None]:
        visuals, prompt, terminal, _, _ = ovo_forward_doc_to_text(
            self._doc,
            dict(self._task.lmms_eval_specific_kwargs),
            previous_output=list(self._responses),
            round_idx=self._round_idx,
            previous_round_info=None,
        )
        return (None, None) if terminal else (visuals, prompt)

    async def _apply_response(self, response: ModelResponse) -> None:
        if response.error is not None:
            self._error = response.error
            self._state = SandboxState.FAILED
            return
        self._responses.append(response.output)
        self._round_idx += 1
        if self._done():
            self._state = SandboxState.FINISHED

    def _done(self) -> bool:
        return len(self._responses) >= self._rounds

    def _result(self) -> SandboxResult:
        output: Any = list(self._responses) if self._forward else next(iter(self._responses), None)
        return SandboxResult(
            output=output,
            error=self._error,
            metadata={"request_id": self._request_id()},
            state=self._state,
        )

    def _request_id(self) -> str:
        return f"{self.sandbox_id}:{self._round_idx}"


__all__ = [
    "OVOBenchSandbox",
    "OVOBenchTask",
    "ovo_back_real_acc",
    "ovo_back_real_doc_to_text",
    "ovo_back_real_process_results",
    "ovo_doc_to_visual",
    "ovo_forward_acc",
    "ovo_forward_doc_to_text",
    "ovo_forward_process_results",
]
