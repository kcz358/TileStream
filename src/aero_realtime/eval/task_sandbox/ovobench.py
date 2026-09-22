# coding=utf-8
"""OVO-Bench sandbox covering backward, realtime, and forward modes.

All benchmark-specific behavior (document fields, prompt formatting, video
chunk paths, multi-round state) lives here. The emitted :class:`ModelRequest`
payload only carries normalized chat messages.
"""

from __future__ import annotations

import copy
from typing import Any

from lmms_eval.tasks.ovobench.utils import (
    is_forward_task,
    ovo_back_real_doc_to_text,
    ovo_doc_to_visual,
    ovo_forward_doc_to_text,
)

from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.response import ModelResponse
from aero_realtime.eval.api.sandbox import (
    BaseSandbox,
    SandboxResult,
    SandboxSpec,
    SandboxState,
)


class OVOBenchSandbox(BaseSandbox):
    """Execute one OVO document: one request or one request per forward round."""

    def __init__(self, task: Any, spec: SandboxSpec, model: str) -> None:
        super().__init__(spec)
        self._task = task
        self._model = model
        self._doc: dict[str, Any] | None = None
        self._specific_kwargs: dict[str, Any] = {}
        self._forward = False
        self._rounds = 1
        self._round_idx = 0
        self._responses: list[str] | None = None
        self._error: str | None = None

    async def _prepare(self) -> None:
        self._doc = self._task.dataset[self.spec.split][self.spec.doc_id]
        self._specific_kwargs = dict(self._task.lmms_eval_specific_kwargs or {})
        self._forward = is_forward_task(self._doc)
        self._rounds = len(self._doc["test_info"]) if self._forward else 1
        self._responses = []

    async def _next_request(self) -> ModelRequest | None:
        if self.done():
            return None
        if self._forward:
            visuals, text = self._forward_round()
            if text is None:
                return None
        else:
            visuals = ovo_doc_to_visual(self._doc, self._specific_kwargs)
            text = ovo_back_real_doc_to_text(self._doc, self._specific_kwargs)
        messages = self._task._build_user_turn(visuals, text)
        return ModelRequest(
            request_id=self._request_id(),
            sandbox_id=self.sandbox_id,
            model=self._model,
            payload={"messages": messages},
            generation=copy.deepcopy(self._task.config.generation_kwargs or {}),
            capability="chat",
            session_id=None,
        )

    def _forward_round(self) -> tuple[list[str] | None, str | None]:
        payload = ovo_forward_doc_to_text(
            self._doc,
            dict(self._specific_kwargs),
            previous_output=list(self._responses or []),
            round_idx=self._round_idx,
            previous_round_info=None,
        )
        visuals, prompt, terminal, _previous_output, _previous_round_info = payload
        if terminal:
            return None, None
        return visuals, prompt

    async def _apply_response(self, response: ModelResponse) -> None:
        if response.error is not None:
            self._error = response.error
            self._state = SandboxState.FAILED
            return
        self._responses.append(response.output)
        if self._forward:
            self._round_idx += 1
        if self._done():
            self._state = SandboxState.FINISHED

    def _done(self) -> bool:
        if self._responses is None:
            return False
        if self._forward:
            return len(self._responses) >= self._rounds
        return len(self._responses) >= 1

    def _result(self) -> SandboxResult:
        if self._forward:
            output: Any = list(self._responses or [])
        else:
            responses = self._responses or []
            output = responses[0] if responses else None
        return SandboxResult(
            output=output,
            error=self._error,
            metadata={"request_id": self._request_id()},
            state=self._state,
        )

    def _request_id(self) -> str:
        return f"{self.sandbox_id}:{self._round_idx}"


__all__ = ["OVOBenchSandbox"]
