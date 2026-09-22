# coding=utf-8
"""OVO-Bench sandbox task wrapping the upstream LMMs-Eval OVO task.

``OVOBenchTask`` resolves an upstream OVO task (``ovo_realtime``,
``ovo_backward``, or ``ovo_forward``) through the LMMs-Eval ``TaskManager`` and
reuses its dataset, prompts, video preparation, process functions, and
aggregation functions. Only sandbox orchestration is reimplemented here.
"""

from __future__ import annotations

from typing import Any

from lmms_eval.tasks import TaskManager, get_task_dict
from lmms_eval.tasks.ovobench.utils import is_forward_task

from aero_realtime.eval.api.sandbox import Sandbox, SandboxResult, SandboxSpec
from aero_realtime.eval.api.task import SandboxTask
from aero_realtime.eval.task_sandbox.ovobench import OVOBenchSandbox


class OVOBenchTask(SandboxTask):
    """Sandbox task backed by an already-resolved upstream OVO task object."""

    def __init__(self, upstream_task: Any, *, model_name: str | None = None) -> None:
        self._upstream_task = upstream_task
        self._sandbox_model = model_name

    @classmethod
    def from_task_name(
        cls,
        task_name: str,
        *,
        model_name: str | None = None,
        task_manager: TaskManager | None = None,
    ) -> OVOBenchTask:
        task_dict = get_task_dict(task_name, task_manager=task_manager, task_type="chat")
        upstream_task = task_dict[task_name]
        if isinstance(upstream_task, dict):
            raise ValueError(f"{task_name!r} resolved to a group, not a single OVO task")
        return cls(upstream_task, model_name=model_name)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._upstream_task, name)

    @property
    def upstream_task(self) -> Any:
        return self._upstream_task

    async def create_sandbox(self, spec: SandboxSpec) -> Sandbox:
        model = self._sandbox_model or self._upstream_task.model_name
        if not model:
            raise ValueError(f"{type(self).__name__} requires a model name to create a sandbox")
        return OVOBenchSandbox(self._upstream_task, spec, model)

    def process_sandbox_result(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        doc = self._upstream_task.dataset[spec.split][spec.doc_id]
        if is_forward_task(doc):
            results: Any = list(result.output or [])
        else:
            results = [result.output if result.output is not None else ""]
        return self._upstream_task.process_results(doc, results)


__all__ = ["OVOBenchTask"]
