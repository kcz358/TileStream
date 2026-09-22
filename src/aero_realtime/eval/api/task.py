# coding=utf-8
"""Sandbox task contract built on LMMs-Eval task configuration."""

from __future__ import annotations

from typing import Any, Iterable

from lmms_eval.api.task import ConfigurableMessagesTask
from lmms_eval.utils import create_iterator

from aero_realtime.eval.api.sandbox import Sandbox, SandboxResult, SandboxSpec


class SandboxTask(ConfigurableMessagesTask):
    def sandbox_specs(
        self,
        *,
        rank: int = 0,
        world_size: int = 1,
        limit: int | None = None,
        offset: int = 0,
    ) -> Iterable[SandboxSpec]:
        split = self.config.test_split if self.has_test_docs() else self.config.validation_split
        for doc_id in create_iterator(self._selected_doc_ids(), rank, world_size, limit, offset):
            yield SandboxSpec(sandbox_id=f"{self.config.task}:{split}:{doc_id}", doc_id=doc_id, split=split)

    def _selected_doc_ids(self) -> Iterable[int]:
        """Enumerate the IDs of the selected evaluation split in dataset order."""
        split = self.config.test_split if self.has_test_docs() else self.config.validation_split
        return range(len(self.dataset[split]))

    async def create_sandbox(self, spec: SandboxSpec) -> Sandbox:
        raise NotImplementedError(f"{type(self).__name__} must implement create_sandbox()")

    def process_sandbox_result(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        raise NotImplementedError(f"{type(self).__name__} must implement process_sandbox_result()")
