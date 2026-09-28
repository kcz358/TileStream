# coding=utf-8
"""Model backend contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.response import ModelResponse


@dataclass(frozen=True)
class BackendCapacity:
    max_concurrency: int
    max_active_sessions: int | None = None


class ModelBackend(ABC):
    async def prepare_request(self, request: ModelRequest) -> ModelRequest:
        return request

    @property
    @abstractmethod
    def capabilities(self) -> frozenset[str]: ...

    @property
    @abstractmethod
    def capacity(self) -> BackendCapacity: ...

    @abstractmethod
    async def execute(self, request: ModelRequest) -> ModelResponse: ...

    @abstractmethod
    async def close(self) -> None: ...
