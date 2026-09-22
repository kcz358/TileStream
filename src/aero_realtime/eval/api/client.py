# coding=utf-8
"""Unified model client contract."""

from __future__ import annotations

from abc import ABC, abstractmethod

from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.response import ModelResponse


class ModelClient(ABC):
    @abstractmethod
    async def execute(self, request: ModelRequest) -> ModelResponse: ...

    @abstractmethod
    async def close(self) -> None: ...
