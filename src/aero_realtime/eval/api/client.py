# coding=utf-8
"""Unified model client contract."""

from __future__ import annotations

from abc import ABC, abstractmethod

from aero_realtime.eval.api.request import ModelRequest, PreparedRequest
from aero_realtime.eval.api.response import ModelResponse


class ModelClient(ABC):
    async def prepare_request(self, request: ModelRequest) -> ModelRequest | PreparedRequest:
        return request

    @abstractmethod
    async def execute(self, request: ModelRequest | PreparedRequest) -> ModelResponse: ...

    @abstractmethod
    async def close(self) -> None: ...
