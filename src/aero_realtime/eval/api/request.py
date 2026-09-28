# coding=utf-8
"""Benchmark-neutral model request."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelRequest:
    request_id: str
    sandbox_id: str
    model: str
    payload: Any
    generation: dict[str, Any]
    session_id: str | None = None
    capability: str = "chat"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreparedRequest:
    request: ModelRequest
    replica_id: str
