# coding=utf-8
"""Model backends for evaluation."""

from __future__ import annotations

from typing import Any

__all__ = ["AeroStreamModel", "StreamSample"]


def __getattr__(name: str) -> Any:
    if name in ("AeroStreamModel", "StreamSample"):
        from aero_realtime.eval.models.aero_stream_vllm import AeroStreamModel, StreamSample

        return {"AeroStreamModel": AeroStreamModel, "StreamSample": StreamSample}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
