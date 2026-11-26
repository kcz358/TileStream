# coding=utf-8
"""Model backends for evaluation."""

from __future__ import annotations

from typing import Any

__all__ = ["AeroRealtimeVLLMModel", "AeroStreamModel", "QwenVLLMModel", "StreamSample"]


def __getattr__(name: str) -> Any:
    if name == "AeroRealtimeVLLMModel":
        from aero_realtime.eval.models.aero_realtime_vllm import AeroRealtimeVLLMModel

        return AeroRealtimeVLLMModel
    if name == "QwenVLLMModel":
        from aero_realtime.eval.models.qwen_vllm import QwenVLLMModel

        return QwenVLLMModel
    if name in ("AeroStreamModel", "StreamSample"):
        from aero_realtime.eval.models.aero_stream_vllm import (
            AeroStreamModel,
            StreamSample,
        )

        return {"AeroStreamModel": AeroStreamModel, "StreamSample": StreamSample}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
