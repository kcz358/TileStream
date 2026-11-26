# coding=utf-8
"""Model backends for evaluation."""

from __future__ import annotations

from typing import Any

__all__ = ["AeroRealtimeVLLMModel", "TileStreamModel", "QwenVLLMModel", "StreamSample"]


def __getattr__(name: str) -> Any:
    if name == "AeroRealtimeVLLMModel":
        from tilestream.eval.models.aero_realtime_vllm import AeroRealtimeVLLMModel

        return AeroRealtimeVLLMModel
    if name == "QwenVLLMModel":
        from tilestream.eval.models.qwen_vllm import QwenVLLMModel

        return QwenVLLMModel
    if name in ("TileStreamModel", "StreamSample"):
        from tilestream.eval.models.tilestream_vllm import (
            TileStreamModel,
            StreamSample,
        )

        return {"TileStreamModel": TileStreamModel, "StreamSample": StreamSample}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
