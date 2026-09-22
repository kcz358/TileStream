# coding=utf-8
"""Model backend implementations for the sandbox evaluation runtime."""

from __future__ import annotations

from typing import Any

from aero_realtime.eval.backends.openai_compatible import OpenAICompatibleBackend

__all__ = ["AeroVLLMBackend", "OpenAICompatibleBackend"]


def __getattr__(name: str) -> Any:
    if name == "AeroVLLMBackend":
        from aero_realtime.eval.backends.aero_vllm import AeroVLLMBackend

        return AeroVLLMBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
