# coding=utf-8
"""In-process Aero backend built on vLLM's ``AsyncLLM`` API.

``AeroVLLMBackend`` is a distinct backend from
:class:`~aero_realtime.eval.backends.openai_compatible.OpenAICompatibleBackend`.
It runs Aero Realtime directly inside the evaluation process and supports two
capabilities:

- ``chat``: one ordinary Aero generation from prepared media, mirroring
  ``vllm/examples/generate/multimodal/aero_realtime/offline.py``.
- ``stream``: Aero's native realtime streaming input, mirroring
  ``vllm/examples/generate/multimodal/aero_realtime/streaming.py`` and the codec
  variant.

The request payload is backend-specific and opaque to the runtime. Contract:

``chat`` payload::

    {
        "prompt": str,                       # Aero prompt with video/audio placeholders
        "video": (frames, metadata) | None,  # numpy frames + vLLM video metadata
        "audio": np.ndarray | None,          # mono float32 waveform
        "fps": float | None,                 # mm_processor_kwargs fps
        "mm_processor_kwargs": {...},        # optional overrides
    }

``stream`` payload::

    {
        "chunks": async iterator | callable -> async iterator,
        "model_variant": "regular" | "codec",
    }

vLLM is imported lazily: neither importing this module nor importing the
``aero_realtime.eval`` package requires vLLM to be installed. A missing
dependency surfaces as an :class:`ImportError` from backend construction.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

from aero_realtime.eval.api.backend import BackendCapacity, ModelBackend
from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.response import ModelResponse

CHAT_CAPABILITY = "chat"
STREAM_CAPABILITY = "stream"
DEFAULT_CAPABILITIES = frozenset({CHAT_CAPABILITY, STREAM_CAPABILITY})

_ENGINE_ARG_KEYS = frozenset(
    {
        "model",
        "tensor_parallel_size",
        "max_model_len",
        "gpu_memory_utilization",
        "limit_mm_per_prompt",
        "enforce_eager",
        "mm_processor_cache_gb",
        "max_num_seqs",
        "enable_mm_embeds",
    }
)

_CODEC_VARIANT = "codec"


class AeroVLLMBackend(ModelBackend):
    """A single in-process Aero replica driven by vLLM ``AsyncLLM``.

    The vLLM engine is created lazily on first use. Construction only records
    configuration, so importing and describing the backend never touches a GPU.
    """

    def __init__(
        self,
        *,
        replica_id: str,
        model: str,
        capabilities: frozenset[str] = DEFAULT_CAPABILITIES,
        max_concurrency: int = 1,
        engine_args: dict[str, Any] | None = None,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        self._replica_id = replica_id
        self._model = model
        self._capabilities = frozenset(capabilities)
        self._capacity = BackendCapacity(max_concurrency=max_concurrency)
        self._engine_args = _merge_engine_args(model, engine_args)
        self._engine: Any | None = None
        self._closed = False

    @property
    def replica_id(self) -> str:
        return self._replica_id

    @property
    def capabilities(self) -> frozenset[str]:
        return self._capabilities

    @property
    def capacity(self) -> BackendCapacity:
        return self._capacity

    async def execute(self, request: ModelRequest) -> ModelResponse:
        if self._closed:
            return self._error(request, "backend is closed")
        if request.capability not in self._capabilities:
            return self._error(
                request, f"unsupported capability: {request.capability!r}"
            )
        try:
            engine = await self._ensure_engine()
        except ImportError as exc:
            return self._error(request, f"dependency error: {exc}")
        except Exception as exc:  # noqa: BLE001 - surfaced as structured error
            return self._error(request, f"engine initialization failed: {exc}")
        try:
            if request.capability == STREAM_CAPABILITY:
                return await self._execute_stream(request, engine)
            return await self._execute_chat(request, engine)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - surfaced as structured error
            return self._error(request, f"{type(exc).__name__}: {exc}")

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        engine = self._engine
        self._engine = None
        if engine is not None:
            engine.shutdown()

    async def _ensure_engine(self) -> Any:
        if self._engine is None:
            components = _import_vllm()
            self._engine = components["AsyncLLM"].from_engine_args(
                components["AsyncEngineArgs"](**self._engine_args)
            )
        return self._engine

    async def _execute_chat(self, request: ModelRequest, engine: Any) -> ModelResponse:
        prompt_input = _build_chat_input(request)
        components = _import_vllm()
        sampling_params = components["SamplingParams"](
            temperature=request.generation.get("temperature", 0.0),
            max_tokens=request.generation.get("max_tokens", 64),
        )
        result = None
        async for output in engine.generate(
            prompt_input, sampling_params, request.request_id
        ):
            if output.outputs:
                result = output
        return _chat_response(request, self._replica_id, result)

    async def _execute_stream(self, request: ModelRequest, engine: Any) -> ModelResponse:
        components = _import_vllm()
        chunks = _resolve_chunks(request)
        model_cls = _model_class(components, _variant(request))
        feedback: asyncio.Queue[list[int]] = asyncio.Queue()

        async def inputs() -> AsyncIterator[Any]:
            prompts = model_cls.buffer_realtime_omni(
                chunks, feedback, engine.model_config
            )
            async for prompt in prompts:
                yield components["StreamingInput"](prompt=prompt)

        sampling_params = components["SamplingParams"](
            temperature=0.0,
            max_tokens=1,
            output_kind=components["RequestOutputKind"].DELTA,
            skip_clone=True,
        )
        texts: list[str] = []
        token_ids: list[int] = []
        finish_reason: str | None = None
        async for output in engine.generate(inputs(), sampling_params, request.request_id):
            if not output.outputs:
                continue
            choice = output.outputs[0]
            emitted = list(choice.token_ids)
            if emitted:
                token_ids.extend(emitted)
                feedback.put_nowait(emitted)
            if choice.text:
                texts.append(choice.text)
            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason
        return _stream_response(
            request, self._replica_id, texts, token_ids, finish_reason
        )

    @staticmethod
    def _error(request: ModelRequest, message: str) -> ModelResponse:
        return ModelResponse(
            request_id=request.request_id,
            output=None,
            session_id=request.session_id,
            error=message,
        )


def _merge_engine_args(model: str, engine_args: dict[str, Any] | None) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "model": model,
        "enforce_eager": True,
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.8,
        "tensor_parallel_size": 1,
        "max_num_seqs": 1,
        "limit_mm_per_prompt": {"video": 1, "audio": 1},
        "mm_processor_cache_gb": 0,
    }
    if engine_args:
        unknown = set(engine_args) - _ENGINE_ARG_KEYS
        if unknown:
            raise ValueError(
                "unsupported engine_args: " + ", ".join(sorted(unknown))
            )
        merged.update(engine_args)
    return merged


def _import_vllm() -> dict[str, Any]:
    try:
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.engine.protocol import StreamingInput
        from vllm.model_executor.models.aero_realtime import (
            AeroRealtimeForConditionalGeneration,
        )
        from vllm.model_executor.models.aero_realtime_codec import (
            AeroRealtimeCodecForConditionalGeneration,
        )
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        from vllm.v1.engine.async_llm import AsyncLLM
    except ImportError as exc:  # pragma: no cover - exercised via fakes
        raise ImportError(
            "AeroVLLMBackend requires vLLM with Aero Realtime support; "
            "install the 'vllm' extra or run the OpenAI-compatible backend "
            f"instead ({exc})"
        ) from exc
    return {
        "AsyncEngineArgs": AsyncEngineArgs,
        "AsyncLLM": AsyncLLM,
        "SamplingParams": SamplingParams,
        "RequestOutputKind": RequestOutputKind,
        "StreamingInput": StreamingInput,
        "AeroRealtimeForConditionalGeneration": AeroRealtimeForConditionalGeneration,
        "AeroRealtimeCodecForConditionalGeneration": (
            AeroRealtimeCodecForConditionalGeneration
        ),
    }


def _model_class(components: dict[str, Any], variant: str) -> Any:
    if variant == _CODEC_VARIANT:
        return components["AeroRealtimeCodecForConditionalGeneration"]
    return components["AeroRealtimeForConditionalGeneration"]


def _variant(request: ModelRequest) -> str:
    payload = request.payload if isinstance(request.payload, dict) else {}
    variant = payload.get("model_variant", "regular")
    if variant not in {"regular", _CODEC_VARIANT}:
        raise ValueError(f"unknown model_variant: {variant!r}")
    return variant


def _build_chat_input(request: ModelRequest) -> dict[str, Any]:
    payload = request.payload
    if not isinstance(payload, dict):
        raise ValueError("chat payload must be a mapping")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("chat payload is missing 'prompt'")
    multi_modal_data: dict[str, Any] = {}
    if payload.get("video") is not None:
        multi_modal_data["video"] = payload["video"]
    if payload.get("audio") is not None:
        multi_modal_data["audio"] = payload["audio"]
    input_dict: dict[str, Any] = {"prompt": prompt}
    if multi_modal_data:
        input_dict["multi_modal_data"] = multi_modal_data
    mm_processor_kwargs = payload.get("mm_processor_kwargs")
    if mm_processor_kwargs is None:
        mm_processor_kwargs = {}
        fps = payload.get("fps")
        if fps is not None:
            mm_processor_kwargs["fps"] = fps
            mm_processor_kwargs["do_sample_frames"] = False
    if mm_processor_kwargs:
        input_dict["mm_processor_kwargs"] = dict(mm_processor_kwargs)
    return input_dict


def _resolve_chunks(request: ModelRequest) -> AsyncIterator[Any]:
    payload = request.payload
    if not isinstance(payload, dict):
        raise ValueError("stream payload must be a mapping")
    chunks = payload.get("chunks")
    if chunks is None:
        raise ValueError("stream payload is missing 'chunks'")
    if callable(chunks) and not _is_async_iterator(chunks):
        chunks = chunks()
    if not _is_async_iterator(chunks):
        raise ValueError("stream payload 'chunks' must be an async iterator")
    return chunks


def _chat_response(
    request: ModelRequest, replica_id: str, result: Any
) -> ModelResponse:
    text = ""
    finish_reason = None
    token_ids: list[int] = []
    if result is not None and getattr(result, "outputs", None):
        choice = result.outputs[0]
        text = choice.text or ""
        token_ids = list(choice.token_ids or [])
        finish_reason = choice.finish_reason
    metadata = {
        "replica_id": replica_id,
        "model": request.model or None,
        "finish_reason": finish_reason,
        "token_ids": token_ids,
        "capability": CHAT_CAPABILITY,
    }
    return ModelResponse(
        request_id=request.request_id,
        output=text,
        session_id=request.session_id,
        usage=_usage(token_ids, finish_reason),
        metadata=metadata,
    )


def _stream_response(
    request: ModelRequest,
    replica_id: str,
    texts: list[str],
    token_ids: list[int],
    finish_reason: str | None,
) -> ModelResponse:
    metadata = {
        "replica_id": replica_id,
        "model": request.model or None,
        "finish_reason": finish_reason,
        "token_ids": token_ids,
        "capability": STREAM_CAPABILITY,
        "model_variant": _variant(request),
    }
    return ModelResponse(
        request_id=request.request_id,
        output="".join(texts),
        session_id=request.session_id,
        usage=_usage(token_ids, finish_reason),
        metadata=metadata,
    )


def _usage(token_ids: list[int], finish_reason: str | None) -> dict[str, Any]:
    usage: dict[str, Any] = {"completion_tokens": len(token_ids)}
    if finish_reason is not None:
        usage["finish_reason"] = finish_reason
    return usage


def _is_async_iterator(obj: Any) -> bool:
    return hasattr(obj, "__anext__")
