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
        "model_variant": "regular" | "codec",  # optional, must match backend
    }

vLLM is imported lazily: neither importing this module nor importing the
``aero_realtime.eval`` package requires vLLM to be installed. A missing
dependency surfaces as an :class:`ImportError` from backend construction.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Mapping
from typing import Any

from aero_realtime.eval.api.backend import BackendCapacity, ModelBackend
from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.response import ModelResponse

CHAT_CAPABILITY = "chat"
STREAM_CAPABILITY = "stream"
DEFAULT_CAPABILITIES = frozenset({CHAT_CAPABILITY, STREAM_CAPABILITY})

_CODEC_VARIANT = "codec"
_REGULAR_VARIANT = "regular"
_CODEC_VIDEO_FIELDS = frozenset({
    "pixel_values_videos",
    "video_patch_positions",
    "video_frame_patch_counts",
    "video_source_grid_hw",
    "video_frame_pts",
    "video_num_patches",
    "video_num_frames",
})


def _message_media(messages: list[dict[str, Any]]):
    videos = []
    text = []
    for message in messages:
        role = message.get("role")
        content = message.get("content", [])
        if isinstance(content, str):
            if content:
                text.append(f"{role}: {content}")
            continue
        for part in content:
            if part.get("type") == "video":
                source = part["url"]
                if isinstance(source, dict):
                    videos.append((
                        source.get("url") or source.get("path"),
                        source.get("video_start"),
                        source.get("video_end"),
                    ))
                else:
                    videos.append((source, None, None))
            elif part.get("type") == "text":
                text.append(f"{role}: {part.get('text', '')}")
    if not videos:
        raise ValueError("Aero chat request requires a video")
    for path, _, _ in videos:
        if not isinstance(path, str) or not os.path.isfile(path):
            raise FileNotFoundError(path)
    return videos, "\n".join(text).strip()


def _load_audio_range(path: str, start: float, end: float):
    import av
    import numpy as np

    target = round((end - start) * 16000)
    with av.open(path) as container:
        if not container.streams.audio:
            return np.zeros(target, dtype=np.float32)
        stream = container.streams.audio[0]
        if start > 0:
            container.seek(int(start / stream.time_base), stream=stream)
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        pieces = []
        for frame in container.decode(stream):
            frame_start = frame.time
            if frame_start is None:
                frame_start = float(frame.pts * frame.time_base) if frame.pts is not None else 0.0
            frame_end = frame_start + frame.samples / frame.sample_rate
            if frame_end <= start:
                continue
            if frame_start >= end:
                break
            for converted in resampler.resample(frame):
                samples = converted.to_ndarray().reshape(-1)
                left = max(0, round((start - frame_start) * 16000))
                right = min(len(samples), round((end - frame_start) * 16000))
                if right > left:
                    pieces.append(samples[left:right])
    audio = np.concatenate(pieces).astype(np.float32) if pieces else np.zeros(0, dtype=np.float32)
    return np.pad(audio[:target], (0, max(0, target - len(audio))))


def _video_duration(path: str) -> float:
    import av

    with av.open(path) as container:
        return float(container.duration or 0) / 1_000_000


def _regular_video(path: str, start: float, end: float, sample_fps: float):
    import av

    frames = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        source_fps = float(stream.average_rate or 24)
        if start > 0:
            container.seek(int(start / stream.time_base), stream=stream)
        next_time = start
        for frame in container.decode(stream):
            if frame.time is None or frame.time < next_time:
                continue
            if frame.time >= end:
                break
            source_idx = round(frame.time * source_fps)
            metadata = {
                "fps": source_fps,
                "duration": 1.0 / source_fps,
                "total_num_frames": 1,
                "frames_indices": [source_idx],
                "video_backend": "pyav",
            }
            image = frame.to_ndarray(format="rgb24")[None]
            frames.append(((image, metadata), frame.time - start))
            next_time += 1.0 / sample_fps
    if not frames:
        raise ValueError(f"video range contains no frames: {path} ({start}, {end})")
    return frames


def _codec_video(path: str, start: float, end: float, sample_fps: float):
    import numpy as np
    import torch
    from codec_video_prep import run_preinfer_memory

    result = run_preinfer_memory(
        path,
        start=start,
        end=end,
        frame_sampling_mode="fps",
        sample_fps=max(sample_fps, 4.0 / (end - start)),
        grouping_mode="fixed",
        group_size=32,
        images_per_group=2,
        patch=16,
        block_size=2,
        avoid_keyframes=False,
        adaptive_gop=False,
        decode_backend="cv_reader_pixels",
        disable_target_only=True,
    )
    grid_h, grid_w = (int(value) for value in result.summary["hb_wb"])
    canvases = np.asarray(result.canvases_rgb).transpose(0, 3, 1, 2)
    positions = np.asarray(result.src_patch_positions)
    frame_ids = list(dict.fromkeys(int(value) for value in result.frame_ids))
    patches_by_frame: dict[int, dict[tuple[int, int], Any]] = {}
    for canvas_index, canvas in enumerate(canvases):
        for slot in range(grid_h * grid_w):
            frame_id, source_h, source_w = (
                int(value) for value in positions[canvas_index * grid_h * grid_w + slot]
            )
            if min(frame_id, source_h, source_w) < 0:
                continue
            canvas_h, canvas_w = divmod(slot, grid_w)
            patch = canvas[:, canvas_h * 16:(canvas_h + 1) * 16, canvas_w * 16:(canvas_w + 1) * 16]
            patches_by_frame.setdefault(frame_id, {}).setdefault((source_h, source_w), patch)
    patches = []
    patch_positions = []
    counts = []
    for frame_id in frame_ids:
        frame = patches_by_frame.get(frame_id, {})
        before = len(patches)
        for h in range(0, grid_h, 2):
            for w in range(0, grid_w, 2):
                block = [(h, w), (h, w + 1), (h + 1, w), (h + 1, w + 1)]
                if all(coord in frame for coord in block):
                    for coord in block:
                        patches.append(frame[coord])
                        patch_positions.append((frame_id, *coord))
        counts.append(len(patches) - before)
    if not patches:
        raise ValueError(f"codec produced no patches for {path}")
    fps = float(result.summary.get("fps") or sample_fps)
    tensor = torch.from_numpy(np.stack(patches)).to(torch.float32)
    return {
        "patches": tensor.unsqueeze(1).expand(-1, 2, -1, -1, -1).contiguous(),
        "positions": torch.tensor(patch_positions, dtype=torch.long),
        "frame_ids": frame_ids,
        "frame_pts": [(frame_id - frame_ids[0]) / fps for frame_id in frame_ids],
        "counts": counts,
        "grid_hw": (grid_h, grid_w),
    }


def _codec_items(codec: dict[str, Any], start: int, end: int):
    import torch

    counts = codec["counts"][start:end]
    offset = sum(codec["counts"][:start])
    count = sum(counts)
    positions = codec["positions"][offset:offset + count].clone()
    frame_map = {frame_id: index for index, frame_id in enumerate(codec["frame_ids"][start:end])}
    if positions.numel():
        positions[:, 0] = torch.tensor([frame_map[int(value)] for value in positions[:, 0]])
    return {
        "pixel_values_videos": codec["patches"][offset:offset + count],
        "video_patch_positions": positions,
        "video_frame_patch_counts": torch.tensor(counts),
        "video_source_grid_hw": torch.tensor([codec["grid_hw"]] * (end - start)),
        "video_frame_pts": torch.tensor(codec["frame_pts"][start:end]),
        "video_num_patches": torch.tensor([count]),
        "video_num_frames": torch.tensor([end - start]),
    }


def _prepare_chat_messages(
    messages: list[dict[str, Any]], *, variant: str,
    sample_fps: float, audio_chunk_ms: float, max_tokens: int,
    force_rt_pad: bool,
) -> dict[str, Any]:
    import numpy as np

    videos, question = _message_media(messages)
    samples = max(1, round(16000 * audio_chunk_ms / 1000))
    segments = []
    for path, start, end in videos:
        begin = float(start or 0)
        stop = _video_duration(path) if end is None else float(end)
        if stop <= begin:
            raise ValueError(f"invalid video range: {begin}..{stop}")
        frames = (
            _codec_video(path, begin, stop, sample_fps)
            if variant == _CODEC_VARIANT
            else _regular_video(path, begin, stop, sample_fps)
        )
        audio = _load_audio_range(path, begin, stop)
        segments.append((frames, audio))
    media_chunks = sum((len(audio) + samples - 1) // samples for _, audio in segments)

    async def chunks():
        elapsed = 0.0
        for frames, audio in segments:
            next_frame = 0
            for offset in range(0, len(audio), samples):
                boundary = min(offset + samples, len(audio))
                chunk_audio = audio[offset:boundary]
                if len(chunk_audio) < samples:
                    chunk_audio = np.pad(chunk_audio, (0, samples - len(chunk_audio)))
                chunk: dict[str, Any] = {
                    "audio": chunk_audio,
                    "timestamp": elapsed + offset / 16000,
                    "force_rt_pad": force_rt_pad,
                }
                if variant == _CODEC_VARIANT:
                    if boundary // 16000 > offset // 16000 or boundary == len(audio):
                        window_end = boundary // 16000
                        if boundary == len(audio) and boundary % 16000:
                            window_end += 1
                        first = next_frame
                        while next_frame < len(frames["frame_pts"]) and frames["frame_pts"][next_frame] < window_end:
                            next_frame += 1
                        if next_frame > first:
                            video = _codec_items(frames, first, next_frame)
                            if int(video["video_num_patches"].sum()) > 0:
                                video["video_frame_pts"] += elapsed
                                chunk["video"] = video
                                chunk["timestamp"] = elapsed + window_end - 1
                elif next_frame < len(frames) and frames[next_frame][1] < boundary / 16000:
                    chunk["video"] = frames[next_frame][0]
                    chunk["mm_processor_kwargs"] = {"fps": sample_fps, "do_sample_frames": False}
                    next_frame += 1
                yield chunk
            elapsed += len(audio) / 16000
        silence = np.zeros(samples, dtype=np.float32)
        for index in range(max_tokens):
            yield {
                "audio": silence,
                "text": question if index == 0 else "",
                "force_rt_pad": index == 0,
            }

    return {"chunks": chunks, "media_chunks": media_chunks}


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
        model_variant: str = _REGULAR_VARIANT,
        codec_sample_fps: float = 1.0,
        codec_audio_chunk_ms: float = 80.0,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        if model_variant not in {_REGULAR_VARIANT, _CODEC_VARIANT}:
            raise ValueError(f"unknown model_variant: {model_variant!r}")
        self._replica_id = replica_id
        self._model = model
        self._capabilities = frozenset(capabilities)
        self._capacity = BackendCapacity(max_concurrency=max_concurrency)
        self._engine_args = _merge_engine_args(model, engine_args)
        if model_variant == _CODEC_VARIANT:
            if self._engine_args.get("enable_mm_embeds") is False:
                raise ValueError("codec backend requires enable_mm_embeds=True")
            self._engine_args["enable_mm_embeds"] = True
        if engine_args is None or "limit_mm_per_prompt" not in engine_args:
            self._engine_args["limit_mm_per_prompt"] = {"video": 4096, "audio": 4096}
        self._model_variant = model_variant
        self.codec_sample_fps = codec_sample_fps
        self.codec_audio_chunk_ms = codec_audio_chunk_ms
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

    async def prepare_request(self, request: ModelRequest) -> ModelRequest:
        if request.capability != CHAT_CAPABILITY or not isinstance(request.payload, dict):
            return request
        messages = request.payload.get("messages")
        if not isinstance(messages, list):
            return request
        prefill_decode = not (
            request.metadata.get("streaming_decision")
            or request.metadata.get("kind") in {"proactive", "pa", "pt"}
        )
        payload = await asyncio.to_thread(
            _prepare_chat_messages,
            messages,
            variant=self._model_variant,
            sample_fps=self.codec_sample_fps,
            audio_chunk_ms=self.codec_audio_chunk_ms,
            max_tokens=int(request.generation.get("max_tokens", 64)),
            force_rt_pad=prefill_decode,
        )
        payload["prefill_decode"] = prefill_decode
        return ModelRequest(
            request_id=request.request_id,
            sandbox_id=request.sandbox_id,
            model=request.model,
            payload=payload,
            generation=request.generation,
            session_id=request.session_id,
            capability=STREAM_CAPABILITY,
            metadata=request.metadata,
        )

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
        _check_variant(request, self._model_variant)
        if self._model_variant == _CODEC_VARIANT:
            chunks = _validate_codec_chunks(chunks)
        model_cls = _model_class(components, self._model_variant)
        feedback: asyncio.Queue[list[int]] = asyncio.Queue()

        async def inputs() -> AsyncIterator[Any]:
            if request.payload.get("prefill_decode"):
                media_chunks = request.payload["media_chunks"]
                pending = []
                prompts = model_cls.buffer_realtime_omni(chunks, feedback, engine.model_config)
                index = 0
                async for prompt in prompts:
                    if index <= media_chunks:
                        if pending and (prompt.get("multi_modal_data") or {}).get("video") is not None:
                            yield components["StreamingInput"](prompt=_fuse_prefill(pending, self._model_variant))
                            pending = []
                        pending.append(prompt)
                        feedback.put_nowait([])
                        if index == media_chunks:
                            yield components["StreamingInput"](prompt=_fuse_prefill(pending, self._model_variant))
                    else:
                        yield components["StreamingInput"](prompt=prompt)
                    index += 1
            else:
                prompts = model_cls.buffer_realtime_omni(chunks, feedback, engine.model_config)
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
        output_index = 0
        media_chunks = 0 if request.payload.get("prefill_decode") else request.payload.get("media_chunks", 0)
        async for output in engine.generate(inputs(), sampling_params, request.request_id):
            if not output.outputs:
                continue
            choice = output.outputs[0]
            emitted = list(choice.token_ids)
            if emitted:
                token_ids.extend(emitted)
                feedback.put_nowait(emitted)
            if choice.text and output_index >= media_chunks:
                texts.append(choice.text)
            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason
            output_index += 1
        return _stream_response(
            request, self._replica_id, texts, token_ids, finish_reason,
            self._model_variant,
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
        merged.update(engine_args)
    return merged


def _fuse_prefill(prompts: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    import numpy as np

    token_ids: list[int] = []
    audios: list[Any] = []
    videos: list[Any] = []
    mm_processor_kwargs: dict[str, Any] = {}
    pending_audio: list[Any] = []
    audio_token_id: int | None = None

    def flush_audio() -> None:
        if pending_audio:
            audios.append(np.concatenate(pending_audio))
            if audio_token_id is None:
                raise ValueError("audio placeholder missing from prefill")
            token_ids.append(audio_token_id)
            pending_audio.clear()

    for prompt in prompts:
        ids = list(prompt["prompt_token_ids"])
        media = prompt.get("multi_modal_data") or {}
        for key, value in (prompt.get("mm_processor_kwargs") or {}).items():
            mm_processor_kwargs.setdefault(key, value)
        audio = media.get("audio")
        video = media.get("video")
        if audio is not None and video is None and audio_token_id is not None and ids == [audio_token_id]:
            pending_audio.append(audio)
            continue
        flush_audio()
        token_ids.extend(ids)
        if audio is not None:
            audios.append(audio)
            if audio_token_id is None:
                audio_token_id = ids[-1]
        if video is not None:
            videos.append(video)
    flush_audio()

    media_data: dict[str, Any] = {"audio": audios}
    if videos:
        if variant == _CODEC_VARIANT:
            import torch

            media_data["video"] = {
                key: torch.cat([video[key] for video in videos])
                for key in _CODEC_VIDEO_FIELDS
            }
        else:
            media_data["video"] = videos
    fused = {"prompt_token_ids": token_ids, "multi_modal_data": media_data}
    if mm_processor_kwargs:
        fused["mm_processor_kwargs"] = mm_processor_kwargs
    return fused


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


def _check_variant(request: ModelRequest, model_variant: str) -> None:
    payload = request.payload if isinstance(request.payload, dict) else {}
    variant = payload.get("model_variant")
    if variant is not None and variant != model_variant:
        raise ValueError(
            f"request model_variant {variant!r} does not match backend {model_variant!r}"
        )


async def _validate_codec_chunks(chunks: AsyncIterator[Any]) -> AsyncIterator[Any]:
    async for chunk in chunks:
        if not isinstance(chunk, Mapping):
            raise ValueError("codec stream chunks must be mappings")
        if chunk.get("audio") is None:
            raise ValueError("codec stream chunks require 16 kHz mono audio")
        video = chunk.get("video")
        if video is not None:
            if not isinstance(video, Mapping) or not _CODEC_VIDEO_FIELDS <= video.keys():
                raise ValueError("codec video must contain preprocessed patch fields")
        yield chunk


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
    model_variant: str,
) -> ModelResponse:
    metadata = {
        "replica_id": replica_id,
        "model": request.model or None,
        "finish_reason": finish_reason,
        "token_ids": token_ids,
        "capability": STREAM_CAPABILITY,
        "model_variant": model_variant,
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
