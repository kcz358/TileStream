# coding=utf-8
"""Aero Realtime Stream resumable inference for evaluation.

One window equals one second. The causal token layout matches training and the
``stream_streaming.py`` reference under
``vllm/examples/generate/multimodal/aero_realtime``::

    [video blocks][audio x25][text][decision (+ content)]

The first ``start_second`` windows are prefill only and forced to ``rt_pad``.
From ``start_second`` on, each sample is driven as one resumable
``AsyncLLM.generate`` request: every window appends only its new audio, video,
and text, and the engine reuses the request's KV cache. Samples run concurrently
and are continuous-batched by the engine. Decision (one token) and body (rate
tokens) are separate streaming chunks with their own sampling parameters.

The model owns sampling parameters; tasks only describe media and the per-second
text schedule through :class:`StreamSample`.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import torch

from aero_realtime.eval.models.codec_utils import (
    SAMPLE_RATE,
    CodecVideo,
    load_cached_audio,
    load_cached_codec_video,
    load_video_audio,
    preprocess_codec_video,
)

TextHook: Callable[[int, "dict[int, str]"], str]
DoneHook: Callable[[int, "dict[int, str]"], bool]


def progress(iterable=None, *, total: int | None = None, desc: str = ""):
    """Wrap ``iterable`` in a tqdm bar prefixed with the data-parallel rank.

    When ``iterable`` is ``None`` a manual bar is returned; callers advance it
    with ``update`` and ``close`` it themselves.
    """
    import os

    from tqdm import tqdm

    rank = os.environ.get("RANK")
    world_size = int(os.environ.get("WORLD_SIZE", "1") or "1")
    prefix = f"[rank {rank}] " if world_size > 1 and rank is not None else ""
    return tqdm(iterable, total=total, desc=f"{prefix}{desc}", dynamic_ncols=True, leave=False)


def _extend_rope_cache(config, max_position_embeddings: int):
    config.get_text_config().max_position_embeddings = max_position_embeddings
    return config


@dataclass
class StreamSample:
    """One sample to run through the stream model.

    ``text_at(second, texts)`` returns the user text injected at that second;
    ``texts`` maps every already-processed second to its decoded output (empty
    string when silent). ``done_at`` optionally stops the sample early once it
    returns true for the just-finished second.
    """

    codec: CodecVideo
    audio: np.ndarray | None
    text_at: TextHook
    total_windows: int
    start_second: int = 0
    done_at: DoneHook | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamSampleOutput:
    texts: dict[int, str]
    tokens: dict[int, list[int]]
    payload: dict[str, Any] = field(default_factory=dict)


def _window_prompt(tokenizer, video_blocks: int, audio: bool, text: str) -> list[int]:
    ids: list[int] = []
    if video_blocks:
        ids.extend(
            tokenizer.encode(
                "<|vision_start|><|video_pad|><|vision_end|>",
                add_special_tokens=False,
            )
        )
    if audio:
        ids.extend(
            tokenizer.encode(
                "<|audio_start|><|audio_pad|><|audio_end|>",
                add_special_tokens=False,
            )
        )
    if text:
        ids.extend(tokenizer.encode(text, add_special_tokens=False))
    return ids


def _format_window(tokenizer, token_ids: list[int], config) -> str:
    if not token_ids or token_ids[0] == config.rt_pad_token_index:
        return ""
    rates = {
        config.rt_13hz_token_index: 13,
        config.rt_25hz_token_index: 25,
    }
    rate = rates.get(token_ids[0])
    if rate is None:
        return tokenizer.decode(token_ids, skip_special_tokens=True)
    content = token_ids[1 : rate + 1]
    content = [token for token in content if token != config.rt_fill_token_index]
    return tokenizer.decode(content, skip_special_tokens=True)


def _batch_video(items: list[dict]) -> dict[str, object]:
    data = {key: torch.cat([item[key] for item in items]) for key in items[0]}
    for key in ("video_num_patches", "video_num_frames"):
        data[key] = torch.tensor([int(item[key].sum()) for item in items])
    return data


@dataclass
class _RunState:
    sample: StreamSample
    frame_cursor: int = 0
    carry: list[int] = field(default_factory=list)
    texts: dict[int, str] = field(default_factory=dict)
    tokens: dict[int, list[int]] = field(default_factory=dict)

    def take_window_media(self, second: int, config) -> tuple[dict | None, int]:
        codec = self.sample.codec
        first = self.frame_cursor
        while (
            self.frame_cursor < len(codec.frame_pts)
            and codec.frame_pts[self.frame_cursor] < second + 1
        ):
            self.frame_cursor += 1
        video = codec.items(first, self.frame_cursor) if self.frame_cursor > first else None
        blocks = (
            int(video["video_num_patches"].sum()) // config.codec_block_size**2
            if video is not None
            else 0
        )
        if not blocks:
            video = None
        return video, blocks

    def audio_segment(self, second: int) -> np.ndarray:
        start = second * SAMPLE_RATE
        segment = self.sample.audio[start : start + SAMPLE_RATE]
        if len(segment) < SAMPLE_RATE:
            segment = np.pad(segment, (0, SAMPLE_RATE - len(segment)))
        return segment


class AeroStreamModel:
    """Resumable Aero Realtime Stream inference over one vLLM ``AsyncLLM``."""

    def __init__(
        self,
        *,
        model: str,
        tensor_parallel_size: int = 1,
        max_model_len: int = 32768,
        gpu_memory_utilization: float = 0.8,
        max_num_seqs: int | None = None,
        enforce_eager: bool = True,
        limit_mm_per_prompt: int = 4096,
        max_num_batched_tokens: int | None = None,
        mrope_max_position_embeddings: int = 524288,
        engine_kwargs: dict[str, Any] | None = None,
        temperature: float = 0.0,
        top_k: int = 50,
        top_p: float = 0.95,
        codec: dict[str, Any] | None = None,
        codec_cache_root: str | None = None,
        recent_video: dict[str, Any] | None = None,
    ) -> None:
        self._config = {
            "model": model,
            "tensor_parallel_size": tensor_parallel_size,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_num_seqs": max_num_seqs,
            "enforce_eager": enforce_eager,
            "limit_mm_per_prompt": limit_mm_per_prompt,
            "max_num_batched_tokens": max_num_batched_tokens,
            "mrope_max_position_embeddings": mrope_max_position_embeddings,
            "engine_kwargs": dict(engine_kwargs or {}),
        }
        self._sampling = {
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
        }
        self.codec_config = dict(codec or {})
        self.codec_cache_root = codec_cache_root
        recent = {
            "enabled": False, "seconds": 1.0, "frames": 4, "fps": None,
            **(recent_video or {}),
        }
        self.recent_video_enabled = bool(recent["enabled"])
        self.recent_video_seconds = float(recent["seconds"])
        if (
            not math.isfinite(self.recent_video_seconds)
            or self.recent_video_seconds <= 0
        ):
            raise ValueError("recent_video.seconds must be finite and positive")
        if (
            not isinstance(recent["frames"], int)
            or isinstance(recent["frames"], bool)
            or recent["frames"] < 1
        ):
            raise ValueError("recent_video.frames must be a positive integer")
        self.recent_video_frames = recent["frames"]
        self.recent_video_fps = float(recent["fps"]) if recent["fps"] is not None else None
        if self.recent_video_fps is not None and (
            not math.isfinite(self.recent_video_fps) or self.recent_video_fps <= 0
        ):
            raise ValueError("recent_video.fps must be finite and positive")
        self._loop: asyncio.AbstractEventLoop | None = None
        self._engine = None
        self._tokenizer = None
        self._hf_config = None
        self._rates: dict[int, int] = {}

    @property
    def model_path(self) -> str:
        return self._config["model"]

    @property
    def max_num_seqs(self) -> int | None:
        return self._config["max_num_seqs"]

    @cached_property
    def enable_audio(self) -> bool:
        from vllm.transformers_utils.config import get_config

        return get_config(self.model_path, trust_remote_code=False).enable_audio

    def video_duration(self, video_path: str) -> float:
        import av

        with av.open(video_path) as container:
            stream = container.streams.video[0]
            if stream.duration is not None:
                return float(stream.duration * stream.time_base)
            return float(container.duration or 0) / av.time_base

    def _ensure_engine(self, concurrency: int) -> None:
        """Create the engine once on a persistent loop so KV state survives calls."""
        if self._engine is not None:
            return
        if self._loop is None:
            self._loop = asyncio.new_event_loop()
        self._loop.run_until_complete(self._create_engine(concurrency))

    async def _create_engine(self, concurrency: int) -> None:
        from functools import partial

        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        config = self._config
        limit = config["limit_mm_per_prompt"]
        mm_limits = {"video": limit}
        if self.enable_audio:
            mm_limits["audio"] = limit
        kwargs: dict[str, Any] = {
            "model": config["model"],
            "enforce_eager": config["enforce_eager"],
            "max_model_len": config["max_model_len"],
            "max_num_seqs": config["max_num_seqs"] or max(1, concurrency),
            "gpu_memory_utilization": config["gpu_memory_utilization"],
            "tensor_parallel_size": config["tensor_parallel_size"],
            "limit_mm_per_prompt": mm_limits,
            "mm_processor_cache_gb": 0,
            "enable_mm_embeds": True,
            "async_scheduling": False,
            "hf_overrides": partial(
                _extend_rope_cache,
                max_position_embeddings=config["mrope_max_position_embeddings"],
            ),
        }
        if config["max_num_batched_tokens"] is not None:
            kwargs["max_num_batched_tokens"] = config["max_num_batched_tokens"]
        kwargs.update(config["engine_kwargs"])
        self._engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**kwargs))
        self._tokenizer = self._engine.tokenizer
        self._hf_config = self._engine.model_config.hf_config
        self._rates = {
            self._hf_config.rt_13hz_token_index: 13,
            self._hf_config.rt_25hz_token_index: 25,
        }

    def preprocess(
        self,
        video_path: str,
        *,
        max_duration: float | None = None,
        video_end: float | None = None,
    ) -> CodecVideo:
        if self.recent_video_enabled and video_end is not None:
            if not math.isfinite(video_end) or video_end <= 0:
                raise ValueError("video_end must be finite and positive")
            end = min(video_end, self.video_duration(video_path))
            if max_duration is not None:
                if not math.isfinite(max_duration) or max_duration <= 0:
                    raise ValueError("max_duration must be finite and positive")
                end = min(end, max_duration)
            return preprocess_codec_video(
                video_path,
                codec_config=self.codec_config,
                start=max(0.0, end - self.recent_video_seconds),
                end=end,
                num_frames=self.recent_video_frames,
                sample_fps=self.recent_video_fps,
            )
        if self.codec_cache_root and max_duration is None:
            cached = load_cached_codec_video(
                video_path,
                codec_config=self.codec_config,
                cache_root=self.codec_cache_root,
            )
            if cached is not None:
                return cached
        return preprocess_codec_video(
            video_path, codec_config=self.codec_config, max_duration=max_duration
        )

    def load_audio(self, video_path: str) -> np.ndarray | None:
        if not self.enable_audio:
            return None
        if self.codec_cache_root:
            cached = load_cached_audio(
                video_path,
                codec_config=self.codec_config,
                cache_root=self.codec_cache_root,
            )
            if cached is not None:
                return cached
        return load_video_audio(video_path)

    async def _stream_inputs(self, state, index, decision_params, body_params, feedback):
        """Yield one resumable input chunk per decision / body step.

        Prefill windows (``second < start_second``) are folded into the first
        generated chunk, matching the ``stream_streaming.py`` reference. After the
        request's last sampled token is re-sent each step because the scheduler has
        not yet computed its KV; ``carry`` bridges that across windows.
        """
        from vllm.engine.protocol import StreamingInput
        from vllm.inputs import TokensPrompt

        tokenizer = self._tokenizer
        config = self._hf_config
        sample = state.sample
        enable_audio = config.enable_audio

        prefill_ids: list[int] = []
        prefill_audio: list[np.ndarray] = []
        prefill_video: list[dict] = []
        for second in range(min(sample.start_second, sample.total_windows)):
            video, blocks = state.take_window_media(second, config)
            text = sample.text_at(second, dict(state.texts))
            prefill_ids.extend(_window_prompt(tokenizer, blocks, enable_audio, text))
            prefill_ids.append(config.rt_pad_token_index)
            if enable_audio:
                prefill_audio.append(state.audio_segment(second))
            if video is not None:
                prefill_video.append(video)

        for second in range(sample.start_second, sample.total_windows):
            video, blocks = state.take_window_media(second, config)
            segment = state.audio_segment(second) if enable_audio else None
            text = sample.text_at(second, dict(state.texts))
            window_ids = _window_prompt(tokenizer, blocks, enable_audio, text)

            if second == sample.start_second and prefill_ids:
                video_items = prefill_video + ([video] if video is not None else [])
                mm_data: dict[str, object] = {}
                if enable_audio:
                    mm_data["audio"] = prefill_audio + [segment]
                if video_items:
                    mm_data["video"] = _batch_video(video_items)
                prompt_id_list = prefill_ids + state.carry + window_ids
                prefill_ids, prefill_audio, prefill_video = [], [], []
            else:
                mm_data = {"audio": [segment]} if enable_audio else {}
                if video is not None:
                    mm_data["video"] = _batch_video([video])
                prompt_id_list = state.carry + window_ids
            state.carry = []

            yield StreamingInput(
                prompt=TokensPrompt(
                    prompt_token_ids=prompt_id_list,
                    multi_modal_data=mm_data,
                ),
                sampling_params=decision_params,
            )
            decision = await feedback.get()
            if len(decision) != 1:
                raise RuntimeError(f"Expected one decision token, got {decision}")

            window_tokens = decision.copy()
            rate = self._rates.get(decision[0])
            if rate is not None:
                body: list[int] = []
                yield StreamingInput(
                    prompt=TokensPrompt(prompt_token_ids=decision),
                    sampling_params=body_params(rate),
                )
                generated = await feedback.get()
                if tokenizer.eos_token_id in generated:
                    generated = generated[: generated.index(tokenizer.eos_token_id)]
                body.extend(generated[:rate])
                window_tokens += body
                window_tokens += [config.rt_fill_token_index] * (rate - len(body))
                window_tokens.append(tokenizer.eos_token_id)
                if len(body) == rate:
                    state.carry = body[-1:] + [tokenizer.eos_token_id]
                else:
                    state.carry = window_tokens[-(rate - len(body) + 1) :]
            else:
                state.carry = decision

            state.tokens[second] = window_tokens
            state.texts[second] = _format_window(tokenizer, window_tokens, config)
            if sample.done_at is not None and sample.done_at(second, dict(state.texts)):
                return

    async def _drive(self, state, index, decision_params, body_params, bar):
        import uuid

        feedback: asyncio.Queue[list[int]] = asyncio.Queue()
        generated: list[int] = []
        async for output in self._engine.generate(
            self._stream_inputs(state, index, decision_params, body_params, feedback),
            decision_params,
            f"aero-stream-{index}-{uuid.uuid4()}",
        ):
            if not output.outputs:
                continue
            completion = output.outputs[0]
            generated.extend(completion.token_ids)
            if completion.finish_reason is not None:
                feedback.put_nowait(generated)
                generated = []
        if bar is not None:
            bar.update(1)

    async def _generate(self, states: list[_RunState]) -> None:
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        decision_params = SamplingParams(
            max_tokens=1,
            allowed_token_ids=[
                # self._hf_config.rt_pad_token_index,
                self._hf_config.rt_13hz_token_index,
                self._hf_config.rt_25hz_token_index,
            ],
            output_kind=RequestOutputKind.DELTA,
            skip_clone=True,
            **self._sampling,
        )
        def body_params(max_tokens: int) -> SamplingParams:
            return SamplingParams(
                max_tokens=max_tokens,
                output_kind=RequestOutputKind.DELTA,
                skip_clone=True,
                **self._sampling,
            )

        bar = progress(total=len(states), desc="stream")
        await asyncio.gather(
            *(
                self._drive(state, index, decision_params, body_params, bar)
                for index, state in enumerate(states)
            )
        )
        bar.close()

    def generate(self, samples: list[StreamSample]) -> list[StreamSampleOutput]:
        if not samples:
            return []
        states = [_RunState(sample) for sample in samples]
        self._ensure_engine(len(states))
        assert self._loop is not None and self._engine is not None
        self._loop.run_until_complete(self._generate(states))
        return [
            StreamSampleOutput(
                texts=state.texts,
                tokens=state.tokens,
                payload=state.sample.payload,
            )
            for state in states
        ]

    def close(self) -> None:
        """Shut the engine down and drop its loop.

        Called between tasks so a fresh engine (model, KV blocks) is built for
        the next task instead of leaking the previous one's GPU memory.
        """
        if self._engine is not None:
            try:
                self._engine.shutdown()
            finally:
                self._engine = None
        if self._loop is not None:
            self._loop.close()
            self._loop = None
        self._tokenizer = None
        self._hf_config = None
