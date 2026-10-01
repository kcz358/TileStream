# coding=utf-8
"""Aero Realtime Stream offline batched inference for evaluation.

One window equals one second. The causal token layout matches training and the
``stream_offline.py`` reference under
``vllm/examples/generate/multimodal/aero_realtime``::

    [video blocks][audio x25][text][decision (+ content)]

The first ``start_second`` windows are prefill only and forced to ``rt_pad``.
From ``start_second`` on, every active sample is advanced one window at a time,
and all samples are batched into a single ``LLM.generate`` call per second.
Decision (one token) and body (rate tokens) are separate generate calls with
their own sampling parameters.

The model owns sampling parameters; tasks only describe media and the per-second
text schedule through :class:`StreamSample`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from aero_realtime.eval.models.codec_utils import (
    SAMPLE_RATE,
    CodecVideo,
    load_video_audio,
    preprocess_codec_video,
)

TextHook: Callable[[int, "dict[int, str]"], str]
DoneHook: Callable[[int, "dict[int, str]"], bool]


def progress(iterable, *, total: int | None = None, desc: str = ""):
    """Wrap ``iterable`` in a tqdm bar prefixed with the data-parallel rank."""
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
    audio: np.ndarray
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
    history_ids: list[int] = field(default_factory=list)
    audio_items: list[np.ndarray] = field(default_factory=list)
    video_items: list[dict] = field(default_factory=list)
    texts: dict[int, str] = field(default_factory=dict)
    tokens: dict[int, list[int]] = field(default_factory=dict)
    active: bool = True

    def mm_data(self) -> dict[str, object]:
        data: dict[str, object] = {"audio": list(self.audio_items)}
        if self.video_items:
            data["video"] = _batch_video(self.video_items)
        return data

    def advance_window(self, second: int, tokenizer, config):
        first = self.frame_cursor
        while (
            self.frame_cursor < len(self.sample.codec.frame_pts)
            and self.sample.codec.frame_pts[self.frame_cursor] < second + 1
        ):
            self.frame_cursor += 1
        video = (
            self.sample.codec.items(first, self.frame_cursor)
            if self.frame_cursor > first
            else None
        )
        blocks = (
            int(video["video_num_patches"].sum()) // config.codec_block_size**2
            if video is not None
            else 0
        )
        if not blocks:
            video = None
        start = second * SAMPLE_RATE
        segment = self.sample.audio[start : start + SAMPLE_RATE]
        if len(segment) < SAMPLE_RATE:
            segment = np.pad(segment, (0, SAMPLE_RATE - len(segment)))
        text = self.sample.text_at(second, dict(self.texts))
        window_ids = _window_prompt(tokenizer, blocks, True, text)
        self.audio_items.append(segment)
        if video is not None:
            self.video_items.append(video)
        return window_ids, blocks


class AeroStreamModel:
    """Offline grouped Aero Realtime Stream inference over one vLLM ``LLM``."""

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
        self._llm = None
        self._tokenizer = None
        self._hf_config = None
        self._rates: dict[int, int] = {}

    @property
    def model_path(self) -> str:
        return self._config["model"]

    @property
    def max_num_seqs(self) -> int | None:
        return self._config["max_num_seqs"]

    def _ensure_engine(self):
        if self._llm is not None:
            return
        from functools import partial

        from vllm import LLM

        config = self._config
        limit = config["limit_mm_per_prompt"]
        kwargs: dict[str, Any] = {
            "model": config["model"],
            "enforce_eager": config["enforce_eager"],
            "max_model_len": config["max_model_len"],
            "max_num_seqs": config["max_num_seqs"] or 1,
            "gpu_memory_utilization": config["gpu_memory_utilization"],
            "tensor_parallel_size": config["tensor_parallel_size"],
            "limit_mm_per_prompt": {"video": limit, "audio": limit},
            "mm_processor_cache_gb": 0,
            "enable_mm_embeds": True,
            "hf_overrides": partial(
                _extend_rope_cache,
                max_position_embeddings=config["mrope_max_position_embeddings"],
            ),
        }
        if config["max_num_batched_tokens"] is not None:
            kwargs["max_num_batched_tokens"] = config["max_num_batched_tokens"]
        kwargs.update(config["engine_kwargs"])
        self._llm = LLM(**kwargs)
        self._tokenizer = self._llm.get_tokenizer()
        self._hf_config = self._llm.model_config.hf_config
        self._rates = {
            self._hf_config.rt_13hz_token_index: 13,
            self._hf_config.rt_25hz_token_index: 25,
        }

    def preprocess(self, video_path: str, *, max_duration: float | None = None) -> CodecVideo:
        return preprocess_codec_video(
            video_path, codec_config=self.codec_config, max_duration=max_duration
        )

    def load_audio(self, video_path: str) -> np.ndarray:
        return load_video_audio(video_path)

    def generate(self, samples: list[StreamSample]) -> list[StreamSampleOutput]:
        if not samples:
            return []
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        self._ensure_engine()
        assert self._llm is not None and self._tokenizer is not None
        tokenizer, hf_config = self._tokenizer, self._hf_config
        states = [_RunState(sample) for sample in samples]
        max_windows = max(state.sample.total_windows for state in states)

        decision_params = SamplingParams(
            max_tokens=1,
            allowed_token_ids=[
                hf_config.rt_pad_token_index,
                hf_config.rt_13hz_token_index,
                hf_config.rt_25hz_token_index,
            ],
            **self._sampling,
        )

        for state in progress(states, total=len(states), desc="prefill"):
            prefill_seconds = min(state.sample.start_second, state.sample.total_windows)
            for second in range(prefill_seconds):
                window_ids, _ = state.advance_window(second, tokenizer, hf_config)
                state.history_ids.extend(window_ids)
                state.history_ids.append(hf_config.rt_pad_token_index)

        loop_start = min(s.sample.start_second for s in states)
        for second in progress(range(loop_start, max_windows), total=max_windows - loop_start, desc="stream"):
            active = [
                state
                for state in states
                if state.active and state.sample.start_second <= second < state.sample.total_windows
            ]
            if not active:
                continue

            windows = []
            decision_prompts = []
            for state in active:
                window_ids, blocks = state.advance_window(second, tokenizer, hf_config)
                base = list(state.history_ids)
                windows.append({"state": state, "base": base, "ids": window_ids, "blocks": blocks})
                decision_prompts.append(
                    TokensPrompt(
                        prompt_token_ids=base + window_ids,
                        multi_modal_data=state.mm_data(),
                    )
                )

            decisions = self._llm.generate(decision_prompts, decision_params, use_tqdm=False)
            body_prompts = []
            body_params = []
            body_jobs = []
            for window, output in zip(windows, decisions):
                decision = list(output.outputs[0].token_ids)
                if len(decision) != 1:
                    raise RuntimeError(f"Expected one decision token, got {decision}")
                rate = self._rates.get(decision[0])
                window["decision"] = decision
                window["rate"] = rate
                if rate is None:
                    continue
                body_prompts.append(
                    TokensPrompt(
                        prompt_token_ids=window["base"] + window["ids"] + decision,
                        multi_modal_data=window["state"].mm_data(),
                    )
                )
                body_params.append(SamplingParams(max_tokens=rate, **self._sampling))
                body_jobs.append(window)

            bodies = (
                self._llm.generate(body_prompts, body_params, use_tqdm=False)
                if body_prompts
                else []
            )
            for window, output in zip(body_jobs, bodies):
                rate = window["rate"]
                body = list(output.outputs[0].token_ids)
                if tokenizer.eos_token_id in body:
                    body = body[: body.index(tokenizer.eos_token_id)]
                window["body"] = body[:rate]

            for window in windows:
                state = window["state"]
                decision = window["decision"]
                rate = window["rate"]
                if rate is None:
                    window_tokens = decision
                else:
                    body = window.get("body", [])
                    window_tokens = (
                        decision
                        + body
                        + [hf_config.rt_fill_token_index] * (rate - len(body))
                        + [tokenizer.eos_token_id]
                    )
                state.history_ids = window["base"] + window["ids"] + window_tokens
                state.tokens[second] = window_tokens
                state.texts[second] = _format_window(tokenizer, window_tokens, hf_config)
                if state.sample.done_at is not None and state.sample.done_at(second, dict(state.texts)):
                    state.active = False

        return [
            StreamSampleOutput(texts=state.texts, tokens=state.tokens, payload=state.sample.payload)
            for state in states
        ]
