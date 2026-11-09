from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from aero_realtime.eval.models.aero_stream_vllm import (
    AeroStreamModel,
    _format_window,
    _window_prompt,
)
from aero_realtime.eval.models.codec_utils import SAMPLE_RATE, CodecVideo


@dataclass
class Window:
    second: int
    video: CodecVideo | None
    audio: np.ndarray
    capture_end: float
    codec_seconds: float = 0.0
    text: str = ""


class OnlineModel(AeroStreamModel):
    async def start(self) -> None:
        await self._create_engine(self.max_num_seqs or 1)
        if self._hf_config.model_type != "aero_realtime_stream":
            raise ValueError(
                "Online inference requires an aero_realtime_stream checkpoint"
            )
        if not self._rates or self._hf_config.rt_pad_token_index is None:
            raise ValueError("The checkpoint must define silence and text-rate tokens")

    async def shutdown(self) -> None:
        if self._engine is not None:
            handler = self._engine.output_handler
            self._engine.shutdown()
            if handler is not None:
                await asyncio.gather(handler, return_exceptions=True)
            self._engine = None


EventSink = Callable[[dict[str, Any]], Awaitable[None]]


class StreamSession:
    def __init__(self, model: OnlineModel, emit: EventSink) -> None:
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        self.model = model
        self.emit = emit
        self.request_id = f"aero-online-{uuid.uuid4().hex}"
        self.config = model._hf_config
        self.tokenizer = model._tokenizer
        self.rates = model._rates
        self.max_model_len = model._engine.model_config.max_model_len
        self.context_tokens = 0
        self.processed_windows = 0
        self.reason = "input_done"
        self._carry: list[int] = []
        self._feedback: asyncio.Queue[list[int]] = asyncio.Queue()
        self._phase = "decision"
        self._window: Window | None = None
        self._pending_text: list[str] = []
        self._decision_params = SamplingParams(
            max_tokens=1,
            allowed_token_ids=[self.config.rt_pad_token_index, *self.rates],
            output_kind=RequestOutputKind.DELTA,
            skip_special_tokens=True,
            skip_clone=True,
            **model._sampling,
        )

    def add_text(self, text: str) -> None:
        if not isinstance(text, str) or not text.strip() or len(text) > 16384:
            raise ValueError("Text must contain 1 to 16384 characters")
        if len(self._pending_text) >= 16:
            raise ValueError("Too many pending text messages")
        self._pending_text.append(text)

    async def _render(self, ids: list[int], media: dict | None = None) -> dict:
        from vllm.inputs import TokensPrompt
        from vllm.renderers.inputs.preprocess import parse_model_prompt

        prompt = TokensPrompt(prompt_token_ids=ids, multi_modal_data=media or {})
        parsed = parse_model_prompt(self.model._engine.model_config, prompt)
        (engine_input,) = await self.model._engine.renderer.render_cmpl_async([parsed])
        return engine_input

    async def _inputs(self, windows: AsyncIterator[Window]):
        from vllm.engine.protocol import StreamingInput
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        async for window in windows:
            if window.second != self.processed_windows:
                raise ValueError("Windows must be consecutive and start at second zero")
            audio = np.asarray(window.audio)
            if audio.shape != (SAMPLE_RATE,) or not np.isfinite(audio).all():
                raise ValueError(
                    "Each audio window must contain 16000 finite mono samples"
                )
            media: dict[str, Any] = {}
            if self.config.enable_audio:
                media["audio"] = [audio]
            blocks = 0
            if window.video is not None:
                blocks = (
                    sum(window.video.frame_patch_counts)
                    // self.config.codec_block_size**2
                )
                if blocks:
                    media["video"] = window.video.items(0, len(window.video.frame_pts))
            text = " ".join([window.text, *self._pending_text]).strip()
            self._pending_text.clear()
            ids = _window_prompt(self.tokenizer, blocks, self.config.enable_audio, text)
            prepared = await self._render(self._carry + ids, media)
            input_tokens = len(prepared["prompt_token_ids"]) - len(self._carry)
            # Reserve the largest decision/body plus its forced terminal EOS.
            required = self.context_tokens + input_tokens + max(self.rates.values()) + 2
            if required > self.max_model_len:
                self.reason = "context_limit"
                await self.emit(
                    {
                        "type": "input.stopped",
                        "reason": self.reason,
                        "second": window.second,
                        "context_tokens": self.context_tokens,
                        "required_tokens": required,
                        "max_model_len": self.max_model_len,
                    }
                )
                return

            self._window = window
            self._phase = "decision"
            started = time.perf_counter()
            await self.emit(
                {
                    "type": "window.started",
                    "second": window.second,
                    "input_tokens": input_tokens,
                    "video_blocks": blocks,
                    "codec_seconds": window.codec_seconds,
                }
            )
            yield StreamingInput(prompt=prepared, sampling_params=self._decision_params)
            decision = await self._feedback.get()
            if (
                len(decision) != 1
                or decision[0] not in self._decision_params.allowed_token_ids
            ):
                raise RuntimeError(f"Invalid decision tokens: {decision}")
            rate = self.rates.get(decision[0], 0)
            decision_seconds = time.perf_counter() - started
            tokens = list(decision)
            await self.emit(
                {
                    "type": "window.decision",
                    "second": window.second,
                    "decision_token": decision[0],
                    "speaking": bool(rate),
                    "rate": rate,
                }
            )
            if rate:
                self._phase = "body"
                params = SamplingParams(
                    max_tokens=rate,
                    output_kind=RequestOutputKind.DELTA,
                    skip_special_tokens=True,
                    skip_clone=True,
                    **self.model._sampling,
                )
                yield StreamingInput(
                    prompt=await self._render(decision), sampling_params=params
                )
                generated = await self._feedback.get()
                eos = self.tokenizer.eos_token_id
                if eos in generated:
                    generated = generated[: generated.index(eos)]
                body = generated[:rate]
                tokens += (
                    body
                    + [self.config.rt_fill_token_index] * (rate - len(body))
                    + [eos]
                )
                self._carry = (
                    body[-1:] + [eos]
                    if len(body) == rate
                    else tokens[-(rate - len(body) + 1) :]
                )
            else:
                self._carry = decision
            self.context_tokens += input_tokens + len(tokens)
            self.processed_windows += 1
            now = time.perf_counter()
            await self.emit(
                {
                    "type": "window.done",
                    "second": window.second,
                    "text": _format_window(self.tokenizer, tokens, self.config),
                    "token_ids": tokens,
                    "context_tokens": self.context_tokens,
                    "max_model_len": self.max_model_len,
                    "speaking": bool(rate),
                    "decision_seconds": decision_seconds,
                    "inference_seconds": now - started,
                    "lag_seconds": max(0.0, now - window.capture_end),
                }
            )

    async def run(self, windows: AsyncIterator[Window]) -> None:
        generated: list[int] = []
        try:
            async for output in self.model._engine.generate(
                self._inputs(windows),
                self._decision_params,
                self.request_id,
            ):
                if not output.outputs:
                    continue
                completion = output.outputs[0]
                generated.extend(completion.token_ids)
                if self._phase == "body" and completion.text:
                    await self.emit(
                        {
                            "type": "response.text.delta",
                            "second": self._window.second,
                            "delta": completion.text,
                        }
                    )
                if completion.finish_reason is not None:
                    self._feedback.put_nowait(generated)
                    generated = []
            await self.emit(
                {
                    "type": "session.done",
                    "reason": self.reason,
                    "windows": self.processed_windows,
                    "context_tokens": self.context_tokens,
                    "max_model_len": self.max_model_len,
                }
            )
        finally:
            await self.model._engine.abort(self.request_id)
