from __future__ import annotations

from typing import Any

import numpy as np

from tilestream.eval.models.tilestream_vllm import StreamSample
from tilestream.eval.models.codec_utils import SAMPLE_RATE
from tilestream.eval.models.qwen_vllm import QwenVideo, QwenVLLMModel, subsample_video


class Qwen3OmniVLLMModel(QwenVLLMModel):
    """Qwen3-Omni thinker inference with independent video and audio inputs."""

    def __init__(
        self, *, enable_audio: bool = True, frame_limit: int | None = None, **kwargs: Any
    ) -> None:
        self._enable_audio = enable_audio
        self._frame_limit = frame_limit
        super().__init__(**kwargs)
        limits = self._config["limit_mm_per_prompt"]
        if isinstance(limits, dict):
            limits = dict(limits)
        else:
            limits = {"video": int(limits), "image": 0}
        if enable_audio:
            limits.setdefault("audio", 1)
        self._config["limit_mm_per_prompt"] = limits

    def preprocess(self, video_path: str, **kwargs: Any) -> QwenVideo:
        return subsample_video(super().preprocess(video_path, **kwargs), self._frame_limit)

    @property
    def enable_audio(self) -> bool:
        return self._enable_audio

    def _ensure_llm(self, concurrency: int) -> None:
        super()._ensure_llm(concurrency)
        if not self._tokenizer.chat_template:
            from transformers import AutoProcessor

            self._tokenizer.chat_template = AutoProcessor.from_pretrained(self.model_path).chat_template

    def _window_content(self) -> list[dict]:
        content = super()._window_content()
        if self.enable_audio:
            content.append({"type": "audio"})
        return content

    def _request(self, sample: StreamSample, second: int, messages: list[dict]) -> dict:
        audio = None
        if self.enable_audio:
            if sample.audio is None:
                raise ValueError("qwen3_omni_vllm requires audio input")
            stop = min(len(sample.audio), (second + 1) * SAMPLE_RATE)
            audio = np.asarray(sample.audio[:stop], dtype=np.float32)

        request = super()._request(sample, second, messages)
        if audio is not None:
            request["multi_modal_data"]["audio"] = (audio, SAMPLE_RATE)
        return request
