from __future__ import annotations

from typing import Any

import numpy as np

from aero_realtime.eval.models.aero_stream_vllm import StreamSample
from aero_realtime.eval.models.qwen_vllm import (
    QwenVideo,
    QwenVLLMModel,
    subsample_video,
)


class InternVLVLLMModel(QwenVLLMModel):
    """InternVL video inference; vLLM resizes each frame to one 448px tile."""

    def __init__(self, *, frame_limit: int | None = None, **kwargs: Any) -> None:
        super().__init__(enable_thinking=False, **kwargs)
        self._frame_limit = frame_limit

    def preprocess(self, video_path: str, **kwargs: Any) -> QwenVideo:
        return subsample_video(super().preprocess(video_path, **kwargs), self._frame_limit)

    def _ensure_llm(self, concurrency: int) -> None:
        if self._llm is not None:
            return
        from vllm import LLM, SamplingParams

        config = self._config
        kwargs = {
            "model": self.model_path,
            "trust_remote_code": True,
            "tensor_parallel_size": config["tensor_parallel_size"],
            "max_model_len": config["max_model_len"],
            "gpu_memory_utilization": config["gpu_memory_utilization"],
            "enforce_eager": config["enforce_eager"],
            "max_num_seqs": config["max_num_seqs"] or concurrency,
            "limit_mm_per_prompt": config["limit_mm_per_prompt"],
            **config["engine_kwargs"],
        }
        if config["max_num_batched_tokens"] is not None:
            kwargs["max_num_batched_tokens"] = config["max_num_batched_tokens"]
        self._llm = LLM(**kwargs)
        self._tokenizer = self._llm.get_tokenizer()
        self._params = SamplingParams(max_tokens=self._max_tokens, **self._sampling)

    def _request(self, sample: StreamSample, second: int, messages: list[dict]) -> dict:
        video = sample.codec
        if not isinstance(video, QwenVideo):
            raise TypeError("internvl_vllm requires full-frame QwenVideo inputs")
        count = int(np.searchsorted(video.frame_pts, second + 1, side="left"))
        return {
            "prompt": self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ),
            "multi_modal_data": {"video": video.frames[:count]},
        }
