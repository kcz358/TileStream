from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from aero_realtime.eval.models.aero_stream_vllm import StreamSample
from aero_realtime.eval.models.codec_utils import SAMPLE_RATE
from aero_realtime.eval.models.qwen_vllm import (
    QwenVideo,
    QwenVLLMModel,
    subsample_video,
)

IMAGE = "(<image>./</image>)"
AUDIO = "(<audio>./</audio>)"


class MiniCPMOVLLMModel(QwenVLLMModel):
    """MiniCPM-o 4.5 omni inference: per second, its frames then one second of audio."""

    def __init__(
        self, *, system_prompt: str = "", frame_limit: int | None = None, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self._system_prompt = system_prompt
        self._frame_limit = frame_limit

    @property
    def enable_audio(self) -> bool:
        return True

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
        stops = self._tokenizer.convert_tokens_to_ids(["<|tts_eos|>", "<|im_end|>"])
        self._params = SamplingParams(
            max_tokens=self._max_tokens, stop_token_ids=stops, **self._sampling
        )

    def _media(self, sample: StreamSample, second: int) -> tuple[str, list, list]:
        video = sample.codec
        if not isinstance(video, QwenVideo):
            raise TypeError("minicpmo_vllm requires full-frame QwenVideo inputs")
        pts = np.asarray(video.frame_pts)
        text, images, audios = [], [], []
        for start in range(second + 1):
            frames = np.flatnonzero((pts >= start) & (pts < start + 1))
            if not len(frames):
                continue
            for index in frames:
                images.append(Image.fromarray(video.frames[index]))
                text.append(IMAGE)
            if sample.audio is not None:
                segment = sample.audio[start * SAMPLE_RATE : (start + 1) * SAMPLE_RATE]
                audios.append(np.pad(segment, (0, SAMPLE_RATE - len(segment))))
                text.append(AUDIO)
        return "".join(text), images, audios

    def _request(self, sample: StreamSample, second: int, messages: list[dict]) -> dict:
        media, images, audios = self._media(sample, second)
        chat = [{"role": "system", "content": self._system_prompt}]
        for turn, message in enumerate(messages[1:]):
            content = message["content"]
            if isinstance(content, list):
                content = "".join(c["text"] for c in content if c["type"] == "text")
            if turn == 0:
                content = media + content
            chat.append({"role": message["role"], "content": content})
        data = {"image": images}
        if audios:
            data["audio"] = audios
        return {
            "prompt": self._tokenizer.apply_chat_template(
                chat,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self._enable_thinking,
                use_tts_template=bool(audios),
            ),
            "multi_modal_data": data,
        }
