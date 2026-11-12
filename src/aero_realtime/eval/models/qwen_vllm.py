from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import av
import numpy as np

from aero_realtime.eval.models.aero_stream_vllm import (
    AeroStreamModel,
    StreamSample,
    StreamSampleOutput,
)


@dataclass
class QwenVideo:
    frames: np.ndarray
    frame_pts: list[float]
    metadata: dict[str, Any]


def subsample_video(video: QwenVideo, limit: int | None) -> QwenVideo:
    """Keep at most ``limit`` frames, uniformly spaced over the decoded ones."""
    total = len(video.frame_pts)
    if limit is None or total <= limit:
        return video
    keep = np.linspace(0, total - 1, limit).round().astype(int)
    return QwenVideo(
        frames=video.frames[keep],
        frame_pts=[video.frame_pts[i] for i in keep],
        metadata={
            **video.metadata,
            "frames_indices": [video.metadata["frames_indices"][i] for i in keep],
        },
    )


class QwenVLLMModel(AeroStreamModel):
    """Native Qwen video inference over the existing stream task interface."""

    def __init__(
        self,
        *,
        max_tokens: int = 128,
        enable_thinking: bool = False,
        **kwargs: Any,
    ) -> None:
        codec = dict(kwargs.pop("codec", None) or {})
        if codec.get("mode", "full") != "full":
            raise ValueError("qwen_vllm requires codec.mode=full")
        super().__init__(codec={**codec, "mode": "full"}, **kwargs)
        self._max_tokens = max_tokens
        self._enable_thinking = enable_thinking
        self._llm = None

    @property
    def enable_audio(self) -> bool:
        return False

    def preprocess(self, video_path: str, **kwargs: Any) -> QwenVideo:
        video = super().preprocess(video_path, **kwargs)
        height, width = video.source_grid_hw[0]
        patch = video.patches.shape[-1]
        frames = (
            video.patches[:, 0]
            .reshape(
                len(video.frame_pts), height // 2, width // 2, 2, 2, 3, patch, patch
            )
            .permute(0, 1, 3, 6, 2, 4, 7, 5)
            .reshape(len(video.frame_pts), height * patch, width * patch, 3)
            .numpy()
        )
        with av.open(video_path) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate)
            total_frames = stream.frames or math.ceil(
                self.video_duration(video_path) * fps
            )
        return QwenVideo(
            frames=frames,
            frame_pts=video.frame_pts,
            metadata={
                "fps": fps,
                "frames_indices": [round(time * fps) for time in video.frame_pts],
                "total_num_frames": total_frames,
                "do_sample_frames": False,
            },
        )

    def _ensure_llm(self, concurrency: int) -> None:
        if self._llm is not None:
            return
        from vllm import LLM, SamplingParams

        config = self._config
        kwargs = {
            "model": self.model_path,
            "tensor_parallel_size": config["tensor_parallel_size"],
            "max_model_len": config["max_model_len"],
            "gpu_memory_utilization": config["gpu_memory_utilization"],
            "enforce_eager": config["enforce_eager"],
            "max_num_seqs": config["max_num_seqs"] or concurrency,
            "limit_mm_per_prompt": config["limit_mm_per_prompt"],
            "mm_processor_kwargs": {"do_resize": False, "do_sample_frames": False},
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
            raise TypeError("qwen_vllm requires QwenVideo inputs")
        count = int(np.searchsorted(video.frame_pts, second + 1, side="left"))
        metadata = {
            **video.metadata,
            "frames_indices": video.metadata["frames_indices"][:count],
        }
        return {
            "prompt": self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self._enable_thinking,
            ),
            "multi_modal_data": {"video": (video.frames[:count], metadata)},
            "mm_processor_kwargs": {"do_resize": False, "do_sample_frames": False},
        }

    def _window_content(self) -> list[dict]:
        return [{"type": "video"}]

    def generate(self, samples: list[StreamSample]) -> list[StreamSampleOutput]:
        if not samples:
            return []
        self._ensure_llm(len(samples))
        outputs = [
            StreamSampleOutput(texts={}, tokens={}, payload=s.payload) for s in samples
        ]
        messages = [
            [{"role": "system", "content": "You are a helpful assistant."}]
            for _ in samples
        ]
        cursors = [sample.start_second for sample in samples]
        active = set(range(len(samples)))
        while active:
            requests, pending = [], []
            for index in sorted(active):
                sample, output = samples[index], outputs[index]
                while cursors[index] < sample.total_windows:
                    second = cursors[index]
                    text = sample.text_at(second, output.texts)
                    cursors[index] += 1
                    if not text:
                        continue
                    content = self._window_content() if len(messages[index]) == 1 else []
                    content.append({"type": "text", "text": text})
                    messages[index].append({"role": "user", "content": content})
                    requests.append(self._request(sample, second, messages[index]))
                    pending.append((index, second))
                    break
                else:
                    active.remove(index)
            if not requests:
                break
            generated = self._llm.generate(requests, self._params, use_tqdm=False)
            for (index, second), result in zip(pending, generated, strict=True):
                answer = result.outputs[0]
                text = (
                    answer.text.partition("</think>")[2].strip()
                    if "</think>" in answer.text
                    else answer.text.strip()
                )
                outputs[index].texts[second] = text
                outputs[index].tokens[second] = list(answer.token_ids)
                messages[index].append({"role": "assistant", "content": text})
                done = samples[index].done_at
                if done is not None and done(second, outputs[index].texts):
                    active.remove(index)
        return outputs

    def close(self) -> None:
        if self._llm is not None:
            self._llm.llm_engine.engine_core.shutdown()
            self._llm = None
        self._tokenizer = None
