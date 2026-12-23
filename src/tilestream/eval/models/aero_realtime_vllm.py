from __future__ import annotations

import asyncio
import uuid
from typing import Any

import numpy as np

from tilestream.eval.models.tilestream_vllm import (
    TileStreamModel,
    StreamSample,
    StreamSampleOutput,
)
from tilestream.eval.models.codec_utils import SAMPLE_RATE
from tilestream.eval.models.qwen_vllm import (
    QwenVideo,
    QwenVLLMModel,
    subsample_video,
)


class AeroRealtimeVLLMModel(QwenVLLMModel):
    """Audio-clocked Aero inference using vLLM's training-aligned QA tail."""

    def __init__(
        self,
        *,
        frame_limit: int = 128,
        forbid_initial_rt_pad: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._frame_limit = frame_limit
        self._forbid_initial_rt_pad = bool(forbid_initial_rt_pad)

    @property
    def enable_audio(self) -> bool:
        return True

    def preprocess(self, video_path: str, **kwargs: Any) -> QwenVideo:
        return subsample_video(
            super().preprocess(video_path, **kwargs), self._frame_limit
        )

    async def _create_engine(self, concurrency: int) -> None:
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.model_executor.models.aero_realtime import (
            AeroRealtimeForConditionalGeneration,
        )
        from vllm.v1.engine.async_llm import AsyncLLM

        config = self._config
        kwargs = {
            "model": self.model_path,
            "tensor_parallel_size": config["tensor_parallel_size"],
            "max_model_len": config["max_model_len"],
            "gpu_memory_utilization": config["gpu_memory_utilization"],
            "enforce_eager": config["enforce_eager"],
            "max_num_seqs": config["max_num_seqs"] or concurrency,
            "limit_mm_per_prompt": config["limit_mm_per_prompt"],
            "mm_processor_cache_gb": 0,
            **config["engine_kwargs"],
        }
        if config["max_num_batched_tokens"] is not None:
            kwargs["max_num_batched_tokens"] = config["max_num_batched_tokens"]
        self._engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**kwargs))
        self._tokenizer = self._engine.tokenizer
        self._hf_config = self._engine.model_config.hf_config
        self._buffer_realtime = (
            AeroRealtimeForConditionalGeneration.buffer_realtime_omni
        )

    async def _chunks(self, sample, output, completed, phase):
        video = sample.codec
        audio = sample.audio
        chunk_size = 1280
        silence = np.zeros(chunk_size, dtype=np.float32)
        audio_cursor = frame_cursor = 0
        for second in range(sample.total_windows):
            phase["prefill"] = True
            stop = min(len(audio), (second + 1) * SAMPLE_RATE)
            if audio_cursor < stop:
                end = min(
                    len(audio), ((stop + chunk_size - 1) // chunk_size) * chunk_size
                )
                segment = audio[audio_cursor:end]
                if padding := -len(segment) % chunk_size:
                    segment = np.pad(segment, (0, padding))
                chunk = {
                    "audio": segment,
                    "timestamp": audio_cursor / SAMPLE_RATE,
                    "force_rt_pad": True,
                }
                first = frame_cursor
                while (
                    frame_cursor < len(video.frame_pts)
                    and video.frame_pts[frame_cursor] < end / SAMPLE_RATE
                ):
                    frame_cursor += 1
                if frame_cursor > first:
                    indices = video.metadata["frames_indices"][first:frame_cursor]
                    chunk["video"] = (
                        np.repeat(video.frames[first:frame_cursor], 2, axis=0),
                        {
                            "fps": video.metadata["fps"],
                            "frames_indices": np.repeat(indices, 2).tolist(),
                            "total_num_frames": 2 * len(indices),
                            "duration": (end - audio_cursor) / SAMPLE_RATE,
                            "video_backend": "pyav",
                        },
                    )
                    chunk["mm_processor_kwargs"] = {
                        "do_resize": False,
                        "do_sample_frames": False,
                    }
                yield chunk
                audio_cursor = end

            output.texts[second] = ""
            output.tokens[second] = []
            text = sample.text_at(second, dict(output.texts))
            if second >= sample.start_second and text:
                phase["prefill"] = False
                rt_pad_id = self._hf_config.rt_pad_token_index
                rt_special_ids = {
                    rt_pad_id,
                    self._hf_config.rt_start_token_index,
                    self._hf_config.rt_speak_token_index,
                    self._hf_config.rt_end_token_index,
                }
                seen_content = False
                trailing_rt_pad = 0
                phase["forbid_rt_pad"] = self._forbid_initial_rt_pad
                for index in range(self._max_tokens):
                    yield {
                        "audio": silence,
                        "text": text if index == 0 else "",
                        "force_rt_pad": index == 0,
                    }
                    token_ids = await completed.get()
                    output.tokens[second].extend(token_ids)
                    if (
                        self._tokenizer.eos_token_id in token_ids
                        or self._hf_config.rt_end_token_index in token_ids
                    ):
                        break
                    if any(tid not in rt_special_ids for tid in token_ids):
                        seen_content = True
                        phase["forbid_rt_pad"] = False
                        trailing_rt_pad = 0
                    elif seen_content and all(tid == rt_pad_id for tid in token_ids):
                        trailing_rt_pad += 1
                        if trailing_rt_pad >= 2:
                            break
                phase["forbid_rt_pad"] = False
                output.texts[second] = self._tokenizer.decode(
                    output.tokens[second],
                    skip_special_tokens=True,
                ).strip()
            if sample.done_at is not None and sample.done_at(
                second, dict(output.texts)
            ):
                return

    async def _drive_sample(self, sample, output, params, params_no_pad=None):
        from vllm.engine.protocol import StreamingInput
        from vllm.inputs import TokensPrompt

        feedback: asyncio.Queue[list[int]] = asyncio.Queue()
        completed: asyncio.Queue[list[int]] = asyncio.Queue()
        phase = {"prefill": True, "forbid_rt_pad": False}

        async def inputs():
            prefill_ids, prefill_audio, prefill_video = [], [], []
            chunks = self._chunks(sample, output, completed, phase)
            async for prompt in self._buffer_realtime(
                chunks, feedback, self._engine.model_config
            ):
                if phase["prefill"]:
                    prefill_ids.extend(prompt["prompt_token_ids"])
                    media = prompt["multi_modal_data"]
                    prefill_audio.append(media["audio"])
                    if "video" in media:
                        prefill_video.append(media["video"])
                    feedback.put_nowait([self._hf_config.rt_pad_token_index])
                    continue
                if prefill_ids:
                    media = {
                        "audio": prefill_audio + [prompt["multi_modal_data"]["audio"]]
                    }
                    if prefill_video:
                        media["video"] = prefill_video
                    prompt = TokensPrompt(
                        prompt_token_ids=prefill_ids + prompt["prompt_token_ids"],
                        multi_modal_data=media,
                        mm_processor_kwargs={
                            **prompt["mm_processor_kwargs"],
                            "do_resize": False,
                            "do_sample_frames": False,
                        },
                    )
                    prefill_ids, prefill_audio, prefill_video = [], [], []
                sp = (
                    params_no_pad
                    if phase["forbid_rt_pad"] and params_no_pad is not None
                    else params
                )
                yield StreamingInput(prompt=prompt, sampling_params=sp)

        async for result in self._engine.generate(
            inputs(), params, f"aero-realtime-{uuid.uuid4()}"
        ):
            if not result.outputs:
                continue
            token_ids = list(result.outputs[0].token_ids)
            if token_ids:
                feedback.put_nowait(token_ids)
                completed.put_nowait(token_ids)

    async def _generate_samples(self, samples, outputs):
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        params = SamplingParams(
            max_tokens=1,
            output_kind=RequestOutputKind.DELTA,
            skip_clone=True,
            **self._sampling,
        )
        params_no_pad = None
        if self._forbid_initial_rt_pad:
            logit_bias = dict(self._sampling.get("logit_bias") or {})
            logit_bias[self._hf_config.rt_pad_token_index] = -100.0
            logit_bias[self._hf_config.rt_end_token_index] = -100.0
            params_no_pad = SamplingParams(
                max_tokens=1,
                output_kind=RequestOutputKind.DELTA,
                **{**self._sampling, "logit_bias": logit_bias},
            )
        await asyncio.gather(
            *(
                self._drive_sample(sample, output, params, params_no_pad)
                for sample, output in zip(samples, outputs, strict=True)
            )
        )

    def generate(self, samples: list[StreamSample]) -> list[StreamSampleOutput]:
        if not samples:
            return []
        self._ensure_engine(len(samples))
        outputs = [
            StreamSampleOutput(texts={}, tokens={}, payload=sample.payload)
            for sample in samples
        ]
        self._loop.run_until_complete(self._generate_samples(samples, outputs))
        return outputs

    async def _shutdown(self) -> None:
        self._engine.shutdown()
        self._engine = None
        tasks = [
            task for task in asyncio.all_tasks() if task is not asyncio.current_task()
        ]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def close(self) -> None:
        if self._engine is not None:
            self._loop.run_until_complete(self._shutdown())
        TileStreamModel.close(self)
