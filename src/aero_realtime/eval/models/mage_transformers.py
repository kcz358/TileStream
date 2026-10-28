from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import torch

from aero_realtime.eval.models.aero_stream_vllm import StreamSample, StreamSampleOutput
from aero_realtime.eval.models.qwen_vllm import QwenVideo, QwenVLLMModel


class _TimedVideoProcessor:
    def __init__(self, processor, video: QwenVideo) -> None:
        self.processor = processor
        self.video = video

    def __getattr__(self, name: str) -> Any:
        return getattr(self.processor, name)

    def __call__(self, *args, **kwargs):
        result = self.processor(*args, **kwargs)
        module = importlib.import_module(type(self.processor).__module__)
        result["frame_timestamps"] = [self.video.frame_pts]
        result["patch_positions"] = module.build_patch_positions(
            result["video_grid_thw"],
            spatial_merge_size=self.processor.spatial_merge_size,
            frame_indices=[torch.tensor(self.video.metadata["frames_indices"])],
        )
        return result


class MageTransformersModel(QwenVLLMModel):
    def __init__(self, *, attn_implementation: str = "sdpa", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._attn_implementation = attn_implementation
        self._hf_model = None
        self._processor = None

    def _ensure_llm(self, concurrency: int) -> None:
        if self._hf_model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            local_files_only=True,
        )
        self._processor.image_processor.do_resize = False
        self._tokenizer = self._processor.tokenizer
        torch.manual_seed(0)
        self._hf_model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map={"": torch.cuda.current_device()},
            attn_implementation=self._attn_implementation,
        ).eval()

    def _inputs(self, sample: StreamSample, second: int, messages: list[dict]) -> dict:
        video = sample.codec
        if not isinstance(video, QwenVideo):
            raise TypeError("mage_transformers requires full-frame QwenVideo inputs")
        count = int(np.searchsorted(video.frame_pts, second + 1, side="left"))
        visible = QwenVideo(
            frames=video.frames[:count],
            frame_pts=video.frame_pts[:count],
            metadata={
                **video.metadata,
                "frames_indices": video.metadata["frames_indices"][:count],
            },
        )
        processor = self._processor
        text = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        original = processor.video_processor
        processor.video_processor = _TimedVideoProcessor(original, visible)
        try:
            inputs = processor(
                text=[text],
                videos=[list(visible.frames)],
                video_backend="frames",
                return_tensors="pt",
                padding=True,
            )
        finally:
            processor.video_processor = original
        length = inputs["input_ids"].shape[1]
        if length + self._max_tokens > self._config["max_model_len"]:
            raise ValueError(f"Mage prompt exceeds max_model_len: {length}")
        return {
            key: value.to(
                device=self._hf_model.device,
                dtype=self._hf_model.dtype
                if value.is_floating_point()
                else value.dtype,
            )
            for key, value in inputs.items()
        }

    def generate(self, samples: list[StreamSample]) -> list[StreamSampleOutput]:
        if not samples:
            return []
        self._ensure_llm(len(samples))
        outputs = []
        sampling = {**self._sampling, "do_sample": self._sampling["temperature"] > 0}
        if not sampling["do_sample"]:
            sampling = {"do_sample": False}
        for sample in samples:
            output = StreamSampleOutput(texts={}, tokens={}, payload=sample.payload)
            messages = [{"role": "system", "content": "You are a helpful assistant."}]
            for second in range(sample.start_second, sample.total_windows):
                text = sample.text_at(second, output.texts)
                if not text:
                    continue
                content = [{"type": "video"}] if len(messages) == 1 else []
                content.append({"type": "text", "text": text})
                messages.append({"role": "user", "content": content})
                inputs = self._inputs(sample, second, messages)
                with torch.inference_mode():
                    generated = self._hf_model.generate(
                        **inputs,
                        max_new_tokens=self._max_tokens,
                        use_cache=True,
                        **sampling,
                    )
                tokens = generated[0, inputs["input_ids"].shape[1] :].tolist()
                answer = self._tokenizer.decode(
                    tokens, skip_special_tokens=True
                ).strip()
                output.texts[second] = answer
                output.tokens[second] = tokens
                messages.append({"role": "assistant", "content": answer})
                if sample.done_at is not None and sample.done_at(second, output.texts):
                    break
            outputs.append(output)
        return outputs

    def close(self) -> None:
        self._hf_model = None
        self._processor = None
        self._tokenizer = None
        torch.cuda.empty_cache()
