from __future__ import annotations

import glob
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from tilestream.eval.models.tilestream_vllm import StreamSample
from tilestream.eval.models.codec_utils import codec_video_bounds
from tilestream.eval.models.qwen_vllm import QwenVLLMModel


@dataclass
class OneVision2Video:
    path: str


@lru_cache(maxsize=None)
def _codec_module(model_path: str):
    (path,) = glob.glob(f"{model_path}/codec_video_processing_*.py")
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class OneVision2Codec:
    """Trims clips and runs the checkpoint's own codec pipeline into its on-disk cache."""

    def __init__(self, model_path: str, cache_dir: str, max_pixels: int) -> None:
        if not Path(model_path).is_dir():
            from huggingface_hub import snapshot_download

            model_path = snapshot_download(
                repo_id=model_path,
                allow_patterns=["*.py", "preprocessor_config.json"],
            )
        self.model_path = model_path
        self.cache_dir = Path(cache_dir)
        os.environ["ONLINE_CODEC_CACHE_DIR"] = str(self.cache_dir)
        os.environ["PATH"] = f"{Path(sys.executable).parent}:{os.environ['PATH']}"
        with open(f"{model_path}/preprocessor_config.json") as handle:
            defaults = json.load(handle).get("codec", {})
        self.config = {**defaults, "max_pixels": max_pixels}

    def _ffmpeg(self, source: Path, target: Path, end: float | None, transcode: bool) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f".{os.getpid()}_{target.name}")
        command = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source)]
        if end is not None:
            command.extend(["-t", f"{end:.3f}"])
        codec = ["-c:v", "libx264", "-preset", "ultrafast"] if transcode else ["-c", "copy"]
        subprocess.run([*command, "-map", "0:v:0", *codec, "-an", str(partial)], check=True)
        partial.replace(target)

    def prepare(self, video_path: str, start: float, end: float | None) -> str:
        if start != 0.0:
            raise ValueError("onevision2 codec only supports clips starting at 0")
        source = Path(video_path).resolve()
        digest = hashlib.sha1(str(source).encode()).hexdigest()[:12]
        suffix = "" if end is None else f"_{end:.3f}"
        clip = self.cache_dir / "clips" / f"{source.stem}_{digest}{suffix}{source.suffix}"
        transcoded = self.cache_dir / "x264" / f"{source.stem}_{digest}{suffix}.mp4"
        module = _codec_module(self.model_path)
        config = module.CodecConfig(**self.config)
        frames = module._get_video_total_frames(str(source))
        if frames < config.min_group_frames:
            config.min_group_frames = frames
        if transcoded.exists():
            path = transcoded
        else:
            path = clip if end is not None else source
            if end is not None and not clip.exists():
                self._ffmpeg(source, clip, end, transcode=False)
            try:
                module.process_codec_video(str(path), config)
                return str(path)
            except RuntimeError as exc:
                if "missing bitcost data" not in str(exc):
                    raise
            self._ffmpeg(source, transcoded, end, transcode=True)
            path = transcoded
        module.process_codec_video(str(path), config)
        return str(path)


class OneVision2VLLMModel(QwenVLLMModel):
    """OneVision-2 family with its built-in codec video backend (cv-preinfer canvases)."""

    def __init__(
        self, *, codec_max_pixels: int = 150000, codec_cache_dir: str, **kwargs: Any
    ) -> None:
        super().__init__(enable_thinking=False, **kwargs)
        self._codec_max_pixels = codec_max_pixels
        self._codec = OneVision2Codec(self.model_path, codec_cache_dir, codec_max_pixels)

    def preprocess(
        self,
        video_path: str,
        *,
        max_duration: float | None = None,
        video_start: float = 0.0,
        video_end: float | None = None,
        **_: Any,
    ) -> OneVision2Video:
        start, end = codec_video_bounds(
            video_path, start=video_start, end=video_end, max_duration=max_duration
        )
        return OneVision2Video(path=self._codec.prepare(video_path, start, end))

    def _ensure_llm(self, concurrency: int) -> None:
        if self._llm is not None:
            return
        from vllm import LLM, SamplingParams

        config = self._config
        kwargs = {
            "model": self.model_path,
            "trust_remote_code": True,
            "allowed_local_media_path": "/",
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
        self._llm = LLM(**kwargs)
        self._tokenizer = self._llm.get_tokenizer()
        self._params = SamplingParams(max_tokens=self._max_tokens, **self._sampling)

    def _request(self, sample: StreamSample, second: int, messages: list[dict]) -> dict:
        from vllm.model_executor.models.llava_onevision2 import prepare_codec_video_input

        video = sample.codec
        if not isinstance(video, OneVision2Video):
            raise TypeError("onevision2_vllm requires OneVision2Video inputs")
        return {
            "prompt": self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            ),
            "multi_modal_data": {"video": prepare_codec_video_input(video.path)},
            "mm_processor_kwargs": {
                "video_backend": "codec",
                "max_pixels": self._codec_max_pixels,
            },
        }
