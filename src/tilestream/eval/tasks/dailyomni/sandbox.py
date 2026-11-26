"""Stream each Daily-Omni video and answer in its final window."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from datasets import load_dataset
from filelock import FileLock
from huggingface_hub import snapshot_download
from lmms_eval import utils

from tilestream.eval.models.tilestream_vllm import StreamSample, StreamSampleOutput
from tilestream.eval.task import Task


class DailyOmniTask(Task):
    def __init__(self, config: dict[str, Any], **kwargs: Any) -> None:
        config = dict(config)
        self._dataset_path = config["dataset_path"]
        super().__init__(config=config, **kwargs)

    def download(self, dataset_kwargs: dict[str, Any] | None = None) -> None:
        dataset_kwargs = dict(dataset_kwargs or {})
        revision = dataset_kwargs.get("revision", "main")
        data_files = dataset_kwargs.get("data_files", "qa.json")
        cache_dir = dataset_kwargs.get("cache_dir")
        local_files_only = dataset_kwargs.get("local_files_only", False)
        snapshot = Path(
            snapshot_download(
                repo_id=self._dataset_path,
                revision=revision,
                repo_type="dataset",
                local_files_only=local_files_only,
            )
        )
        if cache_dir:
            hf_home = Path(os.path.expanduser(os.getenv("HF_HOME", "~/.cache/huggingface")))
            media_dir = Path(utils.resolve_cache_dir(cache_dir, base_dir=str(hf_home)))
            media_dir.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(media_dir) + ".lock"):
                if not (media_dir / "Videos").is_dir():
                    media_dir.mkdir(parents=True, exist_ok=True)
                    for archive in snapshot.glob("*.tar*"):
                        import tarfile

                        with tarfile.open(archive) as handle:
                            handle.extractall(media_dir)
        self.dataset = load_dataset(
            "json",
            data_files=str(snapshot / data_files),
            num_proc=1,
        )

    def build(self, unit_id: int, model) -> list[StreamSample]:
        doc = self.docs[unit_id]
        video_path, audio_path = self.doc_to_visual(doc)
        prompt = self.doc_to_text(doc)
        duration = model.video_duration(video_path)
        windows = max(1, math.ceil(duration))
        last = windows - 1
        return [
            StreamSample(
                codec=model.preprocess(video_path, video_end=duration),
                audio=model.load_audio(audio_path),
                text_at=lambda second, texts: prompt if second == last else "",
                total_windows=windows,
                start_second=last,
            )
        ]

    def process(self, unit_id: int, outputs: list[StreamSampleOutput]) -> list[dict[str, Any]]:
        texts = outputs[0].texts if outputs else {}
        response = texts[max(texts)] if texts else ""
        return [{"response": response, **self.process_results(self.docs[unit_id], [response])}]
