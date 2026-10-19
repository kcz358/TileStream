"""Resolve the pinned FPS-Bench clip archive through Hugging Face caching."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

from datasets import DownloadManager
from huggingface_hub import hf_hub_download

DATASET_REPO_ID = "xiarenqincai/FPS-Bench"
DATASET_REVISION = "a1384ca09729ff644c5fed85f695c1ee1b572928"
UNAVAILABLE_IDS = frozenset(
    {
        "fpsbench_000153",
        "fpsbench_000659",
        "fpsbench_000660",
        "fpsbench_000833",
        "fpsbench_000834",
    }
)


class FPSBenchMedia:
    def __init__(self, data_dir: str | None = None) -> None:
        self.data_dir = data_dir

    @cached_property
    def root(self) -> Path:
        if self.data_dir:
            return Path(self.data_dir).expanduser()
        archive = hf_hub_download(
            DATASET_REPO_ID,
            "videos.zip",
            repo_type="dataset",
            revision=DATASET_REVISION,
        )
        return Path(DownloadManager().extract(archive))

    def video_path(self, doc: dict) -> Path:
        start = float(doc["time"]["clip_start_sec"])
        end = float(doc["time"]["clip_end_sec"])
        return self.root / "videos" / f"{doc['id']}_{start:g}-{end:g}.mp4"
