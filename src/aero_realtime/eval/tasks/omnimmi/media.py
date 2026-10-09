# coding=utf-8
"""Lazy OmniMMI annotation loading and full-video media resolution.

The released Hugging Face repository stores six root annotation JSON files plus
ordinary MP4 media. The evaluation runs on the released full videos (no clip
post-processing): every annotation resolves to a file under the official
``videos/`` directory of the pinned snapshot. ``media_root`` is an optional
directory replacing the immutable snapshot; source files are never modified.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

DATASET_REPO_ID = "bigai-nlco/OmniMMI"
DATASET_REVISION = "607c2196834fd931ef43256fae0763570a9c55ce"

MEDIA_DIR = "videos"


def snapshot_root() -> str:
    """Return the pinned local snapshot directory of the released repository."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        DATASET_REPO_ID,
        repo_type="dataset",
        revision=DATASET_REVISION,
    )


class OmniMMIMedia:
    """Resolve OmniMMI annotations and full videos.

    ``media_root`` is an optional directory containing the released ``videos/``
    subdirectory; when unset the pinned Hugging Face snapshot is used.
    ``snapshot_root`` is an explicit alternative used by tests.
    """

    def __init__(
        self,
        *,
        media_root: str | os.PathLike[str] | None = None,
        snapshot_root: str | None = None,
    ) -> None:
        self._media_root = None if media_root is None else Path(media_root)
        self._snapshot_root = snapshot_root

    @property
    def snapshot_root(self) -> str:
        if self._snapshot_root is None:
            self._snapshot_root = snapshot_root()
        return self._snapshot_root

    @property
    def media_root(self) -> Path:
        return Path(self.snapshot_root) if self._media_root is None else self._media_root

    def annotation_path(self, name: str) -> str:
        return str(self.media_root / f"{name}.json")

    def load_annotations(self, name: str) -> list[dict[str, Any]]:
        """Read the released root annotation JSON list for ``name``."""
        path = self.annotation_path(name)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"OmniMMI annotation file not found: {path}")
        with open(path, encoding="utf-8") as handle:
            rows = json.load(handle)
        if not isinstance(rows, list):
            raise ValueError(f"OmniMMI annotations must be a JSON list: {path}")
        return rows

    def video_path(self, filename: str) -> str:
        """Resolve a released full video under the official ``videos/`` dir."""
        path = self.media_root / MEDIA_DIR / os.path.basename(str(filename))
        if not path.is_file():
            raise FileNotFoundError(f"OmniMMI media not found: {path}")
        return str(path)

    @staticmethod
    def video_length_seconds(video_path: str) -> float:
        """Return the video duration, probing with ffprobe."""
        ffprobe = shutil.which("ffprobe")
        if ffprobe is None:
            raise RuntimeError("ffprobe is required to measure an OmniMMI video")
        result = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                video_path,
            ],
            capture_output=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                "ffprobe failed to measure video: "
                + result.stderr.decode("utf-8", "replace")[-500:]
            )
        return float(result.stdout.decode("utf-8", "replace").strip())


__all__ = [
    "DATASET_REPO_ID",
    "DATASET_REVISION",
    "MEDIA_DIR",
    "OmniMMIMedia",
    "snapshot_root",
]
