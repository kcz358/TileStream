# coding=utf-8
"""Lazy OmniMMI annotation loading, media resolution, and prefix clipping.

The released Hugging Face repository stores six root annotation JSON files plus
ordinary MP4 media split between ``clips/`` and ``videos/``. The two media
directories are not interchangeable: two basenames exist in both with different
contents, so every reference is resolved inside the official directory declared
by the task. Media is read directly from the immutable snapshot; only generated
prefix clips are written, lazily and concurrency-safely, into a writable cache
with a file lock and an atomic rename. Source files are never modified or
removed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from filelock import FileLock

DATASET_REPO_ID = "bigai-nlco/OmniMMI"
DATASET_REVISION = "607c2196834fd931ef43256fae0763570a9c55ce"

MEDIA_DIRS = ("clips", "videos")


def snapshot_root() -> str:
    """Return the pinned local snapshot directory of the released repository."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        DATASET_REPO_ID,
        repo_type="dataset",
        revision=DATASET_REVISION,
    )


class OmniMMIMedia:
    """Resolve OmniMMI annotations, videos, and cached prefix clips.

    ``media_root`` is an optional directory containing the released ``clips/``
    and ``videos/`` subdirectories; when unset the pinned Hugging Face snapshot
    is used. ``cache_root`` is the writable directory that receives generated
    prefix clips. ``snapshot_root`` is an explicit alternative used by tests.
    """

    def __init__(
        self,
        *,
        cache_root: str | os.PathLike[str],
        media_root: str | os.PathLike[str] | None = None,
        snapshot_root: str | None = None,
    ) -> None:
        self._cache_root = Path(cache_root)
        self._media_root = None if media_root is None else Path(media_root)
        self._snapshot_root = snapshot_root

    @property
    def cache_root(self) -> Path:
        return self._cache_root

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

    def source_path(self, media_dir: str, filename: str) -> str:
        """Resolve a released media file inside the declared official directory.

        Resolution is directory-scoped, never basename-global, because the same
        basename exists under both ``clips/`` and ``videos/`` with different
        contents.
        """
        if media_dir not in MEDIA_DIRS:
            raise ValueError(f"unknown OmniMMI media directory: {media_dir!r}")
        path = self.media_root / media_dir / os.path.basename(str(filename))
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

    def clip(
        self,
        source_path: str,
        start_time: int | float,
        end_time: int | float,
        *,
        media_dir: str,
    ) -> str:
        """Return a cached clip ``[start_time, end_time)`` of ``source``.

        The clip is written under ``cache_root/clips/<media_dir>/`` so the
        immutable snapshot is never touched and clips from ``clips/`` and
        ``videos/`` sharing a basename cannot collide.
        """
        return self._encode(source_path, start_time, end_time, media_dir=media_dir, bucket="clips")

    def segment(
        self,
        source_path: str,
        start_time: int | float,
        end_time: int | float,
        *,
        media_dir: str,
    ) -> str:
        """Return a cached single segment ``[start_time, end_time)`` of ``source``.

        Segments are encoded exactly once and cached under
        ``cache_root/segments/<media_dir>/``. :meth:`prefix` concatenates cached
        segments with stream copy, so proactive polling never re-encodes the
        already-encoded prefix.
        """
        return self._encode(source_path, start_time, end_time, media_dir=media_dir, bucket="segments")

    def prefix(
        self,
        source_path: str,
        end_time: int | float,
        segment_paths: list[str],
        *,
        media_dir: str,
    ) -> str:
        """Return a cached prefix ``[0, end_time)`` concatenated from segments.

        The prefix is built with the ffmpeg concat demuxer and ``-c copy``, so
        no frame is re-encoded; only the newly appended segment was encoded once
        by :meth:`segment`. The result is cached and written atomically under
        ``cache_root/prefix/<media_dir>/``.
        """
        end = int(end_time)
        source = Path(source_path)
        target_dir = self._cache_root / "prefix" / media_dir
        target = target_dir / f"{source.stem}_{end}.mp4"
        if target.is_file():
            return str(target)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required to build OmniMMI prefixes")
        target_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(target) + ".lock"):
            if target.is_file():
                return str(target)
            list_fd, list_path = tempfile.mkstemp(dir=target_dir, suffix=".concat.txt")
            os.close(list_fd)
            fd, tmp = tempfile.mkstemp(dir=target_dir, suffix=".tmp.mp4")
            os.close(fd)
            try:
                with open(list_path, "w", encoding="utf-8") as handle:
                    for segment in segment_paths:
                        escaped = os.path.abspath(segment).replace("'", "'\\''")
                        handle.write(f"file '{escaped}'\n")
                command = [
                    ffmpeg,
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    list_path,
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    tmp,
                ]
                result = subprocess.run(command, capture_output=True)
                if result.returncode != 0 or not os.path.getsize(tmp):
                    raise RuntimeError(
                        "ffmpeg failed to concat prefix: "
                        + result.stderr.decode("utf-8", "replace")[-500:]
                    )
                os.replace(tmp, target)
            finally:
                if os.path.exists(list_path):
                    os.remove(list_path)
                if os.path.exists(tmp):
                    os.remove(tmp)
        return str(target)

    def _encode(
        self,
        source_path: str,
        start_time: int | float,
        end_time: int | float,
        *,
        media_dir: str,
        bucket: str,
    ) -> str:
        start = int(start_time)
        end = int(end_time)
        if end <= start:
            end = start + 1
        source = Path(source_path)
        target_dir = self._cache_root / bucket / media_dir
        target = target_dir / f"{source.stem}_{start}_{end}.mp4"
        if target.is_file():
            return str(target)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required to build OmniMMI clips")
        target_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(target) + ".lock"):
            if target.is_file():
                return str(target)
            fd, tmp = tempfile.mkstemp(dir=target_dir, suffix=".tmp.mp4")
            os.close(fd)
            command = [
                ffmpeg,
                "-y",
                "-ss",
                str(start),
                "-t",
                str(end - start),
                "-i",
                str(source),
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                tmp,
            ]
            try:
                result = subprocess.run(command, capture_output=True)
                if result.returncode != 0 or not os.path.getsize(tmp):
                    raise RuntimeError(
                        "ffmpeg failed to build clip: "
                        + result.stderr.decode("utf-8", "replace")[-500:]
                    )
                os.replace(tmp, target)
            except BaseException:
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise
        return str(target)


__all__ = [
    "DATASET_REPO_ID",
    "DATASET_REVISION",
    "MEDIA_DIRS",
    "OmniMMIMedia",
    "snapshot_root",
]
