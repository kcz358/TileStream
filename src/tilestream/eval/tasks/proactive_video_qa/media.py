# coding=utf-8
"""Lazy ProactiveVideoQA annotation loading and per-video media extraction.

The released Hugging Face repository stores, per domain, one ``anno.json`` (a
plain JSON list, not a ``datasets``-loadable config) and one ``videos.zip``
whose members live under a ``videos/`` prefix. Extracting all four zips at once
is ~43 GB, so the referenced annotation file is read directly from the snapshot
and each referenced video member is extracted lazily on first use into a
writable cache with a lock and an atomic rename, never into the immutable
snapshot and never by deleting the source archive. Clips are produced from the
cached video with ffmpeg.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from filelock import FileLock

DATASET_REPO_ID = "wangyueqian/ProactiveVideoQA"
DATASET_REVISION = "7f59bce2a6cdf40b8a895767aac7a52a92136c5f"

DOMAINS = ("WEB", "EGO", "TV", "VAD")

_MEMBER_DIR = "videos"
_VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".m4v", ".avi", ".mov")


def snapshot_root() -> str:
    """Return the pinned local snapshot directory of the released repository."""
    from huggingface_hub import snapshot_download

    return snapshot_download(
        DATASET_REPO_ID,
        repo_type="dataset",
        revision=DATASET_REVISION,
    )


def _domain_archive_candidates(archive_root: str | os.PathLike[str], domain: str) -> list[Path]:
    root = Path(archive_root)
    return [
        root / domain / "videos.zip",
        root / f"videos_{domain}.zip",
        root / f"{domain}.zip",
    ]


def _resolve_member(names: list[str], video: str) -> str:
    """Resolve the zip member holding ``video`` by basename.

    Annotations store the released filename, which for TV may itself contain an
    ``=`` (e.g. ``friends_frames=...mp4``); the archive member is
    ``videos/<filename>``. Matching is therefore done on the basename.
    """
    wanted = os.path.basename(str(video))
    for name in names:
        if name.endswith("/"):
            continue
        if os.path.basename(name) == wanted:
            return name
    raise FileNotFoundError(f"ProactiveVideoQA archive member not found for {video!r}")


class ProactiveVideoQAMedia:
    """Resolve annotations and lazily extract ProactiveVideoQA videos.

    ``archive_root`` is an optional user-provided directory that replaces the
    immutable snapshot for the released archives; it is searched for
    ``<domain>/videos.zip`` (then ``videos_<domain>.zip`` and ``<domain>.zip``).
    ``snapshot_root`` is an explicit alternative used by tests. When neither is
    set the pinned Hugging Face snapshot is used.
    """

    def __init__(
        self,
        *,
        cache_root: str | os.PathLike[str],
        snapshot_root: str | None = None,
        archive_root: str | os.PathLike[str] | None = None,
    ) -> None:
        self._cache_root = Path(cache_root)
        self._snapshot_root = snapshot_root
        self._archive_root = None if archive_root is None else Path(archive_root)

    @property
    def cache_root(self) -> Path:
        return self._cache_root

    @property
    def archive_root(self) -> Path | None:
        return self._archive_root

    @property
    def snapshot_root(self) -> str:
        if self._snapshot_root is None:
            self._snapshot_root = snapshot_root()
        return self._snapshot_root

    def domain_dir(self, domain: str) -> Path:
        candidate = self._archive_root / domain if self._archive_root is not None else None
        if candidate is not None and (candidate / "anno.json").is_file():
            return candidate
        return Path(self.snapshot_root) / domain

    def annotation_path(self, domain: str) -> str:
        return str(self.domain_dir(domain) / "anno.json")

    def archive_path(self, domain: str) -> str:
        if self._archive_root is not None:
            for candidate in _domain_archive_candidates(self._archive_root, domain):
                if candidate.is_file():
                    return str(candidate)
        return str(Path(self.snapshot_root) / domain / "videos.zip")

    def load_annotations(self, domain: str) -> list[dict[str, Any]]:
        """Read the released ``anno.json`` list for ``domain``."""
        path = self.annotation_path(domain)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"ProactiveVideoQA annotation file not found: {path}")
        with open(path, encoding="utf-8") as handle:
            rows = json.load(handle)
        if not isinstance(rows, list):
            raise ValueError(f"ProactiveVideoQA annotations must be a JSON list: {path}")
        return rows

    def video_path(self, domain: str, video: str) -> str:
        """Return a writable path to ``video``, extracting it on first use."""
        basename = os.path.basename(str(video))
        target = self._cache_root / "videos" / domain / basename
        if target.is_file():
            return str(target)

        archive = self.archive_path(domain)
        if not os.path.isfile(archive):
            hint = f" (archive_root={self._archive_root})" if self._archive_root is not None else ""
            raise FileNotFoundError(f"ProactiveVideoQA archive not found: {archive}{hint}")

        target.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(target) + ".lock"):
            if target.is_file():
                return str(target)
            with zipfile.ZipFile(archive) as bundle:
                member = _resolve_member(bundle.namelist(), video)
                fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
                os.close(fd)
                try:
                    with bundle.open(member) as src, open(tmp, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=1 << 22)
                    os.replace(tmp, target)
                except BaseException:
                    if os.path.exists(tmp):
                        os.remove(tmp)
                    raise
        return str(target)

    @staticmethod
    def video_length_seconds(video_path: str) -> float:
        """Return the video duration, probing with ffprobe as a fallback."""
        ffprobe = shutil.which("ffprobe")
        if ffprobe is None:
            raise RuntimeError("ffprobe is required to measure a video without a duration field")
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

    def clip(self, video_path: str, start_time: int | float, end_time: int | float) -> str:
        """Return a cached clip ``[start_time, end_time)`` of ``video_path``."""
        start = int(start_time)
        end = int(end_time)
        if end <= start:
            end = start + 1
        video = Path(video_path)
        target = video.with_name(f"{video.stem}_{start}_{end}.mp4")
        if target.is_file():
            return str(target)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required to build ProactiveVideoQA clips")
        duration = end - start
        with FileLock(str(target) + ".lock"):
            if target.is_file():
                return str(target)
            fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp.mp4")
            os.close(fd)
            command = [
                ffmpeg,
                "-y",
                "-ss",
                str(start),
                "-t",
                str(duration),
                "-i",
                str(video),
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
    "DOMAINS",
    "ProactiveVideoQAMedia",
    "snapshot_root",
]
