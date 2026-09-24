# coding=utf-8
"""Lazy StreamArena media resolution and prefix-clip generation.

The released Hugging Face repository stores one ``<video_id>.tar`` per video
under ``videos/`` whose layout is ``<video_id>/<video_id>.mp4`` plus
``<video_id>.info.json`` and multilingual ``<video_id>.*.vtt`` subtitles.
Extracting every tar at once is ~300 GB, so each video is extracted lazily on
first use into a writable cache with a lock and a READY marker, never into the
immutable snapshot. Clips are produced from the cached video with ffmpeg.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import Any

from filelock import FileLock

DATASET_REPO_ID = "hkuzxc/StreamArena"
DATASET_REVISION = "2960c360deba57b717a17ab66a3ae80f5358a6a3"

_VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".m4v")
_READY_MARKER = ".ready"

_TIME_RE = re.compile(
    r"^\s*(?:(?P<h>\d+):)?(?P<m>\d{1,2}):(?P<s>\d{1,2}(?:\.\d+)?)\s*$"
)


def parse_time_to_seconds(value: Any) -> float | None:
    """Parse ``"HH:MM:SS"`` / ``"MM:SS"`` strings or numeric values into seconds."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    match = _TIME_RE.match(text)
    if match is None:
        try:
            return float(text)
        except ValueError:
            return None
    hours = int(match.group("h") or 0)
    minutes = int(match.group("m"))
    seconds = float(match.group("s"))
    return hours * 3600 + minutes * 60 + seconds


def fmt_seconds(seconds: float | None) -> str:
    """Format seconds as the released ``MM:SS`` / ``HH:MM:SS`` string."""
    if seconds is None:
        return "--:--"
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remainder = seconds - hours * 3600 - minutes * 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{int(remainder):02d}"
    return f"{minutes:02d}:{int(remainder):02d}"


def _download_archive(video_id: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        DATASET_REPO_ID,
        filename=f"videos/{video_id}.tar",
        repo_type="dataset",
        revision=DATASET_REVISION,
    )


class StreamArenaMedia:
    """Resolve and cache StreamArena videos and prefix clips.

    ``archive_root`` is an optional user-provided directory holding local
    ``<video_id>.tar`` archives; when set it is preferred over the Hugging Face
    snapshot. ``snapshot_root`` remains an explicit alternative that points at
    a directory containing a ``videos/`` subdirectory, used by tests. When
    neither is set, exactly one tar is fetched from the pinned HF revision.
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
    def snapshot_root(self) -> str | None:
        return self._snapshot_root

    def archive_path(self, video_id: str) -> str:
        """Resolve ``videos/<video_id>.tar``, fetching only that archive.

        A local ``archive_root`` wins; then an explicit ``snapshot_root``; then
        exactly one tar is downloaded from the pinned HF revision, never the
        whole repository.
        """
        if self._archive_root is not None:
            return str(self._archive_root / f"{video_id}.tar")
        if self._snapshot_root is not None:
            return os.path.join(self._snapshot_root, "videos", f"{video_id}.tar")
        return _download_archive(video_id)

    def video_dir(self, video_id: str) -> Path:
        """Extract ``<video_id>.tar`` on first use and return its writable directory."""
        target = self._cache_root / "videos" / video_id
        if (target / _READY_MARKER).is_file():
            return target

        archive = self.archive_path(video_id)
        if not os.path.isfile(archive):
            hint = (
                f" (archive_dir={self._archive_root})"
                if self._archive_root is not None
                else ""
            )
            raise FileNotFoundError(f"StreamArena video archive not found: {archive}{hint}")

        target.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(target) + ".lock"):
            if (target / _READY_MARKER).is_file():
                return target
            staging = tempfile.mkdtemp(dir=target.parent, prefix=f".{video_id}.tmp-")
            try:
                self._extract_archive(archive, staging)
                marker = Path(staging) / _READY_MARKER
                marker.write_text(str(archive), encoding="utf-8")
                if target.exists():
                    shutil.rmtree(target)
                os.replace(staging, target)
            except BaseException:
                shutil.rmtree(staging, ignore_errors=True)
                raise
        return target

    def video_path(self, video_id: str) -> str:
        """Return a writable path to the extracted ``<video_id>.mp4``."""
        directory = self.video_dir(video_id)
        for ext in _VIDEO_EXTS:
            candidate = directory / video_id / f"{video_id}{ext}"
            if candidate.is_file():
                return str(candidate)
        for candidate in sorted(directory.glob(f"{video_id}/*")):
            if candidate.suffix.lower() in _VIDEO_EXTS:
                return str(candidate)
        raise FileNotFoundError(f"no video file extracted for {video_id!r} in {directory}")

    @staticmethod
    def _extract_archive(archive: str, destination: str) -> None:
        destination_path = Path(destination).resolve()
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                if member.isdir():
                    continue
                if member.issym() or member.islnk():
                    raise ValueError(f"unsafe archive link member: {member.name}")
                target = (destination_path / member.name).resolve()
                if not str(target).startswith(str(destination_path) + os.sep):
                    raise ValueError(f"unsafe archive member: {member.name}")
            bundle.extractall(destination, filter="data")

    def clip(self, video_path: str, start_time: int | float, end_time: int | float) -> str:
        """Return a cached prefix clip ``[start_time, end_time)`` of ``video_path``."""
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
            raise RuntimeError("ffmpeg is required to build StreamArena clips")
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
    "StreamArenaMedia",
    "fmt_seconds",
    "parse_time_to_seconds",
]
