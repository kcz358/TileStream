# coding=utf-8
"""Lazy StreamingBench media resolution and prefix-clip generation.

The released Hugging Face repository stores one ``sample_<n>/video.mp4`` member
per video inside per-family zip archives. Media is resolved from the immutable
snapshot by reading zip central directories only, then extracting the single
required member into a writable cache with a lock and an atomic rename. Clips
are produced from the cached video with ffmpeg using the official prefix window.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

from filelock import FileLock

DATASET_REPO_ID = "mjuicem/StreamingBench"
DATASET_REVISION = "48872fa707124474ce4c5172ddc58efb8bc88058"

_QUESTION_ID_RE = re.compile(r"^(?P<prefix>.+)_sample_(?P<sample>\d+)_(?P<index>\d+)$")
_ARCHIVE_RANGE_RE = re.compile(r"_\d+-\d+$")
_MEMBER_RE = re.compile(r"^(sample_\d+)/([^/]+\.mp4)$")

# Question-id prefix (as released in the CSV) -> archive family stem.
_ARCHIVE_STEM_BY_PREFIX = {
    "Real-Time Visual Understanding": "Real-Time Visual Understanding",
    "Sequential_Question_Answering": "Sequential Question Answering",
    "Misleading Context Recognition": "Misleading Context Understanding",
    "Anomaly Context Understanding": "Anomaly Context Understanding",
    "Emotion Recognition": "Emotion Recognition",
    "Multimodal Alignment": "Multimodal Alignment",
    "Scene Understanding": "Scene Understanding",
    "Source Discrimination": "Source Discrimination",
    "Proactive Output": "Proactive Output",
    "Active Output": "Proactive Output",
}


def parse_timestamp(value: str) -> int:
    """Convert an ``HH:MM:SS`` timestamp into whole seconds."""
    parts = [int(part) for part in str(value).split(":")]
    return sum(part * 60**i for i, part in enumerate(reversed(parts)))


def question_sample(question_id: str) -> tuple[str, int]:
    """Return the ``(prefix, sample_number)`` encoded in a question id."""
    match = _QUESTION_ID_RE.match(question_id)
    if not match:
        raise ValueError(f"unrecognized StreamingBench question_id: {question_id!r}")
    return match.group("prefix"), int(match.group("sample"))


def _snapshot_root() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(
        DATASET_REPO_ID,
        repo_type="dataset",
        revision=DATASET_REVISION,
    )


@lru_cache(maxsize=8)
def _zip_member_index(snapshot_root: str) -> dict[tuple[str, int], tuple[str, str]]:
    """Map ``(family_stem, sample_number)`` to ``(zip_path, member_name)``.

    Only zip central directories are read; no member is extracted. When a sample
    folder exposes both ``video.mp4`` and alternate clips, ``video.mp4`` wins.
    """
    index: dict[tuple[str, int], tuple[str, str]] = {}
    for name in sorted(os.listdir(snapshot_root)):
        if not name.endswith(".zip"):
            continue
        stem = _ARCHIVE_RANGE_RE.sub("", name[: -len(".zip")])
        zip_path = os.path.join(snapshot_root, name)
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.namelist():
                if member.startswith("__MACOSX"):
                    continue
                match = _MEMBER_RE.match(member)
                if not match:
                    continue
                if os.path.basename(member).startswith("._"):
                    continue
                sample = int(match.group(1).split("_")[1])
                key = (stem, sample)
                if key not in index or os.path.basename(member) == "video.mp4":
                    index[key] = (zip_path, member)
    return index


class StreamingBenchMedia:
    """Resolve and cache StreamingBench videos and prefix clips."""

    def __init__(self, *, cache_root: str | os.PathLike[str], snapshot_root: str | None = None) -> None:
        self._cache_root = Path(cache_root)
        self._snapshot_root = snapshot_root

    @property
    def cache_root(self) -> Path:
        return self._cache_root

    @property
    def snapshot_root(self) -> str:
        if self._snapshot_root is None:
            self._snapshot_root = _snapshot_root()
        return self._snapshot_root

    def video_path(self, question_id: str) -> str:
        """Return a writable path to the sample video, extracting on first use."""
        prefix, sample = question_sample(question_id)
        stem = _ARCHIVE_STEM_BY_PREFIX.get(prefix)
        if stem is None:
            raise ValueError(f"no archive family for question prefix {prefix!r}")
        index = _zip_member_index(self.snapshot_root)
        entry = index.get((stem, sample))
        if entry is None:
            raise FileNotFoundError(f"no archive member for {question_id!r} ({stem}/sample_{sample})")
        zip_path, member = entry
        target = self._cache_root / "videos" / stem / f"sample_{sample}.mp4"
        if target.exists():
            return str(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(target) + ".lock"):
            if target.exists():
                return str(target)
            fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
            os.close(fd)
            try:
                with zipfile.ZipFile(zip_path) as archive, archive.open(member) as src:
                    with open(tmp, "wb") as dst:
                        shutil.copyfileobj(src, dst, length=1 << 22)
                os.replace(tmp, target)
            except BaseException:
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise
        return str(target)

    def clip(self, video_path: str, start_time: int | float, end_time: int | float) -> str:
        """Return a cached prefix clip ``[start_time, end_time)`` of ``video_path``."""
        start = int(start_time)
        end = int(end_time)
        video = Path(video_path)
        target = video.with_name(f"{video.stem}_{start}_{end}.mp4")
        if target.exists():
            return str(target)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required to build StreamingBench clips")
        duration = end - start
        with FileLock(str(target) + ".lock"):
            if target.exists():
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
    "StreamingBenchMedia",
    "parse_timestamp",
    "question_sample",
]
