# coding=utf-8
"""Select and de-duplicate the fixed debug subset from the source parquet files.

The debug subset is LLaVA-only: ``llava_video_realtime_*`` (realtime assistant
text) and ``llava_video_qa_*`` (ordinary video QA).  Many rows reference the
same video and differ only in annotation, so the codec stage must run once per
UNIQUE video; every sample then points at that video's cached visual tensors.

The video path lives inside the ``messages`` JSON (a ``video_url`` content
item), not in a top-level column.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CATEGORY_REALTIME = "realtime"
CATEGORY_ORDINARY = "ordinary_qa"

# LLaVA path prefixes encode a clip-length bucket, e.g. "0_30_s_...",
# "30_60_s_...", "1_2_m_..." (minutes).  Used to bound debug clip length without
# probing every video.
_BUCKET_SEC = {
    "0_30_s": 30.0,
    "30_60_s": 60.0,
    "1_2_m": 120.0,
    "2_3_m": 180.0,
}


def path_bucket_seconds(video_rel_path: str) -> Optional[float]:
    """Upper bound of the LLaVA clip-length bucket encoded in the path, if any.

    The bucket is a prefix of the first path component, e.g. the component
    ``30_60_s_academic_v0_1`` encodes the 30-60s bucket.
    """
    head = str(video_rel_path).split("/", 1)[0]
    for bucket, secs in _BUCKET_SEC.items():
        if head.startswith(bucket):
            return secs
    return None


@dataclass
class SelectedSample:
    sample_id: str
    messages_json: str
    realtime: bool
    category: str
    video_rel_path: str  # relative to the dataset's data_folder
    data_folder: str
    duration: Optional[float]
    dataset_path: str
    row_index: int
    user_audio: Any = None
    video_start: Optional[float] = None
    video_end: Optional[float] = None
    clip_start_sec: float = 0.0
    clip_end_sec: Optional[float] = None


@dataclass
class Selection:
    samples: List[SelectedSample]
    unique_videos: List[Dict[str, Any]]
    category_counts: Dict[str, int] = field(default_factory=dict)


def _extract_video_url(messages: List[Dict[str, Any]]) -> Optional[str]:
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for item in content:
                if item.get("type") == "video_url":
                    v = item.get("video_url")
                    if isinstance(v, dict):
                        return v.get("url")
                    return v
    return None


def _detect_realtime(messages: List[Dict[str, Any]]) -> bool:
    """Realtime samples carry a numeric ``time`` on user/assistant turns."""
    for m in messages:
        if m.get("role") in ("user", "assistant") and m.get("time") is not None:
            return True
    return False


def _clip_bounds(messages: List[Dict[str, Any]], duration: Optional[float]) -> Tuple[float, Optional[float]]:
    starts, ends = [], []
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for item in content:
                if not isinstance(item, dict):
                    continue
                if item.get("video_start") is not None:
                    starts.append(float(item["video_start"]))
                if item.get("video_end") is not None:
                    ends.append(float(item["video_end"]))
    clip_start = min(starts) if starts else 0.0
    clip_end = max(ends) if ends else duration
    return clip_start, clip_end


def _iter_parquet_rows(path: str, columns: List[str]):
    """Yield rows across ALL row groups (order preserved)."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    for rg in range(pf.metadata.num_row_groups):
        table = pf.read_row_group(rg, columns=columns)
        for row in table.to_pylist():
            yield row


def _read_parquet_rows(
    path: str,
    limit: int,
    seed: int,
    columns: List[str],
    predicate=None,
) -> List[Dict[str, Any]]:
    """Collect up to ``limit`` matching rows, then random-sample them.

    ``predicate`` filters rows before sampling (e.g. short-duration clips).  All
    row groups are scanned so the subset is not biased to the file head.
    """
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    for row in _iter_parquet_rows(path, columns):
        if predicate is not None and not predicate(row):
            continue
        rows.append(row)
    if len(rows) > limit:
        idx = rng.choice(len(rows), size=limit, replace=False)
        rows = [rows[i] for i in sorted(idx.tolist())]
    return rows


def select_debug_samples(cfg: Dict[str, Any]) -> Selection:
    """Build the deduplicated debug selection described by ``cfg``."""
    datasets = cfg["datasets"]
    seed = int(cfg.get("seed", 42))
    max_duration_sec = float(cfg.get("max_duration_sec", 60.0))
    data_folder_root = os.path.expandvars(os.path.expanduser(cfg["data_folder_root"]))

    def _short_enough(row: Dict[str, Any]) -> bool:
        try:
            messages = json.loads(row["messages"])
        except Exception:
            return False
        video_rel = _extract_video_url(messages)
        if not video_rel:
            return False
        bucket = path_bucket_seconds(video_rel)
        if bucket is not None and bucket > max_duration_sec:
            return False
        d = row.get("duration")
        if d is not None and float(d) > max_duration_sec:
            return False
        return True

    samples: List[SelectedSample] = []
    category_counts: Dict[str, int] = {}

    for ds in datasets:
        path = os.path.expandvars(os.path.expanduser(ds["path"]))
        limit = int(ds.get("limit", 1000))
        dataset_data_folder = os.path.join(data_folder_root, ds.get("data_folder", ""))
        columns = ["id", "realtime", "duration", "user_audio", "messages"]
        rows = _read_parquet_rows(path, limit=limit, seed=seed, columns=columns, predicate=_short_enough)
        for i, row in enumerate(rows):
            messages = json.loads(row["messages"])
            video_rel = _extract_video_url(messages)
            if not video_rel:
                continue
            realtime = bool(row.get("realtime")) or _detect_realtime(messages)
            category = CATEGORY_REALTIME if realtime else CATEGORY_ORDINARY
            clip_start, clip_end = _clip_bounds(messages, row.get("duration"))
            samples.append(
                SelectedSample(
                    sample_id=str(row.get("id", f"{os.path.basename(path)}_{i}")),
                    messages_json=row["messages"],
                    realtime=realtime,
                    category=category,
                    video_rel_path=video_rel,
                    data_folder=dataset_data_folder,
                    duration=row.get("duration"),
                    dataset_path=path,
                    row_index=i,
                    user_audio=row.get("user_audio"),
                    clip_start_sec=clip_start,
                    clip_end_sec=clip_end,
                )
            )
            category_counts[category] = category_counts.get(category, 0) + 1

    # Deduplicate videos: one entry per (absolute path).  Samples keep a stable
    # video_key so they can share the cached visual tensors.
    unique: Dict[str, Dict[str, Any]] = {}
    for s in samples:
        abs_path = os.path.join(s.data_folder, s.video_rel_path)
        unique.setdefault(abs_path, {"video_path": abs_path, "video_rel_path": s.video_rel_path})

    return Selection(
        samples=samples,
        unique_videos=[unique[k] for k in sorted(unique.keys())],
        category_counts=category_counts,
    )


def video_key_for(sample: SelectedSample) -> str:
    """Stable, filesystem-safe key for a sample's source video."""
    import hashlib

    abs_path = os.path.join(sample.data_folder, sample.video_rel_path)
    return hashlib.sha1(abs_path.encode("utf-8")).hexdigest()[:16]
