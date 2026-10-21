#!/usr/bin/env python3
# coding=utf-8
"""Convert LLaVA-OneVision-2 caption_v0 summaries into dense streaming captions.

Program-only (no model calls). Each source annotation is a long Markdown summary
whose Motion/Background/Highlight sections carry ``**0-13 seconds**`` style
interval bullets; gt10min rows already use ``## Segment N: 0.0s - 6.0s`` headers.
Those intervals become timed assistant turns in the LLaVA-Video realtime parquet
layout (``id, realtime, duration, user_audio, messages``).

Only rows whose video exists locally are converted. Rows without any parseable
time interval are skipped. Output lands in
``<data-root>/parquet/<split>/`` with the split and QA count in the filename.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

ANN_ROOT = "/sn-post/kckczhang/data/LLaVA-OneVision-2-Data/mid_training_video"
DEFAULT_OUT_ROOT = "/sn-post/kckczhang/data/LLaVA-OneVision-2-Data/parquet"

# split -> (video root, annotation jsonl, mapping csv)
SPLITS: Dict[str, Dict[str, str]] = {
    "30s": {
        "video_root": "/Youtu-VITA-R/data/mvp-lab/LLaVA-OneVision-2-Data/mid_training_video",
        "ann": "split_30s.jsonl",
        "mapping": "mapping_30s.csv",
    },
    "60s": {
        "video_root": "/Youtu-VITA-R/data/mvp-lab/LLaVA-OneVision-2-Data/mid_training_video",
        "ann": "split_60s.jsonl",
        "mapping": "mapping_60s.csv",
    },
    "180s": {
        "video_root": "/sn-post/kckczhang/data/LLaVA-OneVision-2-Data-Part2",
        "ann": "split_180s.jsonl",
        "mapping": "mapping_180s.csv",
    },
    "gt10min": {
        "video_root": "/sn-post/kckczhang/data/LLaVA-OneVision-2-Data-Part2",
        "ann": "split_gt10min.jsonl",
        "mapping": "mapping_gt10min.csv",
    },
}

TIME_RANGE_RE = re.compile(
    r"(?P<a>\d+(?:\.\d+)?)\s*(?:-|–|—|to)\s*(?P<b>\d+(?:\.\d+)?)\s*"
    r"s(?:ec(?:ond)?s?)?\b",
    re.IGNORECASE,
)
SEGMENT_RE = re.compile(
    r"^#{1,6}\s*(?:Segment\s*\d+[^\n]*?)?"
    r"(?P<a>\d+(?::\d{2}){1,2}|\d+(?:\.\d+)?)\s*"
    r"(?:s(?:ec(?:ond)?s?)?)?\s*(?:[-–—]|to)\s*"
    r"(?P<b>\d+(?::\d{2}){1,2}|\d+(?:\.\d+)?)\s*"
    r"(?:s(?:ec(?:ond)?s?)?)?(?=\s|[)\r\n]|$)",
    re.IGNORECASE | re.MULTILINE,
)
BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*]\s+|\d+\.\s+|#{1,6}\s*)")
MARKUP_RE = re.compile(r"[*_`]+")
LEADING_CONNECTOR_RE = re.compile(
    r"^(?:at|during|between|from|after|before|in|around|starting(?:\s+at)?|"
    r"the\s+(?:segment|period|interval))\b[\s:,-]*",
    re.IGNORECASE,
)
WRITE_BATCH = 4096


def clean_text(raw: str) -> str:
    text = MARKUP_RE.sub("", raw)
    text = re.sub(r"\(\s*\)", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    # A removed interval can leave a dangling connector such as "At :".
    for _ in range(2):
        stripped = LEADING_CONNECTOR_RE.sub("", text).strip()
        if stripped == text:
            break
        text = stripped
    text = text.strip(" \t:;,-")
    return text.strip()


@dataclass
class Segment:
    start: float
    end: float
    text: str


def parse_segment_headers(content: str) -> List[Segment]:
    """gt10min style: ``## Segment N: 0.0s - 6.0s`` headers with body text."""
    matches = list(SEGMENT_RE.finditer(content))
    segments: List[Segment] = []
    for index, match in enumerate(matches):
        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        lines = []
        for line in content[body_start:body_end].splitlines():
            line = BULLET_PREFIX_RE.sub("", line).strip()
            if line:
                lines.append(line)
        text = clean_text(" ".join(lines))
        stamps = [
            sum(float(part) * 60**index for index, part in enumerate(value.split(":")[::-1]))
            for value in (match.group("a"), match.group("b"))
        ]
        if len(text) >= 15 and stamps[1] > stamps[0]:
            segments.append(Segment(stamps[0], stamps[1], text))
    return segments


def parse_interval_bullets(content: str) -> List[Segment]:
    """30s/60s/180s style: lines carrying ``0-13 seconds`` intervals."""
    segments: List[Segment] = []
    for line in content.splitlines():
        match = TIME_RANGE_RE.search(line)
        if not match:
            continue
        start, end = float(match.group("a")), float(match.group("b"))
        if end <= start:
            continue
        text = line[: match.start()] + " " + line[match.end():]
        text = BULLET_PREFIX_RE.sub("", text)
        text = clean_text(text)
        if len(text) >= 15:
            segments.append(Segment(start, end, text))
    return segments


def dedupe_segments(segments: Iterable[Segment]) -> List[Segment]:
    seen = set()
    out: List[Segment] = []
    for segment in sorted(segments, key=lambda s: (s.end, s.start)):
        key = re.sub(r"[^a-z0-9]+", " ", segment.text.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(segment)
    return out


def parse_caption(content: str) -> List[Segment]:
    headers = parse_segment_headers(content)
    segments = headers if headers else parse_interval_bullets(content)
    return dedupe_segments(segments)


def load_mapping(path: str) -> Dict[str, float]:
    durations: Dict[str, float] = {}
    if not os.path.exists(path):
        return durations
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                start = float(row["start_time"])
                end = float(row["end_time"])
            except (KeyError, TypeError, ValueError):
                continue
            durations[row["dst_path"]] = round(end - start, 3)
    return durations


def video_id(split: str, rel_path: str) -> str:
    digest = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:12]
    return f"{split}-{digest}"


def build_messages(rel_path: str, segments: List[Segment]) -> str:
    messages: List[Dict] = [
        {
            "content": [{"text": "You are a helpful assistant.", "type": "text", "video_url": None}],
            "role": "system",
            "time": None,
        },
        {
            "content": [{"text": None, "type": "video_url", "video_url": {"url": rel_path}}],
            "role": "user",
            "time": None,
        },
    ]
    for segment in segments:
        messages.append(
            {
                "content": [{"text": segment.text, "type": "text", "video_url": None}],
                "role": "assistant",
                "time": segment.end,
            }
        )
    return json.dumps(messages, ensure_ascii=False)


def iter_annotations(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def convert_split(
    split: str,
    spec: Dict[str, str],
    out_root: str,
    limit: int,
    overwrite: bool,
) -> Dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    ann_path = os.path.join(ANN_ROOT, "caption_v0", spec["ann"])
    mapping = load_mapping(os.path.join(ANN_ROOT, "mapping", spec["mapping"]))
    video_root = spec["video_root"]
    out_dir = os.path.join(out_root, split)
    os.makedirs(out_dir, exist_ok=True)

    schema = pa.schema(
        [
            ("id", pa.string()),
            ("realtime", pa.bool_()),
            ("duration", pa.float64()),
            ("user_audio", pa.list_(pa.struct([("path", pa.string()), ("start_time", pa.float64())]))),
            ("messages", pa.string()),
        ]
    )

    writer = None
    tmp_path = os.path.join(out_dir, f".{split}.parquet.tmp")
    rows = 0
    skipped_no_time = 0
    skipped_no_video = 0
    seen_ids = set()
    total = 0
    next_report = 100000

    def stat_exists(rel_path: str) -> Tuple[str, bool]:
        return rel_path, os.path.exists(os.path.join(video_root, rel_path))

    # NFS stat dominates the run; probe video existence in parallel batches.
    pool = ThreadPoolExecutor(max_workers=32)
    pending: List[Tuple[Dict, str]] = []

    def process_batch(batch: List[Tuple[Dict, str]]) -> None:
        nonlocal rows, skipped_no_time, skipped_no_video, writer, next_report
        results = list(pool.map(stat_exists, [rel for _, rel in batch]))
        buffer: List[Dict] = []
        for (record, rel_path), (_, found) in zip(batch, results):
            if not found:
                skipped_no_video += 1
                continue
            content = record["messages"][1]["content"]
            segments = parse_caption(content)
            if not segments:
                skipped_no_time += 1
                continue
            duration = mapping.get(rel_path)
            if duration is None:
                duration = round(max(s.end for s in segments) + 0.5, 3)
            segments = [s for s in segments if s.end <= duration + 2.0]
            if not segments:
                skipped_no_time += 1
                continue
            row_id = video_id(split, rel_path)
            if row_id in seen_ids:
                row_id = f"{row_id}-{rows:05d}"
            seen_ids.add(row_id)
            buffer.append(
                {
                    "id": row_id,
                    "realtime": True,
                    "duration": float(duration),
                    "user_audio": None,
                    "messages": build_messages(rel_path, segments),
                }
            )
        if not buffer:
            return
        if writer is None:
            writer = pq.ParquetWriter(tmp_path, schema)
        writer.write_table(pa.Table.from_pylist(buffer, schema=schema))
        rows += len(buffer)
        if rows >= next_report:
            print(f"  [{split}] {total} scanned, {rows} rows written", flush=True)
            next_report = rows + 100000

    for record in iter_annotations(ann_path):
        total += 1
        if limit and total > limit:
            break
        sources = record.get("images_source") or []
        if not sources:
            continue
        pending.append((record, sources[0]))
        if len(pending) >= 2048:
            process_batch(pending)
            pending = []
    process_batch(pending)
    pool.shutdown()
    if writer is not None:
        writer.close()

    qa_name = f"onevision2_{split}_{rows}qa.parquet"
    final_path = os.path.join(out_dir, qa_name)
    if writer is not None:
        os.replace(tmp_path, final_path)
    elif os.path.exists(tmp_path):
        os.remove(tmp_path)

    manifest = {
        "split": split,
        "parquet": qa_name if writer is not None else None,
        "num_qa": rows,
        "num_scanned": total,
        "skipped_no_time": skipped_no_time,
        "skipped_no_video": skipped_no_video,
        "video_root": video_root,
        "annotation": os.path.join(ANN_ROOT, "caption_v0", spec["ann"]),
        "mapping": os.path.join(ANN_ROOT, "mapping", spec["mapping"]),
        "format": "dense streaming caption (realtime assistant turns with time)",
    }
    if writer is not None or overwrite:
        with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(
        f"[{split}] qa={rows} scanned={total} "
        f"skip_no_video={skipped_no_video} skip_no_time={skipped_no_time} -> {final_path}",
        flush=True,
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    parser.add_argument("--limit", type=int, default=0, help="cap scanned rows per split (0 = all)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    for split in args.splits:
        convert_split(split, SPLITS[split], args.out_root, args.limit, args.overwrite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
