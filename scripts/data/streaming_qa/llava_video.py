#!/usr/bin/env python
# coding=utf-8
"""LLaVA-Video streaming QA pipeline.

Two modes over the four LLaVA-Video parquet files (realtime + three ordinary QA
shards):

* ``extract``  - read every annotation of each source video (realtime and
  ordinary QA alike), call the text extractor, and write one candidate evidence
  table per video plus a merged ``evidence.parquet``.
* ``refill``   - call the vision model on the requested interval and record its
  dense caption at the interval end.
* ``generate`` - give the text model a numbered time+fact timeline, write A/B/C QA
  and streaming caption samples that cite timeline numbers, run the step-5
  program-only checks, and export a new messages parquet.
* ``check``    - run the exported samples through the stream/codec processors.

Covers the doc's steps 1-6 (no model review in step 5).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, os.path.dirname(_SCRIPT_DIR))  # scripts/data, for codec_prep
_REPO_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", "..", ".."))
if os.path.isdir(os.path.join(_REPO_ROOT, "src")):
    sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from common import (
    EVIDENCE_FIELDS,
    MODALITIES,
    TASKS,
    Annotation,
    Evidence,
    TextClient,
    annotations_from_row,
    evidence_path,
    extract_frames_b64,
    iter_parquet_rows,
    read_video_evidence,
    report_usage,
    video_key,
    write_evidence_parquet,
    write_video_evidence,
)

DATA_ROOT = "/sn-post/kckczhang/data/LLaVA-Video-178K"
PARQUET_SUBDIR = "lmms_engine_parquet"
PARQUET_FILES = [
    "llava_video_realtime_103968.parquet",
    "llava_video_qa_shard0_200000_samples.parquet",
    "llava_video_qa_shard1_597773_samples.parquet",
    "llava_video_qa_shard2_597774_samples.parquet",
]

EXTRACT_SYSTEM = (
    "You extract atomic visual facts from video annotations into an evidence table. "
    "You do not watch the video and you must never invent a timestamp. "
    "Reuse the time already present on a turn; a turn without a time stays without one. "
    "Reply with JSON only."
)
EXTRACT_INSTRUCTIONS = """\
You are given every annotation turn attached to one video, each line is JSON with:
  annotation_id, role (user/assistant), time (seconds or null), text.
Assistant/user text may be a timed QA, a proactive description, an agreement or a
paraphrase. Split them into atomic facts.

Return a JSON object:
{
  "evidence": [
    {
      "time_sec": <number or null>,
      "time_end_sec": <number or null>,
      "modality": one of %(modalities)s,
      "fact": "<one atomic observable fact, third person>",
      "entities": ["..."],
      "source_annotation_id": "<annotation_id this fact came from>",
      "supported_tasks": subset of %(tasks)s
    }
  ]
}

Rules:
- Keep the annotation's own time when it has one; copy it, do not recompute.
- Annotations without a time produce evidence with time_sec null.
- Drop pure agreement/acknowledgement turns ("Yeah", "Yes, ...") and duplicate
  restatements of a fact already emitted.
- One fact per item; do not merge separate events.
- supported_tasks: "B" if answerable from the current moment, "C" if it needs
  temporal/state reasoning, "A" if it is an event that could trigger a proactive
  notification, "caption" if it is descriptive. A fact may map to several.

Annotations:
%(annotations)s
"""

GENERATE_SYSTEM = (
    "You write realtime streaming training dialogs grounded ONLY in a given "
    "evidence timeline. You may rephrase and vary question format, but you must not "
    "invent facts or reuse a fact before the time it becomes visible. "
    "Reply with JSON only."
)
GENERATE_INSTRUCTIONS = """\
Evidence timeline for one video, one line per fact, numbered by its reference:

%(timeline)s

A fact is only known from the start time shown on its line; a line with no time
is a static fact known from the beginning.

Write training samples covering these tracks:
- A event trigger: user asks to be notified when an event first appears, or
  whether an event has happened yet; assistant stays quiet/answers no before the
  event, then notifies with the matching phrase.
- B prefix QA: a timed question answerable only from evidence at or before that
  moment; include a variant where the evidence is not yet available.
- C temporal/state QA: ordering, step completion, object/person state changes,
  history recall, cross-turn references.
- caption: streaming description at a requested density (sparse/medium/dense).

Return a JSON object:
{
  "samples": [
    {
      "track": one of ["A", "B", "C", "caption"],
      "realtime": true if turns carry time (A/B/C) else false,
      "messages": [
        {"role": "user", "time": <seconds or null>, "text": "..."},
        {"role": "assistant", "time": <seconds or null>, "text": "..."}
      ],
      "used": [<reference numbers of the timeline lines you used>]
    }
  ]
}

Rules:
- Every assistant answer must be supported by the lines listed in "used".
- Never use a fact before its start time; keep turns in non-decreasing time order.
- Vary answer form (short answer, sentence, fill-in, true/false, ordering, MCQ).
- Do not copy the timeline wording verbatim; write natural user prompts.
- Produce at most %(max_samples)d samples.
"""

REFILL_SYSTEM = (
    "You watch sampled frames covering one interval of a video and write a single "
    "dense caption of that whole interval. You only describe what the frames show. "
    "Reply with JSON only."
)
REFILL_INSTRUCTIONS = """\
The interval [%(start).2f, %(end).2f] seconds is the 8 seconds right before the
moment a question must be answered (frame index 0 = %(start).2f s).

A missing detail was requested:
  detail: %(detail)s
  reason: %(reason)s

Write ONE dense caption of what happens in these 8 seconds, in this order:
- who is present,
- the scene and the spatial layout (where objects/people are),
- the actions and the order in which they happen.

Return a JSON object:
{
  "caption": "<dense caption of the whole interval>",
  "entities": ["..."],
  "supported_tasks": subset of %(tasks)s
}
If the frames do not show the requested detail, return {"caption": ""}.
"""


def build_client(args: argparse.Namespace, no_thinking: Optional[bool] = None) -> TextClient:
    """Plain OpenAI-compatible client: only base_url + model change per server."""
    return TextClient(
        args.base_url,
        args.model,
        args.api_key,
        args.timeout,
        args.retries,
        args.reasoning_effort,
        args.max_tokens,
        args.stream,
        args.no_thinking if no_thinking is None else no_thinking,
        getattr(args, "max_connections", 512),
    )


# --- extract mode ----------------------------------------------------------


ANNOTATION_BUCKETS = 256


def annotation_bucket_path(ann_dir: str, vid: str) -> str:
    bucket = int(vid[:8], 16) % ANNOTATION_BUCKETS
    return os.path.join(ann_dir, f"bucket-{bucket:03d}.jsonl")


def load_target_videos(path: Optional[str], data_root: str) -> Optional[set]:
    """Read a target-video allowlist (one video_id or abs/relative path per line)."""
    if not path:
        return None
    targets = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if os.sep in line or line.endswith(".mp4"):
                abs_path = line if os.path.isabs(line) else os.path.join(data_root, line)
                targets.add(video_key(os.path.abspath(abs_path)))
            else:
                targets.add(line)
    return targets


def build_annotation_index(
    parquet_dir: str,
    data_root: str,
    out_dir: str,
    files: List[str],
    max_rows: int = 0,
    targets: Optional[set] = None,
) -> int:
    """Stream all parquet files into hash-bucketed per-video annotation JSONL.

    Per-video files would exhaust file descriptors across ~180k videos, so
    annotations land in a fixed number of buckets keyed by the video_id hash.
    ``targets``, when set, keeps only those video_ids.
    """
    ann_dir = os.path.join(out_dir, "annotations")
    os.makedirs(ann_dir, exist_ok=True)
    for name in os.listdir(ann_dir):
        if name.startswith("bucket-"):
            os.remove(os.path.join(ann_dir, name))
    handles: Dict[int, Any] = {}
    vids = set()
    written = 0
    try:
        for name in files:
            path = os.path.join(parquet_dir, name)
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            row_id = 0
            for row in iter_parquet_rows(path):
                row_id += 1
                if max_rows and row_id > max_rows:
                    break
                for ann in annotations_from_row(row, name, data_root):
                    if targets is not None and ann.video_id not in targets:
                        continue
                    bucket = int(ann.video_id[:8], 16) % ANNOTATION_BUCKETS
                    handle = handles.get(bucket)
                    if handle is None:
                        handle = open(
                            os.path.join(ann_dir, f"bucket-{bucket:03d}.jsonl"),
                            "a",
                            encoding="utf-8",
                        )
                        handles[bucket] = handle
                    handle.write(json.dumps(ann.__dict__, ensure_ascii=False) + "\n")
                    vids.add(ann.video_id)
                    written += 1
                if row_id % 50000 == 0:
                    print(f"  [index] {name}: {row_id} rows, {written} annotations", flush=True)
    finally:
        for handle in handles.values():
            handle.close()
    print(f"  [index] videos={len(vids)} annotations={written}")
    return len(vids)


def list_indexed_videos(ann_dir: str) -> List[str]:
    vids = set()
    for name in os.listdir(ann_dir):
        if not name.startswith("bucket-"):
            continue
        with open(os.path.join(ann_dir, name), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    vids.add(json.loads(line)["video_id"])
    return sorted(vids)


def load_annotations(ann_dir: str, vid: str) -> List[Annotation]:
    path = annotation_bucket_path(ann_dir, vid)
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if payload["video_id"] == vid:
                out.append(Annotation(**payload))
    return out


def chunk_annotations(annotations: List[Annotation], max_chars: int) -> List[List[Annotation]]:
    chunks: List[List[Annotation]] = []
    current: List[Annotation] = []
    size = 0
    for ann in annotations:
        line_len = len(ann.text) + 80
        if current and size + line_len > max_chars:
            chunks.append(current)
            current = []
            size = 0
        current.append(ann)
        size += line_len
    if current:
        chunks.append(current)
    return chunks


def normalize_evidence(
    vid: str,
    raw_items: List[Dict[str, Any]],
    ann_map: Dict[str, Annotation],
    duration: Optional[float],
) -> List[Evidence]:
    """Turn one row's raw extractor output into Evidence (ids assigned later)."""
    out: List[Evidence] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        fact = str(item.get("fact") or "").strip()
        if not fact:
            continue
        source_id = str(item.get("source_annotation_id") or "")
        source_ann = ann_map.get(source_id)
        time_sec = item.get("time_sec")
        if time_sec is None and source_ann is not None:
            time_sec = source_ann.time_sec
        if time_sec is not None:
            time_sec = float(time_sec)
            if duration and time_sec > float(duration) + 1.0:
                continue
        time_end = item.get("time_end_sec")
        time_end = float(time_end) if time_end is not None else None
        modality = str(item.get("modality") or "visual")
        if modality not in MODALITIES:
            modality = "visual"
        tasks = [t for t in (item.get("supported_tasks") or []) if t in TASKS]
        out.append(
            Evidence(
                evidence_id="",
                video_id=vid,
                time_sec=time_sec,
                time_end_sec=time_end,
                modality=modality,
                fact=fact,
                entities=[str(e) for e in (item.get("entities") or [])],
                source_annotation_id=source_id,
                source_text=source_ann.text if source_ann else "",
                provenance="text_extractor",
                supported_tasks=tasks,
            )
        )
    return out


def _fact_key(fact: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", fact.lower()).strip()


def merge_evidence(evidence: List[Evidence]) -> List[Evidence]:
    """Deduplicate facts across a video's rows, then assign final ids.

    Rows for the same video (realtime + QA shards) overlap, so the same fact is
    extracted more than once. Keep the first occurrence and union the tasks.
    """
    merged: List[Evidence] = []
    seen: Dict[str, Evidence] = {}
    for item in evidence:
        key = _fact_key(item.fact)
        if not key:
            continue
        existing = seen.get(key)
        if existing is not None:
            for task in item.supported_tasks:
                if task not in existing.supported_tasks:
                    existing.supported_tasks.append(task)
            if existing.time_sec is None and item.time_sec is not None:
                existing.time_sec = item.time_sec
            continue
        seen[key] = item
        merged.append(item)
    for index, item in enumerate(merged, 1):
        item.evidence_id = f"{item.video_id}-e{index:04d}"
    return merged


def group_annotations_by_row(annotations: List[Annotation]) -> List[List[Annotation]]:
    """Group a video's annotations into one list per source parquet row."""
    groups: Dict[tuple, List[Annotation]] = {}
    order: List[tuple] = []
    for ann in annotations:
        key = (ann.source_file, ann.source_row_id)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(ann)
    return [groups[key] for key in order]


def extract_row(
    vid: str,
    group: List[Annotation],
    duration: Optional[float],
    client: TextClient,
    max_chars: int,
) -> List[Evidence]:
    """Extract evidence from ONE source row (a subset of a video's annotations)."""
    ann_map = {a.annotation_id: a for a in group}
    evidence: List[Evidence] = []
    for chunk in chunk_annotations(group, max_chars):
        lines = [
            json.dumps(
                {
                    "annotation_id": a.annotation_id,
                    "role": a.role,
                    "time": a.time_sec,
                    "text": a.text,
                },
                ensure_ascii=False,
            )
            for a in chunk
        ]
        prompt = EXTRACT_INSTRUCTIONS % {
            "modalities": list(MODALITIES),
            "tasks": list(TASKS),
            "annotations": "\n".join(lines),
        }
        parsed = client.chat_json(EXTRACT_SYSTEM, prompt)
        if not isinstance(parsed, dict):
            raise ValueError("extractor did not return a JSON object")
        evidence.extend(normalize_evidence(vid, parsed.get("evidence") or [], ann_map, duration))
    return evidence


def iter_row_tasks(ann_dir: str, vids: Optional[set], skip_done: bool, out_dir: str):
    """Yield (vid, group, duration, video_url) for every row of every video.

    Reads each bucket file once and groups by video_id in that pass; rescanning
    a bucket per video would be O(videos x bucket_size). Row-level units let one
    video fan out across many workers. ``vids=None`` keeps every indexed video.
    """
    for name in sorted(os.listdir(ann_dir)):
        if not name.startswith("bucket-"):
            continue
        by_vid: Dict[str, List[Annotation]] = {}
        with open(os.path.join(ann_dir, name), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                vid = payload["video_id"]
                if vids is not None and vid not in vids:
                    continue
                by_vid.setdefault(vid, []).append(Annotation(**payload))
        for vid, annotations in by_vid.items():
            if skip_done and os.path.exists(evidence_path(out_dir, vid)):
                continue
            duration = next((a.duration for a in annotations if a.duration), None)
            video_url = annotations[0].video_url
            for group in group_annotations_by_row(annotations):
                yield vid, group, duration, video_url


def run_extract(args: argparse.Namespace) -> int:
    parquet_dir = os.path.join(args.data_root, PARQUET_SUBDIR)
    files = args.files or PARQUET_FILES
    os.makedirs(args.output_dir, exist_ok=True)

    ann_dir = os.path.join(args.output_dir, "annotations")
    existing = [
        name for name in os.listdir(ann_dir) if name.startswith("bucket-")
    ] if os.path.isdir(ann_dir) else []
    if existing and not args.reindex:
        print(f"[extract] reusing {len(existing)} annotation bucket(s); pass --reindex to rebuild", flush=True)
    else:
        targets = load_target_videos(args.target_videos, args.data_root)
        print(f"[extract] indexing {len(files)} parquet file(s)"
              + (f" for {len(targets)} target video(s)" if targets else ""), flush=True)
        build_annotation_index(parquet_dir, args.data_root, args.output_dir, files, args.max_rows, targets)

    target_vids: Optional[set] = None
    if args.limit:
        target_vids = set(list_indexed_videos(ann_dir)[: args.limit])
        print(f"[extract] extracting evidence for {len(target_vids)} video(s)", flush=True)
    else:
        print("[extract] extracting evidence for all indexed video(s)", flush=True)

    # Stream one bucket at a time so memory stays bounded; each bucket holds all
    # rows of its videos, so per-video merge state never spans buckets.
    completed = 0
    videos_written = 0
    evidence_by_video: Dict[str, List[Evidence]] = {}
    meta_by_video: Dict[str, Dict[str, Any]] = {}
    pending: Dict[str, int] = {}
    current_bucket: Optional[str] = None

    def finish_video(vid: str) -> None:
        nonlocal videos_written
        merged = merge_evidence(evidence_by_video.pop(vid, []))
        write_video_evidence(args.output_dir, vid, merged, meta_by_video.get(vid, {}))
        meta_by_video.pop(vid, None)
        videos_written += 1

    def handle_bucket() -> None:
        """Submit every row task of the current bucket and drain it."""
        nonlocal completed
        if not pending:
            return
        futures = {
            pool.submit(extract_row, vid, group, duration, client, args.max_chars): vid
            for vid, group, duration, _url in bucket_tasks
        }
        for future in as_completed(futures):
            vid = futures[future]
            try:
                evidence_by_video.setdefault(vid, []).extend(future.result())
            except Exception as error:  # noqa: BLE001
                print(f"  [extract] FAIL row of {vid}: {error}", flush=True)
            completed += 1
            pending[vid] -= 1
            if pending[vid] == 0:
                finish_video(vid)
            if completed % 50 == 0:
                print(f"  [extract] {completed} rows, {videos_written} video(s) done", flush=True)

    # Fact extraction is a direct JSON dump; reasoning only burns tokens.
    with build_client(args, no_thinking=True) as client:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            bucket_tasks: List[Any] = []
            for vid, group, duration, video_url in iter_row_tasks(
                ann_dir, target_vids, args.skip_done, args.output_dir
            ):
                bucket_vid = annotation_bucket_path(ann_dir, vid)
                if current_bucket is not None and bucket_vid != current_bucket:
                    handle_bucket()
                    bucket_tasks = []
                    pending = {}
                current_bucket = bucket_vid
                meta = meta_by_video.setdefault(
                    vid, {"video_url": video_url, "duration": duration, "num_rows": 0}
                )
                meta["num_rows"] += 1
                pending[vid] = pending.get(vid, 0) + 1
                bucket_tasks.append((vid, group, duration, video_url))
            handle_bucket()

        rows = collect_evidence_rows(os.path.join(args.output_dir, "evidence"))
        path = write_evidence_parquet(args.output_dir, rows)
        report_usage("extract", client.snapshot_usage(), os.path.join(args.output_dir, "usage_extract.json"))
    print(f"[extract] videos={videos_written} rows={completed} "
          f"evidence_rows={len(rows)} -> {path}", flush=True)
    return 0


def collect_evidence_rows(evidence_dir: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not os.path.isdir(evidence_dir):
        return rows
    for name in sorted(os.listdir(evidence_dir)):
        if not name.endswith(".json"):
            continue
        payload = read_video_evidence(os.path.join(evidence_dir, name))
        for item in payload.get("evidence", []):
            rows.append({field: item.get(field) for field in EVIDENCE_FIELDS})
    return rows


# --- refill mode (step 3) --------------------------------------------------


def refill_one_video(
    vid: str,
    evidence_dir: str,
    out_dir: str,
    client: TextClient,
    lookback: float,
    frame_fps: float,
    skip_done: bool,
) -> Dict[str, Any]:
    """Dense-caption requested intervals with the vision model; append evidence."""
    path = os.path.join(evidence_dir, f"{vid}.json")
    payload = read_video_evidence(path)
    requests = payload.get("missing_detail_requests") or []
    if not requests:
        return {"video_id": vid, "status": "no_requests", "added": 0}
    if skip_done and payload.get("refilled"):
        return {"video_id": vid, "status": "skipped", "added": 0}
    video_url = payload.get("video_url")
    duration = payload.get("duration")
    if not video_url or not os.path.exists(video_url):
        return {"video_id": vid, "status": "missing_video", "added": 0}

    existing = payload.get("evidence", [])
    added: List[Evidence] = []
    for request in requests:
        detail = str(request.get("detail") or "").strip()
        if not detail:
            continue
        moment = request.get("time_sec")
        if moment is None:
            moment = request.get("time_range") or None
            moment = moment[0] if isinstance(moment, list) and moment else None
        moment = float(moment) if moment is not None else None
        if moment is None:
            # No point given: treat the whole clip as one lookback window ending at its duration.
            moment = float(duration) if duration else lookback
        start = max(0.0, moment - lookback)
        end = moment
        images = extract_frames_b64(video_url, start, end, fps=frame_fps)
        if not images:
            continue
        prompt = REFILL_INSTRUCTIONS % {
            "start": start,
            "end": end,
            "detail": detail,
            "reason": request.get("reason") or "",
            "tasks": list(TASKS),
        }
        parsed = client.chat_vision_json(REFILL_SYSTEM, prompt, images)
        caption = ""
        entities: List[str] = []
        tasks: List[str] = []
        if isinstance(parsed, dict):
            caption = str(parsed.get("caption") or "").strip()
            entities = [str(e) for e in (parsed.get("entities") or [])]
            tasks = [t for t in (parsed.get("supported_tasks") or []) if t in TASKS]
        if not caption:
            continue
        # The caption describes [start, moment], so it is only fully known at the
        # requested moment: record it there so no prefix can use it earlier.
        added.append(
            Evidence(
                evidence_id="",
                video_id=vid,
                time_sec=moment,
                time_end_sec=moment,
                modality="visual",
                fact=caption,
                entities=entities,
                source_annotation_id="",
                source_text="",
                provenance="vision_refill",
                supported_tasks=tasks,
            )
        )
    for offset, item in enumerate(added):
        item.evidence_id = f"{vid}-r{offset + 1:04d}"
    payload["evidence"] = existing + [e.as_row() for e in added]
    payload["refilled"] = True
    write_video_evidence(out_dir, vid, payload["evidence"], {k: v for k, v in payload.items() if k != "evidence"})
    return {"video_id": vid, "status": "ok", "added": len(added)}


def run_refill(args: argparse.Namespace) -> int:
    evidence_dir = os.path.join(args.evidence_dir, "evidence")
    if not os.path.isdir(evidence_dir):
        raise FileNotFoundError(f"missing evidence dir: {evidence_dir}")
    vids = sorted(name[:-5] for name in os.listdir(evidence_dir) if name.endswith(".json"))
    if args.limit:
        vids = vids[: args.limit]
    print(f"[refill] checking {len(vids)} video(s)")
    total = 0
    # Caption is a direct description; no reasoning needed.
    with build_client(args, no_thinking=True) as client:
        for i, vid in enumerate(vids, 1):
            try:
                result = refill_one_video(
                    vid, evidence_dir, args.evidence_dir, client,
                    args.refill_lookback, args.refill_fps, args.skip_done,
                )
                total += result["added"]
            except Exception as error:  # noqa: BLE001
                print(f"  [refill] FAIL {vid}: {error}", flush=True)
            if i % 50 == 0:
                print(f"  [refill] {i}/{len(vids)} added={total}", flush=True)
        report_usage("refill", client.snapshot_usage(), os.path.join(args.evidence_dir, "usage_refill.json"))
    print(f"[refill] added={total} evidence rows")
    return 0


# --- generate mode ---------------------------------------------------------


def build_messages(video_url: str, turns: List[Dict[str, Any]], realtime: bool) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a helpful assistant."}],
        },
        {
            "role": "user",
            "content": [{"type": "video_url", "video_url": {"url": video_url}}],
        },
    ]
    if realtime:
        messages[0]["time"] = None
        messages[1]["time"] = None
    for turn in turns:
        message: Dict[str, Any] = {
            "role": turn["role"],
            "content": [{"type": "text", "text": turn["text"]}],
        }
        if realtime:
            message["time"] = turn.get("time")
        messages.append(message)
    return messages


def generate_one_video(
    vid: str,
    evidence_dir: str,
    client: TextClient,
    data_root: str,
    max_samples: int,
) -> Dict[str, Any]:
    payload = read_video_evidence(os.path.join(evidence_dir, f"{vid}.json"))
    evidence = payload.get("evidence", [])
    if not evidence:
        return {"rows": [], "status": "empty"}
    # Model sees a numbered timeline (time + fact only); the number maps back to
    # the real evidence_id used by the program checks and stored in the parquet.
    timeline_lines = []
    for ref, e in enumerate(evidence, 1):
        time_sec = e.get("time_sec")
        time_end = e.get("time_end_sec")
        if time_sec is None:
            stamp = "(no time)"
        elif time_end is not None and float(time_end) != float(time_sec):
            stamp = f"{float(time_sec):.2f}-{float(time_end):.2f}s"
        else:
            stamp = f"{float(time_sec):.2f}s"
        timeline_lines.append(f"[{ref}] {stamp} {e.get('fact')}")
    prompt = GENERATE_INSTRUCTIONS % {
        "timeline": "\n".join(timeline_lines),
        "max_samples": max_samples,
    }
    parsed = client.chat_json(GENERATE_SYSTEM, prompt)
    samples = parsed.get("samples") if isinstance(parsed, dict) else None
    if not samples:
        return {"rows": [], "status": "no_samples"}

    abs_url = payload.get("video_url", "")
    rel_url = os.path.relpath(abs_url, data_root) if abs_url else ""
    rows = []
    for i, sample in enumerate(samples):
        turns = sample.get("messages") or []
        if not turns or not any(t.get("role") == "assistant" for t in turns):
            continue
        if not any(t.get("role") == "user" for t in turns):
            continue
        realtime = bool(sample.get("realtime"))
        if realtime and any(t.get("time") is None for t in turns):
            continue
        cited = []
        for ref in sample.get("used") or []:
            try:
                index = int(ref)
            except (TypeError, ValueError):
                continue
            if 1 <= index <= len(evidence):
                cited.append(evidence[index - 1]["evidence_id"])
        if not cited:
            continue
        clean_turns = [
            {"role": t["role"], "time": t.get("time"), "text": str(t.get("text") or "").strip()}
            for t in turns
            if t.get("role") in ("user", "assistant") and str(t.get("text") or "").strip()
        ]
        rows.append(
            {
                "id": f"{vid}-{sample.get('track', 'S')}-{i:04d}",
                "realtime": realtime,
                "duration": payload.get("duration"),
                "user_audio": None,
                "messages": json.dumps(build_messages(rel_url, clean_turns, realtime), ensure_ascii=False),
                "track": sample.get("track", ""),
                "evidence_ids": ",".join(cited),
            }
        )
    if rows:
        rows = filter_rows(rows, evidence)
    return {"rows": rows, "status": "ok"}


def filter_rows(
    rows: List[Dict[str, Any]],
    evidence: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Step 5 program-only checks; returns kept rows (no model call).

    Required fields, evidence id existence, turn order, evidence not used before
    its time.
    """
    valid = {e["evidence_id"]: e for e in evidence}
    hard_kept: List[Dict[str, Any]] = []
    for row in rows:
        turns = json.loads(row["messages"])
        rt = row["realtime"]
        cited = [c for c in row["evidence_ids"].split(",") if c]
        if not cited or any(c not in valid for c in cited):
            continue
        # Only text turns matter; the media (video_url) turn carries no time.
        def _turn_text(turn: Dict[str, Any]) -> str:
            content = turn.get("content")
            if isinstance(content, list):
                return "".join(
                    str(item.get("text") or "")
                    for item in content
                    if isinstance(item, dict) and item.get("type") == "text"
                ).strip()
            return str(content or "").strip()

        text_turns = [
            t
            for t in turns
            if t.get("role") in ("user", "assistant") and _turn_text(t)
        ]
        if not text_turns:
            continue
        times = [t.get("time") for t in text_turns]
        if rt and any(t is None for t in times):
            continue
        if all(t is not None for t in times) and times != sorted(times):
            continue
        # Untimed tracks (caption, plain QA) have no visible cutoff; the evidence
        # existence check above is all the program can assert.
        latest = max((t for t in times if t is not None), default=None)
        if latest is None:
            hard_kept.append(row)
            continue
        if all(
            valid[cid].get("time_sec") is None or float(valid[cid]["time_sec"]) <= float(latest) + 1.0
            for cid in cited
        ):
            hard_kept.append(row)
    return hard_kept


def run_generate(args: argparse.Namespace) -> int:
    evidence_dir = os.path.join(args.evidence_dir, "evidence")
    if not os.path.isdir(evidence_dir):
        raise FileNotFoundError(f"missing evidence dir: {evidence_dir}")
    vids = sorted(name[:-5] for name in os.listdir(evidence_dir) if name.endswith(".json"))
    if args.limit:
        vids = vids[: args.limit]
    print(f"[generate] generating from {len(vids)} video(s)")

    import pyarrow as pa
    import pyarrow.parquet as pq

    output_path = args.output_parquet
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    # Explicit schema: nullable "duration" is common, but a later real float must
    # not force a type change that pyarrow's writer would reject.
    schema = pa.schema(
        [
            ("id", pa.string()),
            ("realtime", pa.bool_()),
            ("duration", pa.float64()),
            ("user_audio", pa.string()),
            ("messages", pa.string()),
            ("track", pa.string()),
            ("evidence_ids", pa.string()),
        ]
    )
    writer = None
    total = 0
    failed = 0
    with build_client(args) as client:
        for i, vid in enumerate(vids, 1):
            try:
                result = generate_one_video(
                    vid, evidence_dir, client, args.data_root, args.max_samples
                )
            except Exception as error:  # noqa: BLE001
                failed += 1
                print(f"  [generate] FAIL {vid}: {error}", flush=True)
                continue
            rows = result["rows"]
            if not rows:
                continue
            table = pa.Table.from_pylist(rows, schema=schema)
            if writer is None:
                writer = pq.ParquetWriter(output_path, schema)
            writer.write_table(table)
            total += len(rows)
            print(f"  [generate] {i}/{len(vids)} {vid} rows={len(rows)} total={total}", flush=True)
    if writer is not None:
        writer.close()
    usage_path = os.path.join(os.path.dirname(os.path.abspath(output_path)), "usage_generate.json")
    report_usage("generate", client.snapshot_usage(), usage_path)
    print(f"[generate] rows={total} failed={failed} -> {output_path}")
    return 0


# --- check mode (step 6) ---------------------------------------------------


def _build_processor(processor_type: str, processor_name: str, extra_kwargs: Dict[str, Any]):
    from lmms_engine.datasets.processor.config import ProcessorConfig
    from lmms_engine.mapping_func import DATAPROCESSOR_MAPPING

    from aero_realtime.integration import register_dataset_and_processor

    register_dataset_and_processor()

    config = ProcessorConfig(
        processor_name=processor_name, processor_type=processor_type, extra_kwargs=extra_kwargs
    )
    processor = DATAPROCESSOR_MAPPING[processor_type](config)
    processor.build()
    return processor


def _load_video_inputs(video_path: str, duration: Optional[float]):
    """Reuse the training-time on-the-fly codec path to get one prepared sample."""
    import numpy as np

    from aero_realtime.dataset.aero_realtime_codec.iterable import (
        _codec_args,
        _frame_pts_from_ids,
        _restore_sparse_frames,
        _slice_sparse_video,
    )
    from codec_video_prep import run_preinfer_memory

    codec = _codec_args(
        {
            "sample_fps": 30,
            "sample_fps_by_duration": [
                {"max_duration_sec": 120, "sample_fps": 30},
                {"max_duration_sec": 540, "sample_fps": 8},
                {"max_duration_sec": 1800, "sample_fps": 2},
                {"sample_fps": 1},
            ],
        },
        float(duration or 0.0),
    )
    try:
        result = run_preinfer_memory(video_path, **codec)
    except RuntimeError:
        result = run_preinfer_memory(video_path, **{**codec, "disable_target_only": True})
    hb, wb = (int(x) for x in result.summary["hb_wb"])
    fps = float(result.summary.get("fps") or 0.0)
    frame_ids = result.frame_ids.tolist()
    sparse = _restore_sparse_frames(
        canvases=np.asarray(result.canvases_rgb).transpose(0, 3, 1, 2),
        src_positions=result.src_patch_positions,
        frame_ids=frame_ids,
        frame_pts=_frame_pts_from_ids(frame_ids, fps),
        grid_hw=[(hb, wb)] * len(frame_ids),
        gop_ids=[0] * len(frame_ids),
        images_per_group=int(codec["images_per_group"]),
        patch_size=int(codec["patch"]),
        block_size=int(codec["block_size"]),
    )
    from codec_prep.audio import build_clip_audio

    waveform = build_clip_audio(
        video_path=video_path,
        target_sr=16000,
        clip_start=0.0,
        clip_end=None,
        user_audio_entries=None,
        data_folder=None,
    )
    return sparse, waveform


def run_check(args: argparse.Namespace) -> int:
    import pyarrow.parquet as pq

    table = pq.read_table(args.output_parquet)
    rows = table.to_pylist()
    if args.limit:
        rows = rows[: args.limit]
    print(f"[check] {len(rows)} sample(s) from {args.output_parquet}")

    extra_kwargs = {"rt_pad_label_mask_ratio": 0.0, "codec_patch_size": 16, "codec_block_size": 2}
    processors = {}
    specs = (
        ("codec", "aero_realtime_codec", args.processor_name, {}),
        ("stream", "aero_realtime_stream", args.stream_processor_name, {"default_text_hz": 13}),
    )
    for label, proc_type, proc_name, extra in specs:
        kwargs = {**extra_kwargs, **extra}
        processors[label] = _build_processor(proc_type, proc_name, kwargs)

    cache: Dict[str, Any] = {}
    for row in rows:
        messages = json.loads(row["messages"])
        video_url = None
        for message in messages:
            for item in message.get("content") or []:
                if isinstance(item, dict) and item.get("type") == "video_url":
                    value = item.get("video_url")
                    video_url = value.get("url") if isinstance(value, dict) else value
        if not video_url:
            continue
        abs_url = video_url if os.path.isabs(video_url) else os.path.join(args.data_root, video_url)
        if not os.path.exists(abs_url):
            print(f"  [check] {row['id']}: video missing, skipped")
            continue
        if abs_url not in cache:
            try:
                cache[abs_url] = _load_video_inputs(abs_url, row.get("duration"))
            except Exception as error:  # noqa: BLE001
                cache[abs_url] = None
                print(f"  [check] {row['id']}: decode FAIL {error}", flush=True)
        loaded = cache[abs_url]
        if loaded is None:
            continue
        sparse, waveform = loaded
        for label, processor in processors.items():
            try:
                sample = processor.process_prepared(
                    messages_json=row["messages"],
                    realtime=bool(row["realtime"]),
                    sparse_patches=sparse.patches,
                    sparse_positions=sparse.patch_positions,
                    frame_pts=sparse.frame_pts,
                    frame_patch_counts=sparse.frame_patch_counts,
                    frame_grid_hw=sparse.frame_grid_hw,
                    frame_gop_ids=sparse.frame_gop_ids,
                    audio_waveform=waveform,
                    audio_sampling_rate=16000,
                    text_hz=None,
                )
            except Exception as error:  # noqa: BLE001
                print(f"  [check] {row['id']} [{label}]: FAIL {error}", flush=True)
                continue
            input_ids = sample["input_ids"].reshape(-1)
            labels = sample["labels"].reshape(-1)
            supervised = int((labels != -100).sum())
            text_stream = sample["text_stream_ids"].reshape(-1)
            n_pad = int((text_stream == processor.rt_pad_id).sum())
            n_video = int((input_ids == processor.video_token_id).sum())
            print(
                f"  [check] {row['id']} [{label}] track={row.get('track')} "
                f"tokens={input_ids.numel()} supervised={supervised} "
                f"rt_pad={n_pad} video_tokens={n_video}"
            )
    return 0


# --- cli -------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLaVA-Video streaming QA pipeline")
    parser.add_argument("--mode", choices=("extract", "generate", "check"), required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default=None)
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--reasoning-effort", choices=("off", "minimal", "low", "medium", "high"), default=None)
    parser.add_argument("--no-stream", dest="stream", action="store_false", default=True)
    parser.add_argument("--no-thinking", action="store_true", help="disable reasoning (sglang enable_thinking=False)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-connections", type=int, default=512, help="HTTP connection pool size")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--data-root", default=DATA_ROOT)

    parser.add_argument("--output-dir", default="work/llava_video")
    parser.add_argument("--files", nargs="*", help="parquet basenames (default: all four)")
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--max-rows", type=int, default=0, help="cap source rows per parquet (0 = all)")
    parser.add_argument("--target-videos", help="file listing video_ids or paths to keep (test subset)")
    parser.add_argument("--reindex", action="store_true", help="rebuild annotation buckets even if present")
    parser.add_argument("--skip-done", action="store_true")

    parser.add_argument("--evidence-dir", default="work/llava_video")
    parser.add_argument("--output-parquet", default="work/llava_video/generated_qa.parquet")
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--refill-lookback", type=float, default=8.0, help="seconds before the point to caption")
    parser.add_argument("--refill-fps", type=float, default=2.0, help="frames per second fed to refill")
    parser.add_argument(
        "--processor-name",
        default="/sn-post/kckczhang/checkpoints/aero-realtime-codec-8B-init",
        help="codec init checkpoint dir used by the step-6 processor check",
    )
    parser.add_argument(
        "--stream-processor-name",
        default="/sn-post/kckczhang/checkpoints/aero-realtime-stream-qwen3-vl-8B-init",
        help="stream init checkpoint dir used by the step-6 processor check",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.mode == "extract":
        return run_extract(args)
    if args.mode == "check":
        return run_check(args)
    return run_generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
