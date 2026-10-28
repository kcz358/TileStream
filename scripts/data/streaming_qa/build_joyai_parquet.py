# coding=utf-8
"""Convert the JoyAI-VL-Interaction cache JSONs into Aero realtime parquet.

The JoyAI release ships annotations as several JSON arrays keyed by a bare
``video_name``.  This script joins every annotation to a locally available
source video and writes the ``lmms_engine`` realtime schema (``id``,
``realtime``, ``duration``, ``user_audio``, ``messages``) split by data folder,
so each parquet loads and concatenates with the existing training manifests.

Rows whose source video cannot be resolved are counted and dropped.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

HF_SNAPSHOT = (
    "/sn-post/kckczhang/.cache/huggingface/hub/datasets--jdopensource--"
    "JoyAI-VL-Interaction/snapshots/6cf9b8383e0fcfeecfe8c12d44499b01b931c98e"
)
DATA_ROOT = "/sn-post/kckczhang/data"
MEDIA_ROOT = "/frankweiliu/kckczhang/data"

ROOTS = {
    "livecc": f"{DATA_ROOT}/Livecc_sft",
    "llava": f"{DATA_ROOT}/LLaVA-Video-178K",
    "timelens": f"{DATA_ROOT}/TimeLens-100K",
    "egoit": f"{DATA_ROOT}/EgoIT-99K",
}

JSON_FILES = [
    "background/background.json",
    "event_grounding/event_grounding.json",
    "narration/narration.json",
    "chat/chat_shard_01.json",
    "chat/chat_shard_02.json",
    "chat/chat_shard_03.json",
    "chat/chat_shard_04.json",
    "chat/chat_shard_05.json",
    "chat/chat_shard_06.json",
]

LIVE_SOURCES = {"Live-WhisperX-526K", "Live-WhisperX"}
TIMELENS_SOURCES = {"timelens", "TimeLens-100K"}
EGOIT_SOURCES = {"EgoIT", "EgoIT-99K"}
LLAVA_SOURCES = {
    "LLaVA-Video-178K",
    "Open-o3-Video",
    "Open-o3",
    "ActivityNet",
    "anet",
    "perception",
    "PerceptionTest",
    "nextqa",
    "NExT-QA",
    "star",
    "STAR / Charades",
    "youcook2",
    "YouCook2",
    "VideoGPT-plus",
    "VideoInstruct-100K",
    "Perception Test",
}
LLAVA_PREFIXES = {"Charades", "NextQA", "activitynet", "ego4d", "youcook2"}

SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("realtime", pa.bool_()),
        ("duration", pa.float64()),
        ("user_audio", pa.list_(pa.struct([("path", pa.string()), ("start_time", pa.float64())]))),
        ("messages", pa.string()),
    ]
)


def parse_seconds(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_times(value: Any) -> List[float]:
    """Parse a JoyAI time field into one or more seconds.

    Most turns carry a scalar, but TimeLens event-grounding turns repeat an event
    at several moments (``"8,9,10"``); those expand to one turn per moment.
    """
    if value is None:
        return []
    text = str(value).strip()
    if not text:
        return []
    out: List[float] = []
    for part in text.split(","):
        try:
            out.append(float(part))
        except ValueError:
            return []
    return out


def parse_hms(value: str) -> Optional[float]:
    try:
        hours, minutes, rest = value.split(":")
        seconds, millis = rest.split(",")
        return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(millis) / 1000.0
    except (ValueError, AttributeError):
        return None


def index_by_basename(root: str) -> Dict[str, List[str]]:
    index: Dict[str, List[str]] = defaultdict(list)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name != ".cache"]
        for filename in filenames:
            if filename.endswith(".mp4"):
                rel = os.path.relpath(os.path.join(dirpath, filename), root)
                index[filename].append(rel)
    for value in index.values():
        value.sort()
    return index


def load_duration_meta(path: str, key_prefix: str = "") -> Dict[str, float]:
    durations: Dict[str, float] = {}
    if not os.path.exists(path):
        return durations
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            duration = row.get("duration")
            if duration is not None:
                durations[key_prefix + row["key"]] = float(duration)
    return durations


def load_timelens(root: str) -> Tuple[Dict[str, str], Dict[str, float]]:
    path_map: Dict[str, str] = {}
    durations: Dict[str, float] = {}
    for value in sorted(glob.glob(os.path.join(root, "video_shards", "*", "*.tar.gz"))):
        _ = value
    jsonl = os.path.join(root, "timelens-100k.jsonl")
    if os.path.exists(jsonl):
        with open(jsonl, "r", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                video_path = row["video_path"]
                path_map.setdefault(os.path.basename(video_path), video_path)
                if row.get("duration") is not None:
                    durations[video_path] = float(row["duration"])
    return path_map, durations


def load_egoit(root: str) -> Dict[str, List[Tuple[str, float, float]]]:
    index: Dict[str, List[Tuple[str, float, float]]] = defaultdict(list)
    for path in glob.glob(os.path.join(root, "datasets", "*", "*.json")) + [
        os.path.join(root, "datasets", "EgoIT.json")
    ]:
        if not os.path.exists(path):
            continue
        for row in json.load(open(path, "r", encoding="utf-8")):
            if "id" not in row or "start_time" not in row:
                continue
            start = parse_hms(row["start_time"])
            end = parse_hms(row["end_time"])
            if start is None or end is None:
                continue
            video = str(row["video"]).replace("data/", "", 1)
            index[row["id"]].append((video, start, end))
    return index


class Resolver:
    def __init__(self, media_index: Optional[str] = None, indexed_only: bool = False) -> None:
        self.indexed_only = indexed_only
        self.durations = {}
        self.media = {}
        if media_index:
            with open(media_index, encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    key = (row["source"], row["video_name"], row.get("row_id"))
                    value = (
                        row["root"], row["path"], row.get("start"),
                        row.get("end"), row.get("duration"),
                    )
                    if key in self.media and self.media[key] != value:
                        raise ValueError(f"Conflicting media mapping: {key}")
                    self.media[key] = value
        self.activity_roots = []
        if indexed_only:
            return
        self.livecc = set(os.listdir(os.path.join(ROOTS["livecc"], "video", "youtube")))
        self.livecc_dur = load_duration_meta(
            os.path.join(ROOTS["livecc"], "metadata", "video_meta.jsonl"), key_prefix=""
        )
        self.llava = index_by_basename(ROOTS["llava"])
        self.llava_dur = load_duration_meta(
            os.path.join(ROOTS["llava"], "metadata", "video_meta.jsonl"), key_prefix=""
        )
        self.timelens, self.timelens_dur = load_timelens(ROOTS["timelens"])
        self.egoit = load_egoit(ROOTS["egoit"])
        self.egoit_full = {}
        for path in glob.glob(os.path.join(ROOTS["egoit"], "datasets", "*", "*.json")):
            for row in json.load(open(path, encoding="utf-8")):
                if row.get("id") and "start_time" not in row and row.get("video"):
                    self.egoit_full[row["id"]] = str(row["video"]).removeprefix("data/")
        self._egoit_dur: Dict[str, Optional[float]] = {}
        self.activity_roots = [f"{MEDIA_ROOT}/ActivityNet"]
        self.activity = {}
        for root in self.activity_roots:
            if os.path.isdir(root):
                for name in sorted(os.listdir(root), key=lambda name: (name.startswith("activity_"), name)):
                    if name.endswith((".mp4", ".mkv", ".webm")):
                        stem = os.path.splitext(name)[0]
                        self.activity.setdefault(stem, (root, name))
                        self.activity.setdefault(stem.removeprefix("activity_"), (root, name))

    def resolve(self, source: str, video_name: str, max_time: Optional[float], row_id: Optional[str] = None):
        media = self.media.get((source, video_name, row_id)) or self.media.get((source, video_name, None))
        if media is not None:
            if not os.path.isfile(os.path.join(media[0], media[1])):
                return None
            if media[2] is not None:
                if media[3] is None or (max_time or 0) > media[3] - media[2] + 0.5:
                    return None
            return media
        if self.indexed_only:
            return None
        if source in LIVE_SOURCES:
            return self._livecc(video_name)
        if source in TIMELENS_SOURCES:
            return self._timelens(video_name)
        if source in EGOIT_SOURCES:
            return self._egoit(video_name, max_time)
        if source in LLAVA_SOURCES:
            resolved = self._llava(video_name)
            if resolved is not None:
                return resolved
            if source in {"ActivityNet", "anet", "VideoGPT-plus", "VideoInstruct-100K", "LLaVA-Video-178K"}:
                name = re.sub(r"^activitynet_train_videos_video_chatgpt_\d+_", "", video_name)
                name = re.sub(r"^activitynet_", "", name)
                stem = os.path.splitext(name)[0]
                for candidate in (stem, "activity_" + stem):
                    hit = self.activity.get(candidate)
                    if hit:
                        return hit[0], hit[1], None, None, None
        return None

    def duration(self, root: str, path: str) -> Optional[float]:
        absolute = os.path.join(root, path)
        if absolute not in self.durations:
            try:
                import av

                with av.open(absolute) as container:
                    if container.duration is not None:
                        self.durations[absolute] = container.duration / av.time_base
                        return self.durations[absolute]
            except Exception:
                pass
            try:
                result = subprocess.run(
                    ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                     "-of", "default=nw=1:nk=1", absolute],
                    capture_output=True, text=True, check=True, timeout=45,
                )
                self.durations[absolute] = float(result.stdout.strip())
            except (subprocess.SubprocessError, ValueError, OSError):
                self.durations[absolute] = None
        return self.durations[absolute]

    def _livecc(self, video_name: str):
        if video_name not in self.livecc:
            return None
        rel = f"video/youtube/{video_name}"
        return ROOTS["livecc"], rel, None, None, self.livecc_dur.get(rel)

    def _timelens(self, video_name: str):
        video_path = self.timelens.get(video_name)
        if video_path is None:
            return None
        rel = f"videos/{video_path}"
        if not os.path.exists(os.path.join(ROOTS["timelens"], rel)):
            return None
        return ROOTS["timelens"], rel, None, None, self.timelens_dur.get(video_path)

    def _llava(self, video_name: str):
        candidates = [video_name]
        head, _, tail = video_name.partition("_")
        if head in LLAVA_PREFIXES and tail:
            candidates.append(tail)
        match = re.fullmatch(r"NextQA_\d+_(.+\.mp4)", video_name)
        if match:
            candidates.append(match[1])
        match = re.fullmatch(r"(?:training|validation)_\d+_(.+)_split_(\d+)\.mp4", video_name)
        if match:
            hits = [
                hit for hit in self.llava.get(f"split_{match[2]}.mp4", [])
                if f"/{match[1]}/" in hit
            ]
            if hits:
                rel = self._unique_llava(hits)
                if rel is not None:
                    return ROOTS["llava"], rel, None, None, self.llava_dur.get(rel)
        if video_name.startswith("activitynet_train_videos_video_chatgpt_"):
            candidates.append(re.sub(r"^activitynet_train_videos_video_chatgpt_\d+_", "", video_name))
        for candidate in candidates:
            hits = self.llava.get(candidate)
            if not hits:
                continue
            rel = self._unique_llava(hits)
            if rel is None:
                return None
            return ROOTS["llava"], rel, None, None, self.llava_dur.get(rel)
        return None

    @staticmethod
    def _unique_llava(hits: List[str]) -> Optional[str]:
        """Pick a basename hit only when it is unambiguous.

        YouCook2 ships many identical ``split_N.mp4`` names; a basename that maps
        to several distinct files cannot be resolved safely, so it is dropped.
        Identical-size duplicates (the same clip mirrored in academic_source and
        the task directory) are treated as one.
        """
        if len(hits) == 1:
            return hits[0]
        sizes = {os.path.getsize(os.path.join(ROOTS["llava"], hit)) for hit in hits}
        if len(sizes) == 1:
            return sorted(hits)[0]
        return None

    def _egoit(self, video_name: str, max_time: Optional[float]):
        stem = video_name[:-4] if video_name.endswith(".mp4") else video_name
        for marker in ("__copy__", "__interval__"):
            if marker in stem:
                stem = stem.split(marker)[0]
        key = stem.split("__")[-1]
        spans = self.egoit.get(key)
        if not spans:
            rel = self.egoit_full.get(key)
            if rel and os.path.isfile(os.path.join(ROOTS["egoit"], rel)):
                return ROOTS["egoit"], rel, None, None, None
            return None
        rel, start, _end = self._pick_span(spans, max_time)
        if not os.path.exists(os.path.join(ROOTS["egoit"], rel)):
            return None
        # Turn times are clip-relative and the existing EgoIT manifest sets
        # ``video_end = video_start + max_turn_time``.  Rows whose clip would run
        # past the source video cannot be served, so they are dropped.
        clip_end = start + (max_time or 0.0)
        duration = self._egoit_duration(rel)
        if duration is not None and clip_end > duration + 0.5:
            return None
        return ROOTS["egoit"], rel, start, clip_end, None

    def _egoit_duration(self, rel: str) -> Optional[float]:
        if rel not in self._egoit_dur:
            path = os.path.join(ROOTS["egoit"], rel)
            try:
                import subprocess

                out = subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "default=nw=1:nk=1",
                        path,
                    ]
                )
                self._egoit_dur[rel] = float(out.strip())
            except Exception:
                self._egoit_dur[rel] = None
        return self._egoit_dur[rel]

    def _pick_span(self, spans, max_time: Optional[float]):
        """Choose the clip start for an EgoIT id.

        Turn times are relative to the clip start; the clip end is the start plus
        the last turn time (the convention of the existing EgoIT manifest).  An id
        can appear in several source spans, so prefer the smallest start whose
        clip still fits inside the video, then the longest fit.
        """
        unique = sorted(set(spans))
        if len(unique) == 1:
            return unique[0]
        moment = max_time or 0.0
        fitting = [s for s in unique if (self._egoit_duration(s[0]) or 1e9) + 0.5 >= s[1] + moment]
        if fitting:
            return min(fitting, key=lambda s: (s[1], s[0]))
        return max(unique, key=lambda s: s[1])


def iter_rows(path: str, limit: int = 0) -> Iterable[Dict[str, Any]]:
    """Stream a top-level JSON array without materializing the whole file."""
    import ijson

    with open(path, "rb") as handle:
        for index, row in enumerate(ijson.items(handle, "item")):
            if limit and index >= limit:
                break
            yield row


def flatten_response(response: Any) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not isinstance(response, list):
        return items
    for entry in response:
        if isinstance(entry, list):
            items.extend(x for x in entry if isinstance(x, dict))
        elif isinstance(entry, dict):
            items.append(entry)
    return items


def build_turns(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    turns: List[Dict[str, Any]] = []
    entries: List[Tuple[str, Dict[str, Any]]] = [
        ("user", item) for item in (row.get("question") or []) if isinstance(item, dict)
    ]
    entries += [("assistant", item) for item in flatten_response(row.get("response"))]
    for role, item in entries:
        text = str(item.get("content") or "")
        if not text:
            continue
        for time in parse_times(item.get("time")):
            turns.append({"role": role, "time": time, "text": text})
    turns.sort(key=lambda t: t["time"] if t["time"] is not None else 0.0)
    return turns


def build_messages(
    rel_url: str,
    turns: List[Dict[str, Any]],
    video_start: Optional[float],
    video_end: Optional[float],
) -> str:
    video_ref: Dict[str, Any] = {"url": rel_url}
    if video_start is not None and video_end is not None:
        video_ref["video_start"] = video_start
        video_ref["video_end"] = video_end
    messages: List[Dict[str, Any]] = [
        {
            "role": "system",
            "time": None,
            "content": [{"type": "text", "text": "You are a helpful assistant.", "video_url": None}],
        },
        {
            "role": "user",
            "time": None,
            "content": [{"type": "video_url", "text": None, "video_url": video_ref}],
        },
    ]
    for turn in turns:
        messages.append(
            {
                "role": turn["role"],
                "time": turn["time"],
                "content": [{"type": "text", "text": turn["text"], "video_url": None}],
            }
        )
    return json.dumps(messages, ensure_ascii=False)


def media_target(root: str, path: str, roots: Dict[str, str]) -> Tuple[str, str]:
    absolute = os.path.abspath(os.path.join(root, path))
    candidates = [
        (bucket, folder) for bucket, folder in roots.items()
        if os.path.commonpath([absolute, folder]) == folder
    ]
    if candidates:
        bucket, folder = max(candidates, key=lambda item: len(item[1]))
    else:
        folder = os.path.abspath(root)
        for base in (DATA_ROOT, MEDIA_ROOT):
            if absolute.startswith(base + "/"):
                folder = os.path.join(base, os.path.relpath(absolute, base).split(os.sep)[0])
                break
        if folder == "/":
            raise ValueError(f"Unregistered media path: {absolute}")
        bucket = re.sub(r"[^a-z0-9]+", "_", os.path.basename(folder).lower()).strip("_")
        if bucket in roots and roots[bucket] != folder:
            raise ValueError(f"Duplicate data folder bucket: {bucket}")
        roots[bucket] = folder
    return bucket, os.path.relpath(absolute, folder)


def run(args: argparse.Namespace) -> int:
    resolver = Resolver(args.media_index, args.indexed_only)
    output_dir = os.path.join(args.output, "parquet")
    os.makedirs(output_dir, exist_ok=True)
    if args.suffix and not re.fullmatch(r"[a-zA-Z0-9_-]+", args.suffix):
        raise ValueError("suffix must contain only letters, numbers, _ or -")
    suffix = f"_{args.suffix}" if args.suffix else ""
    config_path = os.path.join(output_dir, f"dataset_config{suffix}.yaml")
    if os.path.exists(config_path):
        raise FileExistsError(config_path)
    existing = set()
    for pattern in args.skip_existing or []:
        for path in glob.glob(pattern):
            for batch in pq.ParquetFile(path).iter_batches(columns=["id"]):
                existing.update(batch.column(0).to_pylist())

    if args.validate_duration and args.indexed_only:
        paths = sorted({(root, path) for root, path, *_ in resolver.media.values()})
        with ThreadPoolExecutor(max_workers=args.probe_workers) as pool:
            list(pool.map(lambda item: resolver.duration(*item), paths))
        print(f"[build] probed {len(paths)} indexed videos", flush=True)

    writers: Dict[str, pq.ParquetWriter] = {}
    buffers: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    counts: Counter = Counter()
    missing: Counter = Counter()
    roots = dict(ROOTS)
    roots.update({
        "activitynet": f"{MEDIA_ROOT}/ActivityNet",
        "youcook2": f"{MEDIA_ROOT}/VideoChat2/joyai_videos/youcook2",
    })

    def flush(bucket: str, force: bool = False) -> None:
        if not buffers[bucket]:
            return
        if not force and len(buffers[bucket]) < args.row_group:
            return
        table = pa.Table.from_pylist(buffers[bucket], schema=SCHEMA)
        writer = writers.get(bucket)
        if writer is None:
            path = os.path.join(output_dir, f"joyai_{bucket}{suffix}.parquet")
            with open(path, "xb"):
                pass
            writer = pq.ParquetWriter(path, SCHEMA)
            writers[bucket] = writer
        writer.write_table(table)
        buffers[bucket] = []

    files = args.files or JSON_FILES
    if args.no_background:
        files = [name for name in files if not name.startswith("background/")]
    if args.seed_config:
        import yaml

        entries = {}
        seed_ids = set()
        for config in args.seed_config:
            with open(config, encoding="utf-8") as handle:
                for entry in yaml.safe_load(handle).get("datasets") or []:
                    entries[entry["path"]] = entry
        for path in entries:
            for batch in pq.ParquetFile(path).iter_batches(columns=["id"]):
                seed_ids.update(batch.column(0).to_pylist())
        for path, entry in entries.items():
            for batch in pq.ParquetFile(path).iter_batches(batch_size=args.row_group):
                for row in batch.to_pylist():
                    if row["id"] in existing:
                        continue
                    if args.no_background and row["id"].startswith("joyai-background_"):
                        continue
                    messages = json.loads(row["messages"])
                    buckets = set()
                    for message in messages:
                        for content in message.get("content") or []:
                            reference = content.get("video_url")
                            if reference:
                                bucket, reference["url"] = media_target(
                                    entry["data_folder"], reference["url"], roots
                                )
                                buckets.add(bucket)
                    if len(buckets) != 1:
                        raise ValueError(f"Seed row must reference one data folder: {row['id']}")
                    bucket = buckets.pop()
                    row["messages"] = json.dumps(messages, ensure_ascii=False)
                    buffers[bucket].append(row)
                    counts[bucket] += 1
                    existing.add(row["id"])
                    flush(bucket)
        print(f"[build] loaded {len(seed_ids)} previously validated rows", flush=True)
    for file_name in files:
        path = os.path.join(HF_SNAPSHOT, file_name)
        if not os.path.exists(path):
            if file_name.startswith("chat/"):
                continue
            raise FileNotFoundError(path)
        stem = file_name.replace("/", "_").replace(".json", "")
        for row_index, row in enumerate(iter_rows(path, args.limit)):
            row_id = f"joyai-{stem}-{row_index}"
            if row_id in existing:
                counts["already_built"] += 1
                continue
            source = str(row.get("source"))
            video_name = str(row.get("video_name"))
            turns = build_turns(row)
            if not turns:
                counts["empty_turns"] += 1
                continue
            max_time = max((t["time"] for t in turns if t["time"] is not None), default=None)
            resolved = resolver.resolve(source, video_name, max_time, row_id)
            if resolved is None:
                missing[source] += 1
                continue
            root, rel, start, end, duration = resolved
            if args.validate_duration:
                actual_duration = resolver.duration(root, rel)
                available = end - start if start is not None and end is not None else actual_duration
                if actual_duration is None or available is None or (max_time or 0) > available + 0.5:
                    missing[source] += 1
                    counts["invalid_duration"] += 1
                    continue
                if end is not None and end > actual_duration + 0.5:
                    missing[source] += 1
                    counts["invalid_duration"] += 1
                    continue
                duration = available
            bucket, rel = media_target(root, rel, roots)
            realtime = all(t["time"] is not None for t in turns)
            buffers[bucket].append(
                {
                    "id": row_id,
                    "realtime": realtime,
                    "duration": float(duration) if duration else None,
                    "user_audio": None,
                    "messages": build_messages(rel, turns, start, end),
                }
            )
            counts[bucket] += 1
            flush(bucket)
        for bucket in roots:
            flush(bucket, force=True)
        print(f"[build] {file_name}: total={sum(counts[b] for b in roots)}", flush=True)

    for bucket in roots:
        flush(bucket, force=True)
        writer = writers.get(bucket)
        if writer is not None:
            writer.close()
            writers[bucket] = None

    write_config(output_dir, roots, [bucket for bucket in roots if counts[bucket]], suffix)
    with open(os.path.join(output_dir, f"build_report{suffix}.json"), "x", encoding="utf-8") as handle:
        json.dump({"counts": dict(counts), "missing": dict(missing)}, handle, ensure_ascii=False, indent=2)

    print("\n[build] written rows per bucket:")
    for bucket in roots:
        print(f"  {bucket}: {counts[bucket]}")
    print("\n[build] missing rows per source:")
    for source, count in missing.most_common(40):
        label = source if len(source) <= 40 else source[:37] + "..."
        print(f"  {label}: {count}")
    other = sum(count for source, count in missing.items() if len(source) > 40)
    if other:
        print(f"  <url/other sources>: {other}")
    return 0


def write_config(output_dir: str, roots: Dict[str, str], buckets: List[str], suffix: str = "") -> None:
    lines = ["# Load with: datasets.load_dataset('parquet', data_files=[...])"]
    lines.append("datasets:")
    for bucket in buckets:
        root = roots[bucket]
        path = os.path.join(output_dir, f"joyai_{bucket}{suffix}.parquet")
        lines.append(f"  - path: {path}")
        lines.append(f"    data_folder: {root}")
        lines.append("    data_type: parquet")
    with open(os.path.join(output_dir, f"dataset_config{suffix}.yaml"), "x", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build JoyAI realtime parquet")
    parser.add_argument("--output", default=f"{DATA_ROOT}/Joy-AI-Interaction")
    parser.add_argument("--files", nargs="*", help="JSON files relative to the snapshot")
    parser.add_argument("--limit", type=int, default=0, help="cap rows per file (debug)")
    parser.add_argument("--row-group", type=int, default=5000)
    parser.add_argument("--no-background", action="store_true")
    parser.add_argument("--media-index", help="JSONL source/video_name to local media mappings")
    parser.add_argument("--indexed-only", action="store_true", help="Resolve only entries in --media-index")
    parser.add_argument("--validate-duration", action="store_true", help="Reject turns outside the actual video duration")
    parser.add_argument("--probe-workers", type=int, default=4)
    parser.add_argument("--skip-existing", nargs="+", help="Parquet files or globs whose IDs are already built")
    parser.add_argument("--suffix", default="", help="Suffix for new parquet and config files")
    parser.add_argument("--seed-config", nargs="+", help="Configs of validated additions to merge by data folder")
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
