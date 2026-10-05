# coding=utf-8
"""Convert the JoyAI-VL-Interaction cache JSONs into Aero realtime parquet.

The JoyAI release ships annotations as several JSON arrays keyed by a bare
``video_name``.  This script joins every annotation to a locally available
source video and writes the ``lmms_engine`` realtime schema (``id``,
``realtime``, ``duration``, ``user_audio``, ``messages``) split by data folder,
so each parquet loads and concatenates with the existing training manifests.

Only sources with local video are emitted: Live-WhisperX-526K, the
LLaVA-Video-178K family, TimeLens-100K, and EgoIT.  Rows whose video is absent
are counted and dropped.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

HF_SNAPSHOT = (
    "/sn-post/kckczhang/.cache/huggingface/hub/datasets--jdopensource--"
    "JoyAI-VL-Interaction/snapshots/6cf9b8383e0fcfeecfe8c12d44499b01b931c98e"
)
DATA_ROOT = "/sn-post/kckczhang/data"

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
    for dirpath, _dirnames, filenames in os.walk(root):
        if "/.cache" in dirpath:
            continue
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
    def __init__(self) -> None:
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
        self._egoit_dur: Dict[str, Optional[float]] = {}

    def resolve(self, source: str, video_name: str, max_time: Optional[float]):
        if source in LIVE_SOURCES:
            return self._livecc(video_name)
        if source in TIMELENS_SOURCES:
            return self._timelens(video_name)
        if source in EGOIT_SOURCES:
            return self._egoit(video_name, max_time)
        if source in LLAVA_SOURCES:
            return self._llava(video_name)
        return None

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


def run(args: argparse.Namespace) -> int:
    resolver = Resolver()
    output_dir = os.path.join(args.output, "parquet")
    os.makedirs(output_dir, exist_ok=True)

    writers: Dict[str, pq.ParquetWriter] = {}
    buffers: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    counts: Counter = Counter()
    missing: Counter = Counter()

    def target_for(root: str) -> str:
        for name, path in ROOTS.items():
            if path == root:
                return name
        return "other"

    def flush(bucket: str, force: bool = False) -> None:
        if not buffers[bucket]:
            return
        if not force and len(buffers[bucket]) < args.row_group:
            return
        table = pa.Table.from_pylist(buffers[bucket], schema=SCHEMA)
        writer = writers.get(bucket)
        if writer is None:
            path = os.path.join(output_dir, f"joyai_{bucket}.parquet")
            writer = pq.ParquetWriter(path, SCHEMA)
            writers[bucket] = writer
        writer.write_table(table)
        buffers[bucket] = []

    files = args.files or JSON_FILES
    for file_name in files:
        path = os.path.join(HF_SNAPSHOT, file_name)
        if not os.path.exists(path):
            if file_name.startswith("chat/"):
                continue
            raise FileNotFoundError(path)
        stem = file_name.replace("/", "_").replace(".json", "")
        for row_index, row in enumerate(iter_rows(path, args.limit)):
            source = str(row.get("source"))
            video_name = str(row.get("video_name"))
            turns = build_turns(row)
            if not turns:
                counts["empty_turns"] += 1
                continue
            max_time = max((t["time"] for t in turns if t["time"] is not None), default=None)
            resolved = resolver.resolve(source, video_name, max_time)
            if resolved is None:
                missing[source] += 1
                continue
            root, rel, start, end, duration = resolved
            bucket = target_for(root)
            realtime = all(t["time"] is not None for t in turns)
            row_id = f"joyai-{stem}-{row_index}"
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
        for bucket in ROOTS:
            flush(bucket, force=True)
        print(f"[build] {file_name}: total={counts['livecc'] + counts['llava'] + counts['timelens'] + counts['egoit']}", flush=True)

    for bucket in ROOTS:
        flush(bucket, force=True)
        writer = writers.get(bucket)
        if writer is not None:
            writer.close()
            writers[bucket] = None

    write_config(output_dir)

    print("\n[build] written rows per bucket:")
    for bucket in ROOTS:
        print(f"  {bucket}: {counts[bucket]}")
    print("\n[build] missing rows per source:")
    for source, count in missing.most_common(40):
        label = source if len(source) <= 40 else source[:37] + "..."
        print(f"  {label}: {count}")
    other = sum(count for source, count in missing.items() if len(source) > 40)
    if other:
        print(f"  <url/other sources>: {other}")
    return 0


def write_config(output_dir: str) -> None:
    lines = ["# Load with: datasets.load_dataset('parquet', data_files=[...])"]
    lines.append("datasets:")
    for bucket, root in ROOTS.items():
        path = os.path.join(output_dir, f"joyai_{bucket}.parquet")
        lines.append(f"  - path: {path}")
        lines.append(f"    data_folder: {root}")
        lines.append("    data_type: parquet")
    with open(os.path.join(output_dir, "dataset_config.yaml"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build JoyAI realtime parquet")
    parser.add_argument("--output", default=f"{DATA_ROOT}/Joy-AI-Interaction")
    parser.add_argument("--files", nargs="*", help="JSON files relative to the snapshot")
    parser.add_argument("--limit", type=int, default=0, help="cap rows per file (debug)")
    parser.add_argument("--row-group", type=int, default=5000)
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
