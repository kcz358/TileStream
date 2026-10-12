#!/usr/bin/env python3
"""Build Joy-AI schema Parquet files from locally available Streamo QA videos."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq


HF_SNAPSHOT = Path(
    "/sn-post/kckczhang/.cache/huggingface/hub/"
    "datasets--maifoundations--Streamo-Instruct-465K/snapshots/"
    "bdb5891947b53d11be3f81dc29c1b04da6b4d986"
)
OUTPUT_ROOT = Path("/sn-post/kckczhang/data/Streamo-Instruct-465K")
VITA_ROOT = Path("/Youtu-VITA-R/VITA-MLLM")
LLAVA_ROOT = Path("/sn-post/kckczhang/data/LLaVA-Video-178K")
EGO4D_ROOT = Path("/sn-post/kckczhang/data/qaego4d")

SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("realtime", pa.bool_()),
        ("duration", pa.float64()),
        ("user_audio", pa.list_(pa.struct([("path", pa.string()), ("start_time", pa.float64())]))),
        ("messages", pa.string()),
    ]
)

QA_FILES = [
    "ActivityNet.json",
    "Ego_timeqa.json",
    "Koala.json",
    "LLaVA_Video.json",
    "Llava_video_offline.json",
    "QVHighlight.json",
    "Youcookv2.json",
    "how_to_caption.json",
]


def parse_times(value: Any) -> List[float]:
    if value is None:
        return []
    result = []
    for part in str(value).strip().split(","):
        try:
            result.append(float(part))
        except ValueError:
            return []
    return result


def parse_segment(name: str) -> Optional[Tuple[str, float, float]]:
    match = re.match(
        r"^(.*)_segment_(\d{2})-(\d{2})-(\d{2})-(\d{3})"
        r"_to_(\d{2})-(\d{2})-(\d{2})-(\d{3})\.mp4$",
        name,
    )
    if not match:
        return None
    title, *parts = match.groups()
    values = [int(value) for value in parts]
    start = values[0] * 3600 + values[1] * 60 + values[2] + values[3] / 1000
    end = values[4] * 3600 + values[5] * 60 + values[6] + values[7] / 1000
    return title + ".mp4", start, end


class Resolver:
    def __init__(self) -> None:
        self.activity = VITA_ROOT / "ActivityNet"
        self.koala = VITA_ROOT / "koala-36m/koala-36m"
        self.qvhighlight = VITA_ROOT / "QVHighlight"
        self.queryd = VITA_ROOT / "queryd"
        self.didemo = VITA_ROOT / "didemo"
        self.youcook = VITA_ROOT / "YouCookv2"
        self.ego4d = EGO4D_ROOT / "qaego4d"
        self.llava = LLAVA_ROOT
        self._entries: Dict[Path, set[str]] = {}
        self._youcook_stems: Optional[Dict[str, str]] = None

    def _names(self, root: Path) -> set[str]:
        if root not in self._entries:
            try:
                self._entries[root] = {entry.name for entry in os.scandir(root)}
            except OSError:
                self._entries[root] = set()
        return self._entries[root]

    def _direct_file(self, root: Path, name: str, rel: Optional[str] = None):
        if name not in self._names(root):
            return None
        path = root / name
        if not path.is_file():
            return None
        return str(root), rel or name, None, None

    def resolve(self, source: str, video_path: str):
        path = Path(video_path)
        name = path.name

        if source == "LLaVA_Video":
            rel = Path(*path.parts[1:])
            local = self.llava / rel
            if local.is_file():
                return str(self.llava), str(rel), None, None
            return None

        if source == "ActivityNet":
            local_name = "activity_" + name
            return self._direct_file(self.activity, local_name)

        if source == "Koala":
            segment = parse_segment(name)
            if segment:
                original, start, end = segment
                resolved = self._direct_file(self.koala, original)
                if resolved:
                    return resolved[0], resolved[1], start, end
            return None

        if source == "QVHighlight":
            return self._direct_file(self.qvhighlight, name)

        if source == "queryd":
            return self._direct_file(self.queryd, name)

        if source == "didemo":
            return self._direct_file(self.didemo, name)

        if source == "Youcookv2":
            if self._youcook_stems is None:
                self._youcook_stems = {}
                for item in os.scandir(self.youcook):
                    if item.is_file():
                        self._youcook_stems.setdefault(Path(item.name).stem, item.name)
            filename = self._youcook_stems.get(path.stem)
            if filename:
                return self._direct_file(self.youcook, filename)
            return None

        if source == "ego_timeqa":
            match = re.match(r"^([0-9a-fA-F-]{36})_(\d+)_(\d+)\.mp4$", name)
            if not match:
                return None
            video_id, start, end = match.groups()
            resolved = self._direct_file(self.ego4d, video_id + ".mp4")
            if resolved:
                return resolved[0], resolved[1], float(start), float(end)
            return None

        return None


def turns_for(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    turns: List[Dict[str, Any]] = []
    for role, items in (("user", row.get("question") or []), ("assistant", row.get("response") or [])):
        for item in items:
            if not isinstance(item, dict):
                continue
            text = str(item.get("content") or "")
            if not text:
                continue
            times = parse_times(item.get("time"))
            if not times and role == "assistant":
                for key in ("end_time", "st_time"):
                    value = item.get(key)
                    if value not in (None, ""):
                        try:
                            times = [float(value)]
                        except (TypeError, ValueError):
                            times = []
                        if times:
                            break
            for time in times:
                turns.append({"role": role, "time": time, "text": text})
    turns.sort(key=lambda turn: turn["time"])
    return turns


def messages_for(video_url: str, turns: List[Dict[str, Any]], start: Optional[float], end: Optional[float]) -> str:
    video_ref: Dict[str, Any] = {"url": video_url}
    if start is not None and end is not None:
        video_ref.update(video_start=start, video_end=end)
    messages = [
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


def run(output_root: Path, row_group: int) -> int:
    output = output_root / "parquet"
    output.mkdir(parents=True, exist_ok=True)
    resolver = Resolver()
    writers: Dict[str, pq.ParquetWriter] = {}
    counts: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    buffers: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    data_folders: Dict[str, str] = {}
    buckets = {
        "LLaVA_Video": "llava",
        "ActivityNet": "activitynet",
        "Koala": "koala",
        "QVHighlight": "qvhighlight",
        "queryd": "queryd",
        "didemo": "didemo",
        "Youcookv2": "youcookv2",
        "ego_timeqa": "ego_timeqa",
    }

    try:
        for filename in QA_FILES:
            annotation = HF_SNAPSHOT / "qa" / filename
            if not annotation.is_file():
                continue
            rows = json.loads(annotation.read_text(encoding="utf-8"))
            stem = filename.removesuffix(".json")
            source_counts = Counter()
            for index, row in enumerate(rows):
                source = str(row.get("source", ""))
                bucket = buckets.get(source)
                if bucket is None:
                    continue
                turns = turns_for(row)
                if not turns:
                    continue
                resolved = resolver.resolve(source, str(row.get("video_path", "")))
                if resolved is None:
                    missing[source] += 1
                    continue
                data_folder, video_url, start, end = resolved
                data_folders[bucket] = data_folder
                buffers[bucket].append(
                    {
                        "id": f"streamo-qa-{stem}-{index}",
                        "realtime": True,
                        "duration": None,
                        "user_audio": None,
                        "messages": messages_for(video_url, turns, start, end),
                    }
                )
                counts[bucket] += 1
                source_counts[source] += 1
                if len(buffers[bucket]) >= row_group:
                    writer = writers.get(bucket)
                    if writer is None:
                        writer = pq.ParquetWriter(output / f"streamo_qa_{bucket}.parquet", SCHEMA)
                        writers[bucket] = writer
                    writer.write_table(pa.Table.from_pylist(buffers[bucket], schema=SCHEMA))
                    buffers[bucket].clear()
            print(f"[build] qa/{filename}: emitted={sum(source_counts.values())} by_source={dict(source_counts)}", flush=True)

        for bucket, buffer in buffers.items():
            if not buffer:
                continue
            writer = writers.get(bucket)
            if writer is None:
                writer = pq.ParquetWriter(output / f"streamo_qa_{bucket}.parquet", SCHEMA)
                writers[bucket] = writer
            writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
        for writer in writers.values():
            writer.close()
    finally:
        for writer in writers.values():
            try:
                writer.close()
            except Exception:
                pass

    config = ["# Load all files together with: datasets.load_dataset('parquet', data_files=[...])", "datasets:"]
    for bucket in buckets.values():
        parquet = output / f"streamo_qa_{bucket}.parquet"
        if not parquet.exists():
            continue
        config.extend(
            [
                f"  - path: {parquet}",
                f"    data_folder: {data_folders[bucket]}",
                "    data_type: parquet",
            ]
        )
    (output / "dataset_config.yaml").write_text("\n".join(config) + "\n", encoding="utf-8")
    print("[build] emitted rows:", dict(counts))
    print("[build] missing rows:", dict(missing))
    print("[build] output:", output)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--row-group", type=int, default=5000)
    args = parser.parse_args()
    return run(args.output, args.row_group)


if __name__ == "__main__":
    raise SystemExit(main())
