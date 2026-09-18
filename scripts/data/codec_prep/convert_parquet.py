#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Optional, Tuple


def _messages(row: Dict[str, Any]):
    value = row.get("messages_json", row.get("messages"))
    if isinstance(value, str):
        return json.loads(value), value
    return value, json.dumps(value, ensure_ascii=False)


def _video_url(messages) -> Optional[str]:
    for message in messages or []:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "video_url":
                continue
            value = item.get("video_url")
            return value.get("url") if isinstance(value, dict) else value
    return None


def _clip_bounds(messages, duration) -> Tuple[float, float]:
    starts = []
    ends = []
    for message in messages or []:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            if item.get("video_start") is not None:
                starts.append(float(item["video_start"]))
            if item.get("video_end") is not None:
                ends.append(float(item["video_end"]))
    start = min(starts) if starts else 0.0
    end = max(ends) if ends else float(duration or 0.0)
    return start, end


def _is_realtime(row: Dict[str, Any], messages) -> bool:
    if row.get("realtime") is not None:
        return bool(row["realtime"])
    return any(
        message.get("role") in ("user", "assistant") and message.get("time") is not None
        for message in messages or []
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_parquet")
    parser.add_argument("source_data_folder")
    parser.add_argument("codec_data_folder")
    parser.add_argument("output_parquet")
    args = parser.parse_args()

    import pyarrow as pa
    import pyarrow.parquet as pq

    source_root = os.path.abspath(args.source_data_folder)
    codec_root = os.path.abspath(args.codec_data_folder)
    assets_path = os.path.join(codec_root, "assets_index.parquet")
    if not os.path.exists(assets_path):
        raise FileNotFoundError(f"missing assets index: {assets_path}")
    assets = {row["video_path"]: row for row in pq.read_table(assets_path).to_pylist()}

    failures = []
    output_path = os.path.abspath(args.output_parquet)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    parquet = pq.ParquetFile(args.input_parquet)
    writer = None
    input_rows = 0
    output_rows = 0
    try:
        for row_group in range(parquet.metadata.num_row_groups):
            converted_rows = []
            for row in parquet.read_row_group(row_group).to_pylist():
                row_index = input_rows
                input_rows += 1
                try:
                    messages, messages_json = _messages(row)
                    video_url = _video_url(messages)
                    if not video_url:
                        raise ValueError("sample has no video_url")
                    video_path = video_url if os.path.isabs(video_url) else os.path.join(source_root, video_url)
                    video_path = os.path.abspath(video_path)
                    asset = assets.get(video_path)
                    if asset is None:
                        raise KeyError(f"no codec asset for {video_path}")
                    clip_start, clip_end = _clip_bounds(messages, row.get("duration"))
                    converted = dict(row)
                    converted.update(
                        {
                            "messages_json": messages_json,
                            "realtime": _is_realtime(row, messages),
                            "clip_start_sec": clip_start,
                            "clip_end_sec": clip_end,
                            "video_key": asset["video_key"],
                            "tensor_shard": asset["tensor_shard"],
                            "tensor_prefix": asset["tensor_prefix"],
                            "audio_sampling_rate": int(asset["audio_sampling_rate"]),
                        }
                    )
                    converted_rows.append(converted)
                except Exception as error:
                    failures.append(
                        {
                            "row_index": row_index,
                            "sample_id": row.get("id", row.get("sample_id")),
                            "exception": type(error).__name__,
                            "message": str(error),
                        }
                    )
            if not converted_rows:
                continue
            table = pa.Table.from_pylist(converted_rows)
            if writer is None:
                writer = pq.ParquetWriter(output_path, table.schema)
            writer.write_table(table)
            output_rows += len(converted_rows)
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise ValueError("conversion produced no rows")
    report_dir = os.path.join(codec_root, "parquet_reports")
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, os.path.basename(output_path) + ".json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "input_parquet": os.path.abspath(args.input_parquet),
                "output_parquet": output_path,
                "input_rows": input_rows,
                "output_rows": output_rows,
                "filtered_rows": len(failures),
                "failures": failures,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"[convert] rows={output_rows} filtered={len(failures)} -> {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
