#!/usr/bin/env python3
"""Build FineVideo realtime ASR parquet with model-generated instructions."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from common import TextClient

TEMPLATE_SYSTEM = (
    "Write varied, natural English user requests for realtime transcription of "
    "speech heard in a video's audio. Return only a JSON object. Every request "
    "must be reusable across unrelated videos, request ongoing verbatim speech "
    "transcription as the video plays, and be consistent with updates once per "
    "second. Preserve the spoken language. Silence needs no invented text. "
    "Do not request translation, summaries, visual descriptions, speaker labels, "
    "sound-effect descriptions, timestamps in the output text, JSON output, "
    "acknowledgments, or explanations. Use no placeholders or video-specific facts."
)
STYLES = (
    "direct and concise requests",
    "conversational requests and natural questions",
    "polite requests with varied sentence structures",
    "requests framed as following or reading along with the spoken words",
    "a mixture of short and medium-length requests with varied openings",
)


def generate_templates(args):
    templates = []
    seen = set()
    with TextClient(
        base_url=args.polaris_url,
        model=args.server_name,
        api_key=args.api_key,
        stream=False,
        no_thinking=True,
        max_tokens=4096,
        timeout=120,
    ) as client:
        for attempt in range(10):
            if len(templates) == 100:
                break
            count = min(20, 100 - len(templates))
            prompt = (
                f"Generate exactly {count} distinct ASR requests. Use "
                f"{STYLES[attempt % len(STYLES)]}. Output "
                '{"templates": ["request", "request"]}. Do not duplicate '
                "these previously accepted requests:\n"
                + json.dumps(templates, ensure_ascii=False)
            )
            result = client.chat_json(TEMPLATE_SYSTEM, prompt, temperature=0.8)
            for text in result.get("templates", []):
                if not isinstance(text, str):
                    continue
                text = text.strip()
                key = re.sub(r"\W+", " ", text.casefold()).strip()
                if not 20 <= len(text) <= 400 or key in seen or "{" in text or "}" in text:
                    continue
                templates.append(text)
                seen.add(key)
                if len(templates) == 100:
                    break
            print(f"templates: {len(templates)}/100", flush=True)
        if len(templates) != 100:
            raise ValueError(f"Expected 100 unique templates, got {len(templates)}")
        bank = {
            "model": args.server_name,
            "polaris_url": args.polaris_url,
            "system_prompt": TEMPLATE_SYSTEM,
            "templates": templates,
            "usage": client.snapshot_usage(),
        }
    with args.templates.open("x", encoding="utf-8") as f:
        json.dump(bank, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return templates


def build_row(video, template, args):
    video_path = video["video_path"]
    source = args.asr_dir / "json" / (Path(video_path).stem + ".json")
    record = json.loads(source.read_text(encoding="utf-8"))
    if record["video_path"] != video_path or record["overlap_ms"] != 40:
        raise ValueError(f"Unexpected ASR source: {source}")
    duration = float(record["duration"])
    if len(record["chunks"]) != math.ceil(duration):
        raise ValueError(f"Incomplete ASR chunks: {source}")
    messages = [
        {"role": "system", "time": None, "content": [{"type": "text", "text": "You are a helpful assistant."}]},
        {"role": "user", "time": None, "content": [{"type": "video_url", "video_url": {"url": video_path}}]},
        {"role": "user", "time": 0.0, "content": [{"type": "text", "text": template}]},
    ]
    for second, chunk in enumerate(record["chunks"]):
        end = min(second + 1, duration)
        if chunk["second"] != second or chunk["end"] != end:
            raise ValueError(f"Unexpected chunk timing: {source}, second={second}")
        messages.append({
            "role": "assistant", "time": float(end),
            "content": [{"type": "text", "text": chunk["transcript"]}],
        })
    return {
        "id": Path(video_path).stem + "-asr",
        "realtime": True,
        "duration": duration,
        "user_audio": None,
        "messages": json.dumps(messages, ensure_ascii=False),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-parquet", type=Path, required=True)
    parser.add_argument("--asr-dir", type=Path, required=True)
    parser.add_argument("--templates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--polaris-url", default="http://10.16.11.132:5000/ms-6j5t855z")
    parser.add_argument("--server-name", default="Qwen3.6-27B")
    parser.add_argument("--api-key", default="your-api-key-here")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.templates.parent.mkdir(parents=True, exist_ok=True)
    if args.templates.exists():
        templates = json.loads(args.templates.read_text(encoding="utf-8"))["templates"]
    else:
        templates = generate_templates(args)
    if len(templates) != 100 or len(set(templates)) != 100:
        raise ValueError("The template bank must contain 100 unique instructions")
    videos = [json.loads(line) for line in (args.asr_dir / "manifest.jsonl").read_text().splitlines()]
    assignment = [i % 100 for i in range(len(videos))]
    random.Random(42).shuffle(assignment)
    schema = pq.read_schema(args.source_parquet)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".partial")
    if temporary.exists():
        raise FileExistsError(temporary)
    chunks = 0
    def convert(item):
        video, index = item
        return build_row(video, templates[index], args)
    with pq.ParquetWriter(temporary, schema=schema, compression="zstd") as writer, \
         ThreadPoolExecutor(max_workers=8) as pool:
        batch = []
        for count, row in enumerate(pool.map(convert, zip(videos, assignment)), 1):
            batch.append(row)
            chunks += len(json.loads(row["messages"])) - 3
            if len(batch) == 256:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                batch = []
            if count % 2000 == 0:
                print(f"videos: {count}/{len(videos)}", flush=True)
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
    if not pq.read_schema(temporary).equals(schema, check_metadata=True):
        raise ValueError("Output schema differs from source parquet")
    temporary.rename(args.output)
    print(json.dumps({"output": str(args.output), "videos": len(videos), "chunks": chunks,
                      "templates": len(templates), "schema_matches": True}), flush=True)


if __name__ == "__main__":
    main()
