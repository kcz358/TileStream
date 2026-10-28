"""Convert JumpScore annotations to timed total-count and streaming-count QA."""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import math
from pathlib import Path
import random
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq


STREAMING_QUESTION = (
    "Count the main character's jump-rope repetitions as the video plays. "
    "Count a repetition when the rope is behind the legs. "
    "At the end of every one-second video window, output only the cumulative "
    "number of repetitions observed so far, including 0 when none have occurred. "
    "Also output the cumulative count at the end of the final partial second."
)
VARIANTS = ("count_q0_aend", "count_qend_aend", "streaming_count")


def text_message(role: str, text: str, time: float | None) -> dict:
    return {
        "role": role,
        "time": time,
        "content": [{"type": "text", "text": text, "video_url": None}],
    }


def base_messages(video: str) -> list[dict]:
    return [
        text_message("system", "You are a helpful assistant.", None),
        {
            "role": "user",
            "time": None,
            "content": [{"type": "video_url", "text": None, "video_url": {"url": video}}],
        },
    ]


def probe_duration(path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, timeout=90,
    )
    duration = float(json.loads(result.stdout)["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid video duration: {path}")
    return duration


def prepare(source: dict, root: Path) -> tuple[dict, float, list[float]]:
    messages = source["messages"]
    if [m["role"] for m in messages] != ["user", "assistant", "user", "assistant"]:
        raise ValueError(f"Unexpected QA layout: {source['id']}")
    if len(source["images_source"]) != 1:
        raise ValueError(f"Expected one video: {source['id']}")
    duration = probe_duration(root / source["images_source"][0])
    timestamps = json.loads(messages[3]["content"])
    count = int(messages[1]["content"])
    if count < 0 or count != len(timestamps):
        raise ValueError(f"Total count differs from timestamp count: {source['id']}")
    if any(not isinstance(t, (int, float)) or not math.isfinite(t)
           or not 0 <= t <= duration for t in timestamps):
        raise ValueError(f"Invalid repetition timestamp: {source['id']}")
    return source, duration, sorted(timestamps)


def convert(source: dict, duration: float, timestamps: list[float]) -> dict[str, dict]:
    video = source["images_source"][0]
    windows = math.ceil(duration)
    last_second = float(windows - 1)
    question = source["messages"][0]["content"].replace("<image>", "").strip()
    answer = source["messages"][1]["content"]
    variants = {}
    for variant in VARIANTS:
        messages = base_messages(video)
        if variant == "streaming_count":
            messages.append(text_message("user", STREAMING_QUESTION, 0.0))
            for second in range(windows):
                window_end = min(second + 1, duration)
                count = (bisect_right(timestamps, window_end) if second == windows - 1
                         else bisect_left(timestamps, window_end))
                messages.append(text_message("assistant", str(count), float(second)))
        else:
            question_second = 0.0 if variant == "count_q0_aend" else last_second
            messages.extend([
                text_message("user", question, question_second),
                text_message("assistant", answer, last_second),
            ])
        variants[variant] = {
            "id": f"jumpscore-{source['id']}-{variant}",
            "realtime": True,
            "duration": duration,
            "user_audio": None,
            "messages": json.dumps(messages, ensure_ascii=False),
        }
    return variants


def build(args: argparse.Namespace) -> None:
    root = args.data_root.resolve()
    annotations = args.annotations or root / "jump_rope_train_prompt_v4_860_mixed.jsonl"
    output_dir = args.output_dir or root / "parquet"
    with annotations.open() as handle:
        sources = [json.loads(line) for line in handle if line.strip()]
    if not sources or len({r["id"] for r in sources}) != len(sources):
        raise ValueError("Source annotations must have nonempty, unique sample IDs")
    paths = {v: output_dir / f"jump_score_{v}_{len(sources)}.parquet" for v in VARIANTS}
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    schema = pq.read_schema(args.reference)
    if schema.names != ["id", "realtime", "duration", "user_audio", "messages"]:
        raise ValueError("Unexpected reference parquet schema")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        prepared = list(pool.map(lambda r: prepare(r, root), sources))
    rows = {v: [] for v in VARIANTS}
    for source, duration, timestamps in prepared:
        for variant, row in convert(source, duration, timestamps).items():
            rows[variant].append(row)
    output_dir.mkdir(parents=True, exist_ok=True)
    for variant, path in paths.items():
        table = pa.Table.from_pylist(rows[variant], schema=schema)
        with path.open("xb") as handle:
            pq.write_table(table, handle, compression="zstd")
        print(json.dumps({
            "path": str(path), "rows": len(table),
            "assistant_turns": sum(
                sum(m["role"] == "assistant" for m in json.loads(row["messages"]))
                for row in rows[variant]
            ),
        }), flush=True)
    print(json.dumps({
        "videos": len(prepared),
        "duplicate_timestamp_videos": sum(
            len(timestamps) != len(set(timestamps)) for _, _, timestamps in prepared
        ),
        "timestamp_events": sum(len(timestamps) for _, _, timestamps in prepared),
        "video_end_timestamp_videos": sum(
            any(t == duration for t in timestamps) for _, duration, timestamps in prepared
        ),
        "total_seconds": sum(duration for _, duration, _ in prepared),
        "window_counts": dict(Counter(math.ceil(duration) for _, duration, _ in prepared)),
    }), flush=True)


def augment_prompts(args: argparse.Namespace) -> None:
    source = pq.read_table(args.augment_from)
    originals = source.to_pylist()
    templates = json.loads(args.templates.read_text())["templates"]
    if set(templates) != set(VARIANTS):
        raise ValueError("Expected prompt templates for all three variants")
    for variant, prompts in templates.items():
        if len(prompts) < 2 or len(prompts) != len(set(prompts)):
            raise ValueError(f"Insufficient or duplicate templates: {variant}")
        if any(not isinstance(p, str) or not p.strip() or "{" in p or "}" in p for p in prompts):
            raise ValueError(f"Invalid template: {variant}")
    output_dir = args.output_dir or args.augment_from.parent
    output = output_dir / f"jump_score_{len(originals) * 2}.parquet"
    staged = args.work_dir / output.name
    report_path = args.work_dir / "summary.json"
    changes_path = args.work_dir / "prompt_changes.jsonl"
    for path in (output, staged, report_path, changes_path):
        if path.exists():
            raise FileExistsError(path)
    ids = {row["id"] for row in originals}
    if not originals or len(ids) != len(originals):
        raise ValueError("Source IDs must be nonempty and unique")
    groups = {variant: [] for variant in VARIANTS}
    for row in originals:
        variant = row["id"].rsplit("-", 1)[-1]
        groups[variant].append(row)
    added, changes = [], []
    template_usage, assistant_turns = Counter(), Counter()
    for variant, rows in groups.items():
        random.Random("jumpscore-prompts-20261026:" + variant).shuffle(rows)
        for index, original in enumerate(rows):
            row = copy.deepcopy(original)
            messages = json.loads(row["messages"])
            users = [m for m in messages if m["role"] == "user" and any(c.get("type") == "text" for c in m["content"])]
            if len(users) != 1:
                raise ValueError(f"Expected one question: {row['id']}")
            texts = [c for c in users[0]["content"] if c.get("type") == "text"]
            if len(texts) != 1:
                raise ValueError(f"Expected one question text: {row['id']}")
            template_index = index % len(templates[variant])
            before = texts[0]["text"]
            after = templates[variant][template_index]
            if after == before:
                raise ValueError(f"Prompt was not changed: {row['id']}")
            texts[0]["text"] = after
            row["id"] += "-prompt-v2"
            if row["id"] in ids:
                raise ValueError(f"Duplicate augmented ID: {row['id']}")
            ids.add(row["id"])
            row["messages"] = json.dumps(messages, ensure_ascii=False)
            added.append(row)
            changes.append(dict(source_id=original["id"], output_id=row["id"], variant=variant,
                                template_index=template_index, before=before, after=after))
            template_usage[f"{variant}:{template_index}"] += 1
            assistant_turns[variant] += sum(m["role"] == "assistant" for m in messages)
    table = pa.Table.from_pylist(originals + added, schema=source.schema)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with staged.open("xb") as handle:
        pq.write_table(table, handle, compression="zstd")
    checked = pq.read_table(staged)
    if not checked.equals(table) or not checked.slice(0, len(originals)).equals(source):
        raise ValueError("Parquet roundtrip changed source rows")
    by_id = {r["id"]: r for r in originals}
    for row, change in zip(checked.slice(len(originals)).to_pylist(), changes):
        restored = dict(row, id=change["source_id"])
        messages = json.loads(restored["messages"])
        user = next(m for m in messages if m["role"] == "user" and any(c.get("type") == "text" for c in m["content"]))
        text = next(c for c in user["content"] if c.get("type") == "text")
        if text["text"] != change["after"]:
            raise ValueError(f"Augmented prompt differs: {row['id']}")
        text["text"] = change["before"]
        original = by_id[change["source_id"]]
        if messages != json.loads(original["messages"]):
            raise ValueError(f"Non-prompt message changed: {row['id']}")
        restored["messages"] = original["messages"]
        if restored != original:
            raise ValueError(f"Non-prompt row field changed: {row['id']}")
    with changes_path.open("x") as handle:
        for change in changes:
            handle.write(json.dumps(change, ensure_ascii=False) + "\n")
    output_dir.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        pq.write_table(checked, handle, compression="zstd")
    if not pq.read_table(output).equals(checked):
        raise ValueError("Published parquet differs from validated data")
    report = dict(source=str(args.augment_from), path=str(output), original_rows=len(originals),
                  added_rows=len(added), output_rows=len(table),
                  rows_per_variant={v: len(rs) * 2 for v, rs in groups.items()},
                  templates_per_variant={v: len(ts) for v, ts in templates.items()},
                  template_usage=dict(template_usage),
                  assistant_turns=sum(assistant_turns.values()) * 2,
                  templates_path=str(args.templates), changes_path=str(changes_path),
                  validation="All original rows preserved; every added row differs only in ID and question text")
    with report_path.open("x") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/frankweiliu/kckczhang/data/JumpScore_train"))
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reference", type=Path, default=Path(
        "/frankweiliu/kckczhang/data/LLaVA-OneVision-2-Data/parquet/180s/onevision2_180s_352804qa.parquet"
    ))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--augment-from", type=Path)
    parser.add_argument("--templates", type=Path)
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    if args.augment_from is not None:
        if args.templates is None or args.work_dir is None:
            parser.error("--templates and --work-dir are required with --augment-from")
        augment_prompts(args)
    else:
        build(args)


if __name__ == "__main__":
    main()
