#!/usr/bin/env python3
"""Generate resumable FineVideo streaming QA and training parquet."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import TextClient, parse_json_response


TRACKS = ("A", "B", "C", "caption")
TEMPLATE_SYSTEM = (
    "Create varied, natural English user instructions for a realtime video assistant. "
    "Return JSON only. Each candidate must be usable across unrelated videos."
)
TEMPLATE_TASKS = {
    "A": "Ask the assistant to wait for {event}, then notify the user once. Vary syntax, register, and output requirements.",
    "B": "Ask a question whose answer becomes knowable when {event} occurs; the assistant should wait until it can answer. Vary interrogatives and sentence structure.",
    "C": "Ask about video steps, earlier events, or state changes involving {topic}. Create natural turns that could occur in a multi-turn conversation.",
    "caption": "Request ongoing live captions of visible changes. Vary formality, focus, verbosity, and density while preserving continuous updates.",
}
SYSTEM = (
    "Write English streaming video training dialogs using only the supplied FineVideo "
    "activity annotations. Return one JSON object and no other text. Never invent "
    "visual details, exact event times, or facts from the future. Vary assistant "
    "answer openings and sentence structure across turns. Use pronouns and concise "
    "answers when the referent is clear; avoid repeatedly starting with the same "
    "person or object."
)
TRACK_INSTRUCTIONS = {
    "A": (
        "One user request at 0 seconds asks for a notification about the selected event. "
        "The assistant says nothing until the event is observed, then gives one concise "
        "notification. Do not acknowledge the request at 0 seconds."
    ),
    "B": (
        "One user question at 0 seconds asks for a fact that becomes knowable only "
        "at the selected event. The assistant remains silent until that event is observed, "
        "then answers. Add a later assistant update ONLY if a different, later "
        "activity changes the answer to the same question. Never restate an unchanged "
        "answer. The user question must not reveal the answer or include the target "
        "event's hidden object or outcome. Do not answer at 0 seconds."
    ),
    "C": (
        "Write a coherent 2-4 question dialog about a sequence of steps or the same "
        "object's changing state. Ask and answer at multiple activity times. Each "
        "answer should cover only activities already finished at its answer time. "
        "Later questions should refer to earlier answers when natural."
    ),
}


def seconds(value: str) -> float:
    parts = value.split(":")
    if len(parts) != 3:
        raise ValueError(f"invalid timestamp: {value}")
    return round(int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2]), 3)


def load_video(root: Path, video_id: str) -> dict:
    metadata_path = root / "metadata" / f"{video_id}.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    video_path = root / "videos" / metadata["original_video_filename"]
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    duration = float(metadata["duration_seconds"])
    events = []
    for scene in metadata["content_metadata"].get("scenes") or []:
        for activity in scene.get("activities") or []:
            stamp = activity.get("timestamp") or {}
            if not stamp.get("start_timestamp") or not stamp.get("end_timestamp"):
                continue
            start, end = seconds(stamp["start_timestamp"]), seconds(stamp["end_timestamp"])
            if not (0 <= start <= end <= duration + 1):
                continue
            description = (activity.get("description") or "").strip()
            if description:
                events.append({"start": start, "end": end, "description": description})
    events.sort(key=lambda event: (event["start"], event["end"]))
    for index, event in enumerate(events, 1):
        event["id"] = f"a{index:03d}"
    if not events:
        raise ValueError(f"no timed activities for {video_id}")
    return {
        "video_id": video_id,
        "video_path": str(video_path),
        "metadata_path": str(metadata_path),
        "duration": duration,
        "events": events,
    }


def select_target(events: list[dict], track: str, rng: random.Random) -> dict:
    eligible = [event for event in events if event["start"] >= 5 and 0 < event["end"] - event["start"] <= 5]
    if not eligible:
        raise ValueError("no short event interval for A/B")
    return rng.choice(eligible)


def make_prompt(video: dict, track: str, target: dict | None, examples: list[str]) -> str:
    events = video["events"]
    lines = [f"[{event['id']}] {event['start']:.3f}-{event['end']:.3f}s {event['description']}" for event in events]
    selected = f"Selected event: {target['id']}\n" if target else ""
    return (
        f"Video duration: {video['duration']:.3f}s. These are source activity intervals, "
        "not verified frame-accurate trigger times. Use an event's END as the first "
        "safe time to state that its action occurred. Avoid audio or speaker claims "
        "unless the visible action itself supports them.\n"
        + selected
        + "Activities:\n"
        + "\n".join(lines)
        + f"\n\nTask {track}: {TRACK_INSTRUCTIONS[track]}\n"
        + "Candidate user-instruction phrasings for stylistic inspiration (do not "
        + "copy literally; replace placeholders with this video's content):\n"
        + "\n".join(f"- {example}" for example in examples)
        + "\nUse a different natural wording from the examples when writing user turns. "
        + "Never say 'selected event' or mention an annotation ID to the user.\n"
        + "Return exactly one trajectory as JSON: "
        + '{"turns":[{"role":"user|assistant","time":0.0,"text":"...",'
        + '"evidence_ids":["a001"]}]}. '
        + "Each assistant turn must cite the activity IDs supporting its answer. "
        + "User turns may cite none. Keep turns in chronological order. "
        + "For EVERY assistant turn, its time must be at least the exact END time "
        + "of EVERY cited activity; if citing two actions ending at different times, "
        + "use the later end time. Do not round an end time down. "
        + "For assistant answers, vary sentence openings across turns; do not "
        + "repeatedly begin with 'The chef', 'The man', or 'He'. "
        + "For A/B, cite the selected event in the first substantive assistant answer. "
        + "Never add fake silence tokens."
    )


def caption_prompt(examples: list[str]) -> str:
    return (
        "Write only one natural user instruction asking for dense, ongoing "
        "descriptions as a video plays. Use these examples for phrasing variety, "
        "without copying one verbatim. Do not mention any particular video event. "
        "Return JSON only: {\"user_text\":\"...\"}.\nExamples:\n"
        + "\n".join(f"- {example}" for example in examples)
    )


def build_caption(video: dict, user_text: str) -> dict:
    turns = [{"role": "user", "time": 0.0, "text": user_text, "evidence_ids": []}]
    turns.extend(
        {"role": "assistant", "time": event["end"], "text": event["description"], "evidence_ids": [event["id"]]}
        for event in sorted(video["events"], key=lambda item: (item["end"], item["start"]))
    )
    return {"turns": turns}


def caption_rewrite_prompt(video: dict, examples: list[str]) -> str:
    events = sorted(video["events"], key=lambda item: (item["end"], item["start"]))
    lines = [f"[{event['id']}] {event['description']}" for event in events]
    return (
        "Create an alternate live caption trajectory from these FineVideo activity "
        "descriptions. Write one short caption per activity, in exactly the listed "
        "order. Keep every observable fact, object, and action grounded in its own "
        "activity; do not add details, combine activities, or change their order. "
        "Change sentence openings and syntax across neighboring captions. Avoid "
        "a run of 'The chef', 'The man', or 'He' openings. Use natural, plain "
        "English; do not force unusual word order, telegraphic fragments, or "
        "passive voice solely to vary the opening. If a source sentence is already "
        "the clearest wording, it may stay close to the source. Also write one varied opening user "
        "instruction asking for dense live captions. Return JSON only: "
        '{"user_text":"...","captions":[{"id":"a001","text":"..."}]}. '
        "Use these user phrasings only as inspiration:\n"
        + "\n".join(f"- {example}" for example in examples)
        + "\nActivities:\n"
        + "\n".join(lines)
    )


def build_rewritten_caption(video: dict, parsed: dict) -> dict:
    if not isinstance(parsed, dict) or not isinstance(parsed.get("user_text"), str):
        raise ValueError("rewritten caption has no user_text")
    events = sorted(video["events"], key=lambda item: (item["end"], item["start"]))
    captions = parsed.get("captions")
    if not isinstance(captions, list) or len(captions) != len(events):
        raise ValueError("rewritten caption count does not match activities")
    turns = [{"role": "user", "time": 0.0, "text": parsed["user_text"], "evidence_ids": []}]
    for event, caption in zip(events, captions):
        if not isinstance(caption, dict) or caption.get("id") != event["id"]:
            raise ValueError(f"rewritten caption ID/order mismatch at {event['id']}")
        text = caption.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"empty rewritten caption at {event['id']}")
        turns.append({"role": "assistant", "time": event["end"], "text": text.strip(), "evidence_ids": [event["id"]]})
    return {"turns": turns}


def caption_similarity(video: dict, turns: list[dict]) -> dict:
    by_id = {event["id"]: event["description"] for event in video["events"]}
    scores = []
    for turn in turns:
        if turn["role"] != "assistant":
            continue
        source = by_id[turn["evidence_ids"][0]]
        scores.append(difflib.SequenceMatcher(None, source.lower(), turn["text"].lower()).ratio())
    return {"mean": round(sum(scores) / len(scores), 3), "near_copy_count": sum(score >= 0.85 for score in scores)}


def validate(video: dict, track: str, target: dict | None, parsed: dict) -> tuple[list[dict], list[str]]:
    errors = []
    turns = parsed.get("turns") if isinstance(parsed, dict) else None
    if not isinstance(turns, list) or not turns:
        return [], ["missing turns"]
    by_id = {event["id"]: event for event in video["events"]}
    cleaned = []
    last_time = -1.0
    for index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            errors.append(f"turn {index}: not an object")
            continue
        role = turn.get("role")
        raw_time = turn.get("time")
        text = turn.get("text")
        refs = turn.get("evidence_ids", [])
        if role not in ("user", "assistant") or not isinstance(text, str) or not text.strip():
            errors.append(f"turn {index}: invalid role/text")
            continue
        try:
            time = float(raw_time)
        except (TypeError, ValueError):
            errors.append(f"turn {index}: invalid time")
            continue
        if not 0 <= time <= video["duration"] + 1 or time < last_time:
            errors.append(f"turn {index}: out-of-range or unordered time")
        last_time = time
        if not isinstance(refs, list) or any(ref not in by_id for ref in refs):
            errors.append(f"turn {index}: unknown evidence ID")
            refs = []
        if role == "assistant":
            if not refs:
                errors.append(f"turn {index}: assistant has no evidence")
            for ref in refs:
                if by_id[ref]["end"] > time + 0.05:
                    errors.append(f"turn {index}: {ref} ends after answer")
        cleaned.append({"role": role, "time": time, "text": text.strip(), "evidence_ids": refs})
    users = [turn for turn in cleaned if turn["role"] == "user"]
    answers = [turn for turn in cleaned if turn["role"] == "assistant"]
    if not users or not answers:
        errors.append("missing user or assistant turn")
    if track in ("A", "B", "caption") and (len(users) != 1 or users[0]["time"] != 0):
        errors.append("expected one opening user turn")
    if track in ("A", "B") and answers:
        if answers[0]["time"] == 0 or target["id"] not in answers[0]["evidence_ids"]:
            errors.append("first answer does not wait for selected event")
    if track == "B" and len(answers) > 1:
        previously_used = set(answers[0]["evidence_ids"])
        for answer in answers[1:]:
            if not set(answer["evidence_ids"]) - previously_used:
                errors.append("B repeats an answer without new evidence")
            previously_used.update(answer["evidence_ids"])
    if track == "C" and len(users) < 2:
        errors.append("C needs multiple user questions")
    if track == "caption" and len(answers) < 4:
        errors.append("caption has fewer than four updates")
    if users and any(re.search(r"\bselected event\b|\{(?:event|topic)\}|\ba\d{3}\b", user["text"], re.I) for user in users):
        errors.append("user prompt contains a placeholder or annotation ID")
    return cleaned, errors


def generate_templates(client: TextClient, count: int, batch_size: int) -> dict[str, list[str]]:
    bank = {track: [] for track in TRACKS}
    def request_batch(track: str, batch: int) -> list[str]:
        placeholder = "{event}" if track in ("A", "B") else "{topic}" if track == "C" else None
        prompt = (
            f"Track {track}: {TEMPLATE_TASKS[track]}\n"
            f"Write {batch + 5} distinct user-facing instructions. "
            + (f"Include exactly {placeholder} once in each instruction. " if placeholder else "Use no placeholders. ")
            + "Do not name a real event or video. Vary openings and syntax, including "
            "questions, imperatives, conversational wording, and concise requests. "
            "Preserve the task's interaction type. "
            + ("These must ask for information, not ask for an alert or notification. " if track == "B" else "")
            + ("Ask only about observable past or current facts; no hypothetical or future claims. " if track == "C" else "")
            + "Return {\"templates\":[\"...\"]}."
        )
        parsed = client.chat_json(TEMPLATE_SYSTEM, prompt, temperature=0.8)
        return parsed.get("templates", []) if isinstance(parsed, dict) else []

    jobs = [(track, batch_size) for track in TRACKS for _ in range(max(1, (count + batch_size - 1) // batch_size))]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(request_batch, track, size): track for track, size in jobs}
        for future in as_completed(futures):
            track = futures[future]
            placeholder = "{event}" if track in ("A", "B") else "{topic}" if track == "C" else None
            for candidate in future.result():
                if not isinstance(candidate, str):
                    continue
                candidate = candidate.strip()
                if not 10 <= len(candidate) <= 240:
                    continue
                if placeholder and candidate.count(placeholder) != 1:
                    continue
                if not placeholder and "{" in candidate:
                    continue
                if track == "B" and re.search(r"\b(notify|alert|ping|remind|update me|exact time|weather|venue|song|clock|timestamp)\b", candidate, re.I):
                    continue
                if track == "C" and re.search(r"\b(if|could|would|might)\b", candidate, re.I):
                    continue
                key = re.sub(r"\s+", " ", candidate.lower())
                if all(re.sub(r"\s+", " ", existing.lower()) != key for existing in bank[track]):
                    bank[track].append(candidate)
            print(f"[templates] {track}: {len(bank[track])}/{count}", flush=True)
    for track in TRACKS:
        bank[track] = bank[track][:count]
        if len(bank[track]) < 8:
            raise RuntimeError(f"only {len(bank[track])} usable templates for {track}")
    return bank


def tasks_for_video(video: dict, seed: int) -> list[tuple[str, str | None, str | None]]:
    rng = random.Random(f"{seed}:{video['video_id']}")
    tasks = []
    for track in ("A", "B"):
        try:
            target = select_target(video["events"], track, rng)
        except ValueError:
            continue
        tasks.append((track, None, target["id"]))
    tasks.append(("C", None, None))
    tasks.extend(("caption", variant, None) for variant in ("source", "rewrite"))
    return tasks


def task_key(video_id: str, track: str, variant: str | None) -> str:
    return f"{video_id}-{track}" + (f"-{variant}" if variant else "")


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def check_run_config(args: argparse.Namespace) -> None:
    config = {
        "data_root": str(args.data_root.resolve()),
        "model": args.model,
        "seed": args.seed,
        "template_sha256": hashlib.sha256(args.template_bank.read_bytes()).hexdigest(),
    }
    path = args.output_dir / "run_config.json"
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"run configuration differs from existing checkpoints in {args.output_dir}")
    else:
        atomic_json(path, config)


def build_messages(video_url: str, turns: list[dict]) -> str:
    messages = [
        {"role": "system", "time": None, "content": [{"type": "text", "text": "You are a helpful assistant."}]},
        {"role": "user", "time": None, "content": [{"type": "video_url", "video_url": {"url": video_url}}]},
    ]
    messages.extend(
        {"role": turn["role"], "time": turn["time"], "content": [{"type": "text", "text": turn["text"]}]}
        for turn in turns
    )
    return json.dumps(messages, ensure_ascii=False)


def export_parquet(output_dir: Path, data_root: Path) -> tuple[int, int]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    checkpoints = output_dir / "checkpoints"
    rows = []
    failed = 0
    root = data_root.resolve()
    for path in sorted(checkpoints.glob("*.json")):
        key = path.stem
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("errors"):
            failed += 1
            continue
        relative = Path(record["video_path"]).resolve().relative_to(root).as_posix()
        rows.append({
            "id": key,
            "realtime": True,
            "duration": float(record["duration"]),
            "user_audio": None,
            "messages": build_messages(relative, record["turns"]),
        })
    schema = pa.schema([
        ("id", pa.string()),
        ("realtime", pa.bool_()),
        ("duration", pa.float64()),
        ("user_audio", pa.list_(pa.struct([("path", pa.string()), ("start_time", pa.float64())]))),
        ("messages", pa.string()),
    ])
    output = output_dir / "qa.parquet"
    temporary = output.with_name(output.name + ".tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), temporary)
    os.replace(temporary, output)
    return len(rows), failed


def generate_task(
    video: dict,
    track: str,
    variant: str | None,
    target_id: str | None,
    bank: dict[str, list[str]],
    args: argparse.Namespace,
    client: TextClient,
) -> dict:
    key = task_key(video["video_id"], track, variant)
    checkpoint = args.output_dir / "checkpoints" / f"{key}.json"
    if checkpoint.is_file():
        previous = json.loads(checkpoint.read_text(encoding="utf-8"))
        if not previous.get("errors"):
            return previous
    rng = random.Random(f"{args.seed}:{key}")
    examples = rng.sample(bank[track], rng.randint(5, 8))
    target = next((event for event in video["events"] if event["id"] == target_id), None)
    if variant == "source":
        base_prompt = caption_prompt(examples)
    elif variant == "rewrite":
        base_prompt = caption_rewrite_prompt(video, examples)
    else:
        base_prompt = make_prompt(video, track, target, examples)
    attempts = []
    if checkpoint.is_file():
        previous = json.loads(checkpoint.read_text(encoding="utf-8"))
        attempts = previous.get("attempts", [])
    prompt = base_prompt
    raw = ""
    turns = []
    errors = ["not attempted"]
    for _ in range(args.max_attempts):
        try:
            raw = client.chat(SYSTEM, prompt, temperature=0.4)
            parsed = parse_json_response(raw)
            if variant == "source":
                user_text = parsed.get("user_text") if isinstance(parsed, dict) else None
                if not isinstance(user_text, str) or not user_text.strip():
                    raise ValueError("caption prompt response has no user_text")
                parsed = build_caption(video, user_text.strip())
            elif variant == "rewrite":
                parsed = build_rewritten_caption(video, parsed)
            turns, errors = validate(video, track, target, parsed)
        except Exception as error:
            raw, turns, errors = "", [], [str(error)]
        attempts.append({"raw_response": raw, "errors": errors})
        record = {
            "video_id": video["video_id"],
            "video_path": video["video_path"],
            "duration": video["duration"],
            "track": track,
            "caption_variant": variant,
            "target_event": target_id,
            "template_examples": examples,
            "turns": turns,
            "errors": errors,
            "caption_similarity": caption_similarity(video, turns) if variant == "rewrite" and turns else None,
            "attempts": attempts,
            "model": args.model,
        }
        atomic_json(checkpoint, record)
        if not errors:
            break
        prompt = base_prompt + "\nPrevious attempt failed these checks: " + "; ".join(errors) + "\nGenerate a corrected trajectory."
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("../data/finevideo"))
    parser.add_argument("--output-dir", type=Path, default=Path("work/finevideo_qa"))
    parser.add_argument("--video-ids", nargs="+", help="specific metadata basenames")
    parser.add_argument("--limit", type=int, default=0, help="maximum videos after sorting; 0 means all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--base-url", default="https://copilot.tencent.com/v2")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--api-key", default=os.environ.get("CODEBUDDY_API_KEY"))
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--template-bank", type=Path, default=Path("work/finevideo_prompt_diversity/templates_150_reviewed.json"))
    parser.add_argument("--generate-templates", action="store_true")
    parser.add_argument("--templates-only", action="store_true")
    parser.add_argument("--template-count", type=int, default=100)
    parser.add_argument("--template-batch-size", type=int, default=20)
    parser.add_argument("--template-base-url", default=os.environ.get("POLARIS_BASE_URL"))
    parser.add_argument("--template-model", default=os.environ.get("POLARIS_MODEL"))
    parser.add_argument("--template-api-key", default=os.environ.get("POLARIS_API_KEY"))
    parser.add_argument("--seed", type=int, default=20260930)
    args = parser.parse_args()
    if args.workers < 1 or args.max_attempts < 1:
        parser.error("--workers and --max-attempts must be positive")
    if args.generate_templates:
        if not args.template_base_url or not args.template_model:
            parser.error("set POLARIS_BASE_URL and POLARIS_MODEL or pass template endpoint options")
        with TextClient(args.template_base_url, args.template_model, args.template_api_key, timeout=90, retries=2, max_tokens=2048, stream=False, no_thinking=True) as template_client:
            bank = generate_templates(template_client, args.template_count, args.template_batch_size)
            template_usage = template_client.snapshot_usage()
        args.template_bank.parent.mkdir(parents=True, exist_ok=True)
        args.template_bank.write_text(json.dumps(bank, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (args.template_bank.parent / "template_usage.json").write_text(json.dumps(template_usage, indent=2) + "\n", encoding="utf-8")
    else:
        if not args.template_bank.is_file():
            parser.error(f"template bank does not exist: {args.template_bank}")
        bank = json.loads(args.template_bank.read_text(encoding="utf-8"))
    for track in TRACKS:
        if len(bank.get(track, [])) < 8:
            parser.error(f"template bank needs at least 8 entries for {track}")
    if args.templates_only:
        return 0
    if not args.api_key:
        parser.error("set CODEBUDDY_API_KEY or pass --api-key")
    args.data_root = args.data_root.resolve()
    metadata_dir = args.data_root / "metadata"
    video_ids = args.video_ids or sorted(path.stem for path in metadata_dir.glob("*.json"))
    if args.limit:
        video_ids = video_ids[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    check_run_config(args)
    invalid = 0
    with TextClient(args.base_url, args.model, args.api_key, max_tokens=args.max_tokens, no_thinking=args.no_thinking) as client:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for offset in range(0, len(video_ids), 64):
                futures = {}
                for video_id in video_ids[offset:offset + 64]:
                    try:
                        video = load_video(args.data_root, video_id)
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        invalid += 1
                        print(f"[skip] {video_id}: {error}", flush=True)
                        continue
                    for track, variant, target_id in tasks_for_video(video, args.seed):
                        key = task_key(video["video_id"], track, variant)
                        futures[pool.submit(generate_task, video, track, variant, target_id, bank, args, client)] = key
                for future in as_completed(futures):
                    key = futures[future]
                    try:
                        record = future.result()
                        status = "PASS" if not record["errors"] else "REVIEW"
                    except Exception as error:
                        status = f"ERROR: {error}"
                    print(f"[task] {key}: {status}", flush=True)
    rows, missing = export_parquet(args.output_dir, args.data_root)
    atomic_json(args.output_dir / "usage.json", client.snapshot_usage())
    print(f"[done] rows={rows} failed={missing} invalid_videos={invalid} parquet={args.output_dir / 'qa.parquet'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
