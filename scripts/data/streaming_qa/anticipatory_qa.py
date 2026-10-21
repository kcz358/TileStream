"""Generate, verify, export and validate anticipatory video QA.

Usage: python anticipatory_qa.py --help
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import heapq
import io
import itertools
import json
import math
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
import av
import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from common import parse_json_response
from onevision2_caption import parse_caption

DEFAULT_URLS = ["http://127.0.0.1:8100/v1", "http://127.0.0.1:8101/v1"]

EXCLUDE = re.compile(
    "\\b(?:purpose|intent|intention|emotional|formalized|emphasized|safety|precision|likely|probably|suggesting|neurodegenerative)\\b|final state|when the video ends|clockwise|counterclockwise",
    re.IGNORECASE,
)

PIPELINE_VERSION = "grounded-vision-v6-caption-audio"


SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("realtime", pa.bool_()),
        ("duration", pa.float64()),
        ("user_audio", pa.list_(pa.struct([("path", pa.string()), ("start_time", pa.float64())]))),
        ("messages", pa.string()),
    ]
)


MODEL = "Qwen3.5-122B-A10B"


GENERATE = """You design questions for a live video observer. Only the supplied
caption is available to you; a separate vision pass will validate your proposals.
Return JSON {"qa":[{"segment":integer,"question":string,"question_alt":string,
"answer":string,"expected_time":number,"type":string,"modality":"visual"|"audio"|"audio_visual",
"source_quote":string}]}.
Produce 8 to 12 diverse atomic QA proposals about later visible events, spanning
the video. Each question must be natural BEFORE its evidence appears and request
an answer once that specific event is visible. Avoid revealing the answer, future
names, colors, counts, objects or tools not yet introduced. Use an observable
anchor such as 'When the box is opened, tell me what is inside' or 'Watch for the
next ingredient they add and tell me what it is'. Do not invent events or facts.
Favor actions, object reveals, tool use, state changes, destinations, quantities,
on-screen text, event order, spoken content and sounds explicitly described
in the source caption. For audio/audio_visual QA, source_quote must be an EXACT
caption substring explicitly supporting the audible answer; do not invent speech
or sounds from silent actions. Audio QA are retained from source annotations,
not checked by this vision-only model. No inferred intent, subjective judgments,
generic scene descriptions or facts already visible at the beginning. Answers
must be short (at most 18 words), exact, and fully supported by one caption
segment. Both question wordings must ask the SAME thing. expected_time is only
a search hint INSIDE that segment, never treated as verified evidence. Choose
events at least 8 seconds after the start. Each proposal must be distinct.
Question wording must identify a trigger without predicting its result. Avoid
vague 'next action' and 'final state' prompts. Both alternatives must make sense
at a moment 12 seconds before the caption segment starts: no future-only object
references. Focus on 3 or 4 temporally adjacent events per 40-second region.
Never mention the answer in either question: 'When he picks up the lighter,
what heats the pin?' is invalid. Instead ask 'Tell me which tool heats the pin'.
Caption segments (zero-based indices):
"""


VERIFY = """You inspect chronological video frames sampled at 1 FPS. Each frame
has an explicit timestamp in seconds. Evaluate the proposed delayed questions
against ONLY these frames. Do not trust the caption answer or search hint.
The questions will be asked at the FIRST frame time and should be answerable
only LATER. For EACH proposal return JSON {"verified":[{"index":integer,
"valid":boolean,"first_evidence_time":number|null,"answer":string,
"confidence":number,"reason":string}]}.
valid=true ONLY if: (1) the question is meaningful at the first frame, identifies
its subject/trigger without leaking the future answer; (2) the answer is not
already available at the first frame; (3) a later frame clearly shows enough
evidence to answer; (4) no earlier supplied frame already answers this question.
first_evidence_time must be an EXACT supplied frame timestamp, the earliest
frame at which the COMPLETE short answer is visually supported. If the object
or fact is visible initially, the trigger is ambiguous or has already happened,
the proposed event never occurs, or only audio could answer, reject it. For a
question asking what happens AFTER an anchor, wait for that following action.
Correct proposed answers when frames disagree. An 18-word maximum answer must
be complete at that first time, without describing later events. Confidence
must reflect ambiguity and image quality. No external knowledge. Keep reason
under 12 words. Inspect all frames, not only the expected time.
Proposals:
"""


REVIEW = """Review proposed delayed questions using ONLY the attached frames and
the supplied source caption segments. Return JSON {"verified":[{"index":integer,
"valid":boolean,"first_evidence_time":number|null,"answer":string,
"confidence":number,"reason":string}]}.
Each question is asked during the FIRST THREE frame seconds. This is a live
video: its future trigger need not happen yet, but the question must make sense
then. Reject questions that give away their answer in either wording, reference
specific unintroduced objects, require guessing intention, assume the video has
ended, or use a vague 'next' with competing events. Reject answers involving
exact small text, names, URLs, brands, or numbers not clearly readable at this
image resolution. Never invent OCR or use prior knowledge.
Every accepted answer must be supported BOTH by the source caption segment AND
by the image at the proposed evidence time. Prefer the short caption answer;
do not add any extra detail. If a model observation contradicts the source
caption, reject rather than speculate. Verify that the answer is unavailable
in ALL first-three-second frames, and the complete answer is supported at the
evidence frame without using later frames. Find the earliest evidence frame:
if it was answerable earlier, correct the timestamp. Reject uncertain timing.
For a question about what happens AFTER an anchor, wait for the following
action. Do not confuse planned actions, touching and completion. No inferred
purpose, emotions, exact movement direction, or guessed material. Answer at
most 18 words. Inspect images directly; earlier model results may be wrong.
Source and proposals:
"""


BLIND_VERIFY = """Inspect these chronological 1 FPS frames independently. Answer
each delayed question using ONLY the images. No expected answer or time is
provided. Return JSON {"verified":[{"index":integer,"valid":boolean,
"first_evidence_time":number|null,"answer":string,"confidence":number,
"reason":string}]}.
Every question is asked during the FIRST THREE seconds shown. The TRIGGER should
happen LATER; this is a delayed question, so do not reject merely because its
trigger has not occurred initially. Its referenced person or scene must be
identifiable initially; a generic future 'tool' or 'container' is fine, but a
specific not-yet-seen tool name or color leaks future information. Reject if it
gives away its own answer, its answer is already visible in those first three
seconds, or the trigger is ambiguous. In particular 'next action' means
the FIRST following action, not any later action. Reject vague 'final state'
questions because a live observer cannot know the video has ended. Check both
wordings. When valid, find the EARLIEST supplied frame supporting the COMPLETE
answer (maximum 18 words). Do not include anything learned from later frames.
For counts wait until the requested set is complete. For 'after X', first locate
X and then the first action after it. Timestamp must equal a supplied frame
time. No audio or inferred purpose. Confidence is 0 to 1; keep reason short.
Questions:
"""


SYSTEM = (
    "You are watching a live video. Keep track of all pending questions. "
    "Answer each question as soon as its evidence becomes available, identifying "
    "the question by its Q label. Stay silent while evidence is unavailable."
)

TRACE_POLICY = "one_single_and_one_multi_per_qa"


def dump_new(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


class Client:
    def __init__(self, urls):
        self.urls = urls
        self.http = httpx.Client(
            timeout=300, limits=httpx.Limits(max_connections=256, max_keepalive_connections=128)
        )

    def call(self, content, seed, tokens=1800):
        body = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": "Return one valid JSON object, never a JSON array."},
                {"role": "user", "content": content},
            ],
            "temperature": 0.45 if isinstance(content, str) else 0.0,
            "max_tokens": tokens,
            "seed": seed,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for attempt in range(3):
            try:
                response = self.http.post(
                    self.urls[seed % len(self.urls)] + "/chat/completions", json=body
                )
                response.raise_for_status()
                raw = response.json()
                if raw["choices"][0]["finish_reason"] == "length":
                    body["max_tokens"] = min(int(body["max_tokens"]) * 2, 6000)
                    raise ValueError("truncated model output")
                result = parse_json_response(raw["choices"][0]["message"]["content"])
                if not isinstance(result, dict):
                    raise ValueError("model output must be a JSON object")
                return result, raw.get("usage", {})
            except (httpx.HTTPError, ValueError, KeyError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)


def frames(path, start, end, max_side=320):
    output = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = 2
        container.seek(int(start / stream.time_base), stream=stream, backward=True)
        target = int(start)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            stamp = float(frame.pts * stream.time_base)
            if stamp + 0.02 < target:
                continue
            if target > end or stamp > end + 0.2:
                break
            image = frame.to_image()
            image.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=75)
            output.append((target, base64.b64encode(buffer.getvalue()).decode()))
            target += 1
    if len(output) < 3:
        raise ValueError("too few decoded frames")
    return output


def duration(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.duration is not None:
            return float(stream.duration * stream.time_base)
        if container.duration is not None:
            return container.duration / av.time_base
    raise ValueError("unknown video duration")


def text_message(role, text, stamp):
    return {
        "role": role,
        "time": stamp,
        "content": [{"type": "text", "text": text, "video_url": None}],
    }


def make_traces(video, verified, vid, video_duration, limit):
    payload = {
        "video_id": vid,
        "video_path": str(video),
        "duration": video_duration,
        "certified_qa": [
            {**qa, "prefix_certified_through": qa["verified_window_start"] + 6} for qa in verified
        ],
    }
    return [
        {
            "row": row,
            "qa_pairs": record["qa_pairs"],
            "video_start": record["video_start"],
            "video_end": record["video_end"],
        }
        for row, record in traces_for_video(payload, limit)
    ]


def process(record, source_index, args, client):
    rel = record["images_source"][0]
    vid = hashlib.sha1(rel.encode()).hexdigest()[:16]
    saved = args.output / "videos" / vid[:2] / f"{vid}.json"
    if saved.exists():
        payload = json.loads(saved.read_text())
        if payload.get("pipeline_version") != PIPELINE_VERSION:
            raise ValueError("output contains another pipeline version")
        return payload, True
    video = args.video_root / rel
    if not video.is_file():
        return {"video_id": vid, "status": "missing_video", "traces": []}, False
    video_duration = duration(video)
    caption = record["messages"][1]["content"]
    segments = [s for s in parse_caption(caption) if s.start < video_duration]
    if len(segments) < 2:
        return {"video_id": vid, "status": "no_timeline", "traces": []}, False
    seed = int(vid[:8], 16)
    timeline = [
        {"segment": i, "start": s.start, "end": min(s.end, video_duration), "caption": s.text}
        for i, s in enumerate(segments)
    ]
    if video_duration > 300:
        regions = {}
        for segment in timeline:
            regions.setdefault(int(segment["start"] // 180), []).append(segment)
        batches = [regions[key] for key in sorted(regions)]
    else:
        batches = [timeline]
    proposals = []
    usages = []
    for batch_index, batch in enumerate(batches):
        proposed, batch_usage = client.call(
            GENERATE + json.dumps(batch, ensure_ascii=False), seed + batch_index, 2400
        )
        allowed_segments = {segment["segment"] for segment in batch}
        for candidate in proposed.get("qa", []):
            try:
                if int(candidate["segment"]) in allowed_segments:
                    proposals.append(candidate)
            except (KeyError, ValueError, TypeError):
                continue
        usages.append(batch_usage)
    usage = usages[0] if len(usages) == 1 else {"batches": usages}
    candidates = []
    seen_questions = set()
    for candidate in proposals:
        try:
            segment = timeline[int(candidate["segment"])]
            expected = float(candidate["expected_time"])
            if not (max(8, segment["start"]) <= expected <= segment["end"]):
                continue
            if not all(
                isinstance(candidate.get(k), str) and candidate[k].strip()
                for k in ["question", "question_alt", "answer"]
            ):
                continue
            forbidden = [
                "when the video ends",
                "final state",
                "primary purpose",
                "intent",
                "why ",
                "what time of day",
                "upload schedule",
            ]
            if any(
                term
                in (
                    candidate["question"]
                    + " "
                    + candidate["question_alt"]
                    + " "
                    + candidate.get("type", "")
                ).lower()
                for term in forbidden
            ):
                continue
            identity = candidate["question"].strip().casefold()
            if identity in seen_questions:
                continue
            seen_questions.add(identity)
            candidates.append(
                {
                    **candidate,
                    "segment": segment["segment"],
                    "expected_time": expected,
                    "candidate_index": len(candidates),
                    "modality": candidate.get("modality", "visual"),
                }
            )
        except (KeyError, ValueError, TypeError, IndexError):
            continue
    candidates.sort(key=lambda c: c["expected_time"])
    groups = []
    for candidate in candidates:
        if not groups or candidate["expected_time"] - groups[-1][0]["expected_time"] > 32:
            groups.append([])
        groups[-1].append(candidate)
    verified = []
    checks = []
    for group_index, group in enumerate(groups):
        start = max(0, math.floor(min(timeline[c["segment"]]["start"] for c in group)) - 12)
        end = min(
            math.ceil(video_duration) - 1, math.ceil(max(c["expected_time"] for c in group)) + 10
        )
        if end - start > 72:
            start = max(start, math.floor(min(c["expected_time"] for c in group)) - 24)
        if end - start > 90:
            continue
        visual_group = []
        for candidate in group:
            if caption_audio(candidate):
                segment = timeline[candidate["segment"]]
                quote = candidate.get("source_quote", "")
                stamp = math.ceil(segment["end"])
                if not isinstance(quote, str) or len(quote) < 3 or quote not in segment["caption"]:
                    continue
                if stamp <= start + 6 or stamp >= video_duration or stamp - start > 80:
                    continue
                verified.append(
                    {
                        **candidate,
                        "first_evidence_time": stamp,
                        "verified_window_start": start,
                        "verified_window_end": min(video_duration, stamp + 4),
                        "prefix_certified_through": start + 6,
                        "valid": True,
                        "evidence_basis": "source_caption",
                        "audio_verified": False,
                        "timing_basis": "caption_segment_end",
                        "source_caption": segment["caption"],
                        "source_segment_start": segment["start"],
                        "source_segment_end": segment["end"],
                    }
                )
                checks.append(
                    {
                        "candidate_index": candidate["candidate_index"],
                        "method": "retain_source_audio_annotation",
                        "audio_verified": False,
                    }
                )
            else:
                visual_group.append(candidate)
        group = visual_group
        if not group:
            continue
        sampled = frames(video, start, end, args.frame_side)
        content = [
            {
                "type": "text",
                "text": VERIFY
                + json.dumps(
                    [
                        {
                            "index": c["candidate_index"],
                            "question": c["question"],
                            "question_alt": c["question_alt"],
                            "proposed_answer": c["answer"],
                            "search_hint": c["expected_time"],
                        }
                        for c in group
                    ],
                    ensure_ascii=False,
                ),
            }
        ]
        for stamp, encoded in sampled:
            content.extend(
                [
                    {"type": "text", "text": f"Frame time: {stamp}s"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + encoded},
                    },
                ]
            )
        blind_content = [
            {
                "type": "text",
                "text": BLIND_VERIFY
                + json.dumps(
                    [
                        {
                            "index": c["candidate_index"],
                            "question": c["question"],
                            "question_alt": c["question_alt"],
                        }
                        for c in group
                    ],
                    ensure_ascii=False,
                ),
            }
        ] + content[1:]
        blind, blind_usage = client.call(blind_content, seed + group_index + 101, 1400)
        checks.append(
            {
                "window_start": start,
                "window_end": end,
                "frame_times": [s for s, _ in sampled],
                "blind_result": blind,
                "blind_usage": blind_usage,
            }
        )
        observations = {int(c["index"]): c for c in blind.get("verified", [])}
        review_proposals = []
        for candidate in group:
            observed = observations.get(candidate["candidate_index"], {})
            if observed.get("valid") is not True:
                continue
            review_proposals.append(
                {
                    "index": candidate["candidate_index"],
                    "question": candidate["question"],
                    "question_alt": candidate["question_alt"],
                    "caption_segment": timeline[candidate["segment"]],
                    "caption_answer": candidate["answer"],
                    "observed_answer": observed.get("answer"),
                    "evidence_time": observed.get("first_evidence_time"),
                }
            )
        if review_proposals:
            review_content = [
                {"type": "text", "text": REVIEW + json.dumps(review_proposals, ensure_ascii=False)}
            ] + content[1:]
            result, vision_usage = client.call(review_content, seed + group_index + 202, 1400)
            checks[-1]["review_result"] = result
            checks[-1]["review_usage"] = vision_usage
        else:
            result = {"verified": []}
        blind_by_index = {int(c["index"]): c for c in blind.get("verified", [])}
        by_index = {c["candidate_index"]: c for c in group}
        times = {s for s, _ in sampled}
        for check in result.get("verified", []):
            try:
                index = int(check["index"])
                stamp = float(check["first_evidence_time"])
                independent = blind_by_index.get(index, {})
                blind_stamp = float(independent.get("first_evidence_time"))
                if (
                    check.get("valid") is not True
                    or index not in by_index
                    or float(check.get("confidence", 0)) < args.confidence
                    or independent.get("valid") is not True
                    or float(independent.get("confidence", 0)) < args.confidence
                    or blind_stamp not in times
                    or abs(blind_stamp - stamp) > 2
                    or blind_stamp - start < 7
                    or stamp not in times
                    or stamp - start < 5
                    or not isinstance(check.get("answer"), str)
                    or not 1 <= len(check["answer"].split()) <= 22
                ):
                    continue
                if (
                    not isinstance(independent.get("answer"), str)
                    or not 1 <= len(independent["answer"].split()) <= 22
                ):
                    continue
                verified.append(
                    {
                        **by_index[index],
                        **check,
                        "first_evidence_time": stamp,
                        "verified_window_start": start,
                        "verified_window_end": end,
                    }
                )
            except (ValueError, TypeError, KeyError):
                continue
    traces = make_traces(video, verified, vid, video_duration, args.traces_per_video)
    payload = {
        "video_id": vid,
        "pipeline_version": PIPELINE_VERSION,
        "source": "LLaVA-OneVision2-caption",
        "source_file": str(args.annotations),
        "source_index": source_index,
        "video_path": str(video),
        "duration": video_duration,
        "model": MODEL,
        "status": "accepted" if traces else "insufficient_verified_qa",
        "caption_segments": timeline,
        "candidates": candidates,
        "verified_qa": verified,
        "vision_checks": checks,
        "generation_usage": usage,
        "traces": traces,
    }
    dump_new(saved, payload)
    return payload, False


def generate(args):
    args.output.mkdir(parents=True, exist_ok=True)
    dump_new(
        args.output / f"run-{int(time.time())}.json",
        {
            **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "model": MODEL,
            "started": time.time(),
        },
    )
    client = Client(args.urls)
    stats = Counter()
    began = time.time()
    buffer = []
    shard_index = len(list((args.output / "parquet").glob("part-*.parquet")))
    emitted = set()
    for path in (args.output / "parquet").glob("part-*.parquet"):
        emitted.update(pq.read_table(path, columns=["id"])["id"].to_pylist())
    stats["traces"] = len(emitted)
    journal = (args.output / f"journal-{int(began)}.jsonl").open("a", buffering=1)

    def flush():
        nonlocal shard_index
        if not buffer:
            return
        path = args.output / "parquet" / f"part-{shard_index:06d}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        temporary = path.with_suffix(".parquet.inprogress")
        if temporary.exists():
            raise FileExistsError(temporary)
        pq.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA), temporary, compression="zstd")
        os.rename(temporary, path)
        buffer.clear()
        shard_index += 1

    def consume(future, index):
        try:
            payload, resumed = future.result()
            stats[payload["status"]] += 1
            stats["resumed"] += resumed
            for trace in payload["traces"]:
                row = trace["row"]
                if row["id"] in emitted:
                    continue
                emitted.add(row["id"])
                buffer.append(row)
                stats["traces"] += 1
            if len(buffer) >= args.shard_size:
                flush()
            journal.write(
                json.dumps(
                    {
                        "source_index": index,
                        "video_id": payload["video_id"],
                        "status": payload["status"],
                        "traces": len(payload["traces"]),
                        "time": time.time(),
                    }
                )
                + "\n"
            )
        except Exception as error:
            stats["errors"] += 1
            journal.write(
                json.dumps(
                    {
                        "source_index": index,
                        "status": "error",
                        "error": str(error)[:1000],
                        "time": time.time(),
                    }
                )
                + "\n"
            )
        stats["processed"] += 1
        if stats["processed"] % 10 == 0:
            elapsed = time.time() - began
            print(
                json.dumps(
                    {
                        **stats,
                        "elapsed_seconds": round(elapsed),
                        "traces_per_hour": round(stats["traces"] / max(elapsed, 1) * 3600),
                    }
                ),
                flush=True,
            )

    deadline = began + args.hours * 3600
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {}
        with args.annotations.open() as handle:
            for index, line in enumerate(handle):
                if index < args.offset:
                    continue
                if args.limit and index >= args.offset + args.limit or time.time() >= deadline:
                    break
                record = json.loads(line)
                if not record.get("images_source"):
                    continue
                future = pool.submit(process, record, index, args, client)
                pending[future] = index
                if len(pending) >= args.workers * 2:
                    completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in completed:
                        consume(future, pending.pop(future))
            while pending:
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    consume(future, pending.pop(future))
    flush()
    journal.close()
    dump_new(
        args.output / f"report-{int(time.time())}.json",
        {
            **stats,
            "elapsed_seconds": time.time() - began,
            "schema": str(SCHEMA),
            "finished": time.time(),
        },
    )
    print(json.dumps(dict(stats)), flush=True)
    if shard_index:
        merge_shards(args)


def merge_shards(args):
    paths = sorted((args.output / "parquet").glob("part-*.parquet"))
    target = args.output / f"realtime-merged-{int(time.time())}.parquet"
    if not paths:
        raise ValueError("no completed parquet shards")
    counts = Counter()
    seen = set()
    with pq.ParquetWriter(target, SCHEMA, compression="zstd") as writer:
        for path in paths:
            source = pq.ParquetFile(path)
            if source.schema_arrow != SCHEMA:
                raise ValueError(f"schema mismatch: {path}")
            for batch in source.iter_batches(batch_size=2048):
                for row in batch.to_pylist():
                    if row["id"] in seen:
                        raise ValueError("duplicate trace id")
                    seen.add(row["id"])
                    messages = json.loads(row["messages"])
                    timed = [m for m in messages if m.get("time") is not None]
                    questions = [m for m in timed if m["role"] == "user"]
                    answers = [m for m in timed if m["role"] == "assistant"]
                    if (
                        not row["realtime"]
                        or len(questions) < 2
                        or len(answers) != len(questions)
                        or any((a["time"] > b["time"] for a, b in zip(timed, timed[1:])))
                        or (
                            max((m["time"] for m in questions)) >= min((m["time"] for m in answers))
                        )
                        or (max((m["time"] for m in answers)) >= row["duration"])
                    ):
                        raise ValueError(f"invalid trace schedule: {row['id']}")
                    counts[f"{len(questions)}_questions"] += 1
                    counts["qa_pairs"] += len(questions)
                    labels = [m["content"][0]["text"].split(":", 1)[0] for m in answers]
                    if labels != sorted(labels):
                        counts["out_of_order_answers"] += 1
                writer.write_batch(batch)
                counts["traces"] += len(batch)
    dump_new(
        target.with_suffix(".stats.json"),
        {
            **counts,
            "shards": len(paths),
            "schema": str(SCHEMA),
            "model": MODEL,
            "pipeline_version": PIPELINE_VERSION,
        },
    )
    target.with_suffix(".yaml").write_text(
        f"datasets:\n  - path: {target}\n    data_folder: {args.video_root}\n    data_type: parquet\n"
    )
    print(json.dumps({"merged": str(target), **counts}), flush=True)


CERTIFY_PROMPT = """Audit live-video questions against the attached chronological frames.
Each question is asked at one of the initial seven frame timestamps shown for
its group. All SEVEN initial frames must leave the complete answer unknown.
Generic future references such as 'when the box opens', 'the next tool', or
'after they pour the mixture' are allowed before that event. Reject specific
unintroduced identities, not every reference to a future event or object.
The later frames show candidate evidence boundaries. Inspect the actual images;
source captions and prior answers are fallible. Return JSON {"verified":[
{"index":integer,"valid":boolean,"first_evidence_time":number|null,
"answer":string,"confidence":number,"reason":string}]}.
Reject if EITHER question wording gives away the answer, assumes specific unseen
objects/names/colors, has an ambiguous trigger or needs audio. A generic future
action can be requested before it occurs. Reject if the answer is available in
any of the seven initial frames. Do not infer ingredient identities from white
powders or liquids, material, brands, feelings, intentions, or sound. Only read
text that is directly legible; never invent OCR. Source captions cannot prove
a detail hidden in the frame. Names must be visibly labeled.
For each accepted question return the EARLIEST later attached frame supporting
its COMPLETE answer. Questions asking what occurs AFTER an anchor require the
first relevant following event. Do not choose a later clearer display when an
earlier frame already suffices. For counts or compound actions wait until all
necessary evidence appears. If the first boundary frame already answers, reject
because the onset is outside the sampled local boundary. If no local frame
supports the answer, reject. The answer must address the exact question and
be at most 18 words. Do not combine future actions: sprinkling does not prove
rubbing; touching does not prove placement; showing does not prove removal.
Do not assume the video has ended or ask vague final-state questions. Reject
uncertain timing and unsupported claims. Use only supplied frame timestamps.
Return one verdict per index and a short reason (maximum 16 words).
Question records:
"""


def caption_audio(qa):
    return (
        qa.get("modality") in {"audio", "audio_visual"}
        and qa.get("evidence_basis", "source_caption") == "source_caption"
    )


def caption_verdict(payload, qa, source, prefix=False):
    record = {
        "certification_record": str(source),
        "video_id": payload["video_id"],
        "candidate_index": qa["candidate_index"],
        "question": qa["question"],
        "stored_answer": qa["answer"],
        "stored_time": qa["first_evidence_time"],
        "passed": True,
        "method": "retain_source_audio_annotation",
        "evidence_basis": "source_caption",
        "audio_verified": False,
        "timing_basis": "caption_segment_end",
        "source_quote": qa["source_quote"],
    }
    if prefix:
        record.update(
            prefix_start=qa["verified_window_start"],
            prefix_end=qa["verified_window_start"] + 6,
            prefix_audio_verified=False,
        )
    return record


def certify(path, output, client):
    payload = json.loads(path.read_text())
    target = output / "certifications" / payload["video_id"][:2] / (payload["video_id"] + ".json")
    if target.exists():
        return {"status": "resumed"}
    groups = {}
    for qa in payload["verified_qa"]:
        text = " ".join((qa[k] for k in ["question", "question_alt", "answer"]))
        if EXCLUDE.search(text):
            continue
        groups.setdefault(qa["verified_window_start"], []).append(qa)
    accepted = [qa for qa in payload["verified_qa"] if caption_audio(qa)]
    checks = [caption_verdict(payload, qa, path) for qa in accepted]
    for start, group in groups.items():
        group = [qa for qa in group if not caption_audio(qa)]
        if not group:
            continue
        images = dict(frames(payload["video_path"], start, start + 6))
        records = []
        for qa in group:
            stamp = qa["first_evidence_time"]
            boundary_start = max(start + 7, int(stamp) - 6)
            boundary_end = min(payload["duration"] - 0.3, stamp + 4)
            if boundary_end - boundary_start < 2:
                continue
            local = frames(payload["video_path"], boundary_start, boundary_end)
            images.update(local)
            records.append(
                {
                    "index": qa["candidate_index"],
                    "question": qa["question"],
                    "question_alt": qa["question_alt"],
                    "proposed_answer": qa["answer"],
                    "source_caption": payload["caption_segments"][qa["segment"]]["caption"],
                    "local_boundary_start": boundary_start,
                    "local_frame_times": [t for t, _ in local],
                }
            )
        if not records or len(images) > 96:
            continue
        content = [
            {"type": "text", "text": CERTIFY_PROMPT + json.dumps(records, ensure_ascii=False)}
        ]
        for stamp, encoded in sorted(images.items()):
            content.extend(
                [
                    {"type": "text", "text": f"Frame time: {stamp}s"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + encoded},
                    },
                ]
            )
        result, usage = client.call(
            content, int(payload["video_id"][:8], 16) + int(start) + 404, 2000
        )
        checks.append(
            {
                "window_start": start,
                "frame_times": sorted(images),
                "records": records,
                "result": result,
                "usage": usage,
            }
        )
        by_index = {qa["candidate_index"]: qa for qa in group}
        allowed = {r["index"]: r for r in records}
        for verdict in result.get("verified", []):
            try:
                index = int(verdict["index"])
                stamp = float(verdict["first_evidence_time"])
                record = allowed[index]
                if (
                    verdict.get("valid") is not True
                    or float(verdict.get("confidence", 0)) < 0.9
                    or stamp not in record["local_frame_times"]
                    or (stamp <= record["local_boundary_start"])
                    or (stamp - start < 7)
                    or (not isinstance(verdict.get("answer"), str))
                    or (not 1 <= len(verdict["answer"].split()) <= 18)
                    or EXCLUDE.search(verdict["answer"])
                ):
                    continue
                accepted.append(
                    {
                        **by_index[index],
                        **verdict,
                        "first_evidence_time": stamp,
                        "prefix_certified_through": start + 6,
                    }
                )
            except (KeyError, ValueError, TypeError):
                continue
    dump_new(
        target,
        {
            "version": "prefix-boundary-v1",
            "source_record": str(path),
            "video_id": payload["video_id"],
            "video_path": payload["video_path"],
            "duration": payload["duration"],
            "certified_qa": accepted,
            "checks": checks,
        },
    )
    return {
        "status": "certified",
        "qa": len(accepted),
        "groups": len(checks),
        "video_id": payload["video_id"],
    }


GROUND_BLIND = """Observe ALL chronological 1 FPS frames and answer delayed questions.
These questions are posed in the INITIAL SEVEN seconds. Answers must arrive
LATER. The answer being unavailable initially is REQUIRED, not a rejection.
A future generic trigger, object reveal, or person entering is permitted.
Reject only answer leakage, an unintroduced specific identity, an ambiguous
trigger, or a question whose answer already appears in the initial seven seconds.
For each question, find the EARLIEST frame providing its COMPLETE short answer.
For 'after X', locate X then its first following action. Do not select another
later occurrence. For counts, wait for the full set. For motion, compare frames.
Use pixels only. No captions, audio, invented OCR, ingredient identities from
white powders, brands, material guesses, inferred intent or feelings.
Answer precisely what was asked, with minimal observable detail and no later
action appended. Do not say 'final' when the video continues. If unsupported,
reject. Confidence >=0.9 requires clear evidence. Timestamps must be supplied.
Do not volunteer a count when asked what is revealed, a color when asked which
tool, or a manner/purpose when asked an action. Prefer 'small turtle toys' over
'two black baby turtles' when the question only asks what appears. Do not
identify breeds, occupations or named people without visible labels. If asked
an ingredient that is visually uncertain, reject instead of giving vague powder.
Return JSON {"verified":[{"index":integer,"valid":boolean,
"first_evidence_time":number|null,"answer":string,"confidence":number,
"reason":string}]}. Answers maximum 12 words; reasons maximum 12 words.
Questions:
"""


GROUND_CONFIRM = """Independently verify proposed delayed live-video answers against
ALL attached chronological 1 FPS frames. Prior model claims can be wrong.
Questions are asked during the first SEVEN seconds; their answers SHOULD NOT
be available then. A future generic trigger is allowed and should happen later.
For each ORIGINAL question, verify the exact visible answer and find its earliest
complete evidence. Inspect earlier frames for competing occurrences. Reject
ambiguous references or 'next' selecting a later event instead of the first.
Use the shortest fully supported answer. Do not add unrequested counts, colors,
purpose, action manner, breeds or occupations. Prefer generic observable nouns
when their finer classification cannot be established visually.
Reject unsupported numbers, identities,
colors, actions, intent, audio and unreadable text. Verify motions across frames.
Do not include a later action in an answer at an earlier frame. No guessing.
If the proposed answer has unsupported claims, reject rather than invent a fix.
An alternative question is allowed ONLY if it asks precisely the SAME target,
introduces no different temporal anchor, object name, color, count or premise,
and does not imply the answer. Otherwise mark alternative_equivalent=false;
the original may remain valid. Reject if the original leaks its own answer or
assumes an unintroduced specific object/person. All seven initial frames must
leave its answer unknown. Return JSON {"verified":[{"index":integer,
"valid":boolean,"first_evidence_time":number|null,"answer":string,
"confidence":number,"alternative_equivalent":boolean,"reason":string}]}.
Answers <=12 words, reasons <=12 words. Use supplied timestamps ONLY.
Proposals:
"""


def frame_content(prompt, records, images):
    result = [{"type": "text", "text": prompt + json.dumps(records, ensure_ascii=False)}]
    for stamp, encoded in images:
        result.extend(
            [
                {"type": "text", "text": f"Frame time: {stamp}s"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
            ]
        )
    return result


def valid_grounding(verdict, allowed_times, start):
    try:
        return (
            verdict.get("valid") is True
            and float(verdict.get("confidence", 0)) >= 0.9
            and (float(verdict["first_evidence_time"]) in allowed_times)
            and (float(verdict["first_evidence_time"]) > start + 6)
            and isinstance(verdict.get("answer"), str)
            and (1 <= len(verdict["answer"].split()) <= 12)
            and (not EXCLUDE.search(verdict["answer"]))
        )
    except (KeyError, ValueError, TypeError):
        return False


def ground(path, output, client):
    payload = json.loads(path.read_text())
    target = output / "certifications" / payload["video_id"][:2] / (payload["video_id"] + ".json")
    if target.exists():
        return {"status": "resumed"}
    groups = {}
    for qa in payload["certified_qa"]:
        if not EXCLUDE.search(qa["question"]):
            groups.setdefault(qa["verified_window_start"], []).append(qa)
    accepted = [qa for qa in payload["certified_qa"] if caption_audio(qa)]
    checks = [caption_verdict(payload, qa, path) for qa in accepted]
    for start, group in groups.items():
        group = [qa for qa in group if not caption_audio(qa)]
        if not group:
            continue
        end = min(
            payload["duration"] - 0.3,
            max((q["first_evidence_time"] for q in group)) + 5,
            start + 88,
        )
        images = frames(payload["video_path"], start, end, 448)
        times = {t for t, _ in images}
        questions = [{"index": q["candidate_index"], "question": q["question"]} for q in group]
        seed = int(payload["video_id"][:8], 16) + int(start) + 909
        result, usage = client.call(frame_content(GROUND_BLIND, questions, images), seed, 1800)
        by_index = {q["candidate_index"]: q for q in group}
        proposed = []
        blind = {}
        for verdict in result.get("verified", []):
            index = verdict.get("index")
            if (
                index not in by_index
                or index in blind
                or (not valid_grounding(verdict, times, start))
            ):
                continue
            blind[index] = verdict
            proposed.append(
                {
                    "index": index,
                    "question": by_index[index]["question"],
                    "question_alt": by_index[index]["question_alt"],
                    "proposed_answer": verdict["answer"],
                    "proposed_evidence_time": verdict["first_evidence_time"],
                }
            )
        check_answer = {
            "window_start": start,
            "window_end": end,
            "frame_times": sorted(times),
            "questions": questions,
            "blind_result": result,
            "blind_usage": usage,
        }
        if proposed:
            confirmed, confirm_usage = client.call(
                frame_content(GROUND_CONFIRM, proposed, images), seed + 1, 1800
            )
            check_answer.update(
                {
                    "proposals": proposed,
                    "confirmation": confirmed,
                    "confirmation_usage": confirm_usage,
                }
            )
            seen = set()
            for verdict in confirmed.get("verified", []):
                index = verdict.get("index")
                if (
                    index not in blind
                    or index in seen
                    or (not valid_grounding(verdict, times, start))
                ):
                    continue
                seen.add(index)
                stamp = float(verdict["first_evidence_time"])
                if abs(stamp - float(blind[index]["first_evidence_time"])) > 2:
                    continue
                original = by_index[index]
                alternative = (
                    original["question_alt"]
                    if verdict.get("alternative_equivalent") is True
                    else original["question"]
                )
                accepted.append(
                    {
                        **original,
                        **verdict,
                        "question_alt": alternative,
                        "first_evidence_time": stamp,
                        "verified_window_end": end,
                        "prefix_certified_through": start + 6,
                        "previous_answer": original["answer"],
                        "previous_evidence_time": original["first_evidence_time"],
                    }
                )
        checks.append(check_answer)
    dump_new(
        target,
        {
            "version": "full-window-blind-v2",
            "source_record": payload["source_record"],
            "previous_certification": str(path),
            "video_id": payload["video_id"],
            "video_path": payload["video_path"],
            "duration": payload["duration"],
            "certified_qa": accepted,
            "checks": checks,
        },
    )
    return {
        "status": "grounded",
        "video_id": payload["video_id"],
        "qa": len(accepted),
        "groups": len(checks),
    }


def running(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except FileNotFoundError:
        return False


QUALITY_BLIND = """Answer this delayed live-video question using ONLY the chronological
1 FPS frames below. The question is asked during the first seven seconds, but
its answer MUST arrive LATER. The initial seven seconds SHOULD NOT answer it.
Lack of evidence in the initial frames is required, NOT a reason to reject.
Future generic triggers such as a lid opening or a woman entering are allowed.
Examine ALL later frames to answer when the trigger actually occurs.
Return JSON {"valid":boolean,
"first_evidence_time":number|null,"answer":string,"confidence":number,
"reason":string}.
Accept only if the question is meaningful before its future trigger, does not
give away its own answer, and cannot be answered from any initial seven frames.
Reject answers that merely repeat a category already named in the question:
'what microphone graphic is shown?' cannot be answered just 'microphone'.
Generic future events can be named before they happen; do not assume unseen
specific identities. Find the first frame that supplies the complete answer.
Only use pixels and observable actions; no audio, guessed OCR, ingredient names
from white powders, intentions, or inferred purpose. Do not combine later
actions into an answer at an earlier time. Be cautious about movement direction
and verbs requiring motion. Reject uncertain or ambiguous questions. Answer
at most 18 words, without using any later frame to justify an earlier answer.
For a tool used to perform an action, require the action itself to occur;
seeing the unused tool or pouring into it does not prove squeezing with it.
An object's final state alone does not prove the action that caused it.
For on-screen quantities, require the complete value and unit to be visible.
Application identity must follow its own interface; webpage advertisements
or recommended software names do not identify the browser displaying them.
Question:
"""


QUALITY_COMPARE = """Compare a stored answer to an independent visual answer for the
same question. Return JSON {"equivalent":boolean,"stored_adds_unsupported_detail":
boolean,"question_wordings_equivalent":boolean,"reason":string}.
equivalent means the independent answer SUPPORTS every claim in the stored
answer and the stored answer directly answers the question. A LESS specific
stored answer is acceptable: 'a string' is supported by 'a purple string';
'a baking tray' is supported by 'a black baking tray'; 'a winged creature' is
supported by 'a pink winged dragon'. Extra details in the INDEPENDENT answer
do not invalidate a correct simpler stored answer. Ignore grammar.
A more specific ingredient in the STORED answer,
name, color, material, movement, number, action or purpose is NOT equivalent unless
the independent answer explicitly supports it. Compound answers containing an
extra unsupported action in the STORED answer are not equivalent. For example,
independent 'kneads and stretches' supports stored 'kneads' for an action
question; stored 'kneads and stretches' is not supported by independent 'kneads'.
Decide whether question and question_alt ask
the same thing without adding a premise or implying an answer.
Keep reason under 20 words. Return only the complete JSON object.
A truncated quantity or unfinished unit does not directly answer the question.
Record:
"""


QUALITY_PREFIX = """You see ONLY the opening frames of a live-video clip. Answer the
question using ONLY these frames if they already show its complete evidence.
The question can refer to a future generic trigger. If that trigger has not
occurred, do NOT guess the eventual answer. Return JSON {"answerable_now":boolean,
"answer":string|null,"confidence":number,"reason":string}.
confidence measures certainty in the answerable_now decision, not confidence
in an eventual answer. If the trigger is clearly absent, use answerable_now=false,
answer=null, and high confidence (for example 0.95). Use low confidence only
when the frames leave it uncertain whether the question is already answerable.
For 'after X' only answer if X and its requested following event have occurred.
For a tool used in an action, merely seeing an unused tool is not proof of use.
Do not infer future actions or use audio. Be literal about the requested target.
Question:
"""


def check_prefix(item, client, seed_offset=0):
    payload, qa, source = item
    if caption_audio(qa):
        return caption_verdict(payload, qa, source, prefix=True)
    start = qa["verified_window_start"]
    images = frames(payload["video_path"], start, start + 6, 448)
    content = [{"type": "text", "text": QUALITY_PREFIX + qa["question"]}]
    for stamp, encoded in images:
        content.extend(
            [
                {"type": "text", "text": f"Frame time: {stamp}s"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
            ]
        )
    seed = int(payload["video_id"][:8], 16) + qa["candidate_index"] + 1819 + seed_offset
    result, usage = client.call(content, seed, 450)
    passed = result.get("answerable_now") is False and float(result.get("confidence", 0)) >= 0.9
    return {
        "certification_record": str(source),
        "video_id": payload["video_id"],
        "candidate_index": qa["candidate_index"],
        "question": qa["question"],
        "stored_answer": qa["answer"],
        "stored_time": qa["first_evidence_time"],
        "prefix_start": start,
        "prefix_end": start + 6,
        "prefix_result": result,
        "passed": passed,
        "usage": usage,
    }


def check_answer(item, client, seed_offset=0):
    payload, qa, source = item
    if caption_audio(qa):
        return caption_verdict(payload, qa, source)
    start = qa["verified_window_start"]
    end = min(
        payload["duration"] - 0.3,
        max(
            (
                q["first_evidence_time"]
                for q in payload["certified_qa"]
                if q["verified_window_start"] == start
            )
        )
        + 4,
    )
    images = frames(payload["video_path"], start, end, 448)
    content = [{"type": "text", "text": QUALITY_BLIND + qa["question"]}]
    for stamp, encoded in images:
        content.extend(
            [
                {"type": "text", "text": f"Frame time: {stamp}s"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}},
            ]
        )
    seed = int(payload["video_id"][:8], 16) + qa["candidate_index"] + 505 + seed_offset
    result, usage = client.call(content, seed, 650)
    alternative = (
        qa["question"]
        if payload.get("version") == "individual-blind-gated-v3"
        else qa["question_alt"]
    )
    comparison, compare_usage = client.call(
        QUALITY_COMPARE
        + json.dumps(
            {
                "question": qa["question"],
                "question_alt": alternative,
                "stored_answer": qa["answer"],
                "independent_visual_answer": result.get("answer"),
            }
        ),
        seed + 1,
        400,
    )
    proposed = qa["first_evidence_time"]
    independent_time = result.get("first_evidence_time")
    delta = independent_time - proposed if isinstance(independent_time, (float, int)) else None
    passed = (
        result.get("valid") is True
        and float(result.get("confidence", 0)) >= 0.9
        and (comparison.get("equivalent") is True)
        and (comparison.get("stored_adds_unsupported_detail") is False)
        and (comparison.get("question_wordings_equivalent") is True)
        and (delta is not None)
        and (abs(delta) <= 2)
    )
    return {
        "certification_record": str(source),
        "video_id": payload["video_id"],
        "candidate_index": qa["candidate_index"],
        "question": qa["question"],
        "question_alt": qa["question_alt"],
        "stored_answer": qa["answer"],
        "stored_time": proposed,
        "window_start": start,
        "window_end": end,
        "blind_result": result,
        "comparison": comparison,
        "time_difference": delta,
        "passed": passed,
        "usage": usage,
        "comparison_usage": compare_usage,
    }


def audit_quality(args):
    items = []
    excluded = set()
    delivered = None
    if args.provenance:
        delivered = set()
        with args.provenance.open() as journal:
            for line in journal:
                record = json.loads(line)
                delivered.update(
                    ((record["video_id"], pair["candidate_index"]) for pair in record["qa_pairs"])
                )
    for path in (args.source / "qa_exclusions").glob("*.json"):
        for record in json.loads(path.read_text())["excluded"]:
            excluded.add((record["video_id"], record["candidate_index"]))
    for path in sorted((args.source / "certifications").glob("*/*.json")):
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        for qa in payload["certified_qa"]:
            identity = (payload["video_id"], qa["candidate_index"])
            if identity not in excluded and (delivered is None or identity in delivered):
                items.append((payload, qa, path))
    random.Random(args.sample_seed).shuffle(items)
    items = items[: args.limit]
    client = Client(args.urls)
    results = []
    stats = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        operation = check_prefix if args.prefix_only else check_answer
        for future in as_completed(
            [pool.submit(operation, item, client, args.seed_offset) for item in items]
        ):
            try:
                result = future.result()
            except Exception as error:
                result = {"error": str(error)[:800], "passed": False}
                stats["errors"] += 1
            results.append(result)
            stats["samples"] += 1
            stats["passed"] += result["passed"]
            stats["failed"] += not result["passed"]
            print(json.dumps({**stats}), flush=True)
    dump_new(
        args.output,
        {
            "seed": args.sample_seed,
            "seed_offset": args.seed_offset,
            "timestamp": time.time(),
            "provenance": str(args.provenance) if args.provenance else None,
            "method": "opening-only answerability"
            if args.prefix_only
            else "full-window blind visual answer then semantic comparison",
            "stats": dict(stats),
            "results": results,
        },
    )


LEAKAGE = """Audit a pending question set for a delayed live-video observer.
The observer sees ALL questions before any answer. Return JSON {"rejected":
[integer],"reasons":[{"index":integer,"reason":string}]}.
Reject a question if EITHER wording already reveals its answer or ANOTHER
question/alternative reveals its answer. Example: 'Which tool flattens the
dough into a rectangle?' leaks the answer to 'What shape does the dough become?'.
Reject question/alternative pairs asking different targets, different triggers,
adding unseen specific names/colors/counts, or giving away the desired answer.
Reject inferred purpose/intent, ambiguous source-versus-destination containers,
unspecific 'next action' with no clear anchor, and generic final state questions.
Generic future triggers like opening a box are permitted before they happen.
Do not reject merely because the answer comes later. Reasons <=12 words.
Question set:
"""


BATCH_QUALITY_BLIND = (
    QUALITY_BLIND.replace(
        'Return JSON {"valid":boolean,',
        'Return JSON {"verified":[{"index":integer,"valid":boolean,',
    )
    .replace(
        '"reason":string}.',
        '"reason":string}]}. Return exactly one verdict per question index.',
    )
    .replace("Question:\n", "Questions:\n")
)

BATCH_QUALITY_COMPARE = (
    QUALITY_COMPARE.replace(
        'Return JSON {"equivalent":boolean,',
        'Return JSON {"comparisons":[{"index":integer,"equivalent":boolean,',
    )
    .replace(
        'boolean,"question_wordings_equivalent":boolean,"reason":string}.',
        'boolean,"question_wordings_equivalent":boolean,"reason":string}]}. '
        "Return exactly one comparison per record index.",
    )
    .replace("Record:\n", "Records:\n")
)


def check_answer_group(payload, group, source, client):
    visual = [q for q in group if not caption_audio(q)]
    results = [caption_verdict(payload, q, source) for q in group if caption_audio(q)]
    if not visual:
        return results, {}
    start = visual[0]["verified_window_start"]
    end = min(payload["duration"] - 0.3, max(q["first_evidence_time"] for q in group) + 4)
    images = frames(payload["video_path"], start, end, 448)
    seed = int(payload["video_id"][:8], 16) + int(start) + 1505
    questions = [{"index": q["candidate_index"], "question": q["question"]} for q in visual]
    verdict, usage = client.call(
        frame_content(BATCH_QUALITY_BLIND, questions, images), seed, max(1000, len(visual) * 250)
    )
    expected = {q["candidate_index"] for q in visual}
    returned = verdict.get("verified", [])
    if len(returned) != len(expected) or {v.get("index") for v in returned} != expected:
        raise ValueError("incomplete batch blind answer verdict")
    blind = {v["index"]: v for v in returned}
    records = [
        {
            "index": q["candidate_index"],
            "question": q["question"],
            "question_alt": q["question"],
            "stored_answer": q["answer"],
            "independent_visual_answer": blind[q["candidate_index"]].get("answer"),
        }
        for q in visual
    ]
    comparison, comparison_usage = client.call(
        BATCH_QUALITY_COMPARE + json.dumps(records, ensure_ascii=False),
        seed + 1,
        max(800, len(visual) * 180),
    )
    returned = comparison.get("comparisons", [])
    if len(returned) != len(expected) or {v.get("index") for v in returned} != expected:
        raise ValueError("incomplete batch answer comparison")
    compared = {v["index"]: v for v in returned}
    allowed_times = {t for t, _ in images}
    for qa in visual:
        index = qa["candidate_index"]
        result, equivalent = blind[index], compared[index]
        stamp = result.get("first_evidence_time")
        delta = stamp - qa["first_evidence_time"] if isinstance(stamp, (int, float)) else None
        passed = (
            result.get("valid") is True
            and float(result.get("confidence", 0)) >= 0.9
            and equivalent.get("equivalent") is True
            and equivalent.get("stored_adds_unsupported_detail") is False
            and equivalent.get("question_wordings_equivalent") is True
            and stamp in allowed_times
            and delta is not None
            and abs(delta) <= 2
        )
        results.append(
            {
                "certification_record": str(source),
                "video_id": payload["video_id"],
                "candidate_index": index,
                "question": qa["question"],
                "stored_answer": qa["answer"],
                "stored_time": qa["first_evidence_time"],
                "window_start": start,
                "window_end": end,
                "blind_result": result,
                "comparison": equivalent,
                "time_difference": delta,
                "passed": passed,
                "method": "batch_full_window_blind_answer",
            }
        )
    return results, {
        "questions": questions,
        "frame_times": sorted(allowed_times),
        "blind_result": verdict,
        "comparison_result": comparison,
        "usage": usage,
        "comparison_usage": comparison_usage,
    }


def gate_answers(path, output, client, batched=False):
    payload = json.loads(path.read_text())
    target = output / "certifications" / payload["video_id"][:2] / (payload["video_id"] + ".json")
    if target.exists():
        return {"status": "resumed"}
    groups = {}
    for qa in payload["certified_qa"]:
        groups.setdefault(qa["verified_window_start"], []).append(qa)
    accepted = []
    checks = []
    for start, group in groups.items():
        results = []
        candidates = []
        batch_check = None
        if batched:
            results, batch_check = check_answer_group(payload, group, path, client)
            passed = {r["candidate_index"] for r in results if r["passed"]}
            candidates = [q for q in group if q["candidate_index"] in passed]
        else:
            for qa in group:
                result = check_answer((payload, qa, path), client)
                results.append(result)
                if result["passed"]:
                    candidates.append(qa)
        group_check = {"window_start": start, "individual_checks": results}
        if batched:
            group_check["batch_check"] = batch_check
            if candidates:
                accepted.extend(candidates)
        elif candidates:
            records = [
                {
                    "index": q["candidate_index"],
                    "question": q["question"],
                    "question_alt": q["question_alt"],
                    "answer": q["answer"],
                }
                for q in candidates
            ]
            seed = int(payload["video_id"][:8], 16) + int(start) + 1201
            result, usage = client.call(
                LEAKAGE + json.dumps(records, ensure_ascii=False), seed, 650
            )
            rejected = {int(i) for i in result.get("rejected", [])}
            kept = [q for q in candidates if q["candidate_index"] not in rejected]
            group_check.update({"leakage_check": result, "leakage_usage": usage})
            if kept:
                accepted.extend(kept)
        checks.append(group_check)
    dump_new(
        target,
        {
            "version": "batch-blind-gated-v1" if batched else "individual-blind-gated-v3",
            "source_record": payload["source_record"],
            "grounding_record": str(path),
            "video_id": payload["video_id"],
            "video_path": payload["video_path"],
            "duration": payload["duration"],
            "certified_qa": accepted,
            "checks": checks,
        },
    )
    return {"status": "gated", "video_id": payload["video_id"], "qa": len(accepted)}


QUESTION_SET_PROMPT = """These are ALL the actual questions shown to a live-video observer.
No reference answers are provided. Audit cross-question answer leakage ONLY.
A generic future trigger is allowed. Asking 'what color' does NOT reveal a color;
asking 'how many' does NOT reveal a count; 'which tool' does NOT name that tool.
Reject ONLY when a specific literal phrase in one question directly supplies
the requested answer to itself or another question. Example: 'Which tool rolls
the dough into a rectangle?' leaks 'rectangle' to 'What shape does it become?'.
Naming a person or temporal trigger does not reveal the answer to an unrelated
target. A question about the lid can coexist with a question about what is inside.
Do not infer unknown answers or reject based on imagined reference answers.
Return JSON {"rejected":[{"index":integer,"leaking_question_index":integer,
"quote":string,"reason":string}]} or {"rejected":[]}.
quote MUST be an EXACT substring copied from the leaking question, identifying
the specific answer disclosed. A generic category or interrogative is not a leak.
Only the target question is rejected. Reasons maximum 16 words.
Reject self-answering targets: 'when the green bottle appears, what color is
it?', 'when the pizza cutter is used, which tool cuts?', and 'when she starts
massaging the foot, what action is she performing?' already supply the answer.
Actual question set:
"""


def gate_question_set(path, output, client):
    prior = json.loads(path.read_text())
    target = output / "certifications" / prior["video_id"][:2] / (prior["video_id"] + ".json")
    if target.exists():
        return {"status": "resumed"}
    grounded = load_record(prior["grounding_record"])
    by_index = {q["candidate_index"]: q for q in grounded["certified_qa"]}
    accepted = []
    checks = []
    for group in prior["checks"]:
        candidates = [
            by_index[r["candidate_index"]]
            for r in group["individual_checks"]
            if r["passed"] and r["candidate_index"] in by_index
        ]
        if not candidates:
            continue
        records = [{"index": q["candidate_index"], "question": q["question"]} for q in candidates]
        start = group["window_start"]
        seed = int(prior["video_id"][:8], 16) + int(start) + 1407
        verdict, usage = client.call(
            QUESTION_SET_PROMPT + json.dumps(records, ensure_ascii=False), seed, 800
        )
        questions = {r["index"]: r["question"] for r in records}
        rejected = set()
        for result in verdict.get("rejected", []):
            if not isinstance(result, dict):
                continue
            index = result.get("index")
            other = result.get("leaking_question_index")
            quote = result.get("quote", "")
            if (
                index in questions
                and other in questions
                and isinstance(quote, str)
                and (len(quote) >= 3)
            ):
                if quote.lower() in questions[other].lower():
                    rejected.add(index)
        kept = [q for q in candidates if q["candidate_index"] not in rejected]
        if kept:
            accepted.extend(({**q, "question_alt": q["question"]} for q in kept))
        checks.append(
            {
                "window_start": start,
                "questions": records,
                "question_only_verdict": verdict,
                "rejected_indices": sorted(rejected),
                "usage": usage,
                "individual_verdict_source": str(path),
            }
        )
    dump_new(
        target,
        {
            "version": "question-only-gated-v4",
            "source_record": prior["source_record"],
            "grounding_record": prior["grounding_record"],
            "individual_verdict_record": str(path),
            "video_id": prior["video_id"],
            "video_path": prior["video_path"],
            "duration": prior["duration"],
            "certified_qa": accepted,
            "checks": checks,
        },
    )
    return {"status": "recovered", "video_id": prior["video_id"], "qa": len(accepted)}


def gate_opening(path, output, client, batched=False):
    payload = json.loads(path.read_text())
    target = output / "certifications" / payload["video_id"][:2] / (payload["video_id"] + ".json")
    if target.exists():
        return {"status": "resumed"}
    accepted = []
    checks = []
    joint_checks = []
    if batched:
        groups = {}
        for qa in payload["certified_qa"]:
            groups.setdefault(qa["verified_window_start"], []).append(qa)
        for start, group in groups.items():
            visual = [q for q in group if not caption_audio(q)]
            questions = [{"index": q["candidate_index"], "question": q["question"]} for q in visual]
            if visual:
                verdict, usage = client.call(
                    frame_content(
                        JOINT_PREFIX_PROMPT,
                        questions,
                        frames(payload["video_path"], start, start + 6, 448),
                    ),
                    int(payload["video_id"][:8], 16) + int(start) + 8121,
                    max(800, len(visual) * 200),
                )
            else:
                verdict, usage = {"verified": []}, {}
            returned = verdict.get("verified", [])
            if len(returned) != len(visual) or {r.get("index") for r in returned} != {
                q["candidate_index"] for q in visual
            }:
                raise ValueError("incomplete batch opening verdict")
            by_index = {r["index"]: r for r in returned}
            for qa in group:
                if caption_audio(qa):
                    result = caption_verdict(payload, qa, path, prefix=True)
                else:
                    prefix = by_index[qa["candidate_index"]]
                    result = {
                        "candidate_index": qa["candidate_index"],
                        "prefix_result": prefix,
                        "passed": prefix.get("answerable_now") is False
                        and float(prefix.get("confidence", 0)) >= 0.9,
                        "method": "joint_opening_blind_answerability",
                    }
                checks.append(result)
                if result["passed"]:
                    accepted.append(qa)
            joint_checks.append(
                {"window_start": start, "questions": questions, "result": verdict, "usage": usage}
            )
    else:
        for qa in payload["certified_qa"]:
            result = check_prefix((payload, qa, path), client)
            checks.append(result)
            if result["passed"]:
                accepted.append(qa)
    answer_method = load_record(payload["individual_verdict_record"])["version"]
    dump_new(
        target,
        {
            "version": "opening-blind-gated-v5",
            "verification_method": (
                "batch_answers_and_joint_opening"
                if batched and answer_method == "batch-blind-gated-v1"
                else "individual_answers_and_joint_opening"
                if batched
                else "individual"
            ),
            "source_record": payload["source_record"],
            "question_set_record": str(path),
            "grounding_record": payload["grounding_record"],
            "individual_verdict_record": payload["individual_verdict_record"],
            "video_id": payload["video_id"],
            "video_path": payload["video_path"],
            "duration": payload["duration"],
            "certified_qa": accepted,
            "checks": checks,
            **({"joint_checks": joint_checks} if batched else {}),
        },
    )
    return {"status": "prefix_gated", "video_id": payload["video_id"], "qa": len(accepted)}


JOINT_PREFIX_PROMPT = """You observe ONLY these seven opening frames of a live video.
All listed questions are pending now. No future frames or expected answers
are given. For each question, is its COMPLETE answer ALREADY available from
these frames OR another question? Do not guess eventual answers. Generic future
triggers are allowed. An unused tool is not proof of its use. A named exact
shape/color/tool may answer another question, but generic categories do not.
If a different occurrence already matches a vague question, mark answerable.
Do not treat absence of a requested future action as an answer such as 'zero'.
If the target is uncertain, mark answerable_now=false and explain uncertainty.
Return JSON {"verified":[{"index":integer,"answerable_now":boolean,
"answer":string|null,"confidence":number,"reason":string}]}.
confidence measures certainty in answerable_now, not knowledge of a future answer.
A clearly absent trigger means answerable_now=false with high confidence;
uncertainty about whether current evidence is sufficient means low confidence.
Reasons maximum 12 words. Actual question set:
"""


def audit_joint(path, source, client):
    payload = json.loads(path.read_text())
    target = (
        source / "joint_prefix_checks" / payload["video_id"][:2] / (payload["video_id"] + ".json")
    )
    if target.exists():
        return {"status": "resumed"}
    if "joint_checks" in payload:
        checks = []
        for check in payload["joint_checks"]:
            group = [
                q
                for q in payload["certified_qa"]
                if q["verified_window_start"] == check["window_start"]
            ]
            if not group:
                continue
            indices = {q["candidate_index"] for q in group}
            verdicts = [r for r in check["result"]["verified"] if r["index"] in indices]
            verdicts.extend(
                {
                    "index": q["candidate_index"],
                    "answerable_now": None,
                    "audio_verified": False,
                    "method": "retain_source_audio_annotation",
                }
                for q in group
                if caption_audio(q)
            )
            checks.append(
                {
                    "window_start": check["window_start"],
                    "questions": [
                        {"index": q["candidate_index"], "question": q["question"]} for q in group
                    ],
                    "result": {"verified": verdicts},
                    "reused_opening_check": True,
                }
            )
        dump_new(
            target,
            {
                "certification_record": str(path),
                "video_id": payload["video_id"],
                "checks": checks,
                "excluded": [],
                "method": "reuse_joint_opening_verdict",
            },
        )
        return {"status": "joint_reused", "video_id": payload["video_id"], "groups": len(checks)}
    groups = {}
    for qa in payload["certified_qa"]:
        groups.setdefault(qa["verified_window_start"], []).append(qa)
    checks, excluded = ([], [])
    for start, group in groups.items():
        if not group:
            continue
        questions = [{"index": q["candidate_index"], "question": q["question"]} for q in group]
        audio_indices = {q["candidate_index"] for q in group if caption_audio(q)}
        visual_questions = [q for q in questions if q["index"] not in audio_indices]
        content = [
            {
                "type": "text",
                "text": JOINT_PREFIX_PROMPT + json.dumps(visual_questions, ensure_ascii=False),
            }
        ]
        for stamp, encoded in frames(payload["video_path"], start, start + 6, 448):
            content.extend(
                [
                    {"type": "text", "text": f"Frame time: {stamp}s"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/jpeg;base64," + encoded},
                    },
                ]
            )
        seed = int(payload["video_id"][:8], 16) + int(start) + 8121
        verdict, usage = (
            client.call(content, seed, 1800) if visual_questions else ({"verified": []}, {})
        )
        verdict.setdefault("verified", []).extend(
            {
                "index": index,
                "answerable_now": None,
                "audio_verified": False,
                "method": "retain_source_audio_annotation",
            }
            for index in sorted(audio_indices)
        )
        indices = {q["index"] for q in questions}
        returned = {r.get("index") for r in verdict.get("verified", [])}
        if returned != indices:
            raise ValueError("incomplete joint prefix verdict")
        for result in verdict.get("verified", []):
            if (
                result.get("index") in indices
                and result.get("answerable_now") is True
                and (float(result.get("confidence", 0)) >= 0.9)
            ):
                excluded.append(
                    {
                        "video_id": payload["video_id"],
                        "candidate_index": result["index"],
                        "reason": "Joint opening-only audit: " + result.get("reason", ""),
                    }
                )
        checks.append(
            {"window_start": start, "questions": questions, "result": verdict, "usage": usage}
        )
    if excluded:
        exclusion_path = source / "qa_exclusions" / ("joint-full-" + payload["video_id"] + ".json")
        if not exclusion_path.exists():
            dump_new(
                exclusion_path,
                {"certification_record": str(path), "audit": str(target), "excluded": excluded},
            )
    dump_new(
        target,
        {
            "certification_record": str(path),
            "video_id": payload["video_id"],
            "checks": checks,
            "excluded": excluded,
        },
    )
    return {
        "status": "joint_audited",
        "video_id": payload["video_id"],
        "groups": len(checks),
        "excluded": len(excluded),
    }


STOP = {
    "a",
    "an",
    "the",
    "it",
    "is",
    "are",
    "he",
    "she",
    "his",
    "her",
    "of",
    "with",
    "in",
    "on",
    "and",
    "to",
    "does",
    "do",
}


TOKEN = re.compile("[a-z]+|\\d+(?:\\.\\d+)?")


DIRECTION = re.compile("\\b(?:which|what) direction\\b", re.I)


UPWARD = re.compile("\\b(?:lift\\w*|rais\\w*)\\b", re.I)


DOWNWARD = re.compile("\\b(?:lower\\w*|drop\\w*)\\b", re.I)


SELF_ANSWER_PROMPT = """Review a delayed-video question and its stored answer.
The stored_answer field is a reference, never part of the question text.
Reject if the question directly supplies the answer for the SAME target, or
the answer merely repeats the generic target and leaves its requested specific
identity unresolved. Examples:
'When the green bottle appears, what color is it?' / 'Green': reject.
'When the pizza cutter is used, which tool cuts?' / 'Pizza cutter': reject.
'What microphone graphic is shown?' / 'Microphone': reject as no new information.
'What type of person appears?' / 'Person': reject as no specific type answered.
'What brown ribbon-like item is shown?' / 'Brown ribbon-like item': reject.
'When she massages the foot, what action is she performing?' / 'Massaging': reject.
'Which direction does he lift it?' / 'Upwards': reject; lift implies upward.
'When she opens the pink packet, what color is the doll hair?' / 'Pink': accept;
the packet and hair are DIFFERENT targets.
'When she moves the stick left, which way does the bird step?' / 'Left': accept;
the stick and bird are DIFFERENT targets.
'Is the box empty or full?' / 'Empty': accept; options do not choose an answer.
Naming a future generic trigger is allowed if its requested property is unknown.
Do not infer the answer from world knowledge or merely matching word overlap.
Return JSON {"reject":boolean,"confidence":number,"quote":string,
"reason":string}. For rejection quote an exact phrase from the QUESTION that
supplies the answer or generic target. Reasons <=20 words. Record:
"""


def self_answer_candidates(source, excluded, video_id=None):
    paths = (
        [source / "certifications" / video_id[:2] / (video_id + ".json")]
        if video_id
        else sorted((source / "certifications").glob("*/*.json"))
    )
    for path in paths:
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        for qa in payload["certified_qa"]:
            identity = (payload["video_id"], qa["candidate_index"])
            if identity in excluded:
                continue
            answer = set(TOKEN.findall(qa["answer"].lower())) - STOP
            question = set(TOKEN.findall(qa["question"].lower()))
            direction_hint = DIRECTION.search(qa["question"]) and (
                UPWARD.search(qa["question"])
                and answer & {"up", "upwards", "upward"}
                or (DOWNWARD.search(qa["question"]) and answer & {"down", "downwards", "downward"})
            )
            if answer and (answer <= question or direction_hint):
                yield {
                    "certification_record": str(path),
                    "video_id": identity[0],
                    "candidate_index": identity[1],
                    "question": qa["question"],
                    "answer": qa["answer"],
                }


def judge_self_answer(item, client):
    record = {"question": item["question"], "stored_answer": item["answer"]}
    seed = int(item["video_id"][:8], 16) + item["candidate_index"] + 23300
    result, usage = client.call(SELF_ANSWER_PROMPT + json.dumps(record), seed, 500)
    quote = result.get("quote", "")
    rejected = (
        result.get("reject") is True
        and float(result.get("confidence", 0)) >= 0.95
        and isinstance(quote, str)
        and (len(quote) >= 3)
        and (quote.lower() in item["question"].lower())
    )
    return {**item, "result": result, "rejected": rejected, "usage": usage}


def audit_self_answer(args):
    excluded = set()
    for path in (args.source / "qa_exclusions").glob("*.json"):
        excluded.update(
            (
                (r["video_id"], r["candidate_index"])
                for r in json.loads(path.read_text())["excluded"]
            )
        )
    items = list(self_answer_candidates(args.source, excluded))
    client = Client(args.urls)
    results, errors = ([], [])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(judge_self_answer, item, client): item for item in items}
        for future in as_completed(pending):
            try:
                results.append(future.result())
            except Exception as error:
                errors.append({**pending[future], "error": str(error)[:800]})
    output = args.source / f"self-answer-audit-{time.time_ns()}.json"
    records = [
        {
            "video_id": r["video_id"],
            "candidate_index": r["candidate_index"],
            "reason": "Self-answer audit: " + r["result"]["reason"],
        }
        for r in results
        if r["rejected"]
    ]
    dump_new(
        output,
        {
            "timestamp": time.time(),
            "candidates": len(items),
            "results": results,
            "errors": errors,
            "excluded_count": len(records),
            "method": "Lexical screening and same-target stored-answer review",
        },
    )
    dump_new(
        args.source / "qa_exclusions" / f"self-answer-{time.time_ns()}.json",
        {"audit": str(output), "excluded": records},
    )
    print(
        json.dumps(
            {
                "audit": str(output),
                "candidates": len(items),
                "excluded": len(records),
                "errors": len(errors),
            }
        ),
        flush=True,
    )
    if errors:
        raise SystemExit(1)


VAGUE_COMPLETION = re.compile(
    "\\bfinal (?:background|scene|state|shot|setting)\\b|when the video ends"
    "|\\b(?:near|towards?|at|by) the end of (?:the |this )?(?:video|clip)\\b"
    "|\\b(?:video|clip) (?:ends|finishes)\\b",
    re.I,
)


INFERRED_MATERIAL = re.compile("\\bwhat material\\b|\\bmade (?:of|from)\\b", re.I)


def qa_content_key(record):
    return (
        record["video_id"],
        tuple(
            sorted(
                (pair["question"], pair["answer"], pair["source_evidence_time"])
                for pair in record["qa_pairs"]
            )
        ),
    )


def interleave_videos(groups):
    heap = [(-len(traces), video_id, iter(traces)) for video_id, traces in groups.items() if traces]
    heapq.heapify(heap)
    previous = None
    while heap:
        remaining, video_id, traces = heapq.heappop(heap)
        yield next(traces)
        if previous is not None:
            heapq.heappush(heap, previous)
        previous = (remaining + 1, video_id, traces) if remaining < -1 else None
    if previous is not None:
        yield from previous[2]


def traces_for_video(payload, limit, single_and_multi=True):
    groups = {}
    for qa in payload["certified_qa"]:
        groups.setdefault(qa["verified_window_start"], []).append(qa)
    output = []
    seen = set()
    used_questions = set()
    for start, group in sorted(groups.items()):
        distinct = []
        for qa in sorted(group, key=lambda qa: (qa["first_evidence_time"], qa["candidate_index"])):
            identity = (qa["question"].casefold().strip(), qa["answer"].casefold().strip())
            if identity in used_questions:
                continue
            used_questions.add(identity)
            distinct.append(qa)
        chunks = [[qa] for qa in distinct] if single_and_multi else []
        spaced = []
        for qa in distinct:
            if spaced and qa["first_evidence_time"] - spaced[-1]["first_evidence_time"] < 2:
                continue
            spaced.append(qa)
        while len(spaced) >= 2:
            count = 3 if len(spaced) == 5 else min(4, len(spaced))
            chunks.append(spaced[:count])
            spaced = spaced[count:]
        for combo in chunks:
            ordered = sorted(
                combo, key=lambda qa: (qa["first_evidence_time"], qa["candidate_index"])
            )
            stamps = [qa["first_evidence_time"] for qa in ordered]
            if any(b - a < 2 for a, b in zip(stamps, stamps[1:])):
                continue
            if stamps[-1] - start > 80 or stamps[0] - start < 4:
                continue
            end = min(payload["duration"], stamps[-1] + 4)
            if end <= stamps[-1] or start + len(ordered) - 1 > min(
                qa["prefix_certified_through"] for qa in ordered
            ):
                continue
            pairs = []
            turns = []
            for index, qa in enumerate(ordered, 1):
                qtime = float(index - 1)
                atime = float(qa["first_evidence_time"] - start)
                turns.extend(
                    [
                        text_message("user", f"Q{index}: {qa['question']}", qtime),
                        text_message("assistant", f"Q{index}: {qa['answer']}", atime),
                    ]
                )
                pairs.append(
                    {
                        "label": f"Q{index}",
                        "question": qa["question"],
                        "question_time": qtime,
                        "source_question_time": start + qtime,
                        "answer": qa["answer"],
                        "answer_time": atime,
                        "source_evidence_time": qa["first_evidence_time"],
                        "candidate_index": qa["candidate_index"],
                        "prefix_certified_through": qa["prefix_certified_through"],
                        "modality": qa.get("modality", "visual"),
                        "evidence_basis": qa.get("evidence_basis", "visual_model"),
                        "audio_verified": qa.get("audio_verified"),
                    }
                )
            record = {
                "video_id": payload["video_id"],
                "video_path": payload["video_path"],
                "video_start": start,
                "video_end": end,
                "qa_pairs": pairs,
                "trace_kind": "single" if len(pairs) == 1 else "multi",
            }
            key = qa_content_key(record)
            if key in seen:
                continue
            seen.add(key)
            digest = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()[:20]
            record["id"] = f"ov2-certified-{payload['video_id']}-{digest}"
            turns.sort(key=lambda turn: turn["time"])
            messages = [
                text_message("system", SYSTEM, None),
                {
                    "role": "user",
                    "time": None,
                    "content": [
                        {
                            "type": "video_url",
                            "text": None,
                            "video_url": {
                                "url": payload["video_path"],
                                "video_start": float(start),
                                "video_end": float(end),
                            },
                        }
                    ],
                },
            ] + turns
            row = {
                "id": record["id"],
                "realtime": True,
                "duration": float(end - start),
                "user_audio": None,
                "messages": json.dumps(messages, ensure_ascii=False),
            }
            output.append((row, record))
            if limit and len(output) >= limit:
                return output
    return output


def export(args):
    args.output.mkdir(parents=True, exist_ok=True)
    name = args.output / f"realtime-certified-{time.time_ns()}.parquet"
    temporary = name.with_suffix(".parquet.inprogress")
    provenance = name.with_suffix(".jsonl.inprogress")
    counts = Counter()
    buffer = []
    unique_qa = set()
    unique_questions = set()
    source_audio_qa = set()
    versions = set()
    models = set()
    verification_methods = Counter()
    filtered_qa = Counter()
    excluded = set()
    for path in (args.source / "qa_exclusions").glob("*.json"):
        for record in json.loads(path.read_text())["excluded"]:
            excluded.add((record["video_id"], record["candidate_index"]))
    allowed = None
    if args.provenance:
        allowed = set()
        with args.provenance.open() as journal:
            for line in journal:
                allowed.add(qa_content_key(json.loads(line)))
    groups = {}
    for path in sorted((args.source / "certifications").glob("*/*.json")):
        if (
            getattr(args, "ready_only", False)
            and not (args.source / "ready" / (path.stem + ".json")).exists()
        ):
            continue
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            counts["pending_records"] += 1
            continue
        if payload.get("version") not in {
            "prefix-boundary-v1",
            "full-window-blind-v2",
            "individual-blind-gated-v3",
            "question-only-gated-v4",
            "opening-blind-gated-v5",
        }:
            raise ValueError("unknown certification version")
        versions.add(payload["version"])
        if args.require_joint:
            audit_path = args.source / "joint_prefix_checks" / path.parent.name / path.name
            audit = payload.get("evidence", {}).get("joint")
            if audit is None:
                if not audit_path.exists():
                    counts["pending_joint_audits"] += 1
                    continue
                audit = load_record(audit_path)
            if audit["certification_record"] != str(path):
                raise ValueError("joint audit belongs to another certification")
            excluded.update(((r["video_id"], r["candidate_index"]) for r in audit["excluded"]))
        kept = []
        for qa in payload["certified_qa"]:
            if (payload["video_id"], qa["candidate_index"]) in excluded:
                filtered_qa["audited"] += 1
            elif VAGUE_COMPLETION.search(qa["question"]):
                filtered_qa["vague_completion"] += 1
            elif INFERRED_MATERIAL.search(qa["question"]):
                filtered_qa["inferred_material"] += 1
            else:
                kept.append(qa)
        payload["certified_qa"] = kept
        traces = traces_for_video(payload, args.traces_per_video)
        if allowed is not None:
            traces = [(row, record) for row, record in traces if qa_content_key(record) in allowed]
        if traces:
            counts["videos"] += 1
            models.add(
                payload.get("model")
                or payload.get("evidence", {}).get("source", {}).get("model")
                or "Qwen3.5-122B-A10B"
            )
            verification_methods[payload.get("verification_method", "individual")] += 1
            for row, record in traces:
                record["certification_record"] = str(path)
                record["source_record"] = payload["source_record"]
            groups[payload["video_id"]] = traces
    with pq.ParquetWriter(temporary, SCHEMA, compression="zstd") as writer, provenance.open(
        "x"
    ) as journal:
        for row, record in interleave_videos(groups):
            journal.write(json.dumps(record, ensure_ascii=False) + "\n")
            buffer.append(row)
            pairs = record["qa_pairs"]
            counts["traces"] += 1
            counts["qa_pairs"] += len(pairs)
            counts[f"{len(pairs)}_questions"] += 1
            counts["out_of_order_answers"] += [
                p["label"] for p in sorted(pairs, key=lambda p: p["answer_time"])
            ] != [p["label"] for p in pairs]
            for pair in pairs:
                if pair.get("evidence_basis") == "source_caption":
                    source_audio_qa.add((record["video_id"], pair["candidate_index"]))
                unique_qa.add((record["video_id"], pair["candidate_index"]))
                unique_questions.add(pair["question"])
            if len(buffer) >= 2048:
                writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
    if allowed is not None and counts["traces"] != len(allowed):
        raise ValueError("export did not preserve every distinct QA content set")
    temporary.rename(name)
    provenance.rename(name.with_suffix(".jsonl"))
    report = {
        **counts,
        "unique_qa": len(unique_qa),
        "unique_visual_qa": len(unique_qa - source_audio_qa),
        "source_caption_audio_qa": len(source_audio_qa),
        "audio_model_used": False,
        "unique_question_wordings": len(unique_questions),
        "model": next(iter(models)) if len(models) == 1 else "mixed",
        "models": sorted(models),
        "schema": str(SCHEMA),
        "timestamp_resolution_seconds": 1,
        "certification_versions": sorted(versions),
        "verification_methods": dict(verification_methods),
        "audited_qa_exclusions": len(excluded),
        "excluded_qa_snapshot": [
            {"video_id": vid, "candidate_index": index} for vid, index in sorted(excluded)
        ],
        "filtered_qa": dict(filtered_qa),
        "requires_joint_opening_check": args.require_joint,
        "quality_checks": [
            "blind visual localization",
            "caption and visual review",
            "seven-second actual question prefix",
            "complete answer boundary certification",
        ],
        "trace_variants_per_combination": 1,
        "content_deduplicated": True,
        "qa_used_once_per_video": False,
        "qa_reuse_policy": TRACE_POLICY,
        "max_uses_per_qa": 2,
        "single_question_traces": counts["1_questions"],
        "multi_question_traces": counts["traces"] - counts["1_questions"],
        "video_order": "interleaved",
        "trace_cap_per_video": args.traces_per_video,
        "source": str(args.source),
        "parquet": str(name),
    }
    if versions & {
        "full-window-blind-v2",
        "individual-blind-gated-v3",
        "question-only-gated-v4",
        "opening-blind-gated-v5",
    }:
        report["quality_checks"] += [
            "independent complete-window relocalization at 1 FPS",
            "visual confirmation of regenerated minimal answers",
            "alternative wording equivalence",
        ]
    if versions & {"individual-blind-gated-v3", "question-only-gated-v4", "opening-blind-gated-v5"}:
        report["quality_checks"] += [
            "blind answer agreement within 2 seconds (method recorded per video)",
            "cross-question answer leakage filter",
        ]
    if "opening-blind-gated-v5" in versions:
        report["quality_checks"] += ["opening-only blind answerability rejection"]
    if args.require_joint:
        report["quality_checks"] += ["complete pending question set and prefix visual check"]
    dump_new(name.with_suffix(".report.json"), report)
    with name.with_suffix(".yaml").open("x") as handle:
        handle.write(
            f"datasets:\n  - path: {name}\n    data_folder: /frankweiliu/kckczhang/data/LLaVA-OneVision-2-Data-Part2\n    data_type: parquet\n"
        )
    print(json.dumps({k: v for k, v in report.items() if k != "excluded_qa_snapshot"}), flush=True)


def validate(args):
    source = pq.ParquetFile(args.parquet)
    assert source.schema_arrow == SCHEMA
    ids, messages, videos, qa = (set(), set(), set(), set())
    count = pairs = 0
    content_keys = set()
    qa_usage = Counter()
    qa_kind_usage = Counter()
    qa_content_usage = Counter()
    source_audio_qa = set()
    previous_video = None
    consecutive_same_video = 0
    certifications = {}
    certification_versions = {}
    exclusions = set()
    delivery = args.parquet.parent.parent
    manifest = json.loads(args.parquet.with_suffix(".report.json").read_text())
    current_exclusions = set()
    for path in (delivery / "qa_exclusions").glob("*.json"):
        for record in json.loads(path.read_text())["excluded"]:
            current_exclusions.add((record["video_id"], record["candidate_index"]))
    exclusions = (
        {(r["video_id"], r["candidate_index"]) for r in manifest["excluded_qa_snapshot"]}
        if "excluded_qa_snapshot" in manifest
        else current_exclusions
    )
    with args.parquet.with_suffix(".jsonl").open() as journal:
        for batch in source.iter_batches(batch_size=1024):
            for row in batch.to_pylist():
                record = json.loads(next(journal))
                key = qa_content_key(record)
                if manifest.get("content_deduplicated"):
                    assert key not in content_keys, "duplicate QA content variant"
                content_keys.add(key)
                consecutive_same_video += previous_video == record["video_id"]
                previous_video = record["video_id"]
                if manifest.get("video_order") == "interleaved":
                    assert consecutive_same_video == 0, "consecutive samples from the same video"
                certification_path = record["certification_record"]
                if certification_path not in certifications:
                    payload = load_record(certification_path)
                    certified = {q["candidate_index"]: q for q in payload["certified_qa"]}
                    if payload["version"] == "opening-blind-gated-v5":
                        verdicts = {r["candidate_index"]: r for r in payload["checks"]}
                        for index in certified:
                            verdict = verdicts[index]
                            if caption_audio(certified[index]):
                                assert (
                                    verdict["audio_verified"] is False
                                    and verdict["method"] == "retain_source_audio_annotation"
                                )
                                continue
                            assert (
                                verdict["passed"]
                                and verdict["prefix_result"]["answerable_now"] is False
                            )
                            assert verdict["prefix_result"]["confidence"] >= 0.9
                        individual = load_record(payload["individual_verdict_record"])
                        blind = {
                            r["candidate_index"]: r
                            for c in individual["checks"]
                            for r in c["individual_checks"]
                        }
                        for index in certified:
                            assert blind[index]["passed"]
                            if caption_audio(certified[index]):
                                assert blind[index]["audio_verified"] is False
                        if individual["version"] == "batch-blind-gated-v1":
                            for check in individual["checks"]:
                                batch = check["batch_check"]
                                if not batch:
                                    continue
                                raw_blind = {
                                    r["index"]: r for r in batch["blind_result"]["verified"]
                                }
                                raw_compare = {
                                    r["index"]: r for r in batch["comparison_result"]["comparisons"]
                                }
                                for result in check["individual_checks"]:
                                    index = result["candidate_index"]
                                    if index not in certified or caption_audio(certified[index]):
                                        continue
                                    assert result["blind_result"] == raw_blind[index]
                                    assert result["comparison"] == raw_compare[index]
                                    assert raw_blind[index]["valid"] is True
                                    assert raw_blind[index]["confidence"] >= 0.9
                                    assert raw_compare[index]["equivalent"] is True
                                    assert (
                                        raw_compare[index]["stored_adds_unsupported_detail"]
                                        is False
                                    )
                                    assert (
                                        raw_compare[index]["question_wordings_equivalent"] is True
                                    )
                                    stamp = raw_blind[index]["first_evidence_time"]
                                    assert stamp in batch["frame_times"]
                                    assert abs(stamp - certified[index]["first_evidence_time"]) <= 2
                        if "joint_checks" in payload:
                            opening = {
                                r["index"]: r
                                for c in payload["joint_checks"]
                                for r in c["result"]["verified"]
                            }
                            for index in certified:
                                if not caption_audio(certified[index]):
                                    assert verdicts[index]["prefix_result"] == opening[index]
                        if manifest.get("requires_joint_opening_check"):
                            target = (
                                delivery
                                / "joint_prefix_checks"
                                / payload["video_id"][:2]
                                / (payload["video_id"] + ".json")
                            )
                            joint = payload.get("evidence", {}).get("joint") or load_record(target)
                            assert joint["certification_record"] == certification_path
                            covered = {q["index"] for c in joint["checks"] for q in c["questions"]}
                            verdicts = {
                                v["index"]
                                for c in joint["checks"]
                                for v in c["result"].get("verified", [])
                            }
                            assert set(certified) <= covered <= verdicts
                            assert all(
                                (
                                    (r["video_id"], r["candidate_index"]) in exclusions
                                    for r in joint["excluded"]
                                )
                            )
                    certifications[certification_path] = certified
                    certification_versions[certification_path] = payload["version"]
                assert row["id"] == record["id"] and row["id"] not in ids
                ids.add(row["id"])
                digest = hashlib.sha256(row["messages"].encode()).hexdigest()
                assert digest not in messages
                messages.add(digest)
                content = json.loads(row["messages"])
                video = content[1]["content"][0]["video_url"]
                assert Path(video["url"]).is_file()
                start, end = (video["video_start"], video["video_end"])
                assert abs(end - start - row["duration"]) < 1e-08
                assert row["realtime"] is True
                turns = content[2:]
                assert [t["time"] for t in turns] == sorted((t["time"] for t in turns))
                questions = [t for t in turns if t["role"] == "user"]
                answers = [t for t in turns if t["role"] == "assistant"]
                assert len(questions) == len(answers) == len(record["qa_pairs"]) >= 1
                kind = "single" if len(record["qa_pairs"]) == 1 else "multi"
                assert record.get("trace_kind", kind) == kind
                assert max((t["time"] for t in questions)) < min((t["time"] for t in answers))
                assert all((0 <= t["time"] < row["duration"] for t in turns))
                for pair in record["qa_pairs"]:
                    identity = (record["video_id"], pair["candidate_index"])
                    assert identity not in exclusions
                    if manifest.get("qa_used_once_per_video"):
                        assert identity not in qa, "QA reused across traces from one video"
                    qa_usage[identity] += 1
                    qa_kind_usage[(identity, kind)] += 1
                    semantic_identity = (
                        record["video_id"],
                        pair["question"].strip().casefold(),
                        pair["answer"].strip().casefold(),
                        kind,
                    )
                    qa_content_usage[semantic_identity] += 1
                    if manifest.get("qa_reuse_policy") == TRACE_POLICY:
                        assert qa_usage[identity] <= 2, "QA appears more than twice"
                        assert qa_kind_usage[(identity, kind)] == 1, "QA reused in same trace kind"
                        assert (
                            qa_content_usage[semantic_identity] == 1
                        ), "QA content reused in same trace kind"
                    qa.add(identity)
                    certified = certifications[certification_path][pair["candidate_index"]]
                    if caption_audio(certified):
                        source_audio_qa.add(identity)
                        assert certified["audio_verified"] is False
                        assert certified["source_quote"] in certified["source_caption"]
                        assert certified["first_evidence_time"] == math.ceil(
                            certified["source_segment_end"]
                        )
                    if certification_versions[certification_path] == "opening-blind-gated-v5":
                        assert start == certified["verified_window_start"]
                    assert pair["answer"] == certified["answer"]
                    assert pair["question"] in (certified["question"], certified["question_alt"])
                    assert pair["source_evidence_time"] == certified["first_evidence_time"]
                    assert start + pair["question_time"] <= pair["prefix_certified_through"]
                    assert abs(start + pair["answer_time"] - pair["source_evidence_time"]) < 1e-08
                    label = pair["label"]
                    assert (
                        sum(
                            (
                                t["content"][0]["text"] == label + ": " + pair["question"]
                                for t in questions
                            )
                        )
                        == 1
                    )
                    assert (
                        sum(
                            (
                                t["content"][0]["text"] == label + ": " + pair["answer"]
                                for t in answers
                            )
                        )
                        == 1
                    )
                    pairs += 1
                videos.add(record["video_id"])
                count += 1
        assert not journal.readline()
    superseded_qa = qa & current_exclusions - exclusions
    report = {
        "parquet": str(args.parquet),
        "rows": count,
        "qa_pairs": pairs,
        "videos": len(videos),
        "unique_qa": len(qa),
        "qa_reuse_policy": manifest.get("qa_reuse_policy", "once_per_video"),
        "maximum_uses_per_qa": max(qa_usage.values(), default=0),
        "same_kind_qa_reuse": sum(n - 1 for n in qa_kind_usage.values()),
        "unique_visual_qa": len(qa - source_audio_qa),
        "source_caption_audio_qa": len(source_audio_qa),
        "schema_match": True,
        "unique_ids_and_messages": True,
        "distinct_qa_content_sets": len(content_keys),
        "duplicate_qa_content_variants": count - len(content_keys),
        "consecutive_same_video_rows": consecutive_same_video,
        "all_questions_before_answers": True,
        "crop_timing_and_provenance": True,
        "exclusions_applied": len(exclusions),
        "certification_records_checked": len(certifications),
        "joint_opening_checks_verified": bool(manifest.get("requires_joint_opening_check")),
        "minimum_trace_target_met": count >= 80000,
        "newly_excluded_qa": [
            {"video_id": vid, "candidate_index": index} for vid, index in sorted(superseded_qa)
        ],
        "status": "superseded" if superseded_qa else "passed",
    }
    dump_new(args.output, report)
    print(json.dumps(report))


def load_record(locator):
    path, separator, key = str(locator).partition("#")
    payload = json.loads(Path(path).read_text())
    return payload["evidence"][key] if separator else payload


def verify_stage(args):
    operations = {
        "certify": certify,
        "ground": ground,
        "answers": gate_answers,
        "questions": gate_question_set,
        "opening": gate_opening,
        "joint": audit_joint,
    }
    output = args.source if args.stage == "joint" else args.output
    if output is None:
        raise ValueError("--output is required for this stage")
    output.mkdir(parents=True, exist_ok=True)
    client = Client(args.urls)
    processed = set()
    errors = {}
    submitted = 0
    pattern = "videos/*/*.json" if args.stage == "certify" else "certifications/*/*.json"
    with (output / f"{args.stage}-{time.time_ns()}.jsonl").open("x", buffering=1) as journal:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            while True:
                pending = {}

                def drain():
                    completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in completed:
                        path = pending.pop(future)
                        try:
                            result = future.result()
                            errors.pop(path, None)
                        except Exception as error:
                            result = {
                                "status": "error",
                                "source": str(path),
                                "error": str(error)[:800],
                            }
                            errors[path] = result
                            processed.discard(path)
                        journal.write(json.dumps(result) + "\n")
                        print(json.dumps(result), flush=True)

                for path in sorted(args.source.glob(pattern)):
                    if path in processed:
                        continue
                    if args.limit and submitted >= args.limit:
                        break
                    if args.stage == "certify":
                        try:
                            payload = json.loads(path.read_text())
                        except json.JSONDecodeError:
                            continue
                        if payload.get("pipeline_version") != PIPELINE_VERSION or not payload.get(
                            "traces"
                        ):
                            processed.add(path)
                            continue
                    processed.add(path)
                    submitted += 1
                    pending[pool.submit(operations[args.stage], path, output, client)] = path
                    if len(pending) >= args.workers * 2:
                        drain()
                while pending:
                    drain()
                if (args.limit and submitted >= args.limit) or not any(
                    running(pid) for pid in args.watch_pids
                ):
                    break
                time.sleep(args.interval)
    if errors:
        raise RuntimeError(f"{len(errors)} video(s) failed; see {output}")


def pack_scale_video(video_id, work, final):
    stage_names = {
        "raw": "source",
        "boundary": "boundary",
        "grounding": "grounding",
        "answers": "individual",
        "questions": "questions",
        "opening": "opening",
    }
    records = {}
    locators = {}
    target = final / "certifications" / video_id[:2] / (video_id + ".json")
    for stage, name in stage_names.items():
        folder = "videos" if stage == "raw" else "certifications"
        path = work / stage / folder / video_id[:2] / (video_id + ".json")
        payload = json.loads(path.read_text())
        payload.pop("traces", None)
        records[name] = payload
        locators[str(path)] = str(target) if name == "opening" else str(target) + "#" + name
    joint = work / "opening" / "joint_prefix_checks" / video_id[:2] / (video_id + ".json")
    records["joint"] = json.loads(joint.read_text())
    locators[str(joint)] = str(target) + "#joint"

    def rewrite(value):
        if isinstance(value, dict):
            return {key: rewrite(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        return locators.get(value, value) if isinstance(value, str) else value

    payload = rewrite(records.pop("opening"))
    payload["evidence"] = {key: rewrite(value) for key, value in records.items()}
    if not target.exists():
        dump_new(target, payload)
    excluded = records["joint"]["excluded"]
    if excluded and not (final / "qa_exclusions" / (video_id + ".json")).exists():
        dump_new(final / "qa_exclusions" / (video_id + ".json"), {"excluded": excluded})
    return target


def process_scale_video(record, index, args, client):
    import argparse
    import copy

    work = args.output / "work"
    final = args.output / "final"
    video_id = hashlib.sha1(record["images_source"][0].encode()).hexdigest()[:16]
    target = final / "certifications" / video_id[:2] / (video_id + ".json")
    if (final / "ready" / (video_id + ".json")).exists():
        return json.loads((final / "ready" / (video_id + ".json")).read_text())
    generated_args = argparse.Namespace(
        annotations=args.annotations,
        video_root=args.video_root,
        output=work / "raw",
        confidence=0.9,
        frame_side=320,
        traces_per_video=0,
    )
    payload, resumed = process(record, index, generated_args, client)
    if payload["status"] == "missing_video":
        return {"video_id": video_id, "source_index": index, "status": "missing_video"}
    if not payload.get("traces"):
        rejected = final / "rejected" / video_id[:2] / (video_id + ".json")
        if not rejected.exists():
            dump_new(
                rejected,
                {
                    "video_id": video_id,
                    "source_index": index,
                    "status": payload["status"],
                    "candidate_qa": len(payload.get("candidates", [])),
                    "retained_qa": len(payload.get("verified_qa", [])),
                },
            )
        return {"video_id": video_id, "source_index": index, "status": payload["status"]}
    source = work / "raw" / "videos" / video_id[:2] / (video_id + ".json")
    for stage, operation in [
        ("boundary", certify),
        ("grounding", ground),
        ("answers", gate_answers),
        ("questions", gate_question_set),
        ("opening", gate_opening),
    ]:
        if stage in {"answers", "opening"}:
            operation(source, work / stage, client, batched=getattr(args, "batch_answers", False))
        else:
            operation(source, work / stage, client)
        source = work / stage / "certifications" / video_id[:2] / (video_id + ".json")
    audit_joint(source, work / "opening", client)
    target = pack_scale_video(video_id, work, final)
    certified = load_record(target)
    excluded = {row["candidate_index"] for row in certified["evidence"]["joint"]["excluded"]}
    excluded_self = []
    for item in self_answer_candidates(
        final, excluded={(video_id, index) for index in excluded}, video_id=video_id
    ):
        verdict = judge_self_answer(item, client)
        if verdict["rejected"]:
            excluded_self.append(
                {
                    "video_id": video_id,
                    "candidate_index": item["candidate_index"],
                    "reason": "Self-answer audit: " + verdict["result"]["reason"],
                }
            )
    if excluded_self:
        if not (final / "qa_exclusions" / (video_id + "-self.json")).exists():
            dump_new(
                final / "qa_exclusions" / (video_id + "-self.json"), {"excluded": excluded_self}
            )
        excluded.update(row["candidate_index"] for row in excluded_self)
    audit_pending_answers(final, client, video_id)
    excluded.update(
        r["candidate_index"]
        for p in (final / "qa_exclusions").glob("*.json")
        for r in json.loads(p.read_text())["excluded"]
        if r["video_id"] == video_id
    )
    kept = copy.deepcopy(certified)
    kept["certified_qa"] = [
        qa
        for qa in kept["certified_qa"]
        if qa["candidate_index"] not in excluded
        and not VAGUE_COMPLETION.search(qa["question"])
        and not INFERRED_MATERIAL.search(qa["question"])
    ]
    traces = traces_for_video(kept, 0)
    used = {pair["candidate_index"] for _, trace in traces for pair in trace["qa_pairs"]}
    result = {
        "video_id": video_id,
        "source_index": index,
        "status": "completed",
        "traces": len(traces),
        "unique_qa": len(used),
        "source_audio_qa": sum(
            caption_audio(qa) for qa in kept["certified_qa"] if qa["candidate_index"] in used
        ),
    }

    dump_new(final / "ready" / (video_id + ".json"), result)
    return result


PENDING_ANSWER_PROMPT = """All questions are shown before any answer or visual evidence.
Review target_question, reference_answer, and other_question. Reject if the
other question explicitly names the answer about the SAME target. Presuppositions
also disclose answers: 'after she tastes the food' reveals tasting; 'when the
pliers rotate' reveals the tool identity; 'over the salt' reveals the substance
already poured; 'when the cooker flips, where does the cake fall' reveals cake
inside the cooker. Reject these even when the other question asks another property.
Accept shared words describing DIFFERENT objects or events. Naming a person does
not assert which text appears on a screen. Naming a possible destination does not
assert which destination an arrow reaches. Multiple answer options do not select
the correct answer. Do not invent absent phrases.
Answers may include synonyms or extra details. 'Outbuilding' discloses the
structure identity in 'a small outbuilding or shed'; 'plastic lid' does not
disclose the tool in 'a purple plastic scoop'. A shared generic noun or a partial
attribute does not disclose a complete answer whose remaining identity, color,
count, location, or action is still unknown.
For 'what animal is seen on the path?' / 'a dog is seen on the path', another
question saying 'after the dog is shown' discloses the animal identity.
Return JSON {"reject":boolean,"confidence":number,"quote":string,"reason":string}.
For rejection quote exact text from other_question. Reason <=20 words. Record:
"""


def audit_pending_answers(final, client, video_id=None):
    paths = (
        [final / "certifications" / video_id[:2] / (video_id + ".json")]
        if video_id
        else [
            final / "certifications" / p.stem[:2] / p.name
            for p in sorted((final / "ready").glob("*.json"))
        ]
    )
    excluded = {
        (r["video_id"], r["candidate_index"])
        for p in (final / "qa_exclusions").glob("*.json")
        for r in json.loads(p.read_text())["excluded"]
    }
    for path in paths:
        payload = load_record(path)
        vid = payload["video_id"]
        excluded.update(
            (r["video_id"], r["candidate_index"]) for r in payload["evidence"]["joint"]["excluded"]
        )
        while True:
            kept = {
                **payload,
                "certified_qa": [
                    q
                    for q in payload["certified_qa"]
                    if (vid, q["candidate_index"]) not in excluded
                    and not VAGUE_COMPLETION.search(q["question"])
                    and not INFERRED_MATERIAL.search(q["question"])
                ],
            }
            candidates = {}
            for _, trace in traces_for_video(kept, 0):
                for target in trace["qa_pairs"]:
                    answer = set(TOKEN.findall(target["answer"].lower())) - STOP
                    novel = {
                        token
                        for token in answer - set(TOKEN.findall(target["question"].lower()))
                        if len(token) >= 3
                        and token
                        not in {
                            "from",
                            "into",
                            "they",
                            "them",
                            "their",
                            "this",
                            "that",
                            "both",
                            "then",
                            "than",
                            "after",
                            "before",
                        }
                    }
                    for other in trace["qa_pairs"]:
                        other_tokens = set(TOKEN.findall(other["question"].lower()))
                        if (
                            target["candidate_index"] == other["candidate_index"]
                            or not answer
                            or not (answer <= other_tokens or novel & other_tokens)
                        ):
                            continue
                        record = {
                            "video_id": vid,
                            "candidate_index": target["candidate_index"],
                            "other_index": other["candidate_index"],
                            "target_question": target["question"],
                            "reference_answer": target["answer"],
                            "other_question": other["question"],
                        }
                        digest = hashlib.sha256(
                            json.dumps(record, sort_keys=True).encode()
                        ).hexdigest()[:20]
                        candidates[digest] = record
            rejected = set()
            for digest, record in candidates.items():
                audit_path = final / "pending_question_checks" / vid[:2] / f"{vid}-{digest}.json"
                if audit_path.exists():
                    audit = json.loads(audit_path.read_text())
                else:
                    verdict, usage = client.call(
                        [{"type": "text", "text": PENDING_ANSWER_PROMPT + json.dumps(record)}],
                        int(vid[:8], 16) + record["candidate_index"] + 26000,
                        400,
                    )
                    quote = verdict.get("quote", "")
                    audit = {
                        **record,
                        "verdict": verdict,
                        "usage": usage,
                        "rejected": verdict.get("reject") is True
                        and float(verdict.get("confidence", 0)) >= 0.95
                        and isinstance(quote, str)
                        and len(quote) >= 3
                        and quote.casefold() in record["other_question"].casefold(),
                    }
                    dump_new(audit_path, audit)
                if audit["rejected"]:
                    rejected.add((vid, record["candidate_index"]))
            new = rejected - excluded
            if not new:
                break
            dump_new(
                final / "qa_exclusions" / f"{vid}-pending-{time.time_ns()}.json",
                {
                    "excluded": [
                        {
                            "video_id": v,
                            "candidate_index": i,
                            "reason": "Answer disclosed by another pending question",
                        }
                        for v, i in sorted(new)
                    ]
                },
            )
            excluded.update(new)


def publish_scale(args):
    import argparse
    import shutil

    final = args.output / "final"
    audit_pending_answers(final, Client(getattr(args, "urls", ["http://127.0.0.1:8100/v1"])))
    while True:
        staging = final / f"staging-{time.time_ns()}"
        export(
            argparse.Namespace(
                source=final,
                output=staging,
                traces_per_video=0,
                provenance=None,
                require_joint=True,
                ready_only=True,
            )
        )
        parquet = next(staging.glob("*.parquet"))
        validation_path = staging / "validation.json"
        validate(argparse.Namespace(parquet=parquet, output=validation_path))
        validation = json.loads(validation_path.read_text())
        if validation["status"] == "superseded":
            shutil.rmtree(staging)
            continue
        if validation["status"] != "passed":
            raise ValueError("new scale output failed validation")
        break
    report = json.loads(parquet.with_suffix(".report.json").read_text())
    target = final / "data" / "realtime.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".parquet", ".jsonl"):
        os.replace(parquet.with_suffix(suffix), target.with_suffix(suffix))
    report["parquet"] = str(target)
    report["new_qa_assignment"] = TRACE_POLICY
    report["pending_answer_disclosure_checked"] = True
    with target.with_suffix(".report.json").open("w") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    target.with_suffix(".yaml").write_text(
        f"datasets:\n  - path: {target}\n    data_folder: {args.video_root}\n    data_type: parquet\n"
    )
    validation["parquet"] = str(target)
    (final / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    shutil.rmtree(staging)
    return {
        key: report[key] for key in ("traces", "videos", "unique_qa", "source_caption_audio_qa")
    }


def merge_deliveries(args):
    import shutil

    args.output.mkdir(parents=True, exist_ok=False)
    selected = []
    owners = {}
    for source in args.sources:
        with (source / "data" / "realtime.jsonl").open() as handle:
            records = [json.loads(line) for line in handle]
        for record in records:
            video_id = record["video_id"]
            if video_id in owners and owners[video_id] != source:
                raise ValueError("video appears in multiple deliveries: " + video_id)
            owners[video_id] = source
            selected.append(record)
        for path in (source / "qa_exclusions").glob("*.json"):
            target = args.output / "qa_exclusions" / f"{len(selected)}-{path.name}"
            payload = json.loads(path.read_text())
            payload["excluded"] = [
                record for record in payload["excluded"] if owners.get(record["video_id"]) == source
            ]
            if payload["excluded"]:
                dump_new(target, payload)
    for video_id, source in owners.items():
        original = source / "certifications" / video_id[:2] / (video_id + ".json")
        target = args.output / "certifications" / video_id[:2] / original.name

        def rewrite(value):
            if isinstance(value, dict):
                return {key: rewrite(item) for key, item in value.items()}
            if isinstance(value, list):
                return [rewrite(item) for item in value]
            if isinstance(value, str):
                path, separator, fragment = value.partition("#")
                if path == str(original):
                    return str(target) + (separator + fragment if separator else "")
            return value

        dump_new(target, rewrite(load_record(original)))
    provenance = args.output / "selected.jsonl"
    with provenance.open("x") as handle:
        for record in selected:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    staging = args.output / "staging"
    export(
        argparse.Namespace(
            source=args.output,
            output=staging,
            traces_per_video=0,
            provenance=provenance,
            require_joint=True,
            ready_only=False,
        )
    )
    parquet = next(staging.glob("*.parquet"))
    validate(argparse.Namespace(parquet=parquet, output=staging / "validation.json"))
    validation = json.loads((staging / "validation.json").read_text())
    if validation["status"] != "passed":
        raise ValueError("merged output failed validation")
    target = args.output / "data" / "realtime.parquet"
    target.parent.mkdir()
    report = json.loads(parquet.with_suffix(".report.json").read_text())
    for suffix in (".parquet", ".jsonl"):
        os.replace(parquet.with_suffix(suffix), target.with_suffix(suffix))
    report.update(parquet=str(target), merged_sources=[str(source) for source in args.sources])
    target.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    target.with_suffix(".yaml").write_text(
        f"datasets:\n  - path: {target}\n    data_folder: {args.video_root}\n    data_type: parquet\n"
    )
    validation["parquet"] = str(target)
    (args.output / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    provenance.unlink()
    shutil.rmtree(staging)
    print(json.dumps({key: report[key] for key in ("traces", "videos", "unique_qa")}))


def scale(args):
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    import signal
    import threading

    stop_submission = threading.Event()
    signal.signal(signal.SIGUSR1, lambda *_: stop_submission.set())

    final = args.output / "final"
    final.mkdir(parents=True, exist_ok=True)
    metadata = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    metadata.update(
        started=time.time(),
        model=MODEL,
        trace_policy=TRACE_POLICY,
        audio_policy="source caption retained, no audio model",
        dp=args.dp,
        tp=args.tp,
    )
    dump_new(args.output / f"run-{time.time_ns()}.json", metadata)
    seen = {path.stem for path in (final / "ready").glob("*.json")}
    seen.update(path.stem for path in (final / "rejected").glob("*/*.json"))
    if args.exclude:
        with args.exclude.open() as source:
            seen.update(json.loads(line)["video_id"] for line in source)
    client = Client(args.urls)
    deadline = time.time() + args.hours * 3600 if args.hours > 0 else math.inf
    began = time.time()
    stats = Counter()
    errors = {}
    published_at = 0
    with (args.output / "progress.jsonl").open("a", buffering=1) as journal:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = {}

            def consume():
                nonlocal published_at
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    index = pending.pop(future)
                    try:
                        result = future.result()
                        stats[result["status"]] += 1
                        stats["traces"] += result.get("traces", 0)
                        stats["unique_qa"] += result.get("unique_qa", 0)
                        stats["source_audio_qa"] += result.get("source_audio_qa", 0)
                    except Exception as error:
                        result = {
                            "source_index": index,
                            "status": "error",
                            "error": str(error)[:1200],
                        }
                        stats["errors"] += 1
                        errors[index] = result
                    stats["processed"] += 1
                    journal.write(json.dumps(result, ensure_ascii=False) + "\n")
                    print(
                        json.dumps({**stats, "elapsed_seconds": round(time.time() - began)}),
                        flush=True,
                    )
                if stats["processed"] - published_at >= args.publish_every:
                    snapshot = publish_scale(args)
                    published_at = stats["processed"]
                    journal.write(json.dumps({"status": "published", **snapshot}) + "\n")
                    print(json.dumps({"status": "published", **snapshot}), flush=True)
                    (args.output / "progress.json").write_text(
                        json.dumps(
                            {
                                **stats,
                                "published": snapshot,
                                "elapsed_seconds": round(time.time() - began),
                                "time": time.time(),
                            },
                            indent=2,
                        )
                        + "\n"
                    )

            with args.annotations.open() as source:
                for index, line in enumerate(source):
                    if index < args.offset:
                        continue
                    if (
                        stop_submission.is_set()
                        or time.time() >= deadline
                        or (args.limit and stats["submitted"] >= args.limit)
                    ):
                        break
                    record = json.loads(line)
                    if not record.get("images_source"):
                        continue
                    video_id = hashlib.sha1(record["images_source"][0].encode()).hexdigest()[:16]
                    if int(video_id, 16) % args.num_shards != args.shard_id:
                        continue
                    if video_id in seen:
                        continue
                    seen.add(video_id)
                    pending[pool.submit(process_scale_video, record, index, args, client)] = index
                    stats["submitted"] += 1
                    stats["last_submitted_source_index"] = index
                    if len(pending) >= args.workers * 2:
                        consume()
                while pending:
                    consume()
        snapshot = publish_scale(args)
        report = {
            **stats,
            "published": snapshot,
            "errors_detail": list(errors.values()),
            "elapsed_seconds": time.time() - began,
            "status": "finished",
        }
        dump_new(args.output / f"completion-{time.time_ns()}.json", report)
        print(json.dumps(report), flush=True)


def main():
    global MODEL
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def model_options(command, workers):
        command.add_argument("--model", default=MODEL)
        command.add_argument("--urls", nargs="+", default=DEFAULT_URLS)
        command.add_argument("--workers", type=int, default=workers)

    command = commands.add_parser(
        "generate", help="Propose QA from OV2 captions and localize visual evidence"
    )
    command.add_argument(
        "--annotations",
        type=Path,
        default=Path(
            "/frankweiliu/kckczhang/data/LLaVA-OneVision-2-Data/mid_training_video/caption_v0/split_180s.jsonl"
        ),
    )
    command.add_argument(
        "--video-root",
        type=Path,
        default=Path("/frankweiliu/kckczhang/data/LLaVA-OneVision-2-Data-Part2"),
    )
    command.add_argument("--output", type=Path, required=True)
    model_options(command, 48)
    command.add_argument("--limit", type=int, default=0)
    command.add_argument("--offset", type=int, default=0)
    command.add_argument("--hours", type=float, default=7.5)
    command.add_argument("--traces-per-video", type=int, default=12)
    command.add_argument("--shard-size", type=int, default=1000)
    command.add_argument("--confidence", type=float, default=0.85)
    command.add_argument("--frame-side", type=int, default=320)
    command.add_argument("--merge-only", action="store_true")
    command.set_defaults(
        operation=lambda args: merge_shards(args) if args.merge_only else generate(args)
    )

    command = commands.add_parser(
        "verify",
        help="Run one verification stage; order: certify, ground, answers, questions, opening, joint",
    )
    command.add_argument(
        "stage", choices=["certify", "ground", "answers", "questions", "opening", "joint"]
    )
    command.add_argument("--source", type=Path, required=True)
    command.add_argument("--output", type=Path)
    model_options(command, 32)
    command.add_argument("--limit", type=int, default=0)
    command.add_argument("--watch-pids", type=int, nargs="*", default=[])
    command.add_argument("--interval", type=float, default=30)
    command.set_defaults(operation=verify_stage)

    command = commands.add_parser(
        "audit", help="Review self-answer candidates or sample independent visual QA"
    )
    command.add_argument("kind", choices=["self-answer", "quality"])
    command.add_argument("--source", type=Path, required=True)
    command.add_argument("--output", type=Path)
    model_options(command, 16)
    command.add_argument("--limit", type=int, default=64)
    command.add_argument("--seed-offset", type=int, default=0)
    command.add_argument("--sample-seed", type=int, default=20261021)
    command.add_argument("--prefix-only", action="store_true")
    command.add_argument("--provenance", type=Path)
    command.set_defaults(
        operation=lambda args: audit_self_answer(args)
        if args.kind == "self-answer"
        else audit_quality(args)
    )

    command = commands.add_parser(
        "export", help="Export certified QA as realtime parquet and provenance JSONL"
    )
    command.add_argument("--source", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--traces-per-video", type=int, default=0)
    command.add_argument("--require-joint", action="store_true")
    command.add_argument(
        "--provenance", type=Path, help="Preserve only the distinct QA content sets in this JSONL"
    )
    command.set_defaults(operation=export)

    command = commands.add_parser(
        "validate", help="Validate every trace, timestamp and stored verification record"
    )
    command.add_argument("parquet", type=Path)
    command.add_argument("--output", type=Path, required=True)
    command.set_defaults(operation=validate)
    command = commands.add_parser("merge", help="Merge final deliveries without reusing QA")
    command.add_argument("--sources", nargs="+", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument(
        "--video-root",
        type=Path,
        default=Path("/frankweiliu/kckczhang/data/LLaVA-OneVision-2-Data-Part2"),
    )
    command.set_defaults(operation=merge_deliveries)

    command = commands.add_parser(
        "scale", help="Generate and audit new videos end to end without QA subset variants"
    )
    command.add_argument(
        "--annotations",
        type=Path,
        default=Path(
            "/frankweiliu/kckczhang/data/LLaVA-OneVision-2-Data/mid_training_video/caption_v0/split_180s.jsonl"
        ),
    )
    command.add_argument(
        "--video-root",
        type=Path,
        default=Path("/frankweiliu/kckczhang/data/LLaVA-OneVision-2-Data-Part2"),
    )
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--exclude", type=Path)
    command.add_argument("--num-shards", type=int, default=1)
    command.add_argument("--shard-id", type=int, default=0)
    command.add_argument("--offset", type=int, default=8547)
    command.add_argument("--limit", type=int, default=100000)
    command.add_argument(
        "--hours", type=float, default=8, help="Run duration in hours; 0 has no deadline"
    )
    command.add_argument("--publish-every", type=int, default=100)
    command.add_argument("--batch-answers", action="store_true")
    command.add_argument("--dp", type=int, default=2)
    command.add_argument("--tp", type=int, default=4)
    model_options(command, 128)
    command.set_defaults(urls=["http://127.0.0.1:8100/v1"], operation=scale)
    args = parser.parse_args()
    if args.command == "scale" and not (0 <= args.shard_id < args.num_shards):
        parser.error("require --num-shards > 0 and 0 <= --shard-id < --num-shards")
    MODEL = getattr(args, "model", MODEL)
    if args.command == "audit" and args.kind == "quality" and args.output is None:
        parser.error("--output is required for a quality audit")
    operation = vars(args).pop("operation")
    operation(args)


if __name__ == "__main__":
    main()
