"""FPS-Bench prompts, answer parsing and scoring from the official harness."""

from __future__ import annotations

import json
from pathlib import Path

from fpsbench.metrics import compute_metrics
from fpsbench.parsing import parse_answer
from fpsbench.prompts import build_prompt

from aero_realtime.eval.tasks.fpsbench.media import UNAVAILABLE_IDS

METRIC = "fpsbench_accuracy"
ANSWER_CHOICES = ("A", "B", "C", "D")


def doc_to_text(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    return build_prompt(doc, include_none_of_above=False)[0]


def doc_to_target(doc: dict) -> str:
    return doc["question"]["answer"]


def process_results(doc: dict, results: list[str]) -> dict:
    response = results[0] if results else ""
    prediction = parse_answer(response, ANSWER_CHOICES)
    return {
        METRIC: {
            "id": doc["id"],
            "prediction": prediction,
            "correct_answer": doc_to_target(doc),
            "correct": None if prediction is None else prediction == doc_to_target(doc),
            "raw_response": response,
            "response": response,
            "presented_choices": {
                letter: doc["question"]["choices"][letter] for letter in ANSWER_CHOICES
            },
            "task_category": doc["question"]["type"],
            "visual_domain": doc["categories"]["visual_domain"],
            "visual_subdomain": doc["categories"]["visual_subdomain"],
            "min_fps": doc["temporal_requirements"]["min_fps"],
            "clip_duration_sec": doc["time"]["clip_duration_sec"],
        }
    }


def aggregate_results(rows: list[dict], args) -> dict:
    rows = sorted(rows, key=lambda row: row["id"])
    summary = compute_metrics(rows)
    summary.update(
        answer_choices=list(ANSWER_CHOICES),
        random_baseline=1 / len(ANSWER_CHOICES),
        source_examples=1000,
        available_examples=995,
        unavailable_ids=sorted(UNAVAILABLE_IDS),
        media_coverage=0.995,
    )
    directory = Path(args.output_path) / "submissions"
    directory.mkdir(parents=True, exist_ok=True)
    predictions = [
        {key: row[key] for key in ("id", "prediction", "raw_response")} for row in rows
    ]
    (directory / "fpsbench_predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions),
        encoding="utf-8",
    )
    (directory / "fpsbench_scores.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
