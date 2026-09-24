# coding=utf-8
"""Official ProactiveVideoQA PAUC scoring.

This is a faithful port of ``pauc/judge_llm_scores_openai.py`` from the
released ``yellow-binary-tree/ProactiveVideoQA`` repository, adapted from the
official OpenAI Batch API to the evaluator's per-item judge backend.

Preserved exactly:

- judge instruction and per-turn work-item construction, including the
  incrementally accumulated, deduplicated predicted-answer text and the
  ``custom_id = question_id=turn_i=time`` identifier;
- score parsing: the first response character, mapped ``int - 1`` into ``y`` in
  ``{0, 1, 2}``, and the requirement that the prediction time lies inside the
  turn's ``reply_timespan``;
- the late-lower-score cleanup against ``related_timespan``;
- ``stat_metric`` defaults (``omega=0.5``, ``start_score=0.5``, ``max_score=2``)
  and the abrupt-step ``area_under_line_ratio`` polyline.

The released code runs the judge through paid OpenAI Batch requests. Here the
judge runs through a separate OpenAI-compatible backend client, but the work
items, score parsing, cleanup, and PAUC math are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

JUDGE_INSTRUCTION = (
    "You are an evaluator for a video question answering system. Your task is to rate the whether the predicted answer covers the key points of the ground truth answer. Use the following scale to assign a score:\n"
    "- 3: Mostly covered; the predicted answer covers all key information in the ground truth answer, though it may have minor inaccuracies or rephrases.\n"
    "- 2: Partially covered; the predicted answer has some correct information, but also contains significant inaccuracies or missing key points.\n"
    "- 1: Incorrect; the predicted answer may be related to the ground truth answer, but most of the information is missing, or the predicted answer is not relevant to the question or in very poor quality."
    "Output the score only, do not add more explanations."
)

PAUC_OMEGA = 0.5
PAUC_START_SCORE = 0.5
PAUC_MAX_SCORE = 2


@dataclass
class JudgeItem:
    """One official judge work item (one per GT turn per candidate prediction)."""

    question_id: str
    turn_id: int
    pred_time: float
    prompt: str
    custom_id: str


@dataclass
class JudgeTurn:
    """A ground-truth answer turn enriched with predictions and judge scores."""

    content: str
    related_timespan: list[float]
    reply_timespan: list[float]
    preds: list[tuple[float, str]] = field(default_factory=list)
    judge_scores: dict[float, int] = field(default_factory=dict)


def assistant_entries(record: dict[str, Any]) -> list[tuple[float, str]]:
    """Extract ``(time, content)`` assistant entries from a prediction record."""
    entries: list[tuple[float, str]] = []
    for entry in record.get("model_response_list") or []:
        if entry.get("role", "assistant") != "assistant":
            continue
        entries.append((float(entry["time"]), str(entry.get("content", ""))))
    return entries


def build_judge_items(
    gold_row: dict[str, Any], pred_entries: list[tuple[float, str]]
) -> list[JudgeItem]:
    """Build the official judge work items for one prediction record.

    Mirrors ``create_openai_batch_input``: for every ground-truth turn, walk the
    predictions inside its ``reply_timespan`` in order, skip a prediction whose
    content was already emitted for this turn, and emit one item per new
    prediction whose ``Predicted Answer`` is the accumulated text so far.
    """
    question_id = str(gold_row["question_id"])
    question = str(gold_row["conversation"][0]["content"])
    items: list[JudgeItem] = []
    for turn_id, answer_turn in enumerate(gold_row.get("answer") or []):
        start, end = answer_turn["reply_timespan"][0], answer_turn["reply_timespan"][1]
        all_preds = [(time, content) for time, content in pred_entries if start <= time <= end]
        added: list[str] = []
        for time, content in all_preds:
            if content in added:
                continue
            added.append(content)
            model_input = (
                f"Question: {question}\n"
                f"Ground Truth Answer: {answer_turn['content']}\n"
                f"Predicted Answer: {' '.join(added)}"
            )
            items.append(
                JudgeItem(
                    question_id=question_id,
                    turn_id=turn_id,
                    pred_time=float(time),
                    prompt=model_input,
                    custom_id=f"{question_id}={turn_id}={time}",
                )
            )
    return items


def parse_judge_score(raw: Any) -> int | None:
    """Map a judge reply to ``y`` in ``{0, 1, 2}``, or ``None`` when unparsable."""
    if raw is None:
        return None
    text = str(raw)
    if not text:
        return None
    if text[0] in "012345":
        return int(text[0]) - 1
    return None


def build_turns(gold_row: dict[str, Any], pred_entries: list[tuple[float, str]]) -> list[JudgeTurn]:
    """Create the per-turn structure initialized with in-span predictions."""
    turns: list[JudgeTurn] = []
    for answer_turn in gold_row.get("answer") or []:
        start, end = answer_turn["reply_timespan"][0], answer_turn["reply_timespan"][1]
        preds = [(time, content) for time, content in pred_entries if start <= time <= end]
        turns.append(
            JudgeTurn(
                content=str(answer_turn["content"]),
                related_timespan=list(answer_turn["related_timespan"]),
                reply_timespan=list(answer_turn["reply_timespan"]),
                preds=preds,
            )
        )
    return turns


def apply_judge_scores(turns: list[JudgeTurn], items: list[JudgeItem], raw_by_id: dict[str, Any]) -> None:
    """Record parsed judge scores on their turns, mirroring the official loop.

    A score is kept only when the judge reply parses and the prediction time
    lies inside the turn's ``reply_timespan``.
    """
    for item in items:
        score = parse_judge_score(raw_by_id.get(item.custom_id))
        if score is None:
            continue
        turn = turns[item.turn_id]
        if turn.reply_timespan[0] <= item.pred_time <= turn.reply_timespan[1]:
            turn.judge_scores[item.pred_time] = score


def cleanup_late_lower_scores(turns: list[JudgeTurn]) -> None:
    """Drop a late score lower than the last score inside ``related_timespan``.

    Exact port of the official cleanup: replies after ``related_timespan`` but
    inside ``reply_timespan`` that score lower than the last in-related-span
    score are dropped, as they likely belong to the next turn.
    """
    for turn in turns:
        if len(turn.judge_scores) <= 1:
            continue
        snapshot = sorted(turn.judge_scores.items(), key=lambda x: x[0])
        last_score_in_related_timespan = 0
        for time, score in snapshot:
            if time <= turn.related_timespan[1]:
                last_score_in_related_timespan = score
            elif score < last_score_in_related_timespan:
                del turn.judge_scores[time]


def area_under_line_ratio(
    points: list[list[float]],
    max_x: float,
    max_y: float,
    omega: float = PAUC_OMEGA,
    start_score: float = PAUC_START_SCORE,
) -> float:
    """Official abrupt-step area-under-polyline ratio.

    Adjacent points are not connected by a diagonal: at each subsequent point's
    x-coordinate the y-value steps abruptly to the new value, so the preceding
    y persists across the interval.
    """
    if not len(points):
        return 0
    points = sorted(points, key=lambda p: p[0])
    points = [(x * (1 - omega), y) for x, y in points]
    points.append([max_x, points[-1][1]])
    prev_y, prev_x, area = start_score, 0, 0
    max_area = max_x * max_y
    for i in range(len(points)):
        x1, y1 = points[i]
        area += (x1 - prev_x) * prev_y
        prev_x, prev_y = x1, y1
    return area / max_area


def turn_auc(turn: JudgeTurn, max_score: int = PAUC_MAX_SCORE, start_score: float = PAUC_START_SCORE) -> float:
    """Official ``stat_metric`` value for one turn."""
    if not len(turn.judge_scores):
        return start_score / max_score
    points = [
        [float(key) - turn.reply_timespan[0], val] for key, val in turn.judge_scores.items()
    ]
    max_x = turn.reply_timespan[1] - turn.reply_timespan[0]
    return area_under_line_ratio(points, max_x, max_score, PAUC_OMEGA, start_score)


def stat_metric(
    examples: list[dict[str, Any]],
    omega: float = PAUC_OMEGA,
    max_score: int = PAUC_MAX_SCORE,
    start_score: float = PAUC_START_SCORE,
) -> dict[str, float]:
    """Official ``stat_metric`` over per-turn AUC values.

    Each example must expose ``answer`` turns carrying ``judge_scores`` and
    ``reply_timespan``; an example with no scored turns contributes the official
    ``start_score / max_score`` floor.
    """
    auc_list: list[float] = []
    for example in examples:
        for turn in example["answer"]:
            if not len(turn["judge_scores"]):
                auc_list.append(start_score / max_score)
                continue
            points = [
                [float(key) - turn["reply_timespan"][0], val]
                for key, val in turn["judge_scores"].items()
            ]
            max_x = turn["reply_timespan"][1] - turn["reply_timespan"][0]
            auc_list.append(
                area_under_line_ratio(points, max_x, max_score, omega, start_score)
            )
    return {
        "mean_auc": float(np.mean(auc_list)) if auc_list else 0.0,
        "num_videos": len(examples),
        "num_turns": len(auc_list),
    }


__all__ = [
    "JUDGE_INSTRUCTION",
    "PAUC_MAX_SCORE",
    "PAUC_OMEGA",
    "PAUC_START_SCORE",
    "JudgeItem",
    "JudgeTurn",
    "apply_judge_scores",
    "area_under_line_ratio",
    "assistant_entries",
    "build_judge_items",
    "build_turns",
    "cleanup_late_lower_scores",
    "parse_judge_score",
    "stat_metric",
    "turn_auc",
]
