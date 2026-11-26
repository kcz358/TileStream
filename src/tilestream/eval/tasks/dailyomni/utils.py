"""Daily-Omni prompt, media, and scoring from the official evaluator."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path

from lmms_eval.utils import resolve_cache_dir

METRIC = "dailyomni_accuracy"
CACHE_DIR = "Daily-Omni"


def _media_root() -> Path:
    hf_home = os.path.expanduser(os.getenv("HF_HOME", "~/.cache/huggingface/"))
    return Path(resolve_cache_dir(CACHE_DIR, base_dir=hf_home)) / "Videos"


def _media_path(video_id: str, suffix: str) -> str:
    path = _media_root() / video_id / f"{video_id}_{suffix}"
    if not path.is_file():
        raise FileNotFoundError(f"Daily-Omni media not found: {path}")
    return str(path)


def doc_to_visual(doc: dict) -> list[str]:
    video_id = str(doc["video_id"])
    return [_media_path(video_id, "video.mp4"), _media_path(video_id, "audio.wav")]


def doc_to_text(doc: dict, lmms_eval_specific_kwargs=None) -> str:
    return (
        "Your task is to accurately answer multiple-choice questions "
        "based on the given video and audio together.\n"
        "Select the single most accurate answer from the given choices.\n"
        f"Question: {doc['Question']}\n"
        f"Choices: {doc['Choice']}\n"
        "Your answer should be a capital letter representing your choice: "
        "A, B, C, or D. Don't generate any other text.\n"
    )


def extract_choice_letter(text: str | None) -> str | None:
    if not text:
        return None
    text = text.strip()
    if not text:
        return None
    if text[0] in "ABCD":
        return text[0]
    match = re.search(r"\b([ABCD])\b", text)
    return match.group(1) if match else None


def process_results(doc: dict, results: list[str]) -> dict:
    response = results[0] if results else ""
    prediction = extract_choice_letter(response)
    answer = doc["Answer"].strip().upper()
    return {
        METRIC: {
            "video_id": doc["video_id"],
            "prediction": prediction,
            "answer": answer,
            "correct": prediction == answer,
            "response": response,
            "qa_type": doc["Type"],
            "video_category": doc["video_category"],
            "video_duration": doc["video_duration"],
        }
    }


def _accuracy(rows: list[dict]) -> float:
    return 100.0 * sum(row["correct"] for row in rows) / len(rows) if rows else 0.0


def _breakdown(rows: list[dict], key: str) -> dict[str, float]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return {name: _accuracy(groups[name]) for name in sorted(groups)}


def aggregate_results(rows: list[dict]) -> dict:
    return {
        "overall": _accuracy(rows),
        "correct": sum(row["correct"] for row in rows),
        "total": len(rows),
        "by_qa_type": _breakdown(rows, "qa_type"),
        "by_video_duration": _breakdown(rows, "video_duration"),
        "by_video_category": _breakdown(rows, "video_category"),
    }
