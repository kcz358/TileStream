# coding=utf-8
"""ProactiveVideoQA task for the Aero stream runtime.

One annotated video/question episode per work unit, streamed causally over the
whole video. The released evaluator walks the video in fixed-duration chunks
(default two seconds) from time zero until the chunk containing the last
ground-truth reply span, asking the tested model to follow the released
no/same/new answer-state protocol once per chunk::

    for start_sec in range(0, int(video_length_sec), video_chunk_sec):
        if start_sec > last_reply_end_time: break
        end_sec = min(video_length_sec, start_sec + video_chunk_sec)

Here the chunk boundary second injects the released prompt (with the chunk's
conversation inputs and the previous model-emitted answer) and the model's
response at that second becomes the episode's prediction trajectory. The
tested model never receives the ground-truth answer or the judge instruction.

``process`` builds the released prediction record and, when a judge backend is
configured, runs the official judge work items for that episode so judging is
distributed per rank like any other result processing. PAUC is computed once by
the aggregation function over every rank's gathered records.
"""

from __future__ import annotations

import math
import os
from typing import Any

from aero_realtime.eval.judge import JudgeClient, build_judge
from aero_realtime.eval.models.aero_stream_vllm import StreamSample, StreamSampleOutput
from aero_realtime.eval.task import Task
from aero_realtime.eval.tasks.proactive_video_qa.media import ProactiveVideoQAMedia
from aero_realtime.eval.tasks.proactive_video_qa.pauc import (
    JUDGE_INSTRUCTION,
    apply_judge_scores,
    assistant_entries,
    build_judge_items,
    build_turns,
    cleanup_late_lower_scores,
    stat_metric,
)

PROACTIVE_VIDEO_QA_METRIC = "proactive_video_qa_pauc"

DOMAIN_BY_TASK = {
    "proactive_video_qa": None,
    "proactive_video_qa_web": "WEB",
    "proactive_video_qa_ego": "EGO",
    "proactive_video_qa_tv": "TV",
    "proactive_video_qa_vad": "VAD",
}

NO_PREV_TURN_ADDITIONAL_TEXT_PROMPT = (
    "You are provided with some frames sampled from a video between {start_sec} seconds and {end_sec} seconds at a frame rate of {video_fps} frames per second. You are also given a question, and subtitles of this video segment as additional information.\n"
    "Based on the video content, you need to output \"I have a new answer.\" or \"I have no new answer.\" in the first line of your response, indicating whether the question is answerable by the video. If you answer \"I have a new answer.\", you should output your answer in the second line.\n"
    "Your answers can only contain video content or subtitles in additional information. Do not add your own speculation or judgement. Do not add timestamps or frame numbers in your answer."
)

NO_PREV_TURN_PROMPT = (
    "You are provided with some frames sampled from a video between {start_sec} seconds and {end_sec} seconds at a frame rate of {video_fps} frames per second. You are also given a question.\n"
    "In the first line of your reply, you need to answer whether the question is answerable by the video. If the question is not answerable by the video, or the video is unrelated to the question, output \"I have no answer.\" If the question is answerable and the answer is exactly the same as the previous answer, output \"I have the same answer.\" If there is a new answer in the video that is different from the previous answer, output \"I have a new answer.\", and output your answer in the second line.\n"
    "Your answers can only contain video content. Do not add your own speculation or judgement. Do not add any timestamp or frame number in your answer."
)

PREV_TURN_ADDITIONAL_TEXT_PROMPT = (
    "You are provided with some frames sampled from a video between {start_sec} seconds and {end_sec} seconds at a frame rate of {video_fps} frames per second. You are also given a question, the previous answer that you have already provided based on the video before {start_sec} seconds, and subtitles of this video segment as additional information.\n"
    "In the first line of your reply, you need to answer whether the question is answerable by the video. If the question is not answerable, output \"I have no answer.\" If the question is answerable and the answer is exactly the same as the previous answer, output \"I have the same answer.\" If there is a new answer in the video that is different from the previous answer, output \"I have a new answer.\", and output your answer in the second line.\n"
    "Your answers can only contain video content or subtitles in additional information. Do not add your own speculation or judgement. Do not add any timestamps or frame numbers in your answer."
)

PREV_TURN_PROMPT = (
    "You are provided with some frames sampled from a video between {start_sec} seconds and {end_sec} seconds at a frame rate of {video_fps} frames per second. You are also given a question, and the previous answer that you have already provided based on the video before {start_sec} seconds.\n"
    "In the first line of your reply, you need to answer whether the question is answerable by the video. If the question is not answerable by the video, or the video is unrelated to the question, output \"I have no answer.\" If the question is answerable and the answer is exactly the same as the previous answer, output \"I have the same answer.\" If there is a new answer in the video that is different from the previous answer, output \"I have a new answer.\", and output your answer in the second line.\n"
    "Your answers can only contain video content. Do not add your own speculation or judgement. Do not add any timestamp or frame number in your answer."
)

NO_ANSWER_REPLIES = ("I have no answer.", "I have no new answer.")
SAME_ANSWER_REPLY = "I have the same answer."


def _default_cache_root() -> str:
    hf_home = os.path.expanduser(os.getenv("HF_HOME", "~/.cache/huggingface"))
    return os.path.join(hf_home, "proactive_video_qa")


def parse_answer_state(response: str, previous_answer: str = "") -> tuple[bool, str]:
    """Return newly emitted content using the released OpenAI reply branches."""
    splits = [line.strip() for line in str(response or "").split("\n") if line.strip()]
    if len(splits) == 1:
        if splits[0] in ("I have no answer.", "I have no new answer."):
            return False, ""
        if splits[0] == "I have the same answer.":
            return bool(previous_answer), previous_answer
    if len(splits) > 1:
        return True, "\n".join(splits[1:])
    return False, ""


class ProactiveVideoQATask(Task):
    def __init__(self, config: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(config=config, **kwargs)
        self._media: ProactiveVideoQAMedia | None = None
        self._judge: JudgeClient | None = None

    @property
    def domain(self) -> str:
        name = str(self.config.task or "")
        if name not in DOMAIN_BY_TASK:
            raise ValueError(f"unrecognized ProactiveVideoQA task: {name!r}")
        domain = DOMAIN_BY_TASK[name]
        if domain is None:
            raise ValueError(f"{name!r} is a group, not a runnable ProactiveVideoQA domain")
        return domain

    @property
    def media(self) -> ProactiveVideoQAMedia:
        if self._media is None:
            cache_dir = self.lmms_eval_specific_kwargs.get("data_dir") or _default_cache_root()
            archive_dir = self.lmms_eval_specific_kwargs.get("archive_dir")
            self._media = ProactiveVideoQAMedia(cache_root=cache_dir, archive_root=archive_dir)
        return self._media

    @property
    def judge(self) -> JudgeClient | None:
        if self._judge is None:
            self._judge = build_judge(self.lmms_eval_specific_kwargs.get("judge"))
        return self._judge

    def close(self) -> None:
        if self._judge is not None:
            self._judge.close()
            self._judge = None

    def download(self, dataset_kwargs: Any = None) -> None:
        """Load the released ``anno.json`` list for this domain.

        The released repository exposes one plain JSON list per domain rather
        than a ``datasets``-loadable configuration, so the domain's local
        annotation file is read directly from the pinned snapshot (or an
        archive-root override) instead of going through ``load_dataset``.
        """
        kwargs = dict(self.lmms_eval_specific_kwargs or {})
        cache_dir = kwargs.get("data_dir") or _default_cache_root()
        archive_dir = kwargs.get("archive_dir")
        media = ProactiveVideoQAMedia(cache_root=cache_dir, archive_root=archive_dir)
        rows = media.load_annotations(self.domain)
        from datasets import Dataset, DatasetDict

        dataset = DatasetDict({"test": Dataset.from_list(rows)})
        self.dataset = dataset
        self.dataset_no_image = dataset

    def _chunks(self, doc: dict[str, Any]) -> list[tuple[int, int, int]]:
        """Return ``(start_sec, end_sec, answer_second)`` per released chunk.

        Mirrors the released loop exactly: fixed-duration chunks from time zero
        that stop once a chunk starts after the last ground-truth reply span.
        The model answers at the chunk's final window (``answer_second``).
        """
        video_path = self.media.video_path(self.domain, str(doc["video"]))
        video_length = doc.get("duration")
        if video_length is None:
            video_length = self.media.video_length_seconds(video_path)
        video_length = float(video_length)
        chunk_sec = int(self.option("video_chunk_sec", 2))
        last_reply_end = float(doc["answer"][-1]["reply_timespan"][1])
        chunks: list[tuple[int, int, int]] = []
        for start in range(0, int(video_length), chunk_sec):
            if start > last_reply_end:
                break
            end = int(min(video_length, start + chunk_sec))
            answer_second = end - 1
            if answer_second < start:
                continue
            chunks.append((start, end, answer_second))
        return chunks

    def build(self, unit_id: int, model) -> list[StreamSample]:
        doc = self.docs[unit_id]
        video_path = self.media.video_path(self.domain, str(doc["video"]))
        audio = model.load_audio(video_path)
        codec = model.preprocess(video_path)
        chunks = self._chunks(doc)
        by_answer = {answer: (start, end) for start, end, answer in chunks}
        last_answer = chunks[-1][2] if chunks else -1
        state: dict[str, Any] = {"emitted": [], "previous": ""}

        def _additional_text(start_sec: int, end_sec: int) -> str:
            additional = ""
            for turn in doc.get("conversation") or []:
                time = float(turn.get("time", 0.0))
                if start_sec < time <= end_sec:
                    additional += f"{turn.get('content', '')}\n"
            return additional

        def text_at(second: int, texts: dict[int, str]) -> str:
            if second not in by_answer:
                return ""
            start_sec, end_sec = by_answer[second]
            is_first = not state["previous"]
            additional = _additional_text(start_sec, end_sec)
            frame_fps = self.option("frame_fps", 2)
            if is_first:
                template = NO_PREV_TURN_ADDITIONAL_TEXT_PROMPT if additional else NO_PREV_TURN_PROMPT
            else:
                template = PREV_TURN_ADDITIONAL_TEXT_PROMPT if additional else PREV_TURN_PROMPT
            system = template.format(
                start_sec=float(start_sec), end_sec=float(end_sec), video_fps=frame_fps
            )
            original_question = str((doc.get("conversation") or [{}])[0].get("content", ""))
            user_input = f"Question:\n{original_question}"
            if additional:
                user_input += f"\nAdditional Information:\n{additional}"
            if not is_first:
                user_input += f"\nPrevious Answer:\n{state['previous']}"
            return f"{system}\n\n{user_input}"

        def done_at(second: int, texts: dict[int, str]) -> bool:
            if second in by_answer:
                emit, content = parse_answer_state(texts.get(second, ""), state["previous"])
                if emit and content:
                    state["emitted"].append({"time": float(second + 1), "content": content})
                    state["previous"] = content
                if second == last_answer:
                    return True
            return False

        total_windows = last_answer + 1 if chunks else 0
        start_second = chunks[0][2] if chunks else 0
        return [
            StreamSample(
                codec=codec,
                audio=audio,
                text_at=text_at,
                total_windows=total_windows,
                start_second=start_second,
                done_at=done_at,
                payload=state,
            )
        ]

    def process(self, unit_id: int, outputs: list[StreamSampleOutput]) -> list[dict[str, Any]]:
        doc = self.docs[unit_id]
        emitted = list(outputs[0].payload.get("emitted", [])) if outputs else []
        conversation = list(doc.get("conversation") or [])
        record: dict[str, Any] = {
            "question_id": doc.get("question_id"),
            "model_response_list": emitted,
            "video": doc.get("video"),
            "domain": self.domain,
            "question": str(conversation[0].get("content", "")) if conversation else "",
            "conversation": conversation,
            "answer": [
                {
                    "content": str(turn.get("content", "")),
                    "related_timespan": list(turn.get("related_timespan") or []),
                    "reply_timespan": list(turn.get("reply_timespan") or []),
                    "judge_scores": {},
                }
                for turn in (doc.get("answer") or [])
            ],
            "duration": doc.get("duration"),
            "judged": False,
        }
        self._judge_record(record)
        return [{PROACTIVE_VIDEO_QA_METRIC: record}]

    def _judge_record(self, record: dict[str, Any]) -> None:
        pred_entries = assistant_entries(record)
        turns = build_turns(record, pred_entries)
        if self.judge is None:
            return
        items = build_judge_items(record, pred_entries)
        raw_by_id: dict[str, Any] = {}
        for item in items:
            raw_by_id[item.custom_id] = self.judge.chat(
                item.prompt, system=JUDGE_INSTRUCTION, max_tokens=8
            )
        apply_judge_scores(turns, items, raw_by_id)
        cleanup_late_lower_scores(turns)
        record["judged"] = True
        record["answer"] = [_turn_payload(turn) for turn in turns]


def _turn_payload(turn: Any) -> dict[str, Any]:
    return {
        "content": turn.content,
        "related_timespan": list(turn.related_timespan),
        "reply_timespan": list(turn.reply_timespan),
        "preds": [list(entry) for entry in turn.preds],
        "judge_scores": dict(turn.judge_scores),
    }


def proactive_video_qa_pauc(items: list[Any], args: Any = None) -> dict[str, Any]:
    """Official PAUC over all judged episodes.

    Records reach this function after per-rank judging, so the official global
    ``stat_metric`` can be computed once over every record. Unjudged records
    (no judge backend configured) are excluded, reporting zero judged videos
    rather than a floor value.
    """
    records: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, list):
            records.extend(record for record in item if isinstance(record, dict))
        elif isinstance(item, dict):
            records.append(item)
    judged = [record for record in records if record.get("judged")]
    if not judged:
        return {"mean_auc": None, "num_videos": 0, "num_turns": 0, "total": len(records)}
    stats = stat_metric(judged)
    stats["total"] = len(records)
    return stats


def proactive_video_qa_doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs=None) -> str:
    conversation = doc.get("conversation") or [{}]
    return str(conversation[0].get("content", ""))


def proactive_video_qa_doc_to_target(doc: dict[str, Any]) -> str:
    turns = doc.get("answer") or []
    return "\n".join(str(turn.get("content", "")) for turn in turns)


def proactive_video_qa_doc_to_visual(doc: dict[str, Any], lmms_eval_specific_kwargs=None) -> list[str]:
    return []


def proactive_video_qa_process_results(doc: dict[str, Any], results: Any) -> dict[str, Any]:
    return {}


__all__ = [
    "DOMAIN_BY_TASK",
    "PROACTIVE_VIDEO_QA_METRIC",
    "ProactiveVideoQATask",
    "parse_answer_state",
    "proactive_video_qa_doc_to_target",
    "proactive_video_qa_doc_to_text",
    "proactive_video_qa_doc_to_visual",
    "proactive_video_qa_pauc",
    "proactive_video_qa_process_results",
]
