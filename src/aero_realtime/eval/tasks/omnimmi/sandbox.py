# coding=utf-8
"""OmniMMI task for the Aero stream runtime.

Six released subtasks share one task class selected by task name. Every work
unit is one dataset row streamed over the released full video (no clip
post-processing):

- AP (``action_prediction``) / SI (``speaker_identification``): the released
  question is injected at the official point in the video and the response at
  that second is the prediction.
- MD (``multiturn_dependency_reasoning``) / SG (``dynamic_state_grounding``):
  one video episode streamed causally; every question is injected at its
  ``(start+end)/2`` second (nudged to stay strictly increasing). MD substitutes
  the ``##ANSWER##`` placeholder with the model's PRIOR answer; SG accumulates
  the prior question/answer pseudo-conversation. Ground truth never enters the
  stream.
- PA (``proactive_alerting``): the video is streamed and the alert question is
  polled every ``proactive_interval`` seconds; every non-empty, non-SILENT
  response time is recorded.
- PT (``proactive_turntaking``): the released conversation is injected near the
  end of the video and the response at that second is recorded.

Semantic judging for AP/SI/MD/SG runs inside ``process`` (distributed per rank
like any result processing) when a judge backend is configured; PA and PT are
scored deterministically.
"""

from __future__ import annotations

import ast
import math
from typing import Any

from aero_realtime.eval.judge import JudgeClient, build_judge
from aero_realtime.eval.models.aero_stream_vllm import StreamSample, StreamSampleOutput
from aero_realtime.eval.task import Task
from aero_realtime.eval.tasks.omnimmi.media import OmniMMIMedia

OMNIMMI_QA_METRIC = "omnimmi_qa"
OMNIMMI_PA_METRIC = "omnimmi_proactive_alerting"
OMNIMMI_PT_METRIC = "omnimmi_proactive_turntaking"

KIND_BY_TASK = {
    "action_prediction": "ap",
    "dynamic_state_grounding": "sg",
    "multiturn_dependency_reasoning": "md",
    "speaker_identification": "si",
    "proactive_alerting": "pa",
    "proactive_turntaking": "pt",
}

ANNOTATION_BY_KIND = {
    "ap": "action_prediction",
    "sg": "dynamic_state_grounding",
    "md": "multiturn_dependency_reasoning",
    "si": "speaker_identification",
    "pa": "proactive_alerting",
    "pt": "proactive_turntaking",
}

_MULTITURN_KINDS = frozenset({"md", "sg"})

PROACTIVE_ALERT_TEMPLATE = (
    "You are an always-on streaming video assistant. The user asked you to alert "
    "them when a specific event happens. The frames you see are the latest part "
    "of the stream. Decide whether the event described by the question is "
    "happening now.\n\n"
    "Question: {question}\n\n"
    "If the event is happening now, reply with a short alert sentence. "
    "Otherwise reply exactly SILENT."
)

JUDGE_INSTRUCTION = (
    "You are an intelligent chatbot designed for evaluating the correctness of "
    "generative outputs for question-answer pairs. Your task is to compare the "
    "predicted answer with the correct answer and determine if they match "
    "meaningfully. Here's how you can accomplish the task:------##INSTRUCTIONS: "
    "- Focus on the meaningful match between the predicted answer and the correct "
    "answer.\n- Consider synonyms or paraphrases as valid matches.\n- Evaluate "
    "the correctness of the prediction compared to the answer."
)

JUDGE_PROMPT = (
    "Please evaluate the following video-based question-answer pair:\n\n"
    "Question: {question}\n"
    "Correct Answer: {answer}\n"
    "Predicted Answer: {pred}\n\n"
    "Provide your evaluation only as a yes/no and score where the score is an "
    "integer value between 0 and 5, with 5 indicating the highest meaningful "
    "match. Please generate the response in the form of a Python dictionary "
    "string with keys 'pred' and 'score', where value of 'pred' is a string of "
    "'yes' or 'no' and value of 'score' is in INTEGER, not STRING."
    "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python "
    "dictionary string without codeblock. For example, your response should look "
    "like this: {{'pred': 'yes', 'score': 4.8}}."
)


def _parse_span(value: str) -> tuple[float, float]:
    """Parse a released ``"s -- e"`` timestamp into ``(start, end)`` seconds."""
    left, _, right = str(value).partition("--")
    return float(left.strip()), float(right.strip())


def _final_second(duration: float) -> int:
    return max(0, math.ceil(duration) - 1)


class OmniMMITask(Task):
    def __init__(self, config: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(config=config, **kwargs)
        self._media: OmniMMIMedia | None = None
        self._judge: JudgeClient | None = None

    @property
    def kind(self) -> str:
        name = str(self.config.task or "")
        kind = KIND_BY_TASK.get(name)
        if kind is None:
            raise ValueError(f"unrecognized OmniMMI task: {name!r}")
        return kind

    @property
    def annotation_name(self) -> str:
        return ANNOTATION_BY_KIND[self.kind]

    @property
    def media(self) -> OmniMMIMedia:
        if self._media is None:
            media_root = self.lmms_eval_specific_kwargs.get("archive_dir")
            self._media = OmniMMIMedia(media_root=media_root)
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
        """Load the released root annotation JSON for this subtask.

        The released repository exposes plain JSON lists rather than a
        ``datasets``-loadable configuration, so the subtask annotation file is
        read directly from the pinned snapshot (or a media-root override)
        instead of going through ``load_dataset``.
        """
        media_root = self.lmms_eval_specific_kwargs.get("archive_dir")
        media = OmniMMIMedia(media_root=media_root)
        rows = media.load_annotations(self.annotation_name)
        from datasets import Dataset, DatasetDict

        dataset = DatasetDict({"test": Dataset.from_list(rows)})
        self.dataset = dataset
        self.dataset_no_image = dataset

    def _duration(self, doc: dict[str, Any]) -> float:
        return self.media.video_length_seconds(self.media.video_path(str(doc["video"])))

    def _query_margin_sec(self) -> float:
        frame_fps = float(self.option("frame_fps", 1))
        margin_frames = float(self.option("query_margin_frames", 5))
        return margin_frames / frame_fps

    def build(self, unit_id: int, model) -> list[StreamSample]:
        doc = self.docs[unit_id]
        video_path = self.media.video_path(str(doc["video"]))
        audio = model.load_audio(video_path)
        codec = model.preprocess(video_path)
        if self.kind in ("ap", "si"):
            return [self._single_sample(doc, codec, audio, video_path)]
        if self.kind in _MULTITURN_KINDS:
            return [self._multiturn_sample(doc, codec, audio)]
        if self.kind == "pa":
            return [self._proactive_alerting_sample(doc, codec, audio, video_path)]
        return [self._proactive_turntaking_sample(doc, codec, audio, video_path)]

    def _single_sample(self, doc, codec, audio, video_path: str) -> StreamSample:
        if self.kind == "ap":
            query_time = max(0.0, self._duration(doc) - self._query_margin_sec())
            question = str(doc["question"])
            vocab = doc.get("vocab") or []
            text = f"{question}, Please select the next step from the provided vocabulary list: {vocab}."
        else:
            query_time = float(doc["timestamp"])
            text = str(doc["question"])
        start = int(min(query_time, _final_second(self._duration(doc))))

        def text_at(second: int, texts: dict[int, str]) -> str:
            return text if second == start else ""

        return StreamSample(
            codec=codec,
            audio=audio,
            text_at=text_at,
            total_windows=start + 1,
            start_second=start,
        )

    def _multiturn_sample(self, doc, codec, audio) -> StreamSample:
        qas = list(doc.get("qa") or [])
        seconds: list[int] = []
        previous = -1
        for qa in qas:
            start, end = _parse_span(qa["timestamp"])
            second = max(int((start + end) / 2), previous + 1)
            seconds.append(second)
            previous = second

        def text_at(second: int, texts: dict[int, str]) -> str:
            if second not in seconds:
                return ""
            index = seconds.index(second)
            qa = qas[index]
            if self.kind == "md":
                question = str(qa["question"])
                if index != 0 and "##ANSWER##" in question:
                    question = question.replace("##ANSWER##", texts.get(seconds[index - 1], ""))
                return question
            context = ""
            for prior in range(index):
                context += (
                    f"user\n{qas[prior]['question']}\n"
                    f"assistant\n{texts.get(seconds[prior], '')}\n"
                )
            return f"{context}user\n{qa['question']}\nassistant\n"

        last = seconds[-1] if seconds else 0
        return StreamSample(
            codec=codec,
            audio=audio,
            text_at=text_at,
            total_windows=last + 1,
            start_second=seconds[0] if seconds else 0,
        )

    def _proactive_alerting_sample(self, doc, codec, audio, video_path: str) -> StreamSample:
        duration = self._duration(doc)
        interval = int(self.option("proactive_interval", 1))
        final = _final_second(duration)
        question = str(doc["question"])
        text = PROACTIVE_ALERT_TEMPLATE.format(question=question)
        state: dict[str, Any] = {"pred": []}
        poll = set(range(interval, final + 1, interval))

        def text_at(second: int, texts: dict[int, str]) -> str:
            return text if second in poll else ""

        def done_at(second: int, texts: dict[int, str]) -> bool:
            if second in poll:
                response = str(texts.get(second, "")).strip()
                if response and response.upper() != "SILENT":
                    state["pred"].append(float(second))
            return second >= final

        return StreamSample(
            codec=codec,
            audio=audio,
            text_at=text_at,
            total_windows=final + 1,
            start_second=0,
            done_at=done_at,
            payload=state,
        )

    def _proactive_turntaking_sample(self, doc, codec, audio, video_path: str) -> StreamSample:
        duration = self._duration(doc)
        start = int(max(0.0, duration - self._query_margin_sec()))
        start = min(start, _final_second(duration))
        query = ""
        for turn in doc.get("conversation") or []:
            for key, value in turn.items():
                query += f"{key}\n{value}\n"

        def text_at(second: int, texts: dict[int, str]) -> str:
            return query if second == start else ""

        return StreamSample(
            codec=codec,
            audio=audio,
            text_at=text_at,
            total_windows=start + 1,
            start_second=start,
        )

    def process(self, unit_id: int, outputs: list[StreamSampleOutput]) -> list[dict[str, Any]]:
        doc = self.docs[unit_id]
        output = outputs[0] if outputs else None
        if self.kind == "pa":
            pred = list(output.payload.get("pred", [])) if output else []
            record = {
                "kind": "pa",
                "video": doc.get("video"),
                "question": str(doc.get("question", "")),
                "answer": [float(value) for value in (doc.get("answer") or [])],
                "pred": pred,
            }
            return [{OMNIMMI_PA_METRIC: record}]
        if self.kind == "pt":
            pred = self._text_at_start(doc, output) if output else ""
            record = {
                "kind": "pt",
                "video": doc.get("video"),
                "conversation": list(doc.get("conversation") or []),
                "pred": pred,
            }
            return [{OMNIMMI_PT_METRIC: record}]
        if self.kind in _MULTITURN_KINDS:
            return [{OMNIMMI_QA_METRIC: self._multiturn_record(doc, output)}]
        return [{OMNIMMI_QA_METRIC: self._single_qa_record(doc, output)}]

    def _text_at_start(self, doc: dict[str, Any], output: StreamSampleOutput) -> str:
        if not output.texts:
            return ""
        duration = self._duration(doc)
        start = min(int(max(0.0, duration - self._query_margin_sec())), _final_second(duration))
        return output.texts.get(start, "")

    def _single_qa_record(self, doc: dict[str, Any], output: StreamSampleOutput | None) -> dict[str, Any]:
        pred = ""
        if output is not None:
            if self.kind == "ap":
                pred = output.texts[max(output.texts)] if output.texts else ""
            else:
                start = int(float(doc["timestamp"]))
                pred = output.texts.get(start, "")
        record = {
            "kind": self.kind,
            "video": doc.get("video"),
            "question": str(doc.get("question", "")),
            "answer": str(doc.get("answer", "")),
            "vocab": list(doc.get("vocab") or []),
            "timestamp": doc.get("timestamp"),
            "pred": str(pred).strip(),
            "judged": False,
            "judge_score": None,
            "judge_raw": "",
        }
        self._judge_single(record)
        return record

    def _multiturn_record(self, doc: dict[str, Any], output: StreamSampleOutput | None) -> dict[str, Any]:
        """Return one episode record containing every judged QA turn.

        MD and SG are scored per episode by the released ``evaluate.py``
        (``multi_evaluate``/the ``md``/``sg`` aggregation): each turn is judged,
        then the episode counts as correct only when every turn is "yes". A
        single record keeps the episode's turns together for that aggregation.
        """
        qas = list(doc.get("qa") or [])
        texts = output.texts if output is not None else {}
        seconds: list[int] = []
        previous = -1
        for qa in qas:
            start, end = _parse_span(qa["timestamp"])
            second = max(int((start + end) / 2), previous + 1)
            seconds.append(second)
            previous = second
        turns: list[dict[str, Any]] = []
        for index, qa in enumerate(qas):
            turns.append(
                {
                    "question": str(qa.get("question", "")),
                    "answer": str(qa.get("answer", "")),
                    "timestamp": qa.get("timestamp"),
                    "pred": str(texts.get(seconds[index], "")).strip(),
                    "judged": False,
                    "judge_score": None,
                    "judge_raw": "",
                }
            )
        record = {
            "kind": self.kind,
            "video": doc.get("video"),
            "episode": True,
            "qa": turns,
        }
        self._judge_episode(record)
        return record

    def _judge_single(self, record: dict[str, Any]) -> None:
        if self.judge is None:
            return
        raw = self.judge.chat(
            JUDGE_PROMPT.format(
                question=record.get("question", ""),
                answer=record.get("answer", ""),
                pred=record.get("pred", ""),
            ),
            system=JUDGE_INSTRUCTION,
        )
        self._apply_judge(record, raw)

    def _judge_episode(self, record: dict[str, Any]) -> None:
        if self.judge is None:
            return
        for turn in record.get("qa") or []:
            raw = self.judge.chat(
                JUDGE_PROMPT.format(
                    question=turn.get("question", ""),
                    answer=turn.get("answer", ""),
                    pred=turn.get("pred", ""),
                ),
                system=JUDGE_INSTRUCTION,
            )
            self._apply_judge(turn, raw)

    @staticmethod
    def _apply_judge(record: dict[str, Any], raw: str | None) -> None:
        if raw is None:
            record["judge_raw"] = ""
            record["judge_error"] = "judge_unavailable"
            return
        record["judge_raw"] = raw
        try:
            parsed = ast.literal_eval(raw)
            verdict = str(parsed["pred"]).strip().lower()
            value = int(float(parsed["score"]))
        except (ValueError, SyntaxError, KeyError, TypeError):
            record["judge_error"] = "unparsable_judge_response"
            return
        record["judged"] = True
        record["judge_score"] = 1.0 if "yes" in verdict else 0.0
        record["judge_score_value"] = value


def _flatten(items: list[Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, list):
            records.extend(record for record in item if isinstance(record, dict))
        elif isinstance(item, dict):
            records.append(item)
    return records


def _episode_turns(record: dict[str, Any]) -> list[dict[str, Any]]:
    turns = record.get("qa")
    if isinstance(turns, list):
        return [turn for turn in turns if isinstance(turn, dict)]
    return [record]


def omnimmi_qa_acc(items: list[Any], args: Any = None) -> dict[str, Any]:
    """Accuracy over semantically judged AP/SI/MD/SG records.

    AP/SI are single-question tasks: each judged question counts once. MD/SG
    are multi-turn tasks scored per episode by the released ``evaluate.py``
    (``multi_evaluate`` and the ``md``/``sg`` aggregation): an episode is
    correct only when ALL of its judged turns are "yes", and accuracy is
    ``correct_episodes / judged_episodes``. Episodes with no judged turn are
    excluded from the denominator, so a run without a judge backend reports
    zero judged episodes rather than a floor value.
    """
    records = _flatten(items)
    judged_units = 0
    correct = 0
    turns_total = 0
    for record in records:
        turns = _episode_turns(record)
        turns_total += len(turns)
        judged_turns = [turn for turn in turns if turn.get("judge_score") is not None]
        if not judged_turns:
            continue
        judged_units += 1
        if all(turn.get("judge_score") == 1.0 for turn in judged_turns):
            correct += 1
    return {
        "total": len(records),
        "judged": judged_units,
        "unjudged": len(records) - judged_units,
        "correct": correct,
        "turns": turns_total,
        "accuracy": correct / judged_units if judged_units else None,
    }


def omnimmi_proactive_alerting_score(items: list[Any], args: Any = None) -> dict[str, Any]:
    """Official PA first-hit accuracy, precision, and interval IoU.

    Mirrors ``evaluate.py`` for the ``pa`` task. Every sample increments
    ``count`` (the denominator); samples with no proactive response contribute
    zero to every metric. IoU uses the first and last predicted times.
    """
    records = _flatten(items)
    acc = 0.0
    precision = 0.0
    iou = 0.0
    count = 0
    for record in records:
        count += 1
        answer = record.get("answer") or []
        preds = list(record.get("pred") or [])
        if not answer or preds == []:
            continue
        gt_s, gt_e = float(answer[0]), float(answer[1])
        if gt_s <= preds[0] <= gt_e:
            acc += 1
        hit = sum(1 for pred in preds if gt_s <= pred <= gt_e)
        precision += hit / len(preds)
        pred_s, pred_e = preds[0], preds[-1]
        denominator = max(pred_e, gt_e) - min(pred_s, gt_s)
        if denominator > 0:
            iou += max(0.0, min(pred_e, gt_e) - max(pred_s, gt_s)) / denominator
    return {
        "total": count,
        "accuracy": acc / count if count else 0.0,
        "precision": precision / count if count else 0.0,
        "iou": iou / count if count else 0.0,
    }


def omnimmi_proactive_turntaking_score(items: list[Any], args: Any = None) -> dict[str, Any]:
    """Official PT binary decision accuracy.

    Mirrors ``evaluate.py`` for the ``pt`` task: a hit is the empty string or a
    prediction starting with ``<2>`` (correctly refraining from a turn).
    """
    records = _flatten(items)
    count = 0
    hits = 0
    for record in records:
        count += 1
        pred = str(record.get("pred", ""))
        if pred == "" or pred.startswith("<2>"):
            hits += 1
    return {
        "total": count,
        "hits": hits,
        "accuracy": hits / count if count else 0.0,
    }


def omnimmi_doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs=None) -> str:
    return str(doc.get("question", ""))


def omnimmi_doc_to_target(doc: dict[str, Any]) -> str:
    return str(doc.get("answer", ""))


def omnimmi_doc_to_visual(doc: dict[str, Any], lmms_eval_specific_kwargs=None) -> list[str]:
    return []


def omnimmi_process_results(doc: dict[str, Any], results: Any) -> dict[str, Any]:
    return {}


__all__ = [
    "KIND_BY_TASK",
    "OMNIMMI_PA_METRIC",
    "OMNIMMI_PT_METRIC",
    "OMNIMMI_QA_METRIC",
    "OmniMMITask",
    "omnimmi_doc_to_target",
    "omnimmi_doc_to_text",
    "omnimmi_doc_to_visual",
    "omnimmi_process_results",
    "omnimmi_proactive_alerting_score",
    "omnimmi_proactive_turntaking_score",
    "omnimmi_qa_acc",
]
