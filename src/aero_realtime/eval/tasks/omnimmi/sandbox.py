# coding=utf-8
"""OmniMMI task and per-episode sandbox.

Six released subtasks share one sandbox class selected by task name:

- AP (``action_prediction``) / SI (``speaker_identification``): one sample per
  sandbox. The released question is injected at the official point in the video
  and the first response is the prediction. A single request exposes only the
  media prefix up to that point.
- MD (``multiturn_dependency_reasoning``) / SG (``dynamic_state_grounding``):
  one video episode per sandbox. The released per-question clips are walked in
  order, each request exposing only the media prefix up to the question's
  ``(s+e)/2`` injection point. MD substitutes the ``##ANSWER##`` placeholder
  with the model's PRIOR answer; SG accumulates the prior question/answer
  pseudo-conversation. Ground truth never enters a request.
- PA (``proactive_alerting``): stream the video from the initial request and
  record every non-empty proactive response time. The deterministic scorer
  computes first-hit accuracy, prediction precision, and interval IoU exactly
  as the released ``evaluate.py``.
- PT (``proactive_turntaking``): present the released conversation near the end
  of the video and test whether the model refrains from taking a turn. An
  immediate response is failure; remaining silent is success.

The tested model never receives a ground-truth answer. Semantic judging for
AP/SI/MD/SG, when configured, runs after all interaction in
:class:`OmniMMIResultProcessor`; PA and PT scoring is deterministic and never
enters a judge.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import os
from typing import Any

from lmms_eval.api.task import ConfigurableMessagesTask
from lmms_eval.utils import create_iterator
from datasets import Dataset, DatasetDict

from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.response import ModelResponse
from aero_realtime.eval.api.sandbox import (
    BaseSandbox,
    Sandbox,
    SandboxResult,
    SandboxSpec,
    SandboxState,
)
from aero_realtime.eval.api.task import SandboxTask
from aero_realtime.eval.runtime.result_processor import ProcessedSample, ResultProcessor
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

MEDIA_DIR_BY_KIND = {
    "ap": "videos",
    "si": "videos",
    "md": "clips",
    "sg": "clips",
    "pa": "videos",
    "pt": "videos",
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


def _default_cache_root() -> str:
    hf_home = os.path.expanduser(os.getenv("HF_HOME", "~/.cache/huggingface"))
    return os.path.join(hf_home, "omnimmi")


def _parse_span(value: str) -> tuple[float, float]:
    """Parse a released ``"s -- e"`` timestamp into ``(start, end)`` seconds."""
    left, _, right = str(value).partition("--")
    return float(left.strip()), float(right.strip())


def _video_stem(video: Any) -> str:
    return str(video)[: -len(".mp4")] if str(video).endswith(".mp4") else str(video)


def _clip_name(video: Any, end: float) -> str:
    return f"{_video_stem(video)}_{int(end)}.mp4"


class OmniMMITask(SandboxTask):
    def __init__(self, config: dict[str, Any]) -> None:
        task_config = dict(config)
        task_config.pop("class", None)
        super().__init__(config=task_config)
        task_kwargs = dict(self.lmms_eval_specific_kwargs or {})
        self._sandbox_config = dict(task_kwargs.pop("sandbox", {}))
        self.lmms_eval_specific_kwargs = task_kwargs
        self._media: OmniMMIMedia | None = None

    @property
    def sandbox_config(self) -> dict[str, Any]:
        return dict(self._sandbox_config)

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
    def media_dir(self) -> str:
        return str(self._sandbox_config.get("media_dir") or MEDIA_DIR_BY_KIND[self.kind])

    @property
    def media(self) -> OmniMMIMedia:
        if self._media is None:
            cache_dir = (
                self._sandbox_config.get("cache_dir")
                or self.lmms_eval_specific_kwargs.get("data_dir")
                or _default_cache_root()
            )
            media_root = self._sandbox_config.get("media_root") or self.lmms_eval_specific_kwargs.get(
                "archive_dir"
            )
            self._media = OmniMMIMedia(cache_root=cache_dir, media_root=media_root)
        return self._media

    def _option(self, key: str, default: Any) -> Any:
        value = self._sandbox_config.get(key)
        return default if value is None else value

    def download(self, dataset_kwargs: Any = None) -> None:
        """Load the released root annotation JSON for this subtask.

        The released repository exposes plain JSON lists rather than a
        ``datasets``-loadable configuration, so the subtask annotation file is
        read directly from the pinned snapshot (or a media-root override)
        instead of going through ``load_dataset``.
        """
        kwargs = dict(self.lmms_eval_specific_kwargs or {})
        sandbox = dict(kwargs.get("sandbox") or {})
        cache_dir = sandbox.get("cache_dir") or kwargs.get("data_dir") or _default_cache_root()
        media_root = sandbox.get("media_root") or kwargs.get("archive_dir")
        media = OmniMMIMedia(cache_root=cache_dir, media_root=media_root)
        rows = media.load_annotations(self.annotation_name)
        dataset = DatasetDict({"test": Dataset.from_list(rows)})
        self.dataset = dataset
        self.dataset_no_image = dataset

    def configure_sandbox(
        self,
        *,
        model: str | None = None,
        data_dir: str | None = None,
        archive_dir: str | None = None,
    ) -> None:
        if model is not None:
            self._sandbox_config["model"] = model
        if data_dir is not None:
            self.lmms_eval_specific_kwargs["data_dir"] = data_dir
            self._media = None
        if archive_dir is not None:
            self.lmms_eval_specific_kwargs["archive_dir"] = archive_dir
            self._media = None

    def sandbox_specs(
        self,
        *,
        rank: int = 0,
        world_size: int = 1,
        limit: int | None = None,
        offset: int = 0,
    ):
        """Yield one sandbox per isolation unit.

        SG and MD are multi-turn/state tasks; each released row already carries
        the whole video episode's question list, so one row is one episode. AP,
        SI, PA, and PT are independent tasks and use one sample per sandbox.
        """
        if self.kind in _MULTITURN_KINDS:
            split = self.config.test_split if self.has_test_docs() else self.config.validation_split
            for doc_id in create_iterator(
                range(len(self.dataset[split])), rank, world_size, limit, offset
            ):
                yield SandboxSpec(
                    sandbox_id=f"{self.config.task}:{split}:episode{doc_id}",
                    doc_id=doc_id,
                    split=split,
                )
            return
        yield from super().sandbox_specs(rank=rank, world_size=world_size, limit=limit, offset=offset)

    async def create_sandbox(self, spec: SandboxSpec) -> Sandbox:
        model = self._sandbox_config.get("model")
        if not model:
            raise ValueError("OmniMMITask requires sandbox.model")
        return OmniMMISandbox(self, spec, model)

    def process_sandbox_result(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        kind = self.kind
        if kind == "pa":
            return {OMNIMMI_PA_METRIC: self._proactive_alerting_record(spec, result)}
        if kind == "pt":
            return {OMNIMMI_PT_METRIC: self._proactive_turntaking_record(spec, result)}
        if kind in _MULTITURN_KINDS:
            return {OMNIMMI_QA_METRIC: self._multiturn_records(spec, result)}
        return {OMNIMMI_QA_METRIC: self._single_qa_record(spec, result)}

    def _single_qa_record(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        doc = self.dataset[spec.split][spec.doc_id]
        return {
            "kind": self.kind,
            "video": doc.get("video"),
            "question": str(doc.get("question", "")),
            "answer": str(doc.get("answer", "")),
            "vocab": list(doc.get("vocab") or []),
            "timestamp": doc.get("timestamp"),
            "pred": str(result.output or ""),
            "judged": False,
            "judge_score": None,
            "judge_raw": "",
        }

    def _multiturn_records(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        """Return one episode record containing every judged QA turn.

        MD and SG are scored per episode by the released ``evaluate.py``
        (``multi_evaluate``/the ``md``/``sg`` aggregation): each turn is judged,
        then the episode counts as correct only when every turn is "yes". A
        single record keeps the episode's turns together for that aggregation.
        """
        doc = self.dataset[spec.split][spec.doc_id]
        preds = list(result.output or [])
        turns: list[dict[str, Any]] = []
        for index, qa in enumerate(doc.get("qa") or []):
            turns.append(
                {
                    "question": str(qa.get("question", "")),
                    "answer": str(qa.get("answer", "")),
                    "timestamp": qa.get("timestamp"),
                    "pred": str(preds[index]) if index < len(preds) else "",
                    "judged": False,
                    "judge_score": None,
                    "judge_raw": "",
                }
            )
        return {
            "kind": self.kind,
            "video": doc.get("video"),
            "episode": True,
            "qa": turns,
        }

    def _proactive_alerting_record(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        doc = self.dataset[spec.split][spec.doc_id]
        output = result.output or {}
        return {
            "kind": "pa",
            "video": doc.get("video"),
            "question": str(doc.get("question", "")),
            "answer": [float(value) for value in (doc.get("answer") or [])],
            "pred": [float(value) for value in (output.get("pred") or [])],
        }

    def _proactive_turntaking_record(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        doc = self.dataset[spec.split][spec.doc_id]
        output = result.output or {}
        return {
            "kind": "pt",
            "video": doc.get("video"),
            "conversation": list(doc.get("conversation") or []),
            "pred": str(output.get("pred", "")),
        }


class OmniMMISandbox(BaseSandbox):
    def __init__(self, task: OmniMMITask, spec: SandboxSpec, model: str) -> None:
        super().__init__(spec)
        self._task = task
        self._model = model
        self.kind = task.kind
        self._doc: dict[str, Any] = {}
        self._preds: list[str] = []
        self._qa_index = 0
        self._single_pred = ""
        self._single_done = False

        self._stream_time = 0.0
        self._stream_end = 0.0
        self._stream_started = False
        self._stream_source: str | None = None
        self._stream_times: list[float] = []
        self._prefix_segments: list[str] = []
        self._prefix_end = 0
        self._prefix_path: str | None = None

    async def _prepare(self) -> None:
        self._doc = self._task.dataset[self.spec.split][self.spec.doc_id]

    def _generation(self) -> dict[str, Any]:
        return copy.deepcopy(self._task.config.generation_kwargs or {})

    async def _source(self, filename: str) -> str:
        return await asyncio.to_thread(self._task.media.source_path, self._task.media_dir, filename)

    async def _clip(self, source: str, start: float, end: float) -> str:
        return await asyncio.to_thread(
            self._task.media.clip, source, start, end, media_dir=self._task.media_dir
        )

    async def _segment(self, source: str, start: float, end: float) -> str:
        return await asyncio.to_thread(
            self._task.media.segment, source, start, end, media_dir=self._task.media_dir
        )

    async def _prefix(self, source: str, end: float, segments: list[str]) -> str:
        return await asyncio.to_thread(
            self._task.media.prefix, source, end, segments, media_dir=self._task.media_dir
        )

    async def _duration(self, source: str) -> float:
        return await asyncio.to_thread(self._task.media.video_length_seconds, source)

    def _query_margin_sec(self) -> float:
        frame_fps = float(self._task._option("frame_fps", 1))
        margin_frames = float(self._task._option("query_margin_frames", 5))
        return margin_frames / frame_fps

    def _conversation_query(self) -> str:
        query = ""
        for turn in self._doc.get("conversation") or []:
            for key, value in turn.items():
                query += f"{key}\n{value}\n"
        return query

    def _request(self, clip: str | None, text: str, *, suffix: str) -> ModelRequest:
        visuals = [clip] if clip else []
        messages = ConfigurableMessagesTask._build_user_turn(visuals, text)
        return ModelRequest(
            request_id=f"{self.sandbox_id}:{suffix}",
            sandbox_id=self.sandbox_id,
            model=self._model,
            payload={"messages": messages},
            generation=self._generation(),
            capability="chat",
            metadata={"kind": self.kind},
        )

    async def _next_request(self) -> ModelRequest | None:
        if self.kind in ("ap", "si"):
            return await self._single_request()
        if self.kind in _MULTITURN_KINDS:
            return await self._multiturn_request()
        if self.kind == "pa":
            return await self._proactive_alerting_request()
        return await self._proactive_turntaking_request()

    async def _single_request(self) -> ModelRequest | None:
        if self._single_done:
            return None
        source = await self._source(str(self._doc["video"]))
        if self.kind == "ap":
            duration = await self._duration(source)
            query_time = max(0.0, duration - self._query_margin_sec())
            question = str(self._doc["question"])
            vocab = self._doc.get("vocab") or []
            text = (
                f"{question}, Please select the next step from the provided "
                f"vocabulary list: {vocab}."
            )
        else:
            query_time = float(self._doc["timestamp"])
            text = str(self._doc["question"])
        clip = await self._clip(source, 0, query_time)
        return self._request(clip, text, suffix="0")

    async def _multiturn_request(self) -> ModelRequest | None:
        qas = list(self._doc.get("qa") or [])
        if self._qa_index >= len(qas):
            return None
        qa = qas[self._qa_index]
        start, end = _parse_span(qa["timestamp"])
        query_time = (start + end) / 2
        if self.kind == "md":
            question = str(qa["question"])
            if self._qa_index != 0 and "##ANSWER##" in question:
                prior = self._preds[self._qa_index - 1] if self._qa_index - 1 < len(self._preds) else ""
                question = question.replace("##ANSWER##", prior)
            text = question
        else:
            text = ""
            for index in range(self._qa_index):
                prior = self._preds[index] if index < len(self._preds) else ""
                text += f"user\n{qas[index]['question']}\nassistant\n{prior}\n"
            text += f"user\n{qa['question']}\nassistant\n"
        source = await self._source(_clip_name(self._doc["video"], end))
        clip = await self._clip(source, 0, query_time)
        return self._request(clip, text, suffix=f"qa{self._qa_index}")

    async def _proactive_alerting_request(self) -> ModelRequest | None:
        if self._stream_source is None:
            self._stream_source = await self._source(str(self._doc["video"]))
        if not self._stream_started:
            duration = await self._duration(self._stream_source)
            interval = float(self._task._option("proactive_interval", 1))
            self._stream_end = duration
            self._stream_time = min(interval, duration) if duration > 0 else 0.0
            self._stream_started = True
        # Only the newly appended tail segment is encoded; the visible prefix is
        # the stream-copy concat of previously encoded segments, so polling never
        # re-encodes the full prefix. Boundaries are integer seconds, matching
        # the released frame-stepped cadence and the recorder's response times.
        start = int(self._prefix_end)
        end = int(self._stream_time)
        if end <= start:
            end = start + 1
        tail = await self._segment(self._stream_source, start, end)
        self._prefix_segments.append(tail)
        self._prefix_end = end
        self._prefix_path = await self._prefix(
            self._stream_source, end, self._prefix_segments
        )
        text = PROACTIVE_ALERT_TEMPLATE.format(question=self._doc["question"])
        return self._request(self._prefix_path, text, suffix=f"pa{int(self._stream_time)}")

    async def _proactive_turntaking_request(self) -> ModelRequest | None:
        if self._single_done:
            return None
        source = await self._source(str(self._doc["video"]))
        duration = await self._duration(source)
        query_time = max(0.0, duration - self._query_margin_sec())
        clip = await self._clip(source, 0, query_time)
        return self._request(clip, self._conversation_query(), suffix="pt")

    async def _apply_response(self, response: ModelResponse) -> None:
        if response.error is not None:
            self._state = SandboxState.FAILED
            return
        text = str(response.output or "")
        if self.kind in ("ap", "si"):
            self._single_pred = text.strip()
            self._single_done = True
        elif self.kind in _MULTITURN_KINDS:
            self._preds.append(text.strip())
            self._qa_index += 1
        elif self.kind == "pa":
            self._apply_proactive_alerting(text)
        else:
            self._single_pred = text
            self._single_done = True

    def _apply_proactive_alerting(self, text: str) -> None:
        stripped = text.strip()
        if stripped and stripped.upper() != "SILENT":
            self._stream_times.append(self._stream_time)
        interval = float(self._task._option("proactive_interval", 1))
        self._stream_time += interval

    def _done(self) -> bool:
        if self.kind in ("ap", "si", "pt"):
            return self._single_done
        if self.kind in _MULTITURN_KINDS:
            return self._qa_index >= len(self._doc.get("qa") or [])
        return self._stream_started and self._stream_time > self._stream_end

    def _result(self) -> SandboxResult:
        if self.kind == "pa":
            output: Any = {"pred": list(self._stream_times)}
        elif self.kind == "pt":
            output = {"pred": self._single_pred}
        elif self.kind in _MULTITURN_KINDS:
            output = list(self._preds)
        else:
            output = self._single_pred
        return SandboxResult(
            output=output,
            error=None,
            metadata={"kind": self.kind},
            state=self._state,
        )


class OmniMMIResultProcessor(ResultProcessor):
    """Optional semantic judge for AP/SI/MD/SG records.

    PA and PT are scored deterministically and are never judged. Without a
    ``judge_client`` this is a pass-through; unjudged QA records are excluded
    from the accuracy denominator rather than scored as zero. With a judge
    backend, each AP/SI question or each MD/SG episode turn gains the official
    yes/no ``judge_score`` (1.0/0.0) and an integer ``judge_score_value``.
    """

    async def process(self, samples: list[ProcessedSample]) -> list[dict[str, Any]]:
        payloads: list[dict[str, Any]] = []
        for sample in samples:
            metrics = dict(sample.metrics or {})
            record = metrics.get(OMNIMMI_QA_METRIC)
            if record is not None and self.judge_client is not None:
                metrics[OMNIMMI_QA_METRIC] = await self._judge_record(record)
            payloads.append(metrics)
        return payloads

    async def _judge_record(self, record: dict[str, Any]) -> dict[str, Any]:
        if record.get("episode"):
            record["qa"] = [await self._judge(turn) for turn in record.get("qa") or []]
            return record
        return await self._judge(record)

    async def _judge(self, record: dict[str, Any]) -> dict[str, Any]:
        prompt = JUDGE_PROMPT.format(
            question=record.get("question", ""),
            answer=record.get("answer", ""),
            pred=record.get("pred", ""),
        )
        request = ModelRequest(
            request_id=f"judge:{record.get('video')}",
            sandbox_id="omnimmi-judge",
            model="",
            payload={
                "messages": [
                    {"role": "system", "content": JUDGE_INSTRUCTION},
                    {"role": "user", "content": prompt},
                ]
            },
            generation={"temperature": 0, "max_tokens": 64},
            capability="chat",
        )
        response = await self.judge_client.execute(request)
        if response.error is not None or response.output is None:
            record["judge_raw"] = ""
            record["judge_error"] = response.error
            return record
        raw = str(response.output)
        record["judge_raw"] = raw
        try:
            parsed = ast.literal_eval(raw)
            verdict = str(parsed["pred"]).strip().lower()
            value = int(float(parsed["score"]))
        except (ValueError, SyntaxError, KeyError, TypeError):
            record["judge_error"] = "unparsable_judge_response"
            return record
        record["judged"] = True
        record["judge_score"] = 1.0 if "yes" in verdict else 0.0
        record["judge_score_value"] = value
        return record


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
    "MEDIA_DIR_BY_KIND",
    "OMNIMMI_PA_METRIC",
    "OMNIMMI_PT_METRIC",
    "OMNIMMI_QA_METRIC",
    "OmniMMIResultProcessor",
    "OmniMMISandbox",
    "OmniMMITask",
    "omnimmi_doc_to_target",
    "omnimmi_doc_to_text",
    "omnimmi_doc_to_visual",
    "omnimmi_process_results",
    "omnimmi_proactive_alerting_score",
    "omnimmi_proactive_turntaking_score",
    "omnimmi_qa_acc",
]
