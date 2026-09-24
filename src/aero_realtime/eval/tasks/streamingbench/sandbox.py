# coding=utf-8
"""StreamingBench task and sandboxes.

Five released subtasks share one sandbox class:

- ordinary timestamped MCQ (real-time visual understanding, contextual
  understanding, omni-source understanding): one question per sandbox;
- sequential question answering: one video sequence per sandbox, accumulating
  the model-visible prior question/answer history in the prompt;
- proactive output: one question per sandbox, polling a prefix clip until the
  model triggers, then issuing the official answer request on the same clip.

The tested model only ever sees video up to the current simulated time. The
released proactive yes/no prompt does include the target phrase, which the
official benchmark sanctions; the ground-truth timestamp is used only after
interaction during result processing.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import os
import re
from typing import Any

from lmms_eval.api.task import ConfigurableMessagesTask
from lmms_eval.utils import create_iterator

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
from aero_realtime.eval.tasks.streamingbench.media import (
    StreamingBenchMedia,
    parse_timestamp,
    question_sample,
)

MCQ_TEMPLATE = """You are an advanced video question-answering AI assistant. You have been provided with some frames from the video and a multiple-choice question related to the video. Your task is to carefully analyze the video and provide the best answer to question, choosing from the four options provided. Respond with only the letter (A, B, C, or D) of the correct option.

Question: {}

Options:
{}
{}
{}
{}"""

MCQ_WITHOUT_OPTIONS_TEMPLATE = """You are an advanced video question-answering AI assistant. You have been provided with a video and a question related to the video. Your task is to carefully analyze the video and provide the answer to the question. 

Question: {}"""

SQA_TEMPLATE = """You are an advanced video question-answering AI assistant. You have been provided with a video and a multiple-choice question related to the video. Your task is to carefully analyze the video and the provided context to answer the question, choosing from the four options provided. Respond with only the letter (A, B, C, or D) of the correct option.

{}

Here is the question. Answer it and don't confuse it with the previous conversation.
Question: {}

Options:
{}
{}
{}
{}

The best option is:"""

PROACTIVE_TEMPLATE = '''You are an advanced image question-answering AI assistant. You have been provided with images and a question related to the images. Your task is to carefully analyze the images and provide the answer to the question. You need to carefully confirm whether the images content meet the conditions of the question, and then output the correct content.

Question: {}

The answer is:
'''

PROACTIVE_METRIC = "streamingbench_proactive"
MCQ_METRIC = "streamingbench_mcq_acc"

_PROACTIVE_TASKS = frozenset({"proactive_output"})
_SQA_TASKS = frozenset({"sequential_question_answering"})
_SAMPLE_RE = re.compile(r"^(?P<prefix>.+)_sample_(?P<sample>\d+)_(?P<index>\d+)$")
_OPTION_MARKER = re.compile(r"(?<![A-Za-z0-9])[A-D]\.\s")


def _coerce_options(raw: Any) -> list[str]:
    """Parse the released ``options`` field into four labeled choices when possible."""
    if isinstance(raw, (list, tuple)):
        value: list[str] | None = [str(item) for item in raw]
    else:
        try:
            parsed = ast.literal_eval(str(raw).strip())
        except (ValueError, SyntaxError):
            parsed = None
        value = [str(item) for item in parsed] if isinstance(parsed, (list, tuple)) else None
    if value is not None and len(value) == 4:
        return value

    return _split_options(" ".join(value) if value is not None else str(raw))


def _split_options(text: str) -> list[str]:
    matches = list(_OPTION_MARKER.finditer(text))
    if len(matches) < 2:
        return []
    options: list[str] = []
    for index, match in enumerate(matches):
        stop = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        options.append(text[match.start() : stop].strip().rstrip(","))
    return options[:4]


def _format_options(options: list[str]) -> list[str]:
    if not options:
        return []
    if options[0].startswith("A."):
        return options
    return [f"{chr(65 + index)}. {option}" for index, option in enumerate(options[:4])]


def _mcq_prompt(question: str, options: list[str]) -> str:
    options = _format_options(options)
    if options:
        return MCQ_TEMPLATE.format(question, *options) + "\n\nThe best option is:"
    return MCQ_WITHOUT_OPTIONS_TEMPLATE.format(question) + "\n\nAnswer:"


def _extract_choice(response: Any) -> str | None:
    """Lenient first-character match (the official scorer compares the full string)."""
    if response is None:
        return None
    text = str(response)
    return text[0] if text else None


def _default_cache_root() -> str:
    hf_home = os.path.expanduser(os.getenv("HF_HOME", "~/.cache/huggingface"))
    return os.path.join(hf_home, "streamingbench")


def _sample_key(question_id: str) -> tuple[str, int]:
    return question_sample(question_id)


def _question_index(question_id: str) -> int:
    match = _SAMPLE_RE.match(question_id)
    return int(match.group("index")) if match else 0


class StreamingBenchTask(SandboxTask):
    def __init__(self, config: dict[str, Any]) -> None:
        task_config = dict(config)
        task_config.pop("class", None)
        super().__init__(config=task_config)
        task_kwargs = dict(self.lmms_eval_specific_kwargs or {})
        self._sandbox_config = dict(task_kwargs.pop("sandbox", {}))
        self.lmms_eval_specific_kwargs = task_kwargs
        self._media: StreamingBenchMedia | None = None
        self._sqa_groups: list[list[int]] | None = None

    @property
    def sandbox_config(self) -> dict[str, Any]:
        return dict(self._sandbox_config)

    @property
    def kind(self) -> str:
        name = str(self.config.task or "")
        if name in _PROACTIVE_TASKS:
            return "proactive"
        if name in _SQA_TASKS:
            return "sqa"
        return "ordinary"

    @property
    def media(self) -> StreamingBenchMedia:
        if self._media is None:
            cache_dir = self._sandbox_config.get("cache_dir") or self.lmms_eval_specific_kwargs.get("data_dir") or _default_cache_root()
            self._media = StreamingBenchMedia(cache_root=cache_dir)
        return self._media

    def configure_sandbox(
        self,
        *,
        model: str | None = None,
        data_dir: str | None = None,
    ) -> None:
        if model is not None:
            self._sandbox_config["model"] = model
        if data_dir is not None:
            self.lmms_eval_specific_kwargs["data_dir"] = data_dir
            self._media = None

    def _option(self, key: str, default: Any) -> Any:
        value = self._sandbox_config.get(key)
        return default if value is None else value

    def _ensure_sqa_groups(self) -> list[list[int]]:
        """Group sequential rows by video, ordered by question index."""
        if self._sqa_groups is not None:
            return self._sqa_groups
        split = self.config.test_split if self.has_test_docs() else self.config.validation_split
        dataset = self.dataset[split]
        groups: dict[tuple[str, int], list[int]] = {}
        order: list[tuple[str, int]] = []
        for index in range(len(dataset)):
            key = _sample_key(dataset[index]["question_id"])
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(index)
        self._sqa_groups = [
            sorted(groups[key], key=lambda i: _question_index(dataset[i]["question_id"])) for key in order
        ]
        return self._sqa_groups

    def _sqa_group(self, doc_id: int) -> list[int]:
        for group in self._ensure_sqa_groups():
            if doc_id in group:
                return group
        raise KeyError(f"doc_id {doc_id} is not part of any sequential group")

    def sandbox_specs(
        self,
        *,
        rank: int = 0,
        world_size: int = 1,
        limit: int | None = None,
        offset: int = 0,
    ):
        if self.kind != "sqa":
            yield from super().sandbox_specs(rank=rank, world_size=world_size, limit=limit, offset=offset)
            return
        split = self.config.test_split if self.has_test_docs() else self.config.validation_split
        groups = self._ensure_sqa_groups()
        for group_index in create_iterator(range(len(groups)), rank, world_size, limit, offset):
            doc_id = groups[group_index][0]
            yield SandboxSpec(
                sandbox_id=f"{self.config.task}:{split}:group{group_index}",
                doc_id=doc_id,
                split=split,
            )

    async def create_sandbox(self, spec: SandboxSpec) -> Sandbox:
        model = self._sandbox_config.get("model")
        if not model:
            raise ValueError("StreamingBenchTask requires sandbox.model")
        return StreamingBenchSandbox(self, spec, model)

    def process_sandbox_result(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        kind = self.kind
        if kind == "proactive":
            return {PROACTIVE_METRIC: self._proactive_record(spec, result)}
        if kind == "sqa":
            return {MCQ_METRIC: self._sqa_records(spec, result)}
        return {MCQ_METRIC: self._ordinary_record(spec, result)}

    def _proactive_record(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        doc = self.dataset[spec.split][spec.doc_id]
        output = result.output or {}
        history = list(output.get("dialog_history") or [])
        answered = output.get("answered", False)
        last = history[-1] if history else {}
        last_time = last.get("time")
        last_answer = last.get("content", "")
        ground_truth_time = parse_timestamp(doc["ground_truth_time_stamp"])
        tolerance = int(self._option("timing_tolerance", 2))
        time_correct = isinstance(last_time, (int, float)) and abs(last_time - ground_truth_time) <= tolerance
        # Official count.py only credits the answer inside the timing branch, so
        # answer_accuracy can never exceed time_accuracy.
        answer_correct = time_correct and str(doc.get("ground_truth_output", "")) in str(last_answer)
        return {
            "question_id": doc["question_id"],
            "task_type": doc["task_type"],
            "answered": answered,
            "trigger_time": answered,
            "answer": last_answer,
            "ground_truth_output": doc.get("ground_truth_output"),
            "ground_truth_time": ground_truth_time,
            "time_correct": bool(time_correct),
            "answer_correct": bool(answer_correct),
            "dialog_history": history,
        }

    def _ordinary_record(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        doc = self.dataset[spec.split][spec.doc_id]
        response = result.output
        return self._mcq_record(doc, response)

    def _sqa_records(self, spec: SandboxSpec, result: SandboxResult) -> list[dict[str, Any]]:
        group = self._sqa_group(spec.doc_id)
        responses = list(result.output or [])
        records = []
        for position, doc_id in enumerate(group):
            doc = self.dataset[spec.split][doc_id]
            response = responses[position] if position < len(responses) else None
            records.append(self._mcq_record(doc, response))
        return records

    def _mcq_record(self, doc: dict[str, Any], response: Any) -> dict[str, Any]:
        target = doc.get("answer")
        choice = _extract_choice(response)
        return {
            "question_id": doc["question_id"],
            "task_type": doc["task_type"],
            "question": doc.get("question"),
            "response": response,
            "choice": choice,
            "ground_truth": target,
            "correct": bool(choice is not None and target is not None and choice == str(target).strip()),
            "time_stamp": doc.get("time_stamp"),
            "frames_required": doc.get("frames_required"),
        }


class StreamingBenchSandbox(BaseSandbox):
    def __init__(self, task: StreamingBenchTask, spec: SandboxSpec, model: str) -> None:
        super().__init__(spec)
        self._task = task
        self._model = model
        self.kind = task.kind
        self._video_path: str | None = None

        # ordinary
        self._responded = False

        # sequential
        self._group: list[int] = []
        self._position = 0
        self._context = ""
        self._responses: list[str] = []

        # proactive
        self._start_time = 0
        self._current_time = 0
        self._max_time = 0
        self._answered: int | bool = False
        self._dialog: list[dict[str, Any]] = []
        self._phase = "poll"

    async def _prepare(self) -> None:
        dataset = self._task.dataset[self.spec.split]
        doc = dataset[self.spec.doc_id]
        if self.kind == "sqa":
            self._group = self._task._sqa_group(self.spec.doc_id)
            doc = dataset[self._group[0]]
        self._video_path = await asyncio.to_thread(self._task.media.video_path, doc["question_id"])
        if self.kind == "proactive":
            self._start_time = parse_timestamp(doc["time_stamp"])
            ground_truth_time = parse_timestamp(doc["ground_truth_time_stamp"])
            self._max_time = ground_truth_time + int(self._task._option("end_margin", 4))
            self._current_time = self._start_time + int(self._task._option("poll_interval", 1))

    def _generation(self) -> dict[str, Any]:
        return copy.deepcopy(self._task.config.generation_kwargs or {})

    def _request(self, clip: str | None, prompt: str) -> ModelRequest:
        visuals = [clip] if clip else []
        messages = ConfigurableMessagesTask._build_user_turn(visuals, prompt)
        return ModelRequest(
            request_id=self._request_id(),
            sandbox_id=self.sandbox_id,
            model=self._model,
            payload={"messages": messages},
            generation=self._generation(),
            capability="chat",
            metadata={"kind": self.kind},
        )

    async def _clip(self, start: int | float, end: int | float) -> str:
        return await asyncio.to_thread(self._task.media.clip, self._video_path, start, end)

    async def _next_request(self) -> ModelRequest | None:
        if self.kind == "proactive":
            return await self._proactive_request()
        if self.kind == "sqa":
            return await self._sqa_request()
        return await self._ordinary_request()

    async def _ordinary_request(self) -> ModelRequest | None:
        if self._responded:
            return None
        doc = self._task.dataset[self.spec.split][self.spec.doc_id]
        timestamp = parse_timestamp(doc["time_stamp"])
        context_time = int(self._task._option("context_time", -1))
        time_start = max(0, timestamp - context_time) if context_time > 0 else 0
        clip = await self._clip(time_start, timestamp)
        prompt = _mcq_prompt(doc["question"], _coerce_options(doc.get("options")))
        return self._request(clip, prompt)

    async def _sqa_request(self) -> ModelRequest | None:
        if self._position >= len(self._group):
            return None
        doc = self._task.dataset[self.spec.split][self._group[self._position]]
        timestamp = parse_timestamp(doc["time_stamp"])
        context_time = int(self._task._option("context_time", -1))
        time_start = max(0, timestamp - context_time) if context_time > 0 else 0
        clip = await self._clip(time_start, timestamp)
        options = _format_options(_coerce_options(doc.get("options")))
        prompt = SQA_TEMPLATE.format(self._context, doc["question"], *options) if options else MCQ_WITHOUT_OPTIONS_TEMPLATE.format(doc["question"])
        return self._request(clip, prompt)

    async def _proactive_request(self) -> ModelRequest | None:
        doc = self._task.dataset[self.spec.split][self.spec.doc_id]
        if self._phase == "answer":
            clip = await self._clip(self._start_time, self._current_time)
            return self._request(clip, PROACTIVE_TEMPLATE.format(doc["question"]))
        if self._current_time > self._max_time:
            return None
        clip = await self._clip(self._start_time, self._current_time)
        query = (
            f'{doc["question"]} Is it the right time to output '
            f'"{doc["ground_truth_output"]}"? You can only answer yes or no.'
        )
        return self._request(clip, PROACTIVE_TEMPLATE.format(query))

    async def _apply_response(self, response: ModelResponse) -> None:
        if response.error is not None:
            self._state = SandboxState.FAILED
            return
        text = response.output or ""
        if self.kind == "proactive":
            self._apply_proactive(text)
        elif self.kind == "sqa":
            self._apply_sqa(text)
        else:
            self._apply_ordinary(text)

    def _apply_ordinary(self, text: str) -> None:
        self._responses = [text]
        self._responded = True

    def _apply_sqa(self, text: str) -> None:
        doc = self._task.dataset[self.spec.split][self._group[self._position]]
        self._responses.append(text)
        if not self._context:
            self._context = "Here are the contextual information related to the video. Please answer the questions based on the contextual information: "
        options = _format_options(_coerce_options(doc.get("options")))
        self._context += (
            f"At timestamp {doc['time_stamp']}, the following question and answer occurred: "
            f"Question: {doc['question']}; Options: {', '.join(options)}; Answer: {doc.get('answer')}; "
        )
        self._position += 1

    def _apply_proactive(self, text: str) -> None:
        doc = self._task.dataset[self.spec.split][self.spec.doc_id]
        if self._phase == "answer":
            self._dialog.append({"role": "user", "content": doc["question"], "time": self._current_time})
            self._dialog.append({"role": "assistant", "content": text, "time": self._current_time})
            self._phase = "done"
            return
        query = (
            f'{doc["question"]} Is it the right time to output '
            f'"{doc["ground_truth_output"]}"? You can only answer yes or no.'
        )
        self._dialog.append({"role": "user", "content": query, "time": self._current_time})
        self._dialog.append({"role": "assistant", "content": text, "time": self._current_time})
        if "yes" in text.strip().lower():
            self._answered = self._current_time
            self._phase = "answer"
        else:
            self._current_time += int(self._task._option("poll_interval", 1))

    def _done(self) -> bool:
        if self.kind == "proactive":
            if self._phase == "done":
                return True
            return self._phase == "poll" and self._current_time > self._max_time
        if self.kind == "sqa":
            return self._position >= len(self._group)
        return self._responded

    def _result(self) -> SandboxResult:
        if self.kind == "proactive":
            output: Any = {"answered": self._answered, "dialog_history": self._dialog}
        elif self.kind == "sqa":
            output = list(self._responses)
        else:
            output = next(iter(self._responses), None)
        return SandboxResult(
            output=output,
            error=None,
            metadata={"request_id": self._request_id(), "kind": self.kind},
            state=self._state,
        )

    def _request_id(self) -> str:
        if self.kind == "proactive":
            return f"{self.sandbox_id}:{self._phase}:{self._current_time}"
        if self.kind == "sqa":
            return f"{self.sandbox_id}:{self._position}"
        return f"{self.sandbox_id}:0"


class StreamingBenchResultProcessor(ResultProcessor):
    """Optional semantic answer judge for proactive outputs.

    Without a ``judge_client`` this is a pass-through: the deterministic timing
    and substring answer records computed in ``process_sandbox_result`` reach
    aggregation unchanged. With a judge backend, the proactive answer record
    gains a ``judge_answer_correct`` field, while the deterministic fields are
    preserved so official scoring is never replaced by an LLM decision.
    """

    def __init__(self, judge_client=None, *, judge_prompt: str | None = None) -> None:
        super().__init__(judge_client)
        self._judge_prompt = judge_prompt or (
            'You are a strict answer evaluator. Target phrase: "{target}". '
            'Model answer: "{answer}". Does the model answer correctly express the '
            "target phrase? Answer only yes or no."
        )

    async def process(self, samples: list[ProcessedSample]) -> list[dict[str, Any]]:
        payloads: list[dict[str, Any]] = []
        for sample in samples:
            metrics = dict(sample.metrics or {})
            record = metrics.get(PROACTIVE_METRIC)
            if record is not None and self.judge_client is not None and record.get("answered") is not False:
                metrics[PROACTIVE_METRIC] = await self._judge(record)
            payloads.append(metrics)
        return payloads

    async def _judge(self, record: dict[str, Any]) -> dict[str, Any]:
        target = str(record.get("ground_truth_output", ""))
        answer = str(record.get("answer", ""))
        if not answer:
            record["judge_answer_correct"] = False
            return record
        prompt = self._judge_prompt.format(target=target, answer=answer)
        request = ModelRequest(
            request_id=f"judge:{record.get('question_id')}",
            sandbox_id="streamingbench-judge",
            model="",
            payload={"messages": ConfigurableMessagesTask._build_user_turn([], prompt)},
            generation={"temperature": 0, "max_tokens": 8},
            capability="chat",
        )
        response = await self.judge_client.execute(request)
        if response.error is not None or response.output is None:
            record["judge_answer_correct"] = None
            record["judge_error"] = response.error
            return record
        record["judge_answer_correct"] = "yes" in str(response.output).strip().lower()
        return record


def streamingbench_mcq_acc(items: list[Any], args=None) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, list):
            records.extend(item)
        elif item is not None:
            records.append(item)
    total = len(records)
    correct = sum(1 for record in records if record.get("correct"))
    by_type: dict[str, dict[str, int]] = {}
    for record in records:
        bucket = by_type.setdefault(str(record.get("task_type")), {"total": 0, "correct": 0})
        bucket["total"] += 1
        bucket["correct"] += int(bool(record.get("correct")))
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "by_task_type": by_type,
    }


def streamingbench_proactive_acc(items: list[Any], args=None) -> dict[str, Any]:
    records = [item for item in items if isinstance(item, dict)]
    total = len(records)
    time_correct = sum(1 for record in records if record.get("time_correct"))
    # Re-apply the official timing gate so answer_accuracy <= time_accuracy.
    answer_correct = sum(1 for record in records if record.get("time_correct") and record.get("answer_correct"))
    # count.py reports the released proactive set split by task_type (the mix of
    # Proactive Output and Active Output rows).
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(str(record.get("task_type")), []).append(record)
    by_task_type: dict[str, dict[str, Any]] = {}
    for task_type, bucket in grouped.items():
        bucket_total = len(bucket)
        bucket_time = sum(1 for record in bucket if record.get("time_correct"))
        bucket_answer = sum(
            1 for record in bucket if record.get("time_correct") and record.get("answer_correct")
        )
        by_task_type[task_type] = {
            "total": bucket_total,
            "time_correct": bucket_time,
            "answer_correct": bucket_answer,
            "time_accuracy": bucket_time / bucket_total if bucket_total else 0.0,
            "answer_accuracy": bucket_answer / bucket_total if bucket_total else 0.0,
        }
    return {
        "total": total,
        "time_correct": time_correct,
        "answer_correct": answer_correct,
        "time_accuracy": time_correct / total if total else 0.0,
        "answer_accuracy": answer_correct / total if total else 0.0,
        "by_task_type": by_task_type,
    }


def streamingbench_doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs=None) -> str:
    return str(doc.get("question", ""))


def streamingbench_doc_to_target(doc: dict[str, Any]) -> str:
    return str(doc.get("answer", doc.get("ground_truth_output", "")))


def streamingbench_doc_to_visual(doc: dict[str, Any], lmms_eval_specific_kwargs=None) -> list[str]:
    return []


def streamingbench_process_results(doc: dict[str, Any], results: Any) -> dict[str, Any]:
    return {}


__all__ = [
    "MCQ_METRIC",
    "PROACTIVE_METRIC",
    "StreamingBenchResultProcessor",
    "StreamingBenchSandbox",
    "StreamingBenchTask",
    "streamingbench_doc_to_target",
    "streamingbench_doc_to_text",
    "streamingbench_doc_to_visual",
    "streamingbench_mcq_acc",
    "streamingbench_process_results",
    "streamingbench_proactive_acc",
]
