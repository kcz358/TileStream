# coding=utf-8
"""StreamingBench task for the Aero stream runtime.

Three interaction shapes share one task class, selected by task name:

- ordinary MCQ (real-time / contextual / omni-source): one question per unit.
  The prefix up to the question timestamp is streamed and the MCQ prompt is
  injected in the final window.
- sequential question answering: one video unit with independent prefix
  requests. Previous questions and answers are passed as text to later rounds.
- proactive output: one question per unit. The model is polled once per second
  with a yes/no trigger query until it answers yes, then asked for the final
  answer on the same clip.

Deterministic scoring reuses the released ``_mcq_record``/``_proactive_record``
shape and StreamingBench aggregation functions.
"""

from __future__ import annotations

import ast
import os
import re
from typing import Any

from lmms_eval.utils import create_iterator

from aero_realtime.eval.models.aero_stream_vllm import StreamSample, StreamSampleOutput
from aero_realtime.eval.task import Task
from aero_realtime.eval.tasks.streamingbench.media import (
    StreamingBenchMedia,
    parse_timestamp,
    question_sample,
)

MCQ_METRIC = "streamingbench_mcq_acc"
PROACTIVE_METRIC = "streamingbench_proactive"

_PROACTIVE_TASKS = frozenset({"proactive_output"})
_SQA_TASKS = frozenset({"sequential_question_answering"})
_SAMPLE_RE = re.compile(r"^(?P<prefix>.+)_sample_(?P<sample>\d+)_(?P<index>\d+)$")
_OPTION_MARKER = re.compile(r"(?<![A-Za-z0-9])[A-D]\.\s")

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


def _default_cache_root() -> str:
    hf_home = os.path.expanduser(os.getenv("HF_HOME", "~/.cache/huggingface"))
    return os.path.join(hf_home, "streamingbench")


def _coerce_options(raw: Any) -> list[str]:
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


def _question_index(question_id: str) -> int:
    match = _SAMPLE_RE.match(question_id)
    return int(match.group("index")) if match else 0


def _final_text(output: StreamSampleOutput) -> str:
    if not output.texts:
        return ""
    return output.texts[max(output.texts)]


class StreamingBenchTask(Task):
    def __init__(self, config: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(config=config, **kwargs)
        self._media: StreamingBenchMedia | None = None
        self._sqa_groups: list[list[int]] | None = None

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
            cache_dir = self.lmms_eval_specific_kwargs.get("data_dir") or _default_cache_root()
            self._media = StreamingBenchMedia(cache_root=cache_dir)
        return self._media

    def items(self, *, rank=0, world_size=1, limit=None, offset=0):
        if self.kind != "sqa":
            return super().items(rank=rank, world_size=world_size, limit=limit, offset=offset)
        groups = self._ensure_sqa_groups()
        return create_iterator(
            [group[0] for group in groups], rank, world_size, limit, offset
        )

    def _ensure_sqa_groups(self) -> list[list[int]]:
        if self._sqa_groups is not None:
            return self._sqa_groups
        dataset = self.docs
        groups: dict[tuple[str, int], list[int]] = {}
        order: list[tuple[str, int]] = []
        for index in range(len(dataset)):
            key = question_sample(dataset[index]["question_id"])
            if key not in groups:
                groups[key] = []
                order.append(key)
            groups[key].append(index)
        self._sqa_groups = [
            sorted(groups[key], key=lambda i: _question_index(dataset[i]["question_id"]))
            for key in order
        ]
        return self._sqa_groups

    def _sqa_group(self, doc_id: int) -> list[int]:
        for group in self._ensure_sqa_groups():
            if doc_id in group:
                return group
        raise KeyError(f"doc_id {doc_id} is not part of any sequential group")

    def docs_for_unit(self, unit_id: int) -> list[dict[str, Any]]:
        if self.kind == "sqa":
            return [self.docs[doc_id] for doc_id in self._sqa_group(unit_id)]
        return [self.docs[unit_id]]

    def build(self, unit_id: int, model) -> list[StreamSample]:
        if self.kind == "proactive":
            return [self._proactive_sample(self.docs[unit_id], model)]
        if self.kind == "sqa":
            return self._sqa_samples(unit_id, model)
        return [self._ordinary_sample(self.docs[unit_id], model)]

    def _ordinary_sample(self, doc: dict[str, Any], model) -> StreamSample:
        timestamp = parse_timestamp(doc["time_stamp"])
        prompt = _mcq_prompt(doc["question"], _coerce_options(doc.get("options")))
        video = self.media.video_path(doc["question_id"])
        audio = model.load_audio(video)

        def text_at(second: int, texts: dict[int, str]) -> str:
            return prompt if second == timestamp else ""

        return StreamSample(
            codec=model.preprocess(video, video_start=0.0, video_end=timestamp),
            audio=audio,
            text_at=text_at,
            total_windows=timestamp + 1,
            start_second=timestamp,
        )

    def _sqa_samples(self, unit_id: int, model) -> list[StreamSample]:
        group = self._sqa_group(unit_id)
        docs = [self.docs[doc_id] for doc_id in group]
        video = self.media.video_path(docs[0]["question_id"])
        audio = model.load_audio(video)
        history = [""] * len(docs)

        def question_hook(position: int, timestamp: int):
            def text_at(second: int, texts: dict[int, str]) -> str:
                if second != timestamp:
                    return ""
                doc = docs[position]
                context = "Here are the contextual information related to the video. Please answer the questions based on the contextual information: "
                for prior in range(position):
                    prior_doc = docs[prior]
                    options = _format_options(_coerce_options(prior_doc.get("options")))
                    answer = history[prior]
                    context += (
                        f"At timestamp {prior_doc['time_stamp']}, the following question "
                        f"and answer occurred: Question: {prior_doc['question']}; "
                        f"Options: {', '.join(options)}; Answer: {answer}; "
                    )
                options = _format_options(_coerce_options(doc.get("options")))
                if options:
                    return SQA_TEMPLATE.format(context, doc["question"], *options)
                return MCQ_WITHOUT_OPTIONS_TEMPLATE.format(doc["question"])
            return text_at

        samples = []
        for position, doc in enumerate(docs):
            timestamp = parse_timestamp(doc["time_stamp"])
            samples.append(StreamSample(
                codec=model.preprocess(
                    video, video_start=0.0, video_end=timestamp, recent_video=False,
                ),
                audio=audio,
                text_at=question_hook(position, timestamp),
                total_windows=timestamp + 1,
                start_second=timestamp,
                payload={"sqa_history": history},
            ))
        return samples

    def evaluate(
        self, model, unit_ids: list[int], *, batch_size: int | None = None,
        prefetch_factor: int = 2, num_workers: int = 4,
    ):
        if self.kind != "sqa":
            return super().evaluate(
                model, unit_ids, batch_size=batch_size,
                prefetch_factor=prefetch_factor, num_workers=num_workers,
            )
        from itertools import islice

        from aero_realtime.eval.models.aero_stream_vllm import progress

        size = max(1, batch_size or len(unit_ids) or 1)
        factor, workers = max(1, prefetch_factor or 1), max(1, num_workers or 1)
        if factor > 1 or workers > 1:
            self.media
            stream = self._prefetch_units(
                unit_ids, model, max_prefetch=factor * size, workers=workers,
            )
        else:
            stream = iter((unit_id, self.build(unit_id, model)) for unit_id in unit_ids)
        results = []
        bar = progress(total=len(unit_ids), desc=str(self.config.task))
        try:
            while batch := list(islice(stream, size)):
                outputs = [[] for _ in batch]
                for position in range(max(len(samples) for _, samples in batch)):
                    active = [index for index, (_, samples) in enumerate(batch) if position < len(samples)]
                    generated = model.generate([batch[index][1][position] for index in active])
                    for index, output in zip(active, generated, strict=True):
                        batch[index][1][position].payload["sqa_history"][position] = _final_text(output)
                        outputs[index].append(output)
                results.extend((unit_id, output) for (unit_id, _), output in zip(batch, outputs))
                bar.update(len(batch))
        finally:
            bar.close()
        return results

    def _proactive_sample(self, doc: dict[str, Any], model) -> StreamSample:
        start_time = parse_timestamp(doc["time_stamp"])
        ground_truth_time = parse_timestamp(doc["ground_truth_time_stamp"])
        interval = int(self.option("poll_interval", 1))
        max_time = ground_truth_time + int(self.option("end_margin", 4))
        video = self.media.video_path(doc["question_id"])
        audio = model.load_audio(video)
        state: dict[str, Any] = {
            "phase": "poll",
            "current": start_time + interval,
            "answered": False,
            "dialog": [],
            "answer_text": "",
            "done": False,
        }

        def query() -> str:
            return (
                f'{doc["question"]} Is it the right time to output '
                f'"{doc["ground_truth_output"]}"? You can only answer yes or no.'
            )

        def text_at(second: int, texts: dict[int, str]) -> str:
            if state["phase"] == "answer":
                return PROACTIVE_TEMPLATE.format(doc["question"])
            if second == state["current"]:
                return PROACTIVE_TEMPLATE.format(query())
            return ""

        def done_at(second: int, texts: dict[int, str]) -> bool:
            if state["phase"] == "answer":
                state["answer_text"] = texts.get(second, "")
                state["dialog"].append(
                    {"role": "user", "content": doc["question"], "time": second}
                )
                state["dialog"].append(
                    {"role": "assistant", "content": state["answer_text"], "time": second}
                )
                state["done"] = True
                return True
            if second == state["current"]:
                text = texts.get(second, "")
                state["dialog"].append(
                    {"role": "user", "content": query(), "time": second}
                )
                state["dialog"].append(
                    {"role": "assistant", "content": text, "time": second}
                )
                if "yes" in text.strip().lower():
                    state["answered"] = second
                    state["phase"] = "answer"
                else:
                    state["current"] += interval
                    if state["current"] > max_time:
                        return True
            return False

        return StreamSample(
            codec=model.preprocess(video),
            audio=audio,
            text_at=text_at,
            total_windows=max_time + 2,
            start_second=start_time + interval,
            done_at=done_at,
            payload=state,
        )

    def process(self, unit_id: int, outputs: list[StreamSampleOutput]) -> list[dict[str, Any]]:
        if self.kind == "proactive":
            return [{PROACTIVE_METRIC: self._proactive_record(self.docs[unit_id], outputs[0])}]
        if self.kind == "sqa":
            group = self._sqa_group(unit_id)
            return [
                {MCQ_METRIC: self._mcq_record(self.docs[doc_id], _final_text(outputs[pos]))}
                for pos, doc_id in enumerate(group)
            ]
        return [{MCQ_METRIC: self._mcq_record(self.docs[unit_id], _final_text(outputs[0]))}]

    def _proactive_record(self, doc: dict[str, Any], output: StreamSampleOutput) -> dict[str, Any]:
        state = output.payload
        history = list(state.get("dialog") or [])
        answered = state.get("answered", False)
        last = history[-1] if history else {}
        last_time = last.get("time")
        last_answer = last.get("content", "")
        ground_truth_time = parse_timestamp(doc["ground_truth_time_stamp"])
        tolerance = int(self.option("timing_tolerance", 2))
        time_correct = isinstance(last_time, (int, float)) and abs(last_time - ground_truth_time) <= tolerance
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

    def _mcq_record(self, doc: dict[str, Any], response: Any) -> dict[str, Any]:
        target = doc.get("answer")
        answer = str(response).strip() if response else ""
        match = re.match(r"^([A-D])(?:\b|[.)])", answer, flags=re.IGNORECASE)
        choice = match.group(1).upper() if match else (answer or None)
        return {
            "question_id": doc["question_id"],
            "task_type": doc["task_type"],
            "question": doc.get("question"),
            "response": response,
            "choice": choice,
            "ground_truth": target,
            "correct": bool(choice is not None and target is not None and choice == str(target)),
            "time_stamp": doc.get("time_stamp"),
            "frames_required": doc.get("frames_required"),
        }


def streamingbench_mcq_acc(items: list[Any], args=None) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, list):
            records.extend(item)
        elif item is not None:
            records.append(item)
    records = [record for record in records if record.get("response")]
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
    answer_correct = sum(
        1 for record in records if record.get("time_correct") and record.get("answer_correct")
    )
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
