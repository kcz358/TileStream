# coding=utf-8
"""ProactiveVideoQA task and per-episode sandbox.

One annotated video/question episode per sandbox. The released evaluator walks
the video in fixed-duration chunks (default two seconds) from time zero until
the chunk containing the last ground-truth reply span::

    for start_sec in range(0, int(video_length_sec), video_chunk_sec):
        if start_sec > last_reply_end_time: break
        end_sec = min(video_length_sec, start_sec + video_chunk_sec)

For each chunk the sandbox exposes only that chunk's clip, injects the
conversation inputs whose timestamp falls in ``(start_sec, end_sec]``, and asks
the tested model to follow the released no/same/new answer-state protocol. The
tested model never receives the ground-truth answer or the judge instruction; it
may only receive the original question, the current chunk's conversation inputs,
and the previous model-emitted answer.

The sandbox returns the released prediction trajectory, and
``process_sandbox_result`` normalizes it to::

    {"question_id": "...", "model_response_list": [{"time": t, "content": ...}]}

with the benchmark-native gold turns appended for the separate judge phase. PAUC
is computed after all interaction by :class:`ProactiveVideoQAResultProcessor`
using the official ``pauc`` module and a separate judge backend; the judge never
runs inside a sandbox and its output never becomes a sandbox response.
"""

from __future__ import annotations

import asyncio
import copy
import os
from typing import Any

from lmms_eval.api.task import ConfigurableMessagesTask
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
    "Your answers can only contain video content or subtitles in additional information. Do not add your own speculation or judgement. Do not add timestamps or frame numbers in your answer."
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


class ProactiveVideoQATask(SandboxTask):
    def __init__(self, config: dict[str, Any]) -> None:
        task_config = dict(config)
        task_config.pop("class", None)
        super().__init__(config=task_config)
        task_kwargs = dict(self.lmms_eval_specific_kwargs or {})
        self._sandbox_config = dict(task_kwargs.pop("sandbox", {}))
        self.lmms_eval_specific_kwargs = task_kwargs
        self._media: ProactiveVideoQAMedia | None = None

    @property
    def sandbox_config(self) -> dict[str, Any]:
        return dict(self._sandbox_config)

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
            cache_dir = (
                self._sandbox_config.get("cache_dir")
                or self.lmms_eval_specific_kwargs.get("data_dir")
                or _default_cache_root()
            )
            archive_dir = self._sandbox_config.get("archive_dir") or self.lmms_eval_specific_kwargs.get(
                "archive_dir"
            )
            self._media = ProactiveVideoQAMedia(cache_root=cache_dir, archive_root=archive_dir)
        return self._media

    def download(self, dataset_kwargs: Any = None) -> None:
        """Load the released ``anno.json`` list for this domain.

        The released repository exposes one plain JSON list per domain rather
        than a ``datasets``-loadable configuration, so the domain's local
        annotation file is read directly from the pinned snapshot (or an
        archive-root override) instead of going through ``load_dataset``.
        """
        kwargs = dict(self.lmms_eval_specific_kwargs or {})
        sandbox = dict(kwargs.get("sandbox") or {})
        cache_dir = sandbox.get("cache_dir") or kwargs.get("data_dir") or _default_cache_root()
        archive_dir = sandbox.get("archive_dir") or kwargs.get("archive_dir")
        media = ProactiveVideoQAMedia(cache_root=cache_dir, archive_root=archive_dir)
        rows = media.load_annotations(self.domain)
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
            self._sandbox_config["archive_dir"] = archive_dir
            self._media = None

    def _option(self, key: str, default: Any) -> Any:
        value = self._sandbox_config.get(key)
        return default if value is None else value

    async def create_sandbox(self, spec: SandboxSpec) -> Sandbox:
        model = self._sandbox_config.get("model")
        if not model:
            raise ValueError("ProactiveVideoQATask requires sandbox.model")
        return ProactiveVideoQASandbox(self, spec, model)

    def process_sandbox_result(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        doc = self.dataset[spec.split][spec.doc_id]
        output = result.output or {}
        answer_turns = [
            {
                "content": str(turn.get("content", "")),
                "related_timespan": list(turn.get("related_timespan") or []),
                "reply_timespan": list(turn.get("reply_timespan") or []),
                "judge_scores": {},
            }
            for turn in (doc.get("answer") or [])
        ]
        record = {
            "question_id": output.get("question_id") or doc["question_id"],
            "model_response_list": list(output.get("model_response_list") or []),
            "video": doc.get("video"),
            "domain": self.domain,
            "question": str((doc.get("conversation") or [{}])[0].get("content", "")),
            "conversation": list(doc.get("conversation") or []),
            "answer": answer_turns,
            "duration": doc.get("duration"),
            "judged": False,
        }
        return {PROACTIVE_VIDEO_QA_METRIC: record}


class ProactiveVideoQASandbox(BaseSandbox):
    def __init__(self, task: ProactiveVideoQATask, spec: SandboxSpec, model: str) -> None:
        super().__init__(spec)
        self._task = task
        self._model = model
        self._doc: dict[str, Any] = {}
        self._video_path: str | None = None
        self._chunks: list[tuple[int, float]] = []
        self._chunk_index = 0
        self._emitted: list[dict[str, Any]] = []
        self._previous_answer = ""

    async def _prepare(self) -> None:
        dataset = self._task.dataset[self.spec.split]
        self._doc = dataset[self.spec.doc_id]
        domain = self._task.domain
        self._video_path = await asyncio.to_thread(
            self._task.media.video_path, domain, str(self._doc["video"])
        )
        video_length = self._doc.get("duration")
        if video_length is None:
            video_length = await asyncio.to_thread(
                self._task.media.video_length_seconds, self._video_path
            )
        video_length = float(video_length)
        chunk_sec = int(self._task._option("video_chunk_sec", 2))
        last_reply_end_time = float(self._doc["answer"][-1]["reply_timespan"][1])
        # Mirror the released loop exactly: fixed-duration chunks from time zero
        # that break once a chunk starts after the last ground-truth reply span.
        chunks: list[tuple[int, float]] = []
        for start_sec in range(0, int(video_length), chunk_sec):
            if start_sec > last_reply_end_time:
                break
            chunks.append((start_sec, float(min(video_length, start_sec + chunk_sec))))
        self._chunks = chunks

    def _generation(self) -> dict[str, Any]:
        return copy.deepcopy(self._task.config.generation_kwargs or {})

    def _additional_text_input(self, start_sec: float, end_sec: float) -> str:
        additional = ""
        for turn in self._doc.get("conversation") or []:
            time = float(turn.get("time", 0.0))
            if start_sec < time <= end_sec:
                additional += f"{turn.get('content', '')}\n"
        return additional

    def _prompt(self, start_sec: int, end_sec: int, is_first: bool) -> tuple[str, str]:
        original_question = str((self._doc.get("conversation") or [{}])[0].get("content", ""))
        additional = self._additional_text_input(start_sec, end_sec)
        frame_fps = self._task._option("frame_fps", 2)
        if is_first:
            template = NO_PREV_TURN_ADDITIONAL_TEXT_PROMPT if additional else NO_PREV_TURN_PROMPT
        else:
            template = PREV_TURN_ADDITIONAL_TEXT_PROMPT if additional else PREV_TURN_PROMPT
        system = template.format(
            start_sec=float(start_sec), end_sec=float(end_sec), video_fps=frame_fps
        )
        user_input = f"Question:\n{original_question}"
        if additional:
            user_input += f"\nAdditional Information:\n{additional}"
        if not is_first:
            user_input += f"\nPrevious Answer:\n{self._previous_answer}"
        return system, user_input

    async def _next_request(self) -> ModelRequest | None:
        if self._chunk_index >= len(self._chunks):
            return None
        start_sec, end_sec = self._chunks[self._chunk_index]
        clip = {"url": self._video_path, "video_start": start_sec, "video_end": end_sec}
        # The released openai_api baseline uses the first-turn prompts while no
        # answer has been emitted and the previous-turn prompts afterwards.
        system, user_input = self._prompt(start_sec, end_sec, is_first=not self._previous_answer)
        messages = [{"role": "system", "content": system}]
        messages.extend(ConfigurableMessagesTask._build_user_turn([clip], user_input))
        return ModelRequest(
            request_id=f"{self.sandbox_id}:chunk{self._chunk_index}",
            sandbox_id=self.sandbox_id,
            model=self._model,
            payload={"messages": messages},
            generation=self._generation(),
            capability="chat",
            metadata={
                "domain": self._task.domain,
                "video_span": [start_sec, end_sec],
                "streaming_decision": True,
            },
        )

    async def _apply_response(self, response: ModelResponse) -> None:
        if response.error is not None:
            self._state = SandboxState.FAILED
            return
        start_sec, end_sec = self._chunks[self._chunk_index]
        emit, content = parse_answer_state(response.output or "", self._previous_answer)
        if emit and content:
            self._emitted.append({"time": float(end_sec), "content": content})
            self._previous_answer = content
        self._chunk_index += 1

    def _done(self) -> bool:
        return self._chunk_index >= len(self._chunks)

    def _result(self) -> SandboxResult:
        return SandboxResult(
            output={
                "question_id": self._doc.get("question_id"),
                "model_response_list": list(self._emitted),
            },
            error=None,
            metadata={
                "domain": self._task.domain,
                "chunks": [list(chunk) for chunk in self._chunks],
                "num_chunks": len(self._chunks),
            },
            state=self._state,
        )


class ProactiveVideoQAResultProcessor(ResultProcessor):
    """Official PAUC judge phase over completed predictions.

    Runs after all sandbox interaction. For every completed prediction it builds
    the released judge work items, calls the separate judge backend, parses the
    scores as the official code does, and applies the late-lower-score cleanup.
    After every sample has been judged, the official global ``stat_metric`` is
    computed over all judged turns and attached to each record so aggregation
    reports the released PAUC. Without a ``judge_client`` records are marked
    unjudged and PAUC excludes them rather than flooring them.
    """

    async def process(self, samples: list[ProcessedSample]) -> list[dict[str, Any]]:
        payloads: list[dict[str, Any]] = []
        for sample in samples:
            metrics = dict(sample.metrics or {})
            record = metrics.get(PROACTIVE_VIDEO_QA_METRIC)
            if record is not None:
                metrics[PROACTIVE_VIDEO_QA_METRIC] = await self._judge_record(record)
            payloads.append(metrics)

        judged = [
            payload[PROACTIVE_VIDEO_QA_METRIC]
            for payload in payloads
            if payload.get(PROACTIVE_VIDEO_QA_METRIC, {}).get("judged")
        ]
        pauc = stat_metric(judged) if judged else None
        for payload in payloads:
            record = payload.get(PROACTIVE_VIDEO_QA_METRIC)
            if record is not None:
                record["pauc"] = dict(pauc) if pauc is not None else None
        return payloads

    async def _judge_record(self, record: dict[str, Any]) -> dict[str, Any]:
        pred_entries = assistant_entries(record)
        turns = build_turns(record, pred_entries)
        if self.judge_client is None:
            record["judged"] = False
            record["answer"] = [_turn_payload(turn) for turn in turns]
            return record

        items = build_judge_items(record, pred_entries)
        responses = await asyncio.gather(
            *(self._judge(item.question_id, item.custom_id, item.prompt) for item in items)
        )
        raw_by_id = {item.custom_id: raw for item, raw in zip(items, responses)}
        apply_judge_scores(turns, items, raw_by_id)
        cleanup_late_lower_scores(turns)
        record["judged"] = True
        record["answer"] = [_turn_payload(turn) for turn in turns]
        return record

    async def _judge(self, question_id: str, custom_id: str, prompt: str) -> str | None:
        assert self.judge_client is not None
        request = ModelRequest(
            request_id=f"judge:{custom_id}",
            sandbox_id="proactive-video-qa-judge",
            model="",
            payload={
                "messages": [
                    {"role": "system", "content": JUDGE_INSTRUCTION},
                    {"role": "user", "content": prompt},
                ]
            },
            generation={"temperature": 0, "max_tokens": 8},
            capability="chat",
            metadata={"question_id": question_id},
        )
        response = await self.judge_client.execute(request)
        if response.error is not None or response.output is None:
            return None
        return str(response.output)


def _turn_payload(turn: Any) -> dict[str, Any]:
    return {
        "content": turn.content,
        "related_timespan": list(turn.related_timespan),
        "reply_timespan": list(turn.reply_timespan),
        "preds": [list(entry) for entry in turn.preds],
        "judge_scores": dict(turn.judge_scores),
    }


def proactive_video_qa_pauc(items: list[Any], args: Any = None) -> dict[str, Any]:
    """Report PAUC over judged records with the official defaults.

    The result processor computes the global ``stat_metric`` after all samples
    are judged and attaches it to every record as ``pauc``; aggregation reuses
    that value. Records that never reached the judge are excluded, so a run
    without a judge backend reports zero judged videos rather than a floor
    value.
    """
    records: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, list):
            records.extend(record for record in item if isinstance(record, dict))
        elif isinstance(item, dict):
            records.append(item)
    for record in records:
        pauc = record.get("pauc")
        if pauc:
            stats = dict(pauc)
            stats["total"] = len(records)
            return stats
    return {"mean_auc": None, "num_videos": 0, "num_turns": 0, "total": len(records)}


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
    "ProactiveVideoQAResultProcessor",
    "ProactiveVideoQASandbox",
    "ProactiveVideoQATask",
    "parse_answer_state",
    "proactive_video_qa_doc_to_target",
    "proactive_video_qa_doc_to_text",
    "proactive_video_qa_doc_to_visual",
    "proactive_video_qa_pauc",
    "proactive_video_qa_process_results",
]
