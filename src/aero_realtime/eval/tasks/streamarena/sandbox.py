# coding=utf-8
"""StreamArena task and per-video sandbox.

One video session per sandbox, questions ordered by ``(ask_sec, qid)``. Four
released subtasks share one sandbox class and are selected by task name through
the :attr:`StreamArenaTask.kind` property:

- RTP / HR / Tool: the official multi-turn dialogue loop. Each turn exposes
  only frames up to the current question's ``ask_sec`` and replays earlier
  turns' questions and answers as history. Tool interaction stays inside the
  sandbox; external search providers are a later acceptance item, so a
  deterministic no-op tool resolver is used.
- Pro: arm the request at ``ask_sec``, advance the simulated video time up to
  ``ref_sec + proactive_window`` without ever revealing ``ref_sec`` or the
  reference answer, stay silent until the model elects to speak, and record the
  first proactive message with its video timestamps.

The tested model never receives ``ref_sec``, the reference answer, or frames
past the current simulated time. The official Pro timing gate runs in
``process_sandbox_result``; only accepted Pro samples reach the separate judge
backend attached to :class:`StreamArenaResultProcessor`.
"""

from __future__ import annotations

import asyncio
import copy
import json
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
from aero_realtime.eval.tasks.streamarena.media import (
    StreamArenaMedia,
    fmt_seconds,
    parse_time_to_seconds,
)

STREAMARENA_METRIC = "streamarena_score"

QTYPE_BY_TASK = {
    "streamarena": None,
    "streamarena_rtp": "RTP",
    "streamarena_hr": "HR",
    "streamarena_tool": "Tool",
    "streamarena_pro": "Pro",
}
QTYPE_CODE = {"RTP": "a", "HR": "b", "Tool": "d", "Pro": "e"}
QTYPE_LABEL = {
    "a": "A Real-Time Perception",
    "b": "B Historical Retrospection",
    "d": "D External Tool Use",
    "e": "E Proactive Interaction",
}
QTYPE_PUBLIC = {"a": "RTP", "b": "HR", "d": "Tool", "e": "Pro"}

# Official Pro timing window (streamarena.judge).
TTFT_BIAS_SEC = 2.0
TIMING_LOWER_SEC = -0.5
TIMING_UPPER_SEC = 2.0

FAIL_NO_REFERENCE = "<missing_reference>"
FAIL_EMPTY_MODEL_ANS = "<empty_model_answer>"
FAIL_TIMING = "<timing_violation>"
FAIL_NO_VID_TS = "<missing_vid_ts>"
FAIL_NO_ANSWER_TIME = "<missing_answer_time>"

SYSTEM_PROMPT = """\
You are a multi-turn video question answering expert. The user asks questions at different moments in the video; the full history appears in the conversation in chronological order:
  - Each user turn gives you the frames inside that segment's time window, followed by the question at that moment.
  - History assistant messages are your previous answers to earlier questions -- use them to keep context.
  - The most recent frame you see approximately equals what the user is looking at at the current question moment.

You may call tools to fetch external knowledge:
  - text_search(query): look up people / brands / models / terms / prices / news.
  - image_search_current(): recognize a visual entity in the frame at the current question moment.
You may issue multiple tool calls in parallel in one turn.

Output protocol (must be strictly followed): output only a single JSON object.
  - Still need to call tools:
      {"tool_calls": [{"name": "text_search", "args": {"query": "..."}}], "answer": ""}
  - Ready to answer:
      {"tool_calls": [], "answer": "<final answer>"}
"""

PROACTIVE_TEMPLATE = """You are an always-on streaming video assistant. The user asked you to notify them the moment a specific event happens. The frames you see are the most recent part of the stream. Decide whether the event described by the question is happening now.

Question: {question}

Reply with exactly one of the following, with no extra text:
SILENT
SPEAK: <your short notification message>
"""

TOOL_RESULTS_PROMPT = """### Tool results
{blocks}

Continue based on the above. If you can answer now, output {{"tool_calls": [], "answer": "..."}}."""

FORCE_FINAL_PROMPT = (
    'Tool-call budget reached. Do not call any more tools; output the final '
    'JSON directly: {"tool_calls": [], "answer": "..."}.'
)

JUDGE_PROMPT_TMPL = """You are an impartial judge.
Decide whether the model's prediction correctly answers the question, based on the ground-truth answer.

Be lenient on:
- Wording / phrasing / language (Chinese vs English)
- Extra explanation around the right answer
- Equivalent expressions
- Numeric formats that mean the same thing

Be strict on:
- Wrong facts, wrong names, wrong numbers, wrong yes/no.
- If the model says it cannot answer / refuses / hallucinates, mark Incorrect.

Question: {question}
Ground truth answer: {gt}
Model prediction: {pred}

Answer only with a single word: "Correct" or "Incorrect".
"""

JUDGE_PROMPT_TMPL_E = """You are an impartial judge for a proactive event-detection task.

Task setup:
- The user asked the model to notify them when a SPECIFIC event happens.
- Question describes when the model should speak up.
- Ground truth answer is the SHORT trigger phrase the user wants to hear.
- Model prediction is the sentence the model produced when it decided the event happened.

Mark Correct when the prediction describes the same event the ground truth points to.
Mark Incorrect when the prediction describes a different event, gets a fact wrong, is generic, or refuses.

Question: {question}
Ground truth (trigger phrase representing the target event): {gt}
Model prediction (what was said when the event was detected): {pred}

Answer only with a single word: "Correct" or "Incorrect".
"""

_SPEAK_RE = re.compile(r"^\s*SPEAK\s*[:：]\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_SILENT_RE = re.compile(r"^\s*SILENT\b", re.IGNORECASE | re.MULTILINE)


def _default_cache_root() -> str:
    hf_home = os.path.expanduser(os.getenv("HF_HOME", "~/.cache/huggingface"))
    return os.path.join(hf_home, "streamarena")


def _normalize_qtype(raw: Any) -> str | None:
    """Map a released public label or legacy code to ``RTP/HR/Tool/Pro``.

    Mirrors ``streamarena.data.normalize_type``, which accepts the public labels
    and the legacy lowercase codes ``a``/``b``/``d``/``e``.
    """
    text = str(raw or "").strip()
    if not text:
        return None
    for public, code in QTYPE_CODE.items():
        if text.lower() == public.lower() or text.lower() == code:
            return public
    return None


def _timing_check(answer_time_sec: float | None, proactive_msgs: list[dict[str, Any]]) -> tuple[float, str] | None:
    """Return ``(score, raw)`` on a timing failure, ``None`` when accepted.

    Mirrors ``streamarena.judge._e_timing_check``: the accepted start is the
    first proactive message's ``start_vid_ts`` when present, otherwise the
    documented TTFT fallback ``commit - 2.0``.
    """
    if answer_time_sec is None:
        return 0.0, FAIL_NO_ANSWER_TIME
    if not proactive_msgs:
        return None
    message = proactive_msgs[0]
    start_t = message.get("start_vid_ts")
    source = "real"
    if start_t is None:
        commit_t = message.get("vid_ts")
        if commit_t is None:
            return 0.0, FAIL_NO_VID_TS
        start_t = float(commit_t) - TTFT_BIAS_SEC
        source = f"fallback(commit={float(commit_t):.1f}-bias={TTFT_BIAS_SEC:.1f})"
    delta = float(start_t) - float(answer_time_sec)
    if TIMING_LOWER_SEC <= delta <= TIMING_UPPER_SEC:
        return None
    return (
        0.0,
        (
            f"{FAIL_TIMING} delta={delta:+.1f}s start~{float(start_t):.1f}s "
            f"vs ans={float(answer_time_sec):.1f}s [{source}]"
        ),
    )


def _iter_json_candidates(text: str) -> list[str]:
    candidates: list[str] = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    for start in (index for index, char in enumerate(text) if char == "{"):
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : end + 1])
                    break
    return candidates


def _parse_protocol(body: str) -> dict[str, Any]:
    """Parse the released ``{"tool_calls": [...], "answer": "..."}`` protocol."""
    for candidate in _iter_json_candidates(body):
        try:
            obj = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(obj, dict):
            continue
        if "tool_calls" in obj or "answer" in obj:
            calls = obj.get("tool_calls") or []
            if not isinstance(calls, list):
                calls = []
            normalized = [
                {"name": str(call["name"]), "args": call.get("args") if isinstance(call.get("args"), dict) else {}}
                for call in calls
                if isinstance(call, dict) and call.get("name")
            ]
            return {"tool_calls": normalized, "answer": str(obj.get("answer") or "")}
    return {"tool_calls": [], "answer": body.strip()}


def _parse_proactive(body: str) -> tuple[bool, str]:
    """Return ``(spoke, text)`` for a Pro response following SILENT / SPEAK."""
    text = body or ""
    speak = _SPEAK_RE.search(text)
    if speak:
        return True, speak.group(1).strip()
    if _SILENT_RE.search(text):
        return False, ""
    stripped = text.strip()
    if not stripped or stripped.rstrip(":：").strip().upper() == "SPEAK":
        return False, ""
    return True, stripped


def _resolve_tool(call: dict[str, Any]) -> str:
    """Deterministic in-sandbox tool resolver.

    The released benchmark uses external search providers; reproducing them is
    an explicit non-goal for this stage, so every tool call resolves to a
    stable placeholder without network access.
    """
    name = str(call.get("name", ""))
    return f"(tool {name!r} execution is unavailable in this stage; no external provider configured)"


class StreamArenaTask(SandboxTask):
    def __init__(self, config: dict[str, Any]) -> None:
        task_config = dict(config)
        task_config.pop("class", None)
        super().__init__(config=task_config)
        task_kwargs = dict(self.lmms_eval_specific_kwargs or {})
        self._sandbox_config = dict(task_kwargs.pop("sandbox", {}))
        self.lmms_eval_specific_kwargs = task_kwargs
        self._media: StreamArenaMedia | None = None
        self._groups: list[list[int]] | None = None
        self._group_by_doc: dict[int, int] | None = None

    @property
    def sandbox_config(self) -> dict[str, Any]:
        return dict(self._sandbox_config)

    @property
    def qtype(self) -> str | None:
        name = str(self.config.task or "")
        if name not in QTYPE_BY_TASK:
            raise ValueError(f"unrecognized StreamArena task: {name!r}")
        return QTYPE_BY_TASK[name]

    @property
    def kind(self) -> str:
        if self.qtype is None:
            return "mixed"
        return "proactive" if self.qtype == "Pro" else "ordinary"

    @property
    def media(self) -> StreamArenaMedia:
        if self._media is None:
            cache_dir = (
                self._sandbox_config.get("cache_dir")
                or self.lmms_eval_specific_kwargs.get("data_dir")
                or _default_cache_root()
            )
            archive_dir = self._sandbox_config.get("archive_dir") or self.lmms_eval_specific_kwargs.get(
                "archive_dir"
            )
            self._media = StreamArenaMedia(cache_root=cache_dir, archive_root=archive_dir)
        return self._media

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

    def _ensure_groups(self) -> list[list[int]]:
        """Group rows by ``video_id`` ordered by ``(ask_sec, qid)``."""
        if self._groups is not None:
            return self._groups
        split = self.config.test_split if self.has_test_docs() else self.config.validation_split
        dataset = self.dataset[split]
        groups: dict[str, list[int]] = {}
        order: list[str] = []
        for index in range(len(dataset)):
            video_id = str(dataset[index]["video_id"])
            if video_id not in groups:
                groups[video_id] = []
                order.append(video_id)
            groups[video_id].append(index)
        self._groups = [
            sorted(groups[video_id], key=lambda i: (parse_time_to_seconds(dataset[i]["ask_sec"]) or 0.0, int(dataset[i]["qid"])))
            for video_id in order
        ]
        self._group_by_doc = {
            doc_id: group_index
            for group_index, group in enumerate(self._groups)
            for doc_id in group
        }
        return self._groups

    def _group_for_doc(self, doc_id: int) -> list[int]:
        self._ensure_groups()
        assert self._group_by_doc is not None
        try:
            return self._groups[self._group_by_doc[doc_id]]
        except KeyError:
            raise KeyError(f"doc_id {doc_id} is not part of any video session") from None

    def sandbox_specs(
        self,
        *,
        rank: int = 0,
        world_size: int = 1,
        limit: int | None = None,
        offset: int = 0,
    ):
        split = self.config.test_split if self.has_test_docs() else self.config.validation_split
        groups = self._ensure_groups()
        for group_index in create_iterator(range(len(groups)), rank, world_size, limit, offset):
            doc_id = groups[group_index][0]
            yield SandboxSpec(
                sandbox_id=f"{self.config.task}:{split}:video{group_index}",
                doc_id=doc_id,
                split=split,
            )

    async def create_sandbox(self, spec: SandboxSpec) -> Sandbox:
        model = self._sandbox_config.get("model")
        if not model:
            raise ValueError("StreamArenaTask requires sandbox.model")
        if self.kind == "mixed":
            return StreamArenaSessionSandbox(self, spec, model)
        return StreamArenaSandbox(self, spec, model)

    def process_sandbox_result(self, spec: SandboxSpec, result: SandboxResult) -> dict[str, Any]:
        group = self._group_for_doc(spec.doc_id)
        dataset = self.dataset[spec.split]
        turns = list((result.output or {}).get("turns") or [])
        by_qid = {int(turn["qid"]): turn for turn in turns if turn.get("qid") is not None}
        records = [self._native_record(dataset[doc_id], by_qid.get(int(dataset[doc_id]["qid"]), {})) for doc_id in group]
        return {STREAMARENA_METRIC: records}

    def _native_record(self, doc: dict[str, Any], turn: dict[str, Any]) -> dict[str, Any]:
        qtype = _normalize_qtype(doc.get("qtype")) if self.qtype is None else self.qtype
        if qtype not in QTYPE_CODE:
            raise ValueError(f"unsupported StreamArena qtype: {doc.get('qtype')!r}")
        code = QTYPE_CODE[qtype]
        qid = int(doc["qid"])
        ask_sec = parse_time_to_seconds(doc.get("ask_sec"))
        ask_sec = 0.0 if ask_sec is None else float(ask_sec)
        reference_answer = str(doc.get("answer", "") or "")
        model_answer = str(turn.get("model_answer", "") or "")
        record: dict[str, Any] = {
            "uid": f"{self._option('language', 'en')}::{doc['video_id']}::q{qid}",
            "sheet": self._option("language", "en"),
            "video_id": str(doc["video_id"]),
            "qid": qid,
            "qtype_code": code,
            "qtype_label": QTYPE_LABEL[code],
            "qtype_public": QTYPE_PUBLIC[code],
            "ask_time_sec": ask_sec,
            "ask_time_str": fmt_seconds(ask_sec),
            "question": str(doc.get("question", "") or ""),
            "reference_answer": reference_answer,
            "model_answer": model_answer,
            "rounds": int(turn.get("rounds", 0) or 0),
            "tool_trace": list(turn.get("tool_trace") or []),
            "judge_score": None,
            "judge_raw": "",
        }
        if qtype == "Pro":
            ref_sec = parse_time_to_seconds(doc.get("ref_sec"))
            proactive_msgs = list(turn.get("proactive_msgs") or [])
            record.update(
                {
                    "answer_time_sec": None if ref_sec is None else float(ref_sec),
                    "answer_time_str": None if ref_sec is None else fmt_seconds(ref_sec),
                    "e_missed": bool(turn.get("missed", not proactive_msgs)),
                    "e_ack_text": "",
                    "e_proactive_msgs": proactive_msgs,
                    "timing_ok": None,
                }
            )
            score, raw, timing_ok = self._pro_gate(record, proactive_msgs)
            record["judge_score"] = score
            record["judge_raw"] = raw
            record["timing_ok"] = timing_ok
            record["gate"] = raw if score is not None else ""
        else:
            score, raw = self._ordinary_gate(record)
            record["judge_score"] = score
            record["judge_raw"] = raw
            record["gate"] = raw if score is not None else ""
        return record

    @staticmethod
    def _ordinary_gate(record: dict[str, Any]) -> tuple[float | None, str]:
        if not str(record.get("reference_answer", "")).strip():
            return 0.0, FAIL_NO_REFERENCE
        if not str(record.get("model_answer", "")).strip():
            return 0.0, FAIL_EMPTY_MODEL_ANS
        return None, ""

    @staticmethod
    def _pro_gate(
        record: dict[str, Any], proactive_msgs: list[dict[str, Any]]
    ) -> tuple[float | None, str, bool | None]:
        """Apply the official Pro timing gate and pre-judge deterministic zeros.

        Returns ``(judge_score, judge_raw, timing_ok)`` where ``judge_score`` is
        ``None`` only when the sample is accepted and should reach the semantic
        judge. Timing failures are scored 0 and never enter the judge.
        """
        if not str(record.get("reference_answer", "")).strip():
            return 0.0, FAIL_NO_REFERENCE, False
        if record.get("e_missed") or not proactive_msgs:
            return 0.0, FAIL_EMPTY_MODEL_ANS, False
        if not str(record.get("model_answer", "")).strip():
            return 0.0, FAIL_EMPTY_MODEL_ANS, False
        timing = _timing_check(record.get("answer_time_sec"), proactive_msgs)
        if timing is not None:
            score, raw = timing
            return score, raw, False
        return None, "", True


class StreamArenaSandbox(BaseSandbox):
    def __init__(self, task: StreamArenaTask, spec: SandboxSpec, model: str) -> None:
        super().__init__(spec)
        self._task = task
        self._model = model
        self.kind = task.kind
        self._group: list[int] = []
        self._ordinary_group: list[int] = []
        self._video_path: str | None = None

        self._turn_index = 0
        self._base_messages: list[dict[str, Any]] = []
        self._tool_exchange: list[dict[str, Any]] = []
        self._tool_round = 0
        self._tool_trace: list[dict[str, Any]] = []
        self._turns: list[dict[str, Any]] = []

        self._pro_index = 0
        self._current_time = 0.0
        self._max_time = 0.0
        self._first_poll = True
        self._pending_time = 0.0
        self._pro_msgs: list[dict[str, Any]] = []

    async def _prepare(self) -> None:
        dataset = self._task.dataset[self.spec.split]
        self._group = self._task._group_for_doc(self.spec.doc_id)
        self._ordinary_group = self._group
        self._video_path = await asyncio.to_thread(self._task.media.video_path, str(dataset[self._group[0]]["video_id"]))
        if self.kind == "proactive":
            self._pro_begin()

    def _doc(self, doc_id: int) -> dict[str, Any]:
        return self._task.dataset[self.spec.split][doc_id]

    def _generation(self) -> dict[str, Any]:
        return copy.deepcopy(self._task.config.generation_kwargs or {})

    def _request(self, visuals: list[str | dict[str, Any]], prompt: str, *, suffix: str = "") -> ModelRequest:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(ConfigurableMessagesTask._build_user_turn(visuals, prompt))
        return ModelRequest(
            request_id=self._request_id(suffix),
            sandbox_id=self.sandbox_id,
            model=self._model,
            payload={"messages": messages},
            generation=self._generation(),
            capability="chat",
            metadata={"kind": self.kind, "qtype": self._task.qtype, "streaming_decision": True},
        )

    async def _clip(self, start: float, end: float) -> dict[str, Any]:
        begin = int(start)
        stop = max(begin + 1, int(end))
        return {"url": self._video_path, "video_start": begin, "video_end": stop}

    async def _next_request(self) -> ModelRequest | None:
        if self.kind == "proactive":
            return await self._pro_request()
        return await self._ordinary_request()

    async def _ordinary_request(self) -> ModelRequest | None:
        if self._turn_index >= len(self._ordinary_group):
            return None
        if not self._base_messages:
            self._base_messages = await self._build_ordinary_messages(self._turn_index)
        messages = list(self._base_messages) + list(self._tool_exchange)
        max_rounds = int(self._task._option("max_tool_rounds", 3))
        # ``_tool_round`` counts responses already received this turn, so the
        # next request is call number ``_tool_round + 1``. The last allowed call
        # is forced final, matching the official ``answer_one_turn`` loop.
        if self._tool_exchange and self._tool_round + 1 == max_rounds:
            messages.append({"role": "user", "content": FORCE_FINAL_PROMPT})
        return ModelRequest(
            request_id=self._request_id(f"turn{self._turn_index}:round{self._tool_round}"),
            sandbox_id=self.sandbox_id,
            model=self._model,
            payload={"messages": messages},
            generation=self._generation(),
            capability="chat",
            metadata={"kind": self.kind, "qtype": self._task.qtype, "turn": self._turn_index},
        )

    async def _build_ordinary_messages(self, turn_index: int) -> list[dict[str, Any]]:
        docs = [self._doc(doc_id) for doc_id in self._ordinary_group]
        asks = [parse_time_to_seconds(doc["ask_sec"]) or 0.0 for doc in docs]
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        ordinary_qids = {int(doc["qid"]) for doc in docs}
        history = [turn["model_answer"] for turn in self._turns if int(turn["qid"]) in ordinary_qids]
        for j in range(turn_index + 1):
            start = 0.0 if j == 0 else asks[j - 1]
            end = asks[j]
            clip = await self._clip(start, end)
            is_current = j == turn_index
            text = self._turn_text(docs[j], start, end, j, turn_index + 1, is_current)
            messages.extend(ConfigurableMessagesTask._build_user_turn([clip], text))
            if not is_current:
                messages.append({"role": "assistant", "content": history[j]})
        return messages

    def _turn_text(
        self,
        doc: dict[str, Any],
        start: float,
        end: float,
        turn_index: int,
        total: int,
        is_current: bool,
    ) -> str:
        role = "CURRENT" if is_current else "history"
        head = (
            f"### Turn {turn_index + 1}/{total} ({role}) -- segment "
            f"({fmt_seconds(start)} ~ {fmt_seconds(end)})\n"
            f"### User asks at {fmt_seconds(end)}\n{doc.get('question', '')}"
        )
        if is_current:
            head += (
                "\n\nAnswer using all shown frames and prior QA (call tools when "
                "needed), following the output protocol."
            )
        return head

    def _pro_begin(self) -> None:
        doc = self._doc(self._group[self._pro_index])
        ask_sec = parse_time_to_seconds(doc["ask_sec"]) or 0.0
        ref_sec = parse_time_to_seconds(doc.get("ref_sec"))
        window = float(self._task._option("proactive_window", 30.0))
        self._current_time = ask_sec
        self._max_time = max(ask_sec, ref_sec if ref_sec is not None else ask_sec) + window
        self._first_poll = True
        self._pro_msgs = []

    def _pro_finish(self) -> None:
        doc = self._doc(self._group[self._pro_index])
        spoke = bool(self._pro_msgs)
        self._turns.append(
            {
                "qid": int(doc["qid"]),
                "model_answer": self._pro_msgs[0]["text"] if spoke else "",
                "proactive_msgs": list(self._pro_msgs),
                "missed": not spoke,
            }
        )
        self._pro_index += 1
        if self._pro_index < len(self._group):
            self._pro_begin()

    async def _pro_request(self) -> ModelRequest | None:
        interval = float(self._task._option("proactive_interval", 1.0))
        warmup = float(self._task._option("proactive_warmup", 2.0))
        doc = self._doc(self._group[self._pro_index])
        if self._first_poll:
            ask_sec = parse_time_to_seconds(doc["ask_sec"]) or 0.0
            start, end = max(0.0, ask_sec - warmup), ask_sec
            self._first_poll = False
        else:
            self._current_time += interval
            start, end = self._current_time - interval, self._current_time
        self._pending_time = end
        clip = await self._clip(start, end)
        prompt = PROACTIVE_TEMPLATE.format(question=doc.get("question", ""))
        return self._request([clip], prompt, suffix=f"pro{self._pro_index}:{int(end)}")

    async def _apply_response(self, response: ModelResponse) -> None:
        if response.error is not None:
            self._state = SandboxState.FAILED
            return
        text = response.output or ""
        if self.kind == "proactive":
            self._apply_proactive(text)
        else:
            await self._apply_ordinary(text)

    async def _apply_ordinary(self, text: str) -> None:
        parsed = _parse_protocol(text)
        max_rounds = int(self._task._option("max_tool_rounds", 3))
        if parsed["tool_calls"] and self._tool_round + 1 < max_rounds:
            observations = [_resolve_tool(call) for call in parsed["tool_calls"]]
            self._tool_trace.append({"round": self._tool_round + 1, "calls": parsed["tool_calls"], "obs": observations})
            blocks = [
                f"[{call['name']} args={json.dumps(call.get('args') or {}, ensure_ascii=False)}]\n{obs}"
                for call, obs in zip(parsed["tool_calls"], observations)
            ]
            self._tool_exchange.append({"role": "assistant", "content": text})
            self._tool_exchange.append(
                {"role": "user", "content": TOOL_RESULTS_PROMPT.format(blocks="\n\n".join(blocks))}
            )
            self._tool_round += 1
            return
        answer = parsed["answer"] or text.strip()
        doc = self._doc(self._ordinary_group[self._turn_index])
        self._turns.append(
            {
                "qid": int(doc["qid"]),
                "model_answer": answer,
                "rounds": self._tool_round + 1,
                "tool_trace": list(self._tool_trace),
            }
        )
        self._turn_index += 1
        self._tool_round = 0
        self._tool_exchange = []
        self._tool_trace = []
        self._base_messages = []

    def _apply_proactive(self, text: str) -> None:
        spoke, answer = _parse_proactive(text)
        if spoke and answer:
            self._pro_msgs.append(
                {"text": answer, "start_vid_ts": self._pending_time, "vid_ts": self._pending_time}
            )
            self._pro_finish()
            return
        # Still silent: close the turn once the proactive window is exhausted so
        # ``_pro_request`` only runs for an active turn.
        if self._current_time >= self._max_time:
            self._pro_finish()

    def _done(self) -> bool:
        if self.kind == "proactive":
            return self._pro_index >= len(self._group)
        return self._turn_index >= len(self._group)

    def _result(self) -> SandboxResult:
        return SandboxResult(
            output={"turns": self._turns},
            error=None,
            metadata={"kind": self.kind, "qtype": self._task.qtype},
            state=self._state,
        )

    def _request_id(self, suffix: str) -> str:
        return f"{self.sandbox_id}:{suffix or '0'}"


class StreamArenaSessionSandbox(StreamArenaSandbox):
    """Run all question types on one video's shared timeline."""

    def __init__(self, task: StreamArenaTask, spec: SandboxSpec, model: str) -> None:
        super().__init__(task, spec, model)
        self._next_question = 0
        self._active_watches: dict[int, dict[str, Any]] = {}
        self._pending_kind = ""
        self._pending_qid = 0
        self._pending_time = 0.0

    async def _prepare(self) -> None:
        await super()._prepare()
        self._ordinary_group = [
            doc_id for doc_id in self._group
            if _normalize_qtype(self._doc(doc_id).get("qtype")) != "Pro"
        ]

    def _arm_watch(self, doc_id: int, ask_time: float) -> None:
        doc = self._doc(doc_id)
        ref_time = parse_time_to_seconds(doc.get("ref_sec"))
        window = float(self._task._option("proactive_window", 30.0))
        qid = int(doc["qid"])
        self._active_watches[qid] = {
            "doc_id": doc_id,
            "next_poll": ask_time,
            "deadline": max(ask_time, ref_time if ref_time is not None else ask_time) + window,
            "first": True,
        }

    def _finish_watch(self, qid: int, answer: str = "") -> None:
        watch = self._active_watches.pop(qid)
        messages = (
            [{"text": answer, "start_vid_ts": self._pending_time, "vid_ts": self._pending_time}]
            if answer else []
        )
        self._turns.append({
            "qid": qid,
            "model_answer": answer,
            "proactive_msgs": messages,
            "missed": not messages,
            "ask_sec": parse_time_to_seconds(self._doc(watch["doc_id"])["ask_sec"]) or 0.0,
        })

    def _next_event(self) -> tuple[float, str, int] | None:
        candidates: list[tuple[float, str, int]] = []
        if self._next_question < len(self._group):
            doc_id = self._group[self._next_question]
            ask = parse_time_to_seconds(self._doc(doc_id)["ask_sec"]) or 0.0
            candidates.append((ask, "ask", doc_id))
        for qid, watch in self._active_watches.items():
            candidates.append((watch["next_poll"], "poll", qid))
        return min(candidates, default=None)

    async def _next_request(self) -> ModelRequest | None:
        if self._base_messages:
            self._pending_kind = "ordinary"
            return await self._ordinary_request()
        while (event := self._next_event()) is not None:
            event_time, kind, value = event
            if kind == "ask":
                self._next_question += 1
                doc = self._doc(value)
                if _normalize_qtype(doc.get("qtype")) == "Pro":
                    self._arm_watch(value, event_time)
                    continue
                self._pending_kind = "ordinary"
                return await self._ordinary_request()
            watch = self._active_watches[value]
            if event_time > watch["deadline"]:
                self._finish_watch(value)
                continue
            doc = self._doc(watch["doc_id"])
            warmup = float(self._task._option("proactive_warmup", 2.0))
            interval = float(self._task._option("proactive_interval", 1.0))
            start = max(0.0, event_time - (warmup if watch["first"] else interval))
            watch["first"] = False
            self._pending_kind = "proactive"
            self._pending_qid = value
            self._pending_time = event_time
            clip = await self._clip(start, event_time)
            prompt = PROACTIVE_TEMPLATE.format(question=doc.get("question", ""))
            history = sorted(
                (turn for turn in self._turns if turn.get("model_answer") and (
                    turn.get("proactive_msgs", [{}])[0].get("vid_ts", turn.get("ask_sec", 0)) <= event_time
                )),
                key=lambda turn: (
                    turn.get("proactive_msgs", [{}])[0].get("vid_ts", turn.get("ask_sec", 0)),
                    turn["qid"],
                ),
            )
            if history:
                prompt += "\nPrior dialogue:\n" + "\n".join(
                    f"{self._question_for_qid(turn['qid'])}: {turn['model_answer']}" for turn in history
                )
            return self._request([clip], prompt, suffix=f"pro{value}:{event_time:g}")
        return None

    def _question_for_qid(self, qid: int) -> str:
        for doc_id in self._group:
            doc = self._doc(doc_id)
            if int(doc["qid"]) == qid:
                return str(doc.get("question", ""))
        return ""

    async def _build_ordinary_messages(self, turn_index: int) -> list[dict[str, Any]]:
        messages = await super()._build_ordinary_messages(turn_index)
        current_doc = self._doc(self._ordinary_group[turn_index])
        current_time = parse_time_to_seconds(current_doc["ask_sec"]) or 0.0
        context: list[str] = []
        prior_notifications = [
            turn for turn in self._turns
            if turn.get("proactive_msgs") and turn["proactive_msgs"][0]["vid_ts"] <= current_time
        ]
        if prior_notifications:
            context.append("Earlier notifications:\n" + "\n".join(
                f"{self._question_for_qid(turn['qid'])}: {turn['model_answer']}"
                for turn in prior_notifications
            ))
        watches = [
            self._question_for_qid(qid)
            for qid, watch in self._active_watches.items()
            if (parse_time_to_seconds(self._doc(watch["doc_id"])["ask_sec"]) or 0.0) <= current_time
        ]
        if watches:
            context.append("Active notification requests:\n" + "\n".join(watches))
        if context:
            messages.insert(-1, {"role": "user", "content": "\n".join(context)})
        return messages

    async def _apply_response(self, response: ModelResponse) -> None:
        if response.error is not None:
            self._state = SandboxState.FAILED
            return
        if self._pending_kind == "ordinary":
            await self._apply_ordinary(response.output or "")
            if not self._base_messages:
                turn = self._turns[-1]
                doc = self._doc(self._ordinary_group[self._turn_index - 1])
                turn["ask_sec"] = parse_time_to_seconds(doc["ask_sec"]) or 0.0
        else:
            qid = self._pending_qid
            spoke, answer = _parse_proactive(response.output or "")
            if spoke and answer:
                self._finish_watch(qid, answer)
            else:
                watch = self._active_watches[qid]
                watch["next_poll"] = self._pending_time + float(self._task._option("proactive_interval", 1.0))
                if self._pending_time >= watch["deadline"]:
                    self._finish_watch(qid)

    def _done(self) -> bool:
        return self._next_question >= len(self._group) and not self._active_watches and not self._base_messages


class StreamArenaResultProcessor(ResultProcessor):
    """Separate semantic judge phase for accepted StreamArena samples.

    Records that failed a deterministic pre-judge gate (missing reference,
    empty/missed Pro answer, or the official Pro timing failure) already carry
    ``judge_score = 0.0`` computed in ``process_sandbox_result`` and never enter
    the judge. Accepted records (``judge_score is None``) are judged here with
    the official prompt, using the relaxed Pro prompt for qtype ``e``.
    """

    async def process(self, samples: list[ProcessedSample]) -> list[dict[str, Any]]:
        payloads: list[dict[str, Any]] = []
        for sample in samples:
            records = list((sample.metrics or {}).get(STREAMARENA_METRIC) or [])
            processed: list[dict[str, Any]] = []
            for record in records:
                if record.get("judge_score") is None and self.judge_client is not None:
                    record = await self._judge(record)
                processed.append(record)
            payloads.append({STREAMARENA_METRIC: processed})
        return payloads

    async def _judge(self, record: dict[str, Any]) -> dict[str, Any]:
        question = str(record.get("question", ""))
        ground_truth = str(record.get("reference_answer", ""))
        prediction = str(record.get("model_answer", ""))
        if record.get("qtype_code") == "e":
            prompt = JUDGE_PROMPT_TMPL_E.format(question=question, gt=ground_truth, pred=prediction)
            prefix = "[E-relaxed] "
        else:
            prompt = JUDGE_PROMPT_TMPL.format(question=question, gt=ground_truth, pred=prediction)
            prefix = ""
        request = ModelRequest(
            request_id=f"judge:{record.get('uid')}",
            sandbox_id="streamarena-judge",
            model="",
            payload={"messages": ConfigurableMessagesTask._build_user_turn([], prompt)},
            generation={"temperature": 0, "max_tokens": 8},
            capability="chat",
        )
        response = await self.judge_client.execute(request)
        if response.error is not None or response.output is None:
            record["judge_score"] = 0.0
            record["judge_error"] = response.error
            record["judge_raw"] = ""
            return record
        raw = str(response.output)
        record["judge_score"] = 0.0 if "incorrect" in raw.lower() else 1.0
        record["judge_raw"] = prefix + raw
        return record


def streamarena_score(items: list[Any], args=None) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for item in items:
        if isinstance(item, list):
            records.extend(record for record in item if isinstance(record, dict))
        elif isinstance(item, dict):
            records.append(item)
    total = len(records)
    # Gated records already carry a deterministic 0; accepted records carry a
    # 0/1 judge score once judged. ``judge_score is None`` can only survive when
    # no semantic judge was configured, so those samples must not enter the
    # accuracy denominator.
    scored = [record for record in records if record.get("judge_score") is not None]
    score_sum = sum(float(record.get("judge_score") or 0.0) for record in scored)
    failed = sum(1 for record in records if record.get("gate"))
    unjudged = total - len(scored)
    by_qtype: dict[str, dict[str, Any]] = {
        qtype: {"total": 0, "scored": 0, "score": 0.0}
        for qtype in ("RTP", "HR", "Tool", "Pro")
    }
    for record in records:
        bucket = by_qtype.setdefault(
            str(record.get("qtype_public")), {"total": 0, "scored": 0, "score": 0.0}
        )
        bucket["total"] += 1
        if record.get("judge_score") is not None:
            bucket["scored"] += 1
            bucket["score"] += float(record.get("judge_score") or 0.0)
    for bucket in by_qtype.values():
        bucket["unjudged"] = bucket["total"] - bucket["scored"]
        bucket["accuracy"] = bucket["score"] / bucket["scored"] if bucket["scored"] else None
    result: dict[str, Any] = {
        "total": total,
        "scored": len(scored),
        "failed": failed,
        "unjudged": unjudged,
        "score": score_sum,
        "by_qtype": by_qtype,
    }
    # Accuracy is over judged samples only; when nothing was judged it is
    # omitted rather than reported as 0.
    if scored:
        result["accuracy"] = score_sum / len(scored)
    result["overall"] = {
        "total": total,
        "scored": len(scored),
        "unjudged": unjudged,
        "score": score_sum,
        "accuracy": score_sum / len(scored) if scored else None,
    }
    return result


def streamarena_filter_rtp(dataset):
    return dataset.filter(lambda row: _normalize_qtype(row.get("qtype")) == "RTP")


def streamarena_filter_hr(dataset):
    return dataset.filter(lambda row: _normalize_qtype(row.get("qtype")) == "HR")


def streamarena_filter_tool(dataset):
    return dataset.filter(lambda row: _normalize_qtype(row.get("qtype")) == "Tool")


def streamarena_filter_pro(dataset):
    return dataset.filter(lambda row: _normalize_qtype(row.get("qtype")) == "Pro")


def streamarena_doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs=None) -> str:
    return str(doc.get("question", ""))


def streamarena_doc_to_target(doc: dict[str, Any]) -> str:
    return str(doc.get("answer", ""))


def streamarena_doc_to_visual(doc: dict[str, Any], lmms_eval_specific_kwargs=None) -> list[str]:
    return []


def streamarena_process_results(doc: dict[str, Any], results: Any) -> dict[str, Any]:
    return {}


__all__ = [
    "STREAMARENA_METRIC",
    "StreamArenaResultProcessor",
    "StreamArenaSandbox",
    "StreamArenaTask",
    "streamarena_doc_to_target",
    "streamarena_doc_to_text",
    "streamarena_doc_to_visual",
    "streamarena_filter_hr",
    "streamarena_filter_pro",
    "streamarena_filter_rtp",
    "streamarena_filter_tool",
    "streamarena_process_results",
    "streamarena_score",
]
