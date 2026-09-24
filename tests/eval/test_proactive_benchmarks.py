# coding=utf-8
"""Focused end-to-end integration test for the proactive benchmark sandboxes.

This is the acceptance gate for the streaming-benchmark stage. One in-process
OpenAI-compatible server is driven through ``httpx.ASGITransport`` (no port, no
network) while every benchmark dataset and media boundary is monkeypatched with
synthetic annotations and placeholder paths, so no dataset download, video
decode, ffmpeg, GPU, or paid judge is ever touched.

Covered:

- the four new benchmarks' proactive flows: StreamingBench ``Proactive_Output``,
  StreamArena ``Pro``, ProactiveVideoQA, and OmniMMI ``PA`` plus ``PT``;
- one retained OVO-Bench forward multi-round regression;
- scheduler prefetch (preparation advances while inference is blocked, backend
  concurrency can exceed ``prepare_workers``, and a sandbox never has two
  outstanding requests);
- packaged Hydra config resolution, secret redaction, JSONL sample output, and
  aggregate output.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import hydra
import pytest
from datasets import Dataset, DatasetDict
from fastapi import Body, FastAPI
from lmms_eval.tasks import TaskManager

from aero_realtime.eval.api.client import ModelClient
from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.response import ModelResponse
from aero_realtime.eval.api.sandbox import BaseSandbox, SandboxResult, SandboxSpec, SandboxState
from aero_realtime.eval.backends.openai_compatible import OpenAICompatibleBackend
from aero_realtime.eval.clients.pooled import BackendReplica, PooledModelClient
from aero_realtime.eval.config import resolved_eval_config, write_runtime_config
from aero_realtime.eval.runtime.output import SampleWriter, write_aggregate
from aero_realtime.eval.runtime.result_processor import ProcessedSample, load_result_processor
from aero_realtime.eval.runtime.scheduler import RuntimeConfig, SandboxScheduler
from aero_realtime.eval.tasks.omnimmi.media import OmniMMIMedia
from aero_realtime.eval.tasks.omnimmi.sandbox import OmniMMITask
from aero_realtime.eval.tasks.ovobench.sandbox import OVOBenchTask
from aero_realtime.eval.tasks.proactive_video_qa.media import ProactiveVideoQAMedia
from aero_realtime.eval.tasks.proactive_video_qa.sandbox import ProactiveVideoQATask
from aero_realtime.eval.tasks.streamarena.media import StreamArenaMedia
from aero_realtime.eval.tasks.streamarena.sandbox import StreamArenaTask
from aero_realtime.eval.tasks.streamingbench.media import StreamingBenchMedia
from aero_realtime.eval.tasks.streamingbench.sandbox import StreamingBenchTask

TASKS_DIR = Path(__file__).parents[2] / "src" / "aero_realtime" / "eval" / "tasks"
CONFIGS_DIR = Path(__file__).parents[2] / "src" / "aero_realtime" / "configs"


@pytest.fixture(autouse=True)
def _no_hf_access(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail fast instead of reaching Hugging Face if a boundary patch is missed."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")


# --------------------------------------------------------------------------- #
# In-process OpenAI-compatible server
# --------------------------------------------------------------------------- #


class ScriptedServer:
    """A portless OpenAI-compatible endpoint returning scripted answers.

    Responses are returned by request index, falling back to the last scripted
    answer so a short script can cover a polling tail. Every request body is
    recorded for order/visibility assertions.
    """

    def __init__(self, answers: list[str], *, name: str = "scripted") -> None:
        self._answers = list(answers)
        self._name = name
        self.requests: list[dict[str, Any]] = []
        app = FastAPI()

        @app.post("/v1/chat/completions")
        async def chat_completions(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
            self.requests.append(body)
            index = len(self.requests) - 1
            content = self._answers[index] if index < len(self._answers) else self._answers[-1]
            return {
                "id": f"{self._name}-{index}",
                "object": "chat.completion",
                "model": body.get("model", self._name),
                "choices": [{"message": {"role": "assistant", "content": content}}],
            }

        self.app = app

    @property
    def count(self) -> int:
        return len(self.requests)

    def client(self, model: str, *, replica_id: str = "model-0", max_concurrency: int = 4) -> PooledModelClient:
        return _pooled_client(self.app, replica_id, model, max_concurrency)


def _backend(app: FastAPI, replica_id: str, model: str, max_concurrency: int) -> OpenAICompatibleBackend:
    backend = OpenAICompatibleBackend(
        replica_id=replica_id,
        base_url="http://scripted/v1",
        model=model,
        max_concurrency=max_concurrency,
    )
    backend._client = httpx.AsyncClient(
        base_url="http://scripted/v1/",
        transport=httpx.ASGITransport(app=app),
    )
    return backend


def _pooled_client(app: FastAPI, replica_id: str, model: str, max_concurrency: int = 4) -> PooledModelClient:
    return PooledModelClient([BackendReplica(replica_id, _backend(app, replica_id, model, max_concurrency))])


def _texts(body: dict[str, Any]) -> str:
    """Flatten an OpenAI request body into searchable text, including media URLs."""
    parts: list[str] = []
    for message in body.get("messages", []):
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "text":
                    parts.append(str(part.get("text", "")))
                elif "url" in part:
                    parts.append(f"MEDIA::{part['url']}")
    return "\n".join(parts)


def _media_urls(body: dict[str, Any]) -> list[str]:
    """Return the ordered media URLs a tested-model request exposes."""
    urls: list[str] = []
    for message in body.get("messages", []):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") != "text" and "url" in part:
                urls.append(str(part["url"]))
    return urls


def _patch_download(monkeypatch: pytest.MonkeyPatch, task_type: type, rows: list[dict[str, Any]]) -> None:
    """Replace a task's ``download`` with an in-memory single-split dataset."""

    def load(self: Any, dataset_kwargs: Any = None) -> None:
        split = self.config.test_split
        dataset = DatasetDict({split: Dataset.from_list(rows)})
        self.dataset = dataset
        self.dataset_no_image = dataset

    monkeypatch.setattr(task_type, "download", load)


def _patch_media(monkeypatch: pytest.MonkeyPatch, media_type: type, replacements: dict[str, Any]) -> None:
    for name, value in replacements.items():
        monkeypatch.setattr(media_type, name, value)


def _load_task(name: str) -> Any:
    manager = TaskManager(include_path=str(TASKS_DIR), include_defaults=False)
    return manager.load_task_or_group(name, task_type="chat")[name]


def _run_scheduler(task: Any, client: ModelClient, *, runtime: RuntimeConfig | None = None) -> tuple[Any, list[ProcessedSample]]:
    samples: list[ProcessedSample] = []

    def on_sample(spec: SandboxSpec, result: SandboxResult) -> None:
        metrics = {} if result.state is SandboxState.FAILED else task.process_sandbox_result(spec, result)
        samples.append(ProcessedSample(spec=spec, raw=result, metrics=metrics))

    async def run() -> Any:
        scheduler = SandboxScheduler(
            task,
            client,
            runtime or RuntimeConfig(prepare_workers=1, max_prepared_sandboxes=4, max_in_flight_requests=1),
            on_sample=on_sample,
        )
        return await scheduler.run(task.sandbox_specs(limit=1))

    outcome = asyncio.run(run())
    return outcome, samples


# --------------------------------------------------------------------------- #
# Task discovery
# --------------------------------------------------------------------------- #


_DISCOVERY_CASES = {
    "proactive_output": (
        StreamingBenchTask,
        "streamingbench_proactive",
        [
            {
                "question_id": "Proactive Output_sample_1_0",
                "task_type": "Proactive Output",
                "question": "Is the alarm ringing?",
                "time_stamp": "00:00:02",
                "ground_truth_time_stamp": "00:00:06",
                "ground_truth_output": "The alarm is ringing",
            }
        ],
    ),
    "streamarena_pro": (
        StreamArenaTask,
        "streamarena_score",
        [
            {
                "video_id": "video_1",
                "qid": 1,
                "ask_sec": "00:00:04",
                "ref_sec": "00:00:06",
                "question": "Notify me when a red car arrives",
                "answer": "A red car arrives",
                "qtype": "e",
            }
        ],
    ),
    "proactive_video_qa_web": (
        ProactiveVideoQATask,
        "proactive_video_qa_pauc",
        [
            {
                "question_id": "question_1",
                "video": "video_1.mp4",
                "duration": 6,
                "conversation": [{"time": 0.0, "role": "user", "content": "What animal appears?"}],
                "answer": [{"content": "A golden retriever.", "related_timespan": [1, 5], "reply_timespan": [1, 5]}],
            }
        ],
    ),
    "proactive_alerting": (
        OmniMMITask,
        "omnimmi_proactive_alerting",
        [{"video": "video_1.mp4", "question": "Alert me when the car arrives", "answer": [2.0, 4.0]}],
    ),
    "proactive_turntaking": (
        OmniMMITask,
        "omnimmi_proactive_turntaking",
        [{"video": "video_1.mp4", "conversation": [{"user": "Hello", "assistant": "Hi, how can I help?"}]}],
    ),
}


@pytest.mark.parametrize("name", sorted(_DISCOVERY_CASES))
def test_yaml_discovery_creates_expected_sandbox_task(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    task_type, metric, rows = _DISCOVERY_CASES[name]
    _patch_download(monkeypatch, task_type, rows)
    task = _load_task(name)
    assert isinstance(task, task_type)
    assert metric in task.aggregation()


# --------------------------------------------------------------------------- #
# StreamingBench Proactive_Output
# --------------------------------------------------------------------------- #


def test_streamingbench_proactive_polling_then_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {
            "question_id": "Proactive Output_sample_1_0",
            "task_type": "Proactive Output",
            "question": "Is the alarm ringing?",
            "time_stamp": "00:00:02",
            "ground_truth_time_stamp": "00:00:06",
            "ground_truth_output": "The alarm is ringing",
        }
    ]
    _patch_download(monkeypatch, StreamingBenchTask, rows)
    clips: list[tuple[int, int]] = []
    _patch_media(
        monkeypatch,
        StreamingBenchMedia,
        {
            "video_path": lambda self, question_id: "/synthetic/streamingbench.mp4",
            "clip": lambda self, video_path, start, end: (clips.append((int(start), int(end))) or f"/clip/{int(start)}_{int(end)}.mp4"),
        },
    )

    server = ScriptedServer(["no", "no", "no", "yes", "The alarm is ringing"])
    task = _load_task("proactive_output")
    assert isinstance(task, StreamingBenchTask)
    task.configure_sandbox(model="dummy-streamingbench", data_dir="/synthetic")
    outcome, samples = _run_scheduler(task, server.client("dummy-streamingbench"))

    assert (outcome.completed, outcome.failed) == (1, 0)
    assert server.count > 1
    # Polls before the trigger answer no; the answer request uses the same clip.
    assert len(clips) == 5
    assert clips == [(2, 3), (2, 4), (2, 5), (2, 6), (2, 6)]
    assert [_texts(body).count("Is it the right time to output") for body in server.requests] == [1, 1, 1, 1, 0]
    # The poll requests follow the official yes/no protocol and the answer
    # request carries the plain question without the yes/no trigger clause.
    for body in server.requests[:4]:
        assert "You can only answer yes or no." in _texts(body)
    assert "You can only answer yes or no." not in _texts(server.requests[-1])
    assert "Question: Is the alarm ringing?" in _texts(server.requests[-1])
    # Each request exposes the clip built for its simulated time.
    assert _media_urls(server.requests[0]) == ["/clip/2_3.mp4"]
    assert _media_urls(server.requests[-1]) == ["/clip/2_6.mp4"]

    raw = samples[0]
    assert raw.raw.state is SandboxState.FINISHED
    assert raw.metrics["streamingbench_proactive"]["answered"] == 6
    assert raw.metrics["streamingbench_proactive"]["trigger_time"] == 6
    assert raw.metrics["streamingbench_proactive"]["answer"] == "The alarm is ringing"
    assert raw.metrics["streamingbench_proactive"]["time_correct"] is True
    assert raw.metrics["streamingbench_proactive"]["answer_correct"] is True
    aggregated = task.aggregation()["streamingbench_proactive"]([raw.metrics["streamingbench_proactive"]], args=None)
    assert aggregated == {
        "total": 1,
        "time_correct": 1,
        "answer_correct": 1,
        "time_accuracy": 1.0,
        "answer_accuracy": 1.0,
        "by_task_type": {
            "Proactive Output": {
                "total": 1,
                "time_correct": 1,
                "answer_correct": 1,
                "time_accuracy": 1.0,
                "answer_accuracy": 1.0,
            }
        },
    }


def test_streamingbench_proactive_stops_at_end_margin_without_trigger(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {
            "question_id": "Proactive Output_sample_1_0",
            "task_type": "Proactive Output",
            "question": "Is the alarm ringing?",
            "time_stamp": "00:00:02",
            "ground_truth_time_stamp": "00:00:04",
            "ground_truth_output": "The alarm is ringing",
        }
    ]
    _patch_download(monkeypatch, StreamingBenchTask, rows)
    _patch_media(
        monkeypatch,
        StreamingBenchMedia,
        {
            "video_path": lambda self, question_id: "/synthetic/streamingbench.mp4",
            "clip": lambda self, video_path, start, end: f"/clip/{int(start)}_{int(end)}.mp4",
        },
    )

    server = ScriptedServer(["no"])
    task = _load_task("proactive_output")
    task.configure_sandbox(model="dummy-streamingbench", data_dir="/synthetic")
    outcome, samples = _run_scheduler(task, server.client("dummy-streamingbench"))

    assert (outcome.completed, outcome.failed) == (1, 0)
    # Polls t=3..8 and stops at ground_truth(4) + end_margin(4) = 8; no answer request.
    assert [_texts(body).count("Is it the right time to output") for body in server.requests] == [1] * 6
    assert samples[0].raw.state is SandboxState.FINISHED
    assert samples[0].metrics["streamingbench_proactive"]["answered"] is False


# --------------------------------------------------------------------------- #
# StreamArena Pro
# --------------------------------------------------------------------------- #


def test_streamarena_pro_silent_until_speak_and_judge_after(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {
            "video_id": "video_1",
            "qid": 1,
            "ask_sec": "00:00:04",
            "ref_sec": "00:00:06",
            "question": "Notify me when a red car arrives",
            "answer": "A red car arrives",
            "qtype": "e",
        }
    ]
    _patch_download(monkeypatch, StreamArenaTask, rows)
    clips: list[tuple[int, int]] = []
    _patch_media(
        monkeypatch,
        StreamArenaMedia,
        {
            "video_path": lambda self, video_id: "/synthetic/streamarena.mp4",
            "clip": lambda self, video_path, start, end: (clips.append((int(start), int(end))) or f"/clip/{int(start)}_{int(end)}.mp4"),
        },
    )

    server = ScriptedServer(["SILENT", "SILENT", "SPEAK: A red car arrives"])
    task = _load_task("streamarena_pro")
    assert isinstance(task, StreamArenaTask)
    task.configure_sandbox(model="dummy-streamarena", data_dir="/synthetic")
    order: list[str] = []

    samples: list[ProcessedSample] = []

    def on_sample(spec: SandboxSpec, result: SandboxResult) -> None:
        order.append("sandbox")
        samples.append(ProcessedSample(spec=spec, raw=result, metrics=task.process_sandbox_result(spec, result)))

    async def run() -> Any:
        scheduler = SandboxScheduler(
            task,
            server.client("dummy-streamarena"),
            RuntimeConfig(prepare_workers=1, max_in_flight_requests=1),
            on_sample=on_sample,
        )
        return await scheduler.run(task.sandbox_specs(limit=1))

    outcome = asyncio.run(run())
    assert (outcome.completed, outcome.failed) == (1, 0)
    assert server.count > 1
    # The tested model never sees the reference answer, only the question.
    assert all("A red car arrives" not in _texts(body) for body in server.requests)
    assert clips == [(2, 4), (4, 5), (5, 6)]

    assert samples[0].raw.state is SandboxState.FINISHED
    record = samples[0].metrics["streamarena_score"][0]
    assert record["qtype_public"] == "Pro"
    assert record["model_answer"] == "A red car arrives"
    assert record["e_proactive_msgs"] == [{"text": "A red car arrives", "start_vid_ts": 6.0, "vid_ts": 6.0}]
    assert record["timing_ok"] is True
    assert record["gate"] == ""
    assert record["judge_score"] is None  # accepted: waits for the separate judge

    judge_server = ScriptedServer(["Correct"], name="judge")
    processor = load_result_processor(
        {
            "factory": "aero_realtime.eval.tasks.streamarena.sandbox.StreamArenaResultProcessor",
            "backend": {"type": "openai_compatible"},
            "args": {},
        },
        judge_client_factory=lambda config: judge_server.client("judge", replica_id="judge-0"),
    )
    assert processor is not None
    assert processor.judge_client is not None

    async def judge() -> list[dict[str, Any]]:
        order.append("judge")
        try:
            return await processor.process(samples)
        finally:
            await processor.aclose()

    payloads = asyncio.run(judge())
    assert order == ["sandbox", "judge"]
    assert judge_server.count == 1
    judged = payloads[0]["streamarena_score"][0]
    assert judged["judge_score"] == 1.0
    # Ground truth reached the judge only, never a tested-model request.
    assert "A red car arrives" in _texts(judge_server.requests[0])
    assert all("A red car arrives" not in _texts(body) for body in server.requests)
    aggregated = task.aggregation()["streamarena_score"]([payloads[0]["streamarena_score"]], args=None)
    assert aggregated["total"] == 1 and aggregated["scored"] == 1 and aggregated["accuracy"] == 1.0


# --------------------------------------------------------------------------- #
# ProactiveVideoQA
# --------------------------------------------------------------------------- #


def test_proactive_video_qa_chunks_emit_and_pauc_judge(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {
            "question_id": "question_1",
            "video": "video_1.mp4",
            "duration": 6,
            "conversation": [{"time": 0.0, "role": "user", "content": "What animal appears?"}],
            "answer": [
                {"content": "A golden retriever.", "related_timespan": [1, 5], "reply_timespan": [1, 5]},
            ],
        }
    ]
    _patch_download(monkeypatch, ProactiveVideoQATask, rows)
    clips: list[tuple[int, int]] = []
    _patch_media(
        monkeypatch,
        ProactiveVideoQAMedia,
        {
            "video_path": lambda self, domain, video: "/synthetic/proactive_video_qa.mp4",
            "clip": lambda self, video_path, start, end: (clips.append((int(start), int(end))) or f"/clip/{int(start)}_{int(end)}.mp4"),
        },
    )

    server = ScriptedServer(
        ["I have no answer.", "I have a new answer.\nA dog.", "I have the same answer."]
    )
    task = _load_task("proactive_video_qa_web")
    assert isinstance(task, ProactiveVideoQATask)
    task.configure_sandbox(model="dummy-proactive-video-qa", data_dir="/synthetic")

    order: list[str] = []
    samples: list[ProcessedSample] = []

    def on_sample(spec: SandboxSpec, result: SandboxResult) -> None:
        order.append("sandbox")
        samples.append(ProcessedSample(spec=spec, raw=result, metrics=task.process_sandbox_result(spec, result)))

    async def run() -> Any:
        scheduler = SandboxScheduler(
            task,
            server.client("dummy-proactive-video-qa"),
            RuntimeConfig(prepare_workers=1, max_in_flight_requests=1),
            on_sample=on_sample,
        )
        return await scheduler.run(task.sandbox_specs(limit=1))

    outcome = asyncio.run(run())
    assert (outcome.completed, outcome.failed) == (1, 0)
    assert server.count > 1
    assert clips == [(0, 2), (2, 4), (4, 6)]
    # The tested model never receives the released answer.
    assert all("A golden retriever." not in _texts(body) for body in server.requests)
    # Only emitted answers are fed back as the previous answer.
    assert _texts(server.requests[2]).count("A dog.") >= 1

    assert samples[0].raw.state is SandboxState.FINISHED
    record = samples[0].metrics["proactive_video_qa_pauc"]
    assert record["question_id"] == "question_1"
    assert record["model_response_list"] == [{"time": 4.0, "content": "A dog."}]
    assert record["judged"] is False

    judge_server = ScriptedServer(["3"], name="judge")
    processor = load_result_processor(
        {
            "factory": "aero_realtime.eval.tasks.proactive_video_qa.sandbox.ProactiveVideoQAResultProcessor",
            "backend": {"type": "openai_compatible"},
            "args": {},
        },
        judge_client_factory=lambda config: judge_server.client("judge", replica_id="judge-0"),
    )
    assert processor is not None
    assert processor.judge_client is not None

    async def judge() -> list[dict[str, Any]]:
        order.append("judge")
        try:
            return await processor.process(samples)
        finally:
            await processor.aclose()

    payloads = asyncio.run(judge())
    assert order == ["sandbox", "judge"]
    assert judge_server.count == 1
    judged = payloads[0]["proactive_video_qa_pauc"]
    assert judged["judged"] is True
    assert judged["answer"][0]["judge_scores"] == {4.0: 2}
    assert judged["pauc"]["num_videos"] == 1 and judged["pauc"]["num_turns"] == 1
    aggregated = task.aggregation()["proactive_video_qa_pauc"]([judged], args=None)
    assert aggregated["num_turns"] == 1 and aggregated["total"] == 1


# --------------------------------------------------------------------------- #
# OmniMMI PA + PT
# --------------------------------------------------------------------------- #


def test_omnimmi_proactive_alerting_streams_and_records_times(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{"video": "video_1.mp4", "question": "Alert me when the car arrives", "answer": [2.0, 4.0]}]
    _patch_download(monkeypatch, OmniMMITask, rows)
    clips: list[tuple[int, int]] = []
    _patch_media(
        monkeypatch,
        OmniMMIMedia,
        {
            "source_path": lambda self, media_dir, filename: "/synthetic/omnimmi.mp4",
            "video_length_seconds": staticmethod(lambda video_path: 8.0),
            "clip": lambda self, source_path, start, end, *, media_dir: (clips.append((int(start), int(end))) or f"/clip/{int(start)}_{int(end)}.mp4"),
            "segment": lambda self, source_path, start, end, *, media_dir: f"/segment/{int(start)}_{int(end)}.mp4",
            "prefix": lambda self, source_path, end, segments, *, media_dir: f"/prefix/{int(end)}.mp4",
        },
    )

    server = ScriptedServer(["SILENT", "SILENT", "The car arrives!", "The car arrives!", "SILENT"])
    task = _load_task("proactive_alerting")
    assert isinstance(task, OmniMMITask)
    task.configure_sandbox(model="dummy-omnimmi", data_dir="/synthetic")
    outcome, samples = _run_scheduler(task, server.client("dummy-omnimmi"))

    assert (outcome.completed, outcome.failed) == (1, 0)
    assert server.count > 1
    # Every poll exposes the growing streamed prefix at the sandbox's cadence,
    # and never a full-video clip.
    assert _media_urls(server.requests[0]) == ["/prefix/1.mp4"]
    assert _media_urls(server.requests[-1]) == [f"/prefix/{server.count}.mp4"]
    assert [_media_urls(body) for body in server.requests] == [
        [f"/prefix/{second}.mp4"] for second in range(1, server.count + 1)
    ]
    # The proactive question is visible, but the ground-truth answer interval
    # (the alert target) never leaks into any tested-model request.
    assert all("Alert me when the car arrives" in _texts(body) for body in server.requests)
    assert all("[2.0, 4.0]" not in _texts(body) for body in server.requests)

    assert samples[0].raw.state is SandboxState.FINISHED
    record = samples[0].metrics["omnimmi_proactive_alerting"]
    assert record["kind"] == "pa"
    assert record["answer"] == [2.0, 4.0]
    assert record["pred"] == [3.0, 4.0]
    aggregated = task.aggregation()["omnimmi_proactive_alerting"]([record], args=None)
    assert aggregated == {"total": 1, "accuracy": 1.0, "precision": 1.0, "iou": 0.5}


def test_omnimmi_proactive_turntaking_refrains_from_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [
        {
            "video": "video_1.mp4",
            "conversation": [{"user": "Hello", "assistant": "Hi, how can I help?"}],
        }
    ]
    _patch_download(monkeypatch, OmniMMITask, rows)
    _patch_media(
        monkeypatch,
        OmniMMIMedia,
        {
            "source_path": lambda self, media_dir, filename: "/synthetic/omnimmi.mp4",
            "video_length_seconds": staticmethod(lambda video_path: 8.0),
            "clip": lambda self, source_path, start, end, *, media_dir: f"/clip/{int(start)}_{int(end)}.mp4",
            "segment": lambda self, source_path, start, end, *, media_dir: f"/segment/{int(start)}_{int(end)}.mp4",
            "prefix": lambda self, source_path, end, segments, *, media_dir: f"/prefix/{int(end)}.mp4",
        },
    )

    # The official no-turn token; an empty OpenAI content is a protocol error.
    server = ScriptedServer(["<2>"])
    task = _load_task("proactive_turntaking")
    assert isinstance(task, OmniMMITask)
    task.configure_sandbox(model="dummy-omnimmi", data_dir="/synthetic")
    outcome, samples = _run_scheduler(task, server.client("dummy-omnimmi"))

    assert (outcome.completed, outcome.failed) == (1, 0)
    # PT is a single decision request: the model must refrain from taking a turn.
    assert server.count == 1
    # The intended late-video request exposes only the prefix up to the query
    # point (duration 8 - query_margin_frames(5)/frame_fps(1) = 3s) and carries
    # the released conversation with both human and assistant turns.
    assert _media_urls(server.requests[0]) == ["/clip/0_3.mp4"]
    request_text = _texts(server.requests[0])
    assert "Hello" in request_text
    assert "Hi, how can I help?" in request_text
    assert request_text.index("Hello") < request_text.index("Hi, how can I help?")

    assert samples[0].raw.state is SandboxState.FINISHED
    record = samples[0].metrics["omnimmi_proactive_turntaking"]
    assert record["kind"] == "pt"
    # Silence / no-turn is the success decision the PT scorer credits.
    assert record["pred"] == "<2>"
    assert record["conversation"] == [{"user": "Hello", "assistant": "Hi, how can I help?"}]
    aggregated = task.aggregation()["omnimmi_proactive_turntaking"]([record], args=None)
    assert aggregated == {"total": 1, "hits": 1, "accuracy": 1.0}


# --------------------------------------------------------------------------- #
# OVO-Bench forward regression
# --------------------------------------------------------------------------- #


def test_ovobench_forward_multi_round(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    doc = {
        "id": 1468,
        "task": "CRR",
        "question": "Is the activity complete?",
        "answer": "yes",
        "test_info": [
            {"type": "step", "step": "first"},
            {"type": "step", "step": "second"},
        ],
    }
    _patch_download(monkeypatch, OVOBenchTask, [doc])
    for round_idx in range(2):
        (tmp_path / f"1468_{round_idx}.mp4").touch()

    task = _load_task("ovo_forward")
    assert isinstance(task, OVOBenchTask)
    task.configure_sandbox(model="dummy-ovo", data_dir=str(tmp_path))

    server = ScriptedServer(["yes"])
    outcome, samples = _run_scheduler(task, server.client("dummy-ovo"))

    assert (outcome.completed, outcome.failed) == (1, 0)
    assert task.config.generation_kwargs["max_tokens"] == 128
    assert task.config.generation_kwargs["temperature"] == 0
    assert task.sandbox_config == {"model": "dummy-ovo"}
    assert samples[0].raw.state is SandboxState.FINISHED
    assert samples[0].raw.output == ["yes", "yes"]
    assert task.process_sandbox_result(samples[0].spec, samples[0].raw)["forward_acc"]["test_info"][1]["response"] == "yes"


# --------------------------------------------------------------------------- #
# Scheduler prefetch and isolation
# --------------------------------------------------------------------------- #


class _ProbeSandbox(BaseSandbox):
    """Emits a configurable number of sequential rounds, one request at a time."""

    def __init__(self, spec: SandboxSpec, task: _ProbeTask) -> None:
        super().__init__(spec)
        self._task = task
        self._round = 0

    async def _prepare(self) -> None:
        self._task.prepared.append(self.sandbox_id)

    async def _next_request(self) -> ModelRequest | None:
        if self._round >= self._task.rounds:
            return None
        self._round += 1
        return ModelRequest(
            request_id=f"{self.sandbox_id}:{self._round}",
            sandbox_id=self.sandbox_id,
            model="probe",
            payload={"messages": []},
            generation={},
        )

    async def _apply_response(self, response: ModelResponse) -> None:
        return None

    def _done(self) -> bool:
        return self._round >= self._task.rounds

    def _result(self) -> SandboxResult:
        return SandboxResult(output="ok")


class _ProbeTask:
    def __init__(self, count: int, *, rounds: int = 2) -> None:
        self._count = count
        self.rounds = rounds
        self.prepared: list[str] = []

    async def create_sandbox(self, spec: SandboxSpec) -> _ProbeSandbox:
        return _ProbeSandbox(spec, self)

    def specs(self):
        for index in range(self._count):
            yield SandboxSpec(sandbox_id=f"probe:{index}", doc_id=index, split="test")


class _GatedClient(ModelClient):
    """Blocks each request until released and detects concurrent duplicates.

    ``duplicate`` becomes True the moment the same ``sandbox_id`` is observed in
    two simultaneously outstanding requests, so it is a real overlap detector.
    ``outstanding`` exposes the current number of in-flight requests for the
    positive-control test.
    """

    def __init__(self, gate: int) -> None:
        self._gate = gate
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.concurrent = 0
        self.max_concurrent = 0
        self._in_flight: set[str] = set()
        self.duplicate = False
        self.per_sandbox: dict[str, int] = {}

    @property
    def outstanding(self) -> int:
        return len(self._in_flight)

    async def execute(self, request: ModelRequest) -> ModelResponse:
        self.per_sandbox[request.sandbox_id] = self.per_sandbox.get(request.sandbox_id, 0) + 1
        if request.sandbox_id in self._in_flight:
            self.duplicate = True
        self._in_flight.add(request.sandbox_id)
        self.concurrent += 1
        self.max_concurrent = max(self.max_concurrent, self.concurrent)
        if self.concurrent >= self._gate:
            self.entered.set()
        await self.release.wait()
        self.concurrent -= 1
        self._in_flight.discard(request.sandbox_id)
        return ModelResponse(request_id=request.request_id, output="ok")

    async def close(self) -> None:
        return None


def test_scheduler_prepares_ahead_while_inference_blocked() -> None:
    async def scenario() -> tuple[int, Any]:
        task = _ProbeTask(3)
        client = _GatedClient(gate=1)
        scheduler = SandboxScheduler(
            task,
            client,
            RuntimeConfig(prepare_workers=1, max_prepared_sandboxes=4, max_ready_requests=4, max_in_flight_requests=1),
        )
        runner = asyncio.ensure_future(scheduler.run(task.specs()))
        await asyncio.wait_for(client.entered.wait(), timeout=5)
        for _ in range(200):
            if len(task.prepared) >= 3:
                break
            await asyncio.sleep(0.01)
        prepared_while_blocked = len(task.prepared)
        client.release.set()
        return prepared_while_blocked, await runner

    prepared_while_blocked, outcome = asyncio.run(scenario())
    assert prepared_while_blocked == 3
    assert (outcome.completed, outcome.failed) == (3, 0)


def test_scheduler_backend_concurrency_exceeds_prepare_workers() -> None:
    async def scenario() -> _GatedClient:
        task = _ProbeTask(3)
        client = _GatedClient(gate=3)
        scheduler = SandboxScheduler(
            task,
            client,
            RuntimeConfig(prepare_workers=1, max_prepared_sandboxes=4, max_ready_requests=4, max_in_flight_requests=3),
        )
        runner = asyncio.ensure_future(scheduler.run(task.specs()))
        await asyncio.wait_for(client.entered.wait(), timeout=5)
        client.release.set()
        outcome = await runner
        assert (outcome.completed, outcome.failed) == (3, 0)
        return client

    client = asyncio.run(scenario())
    assert client.max_concurrent == 3
    assert client.duplicate is False


def test_scheduler_never_has_two_outstanding_requests_per_sandbox() -> None:
    async def scenario() -> tuple[_GatedClient, int, Any]:
        task = _ProbeTask(4, rounds=2)
        client = _GatedClient(gate=4)
        scheduler = SandboxScheduler(
            task,
            client,
            RuntimeConfig(prepare_workers=2, max_prepared_sandboxes=8, max_ready_requests=8, max_in_flight_requests=4),
        )
        runner = asyncio.ensure_future(scheduler.run(task.specs()))
        await asyncio.wait_for(client.entered.wait(), timeout=5)
        # Four sandboxes now have their first of two rounds in flight at once.
        outstanding = client.outstanding
        duplicate_while_blocked = client.duplicate
        client.release.set()
        outcome = await runner
        assert duplicate_while_blocked is False
        return client, outstanding, outcome

    client, outstanding, outcome = asyncio.run(scenario())
    # A single round in flight per sandbox, across four sandboxes simultaneously.
    assert outstanding == 4
    # The detector never saw a sandbox twice at once, and every sandbox really
    # did issue both of its requests.
    assert client.duplicate is False
    assert set(client.per_sandbox.values()) == {2}
    assert (outcome.completed, outcome.failed) == (4, 0)


def test_overlap_detector_can_observe_a_duplicate() -> None:
    """Positive control: the isolation detector is not vacuous.

    Two simultaneous executions for the same ``sandbox_id`` must set
    ``duplicate``; otherwise the isolation test could never fail.
    """

    async def scenario() -> bool:
        client = _GatedClient(gate=2)

        def request() -> ModelRequest:
            return ModelRequest(
                request_id="r",
                sandbox_id="same",
                model="probe",
                payload={},
                generation={},
            )

        first = asyncio.ensure_future(client.execute(request()))
        second = asyncio.ensure_future(client.execute(request()))
        await asyncio.wait_for(client.entered.wait(), timeout=5)
        client.release.set()
        await asyncio.gather(first, second)
        return client.duplicate

    assert asyncio.run(scenario()) is True


# --------------------------------------------------------------------------- #
# Hydra config logging, redaction, and output
# --------------------------------------------------------------------------- #


def test_hydra_config_resolution_redaction_and_output(tmp_path: Path) -> None:
    output_dir = tmp_path / "results"

    with hydra.initialize_config_dir(config_dir=str(CONFIGS_DIR.resolve()), version_base=None):
        config = hydra.compose(
            config_name="eval_config",
            overrides=[
                "task=streamingbench",
                "eval_config.task.names=[proactive_output]",
                "eval_config.backend.model_args.model=dummy-model",
                "eval_config.backend.replicas.0.api_key=SEKRET",
                "eval_config.runtime.max_in_flight_requests=2",
                f"eval_config.output.dir={output_dir}",
            ],
        )
    resolved = resolved_eval_config(config)

    assert resolved["task"]["names"] == ["proactive_output"]
    assert resolved["backend"]["model_args"]["model"] == "dummy-model"
    assert resolved["backend"]["replicas"][0]["api_key"] == "SEKRET"
    assert resolved["runtime"]["max_in_flight_requests"] == 2
    assert resolved["output"]["dir"] == str(output_dir)
    assert resolved["task"]["result_processor"]["factory"].endswith("StreamingBenchResultProcessor")
    assert resolved["runtime"]["prepare_workers"] == 4

    config_path = write_runtime_config(resolved, output_dir)
    logged = config_path.read_text(encoding="utf-8")
    assert "SEKRET" not in logged
    assert "***" in logged
    assert "dummy-model" in logged

    spec = SandboxSpec(sandbox_id="proactive_output:test:0", doc_id=0, split="test")
    result = SandboxResult(output={"answered": 3, "dialog_history": []}, metadata={"kind": "proactive"})
    writer = SampleWriter(output_dir, task_name="proactive_output", file_name="proactive_output.samples.jsonl")
    record = writer.write(spec, result, {"streamingbench_proactive": {"answered": 3}}, duration=0.25)
    writer.close()

    assert record["task"] == "proactive_output"
    assert record["state"] == "finished"
    lines = [json.loads(line) for line in (output_dir / "proactive_output.samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    assert lines[0]["doc_id"] == 0 and lines[0]["metrics"]["streamingbench_proactive"]["answered"] == 3
    assert lines[0]["duration_seconds"] == 0.25

    aggregate_path = write_aggregate(
        output_dir,
        {"config": str(config_path), "tasks": [{"task": "proactive_output", "completed": 1, "failed": 0}]},
    )
    aggregate = json.loads(aggregate_path.read_text(encoding="utf-8"))
    assert aggregate["tasks"][0]["task"] == "proactive_output"
    assert aggregate["tasks"][0]["failed"] == 0
