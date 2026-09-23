from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
from datasets import Dataset, DatasetDict
from fastapi import FastAPI
from lmms_eval.tasks import TaskManager

from aero_realtime.eval.backends.openai_compatible import OpenAICompatibleBackend
from aero_realtime.eval.clients.pooled import BackendReplica, PooledModelClient
from aero_realtime.eval.runtime.scheduler import RuntimeConfig, SandboxScheduler
from aero_realtime.eval.tasks.ovobench import OVOBenchTask


def test_ovobench_yaml_runs_forward_sandbox_through_oai(monkeypatch, tmp_path: Path) -> None:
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

    def load_fixture(self, dataset_kwargs=None) -> None:
        self.dataset = DatasetDict({"test": Dataset.from_list([doc])})
        self.dataset_no_image = self.dataset

    monkeypatch.setattr(OVOBenchTask, "download", load_fixture)
    for round_idx in range(2):
        (tmp_path / f"1468_{round_idx}.mp4").touch()

    tasks_dir = Path(__file__).parents[2] / "src" / "aero_realtime" / "eval" / "tasks"
    manager = TaskManager(include_path=str(tasks_dir), include_defaults=False)
    task = manager.load_task_or_group("ovo_forward", task_type="chat")["ovo_forward"]
    task.configure_sandbox(model="dummy-ovo", data_dir=str(tmp_path))

    backend = OpenAICompatibleBackend(
        replica_id="dummy-0",
        base_url="http://dummy/v1",
        model="dummy-ovo",
        max_concurrency=1,
    )
    asyncio.run(backend._client.aclose())
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat_completions() -> dict:
        return {
            "id": "dummy",
            "object": "chat.completion",
            "model": "dummy-ovo",
            "choices": [{"message": {"role": "assistant", "content": "yes"}}],
        }

    backend._client = httpx.AsyncClient(
        base_url="http://dummy/v1/",
        transport=httpx.ASGITransport(app=app),
    )
    client = PooledModelClient([BackendReplica("dummy-0", backend)])
    samples = []

    async def run() -> None:
        scheduler = SandboxScheduler(
            task,
            client,
            RuntimeConfig(prepare_workers=1, max_prepared_sandboxes=1, max_in_flight_requests=1),
            on_sample=lambda spec, result: samples.append((spec, result)),
        )
        outcome = await scheduler.run(task.sandbox_specs(limit=1))
        assert outcome.completed == 1
        assert outcome.failed == 0

    asyncio.run(run())

    assert isinstance(task, OVOBenchTask)
    assert task.config.generation_kwargs["max_tokens"] == 128
    assert task.config.generation_kwargs["temperature"] == 0
    assert task.sandbox_config == {"model": "dummy-ovo"}
    assert samples[0][1].output == ["yes", "yes"]
    assert task.process_sandbox_result(*samples[0])["forward_acc"]["test_info"][1]["response"] == "yes"
