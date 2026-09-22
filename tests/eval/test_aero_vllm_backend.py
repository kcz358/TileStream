# coding=utf-8
"""No-GPU structural tests for the in-process Aero vLLM backend.

These tests never start a real vLLM engine. They fake the vLLM surface to
verify lazy imports, dependency errors, Aero model-class selection, request-ID
and token-feedback wiring, engine shutdown, and the exposed backend contract.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import ClassVar

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.backends import aero_vllm
from aero_realtime.eval.backends.aero_vllm import AeroVLLMBackend


def _run(coro):
    return asyncio.run(coro)


class _FakeChoice:
    def __init__(self, text: str, token_ids: list[int], finish_reason=None) -> None:
        self.text = text
        self.token_ids = token_ids
        self.finish_reason = finish_reason


class _FakeOutput:
    def __init__(self, choices: list[_FakeChoice]) -> None:
        self.outputs = choices


class _FakeEngine:
    def __init__(self) -> None:
        self.model_config = {"config": True}
        self.shutdown_calls = 0
        self.stream_texts = ["he", "llo"]
        self.generate_calls: list[dict] = []

    async def generate(self, inputs, sampling_params, request_id):
        self.generate_calls.append(
            {"inputs": inputs, "sampling_params": sampling_params, "request_id": request_id}
        )
        if isinstance(inputs, dict):
            yield _FakeOutput([_FakeChoice("answer", [1, 2, 3], "stop")])
            return
        async for _ in inputs:
            pass
        for index, text in enumerate(self.stream_texts):
            yield _FakeOutput([_FakeChoice(text, [100 + index], "stop")])

    def shutdown(self) -> None:
        self.shutdown_calls += 1


class _FakeEngineArgs:
    last_kwargs: dict | None = None

    def __init__(self, **kwargs) -> None:
        _FakeEngineArgs.last_kwargs = kwargs
        self.kwargs = kwargs


class _FakeAsyncLLM:
    created: ClassVar[list[_FakeAsyncLLM]] = []

    def __init__(self, engine_args) -> None:
        self.engine_args = engine_args
        self.model_config = {"config": True}
        self.engine = _FakeEngine()
        _FakeAsyncLLM.created.append(self)

    @classmethod
    def from_engine_args(cls, engine_args):
        return cls(engine_args)

    async def generate(self, inputs, sampling_params, request_id):
        async for output in self.engine.generate(inputs, sampling_params, request_id):
            yield output

    def shutdown(self) -> None:
        self.engine.shutdown()


RECORDED_CALLS: list[tuple] = []


class _RecordingModel:
    """Records buffer_realtime_omni calls and yields canned prompts."""

    def __init__(self, name: str) -> None:
        self.name = name

    async def buffer_realtime_omni(self, chunks, feedback, model_config):
        RECORDED_CALLS.append((self.name, chunks, feedback, model_config))
        async for _ in chunks:
            pass
        yield {"prompt": f"{self.name}-prompt"}


class _FakeSamplingParams:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


class _FakeRequestOutputKind:
    DELTA = "DELTA"


class _FakeStreamingInput:
    def __init__(self, prompt) -> None:
        self.prompt = prompt


@pytest.fixture()
def fake_vllm(monkeypatch):
    _FakeAsyncLLM.created = []
    RECORDED_CALLS.clear()
    regular = type("Regular", (_RecordingModel,), {})("regular")
    codec = type("Codec", (_RecordingModel,), {})("codec")
    components = {
        "AsyncEngineArgs": _FakeEngineArgs,
        "AsyncLLM": _FakeAsyncLLM,
        "SamplingParams": _FakeSamplingParams,
        "RequestOutputKind": _FakeRequestOutputKind,
        "StreamingInput": _FakeStreamingInput,
        "AeroRealtimeForConditionalGeneration": regular,
        "AeroRealtimeCodecForConditionalGeneration": codec,
    }
    monkeypatch.setattr(aero_vllm, "_import_vllm", lambda: components)
    return components


def _request(capability: str, payload, *, request_id: str = "req-1") -> ModelRequest:
    return ModelRequest(
        request_id=request_id,
        sandbox_id="s0",
        model="aero",
        payload=payload,
        generation={},
        capability=capability,
    )


async def _drain_chunks():
    yield {"audio": [0.0]}


def test_import_does_not_require_vllm():
    code = (
        "import sys\n"
        "import aero_realtime.eval.backends as b\n"
        "import aero_realtime.eval.backends.aero_vllm as m\n"
        "assert 'vllm' not in sys.modules, 'vllm imported eagerly'\n"
        "assert b.AeroVLLMBackend is m.AeroVLLMBackend\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(SRC)},
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_constructing_without_vllm_raises_clear_dependency_error(monkeypatch):
    def _boom():
        raise ImportError("AeroVLLMBackend requires vLLM with Aero Realtime support")

    monkeypatch.setattr(aero_vllm, "_import_vllm", _boom)
    backend = AeroVLLMBackend(replica_id="r", model="aero")

    async def scenario():
        return await backend.execute(_request("chat", {"prompt": "hi"}))

    response = _run(scenario())
    assert response.error is not None
    assert "requires vLLM" in response.error
    _run(backend.close())


def test_real_import_helper_raises_import_error_without_vllm(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", None)
    with pytest.raises(ImportError, match="requires vLLM"):
        aero_vllm._import_vllm()


def test_engine_args_are_merged_and_validated():
    backend = AeroVLLMBackend(
        replica_id="r",
        model="aero-model",
        engine_args={"tensor_parallel_size": 2, "max_model_len": 4096},
    )
    assert backend._engine_args["model"] == "aero-model"
    assert backend._engine_args["tensor_parallel_size"] == 2
    assert backend._engine_args["max_model_len"] == 4096
    assert backend._engine_args["limit_mm_per_prompt"] == {"video": 1, "audio": 1}
    with pytest.raises(ValueError, match="unsupported engine_args"):
        AeroVLLMBackend(replica_id="r", model="m", engine_args={"bogus": 1})


def test_capabilities_and_capacity():
    backend = AeroVLLMBackend(replica_id="r", model="aero", max_concurrency=3)
    assert backend.capabilities == frozenset({"chat", "stream"})
    assert backend.capacity.max_concurrency == 3
    _run(backend.close())


def test_chat_selects_regular_and_normalizes_output(fake_vllm):
    backend = AeroVLLMBackend(replica_id="r", model="aero")
    response = _run(
        backend.execute(
            _request(
                "chat",
                {
                    "prompt": "describe",
                    "video": ("frames", {"fps": 1.0}),
                    "audio": [0.0],
                    "fps": 2.0,
                },
            )
        )
    )
    assert response.error is None
    assert response.output == "answer"
    assert response.metadata["capability"] == "chat"
    assert response.metadata["finish_reason"] == "stop"
    assert response.metadata["token_ids"] == [1, 2, 3]
    assert response.usage["completion_tokens"] == 3
    engine = _FakeAsyncLLM.created[0]
    assert isinstance(engine, _FakeAsyncLLM)
    _run(backend.close())


def test_stream_variant_selects_codec_class(fake_vllm):
    backend = AeroVLLMBackend(replica_id="r", model="aero")
    response = _run(
        backend.execute(
            _request(
                "stream",
                {"chunks": _drain_chunks(), "model_variant": "codec"},
            )
        )
    )
    assert response.error is None
    assert response.metadata["model_variant"] == "codec"
    assert RECORDED_CALLS and RECORDED_CALLS[0][0] == "codec"
    _run(backend.close())


def test_stream_variant_defaults_to_regular(fake_vllm):
    backend = AeroVLLMBackend(replica_id="r", model="aero")
    response = _run(backend.execute(_request("stream", {"chunks": _drain_chunks()})))
    assert response.error is None
    assert response.metadata["model_variant"] == "regular"
    assert RECORDED_CALLS[0][0] == "regular"
    _run(backend.close())


def test_unknown_variant_is_structured_error(fake_vllm):
    backend = AeroVLLMBackend(replica_id="r", model="aero")
    response = _run(
        backend.execute(
            _request("stream", {"chunks": _drain_chunks(), "model_variant": "nope"})
        )
    )
    assert response.error is not None
    assert "model_variant" in response.error
    _run(backend.close())


def test_stream_wires_request_id_and_token_feedback(fake_vllm):
    backend = AeroVLLMBackend(replica_id="r", model="aero")
    response = _run(
        backend.execute(
            _request("stream", {"chunks": _drain_chunks()}, request_id="req-feedback")
        )
    )
    assert response.error is None
    assert response.output == "hello"
    assert response.metadata["token_ids"] == [100, 101]
    engine = _FakeAsyncLLM.created[0].engine
    assert engine.generate_calls[0]["request_id"] == "req-feedback"
    feedback = RECORDED_CALLS[0][2]
    assert feedback.get_nowait() == [100]
    assert feedback.get_nowait() == [101]
    _run(backend.close())


def test_close_shuts_engine_and_is_idempotent(fake_vllm):
    backend = AeroVLLMBackend(replica_id="r", model="aero")

    async def scenario():
        await backend.execute(_request("chat", {"prompt": "hi"}))
        engine = _FakeAsyncLLM.created[0].engine
        await backend.close()
        await backend.close()
        return engine

    engine = _run(scenario())
    assert engine.shutdown_calls == 1
    response = _run(backend.execute(_request("chat", {"prompt": "hi"})))
    assert response.error is not None
    assert "closed" in response.error


def test_engine_is_not_constructed_until_first_execute(fake_vllm):
    backend = AeroVLLMBackend(replica_id="r", model="aero")
    assert _FakeAsyncLLM.created == []
    _run(backend.execute(_request("chat", {"prompt": "hi"})))
    assert len(_FakeAsyncLLM.created) == 1
    _run(backend.close())


def test_unsupported_capability_is_structured_error(fake_vllm):
    backend = AeroVLLMBackend(replica_id="r", model="aero", capabilities=frozenset({"chat"}))
    response = _run(backend.execute(_request("stream", {"chunks": _drain_chunks()})))
    assert response.error is not None
    assert "unsupported capability" in response.error
    _run(backend.close())
