# coding=utf-8
"""Tests for the OpenAI-compatible backend against the dummy HTTP server."""

from __future__ import annotations

import asyncio
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.backends.openai_compatible import OpenAICompatibleBackend

SERVER = REPO_ROOT / "examples" / "eval" / "dummy_oai_server.py"
MODEL = "dummy-ovo"


def _run(coro):
    return asyncio.run(coro)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_ready(port: int, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            response = httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=1.0)
            if response.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    raise RuntimeError("dummy server did not become ready")


@pytest.fixture(scope="module")
def server_base_url():
    port = _free_port()
    rules = {"capital": "A", r"\bB\b": "B"}
    rules_path = Path(__file__).resolve().parent / "_dummy_rules.json"
    rules_path.write_text(json.dumps(rules), encoding="utf-8")
    process = subprocess.Popen(
        [
            sys.executable,
            str(SERVER),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--model",
            MODEL,
            "--response-rules",
            str(rules_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_ready(port)
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        rules_path.unlink(missing_ok=True)


def _request(
    request_id: str = "r0",
    *,
    model: str = MODEL,
    messages: list[dict] | None = None,
    generation: dict | None = None,
    session_id: str | None = None,
) -> ModelRequest:
    return ModelRequest(
        request_id=request_id,
        sandbox_id="s0",
        model=model,
        payload={"messages": messages if messages is not None else [{"role": "user", "content": "capital?"}]},
        generation=generation or {},
        session_id=session_id,
    )


def test_models_endpoint_reachable(server_base_url):
    response = httpx.get(f"{server_base_url}/models", timeout=5.0)
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "list"
    assert data["data"][0]["id"] == MODEL


def test_chat_success_parses_response(server_base_url):
    async def scenario():
        backend = OpenAICompatibleBackend(
            replica_id="replica-0", base_url=server_base_url, model=MODEL
        )
        try:
            return await backend.execute(_request("req-1", session_id="sess-1"))
        finally:
            await backend.close()

    response = _run(scenario())
    assert response.error is None
    assert response.request_id == "req-1"
    assert response.session_id == "sess-1"
    assert response.output == "A"
    assert response.usage["total_tokens"] == response.usage["prompt_tokens"] + response.usage["completion_tokens"]
    assert response.metadata["response_id"].startswith("chatcmpl-")
    assert response.metadata["finish_reason"] == "stop"
    assert response.metadata["model"] == MODEL


def test_response_rules_are_deterministic(server_base_url):
    async def scenario():
        backend = OpenAICompatibleBackend(
            replica_id="replica-0", base_url=server_base_url, model=MODEL
        )
        try:
            return await backend.execute(
                _request(messages=[{"role": "user", "content": "choose B"}])
            )
        finally:
            await backend.close()

    response = _run(scenario())
    assert response.error is None
    assert response.output == "B"


def test_request_model_falls_back_to_backend(server_base_url):
    async def scenario():
        backend = OpenAICompatibleBackend(
            replica_id="replica-0", base_url=server_base_url, model=MODEL
        )
        try:
            return await backend.execute(_request(model=""))
        finally:
            await backend.close()

    response = _run(scenario())
    assert response.error is None
    assert response.metadata["model"] == MODEL


def test_unsupported_generation_setting_is_structured_error(server_base_url):
    async def scenario():
        backend = OpenAICompatibleBackend(
            replica_id="replica-0", base_url=server_base_url, model=MODEL
        )
        try:
            return await backend.execute(_request("req-x", generation={"max_new_tokens": 8}))
        finally:
            await backend.close()

    response = _run(scenario())
    assert response.error is not None
    assert "max_new_tokens" in response.error
    assert response.request_id == "req-x"


def test_bad_url_and_non_2xx_return_errors():
    async def bad_path():
        backend = OpenAICompatibleBackend(
            replica_id="r", base_url="http://127.0.0.1:1/v1", model=MODEL
        )
        try:
            return await backend.execute(_request())
        finally:
            await backend.close()

    response = _run(bad_path())
    assert response.error is not None
    assert response.output is None
    assert response.request_id == "r0"


def test_timeout_returns_error():
    async def scenario():
        backend = OpenAICompatibleBackend(
            replica_id="r",
            base_url="http://10.255.255.1/v1",
            model=MODEL,
            timeout=0.2,
        )
        try:
            return await backend.execute(_request())
        finally:
            await backend.close()

    response = _run(scenario())
    assert response.error is not None
    assert "Timeout" in response.error


def test_close_is_idempotent(server_base_url):
    async def scenario():
        backend = OpenAICompatibleBackend(
            replica_id="r", base_url=server_base_url, model=MODEL
        )
        await backend.close()
        await backend.close()
        return await backend.execute(_request())

    response = _run(scenario())
    assert response.error is not None
    assert "closed" in response.error


def test_capabilities_and_capacity(server_base_url):
    backend = OpenAICompatibleBackend(
        replica_id="r", base_url=server_base_url, model=MODEL, max_concurrency=4
    )
    assert backend.capabilities == frozenset({"chat"})
    assert backend.capacity.max_concurrency == 4
    _run(backend.close())
