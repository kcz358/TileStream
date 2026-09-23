# coding=utf-8
"""OpenAI-compatible HTTP model backend.

``OpenAICompatibleBackend`` calls an OpenAI-compatible ``/v1/chat/completions``
endpoint using ``httpx.AsyncClient``. It translates benchmark-neutral chat
requests into the OpenAI request body and maps the response back into a
:class:`~aero_realtime.eval.api.response.ModelResponse`.

Failures (timeouts, non-2xx statuses, malformed JSON, protocol violations such
as missing ``choices`` or empty content) are returned as a ``ModelResponse``
with ``error`` set rather than raised, matching the pooled client's behavior.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from aero_realtime.eval.api.backend import BackendCapacity, ModelBackend
from aero_realtime.eval.api.request import ModelRequest
from aero_realtime.eval.api.response import ModelResponse

_UNSUPPORTED_GENERATION_KEYS = frozenset(
    {
        "max_new_tokens",
        "do_sample",
        "temperature_new",
    }
)

_CHAT_COMPLETIONS_PATH = "chat/completions"


class OpenAICompatibleBackend(ModelBackend):
    """A single OpenAI-compatible HTTP backend replica.

    Unsupported generation settings (vLLM/LMMs-Eval style keys such as
    ``max_new_tokens``) are rejected with a ``ValueError`` so that a caller
    never silently loses sampling configuration.
    """

    def __init__(
        self,
        *,
        replica_id: str,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_concurrency: int = 1,
        capabilities: frozenset[str] = frozenset({"chat"}),
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")
        self._replica_id = replica_id
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._capabilities = frozenset(capabilities)
        self._capacity = BackendCapacity(max_concurrency=max_concurrency)
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=headers,
            timeout=timeout,
        )
        self._closed = False

    @property
    def replica_id(self) -> str:
        return self._replica_id

    @property
    def capabilities(self) -> frozenset[str]:
        return self._capabilities

    @property
    def capacity(self) -> BackendCapacity:
        return self._capacity

    async def execute(self, request: ModelRequest) -> ModelResponse:
        if self._closed:
            return self._error(request, "backend is closed")
        if request.capability != "chat":
            return self._error(request, f"unsupported capability: {request.capability!r}")
        try:
            body = self._build_body(request)
        except ValueError as exc:
            return self._error(request, f"ValueError: {exc}")
        try:
            response = await self._client.post(_CHAT_COMPLETIONS_PATH, json=body)
        except httpx.TimeoutException as exc:
            return self._error(request, f"TimeoutException: {exc}")
        except httpx.HTTPError as exc:
            return self._error(request, f"HTTPError: {exc}")
        if response.status_code < 200 or response.status_code >= 300:
            return self._error(
                request, f"HTTP {response.status_code}: {_truncate(response.text)}"
            )
        try:
            data = response.json()
        except (json.JSONDecodeError, ValueError) as exc:
            return self._error(request, f"malformed JSON response: {exc}")
        return self._parse(request, data)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self._client.aclose()

    def _build_body(self, request: ModelRequest) -> dict[str, Any]:
        payload = request.payload or {}
        if not isinstance(payload, dict):
            raise ValueError("chat payload must be a mapping with a 'messages' entry")
        messages = payload.get("messages")
        if messages is None:
            raise ValueError("chat payload is missing 'messages'")
        unsupported = _UNSUPPORTED_GENERATION_KEYS.intersection(request.generation)
        if unsupported:
            raise ValueError(
                "unsupported generation settings: " + ", ".join(sorted(unsupported))
            )
        body: dict[str, Any] = {
            "model": request.model or self._model,
            "messages": messages,
        }
        generation = dict(request.generation)
        until = generation.pop("until", None)
        if until is not None:
            generation["stop"] = until
        body.update(generation)
        return body

    def _parse(self, request: ModelRequest, data: Any) -> ModelResponse:
        if not isinstance(data, dict):
            return self._error(request, "malformed response: expected a JSON object")
        choices = data.get("choices")
        if not choices:
            return self._error(request, "response is missing 'choices'")
        first = choices[0] or {}
        message = first.get("message") or {}
        content: Any = message.get("content")
        text = _content_text(content)
        if text is None:
            return self._error(request, "response choice has empty content")
        usage = data.get("usage")
        metadata = {
            "response_id": data.get("id"),
            "finish_reason": first.get("finish_reason"),
            "model": data.get("model"),
            "object": data.get("object"),
            "replica_id": self._replica_id,
        }
        session_id = request.session_id
        if session_id is None and isinstance(data.get("session_id"), str):
            session_id = data["session_id"]
        return ModelResponse(
            request_id=request.request_id,
            output=text,
            session_id=session_id,
            usage=usage if isinstance(usage, dict) else {},
            metadata=metadata,
        )

    @staticmethod
    def _error(request: ModelRequest, message: str) -> ModelResponse:
        return ModelResponse(
            request_id=request.request_id,
            output=None,
            session_id=request.session_id,
            error=message,
        )


def _content_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content if content else None
    if isinstance(content, list):
        parts = [
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        joined = "".join(parts)
        return joined if joined else None
    return None


def _truncate(text: str, limit: int = 500) -> str:
    return text if len(text) <= limit else text[:limit] + "..."
