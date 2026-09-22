# coding=utf-8
"""Standalone dummy OpenAI-compatible server.

Run as a separate process::

    python examples/eval/dummy_oai_server.py --port 8000

Endpoints:

- ``GET /v1/models``
- ``POST /v1/chat/completions``

Responses are deterministic. Matching rules may be supplied with
``--response-rules <json-file>``; the file is a JSON object mapping a Python
regular expression (matched with :func:`re.search` on the concatenated text of
the request messages) to the assistant response text. The first matching rule
wins (insertion order). With no matching rule the server falls back to the
``--default-response`` value (default ``"A"``).

This server has no GPU or model dependency and exists only to exercise the real
HTTP backend. It is intentionally not special-cased inside
``OpenAICompatibleBackend``.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel


class ChatMessage(BaseModel):
    role: str = "user"
    content: Any = None

    model_config = {"extra": "allow"}


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage] = field(default_factory=list)

    model_config = {"extra": "allow"}


@dataclass
class ResponseRules:
    rules: list[tuple[re.Pattern[str], str]]
    default: str = "A"

    def resolve(self, text: str) -> str:
        for pattern, response in self.rules:
            if pattern.search(text):
                return response
        return self.default


def _message_text(messages: list[ChatMessage]) -> str:
    parts: list[str] = []
    for message in messages:
        content = message.content
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
    return "\n".join(parts)


def _build_app(model: str, rules: ResponseRules) -> FastAPI:
    app = FastAPI(title="dummy-oai-server")

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": model,
                    "object": "model",
                    "created": 0,
                    "owned_by": "dummy",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: ChatCompletionRequest) -> dict[str, Any]:
        logging.warning("[dummy-oai] POST /v1/chat/completions model=%s", request.model)
        content = rules.resolve(_message_text(request.messages))
        prompt_tokens = sum(len(m.content) for m in request.messages if isinstance(m.content, str))
        completion_tokens = len(content)
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model or model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    return app


def load_rules(path: str | None) -> ResponseRules:
    if path is None:
        return ResponseRules([])
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("response rules file must contain a JSON object")
    rules = [(re.compile(pattern), str(response)) for pattern, response in data.items()]
    return ResponseRules(rules)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dummy OpenAI-compatible server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="dummy-ovo")
    parser.add_argument("--response-rules", default=None, help="JSON file mapping regex to response")
    parser.add_argument("--default-response", default="A")
    return parser


def main() -> None:
    import uvicorn

    args = build_parser().parse_args()
    rules = load_rules(args.response_rules)
    rules.default = args.default_response
    uvicorn.run(_build_app(args.model, rules), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
