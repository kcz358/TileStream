# coding=utf-8
"""Minimal synchronous OpenAI-compatible judge client.

Benchmarks whose metrics need a semantic judge (ProactiveVideoQA PAUC, OmniMMI
AP/SI/MD/SG accuracy) call this from ``Task.process`` so judging is distributed
per rank exactly like the rest of result processing. It is deliberately small:
one blocking ``/chat/completions`` call, no batching or retries beyond a single
request. When no ``judge`` block is configured the tasks skip judging and mark
their records unjudged (predict-only), matching an LMMs-Eval run without a
judge backend.
"""

from __future__ import annotations

from typing import Any

import httpx


class JudgeClient:
    """Blocking OpenAI-compatible chat client used only for scoring."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        if not base_url:
            raise ValueError("judge.base_url is required")
        if not model:
            raise ValueError("judge.model is required")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        self._model = model
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=timeout,
        )

    def chat(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_tokens: int = 64,
        temperature: float = 0.0,
    ) -> str | None:
        """Return the judge's reply text, or ``None`` on any failure."""
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        try:
            response = self._client.post("chat/completions", json=body)
        except httpx.HTTPError:
            return None
        if response.status_code < 200 or response.status_code >= 300:
            return None
        try:
            data = response.json()
            choices = data.get("choices") or []
            content = (choices[0].get("message") or {}).get("content")
        except (ValueError, AttributeError, IndexError):
            return None
        if isinstance(content, list):
            content = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
        return content if isinstance(content, str) and content else None

    def close(self) -> None:
        self._client.close()


def build_judge(config: dict[str, Any] | None) -> JudgeClient | None:
    """Build a :class:`JudgeClient` from a task ``judge`` block, or ``None``."""
    if not config:
        return None
    return JudgeClient(
        base_url=str(config.get("base_url", "")),
        model=str(config.get("model", "")),
        api_key=config.get("api_key"),
        timeout=float(config.get("timeout", 60.0)),
    )


__all__ = ["JudgeClient", "build_judge"]
