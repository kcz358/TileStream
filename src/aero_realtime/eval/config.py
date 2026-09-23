# coding=utf-8
"""Evaluation configuration helpers."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

_SECRET_KEYS = frozenset({"api_key", "token", "access_token"})


def resolved_eval_config(config: DictConfig) -> dict[str, Any]:
    payload = OmegaConf.to_container(config.eval_config, resolve=True)
    if not isinstance(payload, dict):
        raise TypeError("eval_config must resolve to a mapping")
    return payload


def write_runtime_config(config: dict[str, Any], output_dir: str | Path) -> Path:
    path = Path(output_dir) / "eval_config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(_redact(config)), path)
    return path


def _redact(config: dict[str, Any]) -> dict[str, Any]:
    redacted = deepcopy(config)

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if key.lower() in _SECRET_KEYS and child is not None:
                    value[key] = "***"
                else:
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(redacted)
    return redacted
