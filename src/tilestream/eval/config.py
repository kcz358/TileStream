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


def resolve_output_dir(config: dict[str, Any], model_name: str) -> str:
    """Resolve the run directory as ``<dir>/<sanitized-model>/<group>``.

    ``group`` comes from ``eval_config.output.group`` (e.g. the task group name);
    when unset the run lands directly in ``<dir>``.
    """
    from lmms_eval.utils import sanitize_model_name

    output = config.get("output", {})
    base = Path(output.get("dir", "results"))
    if not model_name:
        return str(base)
    directory = base / sanitize_model_name(output.get("model_name") or model_name)
    group = output.get("group")
    if group:
        directory = directory / str(group)
    return str(directory)


def write_runtime_config(
    config: dict[str, Any], output_dir: str | Path, datetime_str: str
) -> Path:
    """Write the resolved run config as ``<output_dir>/<datetime>_config.yaml``.

    Keyed by the same timestamp as the run's ``*_results.json`` and
    ``*_samples_*.jsonl`` so repeated runs of the same model/group coexist.
    """
    path = Path(output_dir) / f"{datetime_str}_config.yaml"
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
