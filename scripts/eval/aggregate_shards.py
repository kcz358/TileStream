"""Merge per-shard ``*_samples.jsonl`` files and re-run lmms-eval's
aggregation step to get a single overall score.

We deliberately do not call ``lmms_eval`` again on the model — shards have
already done generation + per-sample ``process_results``. We just collect
each sample's metric payload, dispatch it through ``task.aggregation()``,
and write the merged ``results.json`` + merged jsonl back out.

Usage::

    python aggregate_shards.py \
        --task videomme \
        --shard-dir /scratch/eval/videomme/shards \
        --output-dir /scratch/eval/videomme/merged
"""

from __future__ import annotations

import argparse
import json
import inspect
import types
from pathlib import Path
from typing import Any

from lmms_eval.tasks import TaskManager, get_task_dict


def _flatten_task_dict(d: dict) -> list:
    out = []
    for v in d.values():
        if isinstance(v, dict):
            out.extend(_flatten_task_dict(v))
        elif v is not None:
            out.append(v)
    return out


def _resolve_task(task_name: str):
    tm = TaskManager(verbosity="WARNING")
    tdict = get_task_dict([task_name], task_manager=tm)
    tasks = _flatten_task_dict(tdict)
    if len(tasks) != 1:
        raise RuntimeError(f"Expected single task for '{task_name}', got {len(tasks)}")
    return tasks[0]


def _find_shard_jsonls(shard_dir: Path, task_name: str) -> list[Path]:
    # lmms-eval writes ``<output_path>/<model_subdir>/<TS>_samples_<task>.jsonl``.
    candidates = sorted(shard_dir.glob(f"*/**/*_samples_{task_name}.jsonl"))
    if not candidates:
        raise FileNotFoundError(
            f"No '*_samples_{task_name}.jsonl' under {shard_dir} — did all shards finish?"
        )
    return candidates


def _load_samples(jsonl_paths: list[Path]) -> tuple[list[dict[str, Any]], set[int]]:
    seen: set[int] = set()
    samples: list[dict[str, Any]] = []
    for p in jsonl_paths:
        with p.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                doc_id = obj.get("doc_id")
                if doc_id in seen:
                    # Duplicate across shards (shouldn't happen with disjoint
                    # offset/limit, but tolerate just in case).
                    continue
                seen.add(doc_id)
                samples.append(obj)
    samples.sort(key=lambda o: o.get("doc_id", 0))
    return samples, seen


def aggregate(task_name: str, shard_dir: Path, output_dir: Path) -> dict[str, Any]:
    task = _resolve_task(task_name)
    aggregation_map = task.aggregation()
    if not aggregation_map:
        raise RuntimeError(f"Task '{task_name}' has no aggregation functions")

    jsonls = _find_shard_jsonls(shard_dir, task_name)
    samples, seen = _load_samples(jsonls)
    print(f"[aggregate_shards] {task_name}: merged {len(samples)} samples from {len(jsonls)} shards")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Write merged jsonl (sorted by doc_id, dedup'd).
    merged_jsonl = output_dir / f"{task_name}_samples.jsonl"
    with merged_jsonl.open("w") as f:
        for obj in samples:
            f.write(json.dumps(obj) + "\n")

    # For each metric, pull its payload list and call the aggregation fn.
    # Some tasks (e.g. ovobench, mmsearch) expect a 2-arg signature
    # ``(results, args)`` where ``args.output_path`` is used to drop
    # per-task submission files; others just take ``(results,)``.
    # Fake an args namespace and fall back if the function only takes one arg.
    fake_args = types.SimpleNamespace(output_path=str(output_dir))
    scores: dict[str, Any] = {}
    for metric_name, agg_fn in aggregation_map.items():
        payloads = []
        for obj in samples:
            if metric_name not in obj:
                raise KeyError(
                    f"Sample doc_id={obj.get('doc_id')} missing metric '{metric_name}'. "
                    f"Available keys: {list(obj.keys())}"
                )
            payloads.append(obj[metric_name])
        signature = inspect.signature(agg_fn)
        if len(signature.parameters) >= 2:
            scores[metric_name] = agg_fn(payloads, fake_args)
        else:
            scores[metric_name] = agg_fn(payloads)

    results = {
        "task": task_name,
        "n_samples": len(samples),
        "n_shards": len(jsonls),
        "scores": scores,
    }
    results_path = output_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"[aggregate_shards] wrote {results_path}")
    print(json.dumps(results, indent=2, default=str))
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--shard-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    aggregate(args.task, args.shard_dir, args.output_dir)


if __name__ == "__main__":
    main()
