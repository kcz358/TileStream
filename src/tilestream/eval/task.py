# coding=utf-8
"""Base task contract for the stream evaluation runtime.

A task owns one benchmark's evaluate/process/aggregate logic. It reuses the
LMMs-Eval ``ConfigurableTask`` for dataset loading, YAML configuration,
``process_results``, and metric aggregation, but drives inference through the
stream model directly instead of the LMMs-Eval run loop.

Work units
----------

``items`` yields work-unit ids: usually a dataset row id, but a task may group
related rows (e.g. one multi-question video). ``build`` turns one unit into the
:class:`StreamSample` list the model runs, and ``process`` maps the resulting
outputs back to metric records. One unit may expand to several samples (video
chunks) or several records (a group of questions), so ``process`` returns a
list.
"""

from __future__ import annotations

import json
import queue
import sys
import threading
from collections.abc import Iterable, Iterator
from typing import Any

from lmms_eval.api.task import ConfigurableTask
from lmms_eval.utils import create_iterator, hash_string

from tilestream.eval.models.tilestream_vllm import StreamSample, StreamSampleOutput

UnitResults = tuple[int, list[StreamSampleOutput]]

# Keys a metric record may use for the model's answer, most specific first.
_RESPONSE_KEYS = ("response", "model_answer", "pred", "answer", "choice")


def _record_response(record: dict[str, Any]) -> str | None:
    """Pull the model's answer text out of a metric record or its nested value."""
    for key in _RESPONSE_KEYS:
        value = record.get(key)
        if isinstance(value, (str, int, float)):
            return str(value)
    for value in record.values():
        if isinstance(value, dict):
            found = _record_response(value)
            if found is not None:
                return found
    return None


def _jsonable_doc(doc: Any) -> dict[str, Any]:
    """Drop non-JSON doc values (e.g. PIL/media) from a logged doc."""
    if not isinstance(doc, dict):
        return {"doc": doc}
    out: dict[str, Any] = {}
    for key, value in doc.items():
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        out[key] = value
    return out


def _loggable_doc(doc: Any) -> dict[str, Any]:
    return {"doc": _jsonable_doc(doc)}


class Task(ConfigurableTask):
    """Benchmark task driven by the TileStream model."""

    def __init__(self, config: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if config is not None:
            config = dict(config)
            config.pop("class", None)
        super().__init__(config=config, **kwargs)
        task_kwargs = dict(self.lmms_eval_specific_kwargs or {})
        self._task_config = dict(task_kwargs.pop("sandbox", {}))
        self.lmms_eval_specific_kwargs = task_kwargs

    @property
    def split(self) -> str:
        return self.config.test_split if self.has_test_docs() else self.config.validation_split

    @property
    def docs(self):
        return self.dataset[self.split]

    def option(self, key: str, default: Any) -> Any:
        value = self._task_config.get(key)
        return default if value is None else value

    def items(
        self,
        *,
        rank: int = 0,
        world_size: int = 1,
        limit: int | None = None,
        offset: int = 0,
    ) -> Iterable[int]:
        """Yield the work-unit ids assigned to this rank."""
        return create_iterator(range(len(self.docs)), rank, world_size, limit, offset)

    def build(self, unit_id: int, model) -> list[StreamSample]:
        raise NotImplementedError(f"{type(self).__name__} must implement build()")

    def process(self, unit_id: int, outputs: list[StreamSampleOutput]) -> list[dict[str, Any]]:
        raise NotImplementedError(f"{type(self).__name__} must implement process()")

    def docs_for_unit(self, unit_id: int) -> list[dict[str, Any]]:
        """Return the dataset doc(s) a unit covers, aligned with ``process`` output.

        The default is 1:1 (``self.docs[unit_id]``). Grouped tasks override this
        so the logged samples line up with their multiple metric records.
        """
        return [self.docs[unit_id]]

    def logged_samples(
        self, unit_id: int, records: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Build one LMMs-Eval sample dict per metric record for a unit.

        Mirrors ``_process_document_results`` in the LMMs-Eval evaluator: a
        ``doc``/``target``/``resps``/``filtered_resps``/``doc_hash`` record with
        the metric payload merged in. Groups that emit fewer records than docs
        (e.g. one record for a whole SQA episode) fall back to a single line.
        """
        docs = self.docs_for_unit(unit_id)
        samples: list[dict[str, Any]] = []
        for index, record in enumerate(records):
            doc = docs[index] if index < len(docs) else (docs[0] if docs else {})
            sample = _loggable_doc(doc)
            target = self.doc_to_target(doc)
            response = _record_response(record)
            sample.update(
                {
                    "doc_id": unit_id,
                    "target": target,
                    "resps": [response],
                    "filtered_resps": [response],
                    "doc_hash": hash_string(
                        json.dumps(_jsonable_doc(doc), indent=2, default=str, ensure_ascii=False)
                    ),
                }
            )
            sample.update(record)
            samples.append(sample)
        return samples

    def _build_or_skip(self, unit_id: int, model) -> list[StreamSample] | None:
        try:
            return self.build(unit_id, model)
        except Exception as exc:  # noqa: BLE001 - one bad video must not end the run
            print(
                f"[tilestream-eval] skip {self.config.task} unit {unit_id}: {type(exc).__name__}: {exc}",
                file=sys.stderr, flush=True,
            )
            return None

    def _prefetch_units(
        self,
        unit_ids: list[int],
        model,
        *,
        max_prefetch: int,
        workers: int,
    ) -> Iterator[tuple[int, list[StreamSample]]]:
        """Yield ``(unit_id, samples)`` in order while building ahead on CPUs.

        DataLoader-style prefetch: ``workers`` threads build units concurrently
        and a bounded queue holds up to ``max_prefetch`` finished units, so CPU
        codec preprocessing overlaps the GPU-bound ``generate``. Consumption
        order matches ``unit_ids``. Peak live units are bounded by
        ``max_prefetch`` plus ``workers`` plus the batch being consumed; each
        holds its codec patches in host RAM.
        """
        total = len(unit_ids)
        q: queue.Queue = queue.Queue(maxsize=max_prefetch)
        stop = threading.Event()

        def produce() -> None:
            from collections import deque
            from concurrent.futures import ThreadPoolExecutor

            executor = ThreadPoolExecutor(max_workers=workers)
            pending: deque = deque()
            remaining = iter(unit_ids)
            try:
                for _ in range(workers):
                    unit_id = next(remaining, None)
                    if unit_id is None:
                        break
                    pending.append((unit_id, executor.submit(self._build_or_skip, unit_id, model)))
                while pending and not stop.is_set():
                    unit_id, future = pending.popleft()
                    try:
                        item = (unit_id, future.result(), None)
                    except BaseException as exc:  # noqa: BLE001 - re-raised on the consumer
                        item = (unit_id, None, exc)
                    while not stop.is_set():
                        try:
                            q.put(item, timeout=0.2)
                            break
                        except queue.Full:
                            continue
                    nxt = next(remaining, None)
                    if nxt is not None:
                        pending.append((nxt, executor.submit(self._build_or_skip, nxt, model)))
            finally:
                executor.shutdown(wait=False, cancel_futures=True)

        thread = threading.Thread(target=produce, name="tilestream-prefetch", daemon=True)
        thread.start()
        try:
            for _ in range(total):
                unit_id, samples, error = q.get()
                if error is not None:
                    raise error
                yield unit_id, samples
        finally:
            stop.set()

    def evaluate(
        self,
        model,
        unit_ids: list[int],
        *,
        batch_size: int | None = None,
        prefetch_factor: int = 2,
        num_workers: int = 4,
    ) -> list[UnitResults]:
        """Build each unit and run the stream model over batches of samples.

        ``batch_size`` is resolved from the task config. ``prefetch_factor``
        (batches buffered ahead) and ``num_workers`` (build threads per rank)
        are pipeline settings, mirroring a DataLoader.
        """
        from tilestream.eval.models.tilestream_vllm import progress

        results: list[UnitResults] = []
        size = max(1, batch_size or len(unit_ids) or 1)
        factor = max(1, prefetch_factor or 1)
        workers = max(1, num_workers or 1)
        if factor > 1 or workers > 1:
            if hasattr(self, "media"):
                self.media  # prime lazy media so worker threads do not race on init
            stream: Iterable[tuple[int, list[StreamSample]]] = self._prefetch_units(
                unit_ids, model, max_prefetch=factor * size, workers=workers
            )
        else:
            stream = ((unit_id, self._build_or_skip(unit_id, model)) for unit_id in unit_ids)

        bar = progress(total=len(unit_ids), desc=str(self.config.task))
        samples: list[StreamSample] = []
        spans: list[tuple[int, int, int]] = []
        chunk: list[int] = []
        for unit_id, unit_samples in stream:
            if unit_samples is None:
                bar.update(1)
                continue
            spans.append((unit_id, len(samples), len(samples) + len(unit_samples)))
            samples.extend(unit_samples)
            chunk.append(unit_id)
            if len(chunk) < size:
                continue
            outputs = model.generate(samples)
            results.extend((uid, outputs[b:e]) for uid, b, e in spans)
            bar.update(len(chunk))
            samples, spans, chunk = [], [], []
        if chunk:
            outputs = model.generate(samples)
            results.extend((uid, outputs[b:e]) for uid, b, e in spans)
            bar.update(len(chunk))
        bar.close()
        return results

    def aggregations(self) -> dict[str, Any]:
        """Return the YAML metric aggregations resolved by LMMs-Eval."""
        return dict(self._aggregation_list)

    def close(self) -> None:
        """Release task-owned resources (e.g. a judge client). No-op by default."""


__all__ = ["Task", "UnitResults"]
