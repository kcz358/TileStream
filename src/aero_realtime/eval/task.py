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

from collections.abc import Iterable
from typing import Any

from lmms_eval.api.task import ConfigurableTask
from lmms_eval.utils import create_iterator

from aero_realtime.eval.models.aero_stream_vllm import StreamSample, StreamSampleOutput

UnitResults = tuple[int, list[StreamSampleOutput]]


class Task(ConfigurableTask):
    """Benchmark task driven by the Aero stream model."""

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

    def evaluate(
        self,
        model,
        unit_ids: list[int],
        *,
        batch_size: int | None = None,
    ) -> list[UnitResults]:
        """Build each unit and run the stream model over batches of samples."""
        from aero_realtime.eval.models.aero_stream_vllm import progress

        results: list[UnitResults] = []
        size = max(1, batch_size or len(unit_ids) or 1)
        batches = range(0, len(unit_ids), size)
        total_batches = len(range(0, len(unit_ids), size))
        for start in progress(batches, total=total_batches, desc=f"{self.config.task} build"):
            chunk = unit_ids[start : start + size]
            samples: list[StreamSample] = []
            spans: list[tuple[int, int, int]] = []
            for unit_id in chunk:
                unit_samples = self.build(unit_id, model)
                spans.append((unit_id, len(samples), len(samples) + len(unit_samples)))
                samples.extend(unit_samples)
            outputs = model.generate(samples)
            results.extend(
                (unit_id, outputs[begin:end]) for unit_id, begin, end in spans
            )
        return results

    def aggregations(self) -> dict[str, Any]:
        """Return the YAML metric aggregations resolved by LMMs-Eval."""
        return dict(self._aggregation_list)


__all__ = ["Task", "UnitResults"]
