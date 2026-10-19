"""Stream each FPS-Bench clip and answer its question in the final window."""

from __future__ import annotations

import math
from functools import cached_property

from lmms_eval.utils import create_iterator

from aero_realtime.eval.models.aero_stream_vllm import StreamSample, StreamSampleOutput
from aero_realtime.eval.task import Task
from aero_realtime.eval.tasks.fpsbench.media import UNAVAILABLE_IDS, FPSBenchMedia


class FPSBenchTask(Task):
    @cached_property
    def media(self) -> FPSBenchMedia:
        return FPSBenchMedia(self.lmms_eval_specific_kwargs.get("data_dir"))

    @cached_property
    def available_units(self) -> list[int]:
        units = []
        missing = []
        for unit_id, doc in enumerate(self.docs):
            path = self.media.video_path(doc)
            if path.is_file():
                units.append(unit_id)
            elif doc["id"] in UNAVAILABLE_IDS:
                missing.append(doc["id"])
            else:
                raise FileNotFoundError(f"FPS-Bench clip missing: {path}")
        print(
            f"[fpsbench] available={len(units)}/{len(self.docs)} missing={missing}",
            flush=True,
        )
        return units

    def items(self, *, rank=0, world_size=1, limit=None, offset=0):
        return create_iterator(self.available_units, rank, world_size, limit, offset)

    def build(self, unit_id: int, model) -> list[StreamSample]:
        doc = self.docs[unit_id]
        video = str(self.media.video_path(doc))
        last = max(0, math.ceil(float(doc["time"]["clip_duration_sec"])) - 1)
        prompt = self.doc_to_text(doc)

        def text_at(second: int, texts: dict[int, str]) -> str:
            return prompt if second == last else ""

        return [
            StreamSample(
                codec=model.preprocess(video),
                audio=model.load_audio(video),
                text_at=text_at,
                total_windows=last + 1,
                start_second=last,
            )
        ]

    def process(self, unit_id: int, outputs: list[StreamSampleOutput]) -> list[dict]:
        texts = outputs[0].texts if outputs else {}
        response = texts[max(texts)] if texts else ""
        return [self.process_results(self.docs[unit_id], [response])]
