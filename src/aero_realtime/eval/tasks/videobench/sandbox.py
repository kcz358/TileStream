from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import lmms_eval.tasks
from lmms_eval.utils import load_yaml_config

from aero_realtime.eval.models.aero_stream_vllm import StreamSample, StreamSampleOutput
from aero_realtime.eval.task import Task


class VideoBenchTask(Task):
    def __init__(self, config: dict[str, Any], **kwargs: Any) -> None:
        config = dict(config)
        upstream = Path(lmms_eval.tasks.__file__).parent / config.pop("upstream")
        super().__init__(config={**load_yaml_config(str(upstream)), **config}, **kwargs)

    def build(self, unit_id: int, model) -> list[StreamSample]:
        doc = self.docs[unit_id]
        video_path = self.doc_to_visual(doc)[0]
        prompt = self.doc_to_text(doc)
        duration = model.video_duration(video_path)
        windows = max(1, math.ceil(duration))
        last = windows - 1
        return [
            StreamSample(
                codec=model.preprocess(video_path, video_end=duration),
                audio=model.load_audio(video_path),
                text_at=lambda second, texts: prompt if second == last else "",
                total_windows=windows,
                start_second=last,
            )
        ]

    def process(self, unit_id: int, outputs: list[StreamSampleOutput]) -> list[dict[str, Any]]:
        texts = outputs[0].texts if outputs else {}
        response = texts[max(texts)] if texts else ""
        return [{"response": response, **self.process_results(self.docs[unit_id], [response])}]
