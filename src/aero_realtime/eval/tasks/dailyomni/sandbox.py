"""Stream each Daily-Omni video and answer in its final window."""

from __future__ import annotations

import math
from typing import Any

from aero_realtime.eval.models.aero_stream_vllm import StreamSample, StreamSampleOutput
from aero_realtime.eval.task import Task


class DailyOmniTask(Task):
    def build(self, unit_id: int, model) -> list[StreamSample]:
        doc = self.docs[unit_id]
        video_path, audio_path = self.doc_to_visual(doc)
        prompt = self.doc_to_text(doc)
        duration = model.video_duration(video_path)
        windows = max(1, math.ceil(duration))
        last = windows - 1
        return [
            StreamSample(
                codec=model.preprocess(video_path, video_end=duration),
                audio=model.load_audio(audio_path),
                text_at=lambda second, texts: prompt if second == last else "",
                total_windows=windows,
                start_second=last,
            )
        ]

    def process(self, unit_id: int, outputs: list[StreamSampleOutput]) -> list[dict[str, Any]]:
        texts = outputs[0].texts if outputs else {}
        response = texts[max(texts)] if texts else ""
        return [{"response": response, **self.process_results(self.docs[unit_id], [response])}]
