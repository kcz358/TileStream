# coding=utf-8
"""OVO-Bench task for the Aero stream runtime.

Each work unit is one dataset row.

- Backward / realtime rows are a single chunk clip; the released flat prompt is
  injected in the final stream window so the model answers after seeing the
  whole chunk.
- Forward rows carry ``test_info`` with several rounds; every round uses its own
  chunk clip (``{id}_{round}.mp4``) and its own prompt, so one unit expands to
  one stream sample per round.

Scoring reuses the released LMMs-Eval ``process_results`` and aggregation
functions wired through YAML; this module only maps stream outputs back to the
``results`` list those functions expect.
"""

from __future__ import annotations

import math
from typing import Any

from lmms_eval.tasks.ovobench.utils import (
    is_forward_task,
    ovo_back_real_doc_to_text,
    ovo_doc_to_visual,
    ovo_forward_doc_to_text,
)

from aero_realtime.eval.models.aero_stream_vllm import StreamSample, StreamSampleOutput
from aero_realtime.eval.models.codec_utils import SAMPLE_RATE
from aero_realtime.eval.task import Task


def _final_window_text(prompt: str, last_second: int):
    def text_at(second: int, texts: dict[int, str]) -> str:
        return prompt if second == last_second else ""

    return text_at


class OVOBenchTask(Task):
    def build(self, unit_id: int, model) -> list[StreamSample]:
        doc = self.docs[unit_id]
        if is_forward_task(doc):
            return self._forward_samples(doc, model)
        return [self._single_sample(doc, model)]

    def _single_sample(self, doc: dict[str, Any], model) -> StreamSample:
        visuals = ovo_doc_to_visual(doc, self.lmms_eval_specific_kwargs)
        prompt = ovo_back_real_doc_to_text(doc, self.lmms_eval_specific_kwargs)
        return self._clip_sample(
            visuals[0], prompt, model, video_end=model.video_duration(visuals[0])
        )

    def _forward_samples(self, doc: dict[str, Any], model) -> list[StreamSample]:
        samples: list[StreamSample] = []
        for round_idx in range(len(doc["test_info"])):
            payload = ovo_forward_doc_to_text(
                doc,
                dict(self.lmms_eval_specific_kwargs),
                previous_output=None,
                round_idx=round_idx,
            )
            visuals, prompt, terminal = payload[0], payload[1], payload[2]
            if terminal:
                break
            samples.append(self._clip_sample(
                visuals[0], prompt, model, video_end=model.video_duration(visuals[0]),
            ))
        return samples

    def _clip_sample(
        self, video_path: str, prompt: str, model, *, video_end: float | None = None
    ) -> StreamSample:
        audio = model.load_audio(video_path)
        duration = (
            len(audio) / SAMPLE_RATE
            if audio is not None
            else model.video_duration(video_path)
        )
        windows = max(1, math.ceil(duration))
        last = windows - 1
        return StreamSample(
            codec=model.preprocess(video_path, video_end=video_end),
            audio=audio,
            text_at=_final_window_text(prompt, last),
            total_windows=windows,
            start_second=last,
        )

    def process(self, unit_id: int, outputs: list[StreamSampleOutput]) -> list[dict[str, Any]]:
        doc = self.docs[unit_id]
        if is_forward_task(doc):
            responses = [_final_text(output) for output in outputs]
            return [self.process_results(doc, responses)]
        response = _final_text(outputs[0]) if outputs else None
        return [self.process_results(doc, [response])]

    def logged_samples(self, unit_id: int, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        samples = super().logged_samples(unit_id, records)
        for sample in samples:
            record = sample.get("forward_acc")
            if record is None:
                continue
            rounds = record["test_info"]
            responses = [turn.get("response") for turn in rounds]
            sample["resps"] = responses
            sample["filtered_resps"] = responses
            sample["target"] = [
                turn["count"] if record["task"] == "REC" else "No" if turn["type"] == 0 else "Yes"
                for turn in rounds
            ]
        return samples


def _final_text(output: StreamSampleOutput) -> str:
    if not output.texts:
        return ""
    return output.texts[max(output.texts)]


__all__ = ["OVOBenchTask"]
