from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np

from aero_realtime.eval.models.codec_utils import SAMPLE_RATE
from aero_realtime.online.codec import RawWindow


@dataclass
class CaptionSample:
    row: int
    name: str
    video_path: Path
    duration: float
    references: list[dict[str, Any]]
    user_text: dict[int, list[str]]

    def info(self) -> dict[str, Any]:
        return {
            "row": self.row,
            "id": self.name,
            "duration": self.duration,
            "video_url": f"/api/video?row={self.row}",
            "references": self.references,
        }


class CaptionDataset:
    def __init__(
        self, parquet: str | None, data_folder: str, video: str | None = None
    ) -> None:
        self.data_folder = Path(data_folder).resolve()
        self.video = Path(video).resolve() if video else None
        self.parquet = None
        self._samples: dict[int, CaptionSample] = {}
        self.rows = 1
        if self.video is None:
            import pyarrow.parquet as pq

            self.parquet = pq.ParquetFile(parquet)
            self.rows = self.parquet.metadata.num_rows

    def sample(self, row: int) -> CaptionSample:
        if not 0 <= row < self.rows:
            raise ValueError(f"Row must be between 0 and {self.rows - 1}")
        if row in self._samples:
            return self._samples[row]
        if self.video is not None:
            with av.open(str(self.video)) as container:
                duration = float(container.duration or 0) / av.time_base
            return CaptionSample(0, self.video.stem, self.video, duration, [], {})
        offset = row
        for group in range(self.parquet.num_row_groups):
            count = self.parquet.metadata.row_group(group).num_rows
            if offset < count:
                record = (
                    self.parquet.read_row_group(group).slice(offset, 1).to_pylist()[0]
                )
                break
            offset -= count
        messages = record["messages"]
        if isinstance(messages, str):
            messages = json.loads(messages)
        videos = [
            part["video_url"]["url"]
            for message in messages
            if isinstance(message.get("content"), list)
            for part in message.get("content", [])
            if part.get("type") == "video_url" and part.get("video_url")
        ]
        if len(videos) != 1:
            raise ValueError("The demo requires exactly one video per row")
        path = (self.data_folder / videos[0]).resolve()
        if not path.is_relative_to(self.data_folder):
            raise ValueError("Video must be inside data_folder")
        if not path.is_file():
            raise FileNotFoundError(str(path))
        references = []
        user_text: dict[int, list[str]] = {}
        for message in messages:
            timestamp = message.get("time")
            if timestamp is None:
                continue
            content = message.get("content", [])
            text = (
                content
                if isinstance(content, str)
                else " ".join(
                    part["text"]
                    for part in content
                    if part.get("type") == "text" and part.get("text")
                )
            )
            if not text:
                continue
            if message["role"] == "assistant":
                references.append({"time": float(timestamp), "text": text})
            elif message["role"] == "user":
                user_text.setdefault(max(0, int(timestamp)), []).append(text)
        sample = CaptionSample(
            row,
            str(record.get("id", row)),
            path,
            float(record.get("duration") or 0),
            sorted(references, key=lambda caption: caption["time"]),
            user_text,
        )
        if len(self._samples) >= 8:
            self._samples.pop(next(iter(self._samples)))
        self._samples[row] = sample
        return sample


class VideoWindowReader:
    def __init__(self, sample: CaptionSample, fps: float) -> None:
        self.sample = sample
        self.video_container = av.open(str(sample.video_path))
        self.video_stream = self.video_container.streams.video[0]
        self.video_origin = float(
            (self.video_stream.start_time or 0) * self.video_stream.time_base
        )
        source_fps = float(self.video_stream.average_rate or fps)
        self.fps = min(fps, source_fps)
        self.duration = (
            float(self.video_stream.duration * self.video_stream.time_base)
            if self.video_stream.duration is not None
            else sample.duration
        )
        if not math.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("Video must have a finite positive duration")
        self.frames = self.video_container.decode(self.video_stream)
        self.next_frame = None
        self.next_sample = 0.0
        self.second = 0
        self.audio_container = av.open(str(sample.video_path))
        self.audio_frames = None
        if self.audio_container.streams.audio:
            self.audio_frames = self._resampled_audio()
        self.pending_audio = None

    def _resampled_audio(self):
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
        for frame in self.audio_container.decode(self.audio_container.streams.audio[0]):
            yield from resampler.resample(frame)
        yield from resampler.resample(None)

    def _audio(self, second: int) -> np.ndarray:
        segment = np.zeros(SAMPLE_RATE, dtype=np.float32)
        if self.audio_frames is None:
            return segment
        start, stop = second * SAMPLE_RATE, (second + 1) * SAMPLE_RATE
        while True:
            if self.pending_audio is None:
                frame = next(self.audio_frames, None)
                if frame is None:
                    break
                if frame.time is None:
                    raise ValueError("Audio frames require timestamps")
                offset = round((frame.time - self.video_origin) * SAMPLE_RATE)
                self.pending_audio = (offset, frame.to_ndarray().reshape(-1))
            offset, samples = self.pending_audio
            if offset >= stop:
                break
            left, right = max(start, offset), min(stop, offset + len(samples))
            if right > left:
                segment[left - start : right - start] = samples[
                    left - offset : right - offset
                ]
            if offset + len(samples) > stop:
                self.pending_audio = (stop, samples[stop - offset :])
                break
            self.pending_audio = None
        return segment

    def read(self, origin: float) -> RawWindow | None:
        if self.second >= math.ceil(self.duration):
            return None
        second = self.second
        frames, pts = [], []
        while True:
            if self.next_frame is None:
                self.next_frame = next(self.frames, None)
            if self.next_frame is None:
                break
            frame = self.next_frame
            if frame.time is None:
                raise ValueError("Video frames require timestamps")
            timestamp = float(frame.time) - self.video_origin
            if timestamp >= second + 1:
                break
            self.next_frame = None
            if timestamp + 1e-6 < self.next_sample:
                continue
            self.next_sample = (
                math.floor((timestamp + 1e-6) * self.fps) + 1
            ) / self.fps
            if timestamp >= second:
                frames.append(frame.to_ndarray(format="bgr24"))
                pts.append(timestamp)
        self.second += 1
        return RawWindow(
            second,
            frames,
            pts,
            self._audio(second),
            origin + second + 1,
            text=" ".join(self.sample.user_text.get(second, [])),
        )

    def close(self) -> None:
        self.video_container.close()
        self.audio_container.close()
