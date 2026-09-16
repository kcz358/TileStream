from __future__ import annotations

import csv
import json
import math
import platform
import re
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from qwen_vl_utils import fetch_video

SAMPLE_RATE = 16000

STREAMING_SYSTEM_PROMPT = (
    "You are watching a live video stream together with the user. "
    "The video and its audio reach you continuously, in real time, as they happen. "
    "You only ever know what has already been streamed to you; you cannot see the future. "
    "Stay silent by default and speak only at moments that genuinely warrant it: a notable event, "
    "a meaningful change in the scene, something the user asks, or a brief remark that actually helps. "
    "When you do speak, keep it short and ground it in what you have just seen and heard."
)

POLL_PROMPT = "Given the stream so far, should you speak right now? Answer with a single word, Yes or No."

RESPOND_PROMPT = "Speak now. Keep it brief."

_AFFIRMATIVE = re.compile(r"\byes\b", re.IGNORECASE)


def looks_affirmative(text: str) -> bool:
    return bool(_AFFIRMATIVE.search(text or ""))


def cut_chunk(
    video: Path,
    start_s: float,
    duration_s: float,
    destination: Path,
    fps: float = 1.0,
    max_side: int = 308,
) -> Path:
    """Cut a downsampled silent video chunk plus a matching 16 kHz mono wav for the same span."""
    seek = ["-ss", f"{start_s:.3f}", "-t", f"{duration_s:.3f}"]
    scale = f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease:force_divisible_by=2"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *seek, "-i", str(video),
         "-an", "-vf", f"fps={fps},{scale}", "-c:v", "libx264", "-preset", "ultrafast",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)],
        check=True, capture_output=True,
    )
    if count_frames(destination) == 0:
        # A tail span shorter than 1/fps drops every frame; keep its first frame instead.
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *seek, "-i", str(video),
             "-an", "-vf", scale, "-frames:v", "1", "-c:v", "libx264", "-preset", "ultrafast",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination)],
            check=True, capture_output=True,
        )
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", *seek, "-i", str(video),
         "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), str(destination.with_suffix(".wav"))],
        check=True, capture_output=True,
    )
    return destination


def count_frames(video: Path) -> int:
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-count_frames",
         "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True,
    )
    digits = output.stdout.strip().rstrip(",")
    return int(digits) if digits.isdigit() else 0


@dataclass
class VideoSample:
    audio: np.ndarray
    video: np.ndarray
    video_metadata: object
    sample_fps: float
    duration_s: float


@dataclass
class Interval:
    index: int
    start_s: float
    end_s: float
    audio: np.ndarray
    video: np.ndarray


def probe_duration(video: Path) -> float:
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True,
    )
    digits = output.stdout.strip()
    return float(digits) if digits else 0.0


def load_audio(path: Path, max_duration_s: float | None = None) -> np.ndarray:
    try:
        audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True, duration=max_duration_s)
        return audio.astype(np.float32)
    except Exception:
        # Videos without an audio track fall back to silence.
        duration_s = probe_duration(path)
        if max_duration_s is not None:
            duration_s = min(duration_s, max_duration_s)
        return np.zeros(max(0, round(duration_s * SAMPLE_RATE)), dtype=np.float32)


def load_video(path: Path, fps: float = 1.0, max_duration_s: float | None = None) -> VideoSample:
    audio = load_audio(path, max_duration_s)
    duration_s = len(audio) / SAMPLE_RATE
    max_frames = max(1, math.ceil(duration_s * fps) + 1)
    video_inputs, sample_fps = fetch_video(
        {
            "type": "video",
            "video": path.resolve().as_uri(),
            "fps": fps,
            "min_frames": 1,
            "max_frames": max_frames,
            "min_pixels": 28800,
            "max_pixels": 300 * 300,
        },
        return_video_sample_fps=True,
        return_video_metadata=True,
    )
    video, metadata = video_inputs
    return VideoSample(
        audio=audio.astype(np.float32),
        video=np.asarray(video),
        video_metadata=metadata,
        sample_fps=float(sample_fps),
        duration_s=duration_s,
    )


def iter_intervals(sample: VideoSample, interval_s: float) -> list[Interval]:
    count = math.ceil(sample.duration_s / interval_s)
    result = []
    for index in range(count):
        start_s = index * interval_s
        end_s = min((index + 1) * interval_s, sample.duration_s)
        audio_start = round(start_s * SAMPLE_RATE)
        audio_end = round(end_s * SAMPLE_RATE)
        frame_start = min(round(start_s * sample.sample_fps), len(sample.video))
        frame_end = min(max(frame_start + 1, round(end_s * sample.sample_fps)), len(sample.video))
        frames = sample.video[frame_start:frame_end]
        if len(frames) == 0:
            frames = sample.video[-1:]
        result.append(
            Interval(
                index=index,
                start_s=start_s,
                end_s=end_s,
                audio=sample.audio[audio_start:audio_end],
                video=frames,
            )
        )
    return result


async def wait_until(started_at: float, video_time_s: float) -> None:
    import asyncio

    delay = started_at + video_time_s - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)


def read_manifest(path: Path) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        raise ValueError(f"Aero manifest is empty: {path}")
    for expected, record in enumerate(records):
        if record.get("interval_index") != expected or record.get("status") != "ok":
            raise ValueError(f"Invalid Aero record at interval {expected}: {record}")
        if not isinstance(record.get("actual_tokens"), int) or record["actual_tokens"] <= 0:
            raise ValueError(f"Aero interval {expected} has no output tokens")
    return records


class ResultWriter:
    def __init__(self, output: Path, metadata: dict[str, Any]) -> None:
        self.output = output
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self._file = output.open("w", encoding="utf-8")
        self.records: list[dict[str, Any]] = []
        self.metadata = metadata

    def write(self, record: dict[str, Any]) -> None:
        complete = {**self.metadata, **record}
        self._file.write(json.dumps(complete, ensure_ascii=True) + "\n")
        self._file.flush()
        self.records.append(complete)

    def close(self) -> None:
        if self._file.closed:
            return
        self._file.close()
        ok = [r for r in self.records if r["status"] == "ok"]
        latencies = [float(r["latency_s"]) for r in ok]
        summary = {
            **self.metadata,
            "interval_count": len(self.records),
            "successful_intervals": len(ok),
            "failed_intervals": len(self.records) - len(ok),
            "latency_s": latency_summary(latencies),
        }
        self.output.with_suffix(".summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
        )
        if self.records:
            csv_path = self.output.with_suffix(".csv")
            with csv_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=self.records[0].keys())
                writer.writeheader()
                writer.writerows(self.records)

    def __enter__(self) -> "ResultWriter":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def latency_summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {key: None for key in ("mean", "median", "p90", "p95", "p99")}
    array = np.asarray(values)
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
    }


def base_metadata(backend: str, model: str, video: Path, args: object) -> dict[str, Any]:
    return {
        "backend": backend,
        "model": model,
        "video": str(video.resolve()),
        "python_version": platform.python_version(),
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
