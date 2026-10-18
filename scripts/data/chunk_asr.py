import argparse
import asyncio
import gzip
import hashlib
import io
import json
import math
import os
import time
import uuid
import wave
from pathlib import Path

import aiohttp
import numpy as np


def write_json(path, value):
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


async def run_command(*command):
    process = await asyncio.create_subprocess_exec(
        *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=600)
    if process.returncode:
        raise RuntimeError(stderr.decode(errors="replace")[-2000:])
    return stdout


async def decode_video(path):
    metadata = json.loads(await run_command(
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration:stream=codec_type,duration", "-of", "json", str(path)
    ))
    duration = float(metadata["format"]["duration"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid duration: {duration}")
    if not any(s["codec_type"] == "audio" for s in metadata["streams"]):
        return duration, None
    pcm = await run_command(
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(path),
        "-map", "0:a:0", "-vn", "-af", "aresample=16000:async=1:first_pts=0",
        "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"
    )
    audio = np.frombuffer(pcm, dtype="<i2")
    if not len(audio):
        raise ValueError("Audio stream decoded to zero samples")
    return duration, audio


def wav_bytes(audio):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(audio.tobytes())
    return output.getvalue()


class Runner:
    def __init__(self, args):
        self.args = args
        self.semaphore = asyncio.Semaphore(args.concurrency)
        self.started = time.time()
        self.stats = {"completed_videos": 0, "skipped_videos": 0, "failed_videos": 0,
                      "completed_chunks": 0, "transcribed_chunks": 0, "audio_seconds": 0.0}
        self.output = args.output
        self.output.mkdir(parents=True, exist_ok=True)
        self.index = None
        self.errors = None

    def result_path(self, video_path):
        key = hashlib.sha256(video_path.encode()).hexdigest()
        return self.output / "transcripts" / key[:2] / f"{key}.json.gz"

    async def transcribe(self, session, payload):
        async with self.semaphore:
            for attempt in range(5):
                form = aiohttp.FormData()
                form.add_field("file", payload, filename="chunk.wav", content_type="audio/wav")
                for key, value in {"model": self.args.model, "temperature": "0",
                                   "max_completion_tokens": "128", "response_format": "json"}.items():
                    form.add_field(key, value)
                if self.args.language:
                    form.add_field("language", self.args.language)
                try:
                    async with session.post(self.args.endpoint + "/v1/audio/transcriptions", data=form) as response:
                        body = await response.text()
                        if response.status != 200:
                            raise RuntimeError(f"HTTP {response.status}: {body[:1000]}")
                        result = json.loads(body)
                        if not isinstance(result.get("text"), str):
                            raise TypeError(f"Invalid transcription response: {body[:1000]}")
                        self.stats["transcribed_chunks"] += 1
                        return result["text"]
                except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, ValueError, TypeError):
                    if attempt == 4:
                        raise
                    await asyncio.sleep(min(2 ** attempt, 10))

    async def process_video(self, session, video):
        path = self.result_path(video["video_path"])
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as f:
                previous = json.load(f)
            if (previous["model"], previous["overlap_ms"], previous.get("language")) != (
                self.args.model, self.args.overlap_ms, self.args.language
            ):
                raise ValueError(f"Existing result has different ASR settings: {path}")
            self.stats["skipped_videos"] += 1
            return
        source = self.args.data_folder / video["video_path"]
        duration, audio = await decode_video(source)
        chunks = []
        pending = []
        for second in range(math.ceil(duration)):
            end = min(second + 1, duration)
            audio_start = max(0, second - self.args.overlap_ms / 1000)
            chunk = {"second": second, "start": float(second), "end": end,
                     "audio_start": audio_start, "audio_end": end, "transcript": ""}
            chunks.append(chunk)
            if audio is not None:
                start_sample = round(audio_start * 16000)
                end_sample = round(end * 16000)
                samples = audio[start_sample:end_sample]
                if len(samples) < end_sample - start_sample:
                    samples = np.pad(samples, (0, end_sample - start_sample - len(samples)))
                pending.append((chunk, asyncio.create_task(self.transcribe(session, wav_bytes(samples)))))
            if len(pending) >= self.args.concurrency:
                await self.resolve_chunks(pending)
                pending = []
        await self.resolve_chunks(pending)
        result = {"video_path": video["video_path"], "sample_ids": video["sample_ids"],
                  "duration": duration, "duration_hint": video["duration_hint"],
                  "model": self.args.model, "chunk_seconds": 1, "overlap_ms": self.args.overlap_ms,
                  "language": self.args.language,
                  "sample_rate": 16000, "status": "ok" if audio is not None else "no_audio",
                  "chunks": chunks}
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        with gzip.open(temporary, "xt", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
        temporary.rename(path)
        self.stats["completed_videos"] += 1
        self.stats["completed_chunks"] += len(chunks)
        self.stats["audio_seconds"] += duration
        self.index.write(json.dumps({"video_path": video["video_path"], "output": str(path),
                                     "chunks": len(chunks), "status": result["status"]}) + "\n")
        self.index.flush()

    async def resolve_chunks(self, pending):
        if not pending:
            return
        values = await asyncio.gather(*(task for _, task in pending), return_exceptions=True)
        for (chunk, _), value in zip(pending, values):
            if isinstance(value, BaseException):
                raise value
            chunk["transcript"] = value

    def status(self, state):
        elapsed = time.time() - self.started
        return dict(state=state, rank=self.args.rank, endpoint=self.args.endpoint,
                    pid=os.getpid(), elapsed_seconds=round(elapsed, 1),
                    chunks_per_second=round(self.stats["transcribed_chunks"] / max(elapsed, 1), 2),
                    **self.stats)

    async def report(self):
        while True:
            write_json(self.output / f"status-rank{self.args.rank}.json", self.status("running"))
            print(json.dumps(self.status("running")), flush=True)
            await asyncio.sleep(30)

    async def run(self):
        videos = [json.loads(line) for line in self.args.manifest.read_text().splitlines()]
        videos = videos[self.args.rank::self.args.world_size]
        if self.args.limit_videos:
            videos = videos[:self.args.limit_videos]
        queue = asyncio.Queue()
        for video in videos:
            queue.put_nowait(video)
        async def worker(session):
            while not queue.empty():
                video = queue.get_nowait()
                try:
                    await self.process_video(session, video)
                except (OSError, ValueError, KeyError, TypeError, RuntimeError,
                        asyncio.TimeoutError, aiohttp.ClientError) as error:
                    self.stats["failed_videos"] += 1
                    entry = {"video_path": video["video_path"], "error": repr(error), "time": time.time()}
                    self.errors.write(json.dumps(entry) + "\n")
                    self.errors.flush()
                    print(json.dumps(entry), flush=True)
                finally:
                    queue.task_done()
        reporter = asyncio.create_task(self.report())
        timeout = aiohttp.ClientTimeout(total=180)
        connector = aiohttp.TCPConnector(limit=self.args.concurrency)
        run_id = f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{os.getpid()}"
        with (self.output / f"index-rank{self.args.rank}-{run_id}.jsonl").open("x") as self.index, \
             (self.output / f"errors-rank{self.args.rank}-{run_id}.jsonl").open("x") as self.errors:
            async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
                await asyncio.gather(*(worker(session) for _ in range(self.args.video_workers)))
        reporter.cancel()
        await asyncio.gather(reporter, return_exceptions=True)
        state = "complete" if not self.stats["failed_videos"] else "complete_with_errors"
        write_json(self.output / f"status-rank{self.args.rank}.json", self.status(state))
        print(json.dumps(self.status(state)), flush=True)
        return bool(self.stats["failed_videos"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-folder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--language", help="ISO 639-1 language code; omit for automatic detection")
    parser.add_argument("--overlap-ms", type=int, default=40, choices=range(1000))
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--video-workers", type=int, default=4)
    parser.add_argument("--limit-videos", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.rank < args.world_size or args.concurrency < 1 or args.video_workers < 1:
        parser.error("Invalid rank, world size, or worker count")
    raise SystemExit(asyncio.run(Runner(args).run()))


if __name__ == "__main__":
    main()
