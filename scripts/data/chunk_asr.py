import argparse
import asyncio
import base64
import gzip
import hashlib
import io
import json
import math
import os
import time
import unicodedata
import uuid
import wave
from pathlib import Path
from types import SimpleNamespace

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


def aligned_words(text, alignment, start, end):
    positions = [i for i, char in enumerate(text)
                 if char == "'" or unicodedata.category(char)[0] in "LN"]
    normalized_parts = [unicodedata.normalize("NFKC", text[i]) for i in positions]
    normalized = "".join(normalized_parts)
    normalized_positions = [i for i, part in zip(positions, normalized_parts) for _ in part]
    normalized_words = [unicodedata.normalize("NFKC", item.text) for item in alignment]
    if any(not word for word in normalized_words) or "".join(normalized_words) != normalized:
        raise ValueError("Aligned words do not match the ASR transcript")
    words = []
    cursor = 0
    text_start = 0
    previous_end = start
    for item, normalized_word in zip(alignment, normalized_words):
        cursor += len(normalized_word)
        text_end = normalized_positions[cursor] if cursor < len(normalized_positions) else len(text)
        word_start = float(item.start_time) + start
        word_end = float(item.end_time) + start
        if (not math.isfinite(word_start) or not math.isfinite(word_end)
                or not start <= word_start <= word_end <= end + 0.08
                or word_end < previous_end):
            raise ValueError(f"Invalid alignment timing: {word_start}, {word_end}")
        word_start = min(word_start, end)
        word_end = min(word_end, end)
        words.append({"text": text[text_start:text_end], "start": word_start, "end": word_end})
        text_start = text_end
        previous_end = word_end
    if text.strip() and not words:
        raise ValueError("Nonempty ASR transcript has no aligned words")
    return words


class Runner:
    def __init__(self, args):
        self.args = args
        self.semaphore = asyncio.Semaphore(args.concurrency)
        self.started = time.time()
        self.stats = {"completed_videos": 0, "skipped_videos": 0, "failed_videos": 0,
                      "completed_chunks": 0, "transcribed_chunks": 0,
                      "aligned_chunks": 0, "audio_seconds": 0.0}
        self.output = args.output
        self.output.mkdir(parents=True, exist_ok=True)
        self.index = None
        self.errors = None

    def result_path(self, video_path, directory=None):
        key = hashlib.sha256(video_path.encode()).hexdigest()
        return (directory or self.output) / "transcripts" / key[:2] / f"{key}.json.gz"

    async def request(self, session, endpoint, payload):
        async with self.semaphore:
            for attempt in range(5):
                try:
                    async with session.post(self.args.endpoint.rstrip("/") + endpoint,
                                            json=payload) as response:
                        body = await response.text()
                        if response.status != 200:
                            raise RuntimeError(f"HTTP {response.status}: {body[:1000]}")
                        return json.loads(body)
                except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, ValueError):
                    if attempt == 4:
                        raise
                    await asyncio.sleep(min(2 ** attempt, 10))

    async def transcribe(self, session, payload):
        from transformers.models.qwen3_asr.processing_qwen3_asr import _parse_single_output

        audio_url = "data:audio/wav;base64," + base64.b64encode(payload).decode("ascii")
        request = {
            "model": self.args.model,
            "messages": [{"role": "user", "content": [
                {"type": "audio_url", "audio_url": {"url": audio_url}},
            ]}],
            "temperature": 0,
            "max_tokens": self.args.max_completion_tokens,
        }
        if self.args.language:
            request["messages"].append({"role": "assistant", "content":
                                        f"language {self.args.language}<asr_text>"})
            request["continue_final_message"] = True
            request["add_generation_prompt"] = False
        result = await self.request(session, "/v1/chat/completions", request)
        choice = result["choices"][0]
        for temperature, penalty in ((0.2, 1.05), (0.4, 1.1), (0.6, 1.2)):
            if choice.get("finish_reason") != "length":
                break
            request.update(temperature=temperature, repetition_penalty=penalty)
            result = await self.request(session, "/v1/chat/completions", request)
            choice = result["choices"][0]
        text = choice["message"]["content"]
        if not isinstance(text, str):
            raise TypeError("Invalid transcription response")
        if choice.get("finish_reason") == "length":
            raise ValueError("ASR output truncated")
        parsed = _parse_single_output(text)
        language = self.args.language or parsed["language"] or ""
        text = parsed["transcription"]
        self.stats["transcribed_chunks"] += 1
        return language, text

    async def align(self, session, chunk, samples):
        from transformers.models.qwen3_asr.processing_qwen3_asr import Qwen3ASRProcessor, _fix_timestamps

        words = Qwen3ASRProcessor.split_words_for_alignment(None, chunk["transcript"], chunk["language"])
        if not words:
            raise ValueError("Nonempty ASR transcript has no words")
        prompt = "<|audio_start|><|audio_pad|><|audio_end|>" + "".join(
            word + "<timestamp><timestamp>" for word in words
        )
        payload = {
            "model": self.args.forced_aligner,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "audio_url", "audio_url": {"url":
                    "data:audio/wav;base64," + base64.b64encode(wav_bytes(samples)).decode("ascii")}},
            ]}],
            "task": "token_classify",
            "chat_template": "{{ messages[0]['content'] }}",
            "encoding_format": "base64",
            "embed_dtype": "float16",
            "use_activation": False,
        }
        result = await self.request(session, "/pooling", payload)
        logits = np.frombuffer(base64.b64decode(result["data"][0]["data"]), dtype=np.float16)
        count = len(words) * 2
        if len(logits) != count * self.args.timestamp_classes:
            raise ValueError(f"Expected {count} timestamp predictions; server must use STEP pooling")
        valid_classes = min(self.args.timestamp_classes,
                            math.ceil((chunk["end"] - chunk["start"]) * 1000 / self.args.timestamp_segment_ms) + 1)
        raw_ms = logits.reshape(count, self.args.timestamp_classes)[:, :valid_classes].argmax(axis=-1)
        raw_ms = raw_ms * self.args.timestamp_segment_ms
        fixed_ms = np.maximum.accumulate(await asyncio.to_thread(_fix_timestamps, raw_ms))
        alignment = [SimpleNamespace(text=word, start_time=fixed_ms[i * 2] / 1000,
                                     end_time=fixed_ms[i * 2 + 1] / 1000) for i, word in enumerate(words)]
        self.stats["aligned_chunks"] += 1
        return aligned_words(chunk["transcript"], alignment, chunk["start"], chunk["end"])

    async def process_video(self, session, video):
        path = self.result_path(video["video_path"])
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as f:
                previous = json.load(f)
            settings = {"pipeline": "asr" if self.args.stage == "asr" else "asr_then_forced_alignment",
                        "model": self.args.model,
                        "chunk_seconds": self.args.chunk_seconds, "language": self.args.language,
                        "forced_aligner": self.args.forced_aligner,
                        "max_completion_tokens": self.args.max_completion_tokens}
            if any(previous.get(key) != value for key, value in settings.items()):
                raise ValueError(f"Existing result has different ASR settings: {path}")
            self.stats["skipped_videos"] += 1
            return
        source = self.args.data_folder / video["video_path"]
        duration, audio = await decode_video(source)
        if self.args.stage == "align":
            asr_path = self.result_path(video["video_path"], self.args.asr_dir)
            with gzip.open(asr_path, "rt", encoding="utf-8") as f:
                result = json.load(f)
            if (result["pipeline"] != "asr" or result["video_path"] != video["video_path"]
                    or result["duration"] != duration or result["chunk_seconds"] != self.args.chunk_seconds
                    or result["model"] != self.args.model):
                raise ValueError(f"Unexpected ASR source: {asr_path}")
            chunks = result["chunks"]
            pending = []
            for chunk in chunks:
                if not chunk["transcript"].strip():
                    continue
                if audio is None:
                    raise ValueError(f"ASR transcript exists for video without audio: {source}")
                samples = self.samples(audio, chunk["start"], chunk["end"])
                pending.append((chunk, asyncio.create_task(self.align(session, chunk, samples))))
                if len(pending) >= self.args.concurrency:
                    await self.resolve_chunks(pending)
                    pending = []
            await self.resolve_chunks(pending)
            result["pipeline"] = "asr_then_forced_alignment"
            result["forced_aligner"] = self.args.forced_aligner
            self.save_result(path, video, result)
            return
        chunks = []
        pending = []
        for index in range(math.ceil(duration / self.args.chunk_seconds)):
            start = float(index * self.args.chunk_seconds)
            end = min(start + self.args.chunk_seconds, duration)
            chunk = {"start": start, "end": end, "transcript": "", "language": "", "words": []}
            chunks.append(chunk)
            if audio is not None:
                samples = self.samples(audio, start, end)
                pending.append((chunk, asyncio.create_task(self.transcribe(session, wav_bytes(samples)))))
            if len(pending) >= self.args.concurrency:
                await self.resolve_chunks(pending)
                pending = []
        await self.resolve_chunks(pending)
        result = {"video_path": video["video_path"], "sample_ids": video["sample_ids"],
                  "duration": duration, "duration_hint": video["duration_hint"],
                  "pipeline": "asr", "model": self.args.model,
                  "chunk_seconds": self.args.chunk_seconds, "forced_aligner": self.args.forced_aligner,
                  "max_completion_tokens": self.args.max_completion_tokens,
                  "language": self.args.language,
                  "sample_rate": 16000, "status": "ok" if audio is not None else "no_audio",
                  "chunks": chunks}
        self.save_result(path, video, result)

    @staticmethod
    def samples(audio, start, end):
        start_sample = round(start * 16000)
        end_sample = round(end * 16000)
        samples = audio[start_sample:end_sample]
        required = max(end_sample - start_sample, 8000)
        if len(samples) < required:
            samples = np.pad(samples, (0, required - len(samples)))
        return samples

    def save_result(self, path, video, result):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        with gzip.open(temporary, "xt", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)
        temporary.rename(path)
        self.stats["completed_videos"] += 1
        self.stats["completed_chunks"] += len(result["chunks"])
        self.stats["audio_seconds"] += result["duration"]
        self.index.write(json.dumps({"video_path": video["video_path"], "output": str(path),
                                     "chunks": len(result["chunks"]), "status": result["status"]}) + "\n")
        self.index.flush()

    async def resolve_chunks(self, pending):
        if not pending:
            return
        values = await asyncio.gather(*(task for _, task in pending), return_exceptions=True)
        for (chunk, _), value in zip(pending, values):
            if isinstance(value, BaseException):
                raise value
            if self.args.stage == "asr":
                chunk["language"], chunk["transcript"] = value
            else:
                chunk["words"] = value

    def status(self, state):
        elapsed = time.time() - self.started
        return dict(state=state, stage=self.args.stage, rank=self.args.rank, endpoint=self.args.endpoint,
                    pid=os.getpid(), elapsed_seconds=round(elapsed, 1),
                    chunks_per_second=round(self.stats["transcribed_chunks"] / max(elapsed, 1), 2),
                    **self.stats)

    async def report(self):
        while True:
            write_json(self.output / f"status-rank{self.args.rank}.json", self.status("running"))
            print(json.dumps(self.status("running")), flush=True)
            await asyncio.sleep(30)

    async def run(self):
        manifest = self.output / "manifest.jsonl"
        manifest_text = self.args.manifest.read_text(encoding="utf-8")
        if manifest.exists():
            if manifest.read_text(encoding="utf-8") != manifest_text:
                raise ValueError(f"Existing output has a different manifest: {manifest}")
        else:
            with manifest.open("x", encoding="utf-8") as f:
                f.write(manifest_text)
        videos = [json.loads(line) for line in manifest_text.splitlines()]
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
                except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError, ImportError,
                        asyncio.TimeoutError, aiohttp.ClientError) as error:
                    self.stats["failed_videos"] += 1
                    entry = {"video_path": video["video_path"], "error": repr(error), "time": time.time()}
                    self.errors.write(json.dumps(entry) + "\n")
                    self.errors.flush()
                    print(json.dumps(entry), flush=True)
                finally:
                    queue.task_done()
        reporter = asyncio.create_task(self.report())
        timeout = aiohttp.ClientTimeout(total=self.args.request_timeout)
        connector = aiohttp.TCPConnector(limit=self.args.concurrency)
        run_id = f"{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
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
    parser = argparse.ArgumentParser(description="Transcribe long audio chunks, then force-align their text")
    parser.add_argument("--stage", choices=("asr", "align"), required=True)
    parser.add_argument("--asr-dir", type=Path, help="Completed ASR output; required for --stage align")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-folder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--language", help="Language name, e.g. English; omit for automatic detection")
    parser.add_argument("--chunk-seconds", type=int, default=30, choices=range(2, 181), metavar="2..180")
    parser.add_argument("--max-completion-tokens", type=int, default=4096)
    parser.add_argument("--forced-aligner", default="Qwen/Qwen3-ForcedAligner-0.6B")
    parser.add_argument("--timestamp-classes", type=int, default=5000)
    parser.add_argument("--timestamp-segment-ms", type=int, default=80)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--video-workers", type=int)
    parser.add_argument("--limit-videos", type=int, default=0)
    args = parser.parse_args()
    if args.concurrency is None:
        args.concurrency = 128 if args.stage == "align" else 64
    if args.video_workers is None:
        args.video_workers = 32 if args.stage == "align" else 4
    if args.stage == "align" and (args.asr_dir is None or args.asr_dir.resolve() == args.output.resolve()):
        parser.error("Align requires --asr-dir and a separate --output directory")
    if not 0 <= args.rank < args.world_size or args.concurrency < 1 or args.video_workers < 1:
        parser.error("Invalid rank, world size, or worker count")
    if args.max_completion_tokens < 1 or args.request_timeout <= 0 or args.limit_videos < 0:
        parser.error("Token limit and timeout must be positive; video limit must be nonnegative")
    raise SystemExit(asyncio.run(Runner(args).run()))


if __name__ == "__main__":
    main()
