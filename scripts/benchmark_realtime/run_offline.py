from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from aero_realtime.benchmark import (
    POLL_PROMPT,
    RESPOND_PROMPT,
    STREAMING_SYSTEM_PROMPT,
    ResultWriter,
    base_metadata,
    cut_chunk,
    looks_affirmative,
    wait_until,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark an offline (turn-based) omni model on a simulated real-time video stream",
    )
    parser.add_argument("--model", required=True, help="Model name as served by the OpenAI-compatible endpoint")
    parser.add_argument("--base-url", default="http://localhost:8091/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--backend", default="offline", help="Label recorded in the results metadata")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-dir", type=Path, help="Where to cache the per-interval video chunks")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between two polls")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--decision-max-tokens", type=int, default=8)
    parser.add_argument("--video-fps", type=float, default=1.0, help="Frames kept per second inside each chunk")
    parser.add_argument("--max-side", type=int, default=308, help="Longest frame side after downscaling")
    parser.add_argument("--max-duration", type=float)
    parser.add_argument("--max-intervals", type=int)
    parser.add_argument("--use-audio-in-video", action="store_true", help="Let the server interleave audio into video tokens")
    parser.add_argument("--no-audio", action="store_true", help="Send video only, for vision-language models without an audio tower")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    return parser.parse_args()


def probe_duration(video: Path) -> float:
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(output.stdout.strip())


def prepare_chunks(
    video: Path, interval_s: float, duration_s: float, chunk_dir: Path, fps: float, max_side: int
) -> list[dict[str, Any]]:
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    for index in range(math.ceil(duration_s / interval_s)):
        start_s = index * interval_s
        end_s = min((index + 1) * interval_s, duration_s)
        path = chunk_dir / f"{video.stem}_{interval_s:g}s_{index:05d}.mp4"
        if not path.exists() or path.stat().st_size == 0:
            cut_chunk(video, start_s, end_s - start_s, path, fps=fps, max_side=max_side)
        chunks.append({"index": index, "start_s": start_s, "end_s": end_s, "path": path})
    return chunks


class Session:
    """Holds the growing conversation; both polls and answers stay in the history."""

    def __init__(self, client: AsyncOpenAI, args: argparse.Namespace) -> None:
        self.client = client
        self.args = args
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": STREAMING_SYSTEM_PROMPT}]

    async def ask(self, max_tokens: int) -> str:
        extra_body: dict[str, Any] = {}
        if self.args.use_audio_in_video:
            extra_body["mm_processor_kwargs"] = {"use_audio_in_video": True}
        completion = await self.client.chat.completions.create(
            model=self.args.model,
            messages=self.messages,
            max_completion_tokens=max_tokens,
            temperature=self.args.temperature,
            seed=self.args.seed,
            timeout=self.args.request_timeout,
            extra_body=extra_body,
        )
        choice = completion.choices[0]
        if choice.finish_reason not in ("stop", "length"):
            raise RuntimeError(f"Generation failed with finish_reason={choice.finish_reason!r}")
        text = (choice.message.content or "").strip()
        self.messages.append({"role": "assistant", "content": text})
        return text

    def observe(self, chunk_path: Path, prompt: str) -> None:
        content: list[dict[str, Any]] = [
            {"type": "video_url", "video_url": {"url": f"file://{chunk_path.resolve()}"}}
        ]
        if not self.args.no_audio:
            content.append(
                {"type": "audio_url", "audio_url": {"url": f"file://{chunk_path.with_suffix('.wav').resolve()}"}}
            )
        content.append({"type": "text", "text": prompt})
        self.messages.append({"role": "user", "content": content})

    def follow_up(self, prompt: str) -> None:
        self.messages.append({"role": "user", "content": [{"type": "text", "text": prompt}]})


async def run(args: argparse.Namespace) -> None:
    duration_s = probe_duration(args.video)
    if args.max_duration:
        duration_s = min(duration_s, args.max_duration)
    chunk_dir = args.chunk_dir or args.output.parent / "chunks"
    chunks = prepare_chunks(args.video, args.interval, duration_s, chunk_dir, args.video_fps, args.max_side)
    if args.max_intervals is not None:
        chunks = chunks[: args.max_intervals]

    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key)
    session = Session(client, args)
    writer = ResultWriter(args.output, base_metadata(args.backend, args.model, args.video, args))
    started_at = time.perf_counter()

    try:
        for chunk in chunks:
            # No catch-up: if the previous turn overran, this returns immediately and we fall behind.
            await wait_until(started_at, chunk["end_s"])
            input_finished_at = time.perf_counter()

            session.observe(chunk["path"], POLL_PROMPT)
            decision = await session.ask(args.decision_max_tokens)
            decided_at = time.perf_counter()

            spoke = looks_affirmative(decision)
            response = ""
            if spoke:
                session.follow_up(RESPOND_PROMPT)
                response = await session.ask(args.max_tokens)
            finished_at = time.perf_counter()

            writer.write(
                {
                    "interval_index": chunk["index"],
                    "input_start_s": chunk["start_s"],
                    "input_end_s": chunk["end_s"],
                    "input_finished_at_s": input_finished_at - started_at,
                    "output_finished_at_s": finished_at - started_at,
                    "spoke": spoke,
                    "decision_text": decision,
                    "response_text": response,
                    "decision_latency_s": decided_at - input_finished_at,
                    "response_latency_s": finished_at - decided_at if spoke else None,
                    "latency_s": finished_at - (started_at + chunk["end_s"]),
                    "service_latency_s": finished_at - input_finished_at,
                    "input_delay_s": input_finished_at - (started_at + chunk["end_s"]),
                    "status": "ok",
                    "error": None,
                }
            )
    except Exception as exc:
        writer.write(
            {
                "interval_index": len(writer.records),
                "input_start_s": None,
                "input_end_s": None,
                "input_finished_at_s": None,
                "output_finished_at_s": None,
                "spoke": False,
                "decision_text": "",
                "response_text": "",
                "decision_latency_s": None,
                "response_latency_s": None,
                "latency_s": None,
                "service_latency_s": None,
                "input_delay_s": None,
                "status": "error",
                "error": str(exc),
            }
        )
        raise
    finally:
        writer.close()
        transcript = args.output.with_suffix(".transcript.json")
        transcript.write_text(json.dumps(session.messages, indent=2, ensure_ascii=False), encoding="utf-8")
        await client.close()


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.interval <= 0:
        raise ValueError("--interval must be positive")
    asyncio.run(run(parsed))
