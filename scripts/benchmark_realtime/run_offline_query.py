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

from aero_realtime.benchmark import ResultWriter, base_metadata, cut_chunk

# Offline regime: the query time is known, so the model ingests [0, t) as one
# prefill and answers at t. Output is capped so response time is not confounded
# by how verbose a model happens to be.
QUESTION = "What is happening in the video right now?"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark an offline model answering at known query times")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://localhost:8093/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--backend", default="offline-query")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--clip-dir", type=Path, help="Where to cache the [0, t) clips")
    parser.add_argument("--query-every", type=float, default=10.0, help="Seconds between two query points")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--video-fps", type=float, default=1.0)
    parser.add_argument("--max-side", type=int, default=308)
    parser.add_argument("--no-audio", action="store_true")
    parser.add_argument("--max-duration", type=float)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    return parser.parse_args()


def probe_duration(video: Path) -> float:
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        check=True, capture_output=True, text=True,
    )
    return float(output.stdout.strip())


def prepare_clips(video: Path, query_every: float, duration_s: float, clip_dir: Path,
                  fps: float, max_side: int) -> list[dict[str, Any]]:
    clip_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for index in range(1, math.floor(duration_s / query_every) + 1):
        at_s = index * query_every
        path = clip_dir / f"{video.stem}_q{at_s:g}s.mp4"
        if not path.exists() or path.stat().st_size == 0:
            cut_chunk(video, 0.0, at_s, path, fps=fps, max_side=max_side)
        clips.append({"index": index - 1, "at_s": at_s, "path": path})
    return clips


async def run(args: argparse.Namespace) -> None:
    duration_s = probe_duration(args.video)
    if args.max_duration:
        duration_s = min(duration_s, args.max_duration)
    clip_dir = args.clip_dir or args.output.parent / "clips"
    clips = prepare_clips(args.video, args.query_every, duration_s, clip_dir, args.video_fps, args.max_side)

    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key)
    writer = ResultWriter(args.output, base_metadata(args.backend, args.model, args.video, args))
    answers: list[dict[str, Any]] = []

    try:
        for clip in clips:
            content: list[dict[str, Any]] = [
                {"type": "video_url", "video_url": {"url": f"file://{clip['path'].resolve()}"}}
            ]
            if not args.no_audio:
                content.append(
                    {"type": "audio_url", "audio_url": {"url": f"file://{clip['path'].with_suffix('.wav').resolve()}"}}
                )
            content.append({"type": "text", "text": args.question})

            started = time.perf_counter()
            first_token_at = None
            pieces: list[str] = []
            stream = await client.chat.completions.create(
                model=args.model,
                messages=[{"role": "user", "content": content}],
                max_completion_tokens=args.max_tokens,
                temperature=args.temperature,
                seed=args.seed,
                timeout=args.request_timeout,
                stream=True,
            )
            async for event in stream:
                if not event.choices:
                    continue
                piece = event.choices[0].delta.content or ""
                if piece and first_token_at is None:
                    first_token_at = time.perf_counter()
                pieces.append(piece)
            finished = time.perf_counter()
            if first_token_at is None:
                raise RuntimeError(f"No tokens produced at query point {clip['at_s']}s")

            text = "".join(pieces).strip()
            answers.append({"at_s": clip["at_s"], "text": text})
            writer.write(
                {
                    "interval_index": clip["index"],
                    "query_at_s": clip["at_s"],
                    "context_s": clip["at_s"],
                    "ttft_s": first_token_at - started,
                    "response_s": finished - started,
                    "decode_s": finished - first_token_at,
                    "text": text,
                    "latency_s": first_token_at - started,
                    "status": "ok",
                    "error": None,
                }
            )
    except Exception as exc:
        writer.write(
            {
                "interval_index": len(writer.records), "query_at_s": None, "context_s": None,
                "ttft_s": None, "response_s": None, "decode_s": None, "text": "",
                "latency_s": None, "status": "error", "error": str(exc),
            }
        )
        raise
    finally:
        writer.close()
        args.output.with_suffix(".answers.json").write_text(
            json.dumps(answers, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        await client.close()


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.query_every <= 0:
        raise ValueError("--query-every must be positive")
    asyncio.run(run(parsed))
