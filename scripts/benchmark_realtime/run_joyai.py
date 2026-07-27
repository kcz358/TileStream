from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from aero_realtime.benchmark import ResultWriter, base_metadata, wait_until

# JoyAI decides speak / silence / delegate on its own each tick, so there is no
# poll turn: one frame in, one decision out. The orchestrator keeps session state,
# so only the new frame travels per tick.
DEFAULT_QUERY = "Comment on what is happening whenever something is worth pointing out."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark JoyAI-VL-Interaction on a simulated real-time video stream")
    parser.add_argument("--server", default="http://127.0.0.1:8070")
    parser.add_argument("--model", default="JoyAI-VL-Interaction")
    parser.add_argument("--backend", default="joyai")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frame-dir", type=Path, help="Where to cache the per-tick JPEG frames")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between two ticks")
    parser.add_argument("--query", default=DEFAULT_QUERY, help="Standing instruction, sent on the first tick")
    parser.add_argument("--max-side", type=int, default=308)
    parser.add_argument("--max-duration", type=float)
    parser.add_argument("--max-ticks", type=int)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    return parser.parse_args()


def probe_duration(video: Path) -> float:
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        check=True, capture_output=True, text=True,
    )
    return float(output.stdout.strip())


def prepare_frames(video: Path, interval_s: float, duration_s: float, frame_dir: Path, max_side: int) -> list[dict[str, Any]]:
    frame_dir.mkdir(parents=True, exist_ok=True)
    scale = f"scale='min({max_side},iw)':'min({max_side},ih)':force_original_aspect_ratio=decrease"
    frames = []
    for index in range(math.ceil(duration_s / interval_s)):
        at_s = min(index * interval_s, max(duration_s - 0.05, 0.0))
        path = frame_dir / f"{video.stem}_{interval_s:g}s_{index:05d}.jpg"
        if not path.exists() or path.stat().st_size == 0:
            subprocess.run(
                ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-ss", f"{at_s:.3f}", "-i", str(video),
                 "-frames:v", "1", "-vf", scale, str(path)],
                check=True, capture_output=True,
            )
        frames.append({"index": index, "start_s": index * interval_s,
                       "end_s": min((index + 1) * interval_s, duration_s), "path": path})
    return frames


async def run(args: argparse.Namespace) -> None:
    duration_s = probe_duration(args.video)
    if args.max_duration:
        duration_s = min(duration_s, args.max_duration)
    frame_dir = args.frame_dir or args.output.parent / "frames"
    frames = prepare_frames(args.video, args.interval, duration_s, frame_dir, args.max_side)
    if args.max_ticks is not None:
        frames = frames[: args.max_ticks]

    session_id = f"bench-{uuid.uuid4()}"
    url = args.server.rstrip("/") + "/v1/chat/completions"
    writer = ResultWriter(args.output, base_metadata(args.backend, args.model, args.video, args))
    transcript: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=args.request_timeout) as client:
        await client.post(args.server.rstrip("/") + "/reset", json={"session_id": session_id})
        started_at = time.perf_counter()
        try:
            for frame in frames:
                # No catch-up: if the previous tick overran, this returns immediately.
                await wait_until(started_at, frame["end_s"])
                input_finished_at = time.perf_counter()

                data_url = "data:image/jpeg;base64," + base64.b64encode(frame["path"].read_bytes()).decode()
                content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": data_url}}]
                if frame["index"] == 0 and args.query:
                    content.insert(0, {"type": "text", "text": args.query})

                response = await client.post(
                    url,
                    headers={"x-session-id": session_id},
                    json={"session_id": session_id, "messages": [{"role": "user", "content": content}]},
                )
                response.raise_for_status()
                payload = response.json()
                finished_at = time.perf_counter()

                interaction = payload.get("interaction", {}) or {}
                action = interaction.get("action", "?")
                text = payload["choices"][0]["message"]["content"] or ""
                spoke = action in ("response", "delegate")
                transcript.append({"tick": frame["index"], "action": action, "text": text})

                writer.write(
                    {
                        "interval_index": frame["index"],
                        "input_start_s": frame["start_s"],
                        "input_end_s": frame["end_s"],
                        "input_finished_at_s": input_finished_at - started_at,
                        "output_finished_at_s": finished_at - started_at,
                        "spoke": spoke,
                        "action": action,
                        "text": text,
                        "server_latency_ms": interaction.get("latency_ms"),
                        "inference_skipped": interaction.get("inference_skipped", False),
                        "latency_s": finished_at - (started_at + frame["end_s"]),
                        "service_latency_s": finished_at - input_finished_at,
                        "input_delay_s": input_finished_at - (started_at + frame["end_s"]),
                        "status": "ok",
                        "error": None,
                    }
                )
        except Exception as exc:
            writer.write(
                {
                    "interval_index": len(writer.records), "input_start_s": None, "input_end_s": None,
                    "input_finished_at_s": None, "output_finished_at_s": None, "spoke": False,
                    "action": "error", "text": "", "server_latency_ms": None, "inference_skipped": False,
                    "latency_s": None, "service_latency_s": None, "input_delay_s": None,
                    "status": "error", "error": str(exc),
                }
            )
            raise
        finally:
            writer.close()
            args.output.with_suffix(".transcript.json").write_text(
                json.dumps(transcript, indent=2, ensure_ascii=False), encoding="utf-8"
            )


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.interval <= 0:
        raise ValueError("--interval must be positive")
    asyncio.run(run(parsed))
