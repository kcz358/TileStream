from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import time
import wave
from pathlib import Path

import cv2
import numpy as np
import websockets

from aero_realtime.benchmark import SAMPLE_RATE, load_video, wait_until


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream a local video to Aero's WebSocket server")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--url", default="ws://127.0.0.1:8090/v1/aero/realtime")
    parser.add_argument("--tts-url", default="ws://127.0.0.1:8091/v1/tts/stream")
    parser.add_argument("--audio-out", type=Path)
    parser.add_argument("--audio-chunk-ms", type=float, default=80.0)
    parser.add_argument("--video-fps", type=float, default=1.0)
    parser.add_argument("--instruction-every", type=float, default=10.0)
    parser.add_argument("--instruction", default="Describe what is happening now. ")
    parser.add_argument("--max-duration", type=float)
    parser.add_argument("--no-pacing", action="store_true")
    return parser.parse_args()


def frame_time(sample, index: int) -> float:
    metadata = sample.video_metadata
    indices = list(metadata.get("frames_indices", []))
    fps = metadata.get("fps") or sample.sample_fps or 1.0
    return float(indices[index]) / float(fps) if index < len(indices) else index / sample.sample_fps


def encode_frame(frame: np.ndarray) -> str:
    rgb = np.asarray(frame).transpose(1, 2, 0)
    if rgb.dtype != np.uint8:
        scale = 255.0 if float(rgb.max()) <= 1.0 else 1.0
        rgb = np.clip(rgb * scale, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(encoded).decode()


async def run(args: argparse.Namespace) -> None:
    sample = load_video(args.video, args.video_fps, args.max_duration)
    chunk_samples = max(1, round(SAMPLE_RATE * args.audio_chunk_ms / 1000))
    chunk_count = math.ceil(len(sample.audio) / chunk_samples)
    frame_times = [frame_time(sample, index) for index in range(len(sample.video))]
    next_frame = 0
    audio_frames: list[np.ndarray] = []
    audio_rate = 24000

    async with websockets.connect(args.url, max_size=16 * 1024 * 1024) as websocket, websockets.connect(
        args.tts_url, max_size=16 * 1024 * 1024, ping_interval=None
    ) as tts:
        session = json.loads(await websocket.recv())
        print(session)
        silence_token_id = session.get("silence_token_id")
        started = time.perf_counter()

        async def send_chunks():
            nonlocal next_frame
            for sequence in range(chunk_count):
                start = sequence * chunk_samples
                end = min(start + chunk_samples, len(sample.audio))
                t0, t1 = start / SAMPLE_RATE, end / SAMPLE_RATE
                if not args.no_pacing:
                    await wait_until(started, t1)
                audio = sample.audio[start:end]
                if len(audio) < chunk_samples:
                    audio = np.pad(audio, (0, chunk_samples - len(audio))).astype(np.float32)
                pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
                event = {
                    "type": "input.chunk",
                    "timestamp": t0,
                    "audio": base64.b64encode(pcm16.tobytes()).decode(),
                }
                if next_frame < len(sample.video) and frame_times[next_frame] < t1:
                    event["video"] = encode_frame(sample.video[next_frame])
                    event["frame_index"] = next_frame
                    metadata = sample.video_metadata
                    indices = list(metadata.get("frames_indices", []))
                    event["source_frame_index"] = indices[next_frame] if next_frame < len(indices) else next_frame
                    event["source_fps"] = float(metadata.get("fps") or 1.0)
                    event["video_fps"] = args.video_fps
                    next_frame += 1
                if args.instruction_every > 0 and math.floor(t0 / args.instruction_every) != math.floor(
                    (t0 - args.audio_chunk_ms / 1000) / args.instruction_every
                ):
                    event["text"] = args.instruction
                await websocket.send(json.dumps(event))
            await websocket.send('{"type":"input.done"}')

        async def receive_outputs():
            async for raw in websocket:
                event = json.loads(raw)
                if event.get("type") == "response.text.delta":
                    token_ids = event.get("token_ids") or []
                    if any(token_id != silence_token_id for token_id in token_ids) and event.get("delta"):
                        print(event["delta"], end="", flush=True)
                        await tts.send(json.dumps({"type": "text", "text": event["delta"]}))
                elif event.get("type") == "response.done":
                    print()
                    await tts.send(json.dumps({"type": "finish"}))
                    return
                elif event.get("type") == "error":
                    raise RuntimeError(event.get("message"))

        async def receive_audio():
            nonlocal audio_rate
            async for raw in tts:
                event = json.loads(raw)
                if event.get("type") == "audio":
                    audio_rate = event["sample_rate_hz"]
                    pcm16 = np.frombuffer(base64.b64decode(event["audio"]), dtype="<i2")
                    audio_frames.append(pcm16)
                elif event.get("type") == "error":
                    raise RuntimeError(event.get("message"))

        sender = asyncio.create_task(send_chunks())
        receiver = asyncio.create_task(receive_outputs())
        audio_receiver = asyncio.create_task(receive_audio())
        try:
            await asyncio.gather(sender, receiver)
        finally:
            receiver.cancel()
            await asyncio.gather(receiver, return_exceptions=True)
            audio_receiver.cancel()
            await asyncio.gather(audio_receiver, return_exceptions=True)
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)

    if audio_frames:
        pcm = np.concatenate(audio_frames)
        print(f"received {len(pcm) / audio_rate:.2f}s of audio")
        if args.audio_out:
            with wave.open(str(args.audio_out), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(audio_rate)
                handle.writeframes(pcm.tobytes())
            print(f"wrote {args.audio_out}")


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
