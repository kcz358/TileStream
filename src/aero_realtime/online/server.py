from __future__ import annotations

import argparse
import asyncio
import base64
import logging
import math
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from aero_realtime.eval.models.codec_utils import SAMPLE_RATE
from aero_realtime.online.codec import RawWindow, WindowCodec
from aero_realtime.online.session import OnlineModel, StreamSession
from aero_realtime.online.source import (
    CaptionDataset,
    VideoWindowReader,
)

LOGGER = logging.getLogger(__name__)
STATIC = Path(__file__).with_name("static")


class Connection:
    def __init__(
        self, websocket: WebSocket, model: OnlineModel, dataset: CaptionDataset, args
    ) -> None:
        self.websocket = websocket
        self.dataset = dataset
        self.args = args
        self.session = StreamSession(model, self.send)
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=3)
        self.send_lock = asyncio.Lock()
        self.producer: asyncio.Task | None = None
        self.started = False
        self.input_done = False
        self.source = ""
        self.codec = None
        self.origin = 0.0
        self.next_second = 0
        self.done_event: dict | None = None

    async def send(self, event: dict) -> None:
        if event["type"] == "session.done":
            self.done_event = event
            return
        async with self.send_lock:
            await self.websocket.send_json(event)

    async def windows(self):
        while (window := await self.queue.get()) is not None:
            yield window

    def enqueue(self, item) -> None:
        try:
            self.queue.put_nowait(item)
        except asyncio.QueueFull as exc:
            raise ValueError(
                "Input backlog exceeded three windows; restart with a lower FPS"
            ) from exc

    async def blocking(self, function, *args):
        task = asyncio.create_task(asyncio.to_thread(function, *args))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            await task
            raise

    async def file_input(self, sample) -> None:
        reader = VideoWindowReader(sample, self.codec.fps)
        try:
            while True:
                raw = await self.blocking(reader.read, self.origin)
                if raw is None:
                    break
                await asyncio.sleep(max(0.0, raw.capture_end - time.perf_counter()))
                await self.send({"type": "input.ack", "second": raw.second})
                window = await self.blocking(self.codec.encode, raw)
                self.enqueue(window)
            await self.queue.put(None)
        finally:
            reader.close()

    async def start(self, event: dict) -> None:
        if self.started:
            raise ValueError(
                "A connection supports one session; reconnect to start again"
            )
        fps = float(event.get("fps", self.args.fps))
        self.codec = WindowCodec(
            fps,
            max_pixels=self.args.max_pixels,
            encoder_preset=self.args.encoder_preset,
            encoder_threads=self.args.encoder_threads,
        )
        self.source = event.get("source", "file")
        if self.source not in ("file", "camera"):
            raise ValueError("Source must be file or camera")
        sample = None
        if self.source == "file":
            row = event.get("row", 0)
            if not isinstance(row, int) or isinstance(row, bool):
                raise ValueError("Row must be an integer")
            sample = await asyncio.to_thread(self.dataset.sample, row)
        self.started = True
        self.origin = time.perf_counter()
        await self.send(
            {
                "type": "session.ready",
                "source": self.source,
                "fps": fps,
                "sample": sample.info() if sample else None,
                "max_model_len": self.session.max_model_len,
            }
        )
        if sample is not None:
            self.producer = asyncio.create_task(self.file_input(sample))

    def decode_window(self, event: dict) -> RawWindow:
        second = event.get("second")
        if (
            not isinstance(second, int)
            or isinstance(second, bool)
            or second != self.next_second
        ):
            raise ValueError("Camera windows must be consecutive and start at zero")
        audio = base64.b64decode(event["audio"], validate=True)
        if len(audio) != SAMPLE_RATE * 2:
            raise ValueError(
                "Camera windows require exactly one second of mono PCM16 at 16 kHz"
            )
        encoded = event.get("frames", [])
        if (
            not isinstance(encoded, list)
            or len(encoded) > math.ceil(self.codec.fps) + 1
        ):
            raise ValueError("Too many video frames for the selected FPS")
        frames, pts = [], []
        for item in encoded:
            timestamp = float(item["timestamp"])
            if not math.isfinite(timestamp) or not second <= timestamp < second + 1:
                raise ValueError("Frame timestamp is outside its window")
            if pts and timestamp <= pts[-1]:
                raise ValueError("Frame timestamps must increase")
            jpeg = base64.b64decode(item["jpeg"], validate=True)
            if len(jpeg) > 2 * 1024 * 1024:
                raise ValueError("JPEG frame exceeds 2 MB")
            frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None or max(frame.shape[:2]) > 1920:
                raise ValueError("Invalid JPEG or frame side exceeds 1920 pixels")
            frames.append(frame)
            pts.append(timestamp)
        self.next_second += 1
        return RawWindow(
            second,
            frames,
            pts,
            np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0,
            self.origin + second + 1,
        )

    async def receive(self) -> None:
        while True:
            event = await self.websocket.receive_json()
            if not isinstance(event, dict):
                raise TypeError("Events must be JSON objects")
            kind = event.get("type")
            if kind == "session.start":
                await self.start(event)
            elif kind == "input.text" and self.started and not self.input_done:
                self.session.add_text(event.get("text"))
            elif (
                kind == "input.window"
                and self.started
                and self.source == "camera"
                and not self.input_done
            ):
                raw = self.decode_window(event)
                window = await self.blocking(self.codec.encode, raw)
                self.enqueue(window)
                await self.send({"type": "input.ack", "second": raw.second})
            elif kind == "input.done" and self.started:
                self.input_done = True
                if self.producer is not None:
                    self.producer.cancel()
                    await asyncio.gather(self.producer, return_exceptions=True)
                    self.producer = None
                await self.queue.put(None)
            elif kind == "ping":
                await self.send({"type": "pong"})
            else:
                raise ValueError(f"Unexpected event: {kind}")

    async def run(self) -> dict | None:
        receiver = asyncio.create_task(self.receive())
        generator = asyncio.create_task(self.session.run(self.windows()))
        tasks = {receiver, generator}
        try:
            while True:
                watched = tasks | ({self.producer} if self.producer else set())
                done, _ = await asyncio.wait(
                    watched, timeout=0.1, return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    if task.cancelled():
                        continue
                    task.result()
                    if task is self.producer:
                        self.producer = None
                    else:
                        return self.done_event
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            LOGGER.exception("Online session failed")
            try:
                await self.send({"type": "error", "message": str(exc)})
            except (WebSocketDisconnect, RuntimeError):
                pass
        finally:
            if self.producer is not None:
                tasks.add(self.producer)
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def create_app(args: argparse.Namespace) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.dataset = CaptionDataset(args.parquet, args.data_folder, args.video)
        app.state.active_sessions = 0
        model = OnlineModel(
            model=args.model,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_sessions,
            tensor_parallel_size=args.tensor_parallel_size,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enforce_eager=args.enforce_eager,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            engine_kwargs={"async_scheduling": False},
        )
        app.state.model = model
        try:
            await model.start()
            LOGGER.info("Online config: %s", vars(args))
            yield
        finally:
            await model.shutdown()

    app = FastAPI(lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    async def health():
        return {"status": "ok", "model": args.model}

    @app.get("/api/config")
    async def config():
        return {
            "model": Path(args.model).name,
            "fps": args.fps,
            "max_model_len": app.state.model._engine.model_config.max_model_len,
            "rows": app.state.dataset.rows,
        }

    async def get_sample(row: int):
        try:
            return await asyncio.to_thread(app.state.dataset.sample, row)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/sample")
    async def sample(row: int = 0):
        return (await get_sample(row)).info()

    @app.get("/api/video")
    async def video(row: int = 0):
        return FileResponse((await get_sample(row)).video_path, media_type="video/mp4")

    @app.websocket("/v1/aero/realtime")
    async def realtime(websocket: WebSocket):
        if app.state.active_sessions >= args.max_sessions:
            await websocket.close(code=1013, reason="Server is at session capacity")
            return
        app.state.active_sessions += 1
        terminal = None
        try:
            await websocket.accept()
            await websocket.send_json(
                {
                    "type": "session.created",
                    "sample_rate_hz": SAMPLE_RATE,
                    "audio_format": "pcm16",
                    "window_seconds": 1,
                    "max_model_len": app.state.model._engine.model_config.max_model_len,
                }
            )
            terminal = await Connection(
                websocket, app.state.model, app.state.dataset, args
            ).run()
        finally:
            app.state.active_sessions -= 1
            try:
                if terminal is not None:
                    await websocket.send_json(terminal)
                await websocket.close()
            except (WebSocketDisconnect, RuntimeError):
                pass

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Proactive Aero streaming caption demo"
    )
    parser.add_argument("--model", required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--parquet", default=None)
    inputs.add_argument("--video", default=None)
    parser.add_argument("--data-folder", default=".")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--max-model-len", type=int, default=262144)
    parser.add_argument("--max-sessions", type=int, default=1)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--max-pixels", type=int, default=360448)
    parser.add_argument("--encoder-preset", default="ultrafast")
    parser.add_argument("--encoder-threads", type=int, default=4)
    args = parser.parse_args()
    if args.parquet is None and args.video is None:
        args.video = "assets/demo.mp4"
    if args.max_sessions < 1 or not 53 <= args.max_model_len <= 262144:
        parser.error(
            "max-sessions must be positive and max-model-len must be between 53 and 262144"
        )
    WindowCodec(
        args.fps,
        max_pixels=args.max_pixels,
        encoder_preset=args.encoder_preset,
        encoder_threads=args.encoder_threads,
    )
    return args


def main() -> None:
    args = parse_args()
    uvicorn.run(
        create_app(args), host=args.host, port=args.port, ws_max_size=32 * 1024 * 1024
    )
