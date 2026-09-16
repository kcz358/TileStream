from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import uvicorn
import yaml
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from vllm.engine.protocol import StreamingInput
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.tokenizers import cached_tokenizer_from_config
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.model_executor.models.aero_realtime.aero_realtime import AeroRealtimeForConditionalGeneration

from aero_realtime.benchmark import SAMPLE_RATE

_MAX_AUDIO_BYTES = SAMPLE_RATE * 2 * 2  # Two seconds of mono PCM16.
_MAX_FRAME_BYTES = 5 * 1024 * 1024
_MAX_FRAME_SIDE = 4096


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aero Realtime WebSocket server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--deploy-config", default="vllm_omni/deploy/aero_realtime.yaml")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=262144)
    parser.add_argument("--tensor-parallel-size", type=int)
    parser.add_argument("--stage-0-devices")
    parser.add_argument("--mm-encoder-attn-backend")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-sessions", type=int, default=1)
    return parser.parse_args()


class AeroWebSocketSession:
    def __init__(self, omni: AsyncOmni, websocket: WebSocket, seed: int, args: argparse.Namespace) -> None:
        self.omni = omni
        self.websocket = websocket
        self.seed = seed
        self.request_id = f"aero-ws-{uuid.uuid4()}"
        self.chunks: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=64)
        self.feedback: asyncio.Queue[list[int]] = asyncio.Queue()
        self.tokenizer = cached_tokenizer_from_config(omni.model_config)
        self.silence_token_id = omni.model_config.hf_config.rt_pad_token_index
        self.received_done = False

    @staticmethod
    def decode_audio(data: str) -> np.ndarray:
        raw = base64.b64decode(data)
        if len(raw) > _MAX_AUDIO_BYTES:
            raise ValueError(f"Audio chunk exceeds {_MAX_AUDIO_BYTES} bytes")
        if len(raw) % 2:
            raise ValueError("PCM16 audio must contain an even number of bytes")
        pcm = np.frombuffer(raw, dtype="<i2")
        return (pcm.astype(np.float32) / 32768.0).copy()

    @staticmethod
    def decode_frame(data: str) -> np.ndarray:
        raw = base64.b64decode(data)
        if len(raw) > _MAX_FRAME_BYTES:
            raise ValueError(f"JPEG frame exceeds {_MAX_FRAME_BYTES} bytes")
        encoded = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Invalid JPEG frame")
        if max(frame.shape[:2]) > _MAX_FRAME_SIDE:
            raise ValueError(f"Frame side exceeds {_MAX_FRAME_SIDE} pixels")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return np.transpose(rgb, (2, 0, 1))[None, ...]

    async def receive(self) -> None:
        try:
            while True:
                message = await self.websocket.receive_json()
                event_type = message.get("type")
                if event_type == "input.chunk":
                    audio = self.decode_audio(message["audio"])
                    if audio.size == 0:
                        raise ValueError("input.chunk audio is empty")
                    chunk: dict[str, Any] = {
                        "audio": audio,
                        "timestamp": float(message.get("timestamp", 0.0)),
                    }
                    if message.get("video"):
                        video = self.decode_frame(message["video"])
                        source_fps = float(message.get("source_fps", 1.0))
                        sample_fps = float(message.get("video_fps", 1.0))
                        if source_fps <= 0 or sample_fps <= 0:
                            raise ValueError("source_fps and video_fps must be positive")
                        chunk["video"] = (
                            video,
                            {
                                "fps": source_fps,
                                "duration": 1.0 / source_fps,
                                "total_num_frames": 1,
                                "frames_indices": [int(message.get("source_frame_index", 0))],
                                "video_backend": "websocket",
                            },
                        )
                        chunk["mm_processor_kwargs"] = {"fps": sample_fps, "do_sample_frames": False}
                    if message.get("text"):
                        chunk["text"] = str(message["text"])
                    await self.chunks.put(chunk)
                    await self.websocket.send_json({"type": "input.ack", "timestamp": chunk["timestamp"]})
                elif event_type == "input.done":
                    self.received_done = True
                    await self.chunks.put(None)
                    return
                elif event_type == "ping":
                    await self.websocket.send_json({"type": "pong"})
                else:
                    await self.websocket.send_json({"type": "error", "message": f"Unknown event type: {event_type}"})
        except WebSocketDisconnect:
            if not self.received_done:
                if self.chunks.full():
                    self.chunks.get_nowait()
                self.chunks.put_nowait(None)

    async def chunk_stream(self):
        while True:
            chunk = await self.chunks.get()
            if chunk is None:
                return
            yield chunk

    async def streaming_inputs(self):
        prompts = AeroRealtimeForConditionalGeneration.buffer_realtime_omni(
            self.chunk_stream(), self.feedback, self.omni.model_config
        )
        async for prompt in prompts:
            parsed = parse_model_prompt(self.omni.model_config, prompt)
            (engine_input,) = await self.omni.renderer.render_cmpl_async([parsed])
            if isinstance(engine_input, dict) and prompt.get("additional_information") is not None:
                engine_input["additional_information"] = prompt["additional_information"]
            yield StreamingInput(prompt=engine_input)

    async def generate(self) -> None:
        params = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            seed=self.seed,
            max_tokens=1,
            output_kind=RequestOutputKind.DELTA,
            skip_clone=True,
        )
        try:
            async for output in self.omni.generate(
                self.streaming_inputs(), request_id=self.request_id, sampling_params_list=[params]
            ):
                request_output = getattr(output, "request_output", output)
                if request_output is None or not request_output.outputs:
                    continue
                token_ids = list(request_output.outputs[0].token_ids)
                if not token_ids:
                    continue
                self.feedback.put_nowait(token_ids)
                text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
                await self.websocket.send_json(
                    {"type": "response.text.delta", "delta": text, "token_ids": token_ids}
                )
            await self.websocket.send_json({"type": "response.done"})
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            try:
                await self.websocket.send_json({"type": "error", "message": str(exc)})
            except (WebSocketDisconnect, RuntimeError):
                pass
            raise
        finally:
            await self.omni.abort(self.request_id)

    async def run(self) -> None:
        receiver = asyncio.create_task(self.receive())
        generator = asyncio.create_task(self.generate())
        tasks = {receiver, generator}
        done: set[asyncio.Task] = set()
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        finally:
            pending = tasks - done
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            task.result()


def build_omni(args: argparse.Namespace) -> tuple[AsyncOmni, str]:
    config = yaml.safe_load(Path(args.deploy_config).read_text())
    config["stages"][0]["enforce_eager"] = False
    if args.mm_encoder_attn_backend:
        config["stages"][0]["mm_encoder_attn_backend"] = args.mm_encoder_attn_backend
    temporary = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.safe_dump(config, temporary)
    temporary.close()
    kwargs: dict[str, Any] = {
        "model": args.model,
        "deploy_config": temporary.name,
        "log_stats": False,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
    }
    if args.tensor_parallel_size:
        kwargs["tensor_parallel_size"] = args.tensor_parallel_size
        kwargs["stage_0_devices"] = args.stage_0_devices or ",".join(map(str, range(args.tensor_parallel_size)))
    return AsyncOmni(**kwargs), temporary.name


def create_app(args: argparse.Namespace) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.omni, config_path = build_omni(args)
        app.state.sessions = asyncio.Semaphore(args.max_sessions)
        try:
            yield
        finally:
            os.unlink(config_path)

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health():
        return {"status": "ok", "model": args.model}

    @app.websocket("/v1/aero/realtime")
    async def realtime(websocket: WebSocket):
        if app.state.sessions.locked():
            await websocket.close(code=1013, reason="Server is at session capacity")
            return
        await websocket.accept()
        await websocket.send_json(
            {
                "type": "session.created",
                "audio_format": "pcm16",
                "sample_rate_hz": SAMPLE_RATE,
                "silence_token_id": app.state.omni.model_config.hf_config.rt_pad_token_index,
            }
        )
        async with app.state.sessions:
            await AeroWebSocketSession(app.state.omni, websocket, args.seed, args).run()

    return app


if __name__ == "__main__":
    cli_args = parse_args()
    uvicorn.run(create_app(cli_args), host=cli_args.host, port=cli_args.port)
