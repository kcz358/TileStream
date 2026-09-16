from __future__ import annotations

import argparse
import asyncio
import base64
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen3_tts_bridge import Qwen3TTSStreamBridge, load_qwen_tts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Qwen3-TTS streaming WebSocket server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    parser.add_argument("--speaker", default="Ryan")
    parser.add_argument("--language", default="English")
    parser.add_argument("--max-sessions", type=int, default=1)
    parser.add_argument(
        "--emit-every-frames",
        type=int,
        default=1,
        help=(
            "Emit a PCM chunk every N codec frames. 1 means partial text produces "
            "partial audio: each new codec frame (~80ms) is returned immediately."
        ),
    )
    parser.add_argument("--decode-window-frames", type=int, default=80)
    return parser.parse_args()


def encode_audio(chunk: np.ndarray, sample_rate: int, seq: int) -> dict[str, object]:
    pcm16 = (np.clip(chunk, -1.0, 1.0) * 32767).astype("<i2")
    return {
        "type": "audio",
        "audio": base64.b64encode(pcm16.tobytes()).decode(),
        "sample_rate_hz": sample_rate,
        "seq": seq,
    }


def create_app(args: argparse.Namespace) -> FastAPI:
    app = FastAPI()
    app.state.bridge = None
    app.state.executor = ThreadPoolExecutor(max_workers=1)
    app.state.sessions = asyncio.Semaphore(args.max_sessions)

    def _load() -> object:
        model = load_qwen_tts(args.model, args.device)
        bridge = Qwen3TTSStreamBridge(
            model, args.language, args.speaker, args.emit_every_frames, args.decode_window_frames
        )
        bridge.push_text("Warm up.")
        bridge.finish_request()
        return model

    @app.on_event("startup")
    async def startup() -> None:
        loop = asyncio.get_running_loop()
        app.state.bridge = await loop.run_in_executor(app.state.executor, _load)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.websocket("/v1/tts/stream")
    async def stream(websocket: WebSocket):
        if app.state.sessions.locked():
            await websocket.close(code=1013, reason="Server is at session capacity")
            return
        await websocket.accept()
        loop = asyncio.get_running_loop()
        bridge = Qwen3TTSStreamBridge(
            app.state.bridge,
            args.language,
            args.speaker,
            args.emit_every_frames,
            args.decode_window_frames,
        )
        seq = 0
        async with app.state.sessions:
            try:
                while True:
                    message = await websocket.receive_json()
                    event_type = message.get("type")
                    if event_type == "token_ids":
                        ids = [int(token_id) for token_id in message.get("token_ids", [])]
                        chunks = await loop.run_in_executor(
                            app.state.executor, bridge.push_token_ids, ids
                        )
                    elif event_type == "tokenize":
                        ids = await loop.run_in_executor(
                            app.state.executor, bridge._qwen_ids, str(message.get("text", ""))
                        )
                        await websocket.send_json({"type": "tokens", "token_ids": list(ids)})
                        continue
                    elif event_type == "text":
                        chunks = await loop.run_in_executor(
                            app.state.executor, bridge.push_text, str(message.get("text", ""))
                        )
                    elif event_type == "finish":
                        chunks = await loop.run_in_executor(app.state.executor, bridge.finish_request)
                    elif event_type == "ping":
                        await websocket.send_json({"type": "pong"})
                        continue
                    else:
                        await websocket.send_json({"type": "error", "message": f"Unknown event type: {event_type}"})
                        continue
                    for chunk, sample_rate in chunks:
                        await websocket.send_json(encode_audio(chunk, sample_rate, seq))
                        seq += 1
                    if event_type in ("token_ids", "text"):
                        # Acknowledge that this text has been fully consumed so the
                        # benchmark can time token -> frame pairing.
                        await websocket.send_json({"type": "ack"})
                    if event_type == "finish":
                        await websocket.send_json({"type": "done"})
            except WebSocketDisconnect:
                pass

    return app


if __name__ == "__main__":
    cli_args = parse_args()
    uvicorn.run(create_app(cli_args), host=cli_args.host, port=cli_args.port)
