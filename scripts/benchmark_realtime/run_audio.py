from __future__ import annotations

import argparse
import asyncio
import base64
import json
import statistics
import time
import wave
from pathlib import Path

import numpy as np
import websockets

from aero_realtime.benchmark import ResultWriter, latency_summary

DEFAULT_TEXT = (
    "Hi, I am Qwen. This is a streaming text token benchmark that keeps the "
    "speaker talking for a while so the audio lag can be measured as the text "
    "grows token by token."
)


def build_parser(*, default_output: Path | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure Qwen3-TTS streaming lag: a dummy Aero text emitter sends one "
            "text token every token-interval (one Aero token = 80ms of audio), and we "
            "time token i against the i-th audio frame returned by the TTS server."
        )
    )
    parser.add_argument("--tts-url", default="ws://127.0.0.1:8091/v1/tts/stream")
    parser.add_argument("--output", required=default_output is None, default=default_output, type=Path)
    parser.add_argument("--text", default=DEFAULT_TEXT, help="Text the dummy Aero emitter will speak.")
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="Repeat --text this many times to build a longer token stream (e.g. 5 minutes of speech).",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=0.0,
        help=(
            "Target spoken duration in seconds. When > 0 the token stream is trimmed (or --text "
            "repeated) to about this many tokens at the token interval. Useful for e.g. 300s."
        ),
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        help=(
            "Optional file with one already-tokenized token ID per line. When given the "
            "dummy emitter streams these exact IDs instead of tokenizing --text."
        ),
    )
    parser.add_argument(
        "--token-interval-ms",
        type=float,
        default=80.0,
        help="Aero token cadence: one token represents this much of the text timeline (80ms).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=0,
        help="Stop the dummy emitter after this many tokens (0 = speak the whole text).",
    )
    parser.add_argument(
        "--warmup-pairs",
        type=int,
        default=3,
        help="Number of leading pairs excluded from the steady-state lag/RTF summary.",
    )
    parser.add_argument("--audio-out", type=Path, help="Optionally write the received audio to a wav file.")
    parser.add_argument("--plot", type=Path, help="Optionally write a lag/RTF-vs-time PNG plot.")
    parser.add_argument("--real-time", dest="real_time", action="store_true", default=True)
    parser.add_argument("--no-real-time", dest="real_time", action="store_false")
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


def read_token_file(path: Path) -> list[int]:
    ids = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            ids.append(int(line))
    if not ids:
        raise ValueError(f"No token IDs found in {path}")
    return ids


async def resolve_token_ids(tts, args: argparse.Namespace) -> list[int]:
    """Get the Aero-style token stream.

    Prefers --token-file (already-tokenized IDs). Otherwise ask the TTS server to
    tokenize --text with the exact Qwen tokenizer it will consume, so one token sent
    equals one Qwen text token.
    """
    if args.token_file is not None:
        base = read_token_file(args.token_file)
    else:
        base = []
        for _ in range(max(1, args.repetitions)):
            await tts.send(json.dumps({"type": "tokenize", "text": args.text}))
            while True:
                event = json.loads(await tts.recv())
                if event.get("type") == "tokens":
                    base.extend(int(token_id) for token_id in event["token_ids"])
                    break
                if event.get("type") == "error":
                    raise RuntimeError(event.get("message"))
    if not base:
        raise ValueError("Tokenizer returned no tokens")
    if args.duration_s > 0:
        target = max(1, round(args.duration_s / (args.token_interval_ms / 1000.0)))
        if len(base) < target:
            repeats = (target + len(base) - 1) // len(base)
            base = (base * repeats)[:target]
        else:
            base = base[:target]
    return base


async def run(args: argparse.Namespace) -> None:
    token_interval_s = args.token_interval_ms / 1000.0

    token_sent_at: list[float] = []
    frame_recv_at: list[float] = []
    frame_seconds: list[float] = []
    audio_frames: list[np.ndarray] = []
    audio_rate = [24000]
    lags: list[float] = []

    started_at = 0.0
    finish_sent_at: list[float | None] = [None]
    interrupted_error: list[str | None] = [None]

    async with websockets.connect(args.tts_url, max_size=64 * 1024 * 1024, ping_interval=None) as tts:
        token_ids = await resolve_token_ids(tts, args)
        if args.max_tokens > 0:
            token_ids = token_ids[: args.max_tokens]
        if not token_ids:
            raise ValueError("No tokens to send")

        writer = ResultWriter(
            args.output,
            metadata(args, len(token_ids), 0, 0, 0, 0),
        )

        def record_pair(frame_index: int) -> None:
            """Write one pair the moment its frame arrives (OOM/connection resilient)."""
            token_index = frame_index + 1  # token 0 is prefill and yields no frame
            if token_index >= len(token_sent_at):
                return
            send_t = token_sent_at[token_index]
            recv_t = frame_recv_at[frame_index]
            lag = recv_t - send_t
            lags.append(lag)
            text_time_s = (token_index + 1) * token_interval_s
            audio_time_s = (frame_index + 1) * token_interval_s
            wall_elapsed = recv_t - started_at
            previous_recv = frame_recv_at[frame_index - 1] if frame_index > 0 else started_at
            writer.write(
                {
                    "pair_index": frame_index,
                    "frame_index": frame_index,
                    "token_index": token_index,
                    "token_id": token_ids[token_index],
                    "token_sent_at_s": send_t - started_at,
                    "audio_frame_recv_at_s": recv_t - started_at,
                    "lag_s": lag,
                    "latency_s": lag,
                    "lag_tokens": lag / token_interval_s,
                    "text_time_s": text_time_s,
                    "audio_returned_s": audio_time_s,
                    "audio_pcm_s": sum(frame_seconds[: frame_index + 1]),
                    "wall_elapsed_s": wall_elapsed,
                    "service_rtf": lag / token_interval_s,
                    "rtf_cumulative": wall_elapsed / audio_time_s if audio_time_s > 0 else None,
                    "rtf_incremental": (recv_t - previous_recv) / token_interval_s,
                    "frame_pcm_s": frame_seconds[frame_index],
                    "status": "ok",
                    "error": None,
                }
            )

        async def emit_tokens() -> None:
            nonlocal started_at
            started_at = time.perf_counter()
            for index, token_id in enumerate(token_ids):
                if args.real_time:
                    target = started_at + index * token_interval_s
                    delay = target - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)
                token_sent_at.append(time.perf_counter())
                await tts.send(json.dumps({"type": "token_ids", "token_ids": [token_id]}))
            finish_sent_at[0] = time.perf_counter()
            await tts.send(json.dumps({"type": "finish"}))

        async def receive_audio() -> None:
            async for raw in tts:
                event = json.loads(raw)
                event_type = event.get("type")
                if event_type == "audio":
                    audio_rate[0] = event["sample_rate_hz"]
                    pcm = np.frombuffer(base64.b64decode(event["audio"]), dtype="<i2")
                    frame_recv_at.append(time.perf_counter())
                    frame_seconds.append(pcm.size / audio_rate[0])
                    audio_frames.append(pcm)
                    record_pair(len(frame_recv_at) - 1)
                elif event_type == "done":
                    return
                elif event_type == "error":
                    raise RuntimeError(event.get("message"))

        emitter = asyncio.create_task(emit_tokens())
        receiver = asyncio.create_task(receive_audio())
        try:
            await asyncio.gather(emitter, receiver)
        except (websockets.exceptions.ConnectionClosed, ConnectionError, RuntimeError) as exc:
            # Keep whatever pairs were already written (e.g. if the server OOMs).
            interrupted_error[0] = str(exc)
            print(f"connection interrupted after {len(lags)} pairs: {exc}")
        finally:
            for task in (emitter, receiver):
                if not task.done():
                    task.cancel()
            await asyncio.gather(emitter, receiver, return_exceptions=True)

    if not token_sent_at:
        raise RuntimeError("No tokens were sent; is the TTS server running?")

    paired = len(lags)
    finish_marker = finish_sent_at[0] if finish_sent_at[0] is not None else float("inf")
    streaming_frames = sum(1 for recv_t in frame_recv_at if recv_t < finish_marker)
    tail_frames = len(frame_recv_at) - paired
    writer.metadata = metadata(args, len(token_ids), paired, len(frame_recv_at), streaming_frames, tail_frames)
    writer.close()
    print(
        f"pairs={paired} tokens_sent={len(token_sent_at)} frames_received={len(frame_recv_at)} "
        f"(streaming={streaming_frames}, tail={tail_frames})"
        + (f" interrupted: {interrupted_error[0]}" if interrupted_error[0] else "")
    )

    if args.plot and lags:
        write_plot(args.plot, frame_recv_at, lags, started_at, token_interval_s)

    if lags:
        warmup = max(0, args.warmup_pairs)
        steady = lags[warmup:] if len(lags) > warmup else lags
        print(f"lag_s: mean={statistics.fmean(lags):.4f} median={statistics.median(lags):.4f}")
        print(f"lag_s (steady, after warmup): mean={statistics.fmean(steady):.4f} median={statistics.median(steady):.4f}")
        print(f"lag summary: {latency_summary(lags)}")
        service_rtf = [lag / token_interval_s for lag in lags]
        print(
            f"service_rtf (lag/audio_per_token): mean={statistics.fmean(service_rtf):.3f} "
            f"median={statistics.median(service_rtf):.3f}"
        )

    if audio_frames and args.audio_out:
        pcm = np.concatenate(audio_frames)
        with wave.open(str(args.audio_out), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(audio_rate[0])
            handle.writeframes(pcm.tobytes())
        print(f"wrote {args.audio_out} ({len(pcm) / audio_rate[0]:.2f}s)")


def write_plot(
    path: Path,
    frame_recv_at: list[float],
    lags: list[float],
    started_at: float,
    token_interval_s: float,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"skipping plot ({exc})")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # x-axis: text time of the paired token (frame k -> token k+1).
    text_time = [(k + 2) * token_interval_s for k in range(len(lags))]
    lag_ms = [lag * 1000.0 for lag in lags]
    service_rtf = [lag / token_interval_s for lag in lags]
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(text_time, lag_ms, lw=0.8, color="tab:red")
    axes[0].set_ylabel("lag (ms)")
    axes[0].set_title("TTS lag vs growing utterance (token k+1 vs frame k)")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(text_time, service_rtf, lw=0.8, color="tab:blue")
    axes[1].axhline(1.0, color="gray", ls="--", lw=0.8)
    axes[1].set_ylabel("service RTF (lag / 80ms)")
    axes[1].grid(True, alpha=0.3)
    audio_time = [(k + 1) * token_interval_s for k in range(len(lags))]
    wall = [frame_recv_at[k] - started_at for k in range(len(lags))]
    cumulative = [w / a if a > 0 else None for w, a in zip(wall, audio_time)]
    axes[2].plot(text_time, cumulative, lw=0.8, color="tab:green")
    axes[2].axhline(1.0, color="gray", ls="--", lw=0.8)
    axes[2].set_ylabel("cumulative RTF")
    axes[2].set_xlabel("text timeline (s)")
    axes[2].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"wrote {path}")


def metadata(
    args: argparse.Namespace,
    tokens_sent: int,
    pairs: int,
    frames_received: int,
    streaming_frames: int,
    tail_frames: int,
) -> dict:
    return {
        "backend": "qwen3-tts",
        "tts_url": args.tts_url,
        "token_interval_ms": args.token_interval_ms,
        "real_time": args.real_time,
        "text": args.text if args.token_file is None else None,
        "token_file": str(args.token_file) if args.token_file else None,
        "tokens_sent": tokens_sent,
        "pairs": pairs,
        "frames_received": frames_received,
        "streaming_frames": streaming_frames,
        "tail_frames": tail_frames,
        "arguments": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.token_interval_ms <= 0:
        raise ValueError("--token-interval-ms must be positive")
    asyncio.run(run(parsed))
