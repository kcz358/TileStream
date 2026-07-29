from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from vllm.engine.protocol import StreamingInput
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.tokenizers import cached_tokenizer_from_config
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.inputs.data import OmniTokensPrompt
from vllm_omni.model_executor.models.aero_realtime.aero_realtime import (
    AeroRealtimeForConditionalGeneration,
    AeroRealtimeStreamState,
)

from aero_realtime.benchmark import SAMPLE_RATE, ResultWriter, base_metadata, load_video

# Offline regime for Aero: everything up to the query point is fused into one
# prefill, then the question and a silence tail are decoded slot by slot. Chunk
# fusion follows the prefill_decode mode of lmms-eval's aero_realtime_vllm.
QUESTION = "What is happening in the video right now?"


class _StopGen(Exception):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Aero Realtime answering at known query times")
    parser.add_argument("--model", required=True)
    parser.add_argument("--deploy-config", default="/data/v-kaichen/vllm-omni/vllm_omni/deploy/aero_realtime.yaml")
    parser.add_argument("--backend", default="aero")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--query-every", type=float, default=10.0)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--question", default=QUESTION)
    parser.add_argument("--audio-chunk-ms", type=float, default=80.0)
    parser.add_argument("--video-fps", type=float, default=1.0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def probe_duration(video: Path) -> float:
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        check=True, capture_output=True, text=True,
    )
    return float(output.stdout.strip())


def metadata_value(metadata: object, key: str, default: Any = None) -> Any:
    return metadata.get(key, default) if isinstance(metadata, dict) else getattr(metadata, key, default)


def frame_time(sample: Any, index: int) -> float:
    indices = list(metadata_value(sample.video_metadata, "frames_indices", []))
    fps = metadata_value(sample.video_metadata, "fps", None) or sample.sample_fps or 1.0
    return float(indices[index]) / float(fps) if index < len(indices) else index / sample.sample_fps


def frame_metadata(sample: Any, index: int) -> dict[str, Any]:
    indices = list(metadata_value(sample.video_metadata, "frames_indices", []))
    source_index = indices[index] if index < len(indices) else index
    fps = metadata_value(sample.video_metadata, "fps", 1.0) or 1.0
    return {
        "fps": fps,
        "duration": 1.0 / float(fps),
        "total_num_frames": 1,
        "frames_indices": [source_index],
        "video_backend": metadata_value(sample.video_metadata, "video_backend", "decord"),
    }


def iter_chunks(sample: Any, chunk_samples: int, until_s: float, ask_text: str, silence_chunks: int):
    """Chunks covering [0, until_s), then the question, then a silence tail."""
    audio = sample.audio[: int(until_s * SAMPLE_RATE)]
    count = math.ceil(len(audio) / chunk_samples)
    frame_times = [frame_time(sample, i) for i in range(len(sample.video))]
    next_frame = 0
    for index in range(count):
        start = index * chunk_samples
        end = min(start + chunk_samples, len(audio))
        piece = audio[start:end].astype(np.float32, copy=False)
        if piece.size == 0:
            break
        if piece.shape[0] < chunk_samples:
            piece = np.pad(piece, (0, chunk_samples - piece.shape[0])).astype(np.float32, copy=False)
        t0, t1 = start / SAMPLE_RATE, end / SAMPLE_RATE
        chunk: dict[str, Any] = {"audio": piece, "timestamp": t0}
        if next_frame < len(sample.video) and frame_times[next_frame] < t1:
            chunk["video"] = (sample.video[next_frame : next_frame + 1], frame_metadata(sample, next_frame))
            chunk["mm_processor_kwargs"] = {"fps": sample.sample_fps, "do_sample_frames": False}
            next_frame += 1
        yield chunk

    silence = np.zeros(chunk_samples, dtype=np.float32)
    step = chunk_samples / SAMPLE_RATE
    base = count * step
    yield {"audio": silence, "timestamp": base, "text": ask_text}
    for j in range(silence_chunks):
        yield {"audio": silence, "timestamp": base + (j + 1) * step}


def split_chunks(chunks):
    """(prefill, tail); prefill includes the question chunk so its audio slots
    live in the fused prefill, matching training."""
    everything = list(chunks)
    text_index = next((i for i, c in enumerate(everything) if c.get("text")), len(everything))
    return everything[: text_index + 1], everything[text_index + 1 :]


def fuse_prompts(prompts, audio_pad_id: int):
    """Concat per-chunk prompts into one OmniTokensPrompt.

    Runs of consecutive pure-audio chunks merge into a single audio item whose
    contiguous audio_pad tokens collapse to one placeholder; vLLM's chunked
    audio path re-expands it. This keeps the multimodal item count small enough
    for placeholder matching to stay tractable.
    """
    prompts = list(prompts)
    if not prompts:
        return None

    token_ids: list[int] = []
    stream_ids: list[int] = []
    audios: list[Any] = []
    videos: list[Any] = []
    processor_kwargs: dict[str, Any] = {}
    pending_audio: list[Any] = []
    pending_stream_ids: list[int] = []

    def flush() -> None:
        if not pending_audio:
            return
        merged = (
            pending_audio[0]
            if len(pending_audio) == 1
            else np.concatenate(pending_audio).astype(np.float32, copy=False)
        )
        audios.append(merged)
        token_ids.append(audio_pad_id)
        stream_ids.extend(pending_stream_ids)
        pending_audio.clear()
        pending_stream_ids.clear()

    for prompt in prompts:
        prompt_ids = prompt["prompt_token_ids"]
        data = prompt.get("multi_modal_data") or {}
        extra = prompt.get("additional_information") or {}
        chunk_stream_ids = (extra.get("ids") or {}).get("text_stream_ids") or []
        audio_item = data.get("audio")
        video_item = data.get("video")
        for key, value in (prompt.get("mm_processor_kwargs") or {}).items():
            processor_kwargs.setdefault(key, value)

        is_pure_audio = (
            audio_item is not None
            and video_item is None
            and not [tid for tid in prompt_ids if tid != audio_pad_id]
        )
        if is_pure_audio:
            pending_audio.append(np.asarray(audio_item))
            pending_stream_ids.extend(chunk_stream_ids)
            continue

        flush()
        token_ids.extend(prompt_ids)
        stream_ids.extend(chunk_stream_ids)
        if audio_item is not None:
            audios.append(audio_item)
        if video_item is not None:
            videos.append(video_item)
    flush()

    multi_modal: dict[str, Any] = {}
    if audios:
        multi_modal["audio"] = audios
    if videos:
        multi_modal["video"] = videos
    fused: dict[str, Any] = {
        "prompt_token_ids": token_ids,
        "multi_modal_data": multi_modal,
        "additional_information": {
            "ids": {"text_stream_ids": stream_ids},
            "meta": {"aero_realtime": True},
        },
    }
    if processor_kwargs:
        fused["mm_processor_kwargs"] = processor_kwargs
    return OmniTokensPrompt(**fused)


async def run(args: argparse.Namespace) -> None:
    duration_s = probe_duration(args.video)
    sample = load_video(args.video, args.video_fps, duration_s)
    chunk_samples = max(1, round(SAMPLE_RATE * args.audio_chunk_ms / 1000))
    query_points = [i * args.query_every for i in range(1, math.floor(duration_s / args.query_every) + 1)]

    config = yaml.safe_load(Path(args.deploy_config).read_text())
    config["stages"][0]["enforce_eager"] = False
    temporary = Path(args.output).parent / ".aero_deploy.yaml"
    temporary.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(yaml.safe_dump(config))

    omni = AsyncOmni(
        model=args.model,
        deploy_config=str(temporary),
        log_stats=False,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    tokenizer = cached_tokenizer_from_config(omni.model_config)
    audio_pad_id = tokenizer.convert_tokens_to_ids("<|audio_pad|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    skip_ids = {
        tokenizer.convert_tokens_to_ids(t)
        for t in ("<|rt_pad|>", "<|audio_pad|>", "<|video_pad|>", "<|audio_start|>",
                  "<|audio_end|>", "<|vision_start|>", "<|vision_end|>")
    }
    stop_ids = {im_end_id}
    if tokenizer.eos_token_id is not None:
        stop_ids.add(tokenizer.eos_token_id)

    async def render(prompt):
        parsed = parse_model_prompt(omni.model_config, prompt)
        (engine_input,) = await omni.renderer.render_cmpl_async([parsed])
        extra = prompt.get("additional_information") if isinstance(prompt, dict) else None
        if extra is not None and isinstance(engine_input, dict):
            engine_input["additional_information"] = extra
        return StreamingInput(prompt=engine_input)

    ask_text = args.question if args.question.endswith(" ") else args.question + " "
    writer = ResultWriter(args.output, base_metadata(args.backend, args.model, args.video, args))
    answers: list[dict[str, Any]] = []

    try:
        for index, at_s in enumerate(query_points):
            prefill_chunks, tail_chunks = split_chunks(
                iter_chunks(sample, chunk_samples, at_s, ask_text, args.max_tokens * 4)
            )
            state = AeroRealtimeStreamState()
            feedback: asyncio.Queue[list[int]] = asyncio.Queue()

            async def stream_inputs():
                async def pre_iter():
                    for chunk in prefill_chunks:
                        yield chunk

                quiet: asyncio.Queue[list[int]] = asyncio.Queue()
                prefill_prompts = []
                async for prompt in AeroRealtimeForConditionalGeneration.buffer_realtime_omni(
                    pre_iter(), quiet, omni.model_config, state=state
                ):
                    quiet.put_nowait([])
                    prefill_prompts.append(prompt)
                fused = fuse_prompts(prefill_prompts, audio_pad_id)
                if fused is not None:
                    yield await render(fused)

                async def tail_iter():
                    for chunk in tail_chunks:
                        yield chunk

                async for prompt in AeroRealtimeForConditionalGeneration.buffer_realtime_omni(
                    tail_iter(), feedback, omni.model_config, state=state
                ):
                    yield await render(prompt)

            params = SamplingParams(
                temperature=0.0, top_p=1.0, top_k=-1, seed=args.seed,
                max_tokens=1, output_kind=RequestOutputKind.DELTA, skip_clone=True,
            )
            request_id = f"aero-query-{uuid.uuid4()}"
            collected: list[int] = []
            slots = 0
            started = time.perf_counter()
            first_token_at = None
            try:
                async for output in omni.generate(
                    stream_inputs(), request_id=request_id, sampling_params_list=[params]
                ):
                    if not output.outputs:
                        continue
                    token_ids = list(output.outputs[0].token_ids)
                    if not token_ids:
                        continue
                    slots += 1
                    feedback.put_nowait(token_ids)
                    for token_id in token_ids:
                        if token_id in stop_ids:
                            raise _StopGen()
                        if token_id in skip_ids:
                            continue
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        collected.append(token_id)
                        if len(collected) >= args.max_tokens:
                            raise _StopGen()
            except _StopGen:
                pass
            finally:
                try:
                    await omni.abort(request_id)
                except Exception:
                    pass
            finished = time.perf_counter()
            if first_token_at is None:
                first_token_at = finished

            text = tokenizer.decode(collected, skip_special_tokens=True)
            answers.append({"at_s": at_s, "text": text})
            writer.write(
                {
                    "interval_index": index,
                    "query_at_s": at_s,
                    "context_s": at_s,
                    "ttft_s": first_token_at - started,
                    "response_s": finished - started,
                    "decode_s": finished - first_token_at,
                    "tokens": len(collected),
                    "slots": slots,
                    "ms_per_slot": 1000 * (finished - first_token_at) / max(slots, 1),
                    "text": text,
                    "latency_s": first_token_at - started,
                    "status": "ok",
                    "error": None,
                }
            )
    finally:
        writer.close()
        args.output.with_suffix(".answers.json").write_text(
            json.dumps(answers, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
