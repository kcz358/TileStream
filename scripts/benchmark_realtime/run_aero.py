from __future__ import annotations

import argparse
import asyncio
import gc
import math
import tempfile
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from vllm.engine.protocol import StreamingInput
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.tokenizers import cached_tokenizer_from_config
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.model_executor.models.aero_realtime.aero_realtime import AeroRealtimeForConditionalGeneration

from aero_realtime.benchmark import SAMPLE_RATE, ResultWriter, base_metadata, load_video, wait_until


def build_parser(*, default_video: Path | None = None, default_output: Path | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark Aero Realtime on a real-time video stream")
    parser.add_argument("--model", required=True)
    parser.add_argument("--video", required=default_video is None, default=default_video, type=Path)
    parser.add_argument("--output", required=default_output is None, default=default_output, type=Path)
    parser.add_argument("--deploy-config", default="vllm_omni/deploy/aero_realtime.yaml")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--audio-chunk-ms", type=float, default=80.0)
    parser.add_argument("--instruction-every", type=float, default=10.0)
    parser.add_argument("--instruction", default="Describe what is happening now. ")
    parser.add_argument(
        "--system-prompt",
        default="",
        help=(
            "Optional text prepended to the first chunk. Empty by default: Aero's native prompt "
            "format hardcodes its own system slot, and injecting a streaming instruction silences it."
        ),
    )
    parser.add_argument("--video-fps", type=float, default=1.0)
    parser.add_argument("--max-duration", type=float)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--tensor-parallel-size", type=int)
    parser.add_argument("--stage-0-devices")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage-init-timeout", type=int, default=900)
    parser.add_argument("--init-timeout", type=int, default=1200)
    return parser


def parse_args() -> argparse.Namespace:
    return build_parser().parse_args()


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


async def run(args: argparse.Namespace, on_tokens=None) -> None:
    sample = load_video(args.video, args.video_fps, args.max_duration)
    chunk_samples = max(1, round(SAMPLE_RATE * args.audio_chunk_ms / 1000))
    chunk_count = math.ceil(len(sample.audio) / chunk_samples)
    interval_count = math.ceil(sample.duration_s / args.interval)
    chunk_intervals = [
        min(int((sequence * chunk_samples / SAMPLE_RATE) / args.interval), interval_count - 1)
        for sequence in range(chunk_count)
    ]
    last_chunk = [max(i for i, owner in enumerate(chunk_intervals) if owner == interval) for interval in range(interval_count)]
    pending: deque[tuple[int, int]] = deque()
    token_counts = [0] * interval_count
    token_ids_per_interval: list[list[int]] = [[] for _ in range(interval_count)]
    input_finished_at = [0.0] * interval_count
    next_frame = 0
    frame_times = [frame_time(sample, i) for i in range(len(sample.video))]
    feedback: asyncio.Queue[list[int]] = asyncio.Queue()
    config = yaml.safe_load(Path(args.deploy_config).read_text())
    config["stages"][0]["enforce_eager"] = False
    temporary_config = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.safe_dump(config, temporary_config)
    temporary_config.close()

    kwargs: dict[str, Any] = {
        "model": args.model,
        "deploy_config": temporary_config.name,
        "log_stats": False,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "stage_init_timeout": args.stage_init_timeout,
        "init_timeout": args.init_timeout,
    }
    if args.tensor_parallel_size:
        kwargs["tensor_parallel_size"] = args.tensor_parallel_size
        kwargs["stage_0_devices"] = args.stage_0_devices or ",".join(map(str, range(args.tensor_parallel_size)))
    omni = AsyncOmni(**kwargs)
    tokenizer = cached_tokenizer_from_config(omni.model_config)
    gc.collect()
    gc.disable()
    started_at = time.perf_counter()

    async def chunks():
        nonlocal next_frame
        for sequence in range(chunk_count):
            start = sequence * chunk_samples
            end = min(start + chunk_samples, len(sample.audio))
            t0, t1 = start / SAMPLE_RATE, end / SAMPLE_RATE
            await wait_until(started_at, t1)
            audio = sample.audio[start:end]
            if len(audio) < chunk_samples:
                audio = np.pad(audio, (0, chunk_samples - len(audio))).astype(np.float32)
            chunk: dict[str, Any] = {"audio": audio, "timestamp": t0}
            if next_frame < len(sample.video) and frame_times[next_frame] < t1:
                chunk["video"] = (sample.video[next_frame : next_frame + 1], frame_metadata(sample, next_frame))
                chunk["mm_processor_kwargs"] = {"fps": sample.sample_fps, "do_sample_frames": False}
                next_frame += 1
            if args.instruction_every > 0 and math.floor(t0 / args.instruction_every) != math.floor((t0 - args.audio_chunk_ms / 1000) / args.instruction_every):
                chunk["text"] = args.instruction
            if sequence == 0 and args.system_prompt:
                chunk["text"] = args.system_prompt + " " + chunk.get("text", "")
            interval_index = chunk_intervals[sequence]
            pending.append((sequence, interval_index))
            input_finished_at[interval_index] = time.perf_counter()
            yield chunk

    async def inputs():
        prompt_iter = AeroRealtimeForConditionalGeneration.buffer_realtime_omni(chunks(), feedback, omni.model_config)
        async for prompt in prompt_iter:
            parsed = parse_model_prompt(omni.model_config, prompt)
            (engine_input,) = await omni.renderer.render_cmpl_async([parsed])
            if isinstance(engine_input, dict) and isinstance(prompt, dict) and prompt.get("additional_information") is not None:
                engine_input["additional_information"] = prompt["additional_information"]
            yield StreamingInput(prompt=engine_input)

    request_id = f"aero-benchmark-{uuid.uuid4()}"
    params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        seed=args.seed,
        max_tokens=1,
        output_kind=RequestOutputKind.DELTA,
        skip_clone=True,
    )
    writer = ResultWriter(args.output, base_metadata("aero", args.model, args.video, args))
    written = 0
    try:
        async for output in omni.generate(inputs(), request_id=request_id, sampling_params_list=[params]):
            request_output = output.request_output
            if output.final_output_type != "text" or request_output is None or not request_output.outputs:
                continue
            token_ids = list(request_output.outputs[0].token_ids)
            if not token_ids:
                continue
            feedback.put_nowait(token_ids)
            if on_tokens is not None:
                on_tokens(token_ids, tokenizer, omni.model_config)
            if not pending:
                continue
            sequence, interval_index = pending.popleft()
            token_counts[interval_index] += len(token_ids)
            token_ids_per_interval[interval_index].extend(token_ids)
            if sequence != last_chunk[interval_index]:
                continue
            finished_at = time.perf_counter()
            end_s = min((interval_index + 1) * args.interval, sample.duration_s)
            writer.write(
                {
                    "interval_index": interval_index,
                    "input_start_s": interval_index * args.interval,
                    "input_end_s": end_s,
                    "input_finished_at_s": input_finished_at[interval_index] - started_at,
                    "output_finished_at_s": finished_at - started_at,
                    "target_tokens": token_counts[interval_index],
                    "actual_tokens": token_counts[interval_index],
                    "text": tokenizer.decode(token_ids_per_interval[interval_index], skip_special_tokens=True),
                    "token_ids": token_ids_per_interval[interval_index],
                    "latency_s": finished_at - (started_at + end_s),
                    "service_latency_s": finished_at - input_finished_at[interval_index],
                    "input_delay_s": input_finished_at[interval_index] - (started_at + end_s),
                    "status": "ok",
                    "error": None,
                }
            )
            written += 1
        if written != interval_count:
            raise RuntimeError(f"Expected {interval_count} completed intervals, wrote {written}")
    except Exception as exc:
        writer.write({"interval_index": written, "status": "error", "error": str(exc)})
        raise
    finally:
        gc.enable()
        writer.close()
        await omni.abort(request_id)


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.interval <= 0 or parsed.audio_chunk_ms <= 0 or parsed.video_fps <= 0:
        raise ValueError("--interval, --audio-chunk-ms, and --video-fps must be positive")
    asyncio.run(run(parsed))
