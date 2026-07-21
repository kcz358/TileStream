from __future__ import annotations

import argparse
import asyncio
import tempfile
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml
from vllm import SamplingParams
from vllm.engine.protocol import StreamingInput
from vllm.multimodal.inputs import PlaceholderRange
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.sampling_params import RequestOutputKind
from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
    register_pipeline,
)
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.core.prefix_cache import OmniTensorPrefixCache
from vllm_omni.worker.gpu_model_runner import GPUModelRunner

from aero_realtime.benchmark import ResultWriter, base_metadata, iter_intervals, load_video, read_manifest, wait_until

DEFAULT_MODELS = {
    "qwen2.5": "/data/v-kaichen/azure_blob/pretrained_models/huggingface/Qwen2.5-Omni-7B",
    "qwen3": "/data/v-kaichen/azure_blob/pretrained_models/huggingface/Qwen3-Omni-30B-A3B-Instruct",
}
DEFAULT_CONFIGS = {
    "qwen2.5": "vllm_omni/deploy/qwen2_5_omni.yaml",
    "qwen3": "vllm_omni/deploy/qwen3_omni_moe.yaml",
}


_original_get_merged_multimodal_states = OmniTensorPrefixCache.get_merged_multimodal_states


def _get_merged_multimodal_states(self, query_start_loc, input_batch, multimodal_outputs, num_scheduled_tokens):
    return _original_get_merged_multimodal_states(
        self,
        query_start_loc,
        input_batch,
        multimodal_outputs or {},
        num_scheduled_tokens,
    )


OmniTensorPrefixCache.get_merged_multimodal_states = _get_merged_multimodal_states

_original_update_streaming_request = GPUModelRunner._update_streaming_request


def _update_streaming_request(self, req_id, new_req_data):
    previous_state = self.requests[req_id]
    previous_features = list(previous_state.mm_features)
    new_features = list(new_req_data.mm_features)
    model_type = getattr(self.model_config.hf_config, "model_type", "")
    if model_type == "qwen3_omni_moe":
        offset = len(previous_state.prompt_token_ids or ())
        new_features = [
            replace(
                feature,
                mm_position=PlaceholderRange(
                    offset=feature.mm_position.offset + offset,
                    length=feature.mm_position.length,
                    is_embed=feature.mm_position.is_embed,
                ),
            )
            for feature in new_features
        ]
    new_req_data.mm_features = previous_features + new_features
    return _original_update_streaming_request(self, req_id, new_req_data)


GPUModelRunner._update_streaming_request = _update_streaming_request


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark turn-based Qwen Omni against an Aero token manifest")
    parser.add_argument("--variant", choices=DEFAULT_MODELS, required=True)
    parser.add_argument("--model")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--aero-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--deploy-config")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--instruction-every", type=float, default=10.0)
    parser.add_argument("--instruction", default="Describe what is happening now. ")
    parser.add_argument("--video-fps", type=float, default=1.0)
    parser.add_argument("--max-duration", type=float)
    parser.add_argument("--max-intervals", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument(
        "--stage-devices",
        default=None,
        help="Devices for the thinker stage; defaults to 0 for Qwen2.5 and 0+1+2+3 for Qwen3.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage-init-timeout", type=int, default=900)
    parser.add_argument("--init-timeout", type=int, default=1200)
    return parser.parse_args()


def turn(variant: str, instruction: str, first: bool) -> str:
    if variant == "qwen2.5":
        media = "<|vision_bos|><|VIDEO|><|vision_eos|><|audio_bos|><|AUDIO|><|audio_eos|>"
    else:
        media = "<|vision_start|><|video_pad|><|vision_end|><|audio_start|><|audio_pad|><|audio_end|>"
    prefix = "" if first else "<|im_end|>\n"
    return f"{prefix}<|im_start|>user\n{media}{instruction}<|im_end|>\n<|im_start|>assistant\n"


def register_qwen3_thinker_only() -> None:
    register_pipeline(
        PipelineConfig(
            model_type="qwen3_omni_moe",
            model_arch="Qwen3OmniMoeForConditionalGeneration",
            stages=(
                StagePipelineConfig(
                    stage_id=0,
                    model_stage="thinker",
                    execution_type=StageExecutionType.LLM_AR,
                    input_sources=(),
                    final_output=True,
                    final_output_type="text",
                    owns_tokenizer=True,
                    requires_multimodal_data=True,
                    hf_config_name="thinker_config",
                    engine_output_type="latent",
                    sampling_constraints={"detokenize": True},
                ),
            ),
        )
    )


async def run(args: argparse.Namespace) -> None:
    model = args.model or DEFAULT_MODELS[args.variant]
    deploy_config = Path(args.deploy_config or DEFAULT_CONFIGS[args.variant])
    manifest = read_manifest(args.aero_manifest)
    sample = load_video(args.video, args.video_fps, args.max_duration)
    intervals = iter_intervals(sample, args.interval)
    if args.max_intervals is not None:
        intervals = intervals[: args.max_intervals]
        manifest = manifest[: args.max_intervals]
    if len(intervals) != len(manifest):
        raise ValueError(f"Video has {len(intervals)} intervals but Aero manifest has {len(manifest)}")

    config = yaml.safe_load(deploy_config.read_text())
    max_model_len = args.max_model_len or 131072
    if args.variant == "qwen2.5":
        config["pipeline"] = "qwen2_5_omni_thinker_only"
    else:
        register_qwen3_thinker_only()
        config["pipeline"] = "qwen3_omni_moe"
    config["stages"] = config["stages"][:1]
    config["async_chunk"] = False
    device_groups = (args.stage_devices or ("0" if args.variant == "qwen2.5" else "0+1+2+3")).split(",")
    if len(device_groups) != len(config["stages"]):
        raise ValueError(f"Expected {len(config['stages'])} --stage-devices groups, got {len(device_groups)}")
    for stage, devices in zip(config["stages"], device_groups):
        physical_devices = devices.replace("+", ",")
        stage["devices"] = physical_devices
        stage["tensor_parallel_size"] = len(devices.split("+"))
        stage["max_model_len"] = max_model_len
        if stage["stage_id"] < 2:
            stage["enforce_eager"] = False
    config["enable_prefix_caching"] = True
    temporary_config = tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False)
    yaml.safe_dump(config, temporary_config)
    temporary_config.close()

    omni = AsyncOmni(
        model=model,
        deploy_config=temporary_config.name,
        output_modalities=["text"],
        limit_mm_per_prompt={"audio": len(intervals), "video": len(intervals)},
        gpu_memory_utilization=args.gpu_memory_utilization,
        log_stats=False,
        stage_init_timeout=args.stage_init_timeout,
        init_timeout=args.init_timeout,
    )
    prepared_inputs = []
    for interval in intervals:
        instruction = ""
        if args.instruction_every > 0 and interval.index * args.interval % args.instruction_every == 0:
            instruction = args.instruction
        raw_prompt = {
            "prompt": turn(args.variant, instruction, interval.index == 0),
            "multi_modal_data": {
                "video": interval.video,
                "audio": (interval.audio, 16000),
            },
            "multi_modal_uuids": {
                "video": [f"video-{interval.index}"],
                "audio": [f"audio-{interval.index}"],
            },
            "mm_processor_kwargs": {"use_audio_in_video": False},
            "modalities": ["text"],
        }
        parsed = parse_model_prompt(omni.model_config, raw_prompt)
        (engine_input,) = await omni.renderer.render_cmpl_async([parsed])
        prepared_inputs.append(engine_input)

    started_at = time.perf_counter()
    writer = ResultWriter(args.output, base_metadata(args.variant, model, args.video, args))
    completed = [asyncio.Event() for _ in intervals]
    input_finished_at = [0.0] * len(intervals)
    current_interval = 0

    async def streaming_inputs():
        for interval, aero, engine_input in zip(intervals, manifest, prepared_inputs):
            await wait_until(started_at, interval.end_s)
            target = aero["actual_tokens"]
            params = SamplingParams(
                temperature=0.0,
                top_p=1.0,
                top_k=-1,
                seed=args.seed,
                max_tokens=target,
                ignore_eos=True,
                detokenize=True,
                output_kind=RequestOutputKind.DELTA,
                skip_clone=True,
            )
            input_finished_at[interval.index] = time.perf_counter()
            yield StreamingInput(
                prompt=engine_input,
                sampling_params=params,
            )
            await completed[interval.index].wait()

    default_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        seed=args.seed,
        max_tokens=1,
        ignore_eos=True,
        output_kind=RequestOutputKind.DELTA,
        skip_clone=True,
    )
    request_id = f"qwen-realtime-benchmark-{uuid.uuid4()}"
    try:
        async for output in omni.generate(
            streaming_inputs(),
            request_id=request_id,
            sampling_params_list=[default_params],
            output_modalities=["text"],
        ):
            request_output = output.request_output
            if output.final_output_type != "text" or request_output is None or not request_output.outputs:
                continue
            completion = request_output.outputs[0]
            token_ids = list(completion.token_ids)
            if not token_ids or current_interval >= len(intervals):
                continue
            interval = intervals[current_interval]
            target = manifest[current_interval]["actual_tokens"]
            if completion.finish_reason is None:
                continue
            current_tokens = list(getattr(completion, "cumulative_token_ids", token_ids))[-target:]
            finished_at = time.perf_counter()
            writer.write(
                {
                    "interval_index": interval.index,
                    "input_start_s": interval.start_s,
                    "input_end_s": interval.end_s,
                    "input_finished_at_s": input_finished_at[interval.index] - started_at,
                    "output_finished_at_s": finished_at - started_at,
                    "target_tokens": target,
                    "actual_tokens": len(current_tokens),
                    "latency_s": finished_at - (started_at + interval.end_s),
                    "status": "ok" if len(current_tokens) == target else "error",
                    "error": None if len(current_tokens) == target else f"expected {target} tokens, got {len(current_tokens)}",
                }
            )
            if len(current_tokens) != target:
                raise RuntimeError(f"Interval {interval.index}: expected {target} tokens, got {len(current_tokens)}")
            completed[current_interval].set()
            current_interval += 1
            if current_interval == len(intervals):
                await omni.abort(request_id)
                break
        if current_interval != len(intervals):
            raise RuntimeError(f"Expected {len(intervals)} intervals, completed {current_interval}")
    except Exception as exc:
        if len(writer.records) < len(intervals):
            writer.write({"interval_index": len(writer.records), "status": "error", "error": str(exc)})
        raise
    finally:
        writer.close()
        await omni.abort(request_id)


if __name__ == "__main__":
    parsed = parse_args()
    if parsed.interval <= 0 or parsed.video_fps <= 0:
        raise ValueError("--interval and --video-fps must be positive")
    asyncio.run(run(parsed))
