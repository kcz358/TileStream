from __future__ import annotations

import argparse
import math
from importlib.resources import files
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline TileStream video demo")
    parser.add_argument(
        "--model", required=True, help="TileStream checkpoint or HF model ID"
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "assets" / "demo.mp4",
    )
    parser.add_argument("--question", default="Describe what is happening.")
    parser.add_argument("--ask-second", type=int, default=0)
    parser.add_argument("--max-duration", type=float, default=None)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--max-model-len", type=int, default=262144)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"video does not exist: {args.video}")
    if args.ask_second < 0:
        parser.error("--ask-second must be nonnegative")
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be finite and positive")
    if args.max_duration is not None and (
        not math.isfinite(args.max_duration) or args.max_duration <= 0
    ):
        parser.error("--max-duration must be finite and positive")
    return args


def main() -> None:
    args = parse_args()

    from omegaconf import OmegaConf

    from tilestream.eval.models import StreamSample, TileStreamModel

    config_path = files("tilestream.configs").joinpath("backend/tilestream_vllm.yaml")
    with config_path.open() as handle:
        config = OmegaConf.to_container(OmegaConf.load(handle), resolve=True)
    for key in (
        "model",
        "max_model_len",
        "tensor_parallel_size",
        "gpu_memory_utilization",
        "enforce_eager",
        "temperature",
        "top_p",
        "top_k",
    ):
        config[key] = getattr(args, key)
    config["codec"]["sample_fps"] = args.fps
    model = TileStreamModel(**config)
    try:
        video = str(args.video)
        duration = model.video_duration(video)
        if args.max_duration is not None:
            duration = min(duration, args.max_duration)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("video duration must be finite and positive")

        def print_window(second: int, texts: dict[int, str]) -> bool:
            print(f"[{second:04d}s] {texts[second]}", flush=True)
            return False

        sample = StreamSample(
            codec=model.preprocess(video, max_duration=args.max_duration),
            audio=model.load_audio(video),
            text_at=lambda second, texts: (
                args.question if second == args.ask_second else ""
            ),
            total_windows=max(math.ceil(duration), args.ask_second + 1),
            start_second=args.ask_second,
            done_at=print_window,
        )
        model.generate([sample])
    finally:
        model.close()


if __name__ == "__main__":
    main()
