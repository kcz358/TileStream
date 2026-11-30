<h1 align="center">TileStream</h1>

<p align="center">
  <a href="https://kcz358.github.io/aero-realtime/"><img src="https://img.shields.io/badge/%E2%96%B6%20Project-Website-00a99d" alt="Project Website"></a>
  <a href="https://huggingface.co/spaces/kcz358/aero-realtime-demo"><img src="https://img.shields.io/badge/%F0%9F%9A%80%20Demo-HF%20Space-9d4edd" alt="Demo"></a>
  <a href="https://huggingface.co/kcz358/aero-realtime-4B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-aero--realtime--4B-yellow" alt="Model"></a>
  <a href="https://huggingface.co/datasets/kcz358/aero-realtime-data"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-aero--realtime--data-blue" alt="Dataset"></a>
  <a href="https://github.com/kcz358/aero-realtime"><img src="https://img.shields.io/badge/%3C%2F%3E%20Code-GitHub-181717?logo=github" alt="Code"></a>
</p>

TileStream is a proactive streaming audio-video language model with codec-aware
sparse visual inputs and one aligned autoregressive stream.

## Realtime Interaction

![Comparison of realtime multimodal architectures](assets/readme/realtime_compare.png)

Turn-based models separate input prefill from output decoding. Micro-turn
systems shorten that boundary but repeatedly restart interaction. TileStream
instead advances audio, video, silence, and lexical output on one causal clock.

## Model Architecture

![TileStream model architecture](assets/readme/model_architecture.png)

Each one-second window contains codec video patches, optional audio, user text,
and a silence or text-rate decision. The model generates up to 13, 25, or 50
content tokens for that second while retaining the same inference request.

## Docker Images

The training and inference Dockerfiles pin the TileStream stack to
`tilestream-v0.1.0` in this repository, the vLLM fork, and codec-video-prep.
The existing `codec_video_prep-0.2.9` wheel is reused unchanged.

```bash
docker build --network host -f docker/Dockerfile.inference -t tilestream:inference .
docker build --network host -f docker/Dockerfile.train -t tilestream:train .
```

## Online Demo

The proactive streaming-caption demo uses the TileStream vLLM fork directly. It
keeps one resumable inference request per session, accepts one-second audio
and video windows, and lets the model choose silence or a text rate each
second. It does not require `vllm-omni` or TTS.

```bash
CUDA_VISIBLE_DEVICES=0 .venv-eval/bin/python -m tilestream.online \
  --model "$TILESTREAM_MODEL" --video assets/demo.mp4 \
  --fps 8 --max-model-len 262144 --port 8090
```

Set `TILESTREAM_MODEL` to your `tilestream` checkpoint or model ID. Open
`http://127.0.0.1:8090`, select video or camera input, and choose the fixed FPS
before starting. Use `--parquet PATH --data-folder PATH` instead of `--video` to
select a caption dataset, or `--video PATH` for a standalone video. Input
stops before the expanded multimodal context would exceed the token limit.

See [examples/online/README.md](examples/online/README.md) for caption dataset
options, camera requirements, and the WebSocket protocol.

## Offline Demo

Run inference on a video file without starting a server:

```bash
CUDA_VISIBLE_DEVICES=0 .venv-eval/bin/python examples/offline/demo.py \
  --model "$TILESTREAM_MODEL" --video assets/demo.mp4 \
  --question "Describe what is happening." --fps 8
```

The demo reuses the evaluation stream model and prints each second's output.
See [examples/offline/README.md](examples/offline/README.md) for options.

## Training

Training uses the main branch of
[LMMs-Engine](https://github.com/EvolvingLMMs-Lab/lmms-engine).
The TileStream launcher is under `scripts/train/` and accepts an experiment YAML.

```bash
export TILESTREAM_WORKSPACE=/path/to/tilestream-workspace
bash scripts/train/launch.sh tilestream /path/to/experiment.yaml
```

The workspace must contain the dataset and initialization paths referenced by
the YAML files. The launcher only starts training; environment and data setup
remain external.

For FP8 training on H20, install the `fp8` extra alongside the training
environment (torchao 0.15.0 is paired with PyTorch 2.9.1):

```bash
pip install -e ".[fp8]"
```

`trainer_args.fp8_config` and `trainer_args.compile_config` are independent;
set either to `null` to disable it. Their `include` and `exclude` lists match
full module names with globs, with exclusions taking precedence. FP8 selects
Linear modules; compile selects whole modules and rejects overlapping parent
and child selections. FP8 all-gather requires the tensorwise recipe and does
not change `reduce_dtype`.

## Evaluation

Evaluation uses the main branch of
[LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) and the TileStream vLLM
fork. Install the `eval` extra (`pip install -e ".[eval]"`) and run the packaged
Hydra entry point; `task/` selects the benchmark and `eval_config.backend`
selects the vLLM engine settings.

Preparing a codec cache in advance is recommended to speed up inference.
Set `eval_config.backend.codec_cache_root` to your cache directory, using
the same codec settings for cache preparation and inference.

```bash
python -m tilestream.eval \
  eval_config.backend.model="$TILESTREAM_MODEL" \
  task=ovobench \
  eval_config.output.dir=$PWD/results/ovobench
```

Run one process per GPU for data-parallel evaluation:

```bash
torchrun --nproc_per_node=8 -m tilestream.eval \
  eval_config.backend.model="$TILESTREAM_MODEL" \
  task=ovobench \
  eval_config.output.dir=$PWD/results/ovobench
```

Available task groups are `ovobench`, `streamingbench`, `streamarena`,
`proactive_video_qa`, and `omnimmi`. Override any `eval_config` field on the
command line, e.g. `eval_config.backend.tensor_parallel_size=2` or
`eval_config.task.limit=100`.

The `scripts/eval/` shard runner is the legacy `vllm-omni` path and is kept for
reference only.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{zhang2026aerorealtimefullyaligned,
      title={Aero Realtime: Fully Aligned Input-Output Streams for Low-Latency Streaming Multimodal Generation}, 
      author={Kaichen Zhang and Wei Huang and Keming Wu and Bo Li and Xiaojuan Qi},
      year={2026},
      eprint={2608.08469},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2608.08469}
}
