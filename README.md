<h1 align="center">Aero Realtime</h1>

<p align="center">
  <a href="https://kcz358.github.io/aero-realtime/"><img src="https://img.shields.io/badge/%E2%96%B6%20Project-Website-00a99d" alt="Project Website"></a>
  <a href="https://huggingface.co/spaces/kcz358/aero-realtime-demo"><img src="https://img.shields.io/badge/%F0%9F%9A%80%20Demo-HF%20Space-9d4edd" alt="Demo"></a>
  <a href="https://huggingface.co/kcz358/aero-realtime-4B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-aero--realtime--4B-yellow" alt="Model"></a>
  <a href="https://huggingface.co/datasets/kcz358/aero-realtime-data"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-aero--realtime--data-blue" alt="Dataset"></a>
  <a href="https://github.com/kcz358/aero-realtime"><img src="https://img.shields.io/badge/%3C%2F%3E%20Code-GitHub-181717?logo=github" alt="Code"></a>
</p>

Aero Realtime is a native proactive audio-video language model whose input and
output share one aligned autoregressive stream. The released 4B checkpoint is
available at [kcz358/aero-realtime-4B](https://huggingface.co/kcz358/aero-realtime-4B).

The sparse codec training architecture is documented in
[docs/codec-training-design.md](docs/codec-training-design.md).

## Realtime Interaction

![Comparison of realtime multimodal architectures](assets/readme/realtime_compare.png)

Turn-based models separate input prefill from output decoding. Micro-turn
systems shorten that boundary but repeatedly restart interaction. Aero Realtime
instead advances audio, video, silence, and lexical output on one causal clock.

## Model Architecture

![Aero Realtime model architecture](assets/readme/model_architecture.png)

Each approximately 80 ms audio slot is fused with the preceding output token.
The language-model head predicts either the next lexical token or the learned
silence token, jointly modeling when and what to generate.

## Docker Images

Public Docker images are available for inference/evaluation and training:

```bash
docker pull kcz358/aero-realtime:inference
docker pull kcz358/lmms-engine:aero-realtime
```

The inference image bundles the Aero vLLM fork with the precompiled vLLM wheel.
The training image contains the `aero-realtime` branch of LMMs-Engine under
`/scratch/lmms-engine`. Docker build definitions are available in
`docker/Dockerfile.inference` and `docker/Dockerfile.train`.

## Examples (legacy `vllm-omni`)

The scripts in this section run the original `vllm-omni` Aero path and are kept
for reference only. Current inference and evaluation run on the Aero vLLM fork
instead; see [Evaluation](#evaluation).

### Offline video demo

Run the bundled 60-second video through the realtime engine. The script feeds
80-ms audio chunks and 1-fps video frames in timestamp order and writes the
per-interval outputs to `results/offline_demo.jsonl`.

```bash
python examples/offline/demo.py \
  --model kcz358/aero-realtime-4B \
  --deploy-config /path/to/vllm-omni/vllm_omni/deploy/aero_realtime.yaml
```

Pass `--video /path/to/video.mp4` to use another video. Add
`--tensor-parallel-size N` when the model should span multiple GPUs.

### Online WebSocket demo

Start the online server in the first terminal. It keeps one Aero generation
session alive and accepts chunkwise audio/video input over WebSocket.

```bash
python examples/online/server.py \
  --model kcz358/aero-realtime-4B \
  --deploy-config /path/to/vllm-omni/vllm_omni/deploy/aero_realtime.yaml \
  --port 8090
```

In a second terminal, stream the bundled video at its original wall-clock rate:

```bash
python examples/online/client.py --video assets/demo.mp4
```

Use `--url ws://HOST:8090/v1/aero/realtime` when the server runs remotely.
For B200 inference, add `--mm-encoder-attn-backend TRITON_ATTN` to the server
command.

Interactive 4B outputs, including seekable video, chunked audio waveforms, and
per-slot silence/lexical predictions, are available on the
[project website](https://kcz358.github.io/aero-realtime/). You can also try the
model directly in this [HF Space demo](https://huggingface.co/spaces/kcz358/aero-realtime-demo).

#### Streaming text-to-speech (optional)

The online demo can forward each generated Aero text token to a streaming
Qwen3-TTS service so that audio is synthesized as the text arrives (partial
text -> partial audio).

This TTS package is **not** part of `aero-realtime` and must be installed in its
**own separate environment**. Do not add it to the Aero environment: it pins a
different `transformers`/`torch` stack (e.g. `transformers>=4.57.3`) that would
conflict with the Aero (vLLM) environment (`transformers==5.8.1`).

```bash
# Create and use a dedicated environment for the TTS service.
python -m venv .venv-tts && source .venv-tts/bin/activate

# Install the streaming Qwen3-TTS fork (adds partial text -> partial audio,
# i.e. create_text_token_stream()).
pip install "qwen-tts @ git+https://github.com/kcz358/Qwen3-TTS-streaming.git@main"
```

Start the server from that dedicated environment (in its own terminal):

```bash
python examples/online/tts_server.py \
  --model /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --device cuda:1 --port 8091 --emit-every-frames 1
```

Then run the Aero client from the Aero environment and point it at the TTS
server with `--tts-url ws://HOST:8091/v1/tts/stream`. See
`examples/online/README.md` for the protocol and the TTS lag/RTF benchmark.

## Training

Training uses the main branch of
[LMMs-Engine](https://github.com/EvolvingLMMs-Lab/lmms-engine).
The two-stage 4B configs and launcher are under `scripts/train/`.

```bash
export AERO_WORKSPACE=/path/to/aero-workspace
bash scripts/train/launch.sh stage1
export AERO_STAGE1_MODEL=/path/to/merged-stage1
bash scripts/train/launch.sh stage2
```

The workspace must contain the dataset and initialization paths referenced by
the YAML files. The launcher only starts training; environment and data setup
remain external.

For FP8 training on H20, install the `fp8` extra alongside the training
environment (torchao 0.15.0 is paired with PyTorch 2.9.1). The three-step
`scripts/train/stream_fp8.yaml` config uses real video/audio data, an unfrozen
language model, RMPad, FP8 MLPs with FP8 all-gather, and compiled MLPs:

```bash
pip install -e ".[fp8]"
bash scripts/train/launch.sh codec scripts/train/stream_fp8.yaml \
  trainer_args.output_dir=outputs/my_fp8_run
```

`trainer_args.fp8_config` and `trainer_args.compile_config` are independent;
set either to `null` to disable it. Their `include` and `exclude` lists match
full module names with globs, with exclusions taking precedence. FP8 selects
Linear modules; compile selects whole modules and rejects overlapping parent
and child selections. FP8 all-gather requires the tensorwise recipe and does
not change `reduce_dtype`. The config saves a final checkpoint; increasing
`trainer_args.max_steps` with the same output directory resumes training.
The example sets `model_config.monkey_patch_kwargs.swiglu=false` so Inductor
compiles native SwiGLU while retaining Liger's fused loss and normalization.

## Evaluation

Evaluation uses the main branch of
[LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) and the Aero vLLM
fork. Install the `eval` extra (`pip install -e ".[eval]"`) and run the packaged
Hydra entry point; `task/` selects the benchmark and `eval_config.backend`
selects the vLLM engine settings.

```bash
python -m aero_realtime.eval \
  eval_config.backend.model=kcz358/aero-realtime-4B \
  task=ovobench \
  eval_config.output.dir=$PWD/results/ovobench
```

Run one process per GPU for data-parallel evaluation:

```bash
torchrun --nproc_per_node=8 -m aero_realtime.eval \
  eval_config.backend.model=kcz358/aero-realtime-4B \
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
