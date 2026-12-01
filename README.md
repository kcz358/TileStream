<h1 align="center">TileStream</h1>

<h3 align="center">A Codec-Guided Omni Model for Offline and Streaming Video Understanding</h3>

<p align="center">
  <a href="https://kcz358.github.io/TileStream/"><img src="https://img.shields.io/badge/Project-Website-087f72" alt="Project Website"></a>
  <a href="https://github.com/kcz358/TileStream"><img src="https://img.shields.io/badge/Code-GitHub-181717?logo=github" alt="Code"></a>
  <a href="https://huggingface.co/kcz358/TileStream-9B"><img src="https://img.shields.io/badge/Model-TileStream--9B-e9b949" alt="Model"></a>
  <a href="https://huggingface.co/datasets/kcz358/TileStream-Data"><img src="https://img.shields.io/badge/Dataset-TileStream--Data-2870a8" alt="Dataset"></a>
  <a href="https://huggingface.co/spaces/kcz358/TileStream-Demo"><img src="https://img.shields.io/badge/Demo-HF%20Space-c24d6d" alt="Demo"></a>
</p>

<p align="center">
  Kaichen Zhang<sup>1</sup>, Wei Liu<sup>2,*</sup>, Wei Huang<sup>1</sup>,
  Peixian Chen<sup>2</sup>, Weibo Gu<sup>2</sup>, Xing Sun<sup>2</sup>, Xiaojuan Qi<sup>1,&#9993;</sup><br>
  <sup>1</sup>The University of Hong Kong &nbsp; <sup>2</sup>Tencent Youtu Lab<br>
  <sup>*</sup>Project Lead &nbsp; <sup>&#9993;</sup>Corresponding Author
</p>

TileStream is a codec-guided omni model for offline video question answering
and incremental audio-visual interaction. It merges predictable RGB regions
before visual encoding, retaining full spatial coverage of every sampled frame.
Visual tiles, aligned audio, user text, and model outputs share a causal stream
of one-second windows, with one set of weights for both settings.

![TileStream at a glance](assets/readme/tilestream_overview.png)

## Highlights

- **Codec-guided RGB merging:** x265 bitcost allocates fine tiles to changing or
  detailed regions and coarse tiles to predictable regions. No region is dropped
  and no codec-specific vision encoder is introduced.
- **Unified offline and streaming inference:** one-second windows interleave
  video, 25 audio tokens, user text, and model output. Incremental streaming
  reuses the KV cache instead of re-encoding past windows.
- **Model-controlled responses:** ordinary next-token prediction selects silence
  or a text rate of 13, 25, or 50 tokens per second, without a separate event gate.
- **Single-stage post-training:** Qwen3.5-9B vision and language modules and a
  Qwen2-Audio encoder are trained end to end on approximately 10.2B tokens from
  20 sources and 2.16M samples.

## Model Architecture

![TileStream model architecture](assets/readme/tilestream_architecture.png)

Each merged RGB rectangle is resized to 32 x 32 pixels and passed through the
pretrained vision encoder to produce one visual token. GOP reference frames
keep their full grid; non-reference frames are merged according to codec bitcost.
Adaptive GOPs are used for offline tokenization, while closed one-second GOPs
support causal streaming.

```text
Window k: [codec RGB tiles] [audio x25] [user text] [silence or rate + response]
```

## Results

TileStream results use the 3,200-step checkpoint and the evaluation protocol
in the paper. TileStream accuracy evaluation uses at most 256 sampled frames
and adaptive GOPs, with no future frames for streaming questions. All baselines
are reproduced under the paper's protocol.

### Streaming Video Understanding

| Model | OVO-Bench | StreamingBench |
| --- | ---: | ---: |
| Qwen3-VL-8B | 56.84 | 48.94 |
| Qwen3-Omni-30B | 61.09 | 47.30 |
| InternVL3.5-8B | 56.14 | 51.41 |
| JoyAI-VL-Interaction | 60.57 | 49.65 |
| Mage-VL (256 full frames) | 55.49 | 47.09 |
| AURA | 61.70 | 56.81 |
| MiniCPM-o 4.5 | 57.20 | 49.60 |
| Realtime-Venus-Omni | 62.99 | 56.36 |
| LLaVA-OV-2 | 53.24 | 43.58 |
| Mage-VL (codec input) | 53.04 | 42.45 |
| Qwen3.5-9B | 62.62 | 48.23 |
| **TileStream** | **63.08** | **57.51** |

### Offline and Audio-Visual Understanding

| Model | Video-MME | Video-MME-v2 Acc. | DailyOmni | WorldSense |
| --- | ---: | ---: | ---: | ---: |
| JoyAI-VL-Interaction | 71.22 | 29.63 | 57.14 | 44.10 |
| Mage-VL | 69.67 | 28.69 | 54.89 | **45.24** |
| InternVL3.5-8B | 66.11 | 25.63 | 51.96 | 39.82 |
| Qwen3.5-9B | **73.15** | 31.81 | 60.40 | 43.41 |
| **TileStream** | 70.48 | **36.09** | **62.57** | 44.48 |

TileStream uses **2.5-3.5x fewer visual tokens** across the six benchmarks.
For a 256-frame prefix, median time to first token falls from **10.50 s to
3.51 s**. A fixed 262K-token context holds **3.1-4.6x more frames** at
8-24 FPS under the evaluated streaming configurations.

Latency comparisons exclude CPU codec preprocessing and use forced response
lengths to measure throughput. Comparisons with Qwen3.5-9B measure the complete
system, including different audio and post-training data, not tokenization
alone. TileStream trails the base model on OVO forward active responding and
Video-MME; it does not provide unbounded context or memory eviction.

## Setup

Use Linux with CUDA, Python 3.12, `uv`, FFmpeg, and separate training and
evaluation environments. Both environments require the `codec-video-prep`
native wheel used by the Dockerfiles. Supply that wheel separately and set
`CODEC_WHEEL` to its local path; it is not installed by the `train` or `eval`
extras.

```bash
git clone https://github.com/kcz358/TileStream.git
cd TileStream
export CODEC_WHEEL=/path/to/codec_video_prep-0.2.9-cp312-cp312-linux_x86_64.whl
export HF_HOME=/path/to/storage/huggingface
```

### Training Setup

Create the training environment and install the training and data preparation
dependencies. The PyTorch/CUDA versions below match `docker/Dockerfile.train`.

```bash
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --torch-backend cu128
uv pip install -e ".[train]" -r scripts/data/requirements.txt
uv pip install flash-attn==2.8.3.post1 causal-conv1d==1.7.0 --no-build-isolation
uv pip install "$CODEC_WHEEL"
export LD_PRELOAD="$VIRTUAL_ENV/lib/python3.12/site-packages/codec_video_prep/libs/libx265.so.199${LD_PRELOAD:+:$LD_PRELOAD}"
```

Accept the FineVideo dataset terms on Hugging Face and authenticate before
preparing data:

```bash
hf auth login
python scripts/data/download.py --parquet-repo kcz358/TileStream-Data --skip-unavailable
python scripts/data/download.py --verify-only --skip-unavailable
```

This downloads the 20 prepared parquet files into `data/parquet/`, extracts
available source videos into `data/media/`, and converts TGIF GIFs to MP4 with
their frame timing preserved. Rerun the download command to resume.

| Training source | Parquet | Original-video availability |
| --- | --- | --- |
| Koala-36M | `streamo_qa_koala.parquet` | No public Hugging Face data currently available |
| JumpScore training split | `jump_score_2580.parquet` | No public Hugging Face data currently available |

`--skip-unavailable` skips only these sources' media, not their parquet files.
The reference training YAML keeps all 20 sources. Before training, supply the
missing videos yourself or omit these two entries in your own experiment YAML;
the latter uses an 18-parquet subset, not the full training mixture. The public
JumpScore evaluation set is not a replacement for its training videos.

Initialize the model and processor from local Qwen3.5-9B and
Qwen2-Audio-7B-Instruct checkpoints:

```bash
python scripts/models/prepare_tilestream.py \
  --vision_model /path/to/Qwen3.5-9B \
  --backbone_family qwen3_5 \
  --qwen2_audio_model /path/to/Qwen2-Audio-7B-Instruct \
  --output_dir pretrained_models/tilestream-qwen3.5-9b-init
```

Training performs codec preprocessing on the fly; it does not require the
evaluation codec cache below. See [scripts/train/README.md](scripts/train/README.md)
for path overrides and launch options.

### Evaluation Setup

In a separate shell, clone the vLLM fork beside this repository and run the
installer, which reuses precompiled CUDA kernels. Set `CODEC_WHEEL` and `HF_HOME`
as above in this shell as well.

```bash
git clone --branch tilestream-v0.1.0 https://github.com/kcz358/vllm.git ../vllm
bash scripts/install/install_eval.sh
source .venv-eval/bin/activate
uv pip install hydra-core av librosa soundfile qwen-vl-utils "$CODEC_WHEEL"
export TILESTREAM_MODEL=/path/to/tilestream-checkpoint
export CODEC_CACHE=/path/to/storage/tilestream-codec-cache
```

Use a TileStream checkpoint with `model_type=tilestream`. Benchmark annotations
and original media are resolved by each task's LMMs-Eval downloader under
`HF_HOME`; the training-data downloader above is not needed for evaluation.

Prepare the OVO-Bench codec cache before inference. Export one resolved
configuration with merge mode and a 256-frame cap, then reuse it for both cache
preparation and evaluation:

```bash
mkdir -p .cache
python -m tilestream.eval --cfg job --resolve \
  task=ovobench \
  eval_config.backend.model="$TILESTREAM_MODEL" \
  eval_config.backend.codec.mode=merge \
  eval_config.backend.codec.max_frames=256 \
  eval_config.backend.codec_cache_root="$CODEC_CACHE" \
  > .cache/ovobench-eval.yaml

python scripts/eval/prepare_codec_cache.py "$CODEC_CACHE" \
  --codec-config .cache/ovobench-eval.yaml \
  --tasks ovo_realtime,ovo_backward,ovo_forward \
  --num-workers 8

python -m tilestream.eval \
  --config-path "$PWD/.cache" --config-name ovobench-eval
```

Cache preparation resolves/downloads benchmark media, enumerates the exact
video intervals and audio requests, and writes preprocessed `.safetensors`.
It does not load model weights or run inference. Repeating the command skips
existing cache entries. Keep `HF_HOME`, media paths, and codec settings unchanged
between preparation and evaluation. Cache misses fall back to on-the-fly
preprocessing. See [scripts/eval/README.md](scripts/eval/README.md) for all six
benchmarks, interval-cache behavior, and multi-GPU commands.

## Docker Images

The training and inference Dockerfiles pin the TileStream stack to
`tilestream-v0.1.0` in this repository, the vLLM fork, and codec-video-prep.
The existing `codec_video_prep-0.2.9` wheel is reused unchanged.

```bash
docker build --network host -f docker/Dockerfile.inference -t tilestream:inference .
docker build --network host -f docker/Dockerfile.train -t tilestream:train .
```

## Online Demo

The online demo keeps one resumable inference request per session, accepts
one-second audio and video windows, and lets the model choose silence or a
text rate each second.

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
bash scripts/train/launch.sh tilestream scripts/train/tilestream_qwen3_5_9b.yaml
```

The YAML includes all 20 parquet sources from the Qwen3.5-9B training run.
Paths are relative to the repository root: `data/parquet/`, `data/media/`,
`pretrained_models/`, and `outputs/`. See [scripts/train/README.md](scripts/train/README.md)
for data layout and initialization. The launcher only starts training;
complete [Training Setup](#training-setup) before launching. Without the two
unavailable video sources, pass your edited 18-parquet experiment YAML instead.

## Evaluation

Evaluation uses the main branch of
[LMMs-Eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) and the TileStream vLLM
fork. Complete [Evaluation Setup](#evaluation-setup), including codec cache
preparation, then run the packaged Hydra entry point. The resolved YAML from
setup keeps inference aligned with the cache:

```bash
python -m tilestream.eval \
  --config-path "$PWD/.cache" --config-name ovobench-eval
```

Run one process per GPU for data-parallel evaluation:

```bash
torchrun --nproc_per_node=8 -m tilestream.eval \
  --config-path "$PWD/.cache" --config-name ovobench-eval
```

For another benchmark, export its resolved config and prepare its tasks first,
as described in the evaluation guide. To run StreamingBench without a prepared
cache, the same merge and frame-budget settings can be passed directly:

```bash
python -m tilestream.eval \
  eval_config.backend.model="$TILESTREAM_MODEL" \
  task=streamingbench \
  eval_config.backend.codec.mode=merge \
  eval_config.backend.codec.frame_sampling_mode=fps \
  eval_config.backend.codec.max_frames=256
```

The six paper benchmarks use `ovobench`, `streamingbench`, `videomme`,
`videomme_v2`, `dailyomni`, and `worldsense`. Other packaged groups include
`streamarena`, `proactive_video_qa`, `omnimmi`, and `fpsbench`.
See [scripts/eval/README.md](scripts/eval/README.md) for cache preparation,
data-parallel launchers, and baseline backends.

## Citation

```bibtex
@misc{zhang2026tilestream,
  title={TileStream: A Codec-Guided Omni Model for Offline and Streaming Video Understanding},
  author={Kaichen Zhang and Wei Liu and Wei Huang and Peixian Chen and Weibo Gu and Xing Sun and Xiaojuan Qi},
  year={2026},
  note={Preprint}
}
```
