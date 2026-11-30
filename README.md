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
  Kaichen Zhang, Wei Liu, Wei Huang, Peixian Chen, Weibo Gu, Xing Sun, Qiang Lin, Xiaojuan Qi<br>
  The University of Hong Kong &amp; Tencent Youtu Lab
</p>

> Release pending. The project website, GitHub repository, Hugging Face model,
> dataset, and demo links above are placeholders under `kcz358`.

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

The following results use the 3,200-step checkpoint and the evaluation protocol
in the paper. Accuracy evaluation uses at most 256 sampled frames and adaptive
GOPs, with no future frames for streaming questions.

| Model | OVO-Bench | StreamingBench | Video-MME | Video-MME-v2 Acc. | DailyOmni | WorldSense |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B | 62.62 | 48.23 | **73.15** | 31.81 | 60.40 | 43.41 |
| TileStream | **63.08** | **57.51** | 70.48 | **36.09** | **62.57** | **44.48** |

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

Inference requires a CUDA environment, the TileStream vLLM fork, and
`codec-video-prep`. The evaluation and training environments are separate.
The model release is pending; set `TILESTREAM_MODEL` to an existing local
TileStream checkpoint with `model_type=tilestream` until it is uploaded.

```bash
git clone https://github.com/kcz358/TileStream.git
cd TileStream
export TILESTREAM_MODEL=/path/to/tilestream-checkpoint
```

For a local evaluation environment, clone the vLLM fork beside this repository
and use the existing installer, which reuses precompiled CUDA kernels:

```bash
git clone --branch tilestream-v0.1.0 https://github.com/kcz358/vllm.git ../vllm
bash scripts/install/install_eval.sh
source .venv-eval/bin/activate
```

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

For codec-guided merging with a 256-frame cap, add these overrides. The
preprocessor uses adaptive GOPs for merge mode:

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

## Project Website

The static project website lives on the `gh-pages` branch. It includes codec
visualizations, streaming videos with synchronized transcripts, training-data
examples, and the paper's results. The branch contains a root `index.html`,
local assets, and `.nojekyll`; no frontend build is required.

After uploading both branches to `kcz358/TileStream`, configure GitHub Pages
to deploy from the `gh-pages` branch and the `/(root)` folder. The planned URL
is <https://kcz358.github.io/TileStream/>.

## Citation

Publication metadata will be updated when the paper is released.

```bibtex
@misc{zhang2026tilestream,
  title={TileStream: A Codec-Guided Omni Model for Offline and Streaming Video Understanding},
  author={Kaichen Zhang and Wei Liu and Wei Huang and Peixian Chen and Weibo Gu and Xing Sun and Qiang Lin and Xiaojuan Qi},
  year={2026},
  note={Preprint; release pending}
}
```
