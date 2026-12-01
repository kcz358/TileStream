# Training

TileStream reuses LMMs-Engine training with on-the-fly codec video and audio
preprocessing. `tilestream_qwen3_5_9b.yaml` contains the 20-source training
mixture and parameters from the Qwen3.5-9B merge run, with portable paths.

## Setup

Run the [Training Setup](../../README.md#training-setup) commands from the
repository root to create `.venv`, install `.[train]`, FlashAttention,
causal-conv1d, the data dependencies, and the `codec-video-prep` native wheel.
Activate `.venv` for all preparation and training commands; keep `.venv-eval`
separate. FFmpeg must be available on `PATH`.

The preparation order is: download parquet and source videos, check the local
files, initialize the model and processor, then launch training. The configuration
uses `codec_backend: on_the_fly`, so training does not consume the evaluation
codec cache.

## Launch

After completing data preparation and initialization below, run:

```bash
bash scripts/train/launch.sh tilestream scripts/train/tilestream_qwen3_5_9b.yaml
```

The command above requires all 20 parquet sources and their media. If using only
publicly downloadable media, omit the two unavailable entries listed below in
your own experiment YAML and pass that YAML to the launcher instead.

Set `NGPUS` to choose the number of local GPUs; otherwise all detected GPUs are
used. The configuration uses sequence parallelism of 2, so the total number of
processes must be divisible by 2.

## Data and Paths

- `data/parquet/`: the 20 parquet files listed in the YAML, retaining their filenames.
- `data/media/<source>/`: media for each source, retaining the paths stored in its parquet.
- `pretrained_models/tilestream-qwen3.5-9b-init/`: the initialized model and processor.
- `outputs/tilestream_qwen3_5_9b_merge_256frames/`: training outputs.

All paths are relative to the working directory. Edit `path` and `data_folder`
in the YAML to use another local layout; model and processor paths must match.
For example, `video/youtube/example.mp4` in `joyai_livecc.parquet` resolves to
`data/media/Livecc_sft/video/youtube/example.mp4`.

Download the prepared parquet and original videos from Hugging Face:

```bash
pip install -r scripts/data/requirements.txt
hf auth login
python scripts/data/download.py --parquet-repo kcz358/TileStream-Data --skip-unavailable
python scripts/data/download.py --verify-only --skip-unavailable
```

| Source | Parquet | Original-video availability |
| --- | --- | --- |
| Koala-36M | `streamo_qa_koala.parquet` | No public Hugging Face data currently available |
| JumpScore training split | `jump_score_2580.parquet` | No public Hugging Face data currently available |

`--skip-unavailable` downloads their parquet but skips their media, reporting
that the full training mixture is not ready. It does not edit the training YAML.
The reference YAML retains both sources; provide those videos separately or
omit their entries in your own experiment YAML before training. Omitting them
gives an 18-parquet subset, not a reproduction of the complete training mixture.
The public JumpScore evaluation set must not be substituted for training data.

The downloader uses the paths in the training YAML, extracts the referenced
videos, and converts TGIF GIFs to MP4 while preserving frame timing. Rerun the
same command to resume. Use `--sources TGIF` to select a source,
`--parquet-only` to download only parquet, or `--verify-only` without
`--skip-unavailable` to check the full mixture, including privately supplied
media. Use `--root /path/to/storage` for an external data
location; run training from that root or update the YAML paths accordingly.

Source repositories are configured in `scripts/data/sources.yaml`.
`--media-repo SOURCE=owner/dataset` supplies a repository containing videos in
the parquet-relative layout if a source becomes available. FineVideo requires
accepting its dataset terms on Hugging Face and logging in with `hf auth login`
before downloading.

The YAML retains the recorded BF16, 256-frame cap, 110,000-token packing,
learning rate, optimizer, and 10,000-step limit. Its `save_strategy: 'no'` also
matches the saved configuration; use `trainer_args.save_strategy=steps` to
enable the configured 50-step checkpoint interval.

## Logs

Logs are grouped under `logs/<trainer_args.run_name>_<YYYYMMDD_HHMMSS>/`,
including command-line overrides of `trainer_args.run_name`. Each node writes
to `world_size_<total_ranks>/node_rank_<node_index>/`, with `launcher.log` and
torchrun's per-rank `stdout.log`/`stderr.log` files. Only global rank 0 is shown
in the console. For multi-node runs, set the same `RUN_TIMESTAMP` on every node
to group their logs under the same run directory.

## Initialization

```bash
python scripts/models/prepare_tilestream.py \
  --vision_model /path/to/Qwen3.5-9B \
  --backbone_family qwen3_5 \
  --qwen2_audio_model /path/to/Qwen2-Audio-7B-Instruct \
  --output_dir pretrained_models/tilestream-qwen3.5-9b-init
```

For a separate experiment configuration:

```bash
bash scripts/train/launch.sh tilestream /path/to/experiment.yaml \
  trainer_args.max_steps=100
```
