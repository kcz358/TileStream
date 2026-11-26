# Training

TileStream reuses LMMs-Engine training with on-the-fly codec video and audio
preprocessing. Set `TILESTREAM_WORKSPACE` to the root containing the data and
initial checkpoint paths referenced by your experiment configuration.

```bash
export TILESTREAM_WORKSPACE=/path/to/tilestream-workspace
bash scripts/train/launch.sh tilestream /path/to/experiment.yaml
```

Set `NGPUS` to override the default of 8.

Logs are grouped under `logs/<trainer_args.run_name>_<YYYYMMDD_HHMMSS>/`,
including command-line overrides of `trainer_args.run_name`. Each node writes
to `world_size_<total_ranks>/node_rank_<node_index>/`, with `launcher.log` and
torchrun's per-rank `stdout.log`/`stderr.log` files. Only global rank 0 is shown
in the console. For multi-node runs, set the same `RUN_TIMESTAMP` on every node
to group their logs under the same run directory.

## Initialization

```bash
.venv/bin/python scripts/models/prepare_tilestream.py \
  --vision_model /path/to/Qwen3-VL-8B-Instruct \
  --backbone_family qwen3_vl \
  --qwen2_audio_model /path/to/Qwen2-Audio-7B-Instruct \
  --output_dir "$TILESTREAM_WORKSPACE/pretrained_models/tilestream-qwen3-vl-8B-init"
```

For a separate experiment configuration:

```bash
bash scripts/train/launch.sh tilestream /path/to/experiment.yaml \
  trainer_args.max_steps=100
```
