# Training

The configs reproduce the two-stage 4B run:

- `stage1.yaml`: 4,000 steps on the broad realtime/video mixture.
- `stage2.yaml`: 2,000 steps on the focused realtime and Ego4D mixture.

They require the main branch of LMMs-Engine and an existing training
environment. Set `AERO_WORKSPACE` to a directory with this layout:

```text
$AERO_WORKSPACE/
├── data/
│   ├── LLaVA-Video-178K/
│   ├── Livecc_sft/
│   ├── EgoIT-99K/
│   └── qaego4d/
├── pretrained_models/
│   └── aero_realtime_qwen3_vl_4b_q2a_q3o_init/
└── output/
```

Launch one stage at a time:

```bash
export AERO_WORKSPACE=/path/to/aero-workspace
bash scripts/train/launch.sh stage1

# Merge the final Stage 1 FSDP checkpoint, then:
export AERO_STAGE1_MODEL=/path/to/merged-stage1
bash scripts/train/launch.sh stage2
```

Set `NGPUS` to override the default of 8.

Logs are grouped under `logs/<trainer_args.run_name>_<YYYYMMDD_HHMMSS>/`,
including command-line overrides of `trainer_args.run_name`. Each node writes
to `world_size_<total_ranks>/node_rank_<node_index>/`, with `launcher.log` and
torchrun's per-rank `stdout.log`/`stderr.log` files. Only global rank 0 is shown
in the console. For multi-node runs, set the same `RUN_TIMESTAMP` on every node
to group their logs under the same run directory.

## Aero Realtime Codec (debug)

The codec pipeline replaces dense video frames with codec-selected sparse
patches restored to their original frame and spatial coordinates.

### 1. Preprocess codec assets

The codec wheel returns arrays in memory. The script restores sparse patches,
extracts audio, and writes safetensors directly without image or NPY files:

```bash
bash scripts/data/codec_prep/run_codec_prep.sh \
  VIDEO_LIST DATA_FOLDER PROCESSOR_NAME 32 2 10
```

The output contains `assets_index.parquet`, `assets_metadata.json`, per-task
failure logs, worker indexes, and `shards/*.safetensors`.

### 2. Prepare the initialized 8B checkpoint

```bash
.venv/bin/python scripts/models/prepare_aero_realtime_codec.py \
  --vision_model /sn-post/kckczhang/checkpoints/Qwen3-VL-8B-Instruct \
  --qwen2_audio_model /sn-post/kckczhang/checkpoints/Qwen2-Audio-7B-Instruct \
  --qwen3_omni_model /sn-post/kckczhang/checkpoints/Qwen3-Omni-30B-A3B-Instruct \
  --output_dir /sn-post/kckczhang/checkpoints/aero-realtime-codec-8B-init
```

### 3. Run the 10-step debug training

```bash
bash scripts/train/launch.sh codec
```

To use an experiment config outside `scripts/train`, pass its path before any
Hydra overrides:

```bash
bash scripts/train/launch.sh codec temp/configs/experiment.yaml \
  trainer_args.max_steps=100
```

Eight GPUs, balanced packing, bf16, gradient checkpointing, 10 steps, no
checkpoint saving, no reporting, Liger and RMPad enabled.
