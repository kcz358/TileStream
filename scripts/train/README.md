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
