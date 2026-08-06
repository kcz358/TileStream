# Evaluation

This runner launches independent dataset shards, pins each shard to its own GPU
group, and aggregates their sample JSONL files without rerunning inference.

The environment must provide `lmms-eval`, `vllm-omni`, and `accelerate`.
LMMs-Eval and LMMs-Engine Aero support are available on their respective main
branches.

```bash
export AERO_MODEL_PATH=kcz358/aero-realtime-4B
export AERO_OUTPUT_DIR=$PWD/results/ovobench
export AERO_LMMS_EVAL_DIR=/path/to/lmms-eval
export AERO_DEPLOY_CONFIG=/path/to/vllm-omni/vllm_omni/deploy/aero_realtime.yaml

bash scripts/eval/launch.sh
```

Defaults use 8 independent single-GPU shards, batch size 4, 256 frames, and run
OVOBench Realtime, Backward, then Forward. Override any `AERO_*` environment
variable for other hardware or tasks. For example, a 4-GPU TP model can use
`AERO_NUM_SHARDS=2 AERO_TP=4` on an 8-GPU node.
