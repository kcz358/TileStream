# coding=utf-8
"""Codec debug training smoke test.

Second and final test file for the codec feature.  Verifies the prepared
artifacts, the initialized checkpoint, the debug YAML, and one real training
step.  Skips (rather than fails) when the external artifacts or checkpoint are
absent, because those live outside git.

    AERO_CODEC_WORKSPACE=/sn-post/kckczhang \
      .venv/bin/pytest tests/test_aero_realtime_codec_debug.py -v
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

WORKSPACE = os.environ.get("AERO_CODEC_WORKSPACE", "/sn-post/kckczhang")
ARTIFACT_ROOT = os.path.join(WORKSPACE, "data", "aero_realtime_codec_debug")
CHECKPOINT_DIR = os.path.join(WORKSPACE, "checkpoints", "aero-realtime-codec-8B-init")
DEBUG_YAML = REPO_ROOT / "scripts" / "train" / "codec_debug.yaml"


def _require_artifacts():
    if not os.path.exists(os.path.join(ARTIFACT_ROOT, "manifest.parquet")):
        pytest.skip(f"prepared manifest missing at {ARTIFACT_ROOT}")


def test_manifest_present_with_required_categories():
    _require_artifacts()
    import pyarrow.parquet as pq

    table = pq.read_table(os.path.join(ARTIFACT_ROOT, "manifest.parquet"))
    rows = table.to_pylist()
    assert rows, "manifest is empty"
    categories = {r["category"] for r in rows}
    assert "realtime" in categories, f"missing realtime category: {categories}"
    assert "ordinary_qa" in categories, f"missing ordinary QA category: {categories}"


def test_every_referenced_shard_opens():
    _require_artifacts()
    import pyarrow.parquet as pq
    from safetensors import safe_open

    table = pq.read_table(os.path.join(ARTIFACT_ROOT, "manifest.parquet"))
    shards = sorted({r["tensor_shard"] for r in table.to_pylist()})
    for shard in shards:
        path = os.path.join(ARTIFACT_ROOT, shard)
        assert os.path.exists(path), f"missing shard {path}"
        with safe_open(path, framework="pt", device="cpu") as f:
            assert len(f.keys()) > 0


def test_metadata_fingerprint_and_schema():
    _require_artifacts()
    with open(os.path.join(ARTIFACT_ROOT, "metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta.get("schema_version") == 1
    assert meta.get("codec_fingerprint")
    assert meta.get("categories")


def test_debug_yaml_wires_codec_types():
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(str(DEBUG_YAML))
    assert cfg.dataset_config.dataset_type == "aero_realtime_codec_iterable"
    assert cfg.dataset_config.processor_config.processor_type == "aero_realtime_codec"
    assert cfg.model_config.model_type == "aero_realtime_codec"
    assert int(cfg.trainer_args.max_steps) == 10
    assert bool(cfg.trainer_args.do_train) is True
    # vit_frame_parallel must not be enabled for sparse codec video.
    patch_type = cfg.model_config.monkey_patch_kwargs.patch_type
    assert "vit_frame_parallel" not in list(patch_type)


def test_dataset_does_not_import_codec_video_prep():
    """Loading the dataset path must not pull in the codec wheel."""
    _require_artifacts()
    assert "codec_video_prep" not in sys.modules
    from aero_realtime import integration

    integration.register_all()
    import importlib

    mod = importlib.import_module("aero_realtime.dataset.aero_realtime_codec.iterable")
    assert mod is not None
    assert "codec_video_prep" not in sys.modules, "dataset import pulled in codec_video_prep"


def test_one_training_step_on_prepared_batch():
    """Build one real batch from the debug artifacts and run a training step."""
    _require_artifacts()
    if not os.path.isdir(CHECKPOINT_DIR):
        pytest.skip(f"initialized checkpoint missing at {CHECKPOINT_DIR}")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for the training-step smoke test")

    from aero_realtime import integration

    integration.register_all()

    import pyarrow.parquet as pq
    from safetensors.torch import load_file
    from lmms_engine.datasets.processor import ProcessorConfig
    from aero_realtime.dataset.aero_realtime_codec.processor import AeroRealtimeCodecDataProcessor
    from aero_realtime.dataset.aero_realtime_codec.collator import AeroRealtimeCodecCollator
    from transformers import AutoModelForCausalLM

    table = pq.read_table(os.path.join(ARTIFACT_ROOT, "manifest.parquet"))
    row = table.to_pylist()[0]
    shard = load_file(os.path.join(ARTIFACT_ROOT, row["tensor_shard"]))
    p = row["tensor_prefix"]

    proc = AeroRealtimeCodecDataProcessor(
        ProcessorConfig(
            processor_name=CHECKPOINT_DIR,
            processor_type="aero_realtime_codec",
            extra_kwargs={"codec_patch_size": 16, "codec_block_size": 2},
        )
    )
    proc.build()
    sample = proc.process_prepared(
        messages_json=row["messages_json"],
        realtime=bool(row["realtime"]),
        sparse_patches=shard[f"{p}.patches"],
        sparse_positions=shard[f"{p}.patch_positions"],
        frame_pts=row["frame_pts"],
        frame_patch_counts=row["frame_patch_counts"],
        frame_grid_hw=row["frame_grid_hw"],
        frame_gop_ids=row["frame_gop_ids"],
        audio_features=shard[f"{p}.audio_features"],
        audio_attention_mask=shard[f"{p}.audio_attention_mask"],
    )
    batch = AeroRealtimeCodecCollator(proc)([sample])

    model = AutoModelForCausalLM.from_pretrained(
        CHECKPOINT_DIR, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.train()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    # bf16 keeps activations small; enable TF32 for the matmuls.
    torch.backends.cuda.matmul.allow_tf32 = True
    # The audio feature extractor emits float32; real training runs under bf16
    # autocast.  Cast the mel input to the model dtype for this direct call.
    batch["input_features"] = batch["input_features"].to(torch.bfloat16)
    out = model(
        input_ids=batch["input_ids"].cuda(),
        text_stream_ids=batch["text_stream_ids"].cuda(),
        attention_mask=batch["attention_mask"].cuda(),
        position_ids=batch["position_ids"].cuda(),
        pixel_values_videos=batch["pixel_values_videos"].cuda(),
        video_patch_positions=batch["video_patch_positions"].cuda(),
        video_frame_patch_counts=batch["video_frame_patch_counts"].cuda(),
        video_source_grid_hw=batch["video_source_grid_hw"].cuda(),
        input_features=batch["input_features"].cuda(),
        audio_attention_mask=batch["audio_attention_mask"].cuda(),
        labels=batch["labels"].cuda(),
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    out.loss.backward()
    has_grad = any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in model.vision_tower.parameters()
    )
    assert has_grad, "no gradient reached the sparse vision tower"
