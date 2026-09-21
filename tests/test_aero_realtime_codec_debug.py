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
    with open(os.path.join(ARTIFACT_ROOT, "assets_metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta.get("schema_version") == 1
    assert meta.get("codec_fingerprint")
    assert meta.get("num_assets")


def test_assets_index_resolves_every_manifest_row():
    """Every manifest row must resolve to a real video-level asset."""
    _require_artifacts()
    import pyarrow.parquet as pq

    assets = {
        r["video_path"]: r
        for r in pq.read_table(os.path.join(ARTIFACT_ROOT, "assets_index.parquet")).to_pylist()
    }
    rows = pq.read_table(os.path.join(ARTIFACT_ROOT, "manifest.parquet")).to_pylist()
    assert rows
    for r in rows:
        assert r["video_path"] in assets, f"no asset for {r['video_path']}"
        assert r["tensor_shard"] == assets[r["video_path"]]["tensor_shard"]
        assert r["tensor_prefix"] == assets[r["video_path"]]["tensor_prefix"]


def test_debug_yaml_wires_codec_types():
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(str(DEBUG_YAML))
    assert cfg.trainer_type == "aero_realtime_codec_fsdp2_trainer"
    assert cfg.dataset_config.dataset_type == "aero_realtime_codec_iterable"
    assert cfg.dataset_config.processor_config.processor_type == "aero_realtime_codec"
    assert cfg.model_config.model_type == "aero_realtime_codec"
    assert int(cfg.trainer_args.max_steps) == 10
    assert bool(cfg.trainer_args.do_train) is True
    patch_type = cfg.model_config.monkey_patch_kwargs.patch_type
    assert "vit_frame_parallel" in list(patch_type)


def test_codec_monkey_patches_are_registered():
    from aero_realtime import integration
    from lmms_engine.models.monkey_patch import MONKEY_PATCHER

    integration.register_all()
    assert "liger" in MONKEY_PATCHER["aero_realtime_codec"]
    assert "rmpad" in MONKEY_PATCHER["aero_realtime_codec"]
    assert "vit_frame_parallel" in MONKEY_PATCHER["aero_realtime_codec"]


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


def test_on_the_fly_row_parsing_and_codec_schedule():
    from aero_realtime.dataset.aero_realtime_codec.iterable import (
        _codec_args,
        _is_realtime,
        _messages,
        _SparseVideo,
        _slice_sparse_video,
        _video_request,
    )

    messages = [
        {
            "role": "user",
            "time": 1.0,
            "content": [
                {
                    "type": "video_url",
                    "video_url": {"url": "videos/example.mp4", "video_start": 2.0, "video_end": 7.0},
                }
            ],
        }
    ]
    decoded, encoded = _messages({"messages": json.dumps(messages)})
    assert decoded == messages
    assert json.loads(encoded) == messages
    assert _video_request(decoded, duration=10.0) == ("videos/example.mp4", 2.0, 7.0)
    assert _is_realtime(decoded)

    codec = {
        "sample_fps": 30,
        "sample_fps_by_duration": [
            {"max_duration_sec": 120, "sample_fps": 30},
            {"max_duration_sec": 540, "sample_fps": 8},
            {"sample_fps": 1},
        ],
    }
    assert _codec_args(codec, duration=60)["sample_fps"] == 30
    assert _codec_args(codec, duration=300)["sample_fps"] == 8
    assert _codec_args(codec, duration=1000)["sample_fps"] == 1

    sparse = _SparseVideo(
        patches=torch.zeros(12, 3, 16, 16, dtype=torch.uint8),
        patch_positions=torch.tensor(
            [[0, 0, 0]] * 4 + [[1, 0, 0]] * 4 + [[2, 0, 0]] * 4,
            dtype=torch.int32,
        ),
        frame_pts=[0.0, 3.0, 6.0],
        frame_patch_counts=[4, 4, 4],
        frame_grid_hw=[(2, 2)] * 3,
        frame_gop_ids=[0, 0, 0],
        frame_ids=[0, 90, 180],
    )
    sliced = _slice_sparse_video(sparse, clip_start=2.0, clip_end=6.0)
    assert sliced.frame_pts == [1.0]
    assert sliced.frame_patch_counts == [4]
    assert sliced.frame_ids == [90]
    assert sliced.patches.shape[0] == 4


def test_on_the_fly_skips_failed_rows(monkeypatch):
    from aero_realtime.dataset.aero_realtime_codec.iterable import AeroRealtimeCodecIterableDataset

    dataset = AeroRealtimeCodecIterableDataset.__new__(AeroRealtimeCodecIterableDataset)
    dataset.config = type(
        "Config",
        (),
        {
            "shuffle": False,
            "data_seed": 42,
            "packing": False,
        },
    )()
    dataset.rows = [{"id": "bad"}, {"id": "good"}]
    dataset.data_folders = ["", ""]
    dataset.codec_backend = "on_the_fly"

    def process(row, data_folder):
        if row["id"] == "bad":
            raise RuntimeError("missing bitcost")
        return {"id": row["id"]}

    monkeypatch.setattr(dataset, "_process_on_the_fly", process)
    assert list(dataset) == [{"id": "good"}]


def test_iterable_dataset_restores_engine_state(monkeypatch):
    from aero_realtime.dataset.aero_realtime_codec.iterable import AeroRealtimeCodecIterableDataset

    config = type(
        "Config",
        (),
        {
            "shuffle": False,
            "data_seed": 42,
            "packing": False,
        },
    )()

    def build_dataset():
        dataset = AeroRealtimeCodecIterableDataset.__new__(AeroRealtimeCodecIterableDataset)
        dataset.config = config
        dataset.rows = [{"id": str(index)} for index in range(4)]
        dataset.data_folders = [""] * len(dataset.rows)
        dataset.codec_backend = "on_the_fly"
        dataset.cur_idx = 0
        dataset._resuming = False
        monkeypatch.setattr(dataset, "_process_on_the_fly", lambda row, _: row)
        return dataset

    dataset = build_dataset()
    iterator = iter(dataset)
    assert next(iterator) == {"id": "0"}
    assert next(iterator) == {"id": "1"}

    resumed = build_dataset()
    resumed.load_state_dict(dataset.state_dict())

    assert list(resumed) == [{"id": "2"}, {"id": "3"}]


def test_one_training_step_on_prepared_batch():
    """Build one real batch from the debug assets and run a training step."""
    _require_artifacts()
    if not os.path.isdir(CHECKPOINT_DIR):
        pytest.skip(f"initialized checkpoint missing at {CHECKPOINT_DIR}")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for the training-step smoke test")

    from aero_realtime import integration

    integration.register_all()

    from lmms_engine.datasets.processor import ProcessorConfig
    from aero_realtime.dataset.aero_realtime_codec.collator import AeroRealtimeCodecCollator
    from aero_realtime.dataset.aero_realtime_codec.iterable import AeroRealtimeCodecIterableDataset
    from aero_realtime.dataset.aero_realtime_codec.processor import AeroRealtimeCodecDataProcessor
    from transformers import AutoModelForCausalLM

    dataset = AeroRealtimeCodecIterableDataset.__new__(AeroRealtimeCodecIterableDataset)

    class _Cfg:
        dataset_path = ARTIFACT_ROOT
        processor_config = None

    dataset.config = _Cfg()
    dataset.processor_config = None
    dataset.data_root = ARTIFACT_ROOT
    dataset.manifest_path = os.path.join(ARTIFACT_ROOT, "manifest.parquet")
    dataset.assets_metadata_path = os.path.join(ARTIFACT_ROOT, "assets_metadata.json")
    dataset._load_state = {}
    dataset.processor = AeroRealtimeCodecDataProcessor(
        ProcessorConfig(
            processor_name=CHECKPOINT_DIR,
            processor_type="aero_realtime_codec",
            extra_kwargs={"codec_patch_size": 16, "codec_block_size": 2},
        )
    )
    dataset.processor.build()
    dataset._build_from_config()

    import pyarrow.parquet as pq

    assets = {
        row["video_path"]: row
        for row in pq.read_table(os.path.join(ARTIFACT_ROOT, "assets_index.parquet")).to_pylist()
    }
    dataset.rows = [min(dataset.rows, key=lambda row: assets[row["video_path"]]["num_patches"])]

    sample = next(iter(dataset))
    batch = AeroRealtimeCodecCollator(dataset.processor)([sample])

    model = AutoModelForCausalLM.from_pretrained(
        CHECKPOINT_DIR, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.train()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    from lmms_engine.models.monkey_patch import MONKEY_PATCHER

    MONKEY_PATCHER.apply_monkey_patch_to_instance(model, ["liger", "rmpad"])
    from lmms_engine.models.qwen3_vl.qwen3_vl_ops import patch_embed_forward

    assert model.vision_tower.patch_embed.forward.__func__ is patch_embed_forward
    torch.backends.cuda.matmul.allow_tf32 = True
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
    assert out.logits is None
    out.loss.backward()
    has_grad = any(
        p.grad is not None and p.grad.abs().sum().item() > 0
        for p in model.vision_tower.parameters()
    )
    assert has_grad, "no gradient reached the sparse vision tower"
