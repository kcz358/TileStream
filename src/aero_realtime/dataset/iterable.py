# coding=utf-8
"""Iterable dataset over prepared codec artifacts.

Reads ``manifest.parquet`` and the referenced safetensors shards, validates the
preprocessing fingerprint, and calls the codec processor.  It never imports
``codec_video_prep`` and never decodes videos or extracts audio.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator, List, Optional

import torch

from lmms_engine.datasets.iterable.base_iterable_dataset import BaseIterableDataset
from lmms_engine.mapping_func import register_dataset


def _load_manifest(manifest_path: str) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq

    table = pq.read_table(manifest_path)
    return table.to_pylist()


@register_dataset("aero_realtime_codec_iterable")
class AeroRealtimeCodecIterableDataset(BaseIterableDataset):
    """Yields processed codec samples from prepared shards."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.data_root = getattr(config, "dataset_path", None)
        if self.data_root is None:
            raise ValueError("aero_realtime_codec_iterable requires dataset_path (artifact root)")
        self.manifest_path = os.path.join(self.data_root, "manifest.parquet")
        self.metadata_path = os.path.join(self.data_root, "metadata.json")
        self._load_state: Dict[str, Any] = {}

    def _build_from_config(self) -> None:
        if not os.path.exists(self.manifest_path):
            raise FileNotFoundError(f"missing manifest: {self.manifest_path}")
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.rows = _load_manifest(self.manifest_path)
        self.fingerprint = self.metadata.get("codec_fingerprint")

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        from safetensors.torch import load_file

        shard_cache: Dict[str, Dict[str, torch.Tensor]] = {}
        for row in self.rows:
            shard_rel = row["tensor_shard"]
            if shard_rel not in shard_cache:
                shard_path = os.path.join(self.data_root, shard_rel)
                shard_cache = {shard_rel: load_file(shard_path)}
            shard = shard_cache[shard_rel]
            prefix = row["tensor_prefix"]
            patches = shard[f"{prefix}.patches"]
            positions = shard[f"{prefix}.patch_positions"]
            audio_features = shard[f"{prefix}.audio_features"]
            audio_mask = shard[f"{prefix}.audio_attention_mask"]
            yield self.processor.process_prepared(
                messages_json=row["messages_json"],
                realtime=bool(row["realtime"]),
                sparse_patches=patches,
                sparse_positions=positions,
                frame_pts=row["frame_pts"],
                frame_patch_counts=row["frame_patch_counts"],
                frame_grid_hw=row["frame_grid_hw"],
                frame_gop_ids=row["frame_gop_ids"],
                audio_features=audio_features,
                audio_attention_mask=audio_mask,
            )

    def get_collator(self):
        from .collator import AeroRealtimeCodecCollator

        return AeroRealtimeCodecCollator(self.processor)
