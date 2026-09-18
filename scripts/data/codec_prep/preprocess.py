# coding=utf-8
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import torch

from .audio import build_clip_audio
from .codec_adapter import SparseVideo

SCHEMA_VERSION = 1


def _tensor_bytes(tensors: Dict[str, torch.Tensor]) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())


@dataclass
class VideoAsset:
    video_key: str
    video_path: str
    sparse: SparseVideo
    audio_waveform: torch.Tensor
    fps: float
    codec_fingerprint: str
    audio_sampling_rate: int
    extra: Dict[str, Any] = field(default_factory=dict)

    def tensors(self) -> Dict[str, torch.Tensor]:
        return {
            "patches": self.sparse.patches.contiguous(),
            "patch_positions": self.sparse.patch_positions.to(torch.int32).contiguous(),
            "frame_pts": torch.tensor(self.sparse.frame_pts, dtype=torch.float32),
            "frame_patch_counts": torch.tensor(self.sparse.frame_patch_counts, dtype=torch.int64),
            "frame_grid_hw": torch.tensor(self.sparse.frame_grid_hw, dtype=torch.int32),
            "frame_gop_ids": torch.tensor(self.sparse.frame_gop_ids, dtype=torch.int64),
            "audio_waveform": self.audio_waveform.to(torch.float32).contiguous(),
        }


@dataclass
class SizeShardWriter:
    out_dir: str
    worker_id: int
    max_shard_bytes: int = 10 * 1024**3
    shard_namespace: str = ""
    _tensors: Dict[str, torch.Tensor] = field(default_factory=dict)
    _index_rows: List[Dict[str, Any]] = field(default_factory=list)
    _cur_bytes: int = 0
    _seq: int = 0

    def __post_init__(self) -> None:
        os.makedirs(os.path.join(self.out_dir, "shards"), exist_ok=True)

    def _name_prefix(self) -> str:
        return f"{self.shard_namespace}-" if self.shard_namespace else ""

    def _shard_rel(self) -> str:
        return f"shards/shard-{self._name_prefix()}w{self.worker_id:02d}-{self._seq:05d}.safetensors"

    def _index_path(self) -> str:
        return os.path.join(self.out_dir, f"index-{self._name_prefix()}w{self.worker_id:02d}.jsonl")

    def add(self, asset: VideoAsset) -> None:
        tensors = {f"{asset.video_key}.{key}": value for key, value in asset.tensors().items()}
        nbytes = _tensor_bytes(tensors)
        if self._tensors and self._cur_bytes + nbytes > self.max_shard_bytes:
            self.flush()
        self._tensors.update(tensors)
        self._cur_bytes += nbytes
        self._index_rows.append(
            {
                "video_key": asset.video_key,
                "video_path": asset.video_path,
                "tensor_shard": self._shard_rel(),
                "tensor_prefix": asset.video_key,
                "num_patches": int(asset.sparse.num_patches),
                "num_frames": int(asset.sparse.num_frames),
                "fps": float(asset.fps),
                "audio_sampling_rate": int(asset.audio_sampling_rate),
                "codec_fingerprint": asset.codec_fingerprint,
                "nbytes": int(nbytes),
                **asset.extra,
            }
        )

    def flush(self) -> None:
        if not self._tensors:
            return
        from safetensors.torch import load_file, save_file

        shard_rel = self._shard_rel()
        final_path = os.path.join(self.out_dir, shard_rel)
        tmp_path = final_path + ".tmp"
        save_file(self._tensors, tmp_path)
        load_file(tmp_path)
        os.replace(tmp_path, final_path)
        rows = [row for row in self._index_rows if row["tensor_shard"] == shard_rel]
        with open(self._index_path(), "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._index_rows = [row for row in self._index_rows if row["tensor_shard"] != shard_rel]
        self._tensors = {}
        self._cur_bytes = 0
        self._seq += 1

    def finalize(self) -> None:
        self.flush()


def build_assets_index(out_dir: str, rows: List[Dict[str, Any]], metadata: Dict[str, Any]) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    index_path = os.path.join(out_dir, "assets_index.parquet")
    tmp_index_path = index_path + ".tmp"
    metadata_path = os.path.join(out_dir, "assets_metadata.json")
    tmp_metadata_path = metadata_path + ".tmp"
    pq.write_table(pa.Table.from_pylist(rows), tmp_index_path)
    with open(tmp_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    os.replace(tmp_index_path, index_path)
    os.replace(tmp_metadata_path, metadata_path)
    return index_path


def extract_full_waveform(video_path: str, target_sr: int) -> torch.Tensor:
    waveform = build_clip_audio(
        video_path=video_path,
        target_sr=int(target_sr),
        clip_start=0.0,
        clip_end=None,
        user_audio_entries=None,
        data_folder=None,
    )
    return torch.from_numpy(np.asarray(waveform, dtype=np.float32))
