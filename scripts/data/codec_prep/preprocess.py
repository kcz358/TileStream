# coding=utf-8
"""Phase B of codec debug preprocessing: artifacts -> manifest + shards.

Phase A (run in the ``codec-video-prep`` environment) turns each unique video
into a raw artifact directory: ``canvas_*.jpg``, ``src_patch_position.npy``,
``frame_ids.npy`` and ``meta.json``.  This module (run in the training
environment, which has ``transformers`` and the Aero audio feature extractor)
turns those raw artifacts into training-ready shards:

  manifest.parquet      one row per sample (annotations + timing metadata)
  metadata.json         schema version, codec config, identities, fingerprint
  failures.jsonl        one JSON object per failed sample
  shards/shard-*.safetensors   per-sample patch / position / audio tensors

Visual tensors may be shared by many samples that reference the same video and
codec config; audio features are sample specific because ``user_audio`` may
differ (they do not in the LLaVA debug subset, but the code does not assume it).

Only the offline preprocessing runs this; training reads the shards and never
imports ``codec_video_prep``.
"""

from __future__ import annotations

import hashlib
import json
import os
import traceback
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .audio import build_clip_audio, extract_audio_features
from .codec_adapter import PreparedCodecSample, SparseVideo, restore_sparse_frames

SCHEMA_VERSION = 1

# Codec configuration fields that participate in the video cache fingerprint.
FINGERPRINT_FIELDS = (
    "frame_sampling_mode",
    "sample_fps",
    "grouping_mode",
    "group_size",
    "images_per_group",
    "patch_size",
    "block_size",
    "max_pixels",
    "max_dim",
    "canvas_format",
)


@dataclass
class CodecConfig:
    """Subset of codec options fixed for the debug run."""

    frame_sampling_mode: str = "fps"
    sample_fps: float = 30.0
    grouping_mode: str = "fixed"
    group_size: int = 32
    images_per_group: int = 2
    patch_size: int = 16
    block_size: int = 2
    max_pixels: int = 360448
    max_dim: int = 672
    canvas_format: str = "jpg"
    avoid_keyframes: bool = False

    def fingerprint(self) -> str:
        payload = {k: getattr(self, k) for k in FINGERPRINT_FIELDS}
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RawArtifacts:
    """Where one video's Phase-A output lives."""

    video_key: str
    video_path: str  # absolute path to the source video
    artifact_dir: str  # directory holding canvases + npy + meta.json
    fingerprint: str


def load_canvases(artifact_dir: str, meta: Dict[str, Any]) -> np.ndarray:
    """Decode canvas images into ``uint8 [K, 3, H, W]``, in file order."""
    from PIL import Image

    files = meta.get("canvas_files")
    if not files:
        files = sorted(
            f for f in os.listdir(artifact_dir)
            if f.startswith("canvas_") and f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
    paths = [f if os.path.isabs(f) else os.path.join(artifact_dir, f) for f in files]
    arrs = [np.asarray(Image.open(p).convert("RGB")).transpose(2, 0, 1) for p in paths]
    if not arrs:
        raise ValueError(f"no canvases found in {artifact_dir}")
    return np.stack(arrs, axis=0).astype(np.uint8)


def frame_pts_from_ids(
    frame_ids: Sequence[int],
    fps: float,
    clip_start_frame: Optional[int] = None,
) -> List[float]:
    """Per-frame time in seconds, normalized to the first sampled frame.

    Uses the Aero/Qwen convention ``source_frame_index / source_video_fps`` with
    the video's own fps -- never a sample ordinal divided by the config fps.
    """
    ids = [int(x) for x in frame_ids]
    if not ids:
        return []
    if fps is None or float(fps) <= 0:
        fps = 24.0
    base = int(clip_start_frame) if clip_start_frame is not None else min(ids)
    return [(i - base) / float(fps) for i in ids]


def build_sparse_video_from_artifacts(artifact: RawArtifacts, codec: CodecConfig) -> Tuple[SparseVideo, Dict[str, Any]]:
    """Load Phase-A artifacts for one video and restore sparse frames."""
    artifact_dir = artifact.artifact_dir
    meta_path = os.path.join(artifact_dir, "meta.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    src_positions = np.load(os.path.join(artifact_dir, "src_patch_position.npy"))
    frame_ids = np.load(os.path.join(artifact_dir, "frame_ids.npy"))
    canvases = load_canvases(artifact_dir, meta)

    hb, wb = int(meta["hb_wb"][0]), int(meta["hb_wb"][1])
    fps = float(meta.get("fps") or 0.0)
    pts = frame_pts_from_ids(frame_ids.tolist(), fps)
    grid_hw = [(hb, wb)] * len(frame_ids)
    gop_ids = [0] * len(frame_ids)

    sparse = restore_sparse_frames(
        canvases=canvases,
        src_positions=src_positions,
        frame_ids=frame_ids.tolist(),
        frame_pts=pts,
        grid_hw=grid_hw,
        gop_ids=gop_ids,
        images_per_group=int(codec.images_per_group),
        patch_size=int(codec.patch_size),
        block_size=int(codec.block_size),
    )
    return sparse, meta


def estimate_length(sparse: SparseVideo, audio_enc_len: int) -> int:
    """Rough upper bound of the model sequence length for this sample.

    Video placeholder count equals the number of selected 2x2 blocks (one token
    per block after the merger); audio tokens are a small fraction of the mel
    frames plus realtime text.  The exact number is produced by the processor in
    Task 3; this is a packing pre-filter estimate only.
    """
    num_video_tokens = int(sparse.num_patches // (4 if sparse.num_patches else 1))
    if sparse.num_patches and sparse.num_patches % 4:
        num_video_tokens = int(sparse.num_patches // 4) + 1
    num_audio_tokens = int(audio_enc_len)
    # markers, per-frame timestamp tokens, and a margin
    overhead = 64 + 8 * sparse.num_frames
    return int(num_video_tokens + num_audio_tokens + overhead)


def make_sample(
    *,
    sample_id: str,
    messages_json: str,
    realtime: bool,
    clip_start_sec: float,
    clip_end_sec: float,
    category: str,
    video_key: str,
    sparse: SparseVideo,
    audio_features: torch.Tensor,
    audio_attention_mask: torch.Tensor,
) -> PreparedCodecSample:
    return PreparedCodecSample(
        sample_id=sample_id,
        messages_json=messages_json,
        realtime=realtime,
        clip_start_sec=float(clip_start_sec),
        clip_end_sec=float(clip_end_sec),
        sparse=sparse,
        audio_features=audio_features,
        audio_attention_mask=audio_attention_mask,
        estimated_length=estimate_length(sparse, int(audio_attention_mask.shape[-1])),
        category=category,
        video_key=video_key,
    )


def compute_audio_for_sample(
    *,
    video_path: str,
    clip_start_sec: float,
    clip_end_sec: Optional[float],
    user_audio_entries: Optional[List[Dict[str, Any]]],
    data_folder: Optional[str],
    audio_feature_extractor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract/mix one clip's audio and cache its mel features."""
    target_sr = int(getattr(audio_feature_extractor, "sampling_rate", 16000))
    waveform = build_clip_audio(
        video_path=video_path,
        target_sr=target_sr,
        clip_start=clip_start_sec,
        clip_end=clip_end_sec,
        user_audio_entries=user_audio_entries,
        data_folder=data_folder,
    )
    features, mask = extract_audio_features(audio_feature_extractor, [waveform])
    return features[0], mask[0]


# ---------------------------------------------------------------------------
# Shard writing
# ---------------------------------------------------------------------------


@dataclass
class ShardWriter:
    """Writes samples into safetensors shards with atomic rename."""

    out_dir: str
    shard_size: int = 256
    fingerprint: str = ""
    _rows: List[Dict[str, Any]] = field(default_factory=list)
    _tensors: Dict[str, torch.Tensor] = field(default_factory=dict)
    _seen_prefixes: set = field(default_factory=set)
    _shard_index: int = 0
    _samples_in_shard: int = 0

    def __post_init__(self) -> None:
        os.makedirs(os.path.join(self.out_dir, "shards"), exist_ok=True)

    def add(self, sample: PreparedCodecSample) -> None:
        prefix = f"sample_{sample.sample_id}"
        if prefix in self._seen_prefixes:
            raise ValueError(f"duplicate tensor prefix {prefix}")
        self._seen_prefixes.add(prefix)
        # Clone so tensors reused across samples of one video never share storage;
        # safetensors refuses to serialize aliased tensors.
        fields = {
            "patches": sample.sparse.patches.contiguous().clone(),
            "patch_positions": sample.sparse.patch_positions.to(torch.int32).contiguous().clone(),
            "audio_features": sample.audio_features.contiguous().clone(),
            "audio_attention_mask": sample.audio_attention_mask.to(torch.int64).contiguous().clone(),
        }
        for field_name, tensor in fields.items():
            self._tensors[f"{prefix}.{field_name}"] = tensor
        self._rows.append(
            {
                "sample_id": sample.sample_id,
                "messages_json": sample.messages_json,
                "realtime": bool(sample.realtime),
                "category": sample.category,
                "clip_start_sec": float(sample.clip_start_sec),
                "clip_end_sec": float(sample.clip_end_sec),
                "video_key": sample.video_key,
                "frame_pts": list(map(float, sample.sparse.frame_pts)),
                "frame_patch_counts": list(map(int, sample.sparse.frame_patch_counts)),
                "frame_grid_hw": [list(map(int, g)) for g in sample.sparse.frame_grid_hw],
                "frame_gop_ids": list(map(int, sample.sparse.frame_gop_ids)),
                "tensor_shard": self._shard_name(),
                "tensor_prefix": prefix,
                "estimated_length": int(sample.estimated_length),
            }
        )
        self._samples_in_shard += 1
        if self._samples_in_shard >= self.shard_size:
            self.flush()

    def _shard_name(self) -> str:
        return f"shards/shard-{self._shard_index:05d}.safetensors"

    def flush(self) -> None:
        if not self._tensors:
            return
        from safetensors.torch import save_file

        rel = self._shard_name()
        final_path = os.path.join(self.out_dir, rel)
        tmp_path = final_path + ".tmp"
        save_file(self._tensors, tmp_path)
        # Reopen to validate before the atomic rename.
        from safetensors.torch import load_file

        load_file(tmp_path)
        os.replace(tmp_path, final_path)
        self._shard_index += 1
        self._tensors = {}
        self._seen_prefixes = set()
        self._samples_in_shard = 0

    def write_manifest(self, out_dir: str, metadata: Dict[str, Any]) -> str:
        import pyarrow as pa
        import pyarrow.parquet as pq

        self.flush()
        table = pa.Table.from_pylist(self._rows)
        manifest_path = os.path.join(out_dir, "manifest.parquet")
        pq.write_table(table, manifest_path)
        with open(os.path.join(out_dir, "metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        return manifest_path


def write_failures(path: str, failures: Iterable[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in failures:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def build_metadata(
    codec: CodecConfig,
    *,
    processor_name: str,
    tokenizer_name: str,
    audio_sampling_rate: int,
    num_samples: int,
    num_videos: int,
    categories: Dict[str, int],
) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "codec_config": codec.to_dict(),
        "codec_fingerprint": codec.fingerprint(),
        "processor_name": processor_name,
        "tokenizer_name": tokenizer_name,
        "audio_sampling_rate": int(audio_sampling_rate),
        "num_samples": int(num_samples),
        "num_videos": int(num_videos),
        "categories": dict(categories),
    }


# ---------------------------------------------------------------------------
# Phase B orchestration
# ---------------------------------------------------------------------------


def _video_artifact_dir(artifacts_root: str, abs_video_path: str) -> str:
    return os.path.join(artifacts_root, hashlib.sha1(abs_video_path.encode("utf-8")).hexdigest()[:16])


def run_phase_b(
    *,
    cfg: Dict[str, Any],
    selection,
    artifacts_root: str,
    output_root: str,
) -> int:
    """Restore sparse frames, cache audio, and write manifest + shards.

    Visual tensors are restored once per unique video (and codec fingerprint) and
    reused by every sample referencing that video; audio features are computed
    per sample.
    """
    from transformers import AutoFeatureExtractor

    codec = CodecConfig(
        frame_sampling_mode=cfg["codec"].get("frame_sampling_mode", "fps"),
        sample_fps=float(cfg["codec"].get("sample_fps", 30.0)),
        grouping_mode=cfg["codec"].get("grouping_mode", "fixed"),
        group_size=int(cfg["codec"].get("group_size", 32)),
        images_per_group=int(cfg["codec"].get("images_per_group", 2)),
        patch_size=int(cfg["codec"].get("patch_size", 16)),
        block_size=int(cfg["codec"].get("block_size", 2)),
        max_pixels=int(cfg["codec"].get("max_pixels", 360448)),
        max_dim=int(cfg["codec"].get("max_dim", 672)),
        canvas_format=cfg["codec"].get("canvas_format", "jpg"),
        avoid_keyframes=bool(cfg["codec"].get("avoid_keyframes", False)),
    )

    processor_name = cfg.get("processor_name")
    if not processor_name or not os.path.isdir(processor_name):
        raise FileNotFoundError(
            f"processor_name must point at a saved Aero processor; got {processor_name!r}"
        )
    feature_extractor = AutoFeatureExtractor.from_pretrained(processor_name)
    audio_sr = int(getattr(feature_extractor, "sampling_rate", 16000))

    os.makedirs(output_root, exist_ok=True)
    writer = ShardWriter(
        out_dir=output_root,
        shard_size=int(cfg.get("shard_size", 64)),
        fingerprint=codec.fingerprint(),
    )

    # Group samples by their source video so each video is restored once, its
    # samples emitted, and the tensors released -- keeping peak memory to one
    # video at a time instead of the whole corpus.
    from collections import defaultdict

    samples_by_video: Dict[str, List[Any]] = defaultdict(list)
    for sample in selection.samples:
        samples_by_video[os.path.join(sample.data_folder, sample.video_rel_path)].append(sample)

    failures: List[Dict[str, Any]] = []
    categories: Dict[str, int] = {}
    num_videos = 0
    num_emitted = 0
    ordered_videos = [v["video_path"] for v in selection.unique_videos]

    for vi, abs_path in enumerate(ordered_videos):
        samples_for_video = samples_by_video.get(abs_path, [])
        artifact_dir = _video_artifact_dir(artifacts_root, abs_path)
        meta_path = os.path.join(artifact_dir, "meta.json")
        if not os.path.exists(meta_path):
            failures.append(
                {
                    "video_path": abs_path,
                    "stage": "phase_a_missing",
                    "message": f"no artifacts under {artifact_dir}",
                }
            )
            continue
        try:
            artifact = RawArtifacts(
                video_key=hashlib.sha1(abs_path.encode("utf-8")).hexdigest()[:16],
                video_path=abs_path,
                artifact_dir=artifact_dir,
                fingerprint=codec.fingerprint(),
            )
            sparse, _meta = build_sparse_video_from_artifacts(artifact, codec)
        except Exception as e:  # noqa: BLE001
            failures.append(
                {
                    "video_path": abs_path,
                    "stage": "restore",
                    "exception": type(e).__name__,
                    "message": str(e),
                    "traceback": traceback.format_exc(),
                }
            )
            continue
        num_videos += 1
        video_key = hashlib.sha1(abs_path.encode("utf-8")).hexdigest()[:16]

        for sample in samples_for_video:
            try:
                feats, mask = compute_audio_for_sample(
                    video_path=abs_path,
                    clip_start_sec=sample.clip_start_sec,
                    clip_end_sec=sample.clip_end_sec,
                    user_audio_entries=sample.user_audio,
                    data_folder=sample.data_folder,
                    audio_feature_extractor=feature_extractor,
                )
                prepared = make_sample(
                    sample_id=sample.sample_id,
                    messages_json=sample.messages_json,
                    realtime=sample.realtime,
                    clip_start_sec=sample.clip_start_sec,
                    clip_end_sec=float(sample.clip_end_sec or 0.0),
                    category=sample.category,
                    video_key=video_key,
                    sparse=sparse,
                    audio_features=feats,
                    audio_attention_mask=mask,
                )
                writer.add(prepared)
                categories[sample.category] = categories.get(sample.category, 0) + 1
                num_emitted += 1
            except Exception as e:  # noqa: BLE001
                failures.append(
                    {
                        "sample_id": sample.sample_id,
                        "video_path": abs_path,
                        "stage": "assemble",
                        "exception": type(e).__name__,
                        "message": str(e),
                        "traceback": traceback.format_exc(),
                    }
                )
        del sparse
        if (vi + 1) % 100 == 0:
            write_failures(os.path.join(output_root, "failures.jsonl"), failures)
            print(
                f"[phase B] videos {vi + 1}/{len(ordered_videos)} samples={num_emitted} "
                f"failures={len(failures)}"
            )

    metadata = build_metadata(
        codec,
        processor_name=str(processor_name),
        tokenizer_name=str(processor_name),
        audio_sampling_rate=audio_sr,
        num_samples=len(writer._rows),
        num_videos=num_videos,
        categories=categories,
    )
    # Write failures before flushing shards so a manifest/shard error never
    # hides the per-sample diagnosis.
    write_failures(os.path.join(output_root, "failures.jsonl"), failures)
    manifest_path = writer.write_manifest(output_root, metadata)

    print(f"[phase B] manifest: {manifest_path}")
    print(f"[phase B] samples={len(writer._rows)} failures={len(failures)} categories={categories}")
    return 0


def _resolve_data_folder_root(cfg: Dict[str, Any]) -> str:
    root = cfg.get("data_folder_root")
    if root:
        return os.path.abspath(os.path.expanduser(os.path.expandvars(root)))
    return ""
