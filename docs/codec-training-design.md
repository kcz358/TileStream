# Aero Realtime Codec Training Design

## Status

This document describes the current codec training implementation. The
in-memory codec API, on-the-fly dataset path, and direct safetensors writer have
been exercised with real video inputs. Sparse ViT frame parallelism and
codec-aware MFU accounting are experimental until validated by a multi-GPU
training run.

## Goals

- Preserve Aero Realtime text and audio behavior while replacing dense video
  frames with codec-selected sparse patches.
- Avoid JPEG, NPY, and per-video JSON intermediates.
- Support on-the-fly decoding and reusable safetensors assets through the same
  processor and model contract.
- Preserve original frame and spatial coordinates.
- Balance variable per-frame ViT work across ranks.
- Report MFU including sparse vision work.

## Non-goals

- GPU video decoding. Bitcost extraction still uses the patched CPU FFmpeg.
- Cross-frame vision attention.
- DeepStack vision feature injection.
- Backend-specific model behavior.

## End-to-end architecture

```text
Source parquet row
    |
    +-- messages, video URL, clip bounds, optional user_audio
    |
    v
AeroRealtimeCodecIterableDataset
    |
    +-- on_the_fly
    |      source video
    |        -> codec_video_prep.run_preinfer_memory
    |        -> canvas arrays, source positions, frame IDs
    |        -> sparse source-frame patches in memory
    |        -> decoded clip audio
    |
    +-- safetensors
           asset index and tensor shard
             -> sparse tensors and full-track audio
             -> clip audio slice
    |
    v
AeroRealtimeCodecDataProcessor
    -> text/audio/video interleaving
    -> explicit sparse MRoPE
    |
    v
AeroRealtimeCodecCollator
    -> packed text plus concatenated sparse frames
    |
    v
AeroRealtimeCodecForConditionalGeneration
    -> sparse Qwen3-VL vision tower
    -> Aero audio tower
    -> Aero/Qwen3-VL language model
```

Both dataset backends converge at `process_prepared()`. Backend-specific logic
must not leak into the processor, collator, or model.

## Codec wheel contract

The training environment calls:

```python
from codec_video_prep import run_preinfer_memory

result = run_preinfer_memory(video_path, **codec_options)
```

| Field | Shape or type | Meaning |
| --- | --- | --- |
| `canvases_rgb` | `uint8[K,H,W,3]` | Codec-selected patch canvases |
| `src_patch_positions` | `int[N,3]` | Source `(frame_id,h,w)` per canvas slot |
| `frame_ids` | `int[F]` | Sampled source-frame IDs |
| `summary` | dictionary | FPS, padded grid, timings, and metadata |

The memory API must not create output directories or write canvas images, NPY
arrays, or metadata JSON files.

## Sparse video contract

| Tensor | Shape | Description |
| --- | --- | --- |
| `patches` | `[N,3,16,16]` | Selected RGB source patches |
| `patch_positions` | `[N,3]` | Frame ordinal and original `(h,w)` |
| `frame_pts` | `[F]` | Frame timestamps relative to the clip |
| `frame_patch_counts` | `[F]` | Selected patches per frame |
| `frame_grid_hw` | `[F,2]` | Full padded source grid |
| `frame_gop_ids` | `[F]` | GOP identity when available |

With `codec_block_size=2`, selected patches must form complete 2x2 blocks. The
processor emits one video token per block. Each patch is duplicated along the
temporal axis before Qwen3-VL patch embedding, so the temporal patch size is two
without pairing different source frames.

## Position and attention semantics

- Absolute position embeddings are interpolated over the complete source grid
  and gathered at selected coordinates.
- Vision RoPE uses original source `(h,w)` coordinates.
- FlashAttention `cu_seqlens` contains one segment per source frame.
- Zero-patch frames remain timing boundaries but contribute no visual tokens.
- Codec video requires explicit three-axis position IDs; dense
  `video_grid_thw` position construction is not used.

## Audio semantics

The on-the-fly backend decodes the requested clip. The safetensors backend
stores the whole waveform and slices it during training. Both paths use the
Aero processor sampling rate and feature extractor.

Rows with `user_audio` mix it into the base video track. In the current Stage 1
mixture, every row in these sources has user audio:

- `egoit_realtime_single_52487_samples.parquet`
- `egoit_realtime_chunked_12612_samples.parquet`

Remove those datasets from an experiment YAML when user audio is not desired.

## Dataset backends

### On-the-fly

```yaml
dataset_config:
  dataset_type: aero_realtime_codec_iterable
  dataset_format: yaml
  extra_kwargs:
    codec_backend: on_the_fly
    codec:
      frame_sampling_mode: fps
      sample_fps: 30
      grouping_mode: fixed
      group_size: 32
      images_per_group: 2
      patch_size: 16
      block_size: 2
      decode_backend: cv_reader_pixels
```

This avoids preprocessing storage and permits per-experiment codec settings.
Its cost is variable CPU decode and bitcost extraction during training. Frame
parallelism balances GPU ViT work, not DataLoader CPU work.

### Safetensors

The offline writer calls the same memory API and writes tensors directly:

```bash
bash scripts/data/codec_prep/run_codec_prep.sh \
  VIDEO_LIST DATA_FOLDER PROCESSOR_NAME 32 2 10
```

```text
DATA_FOLDER/
├── assets_index.parquet
├── assets_metadata.json
├── failures-<task>.jsonl
├── index-<task>-w<worker>.jsonl
└── shards/
    └── shard-<task>-w<worker>-<sequence>.safetensors
```

Each video owns one tensor prefix. The asset index maps absolute video paths to
shards and prefixes. Shards are written to a temporary path, reopened for
validation, and atomically renamed.

## Frame parallelism

Enable it with the `vit_frame_parallel` monkey patch. The group is `DP x CP`.
With eight GPUs and `sp_ulysses_degree: 1`, all eight DP ranks participate.

For every sparse vision forward:

1. Gather each rank's per-frame patch counts.
2. Run locality-aware LPT balancing using patch count as frame load.
3. Exchange patches, positions, counts, and grids with all-to-all.
4. Run the ViT on the assigned complete frames.
5. Return patch-level and merged outputs with autograd-safe all-to-all.
6. Restore source-rank and original-frame order.

The minimum movable unit is a frame. One unusually large frame cannot be split.
Audio and language-model work are not redistributed.

## Codec-aware MFU

`aero_realtime_codec_fsdp2_trainer` subclasses the LMMs-Engine FSDP2 trainer.
It retains the upstream training loop and installs a codec-specific FLOPs
counter.

The estimate includes language-model FLOPs plus sparse patch embedding, vision
QKV/projection/MLP, frame-isolated attention using
`sum(frame_patch_count ** 2)`, and the spatial merger. With frame parallelism,
the counter records the frames actually assigned to the local rank.

MFU remains analytical. It excludes codec CPU decoding, communication, audio
feature extraction, normalization, activation functions, and some elementwise
kernels. Freezing modules also changes true backward cost relative to the
standard forward-plus-backward multiplier.

## Training and experiment configs

The launcher accepts the default config or an external experiment YAML:

```bash
bash scripts/train/launch.sh codec

bash scripts/train/launch.sh codec \
  temp/configs/experiment.yaml \
  trainer_args.max_steps=100
```

The default is eight GPUs. Override it with `NGPUS`. Logs are grouped under
`logs/<trainer_args.run_name>_<YYYYMMDD_HHMMSS>/`, with separate node and rank
logs. Only global rank 0 is shown in the console.

At 95,000 packed tokens per rank, eight DP ranks, and
`sp_ulysses_degree: 1`, the theoretical maximum is 760,000 unique tokens per
optimizer step. Actual tokens depend on packing occupancy.

## Failure behavior

- On-the-fly codec, probing, sparse restore, and audio failures are logged and
  skipped.
- Missing bitcost output is a failed row.
- Overlong samples are skipped when `filter_overlong` is enabled.
- Offline preprocessing writes per-task failure JSONL files.
- Codec failures never silently fall back to dense video.

## Performance diagnosis

| Signal | Likely bottleneck |
| --- | --- |
| GPU idle before a step | Codec/audio decode, packing, storage, or prefetch |
| One GPU slower during ViT | Sparse frame/patch imbalance |
| All GPUs busy with variable steps | Packed token or modality mix |
| High all-to-all time | Excessive frame migration |
| Stable ViT but slow text phase | Packed length or LM kernels |

Measure DataLoader wait, codec timing, ViT timing, communication, and LM timing
separately. Aggregate step time alone cannot identify the bottleneck.

## Validation checklist

1. The wheel returns pixels, bitcost-derived positions, and frame IDs.
2. On-the-fly and safetensors paths produce identical sparse tensors.
3. Video tokens equal `sum(frame_patch_counts) / block_size**2`.
4. Frame-parallel outputs and gradients match the non-parallel path.
5. Zero-frame ranks have valid all-to-all splits.
6. A multi-step run completes without OOM or stranded ranks.
7. Logs report non-zero MFU, sequence lengths, throughput, and codec timing.

## Source map

| Responsibility | Location |
| --- | --- |
| Dataset and backend selection | `src/aero_realtime/dataset/aero_realtime_codec/iterable.py` |
| Sequence construction | `src/aero_realtime/dataset/aero_realtime_codec/processor.py` |
| Batch collation | `src/aero_realtime/dataset/aero_realtime_codec/collator.py` |
| Sparse restore | `scripts/data/codec_prep/codec_adapter.py` |
| Sparse vision tower | `src/aero_realtime/models/aero_realtime_codec/modeling_sparse_vision.py` |
| Frame parallel | `src/aero_realtime/models/aero_realtime_codec/sparse_vit_ops.py` |
| Model integration | `src/aero_realtime/models/aero_realtime_codec/modeling_aero_realtime_codec.py` |
| Monkey patches | `src/aero_realtime/models/aero_realtime_codec/monkey_patch.py` |
| FLOPs estimate | `src/aero_realtime/models/aero_realtime_codec/flops.py` |
| Codec FSDP2 trainer | `src/aero_realtime/trainer/fsdp2_trainer.py` |
| Safetensors writer | `scripts/data/codec_prep/prepare.py` |
| Launcher | `scripts/train/launch.sh` |

## Rules for future changes

- Keep backend differences above `process_prepared()`.
- Preserve original frame and spatial coordinates until MRoPE is built.
- Treat complete merger blocks and complete frames as atomic units.
- Do not add per-video small files to preprocessing.
- Keep LMMs-Engine changes behind local registration, subclassing, or patches.
- State whether a performance change targets CPU decode, GPU vision, LM
  compute, communication, or storage.
