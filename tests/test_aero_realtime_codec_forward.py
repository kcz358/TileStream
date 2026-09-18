# coding=utf-8
"""Forward invariants for the sparse Aero Realtime Codec model.

This is one of exactly two test files for the codec feature (the other is the
debug-training smoke test). Everything here is synthetic; forward tests run on
CUDA with the linearized Qwen3-VL patch embed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from transformers.models.qwen3_vl.configuration_qwen3_vl import (  # noqa: E402
    Qwen3VLTextConfig,
    Qwen3VLVisionConfig,
)
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed  # noqa: E402

from lmms_engine.models.aero_realtime.configuration_aero_realtime import (  # noqa: E402
    AeroRealtimeAudioEncoderConfig,
)
from lmms_engine.models.qwen3_vl.qwen3_vl_ops import patch_embed_forward  # noqa: E402

from aero_realtime.models.aero_realtime_codec.configuration_aero_realtime_codec import AeroRealtimeCodecConfig  # noqa: E402
from aero_realtime.models.aero_realtime_codec.modeling_aero_realtime_codec import (  # noqa: E402
    AeroRealtimeCodecForConditionalGeneration,
)
from aero_realtime.models.aero_realtime_codec.modeling_sparse_vision import (  # noqa: E402
    AeroRealtimeSparseVisionModel,
)
from aero_realtime.models.aero_realtime_codec.sparse_positions import (  # noqa: E402
    build_frame_cu_seqlens,
    visual_mrope_positions,
)

PATCH = 16
BLOCK = 2
MERGE = 4  # block_size ** 2
CUDA_FORWARD = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for forward tests")

Qwen3VLVisionPatchEmbed.forward = patch_embed_forward


def _tiny_config() -> AeroRealtimeCodecConfig:
    text = Qwen3VLTextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        vocab_size=256,
        max_position_embeddings=512,
        rope_scaling=None,
    )
    vision = Qwen3VLVisionConfig(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        in_channels=3,
        patch_size=PATCH,
        spatial_merge_size=BLOCK,
        temporal_patch_size=2,
        out_hidden_size=64,
        num_position_embeddings=64,
        deepstack_visual_indexes=[],
    )
    audio = AeroRealtimeAudioEncoderConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_mel_bins=128,
        max_position_embeddings=256,
    )
    return AeroRealtimeCodecConfig(
        backbone_family="qwen3_vl",
        text_config=text.to_dict(),
        vision_config=vision.to_dict(),
        audio_config=audio.to_dict(),
        audio_token_index=250,
        audio_start_token_index=248,
        audio_end_token_index=249,
        image_token_index=240,
        video_token_index=241,
        vision_start_token_index=239,
        rt_start_token_index=242,
        rt_pad_token_index=243,
        rt_speak_token_index=244,
        rt_end_token_index=245,
    )


def _block(h: int, w: int):
    """The four patch coords of the 2x2 block at (h, w), in merger order."""
    return [(h, w), (h, w + 1), (h + 1, w), (h + 1, w + 1)]


def _build_fixture(num_frames: int = 2, grid_hw=(4, 4), blocks_per_frame=2, seed: int = 0, device=None):
    """Two source frames, each with a couple of selected 2x2 blocks."""
    g = torch.Generator().manual_seed(seed)
    positions = []
    for f in range(num_frames):
        for b in range(blocks_per_frame):
            h0 = (b * BLOCK) % (grid_hw[0] - BLOCK + 1)
            w0 = (b * BLOCK) % (grid_hw[1] - BLOCK + 1)
            for (h, w) in _block(h0, w0):
                positions.append((f, h, w))
    patch_positions = torch.tensor(positions, dtype=torch.long, device=device)
    n = patch_positions.shape[0]
    pixel_values = torch.randn(n, 2, 3, PATCH, PATCH, generator=g).to(device=device)
    counts = []
    for f in range(num_frames):
        counts.append(int((patch_positions[:, 0] == f).sum().item()))
    return (
        pixel_values,
        patch_positions,
        torch.tensor(counts, dtype=torch.long, device=device),
        torch.tensor([list(grid_hw)] * num_frames, dtype=torch.long, device=device),
    )


@CUDA_FORWARD
def test_sparse_vision_shape_and_merge_count():
    cfg = _tiny_config()
    torch.manual_seed(0)
    vision = AeroRealtimeSparseVisionModel(cfg.vision_config).cuda().eval()
    pix, pos, counts, grids = _build_fixture(device="cuda")
    out = vision(pix, pos, counts, grids)
    n_blocks = pix.shape[0] // MERGE
    assert out.merged.shape[0] == n_blocks
    assert out.merged.shape[1] == cfg.vision_config.out_hidden_size


def test_frame_cu_seqlens_isolates_frames_and_keeps_empties():
    counts = torch.tensor([4, 0, 8, 4])
    cu = build_frame_cu_seqlens(counts)
    assert cu.tolist() == [0, 4, 4, 12, 16]


def test_visual_mrope_uses_original_coordinates():
    """Non-adjacent selected blocks keep their original spatial gap."""
    patch_positions = torch.tensor(
        [
            [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],      # block at (0,0)
            [0, 0, 8], [0, 0, 9], [0, 1, 8], [0, 1, 9],      # block at (0,8)
        ],
        dtype=torch.long,
    )
    frame_ts = torch.tensor([5], dtype=torch.long)
    grid_hw = torch.tensor([[4, 12]], dtype=torch.long)
    t, h, w = visual_mrope_positions(patch_positions, frame_ts, grid_hw, block_size=BLOCK)
    assert t.tolist() == [5, 5]
    # merged coords of the two blocks: (0,0) and (0,4) -> gap preserved.
    assert h.tolist() == [0, 0]
    assert w.tolist() == [0, 4]


@CUDA_FORWARD
def test_later_frame_does_not_change_earlier_features():
    cfg = _tiny_config()
    torch.manual_seed(0)
    vision = AeroRealtimeSparseVisionModel(cfg.vision_config).cuda().eval()
    pix, pos, counts, grids = _build_fixture(device="cuda")
    with torch.no_grad():
        out_a = vision(pix, pos, counts, grids).merged
        pix2 = pix.clone()
        # perturb only frame 1's patches
        frame1_masks = pos[:, 0] == 1
        pix2[frame1_masks] += 3.0
        out_b = vision(pix2, pos, counts, grids).merged
    n_frame0_blocks = int(counts[0].item()) // MERGE
    diff = (out_a[:n_frame0_blocks] - out_b[:n_frame0_blocks]).abs().max().item()
    assert diff == 0.0, f"earlier frame changed by {diff}"


def _build_sequence(model, num_video_blocks: int, device=None):
    """Build input ids/labels/text-stream with matching placeholders."""
    cfg = model.config
    n = 8
    ids = torch.randint(3, 200, (1, n), device=device)
    ids[0, 1] = cfg.vision_start_token_index
    video_ids = torch.full((num_video_blocks,), cfg.video_token_index, dtype=torch.long, device=device)
    ids = torch.cat([ids[0, :2], video_ids, ids[0, 2:]]).unsqueeze(0)
    text_stream = ids.clone()
    labels = ids.clone()
    L = ids.shape[1]
    position_ids = torch.zeros(3, 1, L, dtype=torch.long, device=device)
    position_ids[0] = torch.arange(L, device=device)
    position_ids[1] = torch.arange(L, device=device)
    position_ids[2] = torch.arange(L, device=device)
    return ids, text_stream, labels, position_ids


@CUDA_FORWARD
def test_full_forward_finite_loss_and_gradients():
    cfg = _tiny_config()
    torch.manual_seed(0)
    model = AeroRealtimeCodecForConditionalGeneration(cfg).cuda().train()
    pix, pos, counts, grids = _build_fixture(device="cuda")
    n_blocks = pix.shape[0] // MERGE
    ids, text_stream, labels, position_ids = _build_sequence(model, n_blocks, device="cuda")
    B, L = ids.shape

    mel, chunk = 4, 8
    input_features = torch.randn(B, 128, mel * 4, device="cuda")
    audio_mask = torch.ones(B, mel * 4, dtype=torch.long, device="cuda")

    # audio placeholders: one per encoder chunk
    audio_tok = cfg.audio_token_index
    ids_audio = ids.clone()
    n_audio = 2
    ids_audio = torch.cat(
        [ids_audio, torch.full((B, n_audio), audio_tok, dtype=torch.long, device="cuda")], dim=1
    )
    text_stream = torch.cat(
        [text_stream, torch.full((B, n_audio), audio_tok, dtype=torch.long, device="cuda")], dim=1
    )
    labels = torch.cat([labels, labels[:, -1:].repeat(1, n_audio)], dim=1)
    L2 = ids_audio.shape[1]
    position_ids = torch.zeros(3, B, L2, dtype=torch.long, device="cuda")
    for a in range(3):
        position_ids[a] = torch.arange(L2, device="cuda")

    out = model(
        input_ids=ids_audio,
        text_stream_ids=text_stream,
        attention_mask=torch.ones_like(ids_audio),
        position_ids=position_ids,
        pixel_values_videos=pix,
        video_patch_positions=pos,
        video_frame_patch_counts=counts,
        video_source_grid_hw=grids,
        input_features=input_features,
        audio_attention_mask=audio_mask,
        labels=labels,
    )
    # audio tower expects a specific mel length; retry with a shape the tower accepts
    assert out.loss is not None and torch.isfinite(out.loss)
    assert torch.isfinite(out.logits).all()
    out.loss.backward()

    def _grad_sum(module) -> float:
        return sum(
            float(p.grad.abs().sum().item())
            for p in module.parameters()
            if p.grad is not None
        )

    assert _grad_sum(model.vision_tower) > 0, "no gradients reached the sparse vision tower"
    assert _grad_sum(model.audio_tower) > 0, "no gradients reached the audio tower"
    assert _grad_sum(model.multi_modal_projector) > 0, "no gradients reached the audio projector"


@CUDA_FORWARD
def test_feature_count_mismatch_raises():
    cfg = _tiny_config()
    torch.manual_seed(0)
    model = AeroRealtimeCodecForConditionalGeneration(cfg).cuda().eval()
    pix, pos, counts, grids = _build_fixture(device="cuda")
    n_blocks = pix.shape[0] // MERGE
    # give one video placeholder too few
    ids, text_stream, labels, position_ids = _build_sequence(model, n_blocks - 1, device="cuda")
    with pytest.raises(ValueError):
        model(
            input_ids=ids,
            text_stream_ids=text_stream,
            position_ids=position_ids,
            pixel_values_videos=pix,
            video_patch_positions=pos,
            video_frame_patch_counts=counts,
            video_source_grid_hw=grids,
        )
