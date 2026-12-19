"""Tests for TileStream-hosted causal streaming audio training (no lmms-engine fork)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

import tilestream.integration as tilestream_integration
from lmms_engine.datasets.collator.aero_realtime_collator import AeroRealtimeCollator
from lmms_engine.datasets.processor.config import ProcessorConfig
from lmms_engine.mapping_func import DATAPROCESSOR_MAPPING
from lmms_engine.models.aero_realtime import aero_realtime_audio_ops
from lmms_engine.models.aero_realtime.aero_realtime_liger import _get_audio_features_rmpad
from lmms_engine.models.aero_realtime.configuration_aero_realtime import (
    AeroRealtimeAudioEncoderConfig,
)
from lmms_engine.models.aero_realtime.modeling_aero_realtime import (
    AeroRealtimeAudioAttention,
    AeroRealtimeAudioEncoder,
    AeroRealtimeForConditionalGeneration,
    AeroRealtimeMultiModalProjector,
    apply_rotary_pos_emb,
)
from tilestream.models.causal_audio import (
    CausalAeroRealtimeConfig,
    CausalAeroRealtimeDataProcessor,
    CausalAeroRealtimeForConditionalGeneration,
)
from tilestream.models.tilestream import TileStreamConfig


def _reference_vllm_streaming_causal_forward(
    encoder: AeroRealtimeAudioEncoder,
    mel: torch.Tensor,
    window: int,
    chunk_mel: int = 8,
) -> torch.Tensor:
    conv1 = encoder.embedder.conv1
    conv2 = encoder.embedder.conv2
    tail1 = tail2 = None
    pos = 0
    past_kv = None
    keep = window - 1
    outputs = []

    for chunk in mel.split(chunk_mel, dim=-1):
        h1 = conv1.kernel_size[0] - conv1.stride[0]
        x1 = F.pad(chunk, (h1, 0)) if tail1 is None else torch.cat((tail1, chunk), dim=-1)
        tail1 = x1[..., -h1:].clone()
        y1 = F.gelu(F.conv1d(x1, conv1.weight, conv1.bias, stride=conv1.stride))

        h2 = conv2.kernel_size[0] - conv2.stride[0]
        x2 = F.pad(y1, (h2, 0)) if tail2 is None else torch.cat((tail2, y1), dim=-1)
        tail2 = x2[..., -h2:].clone()
        y2 = F.gelu(F.conv1d(x2, conv2.weight, conv2.bias, stride=conv2.stride))

        x = y2.transpose(1, 2)
        length = x.shape[1]
        position_ids = torch.arange(pos, pos + length, device=x.device).unsqueeze(0)
        cos, sin = encoder.rotary_emb(x, position_ids=position_ids)

        past = past_kv[0][0].shape[-2] if past_kv is not None else 0
        mask = None
        if past or length > window:
            key_idx = torch.arange(past + length, device=x.device)
            delta = key_idx[past:, None] - key_idx[None, :]
            mask = (delta >= 0) & (delta < window)

        new_kv = []
        hidden = x
        for layer_idx, layer in enumerate(encoder.layers):
            residual = hidden
            normed = layer.self_attn_layer_norm(hidden)
            attn = layer.self_attn
            q = attn.q_proj(normed).view(1, length, attn.config.num_attention_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(normed).view(1, length, attn.config.num_key_value_heads, attn.head_dim).transpose(1, 2)
            v = attn.v_proj(normed).view(1, length, attn.config.num_key_value_heads, attn.head_dim).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if past_kv is not None:
                pk, pv = past_kv[layer_idx]
                k = torch.cat((pk, k), dim=-2)
                v = torch.cat((pv, v), dim=-2)
            start = max(0, k.shape[-2] - keep)
            new_kv.append((k[..., start:, :].clone(), v[..., start:, :].clone()))
            out = F.scaled_dot_product_attention(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                attn_mask=mask,
                is_causal=mask is None,
                scale=attn.scaling,
                enable_gqa=q.shape[1] != k.shape[1],
            )
            hidden = residual + attn.o_proj(out.transpose(1, 2).reshape(1, length, -1))
            hidden = hidden + layer.mlp(layer.final_layer_norm(hidden))

        past_kv = new_kv
        pos += length
        outputs.append(encoder.norm(hidden))

    return torch.cat(outputs, dim=1)


def test_integration_registers_causal_config_and_processor(tmp_path):
    tilestream_integration.register_all()
    assert DATAPROCESSOR_MAPPING["aero_realtime"] is CausalAeroRealtimeDataProcessor

    cfg = CausalAeroRealtimeConfig(audio_causal_window=750)
    cfg.save_pretrained(tmp_path)
    loaded = AutoConfig.from_pretrained(tmp_path)
    assert isinstance(loaded, CausalAeroRealtimeConfig)
    assert loaded.audio_causal_window == 750
    assert AutoModelForCausalLM._model_mapping[CausalAeroRealtimeConfig] is CausalAeroRealtimeForConditionalGeneration
    assert issubclass(CausalAeroRealtimeForConditionalGeneration, AeroRealtimeForConditionalGeneration)

    ts_cfg = TileStreamConfig(audio_causal_window=750)
    assert ts_cfg.audio_causal_window == 750
    assert TileStreamConfig.from_dict(ts_cfg.to_dict()).audio_causal_window == 750

    with pytest.raises(ValueError, match="nonnegative integer"):
        CausalAeroRealtimeConfig(audio_causal_window=-1)
    with pytest.raises(ValueError, match="nonnegative integer"):
        CausalAeroRealtimeConfig(audio_causal_window=True)


def test_causal_audio_encoder_matches_vllm_streaming_kv():
    tilestream_integration.register_all()
    torch.manual_seed(0)
    window = 12
    audio_cfg = AeroRealtimeAudioEncoderConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        num_mel_bins=16,
        max_position_embeddings=64,
        norm_type="layer_norm",
        mlp_type="gelu",
        conv_padding="causal",
        k_proj_bias=True,
        is_causal=True,
        sliding_window=window,
        attention_window_left=window - 1,
        attention_window_right=0,
    )
    audio_cfg._attn_implementation = "sdpa"
    encoder = AeroRealtimeAudioEncoder(audio_cfg).eval()

    mel = torch.randn(1, 16, 80)
    mask = torch.ones(1, 40, dtype=torch.long)

    with torch.no_grad():
        full_out = encoder(input_features=mel, attention_mask=mask).last_hidden_state
        stream_out = _reference_vllm_streaming_causal_forward(encoder, mel, window=window, chunk_mel=8)
    torch.testing.assert_close(full_out, stream_out, atol=1e-5, rtol=1e-5)

    orig_enc_fwd = AeroRealtimeAudioEncoder.forward
    orig_attn_fwd = AeroRealtimeAudioAttention.forward
    try:
        AeroRealtimeAudioEncoder.forward = aero_realtime_audio_ops.aero_realtime_encoder_forward
        AeroRealtimeAudioAttention.forward = aero_realtime_audio_ops.aero_realtime_attention_forward
        with torch.no_grad():
            rmpad_out = encoder(input_features=mel, attention_mask=mask).last_hidden_state
        torch.testing.assert_close(rmpad_out.unsqueeze(0), stream_out, atol=1e-5, rtol=1e-5)
    finally:
        AeroRealtimeAudioEncoder.forward = orig_enc_fwd
        AeroRealtimeAudioAttention.forward = orig_attn_fwd


def test_rmpad_ragged_batch_and_backward():
    tilestream_integration.register_all()
    torch.manual_seed(1)
    window = 10
    audio_cfg = AeroRealtimeAudioEncoderConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        num_mel_bins=16,
        norm_type="layer_norm",
        mlp_type="gelu",
        conv_padding="causal",
        k_proj_bias=True,
        is_causal=True,
        sliding_window=window,
        attention_window_left=window - 1,
        attention_window_right=0,
    )
    audio_cfg._attn_implementation = "sdpa"
    model_cfg = CausalAeroRealtimeConfig(
        audio_config=audio_cfg,
        text_config={"model_type": "qwen3_vl_text", "hidden_size": 32},
        vision_config={"model_type": "qwen3_vl_vision", "out_hidden_size": 32},
        downsample_factor=4,
        audio_causal_window=window,
    )
    wrapper = SimpleNamespace(
        config=model_cfg,
        audio_tower=AeroRealtimeAudioEncoder(audio_cfg),
        multi_modal_projector=AeroRealtimeMultiModalProjector(model_cfg),
    )

    batch_feats = AeroRealtimeCollator._concat_pad_last_dim(
        [torch.randn(1, 16, 32), torch.randn(1, 16, 56)], pad_value=0.0
    )
    batch_mask = AeroRealtimeCollator._concat_pad_last_dim(
        [torch.ones(1, 16, dtype=torch.long), torch.ones(1, 28, dtype=torch.long)], pad_value=0
    )

    orig_enc_fwd = AeroRealtimeAudioEncoder.forward
    orig_attn_fwd = AeroRealtimeAudioAttention.forward
    try:
        AeroRealtimeAudioEncoder.forward = aero_realtime_audio_ops.aero_realtime_encoder_forward
        AeroRealtimeAudioAttention.forward = aero_realtime_audio_ops.aero_realtime_attention_forward
        audio_feats, lengths = _get_audio_features_rmpad(wrapper, batch_feats, batch_mask)
        assert audio_feats.shape == (11, 32)
        assert lengths.tolist() == [4, 7]
        audio_feats.sum().backward()
        assert wrapper.audio_tower.embedder.conv1.weight.grad is not None
    finally:
        AeroRealtimeAudioEncoder.forward = orig_enc_fwd
        AeroRealtimeAudioAttention.forward = orig_attn_fwd


def test_causal_processor_flat_qa_tail_silence():
    class _DummyTokenizer:
        pad_token_id = 0
        init_kwargs = {}

        def encode(self, text, add_special_tokens=False):
            if text == "<|im_end|>\n":
                return [99]
            return [10 + i for i in range(max(1, len(text.split())))]

        def convert_tokens_to_ids(self, tok):
            return {
                "<|image_pad|>": 1,
                "<|video_pad|>": 2,
                "<|audio_pad|>": 3,
                "<|audio_start|>": 4,
                "<|audio_end|>": 5,
                "<|rt_start|>": 6,
                "<|rt_pad|>": 7,
                "<|rt_speak|>": 8,
                "<|rt_end|>": 9,
            }[tok]

    class _DummyFE:
        sampling_rate = 16000
        hop_length = 160

        def __call__(self, audios, **kwargs):
            return {
                "input_features": torch.randn(len(audios), 128, 45),
                "attention_mask": torch.ones(len(audios), 44, dtype=torch.long),
            }

    class _DummyVideoProcessor:
        merge_size = 2
        temporal_patch_size = 2

        def __call__(self, videos, **kwargs):
            meta = [SimpleNamespace(fps=1.0, frames_indices=[0, 1])]
            return {"video_grid_thw": torch.tensor([[1, 2, 2]]), "video_metadata": meta}

    dp = CausalAeroRealtimeDataProcessor(
        ProcessorConfig(
            processor_name="dummy",
            processor_type="aero_realtime",
            extra_kwargs={"chunk_audio": False},
        )
    )
    tok = _DummyTokenizer()
    dp.processor = SimpleNamespace(
        tokenizer=tok,
        feature_extractor=_DummyFE(),
        video_processor=_DummyVideoProcessor(),
        chunk_audio=True,
        audio_length_per_tok=8,
        image_token="<|image_pad|>",
        video_token="<|video_pad|>",
        audio_token="<|audio_pad|>",
        audio_start_token="<|audio_start|>",
        audio_end_token="<|audio_end|>",
        rt_start_token="<|rt_start|>",
        rt_pad_token="<|rt_pad|>",
        rt_speak_token="<|rt_speak|>",
        rt_end_token="<|rt_end|>",
        _merge_kwargs=lambda *a, **kw: {"images_kwargs": {}, "videos_kwargs": {}, "audio_kwargs": {}},
        _get_num_audio_tokens=lambda m: m // 8,
        _calculate_timestamps=lambda idx, fps, tps: [0.0],
        _get_audio_duration_seconds=lambda mask_row: float(mask_row.sum().item()) * 0.01,
        _split_audio_across_chunk_times=lambda n_audio, chunk_start_times, audio_rate: [n_audio],
    )
    dp._build_realtime_ids_and_labels = lambda **kw: {
        "input_ids": torch.tensor([4] + [3] * 5 + [5, 99], dtype=torch.long),
        "text_stream_ids": torch.tensor([4] + [7] * 5 + [5, 99], dtype=torch.long),
        "labels": torch.tensor([-100] + [7] * 5 + [-100, -100], dtype=torch.long),
    }

    hf_messages = [
        {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "what happens?"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "a cat jumps"}]},
    ]
    out = dp.process(
        hf_messages=hf_messages,
        videos=[np.zeros((2, 3, 32, 32), dtype=np.uint8)],
        audios=[np.zeros(7200, dtype=np.float32)],
    )
    assert dp.processor.chunk_audio is True
    assert out["input_features"].shape == (1, 128, (5 + 3) * 8)
    assert out["audio_attention_mask"].shape == (1, (5 + 3) * 4)
    assert int(out["audio_attention_mask"].sum().item()) // 4 == int((out["input_ids"] == 3).sum().item()) == 8
    assert torch.all(out["input_features"][:, :, 5 * 8 :] == 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU for FlashAttention-2 parity test")
def test_causal_audio_fa2_rmpad_gpu_matches_vllm_streaming_kv():
    from lmms_engine.utils.import_utils import is_flash_attn_2_available

    if not is_flash_attn_2_available():
        pytest.skip("flash_attn not installed")

    tilestream_integration.register_all()
    torch.manual_seed(2)
    window = 20
    audio_cfg = AeroRealtimeAudioEncoderConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        num_mel_bins=32,
        max_position_embeddings=64,
        norm_type="layer_norm",
        mlp_type="gelu",
        conv_padding="causal",
        k_proj_bias=True,
        is_causal=True,
        sliding_window=window,
        attention_window_left=window - 1,
        attention_window_right=0,
    )
    audio_cfg._attn_implementation = "flash_attention_2"
    encoder = AeroRealtimeAudioEncoder(audio_cfg).to(device="cuda", dtype=torch.bfloat16).eval()

    mel = torch.randn(1, 32, 160, device="cuda", dtype=torch.bfloat16)
    mask = torch.ones(1, 80, device="cuda", dtype=torch.long)

    orig_enc_fwd = AeroRealtimeAudioEncoder.forward
    orig_attn_fwd = AeroRealtimeAudioAttention.forward
    try:
        AeroRealtimeAudioEncoder.forward = aero_realtime_audio_ops.aero_realtime_encoder_forward
        AeroRealtimeAudioAttention.forward = aero_realtime_audio_ops.aero_realtime_attention_forward
        with torch.no_grad():
            fa2_rmpad_out = encoder(input_features=mel, attention_mask=mask).last_hidden_state
            stream_out = _reference_vllm_streaming_causal_forward(encoder, mel, window=window, chunk_mel=8)
        torch.testing.assert_close(fa2_rmpad_out.unsqueeze(0), stream_out, atol=2e-2, rtol=2e-2)
    finally:
        AeroRealtimeAudioEncoder.forward = orig_enc_fwd
        AeroRealtimeAudioAttention.forward = orig_attn_fwd
