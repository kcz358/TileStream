# coding=utf-8
"""Initialization routine for the Aero Realtime Codec checkpoint.

Adapted from ``lmms_engine/tools/prepare_init_weight/prepare_aero_realtime.py``
but producing ``AeroRealtimeCodecForConditionalGeneration`` with
``backbone_family="qwen3_vl"``.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path

import torch

from transformers import (
    AddedToken,
    AutoConfig,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
)
from transformers.models.voxtral_realtime.feature_extraction_voxtral_realtime import (
    VoxtralRealtimeFeatureExtractor,
)

from lmms_engine.models.aero_realtime.configuration_aero_realtime import AeroRealtimeAudioEncoderConfig
from lmms_engine.models.aero_realtime.modeling_aero_realtime import AeroRealtimeMultiModalProjector
from lmms_engine.models.aero_realtime.processing_aero_realtime import AeroRealtimeProcessor

from aero_realtime.models.aero_realtime_codec.configuration_aero_realtime_codec import AeroRealtimeCodecConfig
from aero_realtime.models.aero_realtime_codec.modeling_aero_realtime_codec import AeroRealtimeCodecForConditionalGeneration

SPECIAL_TOKENS = [
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<|rt_start|>",
    "<|rt_pad|>",
    "<|rt_speak|>",
    "<|rt_end|>",
]


def _resolve_local_dir(model_id_or_path: str) -> Path:
    p = Path(model_id_or_path)
    if p.exists() and p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id_or_path, allow_patterns=["*.safetensors", "*.json"]))


def _load_subset_from_safetensors(model_dir: Path, key_filter) -> dict:
    from safetensors import safe_open

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        shards: dict = {}
        for key, shard in weight_map.items():
            if key_filter(key):
                shards.setdefault(shard, []).append(key)
    else:
        shards = {p.name: None for p in sorted(model_dir.glob("*.safetensors"))}

    out = {}
    for shard_name, keys in shards.items():
        with safe_open(model_dir / shard_name, framework="pt", device="cpu") as f:
            iter_keys = keys if keys is not None else [k for k in f.keys() if key_filter(k)]
            for k in iter_keys:
                out[k] = f.get_tensor(k)
    return out


def _build_audio_state_dict(qwen2_audio_dir: Path, qwen3_omni_dir: Path) -> dict:
    def _q2a_filter(k: str) -> bool:
        return k.startswith("audio_tower.conv1.") or k.startswith("audio_tower.conv2.")

    q2a = _load_subset_from_safetensors(qwen2_audio_dir, _q2a_filter)
    if not q2a:
        raise RuntimeError(f"No audio_tower.conv* keys found in {qwen2_audio_dir}")
    state = {}
    for k, v in q2a.items():
        new_k = k.replace("audio_tower.conv1.", "embedder.conv1.").replace(
            "audio_tower.conv2.", "embedder.conv2."
        )
        state[new_k] = v

    prefix = "thinker.audio_tower."

    def _q3o_filter(k: str) -> bool:
        if not k.startswith(prefix):
            return False
        tail = k[len(prefix):]
        return tail.startswith("layers.") or tail.startswith("ln_post.")

    q3o = _load_subset_from_safetensors(qwen3_omni_dir, _q3o_filter)
    if not q3o:
        raise RuntimeError(f"No thinker.audio_tower keys found in {qwen3_omni_dir}")
    for k, v in q3o.items():
        tail = k[len(prefix):]
        if tail.startswith("ln_post."):
            new_k = tail.replace("ln_post.", "norm.", 1)
        else:
            new_k = tail.replace(".self_attn.out_proj.", ".self_attn.o_proj.")
            new_k = new_k.replace(".fc1.", ".mlp.fc1.").replace(".fc2.", ".mlp.fc2.")
        state[new_k] = v
    return state


def _save_processor(vision_model_id: str, tokenizer, output_dir: str, downsample_factor: int) -> None:
    vision_processor = AutoProcessor.from_pretrained(vision_model_id)
    feature_extractor = VoxtralRealtimeFeatureExtractor()
    processor = AeroRealtimeProcessor(
        image_processor=vision_processor.image_processor,
        video_processor=vision_processor.video_processor,
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        downsample_factor=downsample_factor,
        rt_start_token="<|rt_start|>",
        rt_pad_token="<|rt_pad|>",
        rt_speak_token="<|rt_speak|>",
        rt_end_token="<|rt_end|>",
    )
    processor.save_pretrained(output_dir)


def prepare_init(
    *,
    vision_model_id: str,
    qwen2_audio_model_id: str,
    qwen3_omni_model_id: str,
    output_dir: str,
    backbone_family: str = "qwen3_vl",
    audio_padding_mode: str = "symmetric",
    downsample_factor: int = 4,
    skip_weights: bool = False,
) -> int:
    torch.set_default_dtype(torch.float16)

    vision_text_config = AutoConfig.from_pretrained(vision_model_id)
    text_config = vision_text_config.text_config
    vision_config = vision_text_config.vision_config
    text_config.tie_word_embeddings = vision_text_config.tie_word_embeddings

    audio_config = AeroRealtimeAudioEncoderConfig(
        hidden_size=1280,
        intermediate_size=5120,
        num_hidden_layers=32,
        num_attention_heads=20,
        num_key_value_heads=20,
        head_dim=64,
        num_mel_bins=128,
        max_position_embeddings=1500,
        activation_function="gelu",
        norm_type="layer_norm",
        mlp_type="gelu",
        conv_padding=audio_padding_mode,
        k_proj_bias=True,
        sliding_window=None,
        attention_window_left=-1,
        attention_window_right=-1,
    )

    tokenizer = AutoTokenizer.from_pretrained(vision_model_id, use_fast=True)
    image_token_index = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    video_token_index = tokenizer.convert_tokens_to_ids("<|video_pad|>")
    for tok in SPECIAL_TOKENS:
        if tok not in tokenizer.get_vocab():
            tokenizer.add_tokens(AddedToken(tok, special=True, normalized=False), special_tokens=True)
            print(f"Added {tok}")

    config = AeroRealtimeCodecConfig(
        text_config=text_config,
        audio_config=audio_config,
        vision_config=vision_config,
        image_token_index=image_token_index,
        video_token_index=video_token_index,
        audio_token_index=tokenizer.convert_tokens_to_ids("<|audio_pad|>"),
        audio_start_token_index=tokenizer.convert_tokens_to_ids("<|audio_start|>"),
        audio_end_token_index=tokenizer.convert_tokens_to_ids("<|audio_end|>"),
        rt_start_token_index=tokenizer.convert_tokens_to_ids("<|rt_start|>"),
        rt_pad_token_index=tokenizer.convert_tokens_to_ids("<|rt_pad|>"),
        rt_speak_token_index=tokenizer.convert_tokens_to_ids("<|rt_speak|>"),
        rt_end_token_index=tokenizer.convert_tokens_to_ids("<|rt_end|>"),
        downsample_factor=downsample_factor,
        backbone_family=backbone_family,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if skip_weights:
        config.save_pretrained(output_dir)
        _save_processor(vision_model_id, tokenizer, output_dir, downsample_factor)
        print("--skip_weights: metadata only.")
        return 0

    from accelerate import init_empty_weights

    print(f"Loading vision/text model from {vision_model_id}...")
    vision_text_model = AutoModelForImageTextToText.from_pretrained(
        vision_model_id, torch_dtype="auto", device_map="cpu"
    )

    qwen2_audio_dir = _resolve_local_dir(qwen2_audio_model_id)
    qwen3_omni_dir = _resolve_local_dir(qwen3_omni_model_id)
    audio_state = _build_audio_state_dict(qwen2_audio_dir, qwen3_omni_dir)

    print("Creating codec model on meta device...")
    with init_empty_weights():
        model = AeroRealtimeCodecForConditionalGeneration(config)

    print("Grafting vision tower / language model / lm_head...")
    model.vision_tower = vision_text_model.model.visual
    model.language_model = vision_text_model.model.language_model
    model.lm_head = vision_text_model.lm_head

    model.audio_tower.to_empty(device="cpu")
    missing, unexpected = model.audio_tower.load_state_dict(audio_state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected audio_tower keys: {unexpected[:8]}")
    bad_missing = [k for k in missing if "rotary_emb" not in k]
    if bad_missing:
        raise RuntimeError(f"Missing audio_tower keys: {bad_missing[:8]}")

    model.multi_modal_projector = AeroRealtimeMultiModalProjector(config)
    std = getattr(config.text_config, "initializer_range", 0.02)
    model.multi_modal_projector.linear_1.weight.data.normal_(mean=0.0, std=std)
    model.multi_modal_projector.linear_2.weight.data.normal_(mean=0.0, std=std)

    orig_vocab_size = text_config.vocab_size
    new_vocab_size = len(tokenizer)
    if new_vocab_size > orig_vocab_size:
        print(f"Expanding embeddings {orig_vocab_size} -> {new_vocab_size}...")
        model.resize_token_embeddings(new_vocab_size, pad_to_multiple_of=64)
        pre = model.language_model.embed_tokens.weight.data[:orig_vocab_size]
        mu = torch.mean(pre, dim=0).float()
        n = pre.size(0)
        sigma = ((pre - mu).T @ (pre - mu)) / n
        dist = torch.distributions.multivariate_normal.MultivariateNormal(
            mu, covariance_matrix=1e-5 * sigma
        )
        num_new = model.language_model.embed_tokens.weight.data[orig_vocab_size:].shape[0]
        model.language_model.embed_tokens.weight.data[orig_vocab_size:] = torch.stack(
            [dist.sample() for _ in range(num_new)], dim=0
        )
        num_new_head = model.lm_head.weight.data[orig_vocab_size:].shape[0]
        model.lm_head.weight.data[orig_vocab_size:] = torch.stack(
            [dist.sample() for _ in range(num_new_head)], dim=0
        )

    model.eval()
    print(f"Saving model to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    _save_processor(vision_model_id, tokenizer, output_dir, downsample_factor)

    total = sum(p.numel() for p in model.parameters())
    print(f"Done. Total params: {total / 1e9:.2f}B")
    del model, vision_text_model
    gc.collect()
    return 0
