#!/usr/bin/env python
"""Prepare AeroRealtime initial weights with optional streaming causal audio.

Wraps LMMs-Engine's ``AeroRealtimeForConditionalGeneration`` using TileStream's
``CausalAeroRealtimeConfig`` so checkpoints carry ``audio_causal_window`` and
matching causal conv / sliding-window attention config without modifying
upstream LMMs-Engine.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors import safe_open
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lmms_engine.models.aero_realtime.configuration_aero_realtime import (
    AeroRealtimeAudioEncoderConfig,
)
from lmms_engine.models.aero_realtime.modeling_aero_realtime import (
    AeroRealtimeForConditionalGeneration,
    AeroRealtimeMultiModalProjector,
)
from lmms_engine.models.aero_realtime.processing_aero_realtime import (
    AeroRealtimeProcessor,
)
from tilestream.models.causal_audio import CausalAeroRealtimeConfig


def _resolve_local_dir(model_id_or_path: str) -> Path:
    p = Path(model_id_or_path)
    if p.exists() and p.is_dir():
        return p
    return Path(snapshot_download(model_id_or_path, allow_patterns=["*.safetensors", "*.json"]))


def _load_subset_from_safetensors(model_dir: Path, key_filter) -> dict[str, torch.Tensor]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        shards: dict[str, list[str] | None] = {}
        for key, shard in weight_map.items():
            if key_filter(key):
                shards.setdefault(shard, []).append(key)
    else:
        shards = {p.name: None for p in sorted(model_dir.glob("*.safetensors"))}

    out: dict[str, torch.Tensor] = {}
    for shard_name, keys in shards.items():
        with safe_open(model_dir / shard_name, framework="pt", device="cpu") as f:
            iter_keys = keys if keys is not None else [k for k in f.keys() if key_filter(k)]
            for k in iter_keys:
                out[k] = f.get_tensor(k)
    return out


def _build_audio_state_dict(qwen2_audio_dir: Path, qwen3_omni_dir: Path) -> dict[str, torch.Tensor]:
    q2a = _load_subset_from_safetensors(
        qwen2_audio_dir,
        lambda k: k.startswith("audio_tower.conv1.") or k.startswith("audio_tower.conv2."),
    )
    if not q2a:
        raise RuntimeError(f"No audio_tower.conv* keys found in {qwen2_audio_dir}")
    state: dict[str, torch.Tensor] = {}
    for k, v in q2a.items():
        state[k.replace("audio_tower.conv1.", "embedder.conv1.").replace("audio_tower.conv2.", "embedder.conv2.")] = v

    prefix = "thinker.audio_tower."
    q3o = _load_subset_from_safetensors(
        qwen3_omni_dir,
        lambda k: k.startswith(prefix) and (k[len(prefix) :].startswith("layers.") or k[len(prefix) :].startswith("ln_post.")),
    )
    if not q3o:
        raise RuntimeError(f"No thinker.audio_tower.layers/ln_post keys found in {qwen3_omni_dir}")
    for k, v in q3o.items():
        tail = k[len(prefix) :]
        if tail.startswith("ln_post."):
            new_k = tail.replace("ln_post.", "norm.", 1)
        else:
            new_k = tail.replace(".self_attn.out_proj.", ".self_attn.o_proj.")
            new_k = new_k.replace(".fc1.", ".mlp.fc1.").replace(".fc2.", ".mlp.fc2.")
        state[new_k] = v
    return state


def _save_processor(args, tokenizer) -> None:
    vision_processor = AutoProcessor.from_pretrained(args.vision_model_id)
    feature_extractor = VoxtralRealtimeFeatureExtractor()
    processor = AeroRealtimeProcessor(
        image_processor=vision_processor.image_processor,
        video_processor=vision_processor.video_processor,
        feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        downsample_factor=args.downsample_factor,
        rt_start_token="<|rt_start|>",
        rt_pad_token="<|rt_pad|>",
        rt_speak_token="<|rt_speak|>",
        rt_end_token="<|rt_end|>",
    )
    processor.save_pretrained(args.output_dir)


def main(args) -> None:
    torch.set_default_dtype(torch.float16)

    vision_text_config = AutoConfig.from_pretrained(args.vision_model_id)
    text_config = vision_text_config.text_config
    vision_config = vision_text_config.vision_config
    text_config.tie_word_embeddings = vision_text_config.tie_word_embeddings

    audio_causal_window = args.audio_causal_window
    if audio_causal_window < 0:
        raise ValueError(f"--audio_causal_window must be nonnegative, got {audio_causal_window}")
    audio_padding_mode = args.audio_padding_mode
    if audio_causal_window > 0:
        audio_padding_mode = "causal"
        is_causal = True
        sliding_window = audio_causal_window
        attention_window_left = audio_causal_window - 1
        attention_window_right = 0
    else:
        is_causal = False
        sliding_window = None
        attention_window_left = -1
        attention_window_right = -1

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
        is_causal=is_causal,
        sliding_window=sliding_window,
        attention_window_left=attention_window_left,
        attention_window_right=attention_window_right,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.vision_model_id, use_fast=True)
    for tok in (
        "<|audio_start|>",
        "<|audio_end|>",
        "<|audio_pad|>",
        "<|rt_start|>",
        "<|rt_pad|>",
        "<|rt_speak|>",
        "<|rt_end|>",
    ):
        if tok not in tokenizer.get_vocab():
            tokenizer.add_tokens(AddedToken(tok, special=True, normalized=False), special_tokens=True)

    config = CausalAeroRealtimeConfig(
        text_config=text_config,
        audio_config=audio_config,
        vision_config=vision_config,
        image_token_index=tokenizer.convert_tokens_to_ids("<|image_pad|>"),
        video_token_index=tokenizer.convert_tokens_to_ids("<|video_pad|>"),
        audio_token_index=tokenizer.convert_tokens_to_ids("<|audio_pad|>"),
        audio_start_token_index=tokenizer.convert_tokens_to_ids("<|audio_start|>"),
        audio_end_token_index=tokenizer.convert_tokens_to_ids("<|audio_end|>"),
        rt_start_token_index=tokenizer.convert_tokens_to_ids("<|rt_start|>"),
        rt_pad_token_index=tokenizer.convert_tokens_to_ids("<|rt_pad|>"),
        rt_speak_token_index=tokenizer.convert_tokens_to_ids("<|rt_speak|>"),
        rt_end_token_index=tokenizer.convert_tokens_to_ids("<|rt_end|>"),
        downsample_factor=args.downsample_factor,
        audio_causal_window=audio_causal_window,
        backbone_family=args.backbone_family,
    )

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    if args.skip_weights:
        config.save_pretrained(args.output_dir)
        _save_processor(args, tokenizer)
        return

    vision_text_model = AutoModelForImageTextToText.from_pretrained(
        args.vision_model_id, torch_dtype="auto", device_map="cpu"
    )
    audio_state = _build_audio_state_dict(
        _resolve_local_dir(args.qwen2_audio_model_id),
        _resolve_local_dir(args.qwen3_omni_model_id),
    )

    with init_empty_weights():
        model = AeroRealtimeForConditionalGeneration(config)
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
        model.resize_token_embeddings(new_vocab_size, pad_to_multiple_of=64)
        pre = model.language_model.embed_tokens.weight.data[:orig_vocab_size]
        mu = torch.mean(pre, dim=0).float()
        sigma = ((pre - mu).T @ (pre - mu)) / pre.size(0)
        dist = torch.distributions.multivariate_normal.MultivariateNormal(mu, covariance_matrix=1e-5 * sigma)
        num_new = model.language_model.embed_tokens.weight.data[orig_vocab_size:].shape[0]
        model.language_model.embed_tokens.weight.data[orig_vocab_size:] = torch.stack(
            [dist.sample() for _ in range(num_new)], dim=0
        )
        num_new_head = model.lm_head.weight.data[orig_vocab_size:].shape[0]
        model.lm_head.weight.data[orig_vocab_size:] = torch.stack([dist.sample() for _ in range(num_new_head)], dim=0)

    model.eval()
    model.save_pretrained(args.output_dir)
    _save_processor(args, tokenizer)
    del model, vision_text_model
    gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare AeroRealtime initial weights")
    parser.add_argument(
        "--backbone_family",
        type=str,
        required=True,
        choices=["qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe"],
    )
    parser.add_argument("--vision_model_id", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--qwen2_audio_model_id", type=str, default="Qwen/Qwen2-Audio-7B-Instruct")
    parser.add_argument("--qwen3_omni_model_id", type=str, default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    parser.add_argument("--audio_padding_mode", type=str, default="symmetric", choices=["causal", "symmetric"])
    parser.add_argument("--audio_causal_window", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="./data/aero_realtime_init")
    parser.add_argument("--downsample_factor", type=int, default=4)
    parser.add_argument("--skip_weights", action="store_true")
    main(parser.parse_args())
