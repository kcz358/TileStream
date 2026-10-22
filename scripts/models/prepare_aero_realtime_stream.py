#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AddedToken, AutoConfig, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
from transformers.models.voxtral_realtime.feature_extraction_voxtral_realtime import VoxtralRealtimeFeatureExtractor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lmms_engine.models.aero_realtime.processing_aero_realtime import AeroRealtimeProcessor
from aero_realtime.models.aero_realtime_stream import (
    AeroRealtimeStreamConfig, AeroRealtimeStreamForConditionalGeneration,
)


TOKENS = ["<|audio_start|>", "<|audio_end|>", "<|audio_pad|>",
          "<|rt_start|>", "<|rt_pad|>", "<|rt_speak|>", "<|rt_end|>",
          "<|rt_13hz|>", "<|rt_25hz|>", "<|rt_fill|>",
          "<|rt_50hz|>"]


def audio_weights(directory):
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    shards = {}
    for key, shard in index.items():
        if key.startswith("audio_tower."):
            shards.setdefault(shard, []).append(key)
    weights = {}
    for shard, keys in shards.items():
        with safe_open(directory / shard, framework="pt", device="cpu") as source:
            for key in keys:
                weights[key.removeprefix("audio_tower.")] = source.get_tensor(key)
    if not weights:
        raise ValueError("Qwen2-Audio checkpoint has no audio_tower weights")
    return weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vision_model", required=True)
    parser.add_argument("--qwen2_audio_model")
    parser.add_argument("--enable_audio", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--backbone_family", choices=("qwen3_vl", "qwen3_5"), default="qwen3_vl")
    args = parser.parse_args()
    if args.enable_audio and not args.qwen2_audio_model:
        parser.error("--qwen2_audio_model is required when audio is enabled")
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        parser.error(f"Output directory must be empty: {output}")

    torch.set_default_dtype(torch.bfloat16)
    vision_config = AutoConfig.from_pretrained(args.vision_model)
    audio_config = AutoConfig.from_pretrained(args.qwen2_audio_model).audio_config if args.enable_audio else None
    tokenizer = AutoTokenizer.from_pretrained(args.vision_model, use_fast=True)
    for token in TOKENS:
        if token not in tokenizer.get_vocab():
            tokenizer.add_tokens(AddedToken(token, special=True, normalized=False), special_tokens=True)
    token_id = tokenizer.convert_tokens_to_ids
    config = AeroRealtimeStreamConfig(
        backbone_family=args.backbone_family,
        enable_audio=args.enable_audio,
        text_config=vision_config.text_config,
        vision_config=vision_config.vision_config,
        audio_config=audio_config,
        audio_token_index=token_id("<|audio_pad|>"),
        audio_start_token_index=token_id("<|audio_start|>"),
        audio_end_token_index=token_id("<|audio_end|>"),
        image_token_index=token_id("<|image_pad|>"),
        video_token_index=token_id("<|video_pad|>"),
        vision_start_token_index=token_id("<|vision_start|>"),
        rt_start_token_index=token_id("<|rt_start|>"),
        rt_pad_token_index=token_id("<|rt_pad|>"),
        rt_speak_token_index=token_id("<|rt_speak|>"),
        rt_end_token_index=token_id("<|rt_end|>"),
        rt_13hz_token_index=token_id("<|rt_13hz|>"),
        rt_25hz_token_index=token_id("<|rt_25hz|>"),
        rt_50hz_token_index=token_id("<|rt_50hz|>"),
        rt_fill_token_index=token_id("<|rt_fill|>"),
        audio_length_per_tok=100,
    )

    from accelerate import init_empty_weights
    with init_empty_weights():
        model = AeroRealtimeStreamForConditionalGeneration(config)
    source = AutoModelForImageTextToText.from_pretrained(
        args.vision_model, torch_dtype="auto", device_map="cpu"
    )
    if args.backbone_family == "qwen3_vl":
        model.vision_tower.to_empty(device="cpu")
        model.vision_tower.load_state_dict(source.model.visual.state_dict(), strict=True)
    else:
        model.vision_tower = source.model.visual
    model.language_model = source.model.language_model
    model.lm_head = source.lm_head
    if args.enable_audio:
        model.audio_tower.to_empty(device="cpu")
        missing, unexpected = model.audio_tower.load_state_dict(
            audio_weights(Path(args.qwen2_audio_model)), strict=True
        )
        if missing or unexpected:
            raise RuntimeError(f"Audio weights mismatch: {missing}, {unexpected}")
        model.multi_modal_projector = torch.nn.Linear(config.audio_hidden_size, config.hidden_size)
    if len(tokenizer) > config.text_config.vocab_size:
        model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=64)

    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    source_processor = AutoProcessor.from_pretrained(args.vision_model)
    processor = AeroRealtimeProcessor(
        image_processor=source_processor.image_processor,
        video_processor=source_processor.video_processor,
        feature_extractor=VoxtralRealtimeFeatureExtractor(),
        tokenizer=tokenizer,
        audio_length_per_tok=100,
    )
    processor.save_pretrained(output)


if __name__ == "__main__":
    main()
