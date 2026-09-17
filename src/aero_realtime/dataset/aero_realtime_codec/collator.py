# coding=utf-8
"""Collator for codec samples.

Pads text tensors to the batch maximum, concatenates patch and audio tensors
across samples, preserves each sample's frame-count vectors, and pads position
ids on all three axes with the Qwen3-VL pad value ``1``.
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch

POSITION_PAD_VALUE = 1


class AeroRealtimeCodecCollator:
    def __init__(self, processor) -> None:
        self.processor = processor

    def __call__(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not samples:
            return {}

        max_len = max(int(s["input_ids"].shape[-1]) for s in samples)
        batch_size = len(samples)

        def _pad(tensor: torch.Tensor, value: int) -> torch.Tensor:
            t = tensor
            if t.dim() == 1:
                t = t.unsqueeze(0)
            pad_len = max_len - t.shape[-1]
            if pad_len <= 0:
                return t
            pad = t.new_full((t.shape[0], pad_len), value)
            return torch.cat([t, pad], dim=-1)

        input_ids = torch.cat([_pad(s["input_ids"], 0) for s in samples], dim=0)
        text_stream_ids = torch.cat([_pad(s["text_stream_ids"], 0) for s in samples], dim=0)
        labels = torch.cat([_pad(s["labels"], -100) for s in samples], dim=0)
        attention_mask = torch.cat(
            [
                torch.cat(
                    [
                        torch.ones_like(s["input_ids"].reshape(-1)),
                        torch.zeros(max_len - s["input_ids"].numel(), dtype=torch.long),
                    ]
                ).unsqueeze(0)
                for s in samples
            ],
            dim=0,
        )

        # position_ids: [3, B, L], padded on the L axis with POSITION_PAD_VALUE.
        pos = []
        for s in samples:
            p = s["position_ids"]
            if p.dim() == 2:
                p = p.unsqueeze(1)
            pad_len = max_len - p.shape[-1]
            if pad_len > 0:
                pad = p.new_full((p.shape[0], p.shape[1], pad_len), POSITION_PAD_VALUE)
                p = torch.cat([p, pad], dim=-1)
            pos.append(p)
        position_ids = torch.cat(pos, dim=1)

        pixel_values_videos = torch.cat([s["pixel_values_videos"] for s in samples], dim=0)
        video_patch_positions = torch.cat([s["video_patch_positions"] for s in samples], dim=0)
        # Audio features are per-sample [mel, chunk]; stack back to [B, mel, chunk]
        # (the shard stores them without the batch dimension).
        input_features = torch.stack([s["input_features"] for s in samples], dim=0)

        return {
            "input_ids": input_ids,
            "text_stream_ids": text_stream_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "pixel_values_videos": pixel_values_videos,
            "video_patch_positions": video_patch_positions,
            # The model takes one flat frame-count vector and one flat grid
            # matrix for the whole batch's video; concatenate across samples.
            "video_frame_patch_counts": torch.cat(
                [s["video_frame_patch_counts"].reshape(-1).to(torch.long) for s in samples], dim=0
            ),
            "video_source_grid_hw": torch.cat(
                [s["video_source_grid_hw"].reshape(-1, 2).to(torch.long) for s in samples], dim=0
            ),
            "input_features": input_features,
            "audio_attention_mask": torch.stack(
                [s["audio_attention_mask"].reshape(-1) for s in samples], dim=0
            ),
        }
