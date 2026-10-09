# coding=utf-8
"""Collator for stream samples.

Pads text tensors to the batch maximum, concatenates patch and audio tensors
across samples, preserves each sample's frame-count vectors, and pads position
ids on all three axes with the Qwen3-VL pad value ``1``.
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch

from lmms_engine.datasets.collator.aero_realtime_collator import AeroRealtimeCollator

POSITION_PAD_VALUE = 1


class AeroRealtimeStreamCollator:
    def __init__(self, processor) -> None:
        self.processor = processor

    def __call__(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not samples:
            return {}
        if isinstance(samples[0], list):
            samples = [sample for pack in samples for sample in pack]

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
        video_patch_positions_parts = []
        frame_offset = 0
        for sample in samples:
            patch_positions = sample["video_patch_positions"].clone()
            patch_positions[:, 0] += frame_offset
            video_patch_positions_parts.append(patch_positions)
            frame_offset += int(sample["video_frame_patch_counts"].numel())
        video_patch_positions = torch.cat(video_patch_positions_parts, dim=0)

        # Audio tensors, handled exactly as AeroRealtimeCollator does: right-pad
        # the last dim to the batch max, then concat on dim 0.
        input_features = AeroRealtimeCollator._concat_pad_last_dim(
            [s["input_features"] for s in samples], pad_value=0.0
        )
        audio_attention_mask = AeroRealtimeCollator._concat_pad_last_dim(
            [s["audio_attention_mask"] for s in samples], pad_value=0
        )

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
            "audio_attention_mask": audio_attention_mask,
        }
