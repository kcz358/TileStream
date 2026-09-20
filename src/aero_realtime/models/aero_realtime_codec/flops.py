# coding=utf-8
from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import lmms_engine.models.utils as model_utils

_FRAME_PATCH_COUNTS: list[int] = []


def record_sparse_vision_work(frame_patch_counts: Sequence[int]) -> None:
    global _FRAME_PATCH_COUNTS
    _FRAME_PATCH_COUNTS = [int(count) for count in frame_patch_counts]


class AeroRealtimeCodecFlopsCounter(model_utils.FlopsCounter):
    def __init__(self, config):
        self.codec_config = config if config.model_type == "aero_realtime_codec" else None
        if self.codec_config is None:
            super().__init__(config)
            return

        base_config = deepcopy(config)
        base_config.model_type = "aero_realtime"
        super().__init__(base_config)
        self.config.model_type = "aero_realtime_codec"
        self.estimate_func["aero_realtime_codec"] = self._estimate_codec_flops

    def _estimate_codec_flops(self, tokens_sum, batch_seqlens, delta_time):
        language_flops_per_second, language_flops = self._estimate_qwen2_flops(
            tokens_sum,
            batch_seqlens,
            delta_time,
        )
        vision_flops = self._estimate_sparse_vision_flops(_FRAME_PATCH_COUNTS)
        total_flops = language_flops + vision_flops
        return language_flops_per_second + vision_flops / delta_time / 1e12, total_flops

    def _estimate_sparse_vision_flops(self, frame_patch_counts: Sequence[int]) -> float:
        if not frame_patch_counts:
            return 0.0

        config = self.codec_config.vision_config
        hidden_size = int(config.hidden_size)
        intermediate_size = int(config.intermediate_size)
        num_layers = int(config.depth)
        patch_size = int(config.patch_size)
        temporal_patch_size = int(config.temporal_patch_size)
        in_channels = int(config.in_channels)
        merge_size = int(config.spatial_merge_size)
        merge_unit = merge_size * merge_size
        out_hidden_size = int(config.out_hidden_size)

        num_patches = sum(frame_patch_counts)
        frame_square_sum = sum(count * count for count in frame_patch_counts)

        patch_embed_params = in_channels * temporal_patch_size * patch_size * patch_size * hidden_size
        block_linear_params = 4 * hidden_size * hidden_size + 2 * hidden_size * intermediate_size
        block_linear_flops = 6 * block_linear_params * num_layers * num_patches
        attention_flops = 12 * frame_square_sum * hidden_size * num_layers
        patch_embed_flops = 6 * patch_embed_params * num_patches

        merged_tokens = num_patches // merge_unit
        merged_hidden_size = hidden_size * merge_unit
        merger_params = merged_hidden_size * merged_hidden_size + merged_hidden_size * out_hidden_size
        merger_flops = 6 * merger_params * merged_tokens
        return float(patch_embed_flops + block_linear_flops + attention_flops + merger_flops)

