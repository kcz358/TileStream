# coding=utf-8
"""Configuration for the sparse Aero Realtime Codec model."""

from __future__ import annotations

from typing import Any, Optional

from transformers.configuration_utils import PretrainedConfig

from lmms_engine.models.aero_realtime.configuration_aero_realtime import AeroRealtimeConfig


class AeroRealtimeCodecConfig(AeroRealtimeConfig):
    """Aero Realtime config that consumes sparse, per-frame codec patches.

    Inherits every Aero Realtime field (audio tower, projector, realtime tokens)
    and adds the codec-specific input contract.  ``backbone_family`` stays
    ``qwen3_vl`` for the first version.
    """

    model_type = "aero_realtime_codec"

    def __init__(
        self,
        *args: Any,
        codec_patch_size: int = 16,
        codec_block_size: int = 2,
        codec_temporal_patch_size: int = 2,
        require_explicit_position_ids: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.codec_patch_size = int(codec_patch_size)
        self.codec_block_size = int(codec_block_size)
        self.codec_temporal_patch_size = int(codec_temporal_patch_size)
        self.require_explicit_position_ids = bool(require_explicit_position_ids)
