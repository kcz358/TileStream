from typing import Any

from lmms_engine.models.aero_realtime.configuration_aero_realtime import AeroRealtimeConfig


class AeroRealtimeStreamConfig(AeroRealtimeConfig):
    model_type = "aero_realtime_stream"

    def __init__(
        self,
        *args: Any,
        enable_audio: bool = True,
        rt_13hz_token_index=None,
        rt_25hz_token_index=None,
        rt_50hz_token_index=None,
        rt_fill_token_index=None,
        codec_patch_size: int = 16,
        codec_block_size: int = 2,
        codec_temporal_patch_size: int = 2,
        require_explicit_position_ids: bool = True,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.enable_audio = bool(enable_audio)
        self.rt_13hz_token_index = rt_13hz_token_index
        self.rt_25hz_token_index = rt_25hz_token_index
        self.rt_50hz_token_index = rt_50hz_token_index
        self.rt_fill_token_index = rt_fill_token_index
        self.codec_patch_size = int(codec_patch_size)
        self.codec_block_size = int(codec_block_size)
        self.codec_temporal_patch_size = int(codec_temporal_patch_size)
        self.require_explicit_position_ids = bool(require_explicit_position_ids)
