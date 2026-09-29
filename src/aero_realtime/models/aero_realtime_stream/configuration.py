from ..aero_realtime_codec.configuration_aero_realtime_codec import AeroRealtimeCodecConfig


class AeroRealtimeStreamConfig(AeroRealtimeCodecConfig):
    model_type = "aero_realtime_stream"

    def __init__(self, *args, rt_13hz_token_index=None, rt_25hz_token_index=None,
                 rt_fill_token_index=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.rt_13hz_token_index = rt_13hz_token_index
        self.rt_25hz_token_index = rt_25hz_token_index
        self.rt_fill_token_index = rt_fill_token_index
