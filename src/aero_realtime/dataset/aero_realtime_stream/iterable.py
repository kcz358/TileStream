from lmms_engine.mapping_func import register_dataset

from ..aero_realtime_codec.iterable import AeroRealtimeCodecIterableDataset


@register_dataset("aero_realtime_stream_iterable")
class AeroRealtimeStreamIterableDataset(AeroRealtimeCodecIterableDataset):
    pass
