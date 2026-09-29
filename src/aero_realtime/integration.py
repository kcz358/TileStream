# coding=utf-8
"""Runtime registration of the codec stack with LMMs-Engine.

Importing this module (done by ``python -m aero_realtime.train``) registers:

* the model config/model with Hugging Face ``AutoConfig`` / ``AutoModelForCausalLM``;
* the ``aero_realtime_codec_iterable`` dataset and ``aero_realtime_codec`` processor;
* the codec parallelization entry in the engine's in-memory parallel map.

All registration is idempotent so torchrun workers importing the module more
than once do not raise duplicate-registration errors.

This module never imports ``codec_video_prep``.
"""

from __future__ import annotations

from lmms_engine.mapping_func import (
    DATAPROCESSOR_MAPPING,
    DATASET_MAPPING,
    register_model,
)

from .models.aero_realtime_codec.configuration_aero_realtime_codec import AeroRealtimeCodecConfig
from .models.aero_realtime_codec.modeling_aero_realtime_codec import AeroRealtimeCodecForConditionalGeneration
from .models.aero_realtime_stream import (
    AeroRealtimeStreamConfig, AeroRealtimeStreamForConditionalGeneration,
)

_REGISTERED = False


def register_model_and_config() -> None:
    """Register the codec model with HF Auto classes (idempotent)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        AutoConfig.register(AeroRealtimeCodecConfig.model_type, AeroRealtimeCodecConfig, exist_ok=True)
        AutoModelForCausalLM.register(AeroRealtimeCodecConfig, AeroRealtimeCodecForConditionalGeneration, exist_ok=True)
        AutoConfig.register(AeroRealtimeStreamConfig.model_type, AeroRealtimeStreamConfig, exist_ok=True)
        AutoModelForCausalLM.register(AeroRealtimeStreamConfig, AeroRealtimeStreamForConditionalGeneration, exist_ok=True)
    except Exception:
        # ``register`` with exist_ok handles repeats; never fail the import.
        pass


def register_dataset_and_processor() -> None:
    """Import the dataset/processor modules so their decorators run."""
    from .dataset.aero_realtime_codec import iterable as _iterable  # noqa: F401
    from .dataset.aero_realtime_codec import processor as _processor  # noqa: F401
    from .dataset.aero_realtime_stream import iterable as _stream_iterable
    from .dataset.aero_realtime_stream import processor as _stream_processor

    expected_ds = "aero_realtime_codec_iterable"
    expected_proc = "aero_realtime_codec"
    if expected_ds not in DATASET_MAPPING:
        DATASET_MAPPING[expected_ds] = _iterable.AeroRealtimeCodecIterableDataset
    if expected_proc not in DATAPROCESSOR_MAPPING:
        DATAPROCESSOR_MAPPING[expected_proc] = _processor.AeroRealtimeCodecDataProcessor
    DATASET_MAPPING.setdefault("aero_realtime_stream_iterable", _stream_iterable.AeroRealtimeStreamIterableDataset)
    DATAPROCESSOR_MAPPING.setdefault("aero_realtime_stream", _stream_processor.AeroRealtimeStreamDataProcessor)


def register_parallel() -> None:
    """Add the codec entry to the engine's in-memory parallel map (idempotent)."""
    try:
        from lmms_engine.parallel.parallelize import (
            MODEL_TO_PARALLEL_METHOD,
            apply_aero_realtime_parallelize_fn,
        )

        MODEL_TO_PARALLEL_METHOD.setdefault("aero_realtime_codec", apply_aero_realtime_parallelize_fn)
        MODEL_TO_PARALLEL_METHOD.setdefault("aero_realtime_stream", apply_aero_realtime_parallelize_fn)
    except Exception:
        pass


def register_trainer() -> None:
    from .trainer import fsdp2_trainer as _fsdp2_trainer  # noqa: F401


def register_merger() -> None:
    """Import the codec merger so its model registration runs."""
    from .merger import fsdp2 as _fsdp2_merger  # noqa: F401


def register_patches() -> None:
    """Register codec Liger/RMPad bindings."""
    from .models.aero_realtime_codec import monkey_patch as _monkey_patch  # noqa: F401
    from .models.aero_realtime_stream import monkey_patch as _stream_monkey_patch  # noqa: F401


def register_all() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    register_model_and_config()
    register_dataset_and_processor()
    register_parallel()
    register_trainer()
    register_merger()
    register_patches()
    _REGISTERED = True
