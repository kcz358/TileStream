# coding=utf-8
"""Runtime registration of the codec stack with LMMs-Engine.

Importing this module (done by ``python -m aero_realtime.train``) registers:

* the model config/model with Hugging Face ``AutoConfig`` / ``AutoModelForCausalLM``;
* the ``aero_realtime_codec_iterable`` dataset and ``aero_realtime_codec`` processor;
* the codec parallelization entry in the engine's in-memory parallel map.

All registration is idempotent so torchrun workers importing the module more
than once do not raise duplicate-registration errors.

This module never imports ``codec_video_prep`` and never registers
``vit_frame_parallel`` (its dense-grid assumptions do not hold for sparse
per-frame sequences).
"""

from __future__ import annotations

from lmms_engine.mapping_func import (
    DATAPROCESSOR_MAPPING,
    DATASET_MAPPING,
    register_model,
)

from .models.aero_realtime_codec.configuration_aero_realtime_codec import AeroRealtimeCodecConfig
from .models.aero_realtime_codec.modeling_aero_realtime_codec import AeroRealtimeCodecForConditionalGeneration

_REGISTERED = False


def register_model_and_config() -> None:
    """Register the codec model with HF Auto classes (idempotent)."""
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        AutoConfig.register(AeroRealtimeCodecConfig.model_type, AeroRealtimeCodecConfig, exist_ok=True)
        AutoModelForCausalLM.register(AeroRealtimeCodecConfig, AeroRealtimeCodecForConditionalGeneration, exist_ok=True)
    except Exception:
        # ``register`` with exist_ok handles repeats; never fail the import.
        pass


def register_dataset_and_processor() -> None:
    """Import the dataset/processor modules so their decorators run."""
    from .dataset.aero_realtime_codec import iterable as _iterable  # noqa: F401
    from .dataset.aero_realtime_codec import processor as _processor  # noqa: F401

    expected_ds = "aero_realtime_codec_iterable"
    expected_proc = "aero_realtime_codec"
    if expected_ds not in DATASET_MAPPING:
        DATASET_MAPPING[expected_ds] = _iterable.AeroRealtimeCodecIterableDataset
    if expected_proc not in DATAPROCESSOR_MAPPING:
        DATAPROCESSOR_MAPPING[expected_proc] = _processor.AeroRealtimeCodecDataProcessor


def register_parallel() -> None:
    """Add the codec entry to the engine's in-memory parallel map (idempotent)."""
    try:
        from lmms_engine.parallel.parallelize import (
            MODEL_TO_PARALLEL_METHOD,
            apply_aero_realtime_parallelize_fn,
        )

        MODEL_TO_PARALLEL_METHOD.setdefault("aero_realtime_codec", apply_aero_realtime_parallelize_fn)
    except Exception:
        pass


def register_patches() -> None:
    """Register Liger/RMPad bindings for the codec model if available.

    The codec model reuses Aero's language/audio kernels and keeps the supplied
    ``position_ids``; the codec-aware bindings live in
    ``aero_realtime.models.codec_liger`` when present.
    """
    try:
        from .models.aero_realtime_codec import codec_liger  # noqa: F401
    except Exception:
        # Liger/RMPad bindings are optional; training works without them.
        pass


def register_all() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    register_model_and_config()
    register_dataset_and_processor()
    register_parallel()
    register_patches()
    _REGISTERED = True
