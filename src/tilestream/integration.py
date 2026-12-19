# coding=utf-8
"""Runtime registration of the stream stack with LMMs-Engine.

Importing this module (done by ``python -m tilestream.train``) registers:

* the model config/model with Hugging Face ``AutoConfig`` / ``AutoModelForCausalLM``;
* the ``tilestream_iterable`` dataset and ``tilestream`` processor;
* the stream parallelization entry in the engine's in-memory parallel map.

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

from .models.causal_audio import (
    CausalAeroRealtimeConfig,
    CausalAeroRealtimeDataProcessor,
    CausalAeroRealtimeForConditionalGeneration,
    apply_causal_audio_patches,
)
from .models.tilestream import (
    TileStreamConfig, TileStreamForConditionalGeneration, TileStreamProcessor,
)

_REGISTERED = False


def register_model_and_config() -> None:
    """Register TileStream and causal-audio AeroRealtime with HF Auto classes (idempotent)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor
    # Import upstream aero_realtime first so its module-level registration runs
    # before TileStream overrides AutoConfig with CausalAeroRealtimeConfig.
    import lmms_engine.models.aero_realtime as _upstream_aero  # noqa: F401
    from lmms_engine.models.aero_realtime import AeroRealtimeProcessor

    AutoConfig.register(CausalAeroRealtimeConfig.model_type, CausalAeroRealtimeConfig, exist_ok=True)
    AutoModelForCausalLM.register(
        CausalAeroRealtimeConfig, CausalAeroRealtimeForConditionalGeneration, exist_ok=True
    )
    AutoProcessor.register(CausalAeroRealtimeConfig, AeroRealtimeProcessor, exist_ok=True)
    AutoConfig.register(TileStreamConfig.model_type, TileStreamConfig, exist_ok=True)
    AutoModelForCausalLM.register(TileStreamConfig, TileStreamForConditionalGeneration, exist_ok=True)
    AutoProcessor.register(TileStreamConfig, TileStreamProcessor, exist_ok=True)


def register_dataset_and_processor() -> None:
    """Import the dataset/processor modules so their decorators run."""
    import lmms_engine.datasets.processor.aero_realtime_processor as _upstream_proc  # noqa: F401
    from .dataset.tilestream import iterable as _stream_iterable
    from .dataset.tilestream import processor as _stream_processor

    DATAPROCESSOR_MAPPING["aero_realtime"] = CausalAeroRealtimeDataProcessor
    DATASET_MAPPING.setdefault("tilestream_iterable", _stream_iterable.TileStreamIterableDataset)
    DATAPROCESSOR_MAPPING.setdefault("tilestream", _stream_processor.TileStreamDataProcessor)


def register_parallel() -> None:
    """Add the codec entry to the engine's in-memory parallel map (idempotent)."""
    try:
        from lmms_engine.parallel.parallelize import (
            MODEL_TO_PARALLEL_METHOD,
            apply_aero_realtime_parallelize_fn,
        )

        MODEL_TO_PARALLEL_METHOD.setdefault("tilestream", apply_aero_realtime_parallelize_fn)
    except Exception:
        pass


def register_trainer() -> None:
    from .trainer import fsdp2_trainer as _fsdp2_trainer  # noqa: F401


def register_merger() -> None:
    """Import the codec merger so its model registration runs."""
    from .merger import fsdp2 as _fsdp2_merger  # noqa: F401


def register_patches() -> None:
    """Register stream Liger/RMPad bindings and causal audio patches."""
    from .models.tilestream import monkey_patch as _monkey_patch  # noqa: F401

    apply_causal_audio_patches()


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
