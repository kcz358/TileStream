# coding=utf-8
"""Monkey patches for Aero Realtime Codec training."""

from functools import partial

from transformers import PreTrainedModel

from lmms_engine.models.aero_realtime.backbone_registry import family_liger_fn, family_rmpad_fn
from lmms_engine.models.monkey_patch import MONKEY_PATCHER


def _require_codec_model(model):
    from .modeling_aero_realtime_codec import AeroRealtimeCodecForConditionalGeneration

    if model is None:
        raise ValueError("Aero Realtime Codec monkey patches require model=...")
    if not isinstance(model, AeroRealtimeCodecForConditionalGeneration):
        raise TypeError(f"Expected AeroRealtimeCodecForConditionalGeneration, got {type(model)}")


@MONKEY_PATCHER.register("aero_realtime_codec", "liger")
def apply_liger_kernel_to_aero_realtime_codec(
    rope: bool = True,
    cross_entropy: bool = False,
    fused_linear_cross_entropy: bool = False,
    rms_norm: bool = True,
    swiglu: bool = True,
    model: PreTrainedModel = None,
) -> None:
    _require_codec_model(model)
    family_liger_fn(model.config.backbone_family)(
        model=model.language_model,
        rope=rope,
        rms_norm=rms_norm,
        swiglu=swiglu,
        cross_entropy=cross_entropy,
        fused_linear_cross_entropy=fused_linear_cross_entropy,
    )

    from .codec_liger import aero_realtime_codec_lce_forward
    from .modeling_aero_realtime_codec import AeroRealtimeCodecForConditionalGeneration

    AeroRealtimeCodecForConditionalGeneration.forward = aero_realtime_codec_lce_forward


@MONKEY_PATCHER.register("aero_realtime_codec", "rmpad")
def apply_rmpad_to_aero_realtime_codec(model: PreTrainedModel = None) -> None:
    _require_codec_model(model)
    family_rmpad_fn(model.config.backbone_family)(model=model.language_model)

    from lmms_engine.models.aero_realtime.aero_realtime_audio_ops import (
        aero_realtime_attention_forward,
        aero_realtime_encoder_forward,
    )
    from lmms_engine.models.aero_realtime.modeling_aero_realtime import (
        AeroRealtimeAudioAttention,
        AeroRealtimeAudioEncoder,
    )

    AeroRealtimeAudioEncoder.forward = aero_realtime_encoder_forward
    AeroRealtimeAudioAttention.forward = aero_realtime_attention_forward

    from .codec_liger import aero_realtime_codec_lce_forward
    from .modeling_aero_realtime_codec import AeroRealtimeCodecForConditionalGeneration

    AeroRealtimeCodecForConditionalGeneration.forward = aero_realtime_codec_lce_forward


@MONKEY_PATCHER.register("aero_realtime_codec", "vit_frame_parallel")
def apply_vit_frame_parallel_to_aero_realtime_codec(model: PreTrainedModel = None) -> None:
    _require_codec_model(model)

    import lmms_engine.parallel.process_group_manager as pgm
    from lmms_engine.parallel.vit_parallel.frame_parallel import wrap_vit_forward

    from .modeling_sparse_vision import AeroRealtimeSparseVisionModel
    from .sparse_vit_ops import input_dispatch, output_dispatch

    if pgm.process_group_manager is None or pgm.process_group_manager.dp_cp_world_size <= 1:
        return
    if getattr(AeroRealtimeSparseVisionModel.forward, "_codec_frame_parallel", False):
        return

    manager = pgm.process_group_manager
    cp_group = manager.cp_group if manager.cp_world_size > 1 else None
    wrapped = wrap_vit_forward(
        input_dispatch=partial(
            input_dispatch,
            group=manager.dp_cp_group,
            cp_group=cp_group,
        ),
        orig_forward=AeroRealtimeSparseVisionModel.forward,
        output_dispatch=output_dispatch,
    )
    wrapped._codec_frame_parallel = True
    AeroRealtimeSparseVisionModel.forward = wrapped
