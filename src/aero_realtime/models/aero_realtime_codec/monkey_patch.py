# coding=utf-8
"""Monkey patches for Aero Realtime Codec training."""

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
