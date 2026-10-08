from functools import partial

from transformers import PreTrainedModel

from lmms_engine.models.aero_realtime.backbone_registry import family_liger_fn, family_rmpad_fn
from lmms_engine.models.monkey_patch import MONKEY_PATCHER

from .modeling import AeroRealtimeStreamForConditionalGeneration


@MONKEY_PATCHER.register("aero_realtime_stream", "liger")
def apply_liger_stream(model: PreTrainedModel = None, swiglu: bool = True, **kwargs):
    if not isinstance(model, AeroRealtimeStreamForConditionalGeneration):
        raise TypeError("aero_realtime_stream model required")
    family_liger_fn(model.config.backbone_family)(model=model.language_model, swiglu=swiglu, **kwargs)
    from .stream_liger import aero_realtime_stream_lce_forward

    AeroRealtimeStreamForConditionalGeneration.forward = aero_realtime_stream_lce_forward


@MONKEY_PATCHER.register("aero_realtime_stream", "rmpad")
def apply_rmpad_stream(model: PreTrainedModel = None):
    if not isinstance(model, AeroRealtimeStreamForConditionalGeneration):
        raise TypeError("aero_realtime_stream model required")
    family_rmpad_fn(model.config.backbone_family)(model=model.language_model)
    from .stream_liger import aero_realtime_stream_lce_forward

    AeroRealtimeStreamForConditionalGeneration.forward = aero_realtime_stream_lce_forward


def _restore_merged_features(output, context):
    from ..aero_realtime_codec.sparse_vit_ops import _return_and_restore_order

    return _return_and_restore_order(
        output,
        input_splits=context["return_patch_input_splits"],
        output_splits=context["return_patch_output_splits"],
        send_order=context["send_order"],
        local_counts=context["local_counts"],
        scale=context["merge_scale"],
        group=context["group"],
        cp_group=context["cp_group"],
    )


@MONKEY_PATCHER.register("aero_realtime_stream", "vit_frame_parallel")
def apply_vit_frame_parallel_stream(model: PreTrainedModel = None):
    if not isinstance(model, AeroRealtimeStreamForConditionalGeneration):
        raise TypeError("aero_realtime_stream model required")

    import lmms_engine.parallel.process_group_manager as pgm
    from lmms_engine.parallel.vit_parallel.frame_parallel import wrap_vit_forward

    from ..aero_realtime_codec.sparse_vit_ops import input_dispatch

    manager = getattr(pgm, "process_group_manager", None)
    if manager is None or manager.dp_cp_world_size <= 1:
        return
    if getattr(AeroRealtimeStreamForConditionalGeneration.get_sparse_vision_features,
               "_stream_frame_parallel", False):
        return

    cp_group = manager.cp_group if manager.cp_world_size > 1 else None
    wrapped = wrap_vit_forward(
        input_dispatch=partial(
            input_dispatch,
            group=manager.dp_cp_group,
            cp_group=cp_group,
        ),
        orig_forward=AeroRealtimeStreamForConditionalGeneration.get_sparse_vision_features,
        output_dispatch=_restore_merged_features,
    )
    wrapped._stream_frame_parallel = True
    AeroRealtimeStreamForConditionalGeneration.get_sparse_vision_features = wrapped
