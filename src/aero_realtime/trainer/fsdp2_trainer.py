# coding=utf-8
from __future__ import annotations

from loguru import logger
from lmms_engine.train.fsdp2 import fsdp2_trainer
from lmms_engine.train.fsdp2.fsdp2_trainer import FSDP2SFTTrainer
from lmms_engine.train.registry import TRAINER_REGISTER

from .tracking import SwanLabTracking


@TRAINER_REGISTER.register("aero_realtime_codec_fsdp2_trainer")
class AeroRealtimeCodecFSDP2Trainer(FSDP2SFTTrainer):
    def train(self, resume_from_checkpoint: bool = False):
        if "swanlab" not in self.args.report_to:
            return super().train(resume_from_checkpoint=resume_from_checkpoint)

        original_tracking = fsdp2_trainer.Tracking
        fsdp2_trainer.Tracking = SwanLabTracking
        state, error = None, None
        try:
            return super().train(resume_from_checkpoint=resume_from_checkpoint)
        except BaseException as exc:
            state = "aborted" if isinstance(exc, KeyboardInterrupt) else "crashed"
            error = str(exc)
            raise
        finally:
            fsdp2_trainer.Tracking = original_tracking
            tracking = getattr(self, "tracking", None)
            if isinstance(tracking, SwanLabTracking):
                tracking.finish(state=state, error=error)

    def prepare_model(self) -> None:
        fp8_config = getattr(self.args, "fp8_config", None)
        self._fp8_names = []
        self._fp8_all_gather = bool(fp8_config and fp8_config["all_gather"])
        if fp8_config is not None:
            from .fp8 import apply_fp8

            self._fp8_names = apply_fp8(self.model, fp8_config)
        super().prepare_model()
        input_embeddings = self.model.get_input_embeddings()
        if self.args.gradient_checkpointing and not any(
            parameter.requires_grad for parameter in input_embeddings.parameters()
        ):
            self.model.disable_input_require_grads()
        self._refresh_fp8_scales()
        compile_config = getattr(self.args, "compile_config", None)
        if compile_config is not None:
            from .compile import apply_compile

            apply_compile(self.model, compile_config)

    def _refresh_fp8_scales(self) -> None:
        if self._fp8_all_gather:
            from .fp8 import refresh_fp8_scales

            refresh_fp8_scales(self.model, self._fp8_names)

    def prepare_optimizer(self) -> None:
        super().prepare_optimizer()
        if self._fp8_all_gather:
            self._fp8_step_hook = self.optimizer.register_step_post_hook(
                lambda optimizer, args, kwargs: self._refresh_fp8_scales()
            )
            logger.info("FP8 all-gather scales refresh after optimizer updates")

    def load_checkpoints(self, output_path: str, step: int) -> None:
        super().load_checkpoints(output_path, step)
        self._refresh_fp8_scales()
