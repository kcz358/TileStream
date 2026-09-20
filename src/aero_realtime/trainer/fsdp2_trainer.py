# coding=utf-8
from __future__ import annotations

import lmms_engine.models.utils as model_utils
from lmms_engine.train.fsdp2.fsdp2_trainer import FSDP2SFTTrainer
from lmms_engine.train.registry import TRAINER_REGISTER

from ..models.aero_realtime_codec.flops import AeroRealtimeCodecFlopsCounter


@TRAINER_REGISTER.register("aero_realtime_codec_fsdp2_trainer")
class AeroRealtimeCodecFSDP2Trainer(FSDP2SFTTrainer):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        model_utils.flops_counter = AeroRealtimeCodecFlopsCounter(self.model.config)

    def prepare_model(self) -> None:
        super().prepare_model()
        input_embeddings = self.model.get_input_embeddings()
        if self.args.gradient_checkpointing and not any(
            parameter.requires_grad for parameter in input_embeddings.parameters()
        ):
            self.model.disable_input_require_grads()
