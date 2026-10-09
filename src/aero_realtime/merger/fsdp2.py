# coding=utf-8
"""FSDP2 merger for Aero Realtime Codec checkpoints.

Subclasses the engine's :class:`~lmms_engine.merger.fsdp2.FSDP2Merger`.
Importing this module registers the codec model with HF ``AutoConfig`` /
``AutoModelForCausalLM`` (via :func:`aero_realtime.integration.register_model_and_config`)
so that ``create_model_from_pretrained`` resolves ``aero_realtime_codec``
checkpoints without extra arguments.

Example:
    >>> from pathlib import Path
    >>> from aero_realtime.merger import AeroRealtimeCodecMerger
    >>> merger = AeroRealtimeCodecMerger()
    >>> merger.merge(Path("checkpoint-800"), Path("merged"))
"""

from __future__ import annotations

import shutil
from pathlib import Path

from accelerate import init_empty_weights
from lmms_engine.mapping_func import create_model_from_pretrained
from lmms_engine.merger.fsdp2 import FSDP2Merger
from transformers import AutoConfig, AutoProcessor

from ..integration import register_model_and_config

register_model_and_config()


class AeroRealtimeCodecMerger(FSDP2Merger):
    """FSDP2 merger preconfigured for ``aero_realtime_codec`` checkpoints.

    Overrides the engine's tail-copy so merging in place (no ``output_path``)
    writes into the resolved checkpoint directory instead of its parent and does
    not raise ``SameFileError`` on ``processor_config.json``.
    """

    def merge(
        self,
        checkpoint_path: Path,
        output_path: Path | None = None,
        model_cls: type | None = None,
        config: object | None = None,
        model_general_type: str | None = None,
    ) -> Path:
        checkpoint_path = self._resolve_checkpoint_path(checkpoint_path)

        if output_path is None:
            output_path = checkpoint_path

        shard_path = checkpoint_path / self._state_dict_dirname
        if not shard_path.exists():
            raise ValueError(f"Checkpoint type '{self.checkpoint_type}' not found at {shard_path}")

        if model_cls is None:
            model_cls = create_model_from_pretrained(checkpoint_path, model_general_type=model_general_type)
        if config is None:
            config = AutoConfig.from_pretrained(checkpoint_path)

        full_state_dict = self.consolidate(self.load_shards(checkpoint_path))

        with init_empty_weights():
            model = model_cls.from_config(config)
        model.load_state_dict(full_state_dict, assign=True)
        self.maybe_tie_weights(model, config, full_state_dict)

        processor = AutoProcessor.from_pretrained(checkpoint_path)
        processor.save_pretrained(output_path)
        config.save_pretrained(output_path)
        model.save_pretrained(output_path)
        for extra_file in ["processor_config.json"]:
            src = checkpoint_path / extra_file
            if src.exists():
                shutil.copy2(src, output_path / extra_file)
        return output_path
