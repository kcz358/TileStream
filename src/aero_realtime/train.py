# coding=utf-8
"""Training entry point for Aero Realtime Codec.

Imports the integration module (registering model/dataset/processor/parallel),
then delegates to the LMMs-Engine CLI.  Invoked as ``python -m aero_realtime.train``
or via the ``aero-realtime-train`` console script.
"""

from __future__ import annotations

import sys
from typing import Optional

from . import integration


def main(argv: Optional[list] = None) -> int:
    # Register before the engine resolves model/dataset/processor types.
    integration.register_all()

    from lmms_engine.launch import cli as engine_cli
    from .trainer.config import AeroTrainingArguments

    # Hydra reads --config-path/--config-name from sys.argv, so when called via
    # ``python -m aero_realtime.train ...`` leave argv untouched.
    if argv is not None:
        sys.argv = [sys.argv[0]] + list(argv)
    original_args = engine_cli.TrainingArguments
    engine_cli.TrainingArguments = AeroTrainingArguments
    try:
        engine_cli.main()
    finally:
        engine_cli.TrainingArguments = original_args
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
