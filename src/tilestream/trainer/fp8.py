from dataclasses import replace

import torch
from loguru import logger
from torch.distributed.tensor import DTensor

from .config import matches_module


def apply_fp8(model: torch.nn.Module, config: dict) -> list[str]:
    from torchao.float8 import Float8LinearConfig, convert_to_float8_training

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        raise ValueError("FP8 training requires an NVIDIA GPU with compute capability >= 8.9")
    selected = {
        name: module for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and matches_module(name, config)
    }
    if not selected:
        raise ValueError("fp8_config did not select any Linear modules")
    for name, module in selected.items():
        if module.in_features % 16 or module.out_features % 16:
            raise ValueError(f"FP8 Linear {name} requires input/output features divisible by 16")
    recipe = replace(
        Float8LinearConfig.from_recipe_name(config["recipe"]),
        enable_fsdp_float8_all_gather=config["all_gather"],
        pad_inner_dim=config["pad_inner_dim"],
    )
    convert_to_float8_training(model, config=recipe, module_filter_fn=lambda module, name: name in selected)
    for name, original in selected.items():
        model.get_submodule(name).train(original.training)
    logger.info(f"FP8 converted {len(selected)} Linear modules: {list(selected)}; config={config}")
    return list(selected)


def refresh_fp8_scales(model: torch.nn.Module, names: list[str]) -> None:
    from torchao.float8 import precompute_float8_dynamic_scale_for_fsdp
    from torchao.float8.fsdp_utils import WeightWithDynamicFloat8CastTensor

    for name in names:
        weight = model.get_submodule(name).weight
        if not isinstance(weight, DTensor) or not isinstance(weight.to_local(), WeightWithDynamicFloat8CastTensor):
            raise RuntimeError(f"FSDP2 did not preserve the FP8 all-gather weight for {name}")
    precompute_float8_dynamic_scale_for_fsdp(model)
