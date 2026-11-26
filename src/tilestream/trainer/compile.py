import torch
from loguru import logger

from .config import matches_module


def apply_compile(model: torch.nn.Module, config: dict) -> list[str]:
    selected = {name: module for name, module in model.named_modules() if matches_module(name, config)}
    if not selected:
        raise ValueError("compile_config did not select any modules")
    for name in selected:
        if any(name != parent and (not parent or name.startswith(parent + ".")) for parent in selected):
            raise ValueError(f"compile_config selects both {name} and its parent")
    options = {key: value for key, value in config.items() if key not in ("include", "exclude")}
    for module in selected.values():
        module.compile(**options)
    logger.info(f"Compile enabled for {len(selected)} modules: {list(selected)}; options={options}")
    return list(selected)
