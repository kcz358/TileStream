from dataclasses import asdict, dataclass, field
from fnmatch import fnmatchcase

from lmms_engine.train.config import TrainingArguments


@dataclass
class FP8Config:
    include: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    recipe: str = "tensorwise"
    all_gather: bool = False
    pad_inner_dim: bool = True


@dataclass
class CompileConfig:
    include: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    dynamic: bool = True
    fullgraph: bool = False
    backend: str = "inductor"
    mode: str = "default"


def matches_module(name: str, config: dict) -> bool:
    return any(fnmatchcase(name, pattern) for pattern in config["include"]) and not any(
        fnmatchcase(name, pattern) for pattern in config["exclude"]
    )


@dataclass
class TileStreamTrainingArguments(TrainingArguments):
    fp8_config: dict | None = None
    compile_config: dict | None = None

    def __post_init__(self):
        for name, cls in (("fp8_config", FP8Config), ("compile_config", CompileConfig)):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, dict):
                raise ValueError(f"{name} must be a mapping or null")
            config = asdict(cls(**value))
            for key in ("include", "exclude"):
                patterns = config[key]
                if not isinstance(patterns, list) or any(not isinstance(p, str) or not p for p in patterns):
                    raise ValueError(f"{name}.{key} must be a list of nonempty glob patterns")
            if not config["include"]:
                raise ValueError(f"{name}.include must select at least one module")
            for key in (("all_gather", "pad_inner_dim") if name == "fp8_config" else ("dynamic", "fullgraph")):
                if not isinstance(config[key], bool):
                    raise ValueError(f"{name}.{key} must be a boolean")
            setattr(self, name, config)
        if self.fp8_config is not None:
            if self.fp8_config["recipe"] not in ("tensorwise", "rowwise", "rowwise_with_gw_hp"):
                raise ValueError("Unknown FP8 recipe")
            if self.fp8_config["all_gather"] and self.fp8_config["recipe"] != "tensorwise":
                raise ValueError("FP8 all-gather requires the tensorwise recipe")
            if self.fp8_config["all_gather"] and not self.fsdp2:
                raise ValueError("FP8 all-gather requires FSDP2")
        if self.compile_config is not None and (
            self.torch_compile or self.torch_compile_backend or self.torch_compile_mode
        ):
            raise ValueError("Use compile_config alone for local compilation")
        super().__post_init__()
