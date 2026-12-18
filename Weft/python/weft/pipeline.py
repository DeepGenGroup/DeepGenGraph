"""JSON backend options and explicit, deterministic autotuning candidates."""
from dataclasses import dataclass, field
from itertools import product
import json
from pathlib import Path
import re

from .language.kernel import Kernel


def _object(value):
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    if not isinstance(value, dict) or set(value) - {"options", "environment"}:
        raise ValueError("pipeline JSON must contain only options and environment objects")
    if any(not isinstance(value.get(key, {}), dict) for key in ("options", "environment")):
        raise ValueError("options and environment must be objects")
    return value


@dataclass(frozen=True)
class PipelineConfig:
    options: dict = field(default_factory=dict)
    environment: dict = field(default_factory=lambda: {"WEFT_GM_TO_SHM_MODE": "legacy"})

    def __post_init__(self):
        # Stage routing and launch geometry belong to the compiler and DSL.
        reserved = {"input", "input_ir", "output", "emit", "threads", "block-warps"}
        for key, value in self.options.items():
            if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", key) or key in reserved:
                raise ValueError(f"pipeline cannot override compiler/DSL option {key!r}")
            if type(value) not in (str, int, bool) or "\x00" in str(value):
                raise ValueError(f"pipeline option {key} must be a string, integer or boolean")
        for key, value in self.environment.items():
            if not isinstance(key, str) or not re.fullmatch(r"WEFT_[A-Z0-9_]+", key) or not isinstance(value, str) or "\x00" in value:
                raise ValueError("pipeline environment supports string WEFT_* variables only")

    @classmethod
    def load(cls, value=None):
        if isinstance(value, cls):
            return value
        data = _object({} if value is None else value)
        return cls(dict(data.get("options", {})),
                   {"WEFT_GM_TO_SHM_MODE": "legacy", **data.get("environment", {})})

    def to_dict(self):
        return {"options": dict(self.options), "environment": dict(self.environment)}

    def flags(self, opt_level):
        options = {"pipeline": 0, "reorder": 1, "pack-shared": 1,
                   "wmma-layout": "3.3", "math": "strict",
                   "llvm-opt": 3 if opt_level == 3 else 0, **self.options}
        # Resolve after tuning overrides so changing math never leaves stale modes.
        if options["math"] == "approx":
            for key in ("mask-add-bypass", "local-reduce", "defer-lane-sum"):
                options.setdefault(key, "approx")
        return [f"--{key}={int(value) if isinstance(value, bool) else value}"
                for key, value in options.items()]


@dataclass(frozen=True)
class AutotuneSpec:
    space: object

    def configs(self, base=None):
        base, data = PipelineConfig.load(base), _object(self.space)
        entries = [(section, key, values) for section in ("options", "environment")
                   for key, values in data.get(section, {}).items()]
        for section, key, values in entries:
            if not isinstance(values, list) or not values:
                raise ValueError(f"autotune {section}.{key} must be a nonempty list")
        for values in product(*(entry[2] for entry in entries)):
            config = base.to_dict()
            for (section, key, _), value in zip(entries, values):
                config[section][key] = value
            yield PipelineConfig.load(config)


def autotune(space):
    """Attach a JSON search space: place this decorator above @kernel_global.

    compile_candidates() builds its Cartesian product. Timing and correctness
    checks remain with the caller; compilation alone never selects a winner.
    """
    def decorate(kernel):
        if not isinstance(kernel, Kernel):
            raise TypeError("@autotune must be placed above @kernel_global")
        kernel.autotune = AutotuneSpec(space)
        return kernel
    return decorate
