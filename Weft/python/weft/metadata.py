"""Serializable kernel declarations shared by compilation and GPU launch.

Dimension expressions are stored as trees, never evaluated as Python source.
The exported ABI uses one pointer per buffer and signed i64 for index scalars.
"""
from dataclasses import dataclass, field
from functools import cached_property
import json
from pathlib import Path

from .language.types import (BufferType, DType, DimExpr, constexpr_key,
                             constexpr_specialization_id, constexpr_symbol,
                             constexpr_variant_suffix, dimension_expr,
                             validate_constexpr_value)


def _encode(value):
    if isinstance(value, DimExpr):
        return {"op": value.op, "args": [_encode(x) for x in value.args]}
    return value


def _decode(value):
    if type(value) is int:
        return value
    if not isinstance(value, dict) or set(value) != {"op", "args"}:
        raise ValueError("invalid dimension expression in metadata")
    op, args = value["op"], value["args"]
    if not isinstance(args, list):
        raise ValueError("dimension expression args must be a list")
    if op == "symbol" and isinstance(args, list) and len(args) == 1:
        from .language.types import dim
        return dim(args[0])
    if op not in ("+", "-", "*", "//", "ceildiv") or len(args) != 2:
        raise ValueError("invalid dimension operator in metadata")
    return dimension_expr(op, *map(_decode, args))


def evaluate(value, dimensions):
    return value.evaluate(dimensions) if isinstance(value, DimExpr) else value


@dataclass(frozen=True)
class KernelArgument:
    name: str
    type: BufferType | DType

    def __post_init__(self):
        if not isinstance(self.type, BufferType) and self.type not in tuple(
                DType(name) for name in ("index", "i1", "f16", "bf16", "f32", "f64")):
            raise ValueError("kernel arguments require a supported buffer or scalar type")

    @property
    def abi(self):
        return "pointer" if isinstance(self.type, BufferType) else (
            "i64" if self.type.name == "index" else self.type.name)

    def to_dict(self):
        result = {"name": self.name, "abi": self.abi}
        if isinstance(self.type, BufferType):
            result.update(kind="buffer", dtype=self.type.dtype.name, space=self.type.space,
                          shape=[_encode(x) for x in self.type.shape],
                          strides=[_encode(x) for x in self.type.physical_strides],
                          role=self.type.role)
            if self.type.alignment is not None:
                result["alignment"] = self.type.alignment
        else:
            result.update(kind="scalar", dtype=self.type.name)
        return result

    @classmethod
    def from_dict(cls, data):
        dtype = DType(data["dtype"])
        if data["kind"] == "buffer":
            typ = BufferType(tuple(map(_decode, data["shape"])), dtype, data["space"],
                             tuple(map(_decode, data["strides"])), data.get("role"),
                             data.get("alignment"))
        elif data["kind"] == "scalar" and dtype.name in ("index", "i1", "f16", "bf16", "f32", "f64"):
            typ = dtype
        else:
            raise ValueError("unsupported kernel argument in metadata")
        result = cls(data["name"], typ)
        if result.abi != data["abi"]:
            raise ValueError(f"inconsistent ABI for {result.name}")
        return result


@dataclass(frozen=True)
class KernelMetadata:
    name: str
    arguments: tuple[KernelArgument, ...]
    grid: tuple
    block: tuple
    outputs: tuple[str, ...] = ()
    static_shared_bytes: int = 0
    dynamic_shared_bytes: int = 0
    gpu_arch: str | None = None
    constexprs: tuple[tuple[str, object], ...] = ()
    _constexpr_types: tuple[str, ...] = field(init=False, repr=False, compare=True)

    def __post_init__(self):
        if self.gpu_arch is not None and not isinstance(self.gpu_arch, str):
            raise ValueError("gpu_arch must be a target string")
        if any(type(n) is not int or not 0 <= n <= 0xffffffff
               for n in (self.static_shared_bytes, self.dynamic_shared_bytes)):
            raise ValueError("shared memory sizes must be nonnegative uint32 byte counts")
        names = [arg.name for arg in self.arguments]
        if not self.name.isidentifier() or any(not n.isidentifier() for n in names) or len(set(names)) != len(names):
            raise ValueError("kernel and argument names must be unique identifiers")
        if isinstance(self.constexprs, dict):
            object.__setattr__(self, "constexprs", tuple(self.constexprs.items()))
        else:
            object.__setattr__(self, "constexprs", tuple(tuple(pair) for pair in self.constexprs))
        constexpr_names = []
        constexpr_types = []
        for pair in self.constexprs:
            if len(pair) != 2 or not isinstance(pair[0], str) or not pair[0].isidentifier():
                raise ValueError("constexpr entries must be (identifier, value) pairs")
            key, val = pair
            validate_constexpr_value(key, val)
            constexpr_names.append(key)
            constexpr_types.append(type(val).__name__)
        if len(set(constexpr_names)) != len(constexpr_names) or set(constexpr_names) & set(names):
            raise ValueError("constexpr names must be unique and distinct from runtime arguments")
        object.__setattr__(self, "_constexpr_types", tuple(constexpr_types))
        if len(self.grid) != 3 or len(self.block) != 3:
            raise ValueError("grid and block must have three dimensions")
        if any(not isinstance(x, DimExpr) and (type(x) is not int or x <= 0) for x in self.grid):
            raise ValueError("grid dimensions must be positive integers or dimension expressions")
        if any(type(x) is not int or not 0 < x <= 0xffffffff for x in self.block):
            raise ValueError("block dimensions must be positive uint32 values")
        parameters = {arg.name: arg.type for arg in self.arguments}
        if (len(set(self.outputs)) != len(self.outputs) or
                any(not isinstance(parameters.get(name), BufferType) or
                    parameters[name].space != 1 for name in self.outputs)):
            raise ValueError("outputs must name distinct global buffer arguments")
        if any(parameters.get(name) != DType("index") for name in self.symbols):
            raise ValueError("dimensions must bind to same-named index arguments")

    @property
    def constexpr_map(self):
        return dict(self.constexprs)

    @cached_property
    def constexpr_key(self):
        return constexpr_key(self.constexprs)

    @cached_property
    def specialization_id(self):
        return constexpr_specialization_id(self.name, self.constexprs)

    @cached_property
    def variant_suffix(self):
        return constexpr_variant_suffix(self.constexprs)

    @cached_property
    def symbol(self):
        return constexpr_symbol(self.name, self.constexprs)

    @property
    def is_cuda(self):
        return self.gpu_arch.startswith("sm_") if self.gpu_arch else self.dynamic_shared_bytes > 0

    @cached_property
    def symbols(self):
        result = set()
        for value in self.grid:
            if isinstance(value, DimExpr):
                result.update(value.symbols)
        for arg in self.arguments:
            if isinstance(arg.type, BufferType):
                result.update(arg.type.symbols)
        return frozenset(result)

    def launch_config(self, **dimensions):
        missing = self.symbols - dimensions.keys()
        if missing:
            raise ValueError(f"missing runtime dimensions: {', '.join(sorted(missing))}")
        for name in self.symbols:
            if type(dimensions[name]) is not int or not 0 < dimensions[name] < 2**63:
                raise ValueError(f"dimension {name} must be a positive signed i64 integer")
        grid = [evaluate(x, dimensions) for x in self.grid]
        if any(type(x) is not int or not 0 < x <= 0xffffffff for x in grid):
            raise ValueError("grid dimensions must be positive uint32 values")
        for arg in self.arguments:
            if isinstance(arg.type, BufferType) and any(evaluate(x, dimensions) <= 0 for x in arg.type.shape):
                raise ValueError(f"buffer {arg.name} has a nonpositive runtime extent")
        return {"kernel": self.name, "gridDims": grid, "blockDims": list(self.block),
                "sharedMemBytes": self.dynamic_shared_bytes}

    def to_dict(self):
        result = {"version": 1, "kernel": self.name,
                  "arguments": [arg.to_dict() for arg in self.arguments],
                  "grid": [_encode(x) for x in self.grid], "block": list(self.block),
                  "outputs": list(self.outputs), "gpu_arch": self.gpu_arch,
                  "shared_memory": {"static_bytes": self.static_shared_bytes,
                                    "dynamic_bytes": self.dynamic_shared_bytes}}
        if self.constexprs:
            result["symbol"] = self.symbol
            result["constexprs"] = dict(self.constexprs)
            result["specialization_id"] = self.specialization_id
        return result

    @classmethod
    def from_dict(cls, data):
        if data.get("version") != 1:
            raise ValueError("unsupported kernel metadata version")
        shared = data.get("shared_memory", {})
        if not isinstance(shared, dict):
            raise ValueError("shared_memory must be an object")
        constexprs = data.get("constexprs", {})
        if not isinstance(constexprs, dict):
            raise ValueError("constexprs must be an object")
        metadata = cls(data["kernel"], tuple(map(KernelArgument.from_dict, data["arguments"])),
                       tuple(map(_decode, data["grid"])), tuple(data["block"]),
                       tuple(data.get("outputs", ())), shared.get("static_bytes", 0),
                       shared.get("dynamic_bytes", 0), data.get("gpu_arch"),
                       tuple(constexprs.items()))
        expected_symbol = data.get("symbol")
        if expected_symbol is not None and expected_symbol != metadata.symbol:
            raise ValueError(
                f"symbol mismatch: metadata has {expected_symbol!r}, "
                f"expected {metadata.symbol!r}")
        expected_id = data.get("specialization_id")
        if expected_id is not None and expected_id != metadata.specialization_id:
            raise ValueError(
                f"specialization_id mismatch: metadata has {expected_id!r}, "
                f"expected {metadata.specialization_id!r}")
        return metadata

    def write(self, path):
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return path

    @classmethod
    def read(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))
