"""User-visible types and symbolic host-side shape expressions."""
from dataclasses import dataclass
import hashlib
import json
import math
import operator
import re


class _ConstExprType:
    """Marker annotation for compile-time constant kernel parameters."""

    def __repr__(self):
        return "constexpr"

    def __str__(self):
        return "constexpr"


constexpr = _ConstExprType()


def validate_constexpr_value(name, value):
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"constexpr parameter '{name}' must be a finite float")
        return value
    raise TypeError(
        f"constexpr parameter '{name}' must be bool, int, finite float, str, or None; "
        f"got {type(value).__name__}")


def constexpr_key(constexprs):
    """Type-preserving hashable key for specialization lookup (distinguishes bool from int)."""
    items = constexprs.items() if isinstance(constexprs, dict) else constexprs
    return tuple((name, type(value).__name__, value) for name, value in items)


def constexpr_specialization_id(kernel_name, constexprs):
    items = tuple(constexprs.items()) if isinstance(constexprs, dict) else tuple(constexprs)
    if not items:
        return ""
    payload = json.dumps(
        [kernel_name, [[k, type(v).__name__, v] for k, v in items]],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def constexpr_variant_suffix(constexprs):
    items = tuple(constexprs.items()) if isinstance(constexprs, dict) else tuple(constexprs)
    if not items:
        return ""
    parts = []
    for k, v in items:
        token = re.sub(r"[^A-Za-z0-9_]+", "_", str(v))
        parts.append(f"{k}_{token}")
    return "__".join(parts)


def constexpr_symbol(kernel_name, constexprs):
    """Return a valid, collision-free GPU entry symbol for a specialized kernel."""
    items = tuple(constexprs.items()) if isinstance(constexprs, dict) else tuple(constexprs)
    if not items:
        return kernel_name
    suffix = constexpr_variant_suffix(items)
    # bool ('True'/'False') and non-negative int ('0'/'1'/...) never collide.
    # For other types (negative int, float, str, None), append a short hash to avoid collisions.
    simple = all(type(v) is bool or (type(v) is int and v >= 0) for _, v in items)
    if simple:
        return f"{kernel_name}__{suffix}"
    return f"{kernel_name}__{suffix}__{constexpr_specialization_id(kernel_name, items)[:8]}"


@dataclass(frozen=True)
class DType:
    name: str

    def __str__(self):
        return self.name

    @property
    def is_float(self):
        return self.name in ("f16", "bf16", "f32", "f64")


f16, bf16, f32, f64 = (DType(n) for n in ("f16", "bf16", "f32", "f64"))
index, i1, i32 = DType("index"), DType("i1"), DType("i32")


@dataclass(frozen=True)
class DimExpr:
    op: str
    args: tuple

    def __add__(self, other):
        return dimension_expr("+", self, other)

    def __radd__(self, other):
        return dimension_expr("+", other, self)

    def __sub__(self, other):
        return dimension_expr("-", self, other)

    def __rsub__(self, other):
        return dimension_expr("-", other, self)

    def __mul__(self, other):
        return dimension_expr("*", self, other)

    def __rmul__(self, other):
        return dimension_expr("*", other, self)

    def __floordiv__(self, other):
        return dimension_expr("//", self, other)

    def __bool__(self):
        raise TypeError("a symbolic dimension has no Python truth value")

    @property
    def symbols(self):
        if self.op == "symbol":
            return frozenset(self.args)
        return frozenset().union(*(x.symbols for x in self.args if isinstance(x, DimExpr)))

    def evaluate(self, bindings):
        if self.op == "symbol":
            value = bindings[self.args[0]]
            if type(value) is not int:
                raise TypeError(f"dimension {self.args[0]} must be an integer")
            return value
        a, b = (x.evaluate(bindings) if isinstance(x, DimExpr) else x for x in self.args)
        if self.op in ("//", "ceildiv") and b <= 0:
            raise ValueError("dimension divisor must be positive")
        return {"+": operator.add, "-": operator.sub, "*": operator.mul,
                "//": operator.floordiv, "ceildiv": lambda x, y: -(-x // y)}[self.op](a, b)

    def __str__(self):
        if self.op == "symbol":
            return self.args[0]
        if self.op == "ceildiv":
            return f"ceildiv({self.args[0]}, {self.args[1]})"
        return f"({self.args[0]} {self.op} {self.args[1]})"


def dimension_expr(op, a, b):
    if not all(type(x) is int or isinstance(x, DimExpr) for x in (a, b)):
        raise TypeError("dimension expressions require integers or named dimensions")
    if op in ("//", "ceildiv") and type(b) is int and b <= 0:
        raise ValueError("dimension divisor must be positive")
    expr = DimExpr(op, (a, b))
    return expr.evaluate({}) if type(a) is int and type(b) is int else expr


def dim(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name):
        raise ValueError("dimension name must be a Python identifier")
    return DimExpr("symbol", (name,))


def cdiv(a, b):
    """Host shape expression, or a compiler-recognized runtime index operation."""
    return dimension_expr("ceildiv", a, b)


def _dtype(dtype, *, boolean=False):
    if not isinstance(dtype, DType) or not (dtype.is_float or boolean and dtype == i1):
        raise TypeError("expected a supported floating-point dtype" + (" or i1" if boolean else ""))


@dataclass(frozen=True)
class TileType:
    shape: tuple
    dtype: DType

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        _dtype(self.dtype, boolean=True)
        if len(self.shape) != 2 or any(type(x) is not int or x <= 0 for x in self.shape):
            raise ValueError("tile shape must contain exactly two positive static integers")

    def __str__(self):
        return f"tensor<{self.shape[0]}x{self.shape[1]}x{self.dtype}>"


@dataclass(frozen=True)
class BufferType:
    shape: tuple
    dtype: DType
    space: int = 1
    strides: tuple | None = None
    role: str | None = None
    alignment: int | None = None

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        if self.strides is not None:
            object.__setattr__(self, "strides", tuple(self.strides))
        # Scalar device parameters (e.g. a Philox seed) do not enter tile arithmetic.
        if not (self.space == 1 and self.dtype == i32 and self.shape == (1, 1)):
            _dtype(self.dtype)
        if self.space not in (1, 3):
            raise ValueError("buffer memory space must be global (1) or shared (3)")
        if len(self.shape) < 2 or any(not isinstance(x, DimExpr) and
                                    (type(x) is not int or x <= 0) for x in self.shape):
            raise ValueError("buffer shape requires rank >= 2 and positive integers or dimensions")
        if self.strides is not None and (len(self.strides) != len(self.shape) or any(
                type(x) is not int and not isinstance(x, DimExpr) for x in self.strides)):
            raise ValueError("strides must have one integer or dimension expression per axis")
        if self.alignment is not None:
            if self.space != 1:
                raise ValueError("alignment on buffer types is only valid for global_mem")
            if (type(self.alignment) is not int or not 0 < self.alignment < 2**63
                    or self.alignment & (self.alignment - 1)):
                raise ValueError("global_mem alignment must be a positive i64 power of two in bytes")
        if self.role not in (None, "q", "k", "v"):
            raise ValueError("buffer role must be q, k, v, or None")

    @property
    def symbols(self):
        return frozenset().union(*(x.symbols for x in self.shape + (self.strides or ())
                                   if isinstance(x, DimExpr)))

    @property
    def physical_strides(self):
        if self.strides is not None:
            return self.strides
        result, stride = [], 1
        for extent in reversed(self.shape):
            result.append(stride)
            stride = dimension_expr("*", extent, stride)
        return tuple(reversed(result))

    def __str__(self):
        shape = "x".join(str(x) if type(x) is int else "?" for x in self.shape)
        layout = ""
        if self.strides is not None:
            strides = ", ".join(str(x) if type(x) is int else "?" for x in self.strides)
            layout = f", strided<[{strides}]>"
        return f"memref<{shape}x{self.dtype}{layout}, {self.space}>"


class _TileFactory:
    def __getitem__(self, spec):
        shape, dtype = spec
        return TileType(tuple(shape), dtype)


class _BufferFactory:
    def __init__(self, space):
        self.space = space

    def __call__(self, shape, dtype, *, strides=None, role=None, alignment=None):
        return BufferType(tuple(shape), dtype, self.space,
                          None if strides is None else tuple(strides), role, alignment)

    def __getitem__(self, spec):
        shape, dtype = spec
        return self(shape, dtype)


tile = _TileFactory()
global_mem, shm = _BufferFactory(1), _BufferFactory(3)
