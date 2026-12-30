"""Restricted Python AST -> typed SSA -> registered WeftGraph MLIR.

This module does not eval/exec the kernel body, silently run unknown functions,
or lower to physical BlockIR. The AST visitor explicitly handles each feature.
"""
import ast
from dataclasses import dataclass
import math
import operator
import re
from pathlib import Path
import shutil
import struct
import subprocess
import types as python_types

from . import types as ty
from .ir import AffineExpr, Builder, Value, quote
from .kernel import Kernel
from .ops import Intrinsic


class CompileError(ValueError):
    pass


class GraphVerificationError(RuntimeError):
    pass


class GraphModule:
    def __init__(self, text, kernel, metadata, symbols):
        self.text, self.kernel = text, kernel
        self.metadata, self.symbols = metadata, frozenset(symbols)
        self.verified = False

    def __str__(self):
        return self.text

    def write(self, path):
        path = Path(path)
        path.write_text(self.text, encoding="utf-8")
        return path

    def verify(self, tool=None):
        if tool is None:
            local = Path(__file__).resolve().parents[3] / "build/src/test/WeftGraphOpt"
            tool = local if local.is_file() else shutil.which("WeftGraphOpt")
        if not tool:
            raise GraphVerificationError(
                "WeftGraphOpt not found; build it with 'cmake --build Weft/build "
                "--target WeftGraphOpt -j2', supply tool=..., or compile(verify=False)")
        try:
            result = subprocess.run([str(tool)], input=self.text, text=True,
                                    capture_output=True, timeout=60)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise GraphVerificationError(f"cannot run WeftGraph verifier: {exc}") from exc
        if result.returncode:
            raise GraphVerificationError(result.stderr)
        self.verified = True
        return self

    def launch_config(self, **bindings):
        missing = self.symbols - bindings.keys()
        if missing:
            raise ValueError(f"missing runtime dimensions: {', '.join(sorted(missing))}")
        for name in self.symbols:
            if type(bindings[name]) is not int or bindings[name] <= 0:
                raise ValueError(f"dimension {name} must be a positive integer")
        grid = [x.evaluate(bindings) if isinstance(x, ty.DimExpr) else x
                for x in self.kernel.options["grid"]]
        if any(type(x) is not int or x <= 0 for x in grid):
            raise ValueError("evaluated grid dimensions must be positive integers")
        for parameter in self.metadata["buffers"]:
            typ = parameter["type"]
            sizes = [x.evaluate(bindings) if isinstance(x, ty.DimExpr) else x for x in typ.shape]
            if any(x <= 0 for x in sizes):
                raise ValueError(f"buffer {parameter['name']} has a nonpositive runtime extent")
        return {"kernel": self.kernel.__name__, "gridDims": grid,
                "blockDims": list(self.kernel.options["block"])}


@dataclass
class IndexTriple:
    kind: str


@dataclass
class Minimum:
    values: tuple


@dataclass
class Maximum:
    values: tuple


@dataclass
class Lambda:
    node: ast.Lambda
    env: dict


@dataclass
class StaticRange:
    values: range
    hint: int | None


@dataclass
class Loop:
    iv: Value | None
    iter_args: tuple
    results: tuple
    active: bool = True
    yielded: bool = False
    automatic: bool = False


def compile(kernel, *, stage="graph_ir", verify=True, tool=None, locations=True, constexprs=None):
    """Compile a captured kernel to GraphIR; verification uses WeftGraphOpt."""
    if not isinstance(kernel, Kernel):
        raise TypeError("compile expects a @kernel_global definition")
    if stage != "graph_ir":
        raise ValueError("only stage='graph_ir' is implemented; BlockIR lowering is separate")
    if constexprs is not None:
        kernel = kernel.specialize(constexprs)
    module = Compiler(kernel, locations=locations).build()
    return module.verify(tool) if verify else module


class Compiler:
    def __init__(self, kernel, *, locations):
        self.kernel = kernel
        self.tree = kernel.ast
        self.builder = Builder(kernel, locations)
        self.globals = kernel.globals()
        self.env = {}
        self.parameters = {}
        self.arguments = {}
        self.loops = []
        self.static_pipeline = None
        self.next_group = 0
        self.in_mask = 0
        self.returned = False

    def error(self, message, node=None):
        node = node or self.builder.node
        line = self.kernel.first_line + getattr(node, "lineno", 1) - 1
        col = getattr(node, "col_offset", 0)
        source = self.kernel.source.splitlines()
        relative = getattr(node, "lineno", 1) - 1
        excerpt = source[relative] if relative < len(source) else ""
        raise CompileError(f"{self.kernel.filename}:{line}:{col + 1}: {message}\n"
                           f"  {excerpt}\n  {' ' * col}^")

    def resolve_parameters(self):
        """Resolve runtime ABI declarations and compile-time constexpr declarations."""
        from ..metadata import KernelArgument
        args = self.tree.args
        if args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs:
            self.error("kernel parameters must be positional named arguments", self.tree)
        if self.tree.returns and not (isinstance(self.tree.returns, ast.Constant)
                                      and self.tree.returns.value is None):
            self.error("a global kernel must return None", self.tree.returns)
        default_offset = len(args.args) - len(args.defaults)
        # Seed known constexpr bindings so later buffer/shape annotations may reference them.
        saved_env = dict(self.env)
        for name, value in getattr(self.kernel, "constexpr_bindings", {}).items():
            self.env[name] = value
        arguments = []
        constexpr_params = []
        try:
            for index_pos, arg in enumerate(args.args):
                if arg.annotation is None:
                    self.error(f"parameter {arg.arg} requires a buffer, scalar, or constexpr type", arg)
                default_node = args.defaults[index_pos - default_offset] if index_pos >= default_offset else None
                typ = self.annotation(arg.annotation)
                if typ is ty.constexpr:
                    if default_node is not None:
                        default_value = self.expr(default_node)
                        if isinstance(default_value, (Value, ty.DimExpr)):
                            self.error(f"constexpr default for '{arg.arg}' must be a compile-time constant",
                                       default_node)
                        ty.validate_constexpr_value(arg.arg, default_value)
                        constexpr_params.append((arg.arg, True, default_value))
                        self.env.setdefault(arg.arg, default_value)
                    else:
                        constexpr_params.append((arg.arg, False, None))
                    continue
                if default_node is not None:
                    self.error("only constexpr kernel parameters may have default values", arg)
                if not isinstance(typ, (ty.BufferType, ty.DType)):
                    self.error("kernel parameters must be buffers, scalars, or constexpr, not tiles", arg)
                if isinstance(typ, ty.DType) and typ not in (ty.index, ty.i1, ty.f16, ty.bf16, ty.f32, ty.f64):
                    self.error("unsupported scalar type", arg)
                arguments.append(KernelArgument(arg.arg, typ))
        finally:
            self.env = saved_env
        return tuple(arguments), tuple(constexpr_params)

    def resolve_signature(self):
        """Resolve input declarations without evaluating arbitrary annotations/body."""
        return self.resolve_parameters()[0]

    def resolve_constexprs(self):
        """Resolve all declared constexpr parameters using bindings and defaults."""
        _, constexpr_params = self.resolve_parameters()
        bindings = getattr(self.kernel, "constexpr_bindings", {})
        declared = {name for name, _, _ in constexpr_params}
        unknown = sorted(set(bindings) - declared)
        if unknown:
            self.error(f"unknown constexpr parameter(s): {', '.join(unknown)}", self.tree)
        resolved = []
        for name, has_default, default_value in constexpr_params:
            if name in bindings:
                value = ty.validate_constexpr_value(name, bindings[name])
            elif has_default:
                value = default_value
            else:
                self.error(f"missing value for constexpr parameter '{name}'", self.tree)
            resolved.append((name, value))
        return tuple(resolved)

    def signature(self):
        """Use Kernel.signature for both IR arguments and persisted launch metadata."""
        resolved_constexprs = self.resolve_constexprs()
        for name, value in resolved_constexprs:
            self.env[name] = value
        declarations = []
        for argument in self.kernel.signature:
            typ = argument.type
            self.parameters[argument.name] = typ
            name = "%" + argument.name
            affine = AffineExpr.variable(name) if typ == ty.index else None
            self.env[argument.name] = Value(name, typ, affine)
            self.arguments[argument.name] = self.env[argument.name]
            attrs = []
            if isinstance(typ, ty.BufferType):
                if typ.role:
                    attrs.append(f"weft.shared_role = {quote(typ.role)}")
                if typ.alignment is not None:
                    attrs.append(f"weft.base_alignment = {typ.alignment} : i64")
            suffix = " {" + ", ".join(attrs) + "}" if attrs else ""
            declarations.append(f"{name}: {typ}{suffix}")
        attributes, metadata, symbols = self.function_metadata()
        if resolved_constexprs:
            metadata["constexprs"] = dict(resolved_constexprs)
        return declarations, attributes, metadata, symbols

    def build(self):
        declarations, attributes, metadata, symbols = self.signature()
        self.statements(self.tree.body)
        if not self.returned:
            self.builder.line("return", location=True)
        resolved = metadata.get("constexprs", ())
        symbol = ty.constexpr_symbol(self.kernel.__name__, resolved)
        header = f"  func.func @{symbol}({', '.join(declarations)}) attributes {{{', '.join(attributes)}}} {{"
        text = "\n".join(["module {", header, *self.builder.lines, "  }", "}", ""])
        return GraphModule(text, self.kernel, metadata, symbols)

    def function_metadata(self):
        options = self.kernel.options
        symbols = set()
        for key in ("grid", "block"):
            values = options[key]
            if not isinstance(values, (tuple, list)) or len(values) != 3:
                self.error(f"{key} must contain three dimensions", self.tree)
            for value in values:
                if isinstance(value, ty.DimExpr) and key == "grid":
                    symbols.update(value.symbols)
                elif type(value) is not int or value <= 0:
                    self.error(f"{key} dimensions must be positive integers" +
                               (" or symbolic expressions" if key == "grid" else ""), self.tree)
        threads = math.prod(options["block"])
        if threads > 2**31 - 1:
            self.error("thread_num does not fit in i32", self.tree)
        attrs = [f"thread_num = {threads} : i32",
                 "weftgraph.block = array<i64: " + ", ".join(map(str, options["block"])) + ">",
                 "weftgraph.grid = [" + ", ".join(quote(x) for x in options["grid"]) + "]"]
        for key in ("query_tile", "attention_tiles", "block_warps"):
            value = options[key]
            if value is None:
                continue
            if key == "attention_tiles" and value is False:
                attrs.append("weft.disable_attention_tiling")
                continue
            if key == "query_tile":
                if type(value) is not int or value <= 0:
                    self.error("query_tile must be a positive integer", self.tree)
                attrs.append(f"weft.query_tile = {value} : i64")
            else:
                if not isinstance(value, (tuple, list)) or len(value) != 2 or any(
                        type(x) is not int or x <= 0 for x in value):
                    self.error(f"{key} must contain two positive integers", self.tree)
                attrs.append(f"weft.{key} = array<i64: {value[0]}, {value[1]}>")
        finite_scores = options.get("finite_scores", False)
        if type(finite_scores) is not bool:
            self.error("finite_scores must be a boolean", self.tree)
        if finite_scores:
            attrs.append("weft.finite_scores")
        budget = options.get("shm_max_budget")
        if budget is not None:
            if type(budget) is not int or not 0 <= budget < 2**63:
                self.error("shm_max_budget must be a nonnegative i64 integer (bytes)", self.tree)
            attrs.append(f"weft.shm_max_budget = {budget} : i64")
        buffers, bindings, sequence_args = [], [], []
        names = list(self.parameters)
        for position, (name, typ) in enumerate(self.parameters.items()):
            if not isinstance(typ, ty.BufferType):
                continue
            symbols.update(typ.symbols)
            buffers.append(dict(name=name, position=position, type=typ))
            shape = ", ".join(quote(x) for x in typ.shape)
            strides = ", ".join(quote(x) for x in typ.physical_strides)
            bindings.append(f"{{argument = {position} : i64, shape = [{shape}], strides = [{strides}]}}")
            dynamic = [x for x in typ.shape if isinstance(x, ty.DimExpr)]
            if len(dynamic) == 1 and dynamic[0].op == "symbol" and dynamic[0].args[0] in names:
                sequence_args.append(names.index(dynamic[0].args[0]))
            else:
                sequence_args.append(-1)
        for symbol in sorted(symbols):
            if self.parameters.get(symbol) != ty.index:
                self.error(f"dimension '{symbol}' must bind to a same-named fr.index parameter", self.tree)
        # Machine-readable expressions bind to argument positions, never SSA
        # names or Python source. The backend reconstructs each buffer descriptor
        # independently; rank, dtype, head counts and scalar order are unrestricted.
        def abi_expr(value):
            if type(value) is int:
                if not -(2**63) <= value < 2**63:
                    self.error("ABI shape/stride constants must fit in signed i64")
                return f"{value} : i64"
            if value.op == "symbol":
                return f"{{argument = {names.index(value.args[0])} : i64}}"
            return (f"{{op = {quote(value.op)}, operands = [" +
                    ", ".join(abi_expr(x) for x in value.args) + "]}")

        signature = []
        for name, typ in self.parameters.items():
            fields = [f"name = {quote(name)}", f"type = {typ}"]
            if isinstance(typ, ty.BufferType):
                fields += ["shape = [" + ", ".join(map(abi_expr, typ.shape)) + "]",
                           "strides = [" + ", ".join(map(abi_expr, typ.physical_strides)) + "]"]
            signature.append("{" + ", ".join(fields) + "}")
        attrs.append("weft.kernel_signature = [" + ", ".join(signature) + "]")
        if bindings:
            attrs.append("weftgraph.buffer_bindings = [" + ", ".join(bindings) + "]")
        if symbols:
            attrs.append("weftgraph.dim_args = {" + ", ".join(
                f"{name} = {names.index(name)} : i64" for name in sorted(symbols)) + "}")
        # Existing attention ABI consumers only accept this particular contract.
        if (len(names) == 6 and [b["position"] for b in buffers] == [0, 1, 2, 3]
                and sequence_args == [4, 5, 5, 4]
                and [b["type"].role for b in buffers[:3]] == ["q", "k", "v"]
                and all(len(b["type"].shape) == 4 and b["type"].space == 1 for b in buffers)
                and all(isinstance(b["type"].shape[axis], ty.DimExpr)
                        for b, axis in zip(buffers, (2, 3, 2, 2)))):
            attrs.append("weft.seq_len_args = array<i64: 4, 5, 5, 4>")
        return attrs, dict(buffers=buffers, dimension_args={n: names.index(n) for n in symbols}), symbols

    def annotation(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            parsed = ast.parse(node.value, mode="eval").body
            ast.copy_location(parsed, node)
            node = parsed
        return self.expr(node)

    def statements(self, nodes):
        for node in nodes:
            self.builder.node = node
            if self.returned or self.loops and self.loops[-1].yielded:
                self.error("statement after region terminator", node)
            try:
                self.statement(node)
            except CompileError:
                raise
            except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
                self.error(str(exc), node)

    def statement(self, node):
        if isinstance(node, ast.Assign):
            value = self.expr(node.value)
            for target in node.targets:
                self.assign(target, value)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            self.assign(node.target, self.binary_node(ast.BinOp(node.target, node.op, node.value)))
        elif isinstance(node, ast.AnnAssign):
            expected = self.annotation(node.annotation)
            if not isinstance(expected, (ty.TileType, ty.BufferType, ty.DType)):
                self.error("annotation must be a DSL type", node.annotation)
            if node.value is None:
                self.error("local annotations require an initializer", node)
            value = self.expr(node.value)
            if not isinstance(value, Value):
                value = self.as_value(value, expected if isinstance(expected, ty.DType) else None)
            if value.type != expected:
                self.error(f"annotation expects {expected}, inferred {value.type}; use an explicit cast", node)
            self.assign(node.target, value)
        elif isinstance(node, ast.Expr):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return
            self.expr(node.value)
        elif isinstance(node, ast.With):
            self.loop(node)
        elif isinstance(node, ast.For):
            if node.orelse or not isinstance(node.target, ast.Name):
                self.error("DSL loops require a name target and no for-else", node)
            if isinstance(node.iter, ast.Call):
                callee = self.expr(node.iter.func)
                if isinstance(callee, Intrinsic) and callee.name == "PipelinedFor":
                    self.loop(node, callee)
                    return
            loop = self.expr(node.iter)
            if not isinstance(loop, StaticRange):
                self.error("for requires fr.static_range or fr.PipelinedFor", node)
            self.unroll(node, loop)
        elif isinstance(node, ast.Return):
            if self.loops or self.in_mask or node.value is not None and not (
                    isinstance(node.value, ast.Constant) and node.value.value is None):
                self.error("global kernels only support a final return without a value", node)
            self.builder.line("return", location=True)
            self.returned = True
        elif isinstance(node, ast.Pass):
            return
        elif isinstance(node, ast.If):
            condition = self.expr(node.test)
            if isinstance(condition, (Value, ty.DimExpr)):
                self.error("runtime 'if' statements are not supported; use fr.if_value", node)
            self.statements(node.body if bool(condition) else node.orelse)
        else:
            self.error(f"unsupported statement {type(node).__name__}; use explicit DSL control flow", node)

    def assign(self, target, value):
        if isinstance(target, ast.Name):
            self.env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, IndexTriple):
                value = tuple(self.index_builtin(value.kind, axis) for axis in "xyz")
            if not isinstance(value, (tuple, list)) or len(value) != len(target.elts):
                self.error("unpacking requires matching result counts", target)
            for name, item in zip(target.elts, value):
                self.assign(name, item)
        else:
            self.error("only names and tuple/list unpacking can be assigned", target)

    def expr(self, node):
        previous = self.builder.node
        self.builder.node = node
        try:
            return self.expression(node)
        except CompileError:
            raise
        except (ValueError, TypeError, KeyError, IndexError, OverflowError, ZeroDivisionError) as exc:
            self.error(str(exc), node)
        finally:
            self.builder.node = previous

    def expression(self, node):
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.env:
                return self.env[node.id]
            if node.id in self.globals:
                return self.globals[node.id]
            if node.id in ("float", "int", "bool"):
                return {"float": float, "int": int, "bool": bool}[node.id]
            self.error(f"unknown or out-of-scope name '{node.id}'", node)
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(self.expr(x) for x in node.elts)
        if isinstance(node, ast.Attribute):
            value = self.expr(node.value)
            if isinstance(value, python_types.ModuleType) and value.__name__ in (
                    "weft.language", "weft.language.types", "weft.language.ops", "weft"):
                if node.attr.startswith("__"):
                    self.error("private Python module attributes are not DSL expressions", node)
                return getattr(value, node.attr)
            if isinstance(value, IndexTriple) and node.attr in "xyz" and len(node.attr) == 1:
                return self.index_builtin(value.kind, node.attr)
            if isinstance(value, Loop) and node.attr in ("iv", "iter_args", "results"):
                if (node.attr == "results") == value.active:
                    self.error("loop results are available after the loop; iv/iter_args only inside it", node)
                return getattr(value, node.attr)
            if isinstance(value, Value) and isinstance(value.type, (ty.BufferType, ty.TileType)):
                if node.attr == "dtype":
                    return value.type.dtype
                if node.attr == "shape":
                    return value.type.shape
            self.error(f"unsupported DSL attribute '{node.attr}'", node)
        if isinstance(node, ast.Subscript):
            value, item = self.expr(node.value), self.expr(node.slice)
            if value is ty.tile or value is ty.global_mem or value is ty.shm:
                return value[item]
            if isinstance(value, (tuple, list)) and type(item) is int:
                return value[item]
            self.error("subscripts support type declarations and static tuple indexing only", node)
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.Lambda):
            return Lambda(node, dict(self.env))
        if isinstance(node, ast.BinOp):
            return self.binary_node(node)
        if isinstance(node, ast.UnaryOp):
            value = self.expr(node.operand)
            if isinstance(node.op, ast.USub):
                return self.binary("sub", 0, value) if isinstance(value, Value) else -value
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, (ast.Not, ast.Invert)):
                if isinstance(value, Value):
                    value = self.as_value(value, ty.i1)
                    one = self.constant(True, ty.i1)
                    return self.builder.operation(f"arith.xori {value}, {one} : i1", (ty.i1,))
                return not value if isinstance(node.op, ast.Not) else ~value
            self.error("unsupported unary operator", node)
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                self.error("chained comparisons are not supported; combine comparisons with &", node)
            lhs, rhs = self.expr(node.left), self.expr(node.comparators[0])
            ops = {ast.Lt: "slt", ast.LtE: "sle", ast.Gt: "sgt", ast.GtE: "sge",
                   ast.Eq: "eq", ast.NotEq: "ne"}
            if type(node.ops[0]) not in ops:
                self.error("unsupported comparison", node)
            if not isinstance(lhs, (Value, ty.DimExpr)) and not isinstance(rhs, (Value, ty.DimExpr)):
                return {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
                        ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}[type(node.ops[0])](lhs, rhs)
            return self.compare(ops[type(node.ops[0])], lhs, rhs)
        if isinstance(node, ast.BoolOp):
            for child in node.values:
                value = self.expr(child)
                if isinstance(value, (Value, ty.DimExpr)):
                    self.error("runtime and/or is not supported; use &/| on i1 values", node)
                if isinstance(node.op, ast.And) and not value or isinstance(node.op, ast.Or) and value:
                    return value
            return value
        if isinstance(node, ast.IfExp):
            return self.if_expression(node.test, node.body, node.orelse)
        self.error(f"unsupported expression {type(node).__name__}", node)

    def call(self, node):
        callee = self.expr(node.func)
        if any(k.arg is None for k in node.keywords) or any(isinstance(x, ast.Starred) for x in node.args):
            self.error("argument expansion is not supported in DSL calls", node)
        if isinstance(callee, Intrinsic):
            bound = callee.signature.bind(*node.args, **{k.arg: k.value for k in node.keywords})
            bound.apply_defaults()
            if callee.name == "if_value":
                return self.if_expression(bound.arguments["condition"], bound.arguments["then"],
                                          bound.arguments["else_"])
            if callee.name == "PipelinedFor":
                self.error("PipelinedFor must be used in a for statement", node)
            if callee.name == "affine_for":
                self.error("fr.affine_for must be used in a with statement", node)
            arguments = {k: (tuple(self.expr(x) for x in v) if isinstance(v, tuple)
                              else self.expr(v) if isinstance(v, ast.AST) else v)
                         for k, v in bound.arguments.items()}
            return self.intrinsic(callee.name, arguments)
        args = [self.expr(x) for x in node.args]
        kwargs = {k.arg: self.expr(k.value) for k in node.keywords}
        if callee is ty.cdiv:
            if kwargs or len(args) != 2:
                self.error("cdiv expects two positional arguments", node)
            return self.binary("ceildiv", *args) if any(isinstance(x, Value) for x in args) else ty.cdiv(*args)
        if callee is ty.dim or callee is ty.global_mem or callee is ty.shm:
            if any(isinstance(x, Value) for x in args):
                self.error("type declarations require compile-time shapes or named dimensions", node)
            return callee(*args, **kwargs)
        if callee in (float, int, bool):
            if kwargs or len(args) != 1 or isinstance(args[0], (Value, ty.DimExpr)):
                self.error("Python scalar constructors only accept compile-time literals", node)
            return callee(*args)
        self.error("calling arbitrary Python functions is unsupported; use a DSL intrinsic", node)

    def constant(self, value, dtype):
        if not isinstance(dtype, ty.DType):
            self.error("constant expects a scalar dtype; use full/zeros for tiles")
        if dtype == ty.index:
            if type(value) is not int or not -(2**63) <= value < 2**63:
                self.error("index constant must be an integer representable in 64 bits")
            literal = str(value)
        elif dtype == ty.i1:
            if type(value) not in (bool, int) or value not in (0, 1):
                self.error("i1 constant must be True, False, 0 or 1")
            literal = "true" if value else "false"
        elif dtype.is_float:
            if type(value) not in (int, float):
                self.error("floating-point constant must be a numeric literal")
            value = float(value)
            if dtype == ty.bf16:
                bits = int.from_bytes(struct.pack(">f", value), "big")
                if math.isnan(value):
                    bits = 0x7FC00000
                elif not math.isinf(value):
                    bits += 0x7FFF + ((bits >> 16) & 1)
                literal = f"0x{(bits >> 16) & 0xFFFF:04X}"
            else:
                fmt = {ty.f16: ">e", ty.f32: ">f", ty.f64: ">d"}[dtype]
                literal = "0x" + struct.pack(fmt, value).hex().upper()
        else:
            self.error(f"unsupported scalar dtype {dtype}")
        affine = AffineExpr.constant(value) if dtype == ty.index else None
        return self.builder.operation(f"arith.constant {literal} : {dtype}", (dtype,), affine=affine)

    def resolve_dimension(self, expr):
        if type(expr) is int:
            return expr
        if expr.op == "symbol":
            name = expr.args[0]
            if name not in self.arguments or self.arguments[name].type != ty.index:
                self.error(f"unbound runtime dimension '{name}'")
            return self.arguments[name]
        a, b = (self.resolve_dimension(x) if isinstance(x, ty.DimExpr) else x for x in expr.args)
        return self.binary({"+": "add", "-": "sub", "*": "mul", "//": "floordiv",
                            "ceildiv": "ceildiv"}[expr.op], a, b)

    def as_value(self, value, expected=None):
        if isinstance(value, ty.DimExpr):
            value = self.resolve_dimension(value)
        if isinstance(value, Value):
            if expected is not None and value.type != expected:
                self.error(f"expected {expected}, got {value.type}; use an explicit cast")
            return value
        if type(value) in (bool, int, float):
            dtype = expected or (ty.i1 if type(value) is bool else ty.index if type(value) is int else ty.f32)
            return self.constant(value, dtype)
        self.error(f"expected an SSA value or numeric literal, got {type(value).__name__}")

    def tile_value(self, value, *, floating=True):
        value = self.as_value(value)
        if not isinstance(value.type, ty.TileType) or floating and not value.type.dtype.is_float:
            self.error("expected a floating-point tile; use fr.load to read a buffer")
        return value

    def buffer_value(self, value):
        if not isinstance(value, Value) or not isinstance(value.type, ty.BufferType):
            self.error("expected a global/shared buffer, not a tile")
        return value

    @staticmethod
    def element_type(value):
        return value.type.dtype if isinstance(value.type, ty.TileType) else value.type

    def pair(self, lhs, rhs):
        if isinstance(lhs, ty.DimExpr):
            lhs = self.resolve_dimension(lhs)
        if isinstance(rhs, ty.DimExpr):
            rhs = self.resolve_dimension(rhs)
        hint = next((self.element_type(x) for x in (lhs, rhs) if isinstance(x, Value)), None)
        left = self.as_value(lhs, None if isinstance(lhs, Value) else hint)
        right = self.as_value(rhs, None if isinstance(rhs, Value) else hint or self.element_type(left))
        return left, right

    def binary_node(self, node):
        ops = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div",
               ast.FloorDiv: "floordiv", ast.Mod: "mod", ast.BitOr: "or", ast.BitAnd: "and",
               ast.LShift: "lshift", ast.RShift: "rshift"}
        if type(node.op) not in ops:
            self.error("unsupported arithmetic operator", node)
        return self.binary(ops[type(node.op)], self.expr(node.left), self.expr(node.right))

    def _with_top_level_symbol(self, value):
        if value.type == ty.index and value.affine is None and not self.loops and not self.in_mask:
            return Value(value.name, ty.index, AffineExpr.variable(value.name), value.producer)
        return value

    def binary(self, op, lhs, rhs):
        if op == "add" and isinstance(lhs, tuple) and isinstance(rhs, tuple):
            return lhs + rhs
        if any(isinstance(x, Value) and isinstance(x.type, ty.BufferType) for x in (lhs, rhs)):
            self.error("buffer arithmetic is not allowed; use fr.load first")
        if not isinstance(lhs, (Value, ty.DimExpr)) and not isinstance(rhs, (Value, ty.DimExpr)):
            if type(lhs) not in (int, float, bool) or type(rhs) not in (int, float, bool):
                self.error("arithmetic requires numeric operands")
            return {"add": operator.add, "sub": operator.sub, "mul": operator.mul,
                    "div": operator.truediv, "floordiv": operator.floordiv,
                    "udiv": operator.floordiv, "mod": operator.mod,
                    "lshift": operator.lshift, "rshift": operator.rshift,
                    "ceildiv": lambda a, b: -(-a // b), "or": operator.or_,
                    "and": operator.and_, "max": max, "min": min, "umin": min}[op](lhs, rhs)
        lhs, rhs = self.pair(lhs, rhs)
        dtype = self.element_type(lhs)
        if dtype != self.element_type(rhs):
            self.error("arithmetic element types must match; use an explicit cast")
        if isinstance(lhs.type, ty.TileType) or isinstance(rhs.type, ty.TileType):
            if not dtype.is_float or op not in ("add", "sub", "mul", "div", "max"):
                self.error("unsupported tile arithmetic operation")
            a = lhs.type.shape if isinstance(lhs.type, ty.TileType) else (1, 1)
            b = rhs.type.shape if isinstance(rhs.type, ty.TileType) else (1, 1)
            if any(x != y and x != 1 and y != 1 for x, y in zip(a, b)):
                self.error(f"incompatible broadcast shapes {a} and {b}")
            shape = tuple(max(x, y) for x, y in zip(a, b))
            return self.builder.typed(f"weftgraph.{op}", (lhs, rhs), (ty.TileType(shape, dtype),))
        if dtype == ty.i1:
            if op not in ("and", "or"):
                self.error("i1 supports only &/| in binary expressions")
            return self.builder.operation(f"arith.{op}i {lhs}, {rhs} : i1", (ty.i1,))
        if dtype.is_float:
            if op not in ("add", "sub", "mul", "div", "max", "min"):
                self.error("unsupported floating-point scalar operation")
            name = "maximumf" if op == "max" else "minimumf" if op == "min" else op + "f"
            return self.builder.operation(f"arith.{name} {lhs}, {rhs} : {dtype}", (dtype,))
        if dtype == ty.index and op in ("and", "or", "lshift", "rshift"):
            # Bitwise/shift index arithmetic is useful for bounded offsets and power-of-two grouping.
            # Top-level results remain valid affine loop symbols; loop-dependent
            # bitwise expressions are not affine.
            inst = {"and": "andi", "or": "ori", "lshift": "shli", "rshift": "shrui"}[op]
            result = self.builder.operation(f"arith.{inst} {lhs}, {rhs} : index", (ty.index,))
            return self._with_top_level_symbol(result)
        if dtype != ty.index or op not in ("add", "sub", "mul", "floordiv", "udiv", "ceildiv", "mod", "max", "min", "umin"):
            self.error("unsupported index operation; use //, %, fr.udiv or fr.cdiv for integer division")
        a, b = lhs.affine, rhs.affine
        affine = None
        if op in ("floordiv", "udiv", "ceildiv", "mod") and b and b.op == "constant" and b.args[0] <= 0:
            self.error("index division requires a positive constant divisor")
        if a is not None and b is not None:
            if op in ("add", "sub") or op == "mul" and "constant" in (a.op, b.op) or (
                    op in ("floordiv", "udiv", "ceildiv", "mod") and b.op == "constant"):
                affine = AffineExpr({"add": "+", "sub": "-", "mul": "*",
                                     "floordiv": "floordiv", "udiv": "floordiv",
                                     "ceildiv": "ceildiv", "mod": "mod"}[op], (a, b))
        name = {"add": "addi", "sub": "subi", "mul": "muli", "floordiv": "floordivsi",
                "udiv": "divui", "ceildiv": "ceildivsi", "mod": "remui", "max": "maxsi",
                "min": "minsi", "umin": "minui"}[op]
        result = self.builder.operation(f"arith.{name} {lhs}, {rhs} : index", (ty.index,), affine=affine)
        return self._with_top_level_symbol(result)

    def compare(self, predicate, lhs, rhs):
        lhs, rhs = self.pair(lhs, rhs)
        if lhs.type != ty.index or rhs.type != ty.index:
            self.error("index comparisons require fr.index operands")
        return self.builder.operation(f"arith.cmpi {predicate}, {lhs}, {rhs} : index", (ty.i1,))

    def index_builtin(self, kind, axis):
        names = {"_BlockIdx": "block_id", "_ThreadIdx": "thread_id",
                 "_BlockDim": "block_dim", "_GridDim": "grid_dim"}
        value = self.builder.operation(f"gpu.{names[kind]} {axis}", (ty.index,))
        return Value(value.name, ty.index, AffineExpr.variable(value.name), value.producer)

    def intrinsic(self, name, a):
        if self.in_mask and name in ("load", "load_u32", "store", "alloc_buffer", "yield_"):
            self.error("mask body must be memory-effect-free and cannot yield loop state")
        if name in ("_BlockIdx", "_ThreadIdx", "_BlockDim", "_GridDim"):
            return IndexTriple(name)
        if name == "constant":
            return self.constant(a["value"], a["dtype"])
        if name == "static_range":
            start, stop, step = a["start"], a["stop"], a["step"]
            if stop is None:
                start, stop = 0, start
            if any(type(v) is not int for v in (start, stop, step)) or step == 0:
                self.error("static_range requires compile-time integer bounds and a nonzero step")
            hint = a["pipeline_hint"]
            if hint is not None and (type(hint) is not int or hint != 2):
                self.error("static_range pipeline_hint currently supports only the integer 2")
            return StaticRange(range(start, stop, step), hint)
        if name == "to_register":
            value = self.tile_value(a["value"])
            return self.builder.operation(f"weftgraph.to_register {value} : {value.type}", (value.type,))
        if name in ("zeros", "full"):
            typ = ty.TileType(tuple(a["shape"]), a["dtype"])
            if not typ.dtype.is_float:
                self.error("full/zeros currently require a floating-point tile")
            value = self.as_value(0.0 if name == "zeros" else a["value"], typ.dtype)
            return self.builder.typed("weftgraph.full", (value,), (typ,))
        if name in ("add", "sub", "mul", "div", "max", "min", "umin", "udiv"):
            return self.binary(name, a["lhs"], a["rhs"])
        if name == "in_bounds":
            limit_minus_one = self.binary("sub", a["limit"], 1)
            return self.binary("umin", a["value"], limit_minus_one)
        if name == "select":
            cond = a["condition"]
            if not isinstance(cond, (Value, ty.DimExpr)):
                return a["then"] if bool(cond) else a["else_"]
            cond = self.as_value(cond, ty.i1)
            then_v, else_v = self.pair(a["then"], a["else_"])
            if not isinstance(then_v.type, ty.DType) or then_v.type != else_v.type:
                self.error("select requires matching scalar types")
            result = self.builder.operation(
                f"arith.select {cond}, {then_v}, {else_v} : {then_v.type}", (then_v.type,))
            return self._with_top_level_symbol(result)
        if name in ("ule", "ult", "uge", "ugt"):
            return self.compare(name, a["lhs"], a["rhs"])
        if name == "cast":
            value = self.as_value(a["value"])
            dtype = a["dtype"]
            if not isinstance(dtype, ty.DType) or not dtype.is_float:
                self.error("cast expects a floating-point dtype, not a storage type")
            if isinstance(value.type, ty.BufferType) or not self.element_type(value).is_float:
                self.error("cast requires a floating-point scalar or tile")
            result = ty.TileType(value.type.shape, dtype) if isinstance(value.type, ty.TileType) else dtype
            return self.builder.typed("weftgraph.cast", (value,), (result,))
        if name in ("exp2", "log2", "rsqrt"):
            value = self.tile_value(a["value"])
            return self.builder.operation(f"weftgraph.{name} {value} : {value.type}", (value.type,))
        if name == "reduce":
            value = self.tile_value(a["value"])
            axis, kind = a["axis"], a["kind"]
            if type(axis) is not int or axis not in (0, 1) or kind not in ("max", "add"):
                self.error("reduce requires axis=0/1 and kind='max'/'add'")
            shape = list(value.type.shape)
            shape[axis] = 1
            return self.builder.typed("weftgraph.reduce", (value,), (ty.TileType(tuple(shape), value.type.dtype),),
                                      f"{{axis = {axis} : i64, kind = {quote(kind)}}}")
        if name in ("gemm", "matmul"):
            return self.gemm(a, shorthand=name == "matmul")
        if name == "online_softmax":
            scores, total, maximum, acc = (self.tile_value(a[k]) for k in (
                "scores", "prev_sum", "prev_max", "prev_acc"))
            row = ty.TileType((scores.type.shape[0], 1), ty.f32)
            if any(v.type.dtype != ty.f32 for v in (scores, total, maximum, acc)):
                self.error("online_softmax requires f32 tiles")
            if total.type != row or maximum.type != row or acc.type.shape[0] != scores.type.shape[0]:
                self.error("online_softmax expects scores[BM,BN], sum/max[BM,1], acc[BM,D]")
            if type(a["axis"]) is not int or a["axis"] != 1 or a["exp_mode"] != "exp2-v1":
                self.error("online_softmax requires axis=1 and exp_mode='exp2-v1'")
            return self.builder.typed("weftgraph.online_softmax", (scores, total, maximum, acc),
                                      (scores.type, row, row, acc.type))
        if name == "mem_mask":
            if len(a["starts"]) != 2 or len(a["limits"]) != 2:
                self.error("mem_mask starts and limits must each have two indices")
            result = ty.TileType(tuple(a["shape"]), ty.i1)
            indices = [self.as_value(x, ty.index) for x in a["starts"] + a["limits"]]
            return self.builder.operation(f"weftgraph.mem_mask({', '.join(map(str, indices))}) : {result}",
                                          (result,), producer="weftgraph.mem_mask")
        if name == "load_u32":
            src = self.buffer_value(a["source"])
            if src.type.dtype != ty.i32 or src.type.space != 1 or src.type.shape != (1, 1):
                self.error("load_u32 requires a 1x1 global i32 buffer")
            zero = self.constant(0, ty.index)
            word = self.builder.operation(f"memref.load {src}[{zero}, {zero}] : {src.type}", (ty.i32,))
            return self.builder.operation(f"arith.index_castui {word} : i32 to index", (ty.index,))
        if name == "dropout_scale":
            return self.dropout_scale(**a)
        if name == "mask":
            return self.mask(a)
        if name in ("load", "store"):
            return self.io(name, a)
        if name == "alloc_buffer":
            typ, alignment = a["buffer_type"], a["alignment"]
            if (not isinstance(typ, ty.BufferType) or typ.space != 3 or typ.strides is not None
                    or any(type(x) is not int for x in typ.shape)):
                self.error("alloc_buffer requires static identity-layout fr.shm storage")
            if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1) or alignment >= 2**63:
                self.error("shared alignment must be a positive i64 power of two")
            return self.builder.operation(f"weftgraph.alloc_shm {{alignment = {alignment} : i64}} : {typ}", (typ,))
        if name in ("minimum", "maximum"):
            if not a["values"]:
                self.error(f"{name} requires at least one bound")
            return (Minimum if name == "minimum" else Maximum)(a["values"])
        if name == "yield_":
            if not self.loops:
                self.error("fr.yield_ is only valid inside fr.affine_for")
            frame = self.loops[-1]
            if frame.automatic:
                self.error("PipelinedFor yields state automatically; remove yield_")
            values = tuple(self.as_value(v) for v in a["values"])
            self.emit_yield(frame, values)
            return None
        self.error(f"unsupported intrinsic fr.{name}")

    def emit_yield(self, frame, values):
        if tuple(v.type for v in values) != tuple(v.type for v in frame.iter_args):
            self.error("yield count and types must match loop iter_args")
        operands = ", ".join(map(str, values))
        types = ", ".join(str(v.type) for v in values)
        self.builder.line("affine.yield" + (f" {operands} : {types}" if values else ""), location=True)
        frame.yielded = True

    def gemm(self, a, shorthand=False):
        lhs, rhs = self.tile_value(a["lhs"]), self.tile_value(a["rhs"])
        trans_a, trans_b = (False, False) if shorthand else (a["transA"], a["transB"])
        if type(trans_a) is not bool or type(trans_b) is not bool:
            self.error("GEMM transpose flags must be compile-time booleans")
        if lhs.type.dtype != rhs.type.dtype:
            self.error("GEMM lhs/rhs element types must match")
        m, k = lhs.type.shape[::-1] if trans_a else lhs.type.shape
        rk, n = rhs.type.shape[::-1] if trans_b else rhs.type.shape
        if k != rk:
            self.error(f"GEMM contracting dimensions do not match: {k} versus {rk}")
        if shorthand:
            dtype = a["acc_dtype"] or ty.f32
            result = ty.TileType((m, n), dtype)
        else:
            acc = self.tile_value(a["accumulator"])
            result, dtype = acc.type, acc.type.dtype
            if result.shape != (m, n):
                self.error("GEMM accumulator shape must match the matrix product")
        allowed = {ty.f16: (ty.f16, ty.f32, ty.f64), ty.bf16: (ty.bf16, ty.f32, ty.f64),
                   ty.f32: (ty.f32, ty.f64), ty.f64: (ty.f64,)}
        if dtype not in allowed[lhs.type.dtype]:
            self.error("GEMM accumulation type must represent the input floating-point type")
        if shorthand:
            return self.builder.typed("weftgraph.matmul", (lhs, rhs), (result,))
        attrs = f"{{transA = {str(trans_a).lower()}, transB = {str(trans_b).lower()}}}"
        return self.builder.typed("weftgraph.gemm", (lhs, rhs, acc), (result,), attrs)

    def io(self, name, a):
        buffer = self.buffer_value(a["source" if name == "load" else "destination"])
        if len(a["starts"]) != len(buffer.type.shape):
            self.error("load/store requires one start per buffer dimension")
        starts = [self.as_value(v, ty.index) for v in a["starts"]]
        if name == "load":
            typ = ty.TileType(tuple(a["shape"]), buffer.type.dtype)
        else:
            value = self.tile_value(a["value"])
            typ = value.type
            if typ.dtype != buffer.type.dtype:
                self.error("store buffer/tile element types must match; use fr.cast")
        mask = a["mask"]
        mask_text = ""
        if mask is not None:
            if not isinstance(mask, Value) or mask.type != ty.TileType(typ.shape, ty.i1):
                self.error("memory mask shape must match the tile")
            if mask.producer != "weftgraph.mem_mask":
                self.error("load/store mask must come directly from fr.mem_mask")
            mask_text = f" mask {mask} : {mask.type}"
        access = f"{buffer}[{', '.join(map(str, starts))}]"
        if name == "load":
            if (mask is None) != (a["other"] is None):
                self.error("masked load requires other; unmasked load forbids other")
            other = ""
            if mask is not None:
                fill = self.as_value(a["other"], typ.dtype)
                other = f" other {fill} : {fill.type}"
            attrs = ""
            if self.static_pipeline is not None:
                fields = ", ".join(map(str, self.static_pipeline))
                attrs = f" {{weft.static_pipeline = array<i64: {fields}>}}"
            return self.builder.operation(f"weftgraph.load {access}{mask_text}{other}{attrs} : {buffer.type} -> {typ}", (typ,))
        self.builder.operation(f"weftgraph.store {value}, {access}{mask_text} : {typ}, {buffer.type}")
        return None

    def dropout_scale(self, seed, offset, p, inv_keep):
        """Philox4x32-10 dropout scale backed by weft.philox_rand4x (4-way counter)."""
        seed, offset = self.as_value(seed, ty.index), self.as_value(offset, ty.index)
        p, inv_keep = self.as_value(p, ty.f32), self.as_value(inv_keep, ty.f32)
        b = self.builder
        i32 = ty.i32
        zero, one = self.constant(0., ty.f32), self.constant(1., ty.f32)
        active = b.operation(f"arith.cmpf ogt, {p}, {zero} : f32", (ty.i1,))
        result = Value(b.fresh(), ty.f32)
        b.line(f"{result} = scf.if {active} -> (f32) {{")
        off_i32 = b.operation(f"arith.index_cast {offset} : index to i32", (i32,))
        seed_i32 = b.operation(f"arith.index_cast {seed} : index to i32", (i32,))
        c2 = b.operation("arith.constant 2 : i32", (i32,))
        c3 = b.operation("arith.constant 3 : i32", (i32,))
        counter = b.operation(f"arith.shrui {off_i32}, {c2} : i32", (i32,))
        lane_i32 = b.operation(f"arith.andi {off_i32}, {c3} : i32", (i32,))
        lane = b.operation(f"arith.index_cast {lane_i32} : i32 to index", (ty.index,))
        rand4 = b.fresh()
        b.line(f"{rand4} = weft.philox_rand4x {seed_i32}, {counter} : vector<4xf32>")
        uniform = b.operation(f"vector.extract {rand4}[{lane}] : f32 from vector<4xf32>", (ty.f32,))
        keep = b.operation(f"arith.cmpf ogt, {uniform}, {p} : f32", (ty.i1,))
        scaled = b.operation(f"arith.select {keep}, {inv_keep}, {zero} : f32", (ty.f32,))
        b.line(f"scf.yield {scaled} : f32")
        b.line("} else {")
        b.line(f"scf.yield {one} : f32")
        b.line("}")
        return result

    def mask(self, a):
        callback = a["body"]
        if not isinstance(callback, Lambda):
            self.error("fr.mask body must be a two-argument lambda")
        arguments = callback.node.args
        if (len(arguments.args) != 2 or arguments.defaults or arguments.kwonlyargs
                or arguments.vararg or arguments.kwarg or arguments.posonlyargs):
            self.error("mask lambda must have exactly two positional index parameters")
        typ = ty.TileType(tuple(a["sizes"]), a["dtype"])
        if not typ.dtype.is_float or len(a["starts"]) != 2:
            self.error("mask requires a floating-point tile and two start indices")
        starts = [self.as_value(v, ty.index) for v in a["starts"]]
        result = Value(self.builder.fresh(), typ)
        coordinates = tuple(Value(self.builder.fresh(), ty.index) for _ in range(2))
        saved_env = self.env
        self.env = dict(callback.env)
        self.env.update((arg.arg, value) for arg, value in zip(arguments.args, coordinates))
        self.in_mask += 1
        try:
            with self.builder.capture() as body:
                self.builder.line(f"^bb0({coordinates[0]}: index, {coordinates[1]}: index):")
                value = self.as_value(self.expr(callback.node.body), typ.dtype)
                self.builder.line(f"weftgraph.mask_yield {value} : {typ.dtype}", location=True)
        finally:
            self.env = saved_env
            self.in_mask -= 1
        self.builder.region(f"{result} = weftgraph.mask({starts[0]}, {starts[1]})", body, f" : {typ}")
        return result

    def if_expression(self, condition_node, then_node, else_node):
        condition = self.expr(condition_node)
        if not isinstance(condition, (Value, ty.DimExpr)):
            return self.expr(then_node if bool(condition) else else_node)
        condition = self.as_value(condition, ty.i1)
        with self.builder.capture() as then_body:
            then = self.expr(then_node)
        with self.builder.capture() as else_body:
            otherwise = self.expr(else_node)
        expected = next((v.type for v in (then, otherwise) if isinstance(v, Value)), None)
        if expected is None:
            expected = ty.f32 if any(type(v) is float for v in (then, otherwise)) else ty.index
        values = []
        for body, raw in ((then_body, then), (else_body, otherwise)):
            with self.builder.capture() as tail:
                value = self.as_value(raw, expected)
                if isinstance(value.type, ty.BufferType):
                    self.error("if_value cannot return buffers")
                self.builder.line(f"scf.yield {value} : {value.type}", location=True)
            body.extend(tail)
            values.append(value)
        result = Value(self.builder.fresh(), expected)
        self.builder.line(f"{result} = scf.if {condition} -> ({expected}) {{")
        self.builder.lines.extend(then_body)
        self.builder.line("} else {")
        self.builder.lines.extend(else_body)
        self.builder.line("}", location=True)
        return self._with_top_level_symbol(result)

    def affine_bound(self, value, *, upper=False):
        values = value.values if isinstance(value, (Minimum, Maximum)) else (value,)
        if isinstance(value, Minimum) and not upper:
            self.error("minimum is supported only as an affine upper bound")
        if isinstance(value, Maximum) and upper:
            self.error("maximum is supported only as an affine lower bound")
        expressions = [self.as_value(v, ty.index).affine for v in values]
        if any(x is None for x in expressions):
            self.error("affine bounds require affine index expressions; runtime products are not affine")
        if all(x.op == "constant" for x in expressions):
            return str((min if upper else max)(x.args[0] for x in expressions))
        variables = []
        results = ", ".join(expr.render(variables) for expr in expressions)
        dims = ", ".join(f"d{i}" for i in range(len(variables)))
        prefix = ("min " if upper else "max ") if len(expressions) > 1 else ""
        return f"{prefix}affine_map<({dims}) -> ({results})>({', '.join(variables)})"

    def loop_attributes(self, value, node, stages=None):
        if isinstance(value, ast.Dict):
            attributes = {}
            for key, item in zip(value.keys, value.values):
                if key is None:
                    self.error("loop attrs do not support dictionary expansion", value)
                name = self.expr(key)
                if type(name) is not str:
                    self.error("loop attribute names must be strings", key)
                if name in attributes:
                    self.error(f"duplicate loop attribute '{name}'", key)
                attributes[name] = self.expr(item)
        else:
            attributes = self.expr(value) if isinstance(value, ast.AST) else value
        if attributes is None:
            attributes = {}
        if type(attributes) is not dict:
            self.error("loop attrs must be a compile-time dictionary", node)
        if stages is not None:
            if "weft.pipeline_hint" in attributes:
                self.error("num_stages and weft.pipeline_hint cannot both be specified", node)
            attributes = {**attributes, "weft.pipeline_hint": stages}
        return attributes

    def render_loop_attributes(self, attributes, node):
        result = []
        for name, item in attributes.items():
            if type(name) is not str or not re.fullmatch(
                    r"[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)+", name):
                self.error("loop attribute names must be dialect-qualified identifiers", node)
            if name in ("weft.pipeline_hint", "weft.buffer_slots"):
                unit = item is None and name != "weft.buffer_slots"
                if not unit and not (type(item) is int and 0 < item < 2**63):
                    self.error(f"{name} must be a positive i64 integer"
                               + (" or None (unit marker)" if name != "weft.buffer_slots" else ""), node)
            if item is None:
                result.append(name)
                continue
            if type(item) is bool:
                rendered = str(item).lower()
            elif type(item) is int and -(2**63) <= item < 2**63:
                rendered = f"{item} : i64"
            elif type(item) is str:
                rendered = quote(item)
            elif type(item) in (tuple, list) and all(
                    type(x) is int and -(2**63) <= x < 2**63 for x in item):
                rendered = "array<i64" + (": " + ", ".join(map(str, item)) if item else "") + ">"
            else:
                self.error(f"loop attribute '{name}' requires a compile-time bool, i64 integer, "
                           "string, None, or sequence of i64 integers", node)
            result.append(f"{name} = {rendered}")
        return " {" + ", ".join(result) + "}" if result else ""

    def unroll(self, node, loop, *, base=None):
        outer = self.static_pipeline
        if loop.hint is not None:
            group = self.next_group
            self.next_group += 1
        try:
            for ordinal, value in enumerate(loop.values):
                if loop.hint is not None:
                    self.static_pipeline = (group, ordinal, len(loop.values), loop.hint)
                if base is not None:
                    value = self.binary("add", base, value) if value else base
                self.assign(node.target, value)
                self.statements(node.body)
        finally:
            self.static_pipeline = outer

    @staticmethod
    def fixed_bound(bound, upper):
        # Split an affine bound into a common symbolic base plus a constant.
        # A dynamic base is allowed when it cancels in upper - lower.
        if isinstance(bound, Maximum if upper else Minimum):
            return None
        values = bound.values if isinstance(bound, (Maximum, Minimum)) else (bound,)
        parts = []
        for value in values:
            if type(value) is int and -(2**63) <= value < 2**63:
                base, offset = None, value
            elif isinstance(value, Value) and value.type == ty.index and value.affine:
                base, offset = value.affine.split_offset()
            else:
                return None
            if parts and parts[0][0] != base:
                return None
            parts.append((base, offset, value))
        return (min if upper else max)(parts, key=lambda part: part[1])

    def try_unroll(self, node, args, attrs):
        # Retain a real loop for other attributes and deeper pipelines.
        if attrs.keys() - {"weft.pipeline_hint"}:
            return False
        stages = attrs.get("weft.pipeline_hint", 1)
        if stages is None:
            stages = 2
        if stages > 2:
            return False
        lower = self.fixed_bound(args["lower"], False)
        upper = self.fixed_bound(args["upper"], True)
        if lower is None or upper is None or lower[0] != upper[0]:
            return False
        step = args["step"]
        if type(step) is not int or not -(2**63) <= step < 2**63 or not step:
            self.error("PipelinedFor step must be a nonzero i64 compile-time integer", node)
        if lower[0] is None:
            values, base = range(lower[1], upper[1], step), None
        else:
            values, base = range(0, upper[1] - lower[1], step), lower[2]
        # Unrolled tuple accumulators can grow at each step. Keep the same
        # lexical scope as a runtime PipelinedFor, including for zero trips.
        names = self.carried_names(node)
        outer = self.env
        self.env = dict(outer)
        self.loops.append(Loop(None, (), (), automatic=True))
        try:
            self.unroll(node, StaticRange(values, 2 if stages == 2 else None), base=base)
            for name in names:
                outer[name] = self.env[name]
        finally:
            self.loops.pop()
            self.env = outer
        return True

    def carried_names(self, node):
        # Only assignments to existing bindings can escape a runtime loop.
        # Static induction variables (often reused in multiple loops) are local.
        assigned = set()
        for stmt in node.body:
            for op in ast.walk(stmt):
                if isinstance(op, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = op.targets if isinstance(op, ast.Assign) else [op.target]
                    assigned.update(n.id for t in targets for n in ast.walk(t)
                                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
        return [name for name in self.env if name in assigned and name != node.target.id]

    def flatten_state(self, value, template, node):
        if isinstance(template, tuple):
            if not isinstance(value, tuple) or len(value) != len(template):
                self.error("PipelinedFor must preserve the tuple structure of loop state", node)
            for item, expected in zip(value, template):
                yield from self.flatten_state(item, expected, node)
        else:
            yield value

    def bind_state(self, names, values):
        leaves = iter(values)

        def rebuild(template):
            if isinstance(template, tuple):
                return tuple(rebuild(item) for item in template)
            return next(leaves)
        for name in names:
            self.env[name] = rebuild(self.env[name])

    def loop(self, node, callee=None):
        automatic = isinstance(node, ast.For)
        if automatic:
            call = node.iter
            target = node.target.id
        else:
            if len(node.items) != 1 or not isinstance(node.items[0].context_expr, ast.Call):
                self.error("with supports one fr.affine_for context", node)
            item = node.items[0]
            call = item.context_expr
            if not isinstance(item.optional_vars, ast.Name):
                self.error("affine_for requires 'as <loop_name>'", node)
            target = item.optional_vars.id
            callee = self.expr(call.func)
            if not isinstance(callee, Intrinsic) or callee.name != "affine_for":
                self.error("with supports only fr.affine_for", node)
        if any(k.arg is None for k in call.keywords) or any(isinstance(x, ast.Starred) for x in call.args):
            self.error("argument expansion is not supported in affine_for", call)
        bound = callee.signature.bind(*call.args, **{k.arg: k.value for k in call.keywords})
        bound.apply_defaults()
        a = {k: self.expr(v) if isinstance(v, ast.AST) else v
             for k, v in bound.arguments.items() if k != "attrs"}
        stages = a.get("num_stages")
        if a.get("pipeline_hint") is not None:
            if stages is not None:
                self.error("num_stages and pipeline_hint cannot both be specified", node)
            stages = a["pipeline_hint"]
        attrs = self.loop_attributes(bound.arguments["attrs"], node, stages)
        attributes = self.render_loop_attributes(attrs, node)
        if automatic:
            a["lower"], a["upper"] = ((0, a["start"]) if a["stop"] is None
                                      else (a["start"], a["stop"]))
            if isinstance(a["step"], Value) and a["step"].type == ty.index and a["step"].affine:
                base, step = a["step"].affine.split_offset()
                if base is None:
                    a["step"] = step
            if self.try_unroll(node, a, attrs):
                return
            names = self.carried_names(node)
            a["iter_args"] = tuple(v for name in names for v in
                                   self.flatten_state(self.env[name], self.env[name], node))
        if type(a["step"]) is not int or a["step"] <= 0 or a["step"] >= 2**63:
            self.error("affine_for step must be a positive i64 compile-time integer", node)
        lower = self.affine_bound(a["lower"])
        upper = self.affine_bound(a["upper"], upper=True)
        initial = tuple(self.as_value(v) for v in a["iter_args"])
        if any(isinstance(v.type, ty.BufferType) for v in initial):
            self.error("loop state must be scalar/tile values, not buffers", node)
        iv_name = self.builder.fresh()
        iv = Value(iv_name, ty.index, AffineExpr.variable(iv_name))
        carried = tuple(Value(self.builder.fresh(), v.type) for v in initial)
        results = tuple(Value(self.builder.fresh(), v.type) for v in initial)
        frame = Loop(iv, carried, results, automatic=automatic)
        outer = self.env
        self.env = dict(outer)
        self.env[target] = iv if automatic else frame
        if automatic:
            self.bind_state(names, carried)
        self.loops.append(frame)
        try:
            with self.builder.capture() as body:
                self.statements(node.body)
                if automatic:
                    values = tuple(v for name in names for v in
                                   self.flatten_state(self.env[name], outer[name], node))
                    self.emit_yield(frame, tuple(self.as_value(v) for v in values))
                if not frame.yielded:
                    if initial:
                        self.error("affine_for with iter_args requires a final fr.yield_", node)
                    self.builder.line("affine.yield", location=True)
        finally:
            self.env = outer
            self.loops.pop()
            frame.active = False
        if automatic:
            self.bind_state(names, results)
        else:
            self.env[target] = frame
        self.builder.node = node
        prefix = ", ".join(map(str, results)) + " = " if results else ""
        state = ""
        if initial:
            bindings = ", ".join(f"{arg} = {init}" for arg, init in zip(carried, initial))
            types = ", ".join(str(v.type) for v in initial)
            state = f" iter_args({bindings}) -> ({types})"
        header = f"{prefix}affine.for {iv} = {lower} to {upper} step {a['step']}{state}"
        self.builder.region(header, body, attributes)
