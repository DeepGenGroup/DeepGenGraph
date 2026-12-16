"""Extract a logical BlockIR graph from the typed Weft DSL frontend.

This is a scheduling abstraction, not a parser for arbitrary MLIR. The frontend
expands fixed-trip loops and checks types. The softmax is expanded exactly
as in WeftGraphLowering.cpp. Physical storage casts/layouts are not modeled.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import hashlib
from math import ceil, prod
from pathlib import Path
import re
import runpy
import sys

SSA = r"%[\w]+(?:#\d+)?"
TILE = r"tensor<([0-9x]+)x(f16|f32|i1)>"


@dataclass
class Op:
    id: int
    name: str
    kind: str
    duration: int
    inputs: list[str]
    outputs: list[str]
    line: int = 0
    unroll: int | None = None
    opcode: str = ""

    def label(self, iteration: int) -> str:
        return f"{self.name}[{iteration}]" + (
            f"[{self.unroll}]" if self.unroll is not None else "")


@dataclass
class Value:
    name: str
    shape: tuple[int, ...]
    dtype: str
    storage: str
    amount: int
    producer: int | None = None
    # (consumer op, iteration distance); distance=1 represents affine.yield.
    users: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class Graph:
    ops: list[Op]
    values: dict[str, Value]
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        return dict(operations=[asdict(o) for o in self.ops],
                    values=[asdict(v) for v in self.values.values()],
                    metadata=self.metadata)


def tile_types(text):
    return [(tuple(map(int, shape.split("x"))), dtype)
            for shape, dtype in re.findall(TILE, text)]


def extract(source: str | Path, *, kernel_name="Attn_p2", loop_line=82,
            materialize_mask=False) -> tuple[Graph, str]:
    """Read the current DSL, never a hand-maintained attention DAG.

    Only one selected top-level affine loop and one level of static inner loops
    are supported. Unsupported structure fails explicitly rather than dropping
    dependencies. run_path executes the user's trusted Python module, not run().
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import weft.language as wl

    source = Path(source).resolve()
    kernel = runpy.run_path(str(source))[kernel_name]
    graph_text = wl.compile(kernel, verify=False, locations=True).text
    threads = prod(kernel.options["block"])
    if not isinstance(threads, int) or threads <= 0:
        raise ValueError("a positive static thread count is required")
    loops = [n for n in kernel.ast.body if (isinstance(n, ast.With)
             and any(isinstance(i.context_expr, ast.Call)
                     and isinstance(i.context_expr.func, ast.Attribute)
                     and i.context_expr.func.attr == "affine_for" for i in n.items))
             or (isinstance(n, ast.For) and isinstance(n.iter, ast.Call)
                 and isinstance(n.iter.func, ast.Attribute)
                 and n.iter.func.attr == "PipelinedFor")]
    selected = [n for n in loops if kernel.first_line + n.lineno - 1 == loop_line]
    # The frontend decides which PipelinedFor loops survive expansion.
    # Match the requested source line against the emitted region location.
    lines = graph_text.splitlines()
    headers = [i for i, line in enumerate(lines) if "affine.for " in line]
    if len(selected) != 1 or len(headers) != 1:
        raise ValueError(f"expected one top-level affine_for at source line {loop_line}")
    inner_lines = set()
    for node in selected[0].body:
        if isinstance(node, ast.For):
            if any(isinstance(n, (ast.For, ast.With)) for body in node.body for n in ast.walk(body)):
                raise ValueError("nested inner loops beyond one level are not supported")
            inner_lines.update(range(kernel.first_line + node.lineno - 1,
                                     kernel.first_line + node.end_lineno))

    header_i = headers[0]
    header = lines[header_i]
    if " = affine.for " not in header:
        raise ValueError("expected affine_for with loop-carried state")
    yield_i = next(i for i in range(header_i + 1, len(lines))
                   if lines[i].startswith("      affine.yield "))
    if not re.search(rf'":{loop_line}:\d+\)$', lines[yield_i + 1]):
        raise ValueError(f"expected one top-level affine_for at source line {loop_line}")
    carried_text, result_text = header.split("iter_args(", 1)[1].split(") ->", 1)
    carried = re.findall(rf"({SSA}) = ({SSA})", carried_text)
    carried_types = tile_types(result_text)
    if len(carried) != len(carried_types):
        raise ValueError("unsupported loop-carried type")
    values, ops, definitions = {}, [], {}
    for line in lines[:header_i]:
        match = re.match(rf"\s*({SSA}) = (.*)", line)
        if match:
            definitions[match[1]] = match[2]
    for (name, _), (shape, dtype) in zip(carried, carried_types):
        values[name] = Value(name, shape, dtype, "carried", 0)

    def add_value(name, typ, storage, producer=None):
        shape, dtype = typ
        size = prod(shape) * {"f16": 2, "f32": 4, "i1": 1}[dtype]
        amount = size if storage == "shm" else ceil(size / (4 * threads))
        if storage == "virtual":
            amount = 0
        values[name] = Value(name, shape, dtype, storage, amount, producer)

    def external(name):
        if name in values:
            return
        definition = definitions.get(name, "")
        typ = tile_types(definition)
        if typ:
            if "weftgraph.to_register" not in definition:
                raise ValueError(f"unsupported external tile {name}: {definition}")
            add_value(name, typ[-1], "register")
        elif name not in definitions and name not in re.findall(SSA, lines[1]):
            # The induction variable is a scalar address input.
            if name != re.search(rf"affine.for ({SSA})", header)[1]:
                raise ValueError(f"unresolved SSA operand {name}")

    names, occurrences = {}, {}

    def emit(name, opcode, inputs, outputs, types, line, unroll=None, storage="register"):
        key = (name, unroll)
        count = names.get(key, 0)
        names[key] = count + 1
        if count:
            name += f"_{count}"
        for operand in inputs:
            external(operand)
        op_id = len(ops)
        kind = "io" if opcode == "load" else "compute"
        duration = 5 if kind == "io" else 2 if opcode == "gemm" else 1
        ops.append(Op(op_id, name, kind, duration, inputs, outputs, line, unroll, opcode))
        for output, typ in zip(outputs, types):
            add_value(output, typ, storage, op_id)

    body_i = header_i + 1
    while body_i < yield_i:
        line = lines[body_i]
        body_i += 1
        if not line.startswith("      ") or line.startswith("        "):
            raise ValueError(f"unsupported region: {line}")
        if "arith.constant " in line:
            match = re.match(rf"\s*({SSA}) = (.*)", line)
            definitions[match[1]] = match[2]
            continue
        match = re.match(r"\s*(.*?) = weftgraph\.(\w+)(.*)", line)
        if not match:
            raise ValueError(f"unsupported loop operation: {line}")
        outputs, opcode, rest = re.findall(SSA, match[1]), match[2], match[3]
        if opcode == "mask":
            region = [line]
            while body_i < yield_i:
                region.append(lines[body_i])
                body_i += 1
                if region[-1].startswith("      } : tensor<"):
                    break
            else:
                raise ValueError("unterminated mask region")
            # mask is one block op; its scalar region is not separately issued.
            rest += region[-1]
        location = re.search(r'loc\(".*":(\d+):\d+\)', rest)
        if not location:
            raise ValueError(f"missing source location: {line}")
        source_line = int(location[1])
        occurrence_key = (source_line, opcode)
        unroll = None
        if source_line in inner_lines:
            unroll = occurrences.get(occurrence_key, 0)
            occurrences[occurrence_key] = unroll + 1
        args_text = rest.split(" : ")[0].split("{")[0]
        inputs = re.findall(SSA, args_text)
        types = tile_types(rest.split(" -> ")[-1] if " -> " in rest else rest)
        if opcode in ("load", "mem_mask", "mask", "exp2", "to_register"):
            types = types[-1:]
        if opcode == "online_softmax":
            if len(inputs) != 4 or len(outputs) != 4 or len(types) != 4:
                raise ValueError("unsupported online_softmax signature")
            score, total, maximum, acc = inputs
            p, new_l, new_m, scaled_acc = outputs
            score_t, row_t, _, acc_t = types
            prefix = f"{p}_sm_"

            def sm(name, code, operands, typ, output=None):
                output = output or prefix + name
                emit("sm_" + name, code, operands, [output], [typ], source_line)
                return output

            peak = sm("max", "reduce_max", [score], row_t)
            sm("m", "max", [peak, maximum], row_t, new_m)
            shift = sm("shift", "sub", [score, new_m], score_t)
            delta = sm("delta", "sub", [maximum, new_m], row_t)
            alpha = sm("alpha", "exp2", [delta], row_t)
            lscale = sm("lscale", "mul", [total, alpha], row_t)
            sm("exp", "exp2", [shift], score_t, p)
            rowsum = sm("sum", "reduce_add", [p], row_t)
            sm("l", "add", [rowsum, lscale], row_t, new_l)
            sm("acc", "mul", [acc, alpha], acc_t, scaled_acc)
            continue
        allowed = {"full", "mem_mask", "load", "gemm", "mask", "add", "sub", "mul", "div", "max", "exp2", "cast", "reduce"}
        if opcode not in allowed or len(types) != len(outputs):
            raise ValueError(f"unsupported operation/type: {line}")
        name, storage = opcode, "register"
        if opcode == "load":
            name = f"load_{inputs[0][1:]}"
            storage = "shm"
        elif opcode == "gemm":
            rhs = values.get(inputs[1])
            producer = ops[rhs.producer] if rhs and rhs.producer is not None else None
            name = "qk" if producer and producer.name == "load_K" else "pv"
        elif opcode == "full":
            name = "zero" if unroll is not None else "scores_zero"
        elif opcode == "mem_mask" or (opcode == "mask" and not materialize_mask):
            storage = "virtual"
        emit(name, opcode, inputs, outputs, types, source_line, unroll, storage)

    yields = re.findall(SSA, lines[yield_i].split(" : ")[0])
    if len(yields) != len(carried):
        raise ValueError("loop yield/iter_args mismatch")
    aliases = {arg: result for (arg, _), result in zip(carried, yields)}
    for op in ops:
        for operand in op.inputs:
            distance = int(operand in aliases)
            operand = aliases.get(operand, operand)
            if operand in values:
                values[operand].users.append((op.id, distance))
    for name in aliases:
        del values[name]
    if any(v.producer is not None and not v.users for v in values.values()):
        raise ValueError("dead tile results are unsupported; eliminate them before scheduling")
    metadata = dict(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    graph_sha256=hashlib.sha256(graph_text.encode()).hexdigest(),
                    kernel=kernel_name, loop_line=loop_line, threads=threads,
                    storage_policy="logical-register-compute/shared-loads", materialize_mask=materialize_mask,
                    carried=aliases, f16="packed: two f16 per f32 VGPR",
                    mask_policy="materialized" if materialize_mask else "lazy descriptor (zero tile storage)",
                    register_lifetime="[producer completion, last consumer completion)",
                    shared_lifetime="[load issue, last consumer completion)",
                    physical_resources_verified=False)
    return Graph(ops, values, metadata), graph_text
