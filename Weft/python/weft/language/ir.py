"""Small typed SSA/region text builder; MLIR parses and verifies its output."""
from contextlib import contextmanager
from dataclasses import dataclass


def quote(text):
    # MLIR accepts UTF-8 and two-digit hex escapes, not JSON's \\uXXXX form.
    return '"' + "".join(f"\\{ord(c):02X}" if ord(c) < 32 or c in '\\"'
                         else c for c in str(text)) + '"'


@dataclass(frozen=True)
class AffineExpr:
    op: str
    args: tuple

    @classmethod
    def constant(cls, value):
        return cls("constant", (value,))

    @classmethod
    def variable(cls, name):
        return cls("variable", (name,))

    def split_offset(self):
        """Return a symbolic base and an additive compile-time offset."""
        if self.op == "constant":
            return None, self.args[0]
        if self.op in ("+", "-"):
            lhs, a = self.args[0].split_offset()
            rhs, b = self.args[1].split_offset()
            if rhs is None:
                return lhs, a + b if self.op == "+" else a - b
            if lhs is None and self.op == "+":
                return rhs, a + b
            if lhs == rhs and self.op == "-":
                return None, a - b
        return self, 0

    def render(self, variables):
        if self.op == "constant":
            return str(self.args[0])
        if self.op == "variable":
            name = self.args[0]
            if name not in variables:
                variables.append(name)
            return f"d{variables.index(name)}"
        lhs, rhs = self.args
        return f"({lhs.render(variables)} {self.op} {rhs.render(variables)})"


@dataclass(frozen=True)
class Value:
    name: str
    type: object
    affine: AffineExpr | None = None
    producer: str | None = None

    def __str__(self):
        return self.name


class Builder:
    def __init__(self, kernel, locations=True):
        self.kernel = kernel
        self.locations = locations
        self.lines = []
        self.level = 2
        self.counter = 0
        self.node = kernel.ast

    def fresh(self):
        result = f"%v{self.counter}"
        self.counter += 1
        return result

    def location(self):
        if not self.locations:
            return ""
        line = self.kernel.first_line + getattr(self.node, "lineno", 1) - 1
        column = getattr(self.node, "col_offset", 0) + 1
        return f" loc({quote(self.kernel.filename)}:{line}:{column})"

    def line(self, text, *, location=False):
        self.lines.append("  " * self.level + text + (self.location() if location else ""))

    def operation(self, text, result_types=(), *, producer=None, affine=None):
        names = [self.fresh() for _ in result_types]
        prefix = ", ".join(names) + " = " if names else ""
        self.line(prefix + text, location=True)
        values = tuple(Value(n, t, affine, producer) for n, t in zip(names, result_types))
        return values[0] if len(values) == 1 else values

    def typed(self, op, operands, result_types, attrs=""):
        operands, result_types = tuple(operands), tuple(result_types)
        ins = ", ".join(str(x.type) for x in operands)
        outs = ", ".join(str(t) for t in result_types)
        out = outs if len(result_types) == 1 else f"({outs})"
        args = ", ".join(str(x) for x in operands)
        return self.operation(f"{op} {args}{(' ' + attrs) if attrs else ''} : ({ins}) -> {out}",
                              result_types, producer=op)

    @contextmanager
    def capture(self):
        parent, level = self.lines, self.level
        self.lines, self.level = [], level + 1
        captured = self.lines
        try:
            yield captured
        finally:
            self.lines, self.level = parent, level

    def region(self, header, body, suffix=""):
        self.line(header + " {")
        self.lines.extend(body)
        self.line("}" + suffix, location=True)
