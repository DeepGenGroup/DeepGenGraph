"""Capture ordinary Python syntax without executing the decorated function."""
import ast
import copy
import inspect
import textwrap


class Kernel:
    def __init__(self, function, options):
        self.function = function
        self.options = dict(options)
        self.__name__ = function.__name__
        self.__doc__ = function.__doc__
        self.filename = inspect.getsourcefile(function) or "<kernel>"
        try:
            lines, self.first_line = inspect.getsourcelines(function)
        except (OSError, TypeError) as exc:
            raise ValueError("kernel source must be available in a Python file") from exc
        self.source = textwrap.dedent("".join(lines))
        module = ast.parse(self.source, filename=self.filename)
        self._ast = next(n for n in module.body if isinstance(n, ast.FunctionDef))

    @property
    def ast(self):
        """An independent Python ast.FunctionDef for inspection or tooling."""
        return copy.deepcopy(self._ast)

    def get_ast(self):
        return self.ast

    @property
    def signature(self):
        """Ordered, typed ``KernelArgument`` declarations, without executing the body.

        Annotations (including string annotations) use the DSL's restricted
        resolver. Resolve against the current AST so copied/transformed kernels
        cannot retain a stale ABI. Each entry exposes name, type, abi and to_dict().
        """
        from .compiler import Compiler
        return Compiler(self, locations=False).resolve_signature()

    def globals(self):
        result = dict(self.function.__globals__)
        result.update(inspect.getclosurevars(self.function).nonlocals)
        return result

    def __call__(self, *args, **kwargs):
        raise RuntimeError("a kernel is an AST definition; use fr.compile(kernel), not a Python call")


def kernel_global(function=None, *, grid=(1, 1, 1), block=(256, 1, 1),
                  query_tile=None, attention_tiles=None, block_warps=None):
    options = dict(grid=grid, block=block, query_tile=query_tile,
                   attention_tiles=attention_tiles, block_warps=block_warps)
    def decorate(fn):
        return Kernel(fn, options)
    return decorate if function is None else decorate(function)
