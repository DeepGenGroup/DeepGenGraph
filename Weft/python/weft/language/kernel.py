"""Capture Python syntax and expose a callable compile/launch entry point."""
import ast
import copy
import inspect
import textwrap


class Kernel:
    def __init__(self, function, options, constexpr_bindings=None):
        self.function = function
        self.options = dict(options)
        self.constexpr_bindings = dict(constexpr_bindings) if constexpr_bindings else {}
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
    def constexpr_params(self):
        """Declared constexpr parameters as ``(name, has_default, default_value)`` tuples."""
        from .compiler import Compiler
        return Compiler(self, locations=False).resolve_parameters()[1]

    @property
    def constexprs(self):
        """Resolved compile-time constant bindings in declaration order."""
        from .compiler import Compiler
        return Compiler(self, locations=False).resolve_constexprs()

    def specialize(self, bindings=None, /, **kwargs):
        """Return a new Kernel view with compile-time ``constexpr`` parameter bindings."""
        from .types import validate_constexpr_value
        merged = dict(self.constexpr_bindings)
        if bindings is not None:
            if not isinstance(bindings, dict):
                raise TypeError("specialize expects a dict or keyword arguments")
            for name, value in bindings.items():
                if name in kwargs:
                    raise TypeError(f"duplicate constexpr argument: {name}")
                merged[name] = value
        merged.update(kwargs)
        declared = {name for name, _, _ in self.constexpr_params}
        for name, value in merged.items():
            if name not in declared:
                raise ValueError(f"{self.__name__}: unknown constexpr parameter '{name}'")
            validate_constexpr_value(name, value)
        specialized = copy.copy(self)
        specialized.options = dict(self.options)
        specialized.constexpr_bindings = merged
        return specialized

    @property
    def metadata(self):
        """Resolve ABI and launch geometry from the DSL, without compiling it."""
        from ..compiler import parse_and_get_ast
        return parse_and_get_ast(self).metadata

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
        """Compile and launch, or select stage='compile' / stage='run'."""
        from ..execution import run_kernel
        return run_kernel(self, *args, **kwargs)

    def __getitem__(self, options):
        """Select invocation options: kernel[dict(stage='compile')](...)."""
        from ..execution import configure_kernel
        return configure_kernel(self, options)


def kernel_global(function=None, *, grid=(1, 1, 1), block=(256, 1, 1),
                  query_tile=None, attention_tiles=None, block_warps=None, pipeline=None,
                  outputs=(), shm_max_budget=None, finite_scores=False):
    """Capture the DSL body; calls compile/launch it with metadata-derived geometry.

    ``kernel(stage="compile")`` returns the LLVM path without tensor arguments.
    ``kernel(*args)`` compiles and executes; ``stage="run", hsaco=...`` executes
    an existing binary with metadata parsed from this DSL. ``pipeline`` supplies a default
    backend configuration, overridable on individual compilation calls.
    ``shm_max_budget`` limits physical shared storage after automatic scheduling
    and lifetime reuse, with module rollback on overflow; None leaves it unrestricted.
    ``attention_tiles=False`` disables automatic attention tiling even when the
    backend configuration supplies qk-tile/vo-tile (for explicit DSL tiling).
    ``finite_scores=True`` promises that scores before causal mask addition
    are finite, including masked positions. It does not apply to other values.
    ``outputs`` names returned buffer arguments: one tensor, a tuple, or None.
    """
    options = dict(grid=grid, block=block, query_tile=query_tile,
                   attention_tiles=attention_tiles, block_warps=block_warps, pipeline=pipeline,
                   shm_max_budget=shm_max_budget, finite_scores=finite_scores,
                   outputs=(outputs,) if isinstance(outputs, str) else tuple(outputs))
    def decorate(fn):
        return Kernel(fn, options)
    return decorate if function is None else decorate(function)
