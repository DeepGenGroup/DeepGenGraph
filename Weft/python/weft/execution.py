"""One-call compilation/execution and source-free loading of offline binaries."""
from pathlib import Path

from .compiler import CompiledKernel, _check_artifact
from .runtime import build_launcher


def configure_kernel(kernel, options):
    """Bind bracket options without compiling or changing the kernel definition."""
    from collections.abc import Mapping
    from inspect import Parameter, signature
    if not isinstance(options, Mapping):
        raise TypeError("kernel[...] expects a mapping, e.g. kernel[dict(stage='compile')]")
    options = dict(options)
    allowed = {name for name, param in signature(_invoke_kernel).parameters.items()
               if param.kind == Parameter.KEYWORD_ONLY}
    unknown = options.keys() - allowed
    if unknown:
        raise TypeError(f"unknown kernel invocation options: {', '.join(map(str, unknown))}")

    return KernelInvocation(kernel, options)


class KernelInvocation:
    """A configured call returning values, retaining its last launch for timing."""
    def __init__(self, kernel, options):
        self.kernel, self.options = kernel, options
        self._last = None

    def __call__(self, *args, **kwargs):
        self._last = None
        duplicates = self.options.keys() & kwargs.keys()
        if duplicates:
            raise TypeError(f"duplicate invocation options: {', '.join(sorted(duplicates))}")
        compiled, result = _invoke_kernel(self.kernel, *args, **self.options, **kwargs)
        if compiled.hsaco is not None:
            names = {arg.name for arg in compiled.metadata.arguments}
            self._last = (compiled, args, {k: v for k, v in kwargs.items() if k in names})
        return result

    def benchmark(self, baseline, *, warmup=10, repeat=50):
        """Time the last successful call without recompiling or supplying inputs again."""
        from .runtime import benchmark_attention
        if self._last is None:
            raise RuntimeError("benchmark requires a successful compile-run or run call first")
        compiled, args, kwargs = self._last
        with compiled.launch(*args, **kwargs) as launch:
            return benchmark_attention(baseline, launch, warmup=warmup, repeat=repeat)


def load_kernel(hsaco, *, metadata=None):
    """Load an existing HSACO or CUBIN plus metadata.json, without a compiler.

    The returned object is callable with the kernel's positional/keyword ABI
    arguments. Grid and block are evaluated from metadata on every call.
    """
    binary = Path(hsaco).expanduser().resolve()
    _check_artifact(binary)
    metadata = build_launcher(metadata if metadata is not None else
                              binary.parent / "metadata.json").metadata
    stage = "cubin" if metadata.is_cuda or binary.suffix == ".cubin" else "hsaco"
    return CompiledKernel(module=None, directory=binary.parent, graph_ir=None,
                          metadata=metadata, hsaco=binary, completed_stage=stage)


def load_kernel_variants(source, *, kernel=None):
    """Discover compiled HSACO/CUBIN artifacts keyed by metadata constexpr values.

    Supports both:
    - single-file bundled HSACO/CUBIN with ``metadata.json`` containing
      ``"bundle": true, "variants": [...]`` (all specializations in one binary);
    - directories or paths of separate per-variant builds/binaries.

    Returns ``{(kernel_name, metadata.constexpr_key): CompiledKernel}`` or,
    when ``kernel`` (a Kernel or kernel name string) is provided,
    ``{metadata.constexpr_key: CompiledKernel}`` filtered to that kernel.
    """
    import json
    from .language.kernel import Kernel
    from .metadata import KernelMetadata

    target_name = kernel.__name__ if isinstance(kernel, Kernel) else kernel
    if target_name is not None and not isinstance(target_name, str):
        raise TypeError("kernel filter must be a Kernel or kernel name string")

    sources = [source] if isinstance(source, (str, Path)) else list(source)
    candidates = []
    for item in sources:
        path = Path(item).expanduser().resolve()
        if path.is_dir():
            if (path / "metadata.json").is_file():
                candidates.append(path)
            else:
                # Skip nested variants/ subdirectories inside a bundle directory.
                for meta in sorted(path.rglob("metadata.json")):
                    parent = meta.parent
                    if any((anc / "metadata.json").is_file() and anc != parent
                           for anc in parent.parents if path in anc.parents or anc == path):
                        continue
                    candidates.append(parent)
        elif path.is_file():
            candidates.append(path)
        else:
            raise FileNotFoundError(path)

    variants = {}
    seen_entries = set()

    def _register(compiled):
        meta = compiled.metadata
        if target_name is not None and meta.name != target_name:
            return
        dedup = (compiled.hsaco.resolve(), meta.symbol)
        if dedup in seen_entries:
            return
        seen_entries.add(dedup)
        key = meta.constexpr_key if target_name is not None else (meta.name, meta.constexpr_key)
        if key in variants:
            raise ValueError(
                f"duplicate compiled binary for {meta.name} with constexprs={meta.constexpr_map}: "
                f"{variants[key].hsaco} and {compiled.hsaco}")
        variants[key] = compiled

    def _find_binary_in_dir(directory):
        for name in ("kernel.hsaco", "kernel.cubin"):
            candidate = directory / name
            if candidate.is_file() and candidate.stat().st_size:
                return candidate.resolve()
        found = [p for p in sorted(directory.iterdir())
                 if p.is_file() and p.suffix in (".hsaco", ".cubin") and p.stat().st_size]
        return found[0].resolve() if len(found) == 1 else None

    for entry in candidates:
        meta_path = (entry / "metadata.json") if entry.is_dir() else (entry.parent / "metadata.json")
        if not meta_path.is_file():
            raise FileNotFoundError(meta_path)
        meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_data.get("bundle"):
            binary = _find_binary_in_dir(entry) if entry.is_dir() else entry.resolve()
            if binary is None:
                continue
            for item_meta in meta_data.get("variants", ()):
                meta = KernelMetadata.from_dict(item_meta)
                _register(load_kernel(binary, metadata=meta))
            continue
        if entry.is_dir():
            build_manifest = entry / "build.json"
            if build_manifest.is_file():
                compiled = CompiledKernel.load(entry)
                if compiled.hsaco is None:
                    continue
            else:
                binary = _find_binary_in_dir(entry)
                if binary is None:
                    continue
                compiled = load_kernel(binary)
        else:
            compiled = load_kernel(entry.resolve())
        _register(compiled)
    return variants


def run_kernel(kernel, *args, **kwargs):
    """Return an LLVM Path for compile, or the declared output buffer(s) after execution."""
    return _invoke_kernel(kernel, *args, **kwargs)[1]


def _invoke_kernel(kernel, *args, stage="compile-run", hsaco=None, hsacopath=None,
               cubin=None, cubinpath=None,
               output_dir=None, compiler=None, codegen=None,
               timeout=600, opt_level=3, env=None, pipeline=None,
               llvm_dir=None, rocm_bc=None, gpu_arch=None,
               constexprs=None, **kwargs):
    """Compile to LLVM, compile and execute, or execute a supplied binary.

    ``compile`` needs no tensors/GPU and returns the LLVM IR path.
    ``compile-run`` builds HSACO/CUBIN and executes once. ``run`` requires only hsaco/cubin:
    ABI/grid metadata comes from the DSL. NVIDIA shared memory requirements
    are embedded in the cubin. No compiler or metadata file is needed.
    Execution returns buffers declared by @kernel_global(outputs=...).
    Build controls are reserved keywords; colliding ABI names can be positional.
    """
    if stage not in ("compile", "compile-run", "run"):
        raise ValueError("stage must be compile, compile-run or run")
    binary_specs = [x for x in (hsaco, hsacopath, cubin, cubinpath) if x is not None]
    if len(binary_specs) > 1:
        raise ValueError("specify only one of hsaco, hsacopath, cubin, cubinpath")
    hsaco = binary_specs[0] if binary_specs else None
    constexpr_names = {name for name, _, _ in kernel.constexpr_params}
    merged_constexprs = dict(constexprs) if constexprs is not None else {}
    for name in list(kwargs):
        if name in constexpr_names:
            if name in merged_constexprs:
                raise TypeError(f"duplicate constexpr argument: {name}")
            merged_constexprs[name] = kwargs.pop(name)
    if merged_constexprs:
        kernel = kernel.specialize(merged_constexprs)
    if stage == "run":
        if hsaco is None:
            raise ValueError("stage='run' requires hsaco or cubin")
        compiled = load_kernel(hsaco, metadata=kernel.metadata)
    else:
        if hsaco is not None:
            raise ValueError("hsaco or cubin is only supported with stage='run'")
        from . import compile_kernel
        compiled = compile_kernel(
            kernel, stage="llvm" if stage == "compile" else "hsaco",
            output_dir=output_dir, compiler=compiler, codegen=codegen,
            timeout=timeout, opt_level=opt_level, env=env, pipeline=pipeline,
            llvm_dir=llvm_dir, rocm_bc=rocm_bc, gpu_arch=gpu_arch)
    result = compiled.llvm_ir if stage == "compile" else compiled(*args, **kwargs)
    return compiled, result
