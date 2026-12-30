"""Compile captured Python kernels with the repository's existing toolchain.

No torch/HIP dependency is needed until a compiled kernel is launched.
HSACO generation uses Weft/GenHsaco.sh and its LLVM_DIR, ROCM_BC,
GPU_ARCH, GPU_FEATURES and DWARF_VERSION environment variables.
"""
from dataclasses import dataclass, field, replace
import ast
import json
import math
import os
import re
import signal
import shutil
from pathlib import Path
import subprocess
import tempfile

from .language import compile as compile_graph
from .language.compiler import Compiler as ASTCompiler
from .language.kernel import Kernel
from .metadata import KernelMetadata
from .pipeline import PipelineConfig

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_COMPILER = REPO_ROOT / "Weft/build/bin/weftc"
LEGACY_COMPILER = REPO_ROOT / "Weft/build/src/weftc"
DEFAULT_CODEGEN = REPO_ROOT / "Weft/GenHsaco.sh"
DEFAULT_CUDA_CODEGEN = REPO_ROOT / "Weft/GenCubin.sh"


class KernelBuildError(RuntimeError):
    """A compiler stage failed; its complete output remains in the build log."""


@dataclass
class CompiledKernel:
    module: object
    directory: Path
    graph_ir: Path | None
    metadata: KernelMetadata
    block_ir: Path | None = None
    llvm_ir: Path | None = None
    hsaco: Path | None = None

    completed_stage: str = "graph_ir"
    skip_reasons: list[str] = field(default_factory=list)
    _launcher: object = field(default=None, init=False, repr=False, compare=False)

    def _get_launcher(self):
        from .runtime import build_launcher
        launcher = self._launcher
        if launcher is None or launcher.metadata is not self.metadata:
            launcher = build_launcher(self.metadata)
            self._launcher = launcher
        return launcher

    def launch_config(self, **dimensions):
        return self.metadata.launch_config(**dimensions)

    def __call__(self, *args, **kwargs):
        """Launch once and wait for completion; reuse this build for new shapes."""
        from . import runtime
        if self.hsaco is None:
            raise KernelBuildError("No GPU binary (HSACO/CUBIN) available; run llvmir_to_binary first. " +
                                   "; ".join(self.skip_reasons))
        launcher = self._get_launcher()
        if (runtime.Launcher._session.get() is not None and
                runtime.loaded_hsaco is runtime._LOADED_HSACO):
            return launcher.launch_resident(self.hsaco, *args, **kwargs)
        _check_artifact(self.hsaco)
        with launcher.launch_binary(self.hsaco, *args, **kwargs) as launch:
            launch()
        return launcher.extract_outputs(args, kwargs)

    def launch(self, *args, **kwargs):
        """Keep the module loaded while repeatedly invoking the yielded closure."""
        if self.hsaco is None:
            raise KernelBuildError("No GPU binary (HSACO/CUBIN) available; run llvmir_to_binary first. " +
                                   "; ".join(self.skip_reasons))
        _check_artifact(self.hsaco)
        return self._get_launcher().launch_binary(self.hsaco, *args, **kwargs)

    @property
    def cubin(self):
        return self.hsaco

    def save(self, **details):
        path = self.directory / "build.json"
        manifest = json.loads(path.read_text()) if path.exists() else {}
        manifest.update(details)
        manifest.update(kernel=self.metadata.name, completed_stage=self.completed_stage,
                        skip_reasons=self.skip_reasons,
                        artifacts={name: os.path.relpath(getattr(self, name), self.directory) for name in
                                   ("graph_ir", "block_ir", "llvm_ir", "hsaco")
                                   if getattr(self, name) is not None})
        if self.metadata.constexprs:
            manifest["constexprs"] = self.metadata.constexpr_map
            manifest["specialization_id"] = self.metadata.specialization_id
        path.write_text(json.dumps(manifest, indent=2) + "\n")

    @classmethod
    def load(cls, directory):
        """Reopen completed artifacts without importing or recompiling the DSL."""
        directory = Path(directory).resolve()
        data = json.loads((directory / "build.json").read_text())
        paths = {}
        for key, value in data["artifacts"].items():
            path = Path(value)
            # Legacy manifests used absolute paths. Prefer the copied bundle,
            # even when the original machine's path still happens to exist.
            paths[key] = directory / path.name if path.is_absolute() else directory / path
        for path in paths.values():
            _check_artifact(path)
        paths.setdefault("graph_ir", None)
        return cls(module=None, directory=directory,
                   metadata=KernelMetadata.read(directory / "metadata.json"),
                   completed_stage=data["completed_stage"],
                   skip_reasons=data.get("skip_reasons", []), **paths)


@dataclass
class ParsedKernel:
    kernel: Kernel
    ast: ast.FunctionDef
    metadata: KernelMetadata


def parse_and_get_ast(kernel, *, constexprs=None):
    """Inspect the signature and launch declaration, without compiling the body."""
    if not isinstance(kernel, Kernel):
        raise TypeError("parse_and_get_ast expects a @kernel_global definition")
    if constexprs is not None:
        kernel = kernel.specialize(constexprs)
    frontend = ASTCompiler(kernel, locations=True)
    frontend.signature()
    resolved_constexprs = frontend.resolve_constexprs()
    metadata = KernelMetadata(kernel.__name__, kernel.signature,
                              tuple(kernel.options["grid"]), tuple(kernel.options["block"]),
                              tuple(kernel.options.get("outputs", ())),
                              constexprs=resolved_constexprs)
    return ParsedKernel(kernel, kernel.ast, metadata)


def ast_to_graphir(parsed, *, output_dir=None, verify=False):
    """Type-check/lower a captured AST and persist its reusable launch metadata."""
    if not isinstance(parsed, ParsedKernel):
        raise TypeError("ast_to_graphir expects parse_and_get_ast() output")
    # Use the returned AST, including intentional transformations by callers.
    from copy import copy, deepcopy
    kernel = copy(parsed.kernel)
    kernel._ast = deepcopy(parsed.ast)
    kernel.constexpr_bindings = dict(getattr(parsed.kernel, "constexpr_bindings", {}))
    current = parse_and_get_ast(kernel)
    module = compile_graph(kernel, verify=verify)
    # A copied Python frontend need not live in a writable source checkout.
    default_output = (REPO_ROOT / "Weft/build/python-kernels"
                      if (REPO_ROOT / "Weft/CMakeLists.txt").is_file()
                      else Path.cwd() / "weft-build")
    parent = Path(output_dir or default_output).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    suffix = current.metadata.variant_suffix
    prefix = f"{kernel.__name__}-{suffix}-" if suffix else kernel.__name__ + "-"
    directory = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
    result = CompiledKernel(module, directory, directory / "kernel.graph.mlir", current.metadata)
    module.write(result.graph_ir)
    result.metadata.write(directory / "metadata.json")
    (directory / "kernel.ast.txt").write_text(ast.dump(parsed.ast, indent=2) + "\n")
    result.save()
    return result


def _invoke(command, directory, log_name, timeout, env):
    log = directory / log_name
    with log.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps([str(x) for x in command]) + "\n")
        stream.flush()
        try:
            with subprocess.Popen([str(x) for x in command], cwd=directory,
                                  stdout=stream, stderr=subprocess.STDOUT,
                                  env=env, start_new_session=True) as process:
                try:
                    returncode = process.wait(timeout=timeout)
                except BaseException:
                    # GenHsaco.sh spawns LLVM tools: stop the entire build on
                    # timeout/interrupt, not just its shell parent.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                    raise
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise KernelBuildError(f"Cannot complete {log_name}: {exc}; log: {log}") from exc
    if returncode:
        tail = "\n".join(log.read_text(errors="replace").splitlines()[-12:])
        raise KernelBuildError(f"Compiler exited with {returncode}; log: {log}\n{tail}")


def _check_artifact(path):
    if not path.is_file() or not path.stat().st_size:
        raise KernelBuildError(f"Compiler produced no artifact: {path}")


def _validate_build(timeout, opt_level):
    if type(opt_level) is not int or opt_level not in range(4):
        raise ValueError("opt_level must be 0, 1, 2 or 3")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")


def _environment(env):
    result = os.environ.copy()
    if env:
        result.update({str(k): str(v) for k, v in env.items()})
    return result


def _resolve_compiler(compiler=None, *, env=None):
    """Resolve at call time, so changing the environment after import works."""
    environment = _environment(env)
    selected = compiler if compiler is not None else environment.get("WEFT_EXE_PATH")
    if selected:
        return Path(selected).expanduser().resolve()
    for candidate in (DEFAULT_COMPILER, LEGACY_COMPILER):
        if candidate.is_file():
            return candidate.resolve()
    found = shutil.which("weftc", path=environment.get("PATH", os.defpath))
    return Path(found).resolve() if found else DEFAULT_COMPILER.resolve()


def _resolve_codegen(codegen=None, *, env=None, is_cuda=False):
    environment = _environment(env)
    selected = codegen if codegen is not None else environment.get("WEFT_CODEGEN_PATH")
    default_script = DEFAULT_CUDA_CODEGEN if is_cuda else DEFAULT_CODEGEN
    return Path(selected or default_script).expanduser().resolve()


def _shared_memory_bytes(llvm_ir):
    """Read weftc's final physical allocation, independent of the DSL budget."""
    text = llvm_ir.read_text()
    ref = re.search(r'^!weft\.shared_memory = !\{!(\d+)\}$', text, re.M)
    if ref:
        sizes = re.search(r'^!' + ref[1] + r' = !\{i32 (\d+), i32 (\d+)\}$', text, re.M)
        if sizes:
            return int(sizes[1]), int(sizes[2])
    if '!weft.shared_memory' in text or '@__weft_dynamic_shared' in text:
        raise KernelBuildError(f"invalid shared memory metadata in {llvm_ir}")
    return 0, 0  # Legacy compiler without launch metadata, static storage only.


def graphir_to_llvmir(compiled, *, pipeline=None, stage="llvm", compiler=None,
                     timeout=600, opt_level=3, env=None):
    """Run GraphIR -> BlockIR -> LLVM using the selected JSON pass options."""
    _validate_build(timeout, opt_level)
    if stage not in ("block_ir", "llvm"):
        raise ValueError("graphir_to_llvmir stage must be block_ir or llvm")
    manifest = compiled.directory / "build.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else {}
    if pipeline is None:
        pipeline = saved.get("pipeline")
    config = PipelineConfig.load(pipeline)
    environment = _environment(env)
    # Late LLVM passes can emit ISA-specific assembly. Use the target selected
    # for this build even when lowering resumes in a different environment.
    target = saved.get("target") or Toolchain.detect(env=env).environment()
    environment["GPU_ARCH"] = target["GPU_ARCH"]
    environment.update(config.environment)
    compiler = _resolve_compiler(compiler, env=environment)
    if not compiler.is_file():
        raise KernelBuildError(
            f"weftc not found: {compiler}; set WEFT_EXE_PATH to your prebuilt "
            "weftc or pass compiler=... (examples: --compiler /path/build/bin/weftc)")
    _check_artifact(compiled.graph_ir)
    # Invalidate later stages before rebuilding so failures cannot reuse binaries.
    compiled.block_ir = compiled.llvm_ir = compiled.hsaco = None
    compiled.metadata = replace(compiled.metadata, static_shared_bytes=0, dynamic_shared_bytes=0,
                                gpu_arch=None)
    compiled.metadata.write(compiled.directory / "metadata.json")
    compiled.completed_stage = "graph_ir"
    compiled.skip_reasons.clear()
    compiled.save(compiler=str(compiler), pipeline=config.to_dict(), target=target, opt_level=opt_level,
                  backend_flags=config.flags(opt_level))
    block = compiled.directory / "kernel.block.mlir"
    block.unlink(missing_ok=True)
    _invoke([compiler, "--input_ir=weft.graph_ir", f"--input={compiled.graph_ir}",
             "--emit=block-ir", f"--output={block}"], compiled.directory,
            "graph-to-block.log", timeout, environment)
    _check_artifact(block)
    compiled.block_ir, compiled.completed_stage = block, "block_ir"
    compiled.save()
    if stage == "block_ir":
        return compiled
    llvm = compiled.directory / "kernel.ll"
    llvm.unlink(missing_ok=True)
    target_flags = ["--target=nvidia:a100"] if str(target.get("GPU_ARCH", "")).startswith("sm_") else []
    _invoke([compiler, "--input_ir=weft.block_ir", f"--input={block}",
             f"--output={llvm}", *target_flags, *config.flags(opt_level)], compiled.directory,
            "block-to-llvm.log", timeout, environment)
    _check_artifact(llvm)
    static, dynamic = _shared_memory_bytes(llvm)
    compiled.metadata = replace(compiled.metadata, static_shared_bytes=static,
                                dynamic_shared_bytes=dynamic, gpu_arch=target["GPU_ARCH"])
    compiled.metadata.write(compiled.directory / "metadata.json")
    compiled.llvm_ir, compiled.completed_stage = llvm, "llvm"
    compiled.save()
    return compiled


def _detect_cuda_arch():
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            out = subprocess.check_output(
                [nvidia_smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL, text=True, timeout=5,
            )
            cap = out.strip().splitlines()[0].strip().replace(".", "")
            if cap.isdigit():
                return f"sm_{cap}"
        except (OSError, subprocess.SubprocessError, IndexError):
            pass
    return "sm_80"


@dataclass(frozen=True)
class Toolchain:
    llvm_dir: Path | None
    rocm_bc: Path | None
    gpu_arch: str
    nvcc: Path | None = None
    ptxas: Path | None = None
    libdevice_bc: Path | None = None

    def __post_init__(self):
        for name in ("llvm_dir", "rocm_bc", "nvcc", "ptxas", "libdevice_bc"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, Path(value).expanduser().resolve())
        valid_gfx = (isinstance(self.gpu_arch, str) and self.gpu_arch.startswith("gfx")
                     and self.gpu_arch[3:].isalnum())
        valid_sm = (isinstance(self.gpu_arch, str) and self.gpu_arch.startswith("sm_")
                    and self.gpu_arch[3:].isalnum())
        if not (valid_gfx or valid_sm):
            raise ValueError("gpu_arch must be an LLVM gfx or NVIDIA sm_ target code, e.g. gfx936, sm_80, sm_90")

    @property
    def is_cuda(self):
        return self.gpu_arch.startswith("sm_")

    @classmethod
    def detect(cls, *, llvm_dir=None, rocm_bc=None, gpu_arch=None, nvcc=None, env=None):
        environment = _environment(env)
        def locate_dir(explicit, variable, candidates):
            value = explicit or environment.get(variable)
            if value:
                return Path(value).expanduser().resolve()
            return next((Path(p) for p in candidates if Path(p).is_dir()), None)

        def locate_file(explicit, variable, candidates):
            value = explicit or environment.get(variable)
            if value:
                return Path(value).expanduser().resolve()
            return next((Path(p) for p in candidates if p and Path(p).is_file()), None)

        arch = gpu_arch or environment.get("GPU_ARCH")
        detected_rocm_bc = locate_dir(rocm_bc, "ROCM_BC", ("/opt/dtk/amdgcn/bitcode", "/opt/rocm/amdgcn/bitcode"))
        cuda_home = environment.get("CUDA_HOME")
        detected_nvcc = locate_file(nvcc, "NVCC", (
            "/data2/xsl/miniconda3/envs/heddle/bin/nvcc",
            str(Path(cuda_home) / "bin/nvcc") if cuda_home else None,
            "/usr/local/cuda/bin/nvcc",
            shutil.which("nvcc", path=environment.get("PATH", os.defpath)),
        ))

        if arch is None:
            if detected_rocm_bc is None and detected_nvcc is not None:
                arch = _detect_cuda_arch()
            else:
                arch = "gfx936"

        if arch.startswith("sm_"):
            cuda_root = detected_nvcc.parent.parent if detected_nvcc is not None else (
                Path(cuda_home) if cuda_home else Path("/usr/local/cuda"))
            detected_ptxas = locate_file(None, "PTXAS", (
                str(cuda_root / "bin/ptxas"),
                "/data2/xsl/miniconda3/envs/heddle/bin/ptxas",
                "/usr/local/cuda/bin/ptxas",
                shutil.which("ptxas", path=environment.get("PATH", os.defpath)),
            ))
            detected_libdevice = locate_file(None, "LIBDEVICE_BC", (
                str(cuda_root / "nvvm/libdevice/libdevice.10.bc"),
                "/data2/xsl/miniconda3/envs/heddle/nvvm/libdevice/libdevice.10.bc",
                "/usr/local/cuda/nvvm/libdevice/libdevice.10.bc",
            ))
            llc_on_path = shutil.which("llc", path=environment.get("PATH", os.defpath))
            detected_llvm = locate_dir(llvm_dir, "LLVM_DIR", (
                "/data2/xsl/install/bin",
                str(Path(llc_on_path).parent) if llc_on_path else "/nonexistent",
            ))
            return cls(detected_llvm, None, arch, nvcc=detected_nvcc,
                       ptxas=detected_ptxas, libdevice_bc=detected_libdevice)

        return cls(locate_dir(llvm_dir, "LLVM_DIR", ("/workspace/deepgengraph/dtk/aillvm/bin",
                                                   "/opt/dtk/aillvm/bin", "/opt/rocm/llvm/bin")),
                   detected_rocm_bc, arch)

    def missing(self):
        missing = []
        if self.is_cuda:
            for tool in ("llvm-link", "opt", "llc"):
                if self.llvm_dir is None or not os.access(self.llvm_dir / tool, os.X_OK):
                    missing.append(f"LLVM_DIR/{tool}")
            if self.ptxas is None or not os.access(self.ptxas, os.X_OK):
                missing.append("PTXAS/ptxas")
            return missing
        for tool in ("llvm-link", "opt", "llc", "ld.lld"):
            if self.llvm_dir is None or not os.access(self.llvm_dir / tool, os.X_OK):
                missing.append(f"LLVM_DIR/{tool}")
        libraries = ("ocml", "ockl", f"oclc_isa_version_{self.gpu_arch.removeprefix('gfx')}",
                     "oclc_abi_version_400", "oclc_wavefrontsize64_on",
                     "oclc_correctly_rounded_sqrt_off", "oclc_finite_only_off",
                     "oclc_unsafe_math_off", "oclc_daz_opt_off")
        for library in libraries:
            if self.rocm_bc is None or not (self.rocm_bc / (library + ".bc")).is_file():
                missing.append(f"ROCM_BC/{library}.bc")
        return missing

    def environment(self):
        result = {"GPU_ARCH": self.gpu_arch}
        if self.llvm_dir is not None:
            result["LLVM_DIR"] = str(self.llvm_dir)
        if self.rocm_bc is not None:
            result["ROCM_BC"] = str(self.rocm_bc)
        if self.nvcc is not None:
            result["NVCC"] = str(self.nvcc)
        if self.ptxas is not None:
            result["PTXAS"] = str(self.ptxas)
        if self.libdevice_bc is not None:
            result["LIBDEVICE_BC"] = str(self.libdevice_bc)
        return result


def llvmir_to_binary(compiled, *, toolchain=None, codegen=None,
                     timeout=600, opt_level=3, env=None):
    """Optionally produce HSACO or CUBIN; missing tools leave LLVM and a recorded reason.

    An explicitly supplied alternative codegen script owns its own toolchain
    detection. A compiler failure is always an error, never a skipped stage.
    """
    _validate_build(timeout, opt_level)
    if compiled.llvm_ir is None:
        raise ValueError("llvmir_to_binary requires a completed LLVM stage")
    _check_artifact(compiled.llvm_ir)
    if toolchain is None:
        manifest = compiled.directory / "build.json"
        saved = json.loads(manifest.read_text()) if manifest.exists() else {}
        toolchain = Toolchain.detect(gpu_arch=saved.get("target", {}).get("GPU_ARCH"), env=env)
    codegen = _resolve_codegen(codegen, env=env, is_cuda=toolchain.is_cuda)
    environment = _environment(env)
    environment.update(toolchain.environment())
    compiled.hsaco, compiled.completed_stage = None, "llvm"
    compiled.skip_reasons.clear()
    compiled.save(codegen=str(codegen), opt_level=opt_level,
                  environment={k: environment[k] for k in
                               ("LLVM_DIR", "ROCM_BC", "GPU_ARCH", "GPU_FEATURES", "DWARF_VERSION",
                                "NVCC", "PTXAS", "LIBDEVICE_BC", "PTX_CPU", "PTX_FEATURES")
                               if k in environment})
    default_script = (DEFAULT_CUDA_CODEGEN if toolchain.is_cuda else DEFAULT_CODEGEN).resolve()
    missing = toolchain.missing() if codegen == default_script else []
    if not codegen.is_file():
        missing.append(str(codegen))
    if missing:
        compiled.skip_reasons.append("binary generation skipped: missing " + ", ".join(missing))
        compiled.save()
        return compiled
    binary = compiled.directory / ("kernel.cubin" if toolchain.is_cuda else "kernel.hsaco")
    log_name = "llvm-to-cubin.log" if toolchain.is_cuda else "llvm-to-hsaco.log"
    binary.unlink(missing_ok=True)
    _invoke(["bash", codegen, compiled.llvm_ir, str(opt_level), binary],
            compiled.directory, log_name, timeout, environment)
    _check_artifact(binary)
    if compiled.metadata.gpu_arch != toolchain.gpu_arch:
        compiled.metadata = replace(compiled.metadata, gpu_arch=toolchain.gpu_arch)
        compiled.metadata.write(compiled.directory / "metadata.json")
    compiled.hsaco, compiled.completed_stage = binary, ("cubin" if toolchain.is_cuda else "hsaco")
    compiled.save()
    return compiled


def compile_kernel(kernel, *, output_dir=None, stage="hsaco", compiler=None,
                   codegen=None, timeout=600, opt_level=3, env=None,
                   pipeline=None, llvm_dir=None, rocm_bc=None, gpu_arch=None,
                   constexprs=None):
    """Compose the independent stages; never import torch or launch a GPU.

    Each build uses an isolated directory. Missing binary tools stop at LLVM;
    inspect completed_stage/skip_reasons to distinguish this from a full build.
    """
    if stage not in ("graph_ir", "block_ir", "llvm", "hsaco", "cubin"):
        raise ValueError("stage must be graph_ir, block_ir, llvm, hsaco or cubin")
    _validate_build(timeout, opt_level)
    if constexprs is not None:
        if not isinstance(kernel, Kernel):
            raise TypeError("constexprs requires a @kernel_global definition")
        kernel = kernel.specialize(constexprs)
    if pipeline is None and isinstance(kernel, Kernel):
        pipeline = kernel.options.get("pipeline")
    config = PipelineConfig.load(pipeline)
    environment = _environment(env)
    environment.update(config.environment)
    toolchain = Toolchain.detect(llvm_dir=llvm_dir, rocm_bc=rocm_bc, gpu_arch=gpu_arch, env=env)
    codegen = _resolve_codegen(codegen, env=environment, is_cuda=toolchain.is_cuda)
    compiled = ast_to_graphir(parse_and_get_ast(kernel), output_dir=output_dir)
    if Path(codegen).is_file():
        shutil.copyfile(codegen, compiled.directory / ("GenCubin.sh" if toolchain.is_cuda else "GenHsaco.sh"))
    compiled.save(stage=stage, pipeline=config.to_dict(), target=toolchain.environment())
    if stage == "graph_ir":
        return compiled
    graphir_to_llvmir(compiled, pipeline=config, stage="block_ir" if stage == "block_ir" else "llvm",
                     compiler=compiler, timeout=timeout, opt_level=opt_level, env=env)
    if stage in ("hsaco", "cubin"):
        llvmir_to_binary(compiled, codegen=codegen, timeout=timeout, opt_level=opt_level,
                         env=environment, toolchain=toolchain)
    return compiled


_STATIC_SHARED_GLOBAL_RE = re.compile(
    r'^(@[A-Za-z0-9_.$]+)\s*=\s*(?:(?:dso_local|unnamed_addr|local_unnamed_addr)\s+)*'
    r'(addrspace\(3\)\s+(?:global|constant)\b)',
    re.M,
)


def _internalize_shared_globals(llvm_text):
    """Give static LDS globals internal linkage so multiple kernels link cleanly into one module."""
    return _STATIC_SHARED_GLOBAL_RE.sub(r'\1 = internal \2', llvm_text)


def _resolve_llvm_link(toolchain, *, env=None):
    environment = _environment(env)
    candidates = []
    if toolchain is not None and toolchain.llvm_dir is not None:
        candidates.append(toolchain.llvm_dir / "llvm-link")
    if environment.get("LLVM_DIR"):
        candidates.append(Path(environment["LLVM_DIR"]).expanduser().resolve() / "llvm-link")
    candidates.extend(Path(p) for p in (
        "/data2/xsl/install/bin/llvm-link",
        "/workspace/deepgengraph/dtk/aillvm/bin/llvm-link",
        "/opt/dtk/aillvm/bin/llvm-link",
        "/opt/rocm/llvm/bin/llvm-link",
    ))
    found = shutil.which("llvm-link", path=environment.get("PATH", os.defpath))
    if found:
        candidates.append(Path(found))
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    return None


@dataclass
class CompiledKernelBundle:
    """Multiple constexpr specializations linked into one LLVM IR and one HSACO/CUBIN."""
    kernel_name: str
    directory: Path
    llvm_ir: Path
    variants: tuple[CompiledKernel, ...]
    hsaco: Path | None = None
    completed_stage: str = "llvm"
    skip_reasons: list[str] = field(default_factory=list)

    @property
    def cubin(self):
        return self.hsaco

    def variant(self, constexprs=None, /, **kwargs):
        from .language.types import constexpr_key
        query = dict(constexprs) if constexprs is not None else {}
        query.update(kwargs)
        key = constexpr_key(query)
        for item in self.variants:
            if item.metadata.constexpr_key == key:
                return item
        raise KeyError(f"{self.kernel_name}: no bundled variant matching constexprs={query}")


def compile_kernel_variants(kernel, variants, *, output_dir=None, stage="hsaco",
                            compiler=None, codegen=None, timeout=600, opt_level=3,
                            env=None, pipeline=None, llvm_dir=None, rocm_bc=None,
                            gpu_arch=None):
    """Compile multiple constexpr specializations into a single LLVM IR and single HSACO/CUBIN.

    Each specialization gets a unique mangled entry symbol (``metadata.symbol``),
    its static shared-memory globals are internalized to avoid symbol collisions,
    and all variant LLVM modules are linked via ``llvm-link -S`` into one
    ``kernel.ll`` that passes directly into ``GenHsaco.sh`` / ``GenCubin.sh``.
    """
    if not isinstance(kernel, Kernel):
        raise TypeError("compile_kernel_variants expects a @kernel_global definition")
    if stage not in ("llvm", "hsaco", "cubin"):
        raise ValueError("compile_kernel_variants stage must be llvm, hsaco or cubin")
    _validate_build(timeout, opt_level)
    variant_specs = list(variants)
    if not variant_specs:
        raise ValueError("compile_kernel_variants requires at least one specialization")
    if pipeline is None:
        pipeline = kernel.options.get("pipeline")
    config = PipelineConfig.load(pipeline)
    environment = _environment(env)
    environment.update(config.environment)
    toolchain = Toolchain.detect(llvm_dir=llvm_dir, rocm_bc=rocm_bc, gpu_arch=gpu_arch, env=env)
    codegen_path = _resolve_codegen(codegen, env=environment, is_cuda=toolchain.is_cuda)

    default_output = (REPO_ROOT / "Weft/build/python-kernels"
                      if (REPO_ROOT / "Weft/CMakeLists.txt").is_file()
                      else Path.cwd() / "weft-build")
    parent = Path(output_dir or default_output).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    bundle_dir = Path(tempfile.mkdtemp(prefix=kernel.__name__ + "-bundle-", dir=parent))
    variants_dir = bundle_dir / "variants"
    variants_dir.mkdir(parents=True, exist_ok=True)

    seen_keys = set()
    built_variants = []
    staged_lls = []
    for spec in variant_specs:
        specialized = kernel.specialize(spec)
        meta = specialized.metadata
        if meta.constexpr_key in seen_keys:
            raise ValueError(f"duplicate constexpr specialization: {meta.constexpr_map}")
        seen_keys.add(meta.constexpr_key)
        compiled = compile_kernel(
            specialized, output_dir=variants_dir, stage="llvm", compiler=compiler,
            codegen=codegen, timeout=timeout, opt_level=opt_level, env=env,
            pipeline=config, llvm_dir=llvm_dir, rocm_bc=rocm_bc, gpu_arch=gpu_arch)
        staged = variants_dir / f"{compiled.metadata.symbol}.staged.ll"
        staged.write_text(_internalize_shared_globals(compiled.llvm_ir.read_text()), encoding="utf-8")
        staged_lls.append(staged)
        built_variants.append(compiled)

    merged_ll = bundle_dir / "kernel.ll"
    if len(staged_lls) == 1:
        shutil.copyfile(staged_lls[0], merged_ll)
    else:
        llvm_link = _resolve_llvm_link(toolchain, env=environment)
        if llvm_link is None:
            raise KernelBuildError(
                "llvm-link not found; required to bundle multiple constexpr variants into one .ll/.hsaco")
        _invoke([llvm_link, "-S", *staged_lls, "-o", merged_ll],
                bundle_dir, "link-variants.log", timeout, environment)
    _check_artifact(merged_ll)
    if Path(codegen_path).is_file():
        shutil.copyfile(codegen_path, bundle_dir / ("GenCubin.sh" if toolchain.is_cuda else "GenHsaco.sh"))

    bundle_meta_path = bundle_dir / "metadata.json"
    bundle_meta = {
        "version": 1,
        "bundle": True,
        "kernel": kernel.__name__,
        "gpu_arch": toolchain.gpu_arch,
        "variants": [item.metadata.to_dict() for item in built_variants],
    }
    bundle_meta_path.write_text(json.dumps(bundle_meta, indent=2) + "\n", encoding="utf-8")

    bundle = CompiledKernelBundle(
        kernel_name=kernel.__name__,
        directory=bundle_dir,
        llvm_ir=merged_ll,
        variants=tuple(built_variants),
        completed_stage="llvm",
    )

    def _save_bundle():
        artifacts = {"llvm_ir": os.path.relpath(merged_ll, bundle_dir)}
        if bundle.hsaco is not None:
            artifacts["hsaco"] = os.path.relpath(bundle.hsaco, bundle_dir)
        manifest = {
            "bundle": True,
            "kernel": kernel.__name__,
            "completed_stage": bundle.completed_stage,
            "skip_reasons": bundle.skip_reasons,
            "target": toolchain.environment(),
            "pipeline": config.to_dict(),
            "variants": [
                {"symbol": item.metadata.symbol,
                 "constexprs": item.metadata.constexpr_map,
                 "specialization_id": item.metadata.specialization_id}
                for item in built_variants
            ],
            "artifacts": artifacts,
        }
        (bundle_dir / "build.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    _save_bundle()
    if stage in ("hsaco", "cubin"):
        default_script = (DEFAULT_CUDA_CODEGEN if toolchain.is_cuda else DEFAULT_CODEGEN).resolve()
        missing = toolchain.missing() if codegen_path == default_script else []
        if not codegen_path.is_file():
            missing.append(str(codegen_path))
        if missing:
            bundle.skip_reasons.append("binary generation skipped: missing " + ", ".join(missing))
            _save_bundle()
            return bundle
        binary = bundle_dir / ("kernel.cubin" if toolchain.is_cuda else "kernel.hsaco")
        log_name = "llvm-to-cubin.log" if toolchain.is_cuda else "llvm-to-hsaco.log"
        binary.unlink(missing_ok=True)
        env_run = dict(environment)
        env_run.update(toolchain.environment())
        _invoke(["bash", codegen_path, merged_ll, str(opt_level), binary],
                bundle_dir, log_name, timeout, env_run)
        _check_artifact(binary)
        bundle.hsaco = binary
        bundle.completed_stage = "cubin" if toolchain.is_cuda else "hsaco"
        updated = []
        for item in built_variants:
            meta = item.metadata
            if meta.gpu_arch != toolchain.gpu_arch:
                meta = replace(meta, gpu_arch=toolchain.gpu_arch)
            updated.append(CompiledKernel(
                module=item.module, directory=bundle_dir, graph_ir=item.graph_ir,
                metadata=meta, block_ir=item.block_ir, llvm_ir=merged_ll,
                hsaco=binary, completed_stage=bundle.completed_stage))
        bundle.variants = tuple(updated)
        bundle_meta["variants"] = [item.metadata.to_dict() for item in bundle.variants]
        bundle_meta_path.write_text(json.dumps(bundle_meta, indent=2) + "\n", encoding="utf-8")
        _save_bundle()
    return bundle


def compile_candidates(kernel, *, pipeline=None, **kwargs):
    """Build each @autotune candidate in an isolated directory, in JSON order."""
    if not hasattr(kernel, "autotune"):
        raise ValueError("compile_candidates requires an @autotune kernel")
    return [compile_kernel(kernel, pipeline=config, **kwargs)
            for config in kernel.autotune.configs(pipeline)]
