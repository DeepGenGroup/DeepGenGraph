"""Compile captured Python kernels with the repository's existing toolchain.

No torch/HIP dependency is needed until a compiled kernel is launched.
HSACO generation uses Weft/GenHsaco.sh and its LLVM_DIR, ROCM_BC,
GPU_ARCH, GPU_FEATURES and DWARF_VERSION environment variables.
"""
from dataclasses import dataclass, field
import ast
import json
import math
import os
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

    def launch_config(self, **dimensions):
        return self.metadata.launch_config(**dimensions)

    def __call__(self, *args, **kwargs):
        """Launch once and wait for completion; reuse this build for new shapes."""
        with self.launch(*args, **kwargs) as launch:
            launch()
        values = dict(zip((arg.name for arg in self.metadata.arguments), args))
        values.update(kwargs)
        outputs = tuple(values[name] for name in self.metadata.outputs)
        return outputs[0] if len(outputs) == 1 else outputs or None

    def launch(self, *args, **kwargs):
        """Keep the module loaded while repeatedly invoking the yielded closure."""
        from .runtime import build_launcher
        if self.hsaco is None:
            raise KernelBuildError("No HSACO available; run llvmir_to_binary first. " +
                                   "; ".join(self.skip_reasons))
        _check_artifact(self.hsaco)
        return build_launcher(self.metadata).launch_binary(self.hsaco, *args, **kwargs)

    def save(self, **details):
        path = self.directory / "build.json"
        manifest = json.loads(path.read_text()) if path.exists() else {}
        manifest.update(details)
        manifest.update(kernel=self.metadata.name, completed_stage=self.completed_stage,
                        skip_reasons=self.skip_reasons,
                        artifacts={name: os.path.relpath(getattr(self, name), self.directory) for name in
                                   ("graph_ir", "block_ir", "llvm_ir", "hsaco")
                                   if getattr(self, name) is not None})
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


def parse_and_get_ast(kernel):
    """Inspect the signature and launch declaration, without compiling the body."""
    if not isinstance(kernel, Kernel):
        raise TypeError("parse_and_get_ast expects a @kernel_global definition")
    frontend = ASTCompiler(kernel, locations=True)
    frontend.signature()
    metadata = KernelMetadata(kernel.__name__, kernel.signature,
                              tuple(kernel.options["grid"]), tuple(kernel.options["block"]),
                              tuple(kernel.options.get("outputs", ())))
    return ParsedKernel(kernel, kernel.ast, metadata)


def ast_to_graphir(parsed, *, output_dir=None, verify=False):
    """Type-check/lower a captured AST and persist its reusable launch metadata."""
    if not isinstance(parsed, ParsedKernel):
        raise TypeError("ast_to_graphir expects parse_and_get_ast() output")
    # Use the returned AST, including intentional transformations by callers.
    from copy import copy, deepcopy
    kernel = copy(parsed.kernel)
    kernel._ast = deepcopy(parsed.ast)
    current = parse_and_get_ast(kernel)
    module = compile_graph(kernel, verify=verify)
    # A copied Python frontend need not live in a writable source checkout.
    default_output = (REPO_ROOT / "Weft/build/python-kernels"
                      if (REPO_ROOT / "Weft/CMakeLists.txt").is_file()
                      else Path.cwd() / "weft-build")
    parent = Path(output_dir or default_output).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=kernel.__name__ + "-", dir=parent))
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


def _resolve_codegen(codegen=None, *, env=None):
    environment = _environment(env)
    selected = codegen if codegen is not None else environment.get("WEFT_CODEGEN_PATH")
    return Path(selected or DEFAULT_CODEGEN).expanduser().resolve()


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
    _invoke([compiler, "--input_ir=weft.block_ir", f"--input={block}",
             f"--output={llvm}", *config.flags(opt_level)], compiled.directory,
            "block-to-llvm.log", timeout, environment)
    _check_artifact(llvm)
    compiled.llvm_ir, compiled.completed_stage = llvm, "llvm"
    compiled.save()
    return compiled


@dataclass(frozen=True)
class Toolchain:
    llvm_dir: Path | None
    rocm_bc: Path | None
    gpu_arch: str

    def __post_init__(self):
        for name in ("llvm_dir", "rocm_bc"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, Path(value).expanduser().resolve())
        if not isinstance(self.gpu_arch, str) or not self.gpu_arch.startswith("gfx") or not self.gpu_arch[3:].isalnum():
            raise ValueError("gpu_arch must be an LLVM gfx target code, e.g. gfx936")

    @classmethod
    def detect(cls, *, llvm_dir=None, rocm_bc=None, gpu_arch=None, env=None):
        environment = _environment(env)
        # Only use explicit paths or known DTK/ROCm installations. Arbitrary
        # upstream LLVM on PATH need not understand the target GPU.
        def locate(explicit, variable, candidates):
            value = explicit or environment.get(variable)
            if value:
                return Path(value).expanduser().resolve()
            return next((Path(p) for p in candidates if Path(p).is_dir()), None)
        return cls(locate(llvm_dir, "LLVM_DIR", ("/workspace/deepgengraph/dtk/aillvm/bin",
                                               "/opt/dtk/aillvm/bin", "/opt/rocm/llvm/bin")),
                   locate(rocm_bc, "ROCM_BC", ("/opt/dtk/amdgcn/bitcode", "/opt/rocm/amdgcn/bitcode")),
                   gpu_arch or environment.get("GPU_ARCH", "gfx936"))

    def missing(self):
        missing = []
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
        return result


def llvmir_to_binary(compiled, *, toolchain=None, codegen=None,
                     timeout=600, opt_level=3, env=None):
    """Optionally produce HSACO; missing tools leave LLVM and a recorded reason.

    An explicitly supplied alternative codegen script owns its own toolchain
    detection. A compiler failure is always an error, never a skipped stage.
    """
    _validate_build(timeout, opt_level)
    if compiled.llvm_ir is None:
        raise ValueError("llvmir_to_binary requires a completed LLVM stage")
    _check_artifact(compiled.llvm_ir)
    codegen = _resolve_codegen(codegen, env=env)
    if toolchain is None:
        manifest = compiled.directory / "build.json"
        saved = json.loads(manifest.read_text()) if manifest.exists() else {}
        toolchain = Toolchain.detect(gpu_arch=saved.get("target", {}).get("GPU_ARCH"), env=env)
    environment = _environment(env)
    environment.update(toolchain.environment())
    compiled.hsaco, compiled.completed_stage = None, "llvm"
    compiled.skip_reasons.clear()
    compiled.save(codegen=str(codegen), opt_level=opt_level,
                  environment={k: environment[k] for k in
                               ("LLVM_DIR", "ROCM_BC", "GPU_ARCH", "GPU_FEATURES", "DWARF_VERSION")
                               if k in environment})
    missing = toolchain.missing() if codegen == DEFAULT_CODEGEN.resolve() else []
    if not codegen.is_file():
        missing.append(str(codegen))
    if missing:
        compiled.skip_reasons.append("binary generation skipped: missing " + ", ".join(missing))
        compiled.save()
        return compiled
    binary = compiled.directory / "kernel.hsaco"
    binary.unlink(missing_ok=True)
    _invoke(["bash", codegen, compiled.llvm_ir, str(opt_level), binary],
            compiled.directory, "llvm-to-hsaco.log", timeout, environment)
    _check_artifact(binary)
    compiled.hsaco, compiled.completed_stage = binary, "hsaco"
    compiled.save()
    return compiled


def compile_kernel(kernel, *, output_dir=None, stage="hsaco", compiler=None,
                   codegen=None, timeout=600, opt_level=3, env=None,
                   pipeline=None, llvm_dir=None, rocm_bc=None, gpu_arch=None):
    """Compose the independent stages; never import torch or launch a GPU.

    Each build uses an isolated directory. Missing binary tools stop at LLVM;
    inspect completed_stage/skip_reasons to distinguish this from a full build.
    """
    if stage not in ("graph_ir", "block_ir", "llvm", "hsaco"):
        raise ValueError("stage must be graph_ir, block_ir, llvm or hsaco")
    _validate_build(timeout, opt_level)
    if pipeline is None and isinstance(kernel, Kernel):
        pipeline = kernel.options.get("pipeline")
    config = PipelineConfig.load(pipeline)
    environment = _environment(env)
    environment.update(config.environment)
    codegen = _resolve_codegen(codegen, env=environment)
    compiled = ast_to_graphir(parse_and_get_ast(kernel), output_dir=output_dir)
    if Path(codegen).is_file():
        shutil.copyfile(codegen, compiled.directory / "GenHsaco.sh")
    toolchain = Toolchain.detect(llvm_dir=llvm_dir, rocm_bc=rocm_bc, gpu_arch=gpu_arch, env=env)
    compiled.save(stage=stage, pipeline=config.to_dict(), target=toolchain.environment())
    if stage == "graph_ir":
        return compiled
    graphir_to_llvmir(compiled, pipeline=config, stage="block_ir" if stage == "block_ir" else "llvm",
                     compiler=compiler, timeout=timeout, opt_level=opt_level, env=env)
    if stage == "hsaco":
        llvmir_to_binary(compiled, codegen=codegen, timeout=timeout, opt_level=opt_level,
                         env=environment, toolchain=toolchain)
    return compiled


def compile_candidates(kernel, *, pipeline=None, **kwargs):
    """Build each @autotune candidate in an isolated directory, in JSON order."""
    if not hasattr(kernel, "autotune"):
        raise ValueError("compile_candidates requires an @autotune kernel")
    return [compile_kernel(kernel, pipeline=config, **kwargs)
            for config in kernel.autotune.configs(pipeline)]
