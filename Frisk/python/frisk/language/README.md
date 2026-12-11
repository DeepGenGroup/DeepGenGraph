# Frisk Python AST frontend

This package implements the buffer/tile DSL in `Frisk/python/examples/mha_attention_causal_dynshape.py`.
It captures Python syntax, checks types and scopes, and emits registered
`friskgraph` MLIR. The C++ `lower-frisk-graph` pass lowers it to Frisk
BlockIR. The optional `frisk.runtime` module launches compiled HIP code objects.
Python 3.10+ and the standard library are sufficient for generation. The default
verification step additionally uses the repository's `FriskGraphOpt` executable.

From the repository root:

```bash
cmake --build Frisk/build --target FriskGraphOpt -j2
PYTHONPATH=Frisk/python python3 -m frisk.language Frisk/python/examples/mha_attention_causal_dynshape.py \
  --kernel Attn_p2 -o blockIR_causal_dynshape.graph.mlir \
  --dump-ast /tmp/attention.ast.txt \
  --dim qLen=4100 --dim kvLen=4097 --launch-config /tmp/attention.launch.json
PYTHONPATH=Frisk/python python3 -m unittest discover -s Frisk/python/tests -v
```

The CLI imports the source using `runpy`: top-level Python executes normally.
The decorated kernel body is captured, not executed. This is not a sandbox for
untrusted source files. `--no-verify` bypasses the external MLIR verifier, while
retaining the frontend's checks; use it only when the verifier is unavailable.

## Kernel signatures and the launch ABI

`Kernel.signature` is an ordered tuple of immutable `KernelArgument` values.
Each argument exposes `name`, `type` (a `BufferType` or scalar `DType`), `abi`,
and `to_dict()`. Reading it resolves annotations with the restricted DSL
resolver without compiling or executing the body. String annotations are
supported. The signature follows the current captured AST, including explicit
AST transformations; it is not a stale copy of the original Python annotations.

```python
from examples.gqa_attention_causal_dynshape import Attn_p2
from frisk import build_launcher, parse_and_get_ast

for argument in Attn_p2.signature:
    print(argument.name, argument.type, argument.abi)

metadata = parse_and_get_ast(Attn_p2).metadata
assert metadata.arguments == Attn_p2.signature
launcher = build_launcher(Attn_p2)  # also accepts metadata or metadata.json
# With a compiled HSACO and GPU buffers:
# with launcher.launch_binary(binary, Q=q, K=k, V=v, O=out,
#                             qLen=4100, kvLen=4097) as launch:
#     launch()
```

The frontend emits `frisk.kernel_signature` in GraphIR and preserves it through
BlockIR. Each declaration records its type and, for buffers, structured
shape/stride expressions whose leaves refer to index argument positions.
The LLVM lowering reconstructs each buffer descriptor from these expressions.
It does not assume four buffers, six arguments, BHSD ranks, FP16 elements,
identical head counts, or a fixed placement of length arguments. Supported
global buffer elements are f16/bf16/f32/f64; scalar arguments are index/i1 and
those floating types. Layouts must be strided with zero offset. Dimension
expressions support addition, subtraction, multiplication, floor division and
ceiling division; dimensions bind to same-named index parameters.

The exported function keeps declaration order, using one pointer per buffer,
i64 for index, and the declared types for other scalars. Thus a compiled
binary has a fixed signature, while its shape/stride values are evaluated at
runtime. `build_launcher` binds that same signature without an attention-specific
argument list. Existing handwritten IR using only `frisk.seq_len_args` retains
its legacy ABI path. Attention-specific tuning/DMA optimizations can still
require their own layouts and bindings; the general ABI does not imply that
every backend optimization supports every kernel.

## User-authored loop attributes

Set optimization hints on the loop in the DSL; no MLIR API calls or generated-IR
edits are needed:

```python
with fr.affine_for(0, k, step=32, iter_args=(acc_init,),
                   attrs={"frisk.pipeline_opt": 2,
                          "frisk.buffer_slots": 2}) as loop:
    # Load tiles, compute, and yield the next accumulator as usual.
    ...
```

`attrs` accepts a literal dictionary or a module-level dictionary of compile-time
values. Keys must be dialect-qualified names. Values may be signed i64 integers,
booleans, strings, integer lists/tuples (dense i64 arrays), or `None` (a unit
marker). Runtime SSA values and dictionary expansion are rejected. Attributes
are emitted on that `affine.for` and preserved by GraphIR-to-BlockIR lowering;
omitting `attrs` adds no optimization hint.

`frisk.pipeline_opt = N` opts into the existing MultiVersionBuffer/AutoPipeline
analysis with N stages and a default prefetch distance of N-1. N must be a
positive integer; 1 disables this automatic loop pipeline, and `None` requests
the default two stages. `frisk.buffer_slots` optionally specifies independent
storage capacity, which must exceed a positive prefetch distance. The legacy
`frisk.pipeline_hint` spelling remains supported, but cannot be combined with
`frisk.pipeline_opt` on one loop. Boolean values are not stage counts.

Hints authorize analysis, not unsafe transformations: unsupported copies,
control flow, aliases or dependencies keep their serial implementation.
For dynamic GEMM, the compiler peels the K tail at runtime and versions the
full-tile loop on invariant M/N bounds and DMA alignment. The eligible branch
uses A/B double buffering; boundary blocks and unaligned pitches retain checked
copies, and the K tail consumes the main loop's accumulator. The user does not
need to compute `full_k`/`tail_k` or attach attributes through MLIR APIs.
This opt-in path does not require `pipeline=1`,
which selects the separate explicit `pipeline.stage/order` scheduler.

## Compile locally, launch on a separate GPU machine

All four attention examples support `--stage compile` on a CPU host. To also
create an optional standalone `run_attention.py` and `GenHsaco.sh`, explicitly
export from the resulting build directory:

```bash
PYTHONPATH=Frisk/python python3 Frisk/python/examples/gqa_attention_causal_dynshape.py \
  --stage compile --q-len 4100 --kv-len 4097
PYTHONPATH=Frisk/python python3 -m frisk.export \
  --metadata /path/to/build/metadata.json \
  --output /path/to/build/run_attention.py \
  --causal --q-len 4100 --kv-len 4097
```

Copy `kernel.ll`, `run_attention.py`, and `GenHsaco.sh` from the printed artifact
directory to the test machine. The runner embeds the matching `metadata.json`,
so that sidecar can be kept for inspection but is not required at launch.
The test machine needs Python 3.10+, HIP/DTK, compatible HIP-enabled PyTorch,
and its LLVM toolchain for generating HSACO; it does not need the Frisk source,
Python package or C++ compiler. Inside the copied directory:

```bash
# Set LLVM_DIR, ROCM_BC and GPU_ARCH for the test machine's toolchain/target.
bash GenHsaco.sh kernel.ll 3 kernel.hsaco
python3 run_attention.py --hsaco kernel.hsaco --q-len 4100 --kv-len 4097
```

The runner loads the existing HSACO, binds parameters in signature order,
allocates physical BHSD buffers (including the actual KV head count for GQA),
checks against PyTorch SDPA and records GPU-event timings. SWA uses its explicit
window mask. It writes `test-result.json` beside the binary and exits with an
error on a numerical mismatch. `--device`, `--seed`, `--warmup`, `--repeat`,
`--atol`, `--rtol` and `--result` control the test. `--describe` prints the ABI,
shapes and grid without importing torch, loading HIP or requiring an HSACO.

Existing LLVM builds can acquire a runner without recompilation:

```bash
PYTHONPATH=Frisk/python python3 -m frisk.export \
  --metadata /path/to/build/metadata.json \
  --output /path/to/build/run_attention.py \
  --causal --q-len 4100 --kv-len 4097
```

Use `--noncausal` for noncausal MHA and add `--window 512` for causal SWA.
GQA head counts come from metadata. A signature describes an ABI, not numerical
semantics: this exporter supplies a reference specifically for the standard
FP16 attention examples; arbitrary kernels require their own input/reference
logic. Export only snapshots existing runtime source and metadata, so it works
on a CPU host without a GPU toolchain or torch installed.

## GraphIR to BlockIR

```bash
cmake --build Frisk/build --target FriskGraphOpt FriskExe -j2
Frisk/build/src/test/FriskGraphOpt blockIR_causal_dynshape.graph.mlir \
  --lower-frisk-graph --verify-each -o /tmp/attention.block.mlir
# The compiler accepts both the new FriskGraph and legacy Deepgengraph inputs.
Frisk/build/src/FriskExe --input_ir=frisk.graph_ir \
  --input=blockIR_causal_dynshape.graph.mlir \
  --emit=block-ir --output=/tmp/attention.block.mlir
python3 Frisk/src/test/unittest/check_frisk_graph_lowering.py
```

`--emit=llvm` (the default) continues through the existing backend. Hardware
layout, dtype and tile-size restrictions still apply there. For the supplied
attention tile hints use `--math=approx`, or override `--qk-tile=128` to avoid
reassociating the QK reduction in strict mode.

The lowering retains dynamic memref shapes/strides and launch/ABI metadata.
Loads create distinct shared snapshots, GEMM inputs are staged in shared tiles,
and reductions use fresh shared destinations. Computed values use BlockIR
memrefs; structured control-flow boundaries and tile function arguments/results
use SSA vectors. Loop yields return new values, so simultaneous state swaps do
not overwrite previous values. Unsupported tensor consumers produce diagnostics.

`online_softmax` expands to two reductions and eight arithmetic operations.
Exactly seven operations carry `frisk.online_softmax="exp2-v1"` and
`frisk.softmax_role`: `running_max`, `score_shift`, `rescale_exponent`, `rescale`,
`scale_sum`, `weights`, `scale_output`. The final sum add and reductions have no
softmax-role tag. Scores are already scaled/masked; PV and final normalization
remain outside this expansion. Graph maximum operations/reductions carry
`frisk.nan_propagate`, which becomes `maximum` in FragmentIR and `arith.maximumf`
in ThreadIR, preserving NaNs and signed-zero ordering without changing legacy
BlockIR's default maxnum behavior.

Global load/store masks are supported. Unmasked shared-buffer load/store is
supported; **masked shared-buffer IO is rejected**, because the existing BlockIR
copy/backend mask contract only supports global IO. Successful BlockIR lowering
does not imply that every arbitrary graph shape or floating format is supported
by the hardware backend.

## Compile and run the attention example

The executable example is `Frisk/python/examples/mha_attention_causal_dynshape.py`.
Its `run()` compiles the captured `Attn_p2` and launches the six-argument HIP
kernel. Use the repository root as the working directory:

```bash
# CPU development host: emit GraphIR, BlockIR and LLVM (no torch/HIP required).
PYTHONPATH=Frisk/python python3 Frisk/python/examples/mha_attention_causal_dynshape.py \
  --stage compile --q-len 17 --kv-len 11

# AMD GPU host with ROCm/HIP PyTorch and the target DTK toolchain:
PYTHONPATH=Frisk/python python3 Frisk/python/examples/mha_attention_causal_dynshape.py \
  --llvm-dir /path/to/dtk/llvm/bin --rocm-bc /path/to/amdgcn/bitcode \
  --gpu-arch gfx936 --q-len 4100 --kv-len 4097 --warmup 10 --repeat 50
```

All four MHA/GQA/SWA examples default to `compile-run`. `compile` stops at LLVM;
`run --hsaco /path/kernel.hsaco` executes an existing binary using metadata
automatically parsed from the DSL declaration, without reading a metadata file. Both execution modes raise if the binary or HIP runtime is unavailable.
The examples expose these three modes. Lower-level `compile_kernel`
still supports `graph_ir`, `block_ir`, `llvm`, and `hsaco`. `compile` imports
neither torch nor HIP.
Each example validates and benchmarks against `flash_attn_2_cuda.fwd` using
the extension specified by `FA_SO_PATH`; direct kernel calls below do not
require FlashAttention. Noncausal MHA disables causal masking, GQA passes its
original 8-head K/V buffers, and SWA uses left/right windows of 511/0.
Each `run` prints max absolute error and min/median/p90/max timings for both
implementations, with speedup computed from median timings.

Causal MHA, GQA and SWA use **bottom-right** alignment, matching FA 2.1+:
`key_index <= query_index + kvLen - qLen`. SWA additionally requires
`query_index + kvLen - qLen - key_index < 512`. If Q is longer than K/V,
the first `qLen - kvLen` output rows are zero. The KV loop bound includes the
alignment offset; finite running-max initialization and guarded normalization
keep fully masked rows and zero-iteration blocks finite.
The examples call FA directly on the original tensors; no slicing or split
calls are needed. The exported SDPA runner uses an explicit bottom-right mask
because SDPA's `is_causal=True` uses top-left alignment.
Recompile existing top-left HSACO binaries before running these examples.

SWA uses `attention.swa.pipeline.json`: async Q/V 128-bit and K 64-bit DMA,
K LDS swizzle, retained Q fragments, and V double buffering. Its aligned
`fr.maximum` loop lower bound skips expired KV tiles. With BM=BN=128 and a
512-key window, each query block visits at most five tiles for aligned
`kvLen-qLen`, or six for unaligned offsets, independent of prefix length.
The compiler peels tails for nonnegative aligned dynamic lower bounds and
preserves empty loops; full KV tiles retain the unmasked DMA path.
Rebuild `FriskExe` after updating the compiler, and recompile SWA binaries:

```bash
cmake --build Frisk/build --target FriskExe -j2
PYTHONPATH=Frisk/python python3 Frisk/python/examples/swa_attention_causal_dynshape.py \
  --q-len 4096 --kv-len 4096 --warmup 20 --repeat 100
```

Run this on the target DCU with `FA_SO_PATH` and the DTK paths configured.
CPU LLVM validation checks numerical output, bounded KV traffic, Q retention
and DMA readiness; it does not establish speedup or hardware register spills.

CPU numerical regression for the compiled example LLVM (repeat with
`--variant gqa` or `--variant swa` and that example's LLVM):

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 \
  Frisk/src/test/unittest/check_attention_dsl_alignment.py \
  --variant mha --llvm /path/to/kernel.ll --json /tmp/mha-validation.json
```

This checks sampled workgroups against bottom-right SDPA, including all-masked
rows, decode, tail tiles, GQA head sharing and SWA boundaries, with allocation
bounds, exact stores and delayed DMA checks. GPU/FA validation remains separate.

Compiler selection is resolved on each call, in this order:
explicit `compiler=...` (examples: `--compiler`), `FRISK_EXE_PATH`,
this checkout's `Frisk/build/bin/FriskExe`, the legacy
`Frisk/build/src/FriskExe`, then `FriskExe` on `PATH`.
An invalid explicit/environment path raises an error instead of falling back.
The Python API's `env={"FRISK_EXE_PATH": ...}` overrides the process environment;
importing `frisk` before setting the variable is supported. Paths can contain
spaces or `~`.

Code-object generation uses explicit `codegen=...` (examples: `--codegen`),
then `FRISK_CODEGEN_PATH`, then this checkout's `Frisk/GenHsaco.sh`.
Custom scripts use the same `input.ll opt_level output.hsaco` arguments and
own their toolchain checks. Explicit `--llvm-dir`,
`--rocm-bc`, and `--gpu-arch` override `LLVM_DIR`, `ROCM_BC`, and `GPU_ARCH`.
Otherwise known DTK/ROCm installation directories are checked. The default GPU
code is `gfx936`; use the LLVM target code understood by your toolchain, not a
board/product name. `GPU_FEATURES` and `DWARF_VERSION` are inherited. Required
LLVM executables and device bitcode are checked before invoking codegen.

Each build gets a fresh directory under `Frisk/build/python-kernels` in a
checkout, or `./frisk-build` for a detached Python copy. `--output-dir`
overrides either default. The directory contains `kernel.ast.txt`,
`metadata.json`, intermediate IR,
per-stage logs and `build.json`. The causal example prints correctness and
timing results from its own `run` function.
`metadata.json` records the kernel symbol, ordered arguments and ABI types,
shape/stride expression trees, and grid/block. It can be loaded without the
original Python source. `build.json` records pipeline configuration, actual
completed stage, and artifacts; a failed rebuild invalidates later artifacts.

To deploy without cloning/building the repository on the test machine, copy
`Frisk/python/frisk/`, the desired `Frisk/python/examples/` scripts and their
pipeline JSON files, the prebuilt `FriskExe`, and (for HSACO generation)
`Frisk/GenHsaco.sh`. For example, arrange them as:

```text
/opt/frisk-runtime/
  python/frisk/...
  python/examples/*attention*dynshape.py
  python/examples/attention.*.pipeline.json
  build/bin/FriskExe
  tools/GenHsaco.sh
```

```bash
export PYTHONPATH=/opt/frisk-runtime/python${PYTHONPATH:+:$PYTHONPATH}
export FRISK_EXE_PATH=/opt/frisk-runtime/build/bin/FriskExe
export FRISK_CODEGEN_PATH=/opt/frisk-runtime/tools/GenHsaco.sh
python /opt/frisk-runtime/python/examples/mha_attention_causal_dynshape.py \
  --stage compile --output-dir ./artifacts
```

This LLVM-only step needs neither torch nor a GPU. For `compile-run`, also
configure the target's `LLVM_DIR`, `ROCM_BC`, `GPU_ARCH`, HIP-enabled PyTorch
and `FA_SO_PATH`. For `run --hsaco ...`, FriskExe and the codegen toolchain are
not used. Use a FriskExe build compatible with the copied frontend's IR and
pipeline options, and ship any shared libraries it needs (`ldd FriskExe`).

The attention preset is `Frisk/python/examples/attention.pipeline.json`. It
explicitly lists all 68 currently exposed backend options other than stage
routing and DSL-owned launch geometry, plus the two `FRISK_*` environment
settings read by `FriskExe`. The following is a minimal equivalent starting
configuration (the file itself contains the full inventory):

```json
{
  "options": {
    "pipeline": 0,
    "reorder": 1,
    "pack-shared": 1,
    "wmma-layout": "3.3",
    "math": "approx"
  },
  "environment": {"FRISK_GM_TO_SHM_MODE": "legacy"}
}
```

Pass `--pipeline /path/to/pipeline.json` to override it. `options` maps backend
option names (without `--`) to values; the backend diagnoses unknown options.
Stage input/output routing and `threads`/`block-warps` cannot be overridden
here: launch geometry belongs to the DSL. `environment` supports `FRISK_*`
variables; target/toolchain settings have separate arguments. The generic
compiler defaults to strict math, while this attention preset uses approximate
math. A supplied options object overlays compiler defaults.

### Full attention pipeline options

The inventory follows `src/main.cpp`, its delegated option parsers in
`src/Conversion/ConvertToLLVM`, and the workgroup/swizzle pass definitions.
These are the CLI options exposed by **FriskExe**, not every internal MLIR pass
option. Most added entries explicitly preserve the compiler's defaults or
leave optional optimizations disabled. The workgroup axes use `x` for query
and `y` for head to match this Python DSL (the backend defaults are `y`/`x`).

| Options | Values / meaning |
| --- | --- |
| `pipeline` | `0/1`: legacy manual software-pipeline scheduling. |
| `reorder`, `pack-shared` | `0/1`: fragment instruction reordering and shared-storage packing. |
| `wmma-layout` | `3.1/shared`, `3.2/shuffle`, `3.3/b-permute`, `3.4/inner-inst-b-permute`. |
| `math` | `strict`, `mmac`, `mmac-exp2`, `mmac-recip`, `approx`. |
| `qk-tile`, `vo-tile` | Nonnegative; `0` uses automatic selection, including DSL attention tile hints. Hardware/lowering restrictions still apply. |
| `register-lifetimes`, `uniform-masks`, `prefetch-packets`, `fuse-mask-add` | `0/1`: lifetime optimization, full-tile mask simplification, packet prefetching, and mask/add fusion. |
| `lds-reuse-words`, `retain-fragment-words` | Nonnegative word budgets; `0` disables the corresponding reuse/retention optimization. |
| `dma-pack` | `legacy`, `useKPack`, `noKPack`; non-legacy modes require async copies. |
| `dma-export` | `split32`, `hcu128`, `asm128`; target/toolchain support differs. |
| `shared-copy-constraints` | Empty disables; otherwise `arg:bytes[:src:dst],...`. |
| `k-dma`, `k-dma-arg` | Compatibility spelling for early shared-copy constraints: `128/64/64-swizzle` and a nonnegative argument index. |
| `swizzle-q`, `swizzle-k`, `swizzle-v` | `off`, `on` (8:6), or `source:target` LDS byte-bit XOR. |
| `swizzle-q-arg`, `swizzle-k-arg`, `swizzle-v-arg` | `-1` uses DSL role metadata; nonnegative values explicitly select the buffer argument. |
| `auto-pipeline-slots` | Nonnegative; `0` uses loop annotations. |
| `auto-pipeline-distance` | `-1` uses hints; `0` only versions buffers; positive values specify distance. |
| `v-double-buffer`, `cross-bn-k0` | `0/1`: V double buffering and cross-iteration K prefetch preparation. |
| `k-lds-prefetch`, `k-tail-prefetch` | `0..8`: shared-memory prefetch distances. |
| `qk-interleave`, `pv-interleave` | `0/1/2/4`: disabled, guarded serial, or interleaved MMA chains. |
| `qk-guard-group`, `pv-guard-group` | `-1..32`; defaults are `2` and `-1`. |
| `qk-prefetch-words` | Nonnegative per-thread budget; default `32`. |
| `causal-mask` | `off/i32/finite`; `finite` assumes finite scores and ignores signed-zero distinctions. |
| `mask-add-bypass` | `off/approx`; `approx` requires `math=approx`. |
| `softmax-fragments` | `off/fragment/pv`. |
| `lazy-softmax-base` | `off` or a threshold in `(0,15]`; encode fractional thresholds as strings, e.g. `"8.0"`. |
| `softmax-cvt-pack` | `off/rtz`; `rtz` changes rounding. |
| `local-reduce` | `off/legal/approx`; `approx` requires `math=approx`. |
| `local-reduce-chains`, `local-reduce-min-inputs` | Chains `2..16`; minimum inputs must be at least twice the chains and at most `2048`. |
| `local-reduce-ops` | `all` or a comma-separated subset of `add,mul,and,or,xor,min,max`. |
| `defer-lane-sum` | `off/legal/approx`; `approx` requires `math=approx`. |
| `defer-lane-sum-wave-size` | `0` leaves the contract to the driver; enabled FriskExe lowering requires wave64, so an explicit value must be `64`. |
| `workgroup-group-size` | `0` disables; positive values group query tiles by head. |
| `workgroup-reverse` | String `"false"/"true"`; reverses query order when grouping is enabled. |
| `workgroup-query-axis`, `workgroup-head-axis` | Distinct `x/y/z`; this example uses `x/y`. |
| `simplify-bounded-affine`, `hoist-lds-bases`, `hoist-lane-shuffles`, `elide-backedge-barrier` | `0/1`; default `1`. |
| `simplify-loop-control`, `coalesce-waits` | `0/1`; default `1`. |
| `llvm-cleanup` | `both/early/late/none`; strict math skips cleanup. |
| `llvm-opt` | `0/3`: LLVM export optimization, separate from later binary-codegen optimization. |
| `cpsat-export`, `cpsat-import`, `cpsat-baseline` | Empty disables; nonempty paths enable the CP-SAT workflow. |
| `cpsat-loop` | Empty selects automatically; explicit selector is `function:affine-preorder-id`. |
| `cpsat-unroll-max-trip-count`, `cpsat-unroll-max-expanded-ops` | Unsigned preparation limits; defaults `0` and `2048`. |
| `cpsat-dump-ir`, `cpsat-stop-after` | Optional IR dump path and `0/1` stop switch. |
| `analyze-register-pressure`, `dump-llvm-passes` | `0/1` diagnostic switches; default `0`. |
| `FRISK_GM_TO_SHM_MODE` | Environment string: `legacy/async/sync/hybrid`. |
| `FRISK_GM_TO_SHM_ALIGNMENT` | Environment string: `"0"` infers element alignment, or a positive power of two representing a caller alignment guarantee. |

The expanded file pins `llvm-opt=3`. Remove that key to restore the Python
`opt_level`-derived export setting; binary-codegen optimization still follows
`--opt-level`. It also pins `dma-export=split32` for the current legacy-copy
preset. When tuning async/hybrid copies, explicitly consider `asm128` (the
backend's automatic choice for those modes); changing the environment alone
will not override an explicit JSON exporter. Non-legacy `dma-pack` needs
`FRISK_GM_TO_SHM_MODE=async`.

CP-SAT needs `pipeline=0` and takes over fragment scheduling, disabling several
heuristic scheduling paths. Empty path values keep it disabled. Use absolute
paths for external schedule files: the compiler runs inside each build
directory. `cpsat-stop-after=1` intentionally stops before LLVM emission; use
FriskExe directly for that workflow, since the Python LLVM stage requires an
LLVM output artifact.

`input`, `input_ir`/`input-ir`, `output`, and `emit` are stage-routing options
managed by the Python compiler. `threads` and `block-warps` must be changed in
`@kernel_global(block=..., block_warps=...)`, so metadata and launch geometry
stay consistent. These are intentionally absent from this JSON. Toolchain and
GPU architecture are supplied separately through the example's CLI.

Q/O are contiguous FP16 `[1,32,qLen,128]`; K/V are contiguous FP16
`[1,32,kvLen,128]`. Physical K is BHSD; its logical BHDS transpose is described
by metadata strides. Dimensions remain runtime arguments and do not specialize
compilation. The example allocates separate buffers and compares against its
FlashAttention baseline at `atol=rtol=1e-2`, with paired GPU-event timings.

### One-call execution and offline deployment

`@kernel_global` definitions are callable. Pass tensors and scalar arguments in
signature order (or by name); grid/block come from metadata, including dynamic
dimensions. The DSL body is compiled as an AST, never executed as Python.

```python
from examples.mha_attention_causal_dynshape import Attn_p2

# Compile, produce HSACO, execute once; return the output tensor itself.
stage = "compile-run"  # selected by the user
invoke = Attn_p2[dict(stage=stage)]
result = invoke(q, k, v, out, q_len, kv_len)
assert result is out

# Optional paired GPU-event timing, reusing the last call's binary and arguments.
reference, baseline_ms, kernel_ms = invoke.benchmark(baseline, warmup=10, repeat=50)
```

The default call stage is `compile-run`. `compile` returns the LLVM file's
`pathlib.Path`; execution returns the buffer arguments named by
`@kernel_global(outputs=("O",))`. A single output returns the tensor itself,
multiple outputs return a tuple in declaration order, and no outputs returns
`None`. These are existing buffers written by the kernel; returning them neither
copies nor allocates GPU storage. Output declarations form part of the DSL
metadata and do not change the GPU function ABI.

Each compilation call builds in an isolated directory. `invoke.benchmark(...)`
uses the last successful execution's binary and arguments without recompiling.
It keeps the module loaded throughout the timings and unloads it after stream
synchronization. It returns the baseline result and both timing sample lists;
correctness checks and reporting stay in the user's `run`. Calling it before a
successful execution, after compile-only, or after a failed invocation raises.
For explicit artifact management and reuse with different inputs, the lower-level
`compile_kernel(...)` / `CompiledKernel.load(...)` APIs remain available.

Compilation controls such as `stage`, `pipeline`, and `hsaco` are
reserved keyword arguments; pass ABI arguments with colliding names positionally.
Set a default pass pipeline with `@kernel_global(..., pipeline=path)`; a call's
`pipeline=...` overrides it. The causal example declares its pipeline this way,
so callers need only `Attn_p2(...)`. Compilation, binary loading, and execution
are implemented in `frisk/execution.py` and the existing compiler/runtime modules.
Mode selection, tensor creation, baseline, correctness checks, timing, and CLI
parsing belong to the user's `run` function in the example. There is no
`run_attention` or `attention_cli` wrapper.

Python does not allow keyword assignment in a subscript (`kernel[stage=...]`);
use `kernel[dict(stage=...)]` or `kernel[{"stage": ...}]`. Brackets accept the
same compilation options as direct calls, including `hsacopath` (an alias of
`hsaco`), `pipeline`, and toolchain paths. Creating this configured
callable neither compiles nor mutates the kernel. Parentheses supply ABI values.
`compile` also accepts omitted or placeholder tensor arguments because it uses
the DSL declarations only.

On machine A, no tensors, torch, HIP, or GPU are needed:

```python
llvm_path = Attn_p2[dict(stage="compile", output_dir="/tmp/frisk-builds")]()
print(llvm_path)  # <build directory>/kernel.ll
llvm_text = llvm_path.read_text()
```

Copy `kernel.ll` and the generated `GenHsaco.sh` to machine B. With the DSL
definition available on B, no metadata file is needed for kernel invocation.
In that directory, run the target toolchain without FriskExe:

```bash
LLVM_DIR=/path/to/dtk/aillvm/bin ROCM_BC=/path/to/amdgcn/bitcode GPU_ARCH=gfx936 \
  bash GenHsaco.sh kernel.ll 3 kernel.hsaco
```

On machine B, the same decorated DSL definition supplies ABI and launch metadata:

```python
Attn_p2[dict(stage="run", hsacopath="/path/to/kernel.hsaco")](q, k, v, out, q_len, kv_len)
```

All three modes generate metadata automatically from the DSL signature and
`@kernel_global` declarations. `run` parses these declarations without lowering
the kernel body or invoking FriskExe/LLVM. It neither reads nor writes an adjacent
`metadata.json`, and does not accept a metadata option. Use the DSL definition
corresponding to the binary. `Attn_p2.metadata` also exposes this declaration
metadata for inspection before any compilation.

Compilation still saves `metadata.json` as an artifact for standalone tools.
For a deployment that deliberately omits the DSL source, the lower-level
`load_kernel("kernel.hsaco")` API can still load that saved sidecar; this is
separate from the decorated kernel's automatic metadata generation.

Alternatively, copy the whole build directory, reopen it with
`CompiledKernel.load(copied_directory)`, and pass it to `llvmir_to_binary` on B.
Build manifests use relative artifact paths and also support relocated legacy
manifests. To test on B without installing Frisk, explicitly export a standalone
runner with `frisk.export`; see the standalone runner section above.

### Independent compilation and launch stages

```python
from frisk import (parse_and_get_ast, ast_to_graphir, graphir_to_llvmir,
                   llvmir_to_binary, Toolchain, CompiledKernel, build_launcher)

parsed = parse_and_get_ast(kernel)  # AST + declaration metadata; no body lowering
compiled = ast_to_graphir(parsed, output_dir="/tmp/frisk-builds")
graphir_to_llvmir(compiled, pipeline="Frisk/python/examples/attention.pipeline.json")
llvmir_to_binary(compiled, toolchain=Toolchain.detect(
    llvm_dir="/path/to/dtk/aillvm/bin", rocm_bc="/path/to/amdgcn/bitcode",
    gpu_arch="gfx936"))
print(compiled.completed_stage, compiled.skip_reasons)

# In a later process: no DSL import or recompilation required.
compiled = CompiledKernel.load(compiled.directory)
launcher = build_launcher(compiled.directory / "metadata.json")
if compiled.hsaco is not None:
    # Requires prepared GPU tensors and a working HIP runtime.
    with launcher.launch_binary(compiled.hsaco, Q=q, K=k, V=v, O=out,
                                qLen=q.shape[2], kvLen=k.shape[2]) as launch:
        launch()
```

`compile_kernel()` composes these stages. `build_launcher()` accepts a
`KernelMetadata`, metadata dictionary, or metadata file. Alternatively,
`launch_binary(binary, metadata, *args, **kwargs)` constructs the launcher and
returns the same context manager. `hip_available()` in `frisk.runtime` probes
the optional runtime and returns `(available, reason)`; explicit low-level
launch calls require a working runtime and raise on failure.

The launcher binds positional/named arguments in declaration order, converts
scalar ABI types (`index` to signed i64, i1/f16/bf16/f32/f64), evaluates launch
geometry, and checks buffer dtype, device, shape, strides, and storage bounds.
It accepts matching logical tensor views or contiguous physical storage for
dense transposed layouts such as K. Buffer arguments must be global GPU
tensors. Application-specific aliasing rules remain the caller's responsibility.
The context retains tensors and scalar storage, uses the tensor device's current
PyTorch stream, and synchronizes before unloading the module on every exit.
Existing `loaded_hsaco`/`build_attention_args` APIs remain available.

### Autotuning entry point

```python
from frisk import autotune, kernel_global, compile_candidates

@autotune("space.json")
@kernel_global(grid=(1, 1, 1), block=(256, 1, 1))
def kernel(...):
    ...

builds = compile_candidates(kernel, stage="llvm", pipeline="pipeline.json")
```

The search-space JSON uses lists, e.g.
`{"options": {"qk-tile": [32, 64], "vo-tile": [32, 64]}}`.
`kernel.autotune.configs(base_pipeline)` yields its Cartesian product in JSON
order, overlaying each candidate on the base pipeline. `compile_candidates`
builds them in isolated directories and raises on compilation failure; it does
not claim to select a fastest kernel from compilation alone.

The examples leave tuning policy to the user. Iterate over configurations
in `run`, call `Attn_p2[dict(stage="compile-run", pipeline=config)](...)`, check
correctness and compare timings using the same inputs.

## Python API

```python
import ast
import runpy
import frisk.language as fr

kernel = runpy.run_path("Frisk/python/examples/mha_attention_causal_dynshape.py")["Attn_p2"]
python_ast = kernel.ast                  # independent ast.FunctionDef copy
print(ast.dump(python_ast, indent=2))
module = fr.compile(kernel, stage="graph_ir")
module.write("blockIR_causal_dynshape.graph.mlir")
print(module.launch_config(qLen=4100, kvLen=4097))
# {'kernel': 'Attn_p2', 'gridDims': [33, 32, 1], 'blockDims': [256, 1, 1]}
```

`module.verify(tool=...)` can verify separately. An unsupported stage, such as
`block_ir`, is rejected rather than returning GraphIR under the wrong name.
Kernel source must be available in a Python file for `inspect.getsourcelines`.

## Types and binding

- `fr.global_mem(shape, dtype, strides=..., role=...)` and `fr.shm[shape, dtype]`
  describe buffers, represented by space-1/3 strided memrefs. Rank is at least
  two; shapes may contain named `fr.dim("N")` symbols and integer expressions.
- Each named dimension binds to a same-named `fr.index` parameter. It remains
  runtime data, not a specialization constant. Symbolic stride formulas are
  retained in `friskgraph.buffer_bindings`; `friskgraph.dim_args` records their
  argument positions. The existing six-argument Q/K/V/O attention pattern also
  emits `frisk.seq_len_args = [4,5,5,4]`.
- `fr.tile[(M,N), dtype]` is an immutable static positive 2D tensor value. A tile
  has no user-visible placement. Local annotations check inferred types and do
  not insert casts. Most local annotations can be omitted.
- Supported scalar types are `index`, `i1`, `f16`, `bf16`, `f32`, and `f64`.
  Masks use i1 tiles. Arithmetic tiles use floating-point types.
- `launch_config` evaluates grid expressions and checks positive runtime sizes.
  It is not a runtime launcher and does not inspect actual allocations or
  enforce physical strides against device buffers.

## Supported syntax and operations

| DSL | Generated IR |
| --- | --- |
| `constant`, scalar arithmetic/comparison | `arith` |
| `zeros`, `full` | scalar constant + `friskgraph.full` |
| `add/sub/mul/div/max`, `exp2`, `cast`, `reduce` | corresponding `friskgraph` ops for tiles |
| `gemm`, `matmul`, `online_softmax` | corresponding `friskgraph` ops |
| `mem_mask`, `mask(..., body=lambda qi,kj: ...)` | boolean mask or scalar mask region |
| `load`, `store`, `alloc_buffer(fr.shm[...])` | explicit memory effects |
| `_BlockIdx/_ThreadIdx/_BlockDim/_GridDim` | `gpu` builtins, `.x/.y/.z` or tuple unpacking |
| `with affine_for(...) as loop`, `yield_` | `affine.for` with SSA iter_args/results |
| `if_value(cond, then, else_)` or conditional expression | `scf.if` for a runtime i1 condition |

Static tuples, tuple unpacking, local annotations, aliases of DSL intrinsics,
compile-time `if`, and closure constants are supported. A runtime integer `/`
is rejected: use `//` or `fr.cdiv`. Runtime boolean conjunction/disjunction use
`&`/`|`, not Python `and`/`or`. Runtime scalar comparisons currently accept index
operands. `fr.reduce` takes `axis=0/1` and `kind="max"/"add"`.

Affine bounds support constants, index arguments, GPU IDs, enclosing induction
variables, addition/subtraction, multiplication by a constant, and floor/ceiling
division by a positive constant. `fr.minimum` forms the minimum upper bound and
`fr.maximum` forms the maximum lower bound of an affine loop. For example,
`fr.maximum(0, ((q0 + kvLen - qLen - 511) // 128) * 128)` starts a 512-key
sliding window at its first intersecting aligned KV tile. These bound helpers
are distinct from the scalar/tile operation `fr.max`. A product of two runtime
values is rejected as non-affine.
Loop-carried values must be scalar/tile values; each iteration yields the exact
same types. Loop-local names cannot escape; use `loop.results` after the loop.

Runtime conditions create separate regions. Both branches are compiled, but
their operations are emitted in their respective regions, not eagerly into the
parent block. A mask callback may contain only effect-free computations; loads,
stores and allocations are rejected. Source locations are attached to emitted
ops and errors include the Python filename, line, column, and source excerpt.

Arbitrary helper calls, Python `for/while`, runtime `if` statements with mutable
locals, arbitrary indexing, and dynamic shared allocation are not implemented.
They produce explicit diagnostics instead of silently executing Python or
generating approximate IR. Explicit advanced buffer copying and
barrier control remain separate future work. Graph-to-BlockIR storage selection
is implemented in `Frisk/src/Conversion/FriskGraphLowering`.

## Implementation

- `types.py`: scalar/tile/buffer types and immutable symbolic shape expressions.
- `kernel.py`: decorator and source/AST capture.
- `ops.py`: compiler-recognized intrinsic signatures; eager calls are errors.
- `ir.py`: typed SSA values, affine expressions, source locations, region writer.
- `compiler.py`: AST visitor, type checking, scope handling, metadata and verifier.
- `__main__.py`: file-to-GraphIR CLI and optional AST/launch-config artifacts.
