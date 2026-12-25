# Weft Python AST frontend

This package implements the buffer/tile DSL in `Weft/python/examples/mha_attention_causal_dynshape.py`.
It captures Python syntax, checks types and scopes, and emits registered
`weftgraph` MLIR. The C++ `lower-weft-graph` pass lowers it to Weft
BlockIR. The optional `weft.runtime` module launches compiled HIP code objects.
Python 3.10+ and the standard library are sufficient for generation. The default
verification step additionally uses the repository's `WeftGraphOpt` executable.

From the repository root:

```bash
cmake --build Weft/build --target WeftGraphOpt -j2
PYTHONPATH=Weft/python python3 -m weft.language Weft/python/examples/mha_attention_causal_dynshape.py \
  --kernel Attn_p2 -o blockIR_causal_dynshape.graph.mlir \
  --dump-ast /tmp/attention.ast.txt \
  --dim qLen=4100 --dim kvLen=4097 --launch-config /tmp/attention.launch.json
PYTHONPATH=Weft/python python3 -m unittest discover -s Weft/python/tests -v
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
from weft import build_launcher, parse_and_get_ast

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

The frontend emits `weft.kernel_signature` in GraphIR and preserves it through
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
argument list. Existing handwritten IR using only `weft.seq_len_args` retains
its legacy ABI path. Attention-specific tuning/DMA optimizations can still
require their own layouts and bindings; the general ABI does not imply that
every backend optimization supports every kernel.

## Loop expansion and pipeline hints

Use `wl.PipelinedFor(stop)` or `wl.PipelinedFor(start, stop, step=1)` for
both fixed and runtime iteration counts. The frontend chooses the lowering
before it infers loop state. Bounds can include affine expressions,
`wl.minimum` for the upper bound and `wl.maximum` for the lower bound.

| Loop | Lowering with `num_stages=2` |
| --- | --- |
| `wl.PipelinedFor(4, num_stages=2)` | Four copies of the body with constant indices and one stream group |
| `wl.PipelinedFor(i, i + 8, step=2, num_stages=2)` | Four copies at `i`, `i+2`, `i+4`, `i+6` |
| `wl.PipelinedFor(0, k, step=BK, num_stages=2)` for runtime `k` | One `affine.for` with `weft.pipeline_hint = 2` |

A constant nonzero integer step and a provable constant trip count allow
expansion, including descending ranges. An induction variable with a dynamic
base remains an SSA index. Use a constant base for tuple indexing.
`pipeline_hint` is accepted as an alias for `num_stages`. Omit both to
leave scheduling to the backend. A request for more than two stages or
additional loop attributes keeps an `affine.for` so the backend can consume
them. Runtime loops require a positive compile-time step. The explicit
`wl.static_range` form remains available for Python integer bounds.

```python
acc = wl.zeros((BM, BN), wl.f32)
for k0 in wl.PipelinedFor(0, k, step=BK, num_stages=2):
    a = wl.load(A, starts=(m0, k0), shape=(BM, BK))
    b = wl.load(B, starts=(k0, n0), shape=(BK, BN))
    acc = wl.gemm(a, b, acc)
wl.store(C, wl.cast(acc, wl.f16), starts=(m0, n0))
```

This snippet assumes full tiles. See `examples/gemm_dyn_shape.py` for masks.
In a runtime loop, an existing name assigned in the body becomes an `affine.for` iter_arg.
Initialize it before the loop and keep its type and tuple structure stable.
Scalars, tiles and nested tuples are supported. The compiler flattens tuples,
yields updated values and rebinds the names to the loop results. A zero-trip
loop preserves initial values. The induction variable and new body locals
stay inside the loop. Use `wl.store` to write a buffer.

For runtime loops, `num_stages=N` sets `weft.pipeline_hint = N`.
Both loop forms accept `attrs`. Specify the hint only once. The explicit form remains available
when you want to choose the carried values manually.

```python
with fr.affine_for(0, k, step=32, iter_args=(acc_init,),
                   attrs={"weft.pipeline_hint": 2,
                          "weft.buffer_slots": 2}) as loop:
    # Load tiles, compute, and yield the next accumulator as usual.
    ...
```

`attrs` accepts a literal dictionary or a module-level dictionary of compile-time
values. Keys must be dialect-qualified names. Values may be signed i64 integers,
booleans, strings, integer lists/tuples (dense i64 arrays), or `None` (a unit
marker). Runtime SSA values and dictionary expansion are rejected. Attributes
are emitted on that `affine.for` and preserved by GraphIR-to-BlockIR lowering;
omitting `attrs` adds no optimization hint.

`weft.pipeline_hint = N` opts into the existing MultiVersionBuffer/AutoPipeline
analysis with N stages and a default prefetch distance of N-1. N must be a
positive integer; 1 disables this automatic loop pipeline, and `None` requests
the default two stages. `weft.buffer_slots` optionally specifies independent
storage capacity, which must exceed a positive prefetch distance.
Boolean values are not stage counts.

`@kernel_global(shm_max_budget=16384)` emits the function attribute
`weft.shm_max_budget = 16384 : i64` (bytes). The `weftc` automatic pipeline path
deep-clones the module after tail peeling and before IO specialization can
clone a hinted loop. It checks remaining shared allocations after physical LDS
reuse, including unpooled storage and alignment. On overflow the compiler
restores the snapshot, removes loop hints and repeats IO specialization, so
the retry drops any full-tile and fallback loop copies created for the rejected
schedule. It tries stream/K0 scheduling first, then serial storage. Unknown
physical storage or a serial result still above the limit fails compilation.
Every retry rebuilds analyses from the restored IR; accepted candidates discard
the backup. Standalone storage/scheduling passes retain conservative early
checks because they do not own the complete lowering transaction. Omit the
option (`None`) for existing behavior; nonnegative signed i64 values are accepted.

NVIDIA targets (`gpu_arch="sm_80"`, for example) use dynamic shared memory by
default. The DCU backend keeps static LDS. After lifetime reuse and pipeline
scheduling, NVIDIA export maps the remaining allocations to aligned offsets in
one external shared buffer. Set `"dynamic-shm": false` in the pipeline options
or pass `--dynamic-shm=0` to weftc to use static storage on NVIDIA.

At the LLVM stage, `metadata.json` records `gpu_arch` and the actual per-block
byte counts under `shared_memory.static_bytes` and `shared_memory.dynamic_bytes`.
The launcher's `sharedMemBytes` is the dynamic count only. The compiler still
enforces any explicit `shm_max_budget` during scheduling. A larger budget does
not reserve additional memory at launch. To inspect a compiled kernel:

```python
compiled = compile_kernel(kernel, stage="llvm", gpu_arch="sm_80")
print(compiled.metadata.to_dict()["shared_memory"])
```

The cubin also carries the dynamic byte count in `__weft_dynamic_shared_bytes`.
With the original DSL, `kernel[dict(stage="run", cubin="kernel.cubin")](...)`
works without a sidecar. The CUDA driver launcher opts into larger per-block
allocations when necessary before the first launch. Older static cubins without
this symbol and metadata without shared memory fields default to zero dynamic
bytes.

Copy promotion is independent: `WEFT_GM_TO_SHM_MODE=async` enables the
promotion pass, which creates explicit async issues and immediate waits without
requiring a loop hint. `legacy` skips that pass. Storage versioning preserves
synchronous copies, while prefetch scheduling requires existing async copies
and matching waits; a pipeline hint never changes a copy's transfer kind.

Hints authorize analysis, not unsafe transformations: unsupported copies,
control flow, aliases or dependencies keep their serial implementation.
For dynamic GEMM, the compiler peels the K tail at runtime and versions the
full-tile loop on invariant M/N bounds and DMA alignment. The eligible branch
uses A/B double buffering with the example's explicit `MODE=async` configuration;
boundary blocks and unaligned pitches retain checked
copies, and the K tail consumes the main loop's accumulator. The user does not
need to compute `full_k`/`tail_k` or attach attributes through MLIR APIs.
This opt-in path does not require `pipeline=1`,
which selects the separate explicit `pipeline.stage/order` scheduler.

## Compile locally, launch on a separate GPU machine

All four attention examples support `--stage compile` on a CPU host. To also
create an optional standalone `run_attention.py` and `GenHsaco.sh`, explicitly
export from the resulting build directory:

```bash
PYTHONPATH=Weft/python python3 Weft/python/examples/gqa_attention_causal_dynshape.py \
  --stage compile --q-len 4100 --kv-len 4097
PYTHONPATH=Weft/python python3 -m weft.export \
  --metadata /path/to/build/metadata.json \
  --output /path/to/build/run_attention.py \
  --causal --q-len 4100 --kv-len 4097
```

Copy `kernel.ll`, `run_attention.py`, and `GenHsaco.sh` from the printed artifact
directory to the test machine. The runner embeds the matching `metadata.json`,
so that sidecar can be kept for inspection but is not required at launch.
The test machine needs Python 3.10+, HIP/DTK, compatible HIP-enabled PyTorch,
and its LLVM toolchain for generating HSACO; it does not need the Weft source,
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
PYTHONPATH=Weft/python python3 -m weft.export \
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

## Explicit D partitions and Q preloading

`examples/mha_attention_causal_dynshape_tileD.py` expresses four D partitions
directly. All five D loops use `wl.PipelinedFor(SPLIT_D)` with a known trip
count. Tuple concatenation builds the Q and PV partitions at compile time.
The outer KV loop has a runtime trip count and carries six SSA values.

```python
for kv0 in wl.PipelinedFor(0, upper, step=BN):
    for part in wl.PipelinedFor(SPLIT_D, num_stages=2):
        ...  # K load and QK accumulation
    ...      # one softmax over the completed scores
    for part in wl.PipelinedFor(SPLIT_D, num_stages=2):
        ...  # V load and PV accumulation
```

The static hint requests two alternating slots for that expansion. Each
load carries `weft.static_pipeline = [group, ordinal, trip count, slots]`.
The current scheduler supports 2 slots and 2–32 slices with one eligible
async GEMM right operand per slice. It checks source, wait, reader and LDS
lifetimes for each group. Unsupported streams keep ordinary scheduling.
Omit the hint to use the existing automatic stream selection. The backend
option `pipeline-optimize` enables stream planning by default. The outer KV loop in
this example carries `acc`, `l` and `m` and omits `num_stages`, so it can
prefetch the next K0 without duplicating every K and V allocation.

Q loads `[BM,D/4]` outside the KV loop and immediately materializes the scaled
value with `wl.to_register`. This preserves shape/dtype and lowers to an SSA
vector, ending the lifetime of each Q staging tile before the next partition.
All four Q partitions remain live in registers across the KV loop; the matrix
backend can stage a consumer operand again if its layout requires it. This
trades register lifetime for avoiding repeated global Q loads. Simply putting
four shared Q loads outside the loop would retain a full D of shared storage.

Inside the KV loop, K loads `[D/4,BN]` at `(batch,head,d0,kv0)`; all four QK
products accumulate before one online softmax. V loads `[BN,D/4]` at
`(batch,head,kv0,d0)` and updates four separate output accumulators with the same
softmax rescaling. Masks use the corresponding partition origins and shapes.
Final stores also operate on `[BM,D/4]` partitions. `wl.shm(...)` alone declares
a buffer **type**, not a storage allocation; ordinary `wl.load` already creates
the shared staging for the requested tile shape.

`@kernel_global(attention_tiles=False)` emits `weft.disable_attention_tiling`:
TileAttention is a no-op even if the pipeline JSON supplies `qk-tile`/`vo-tile`.
`None` retains the previous behavior; a tuple requests automatic tiling. Shared
packing still depends on actual lifetimes. In the automatic `weftc` pipeline,
`shm_max_budget` limits physical LDS after reuse and triggers scheduling rollback
when a candidate exceeds it; it does not constrain register spills or scratch.
The reuse analysis descends into proven block-uniform IO-specialization branches
and lets fresh storage in mutually exclusive arms share addresses, with a
collective handoff barrier. Divergent conditions and escaping/persistent storage
retain conservative lifetimes. For this example the packed shared pool is
16 KiB with the supplied causal pipeline.

After compiling the example, the exported LLVM can be checked without a GPU:

```bash
OPENBLAS_NUM_THREADS=1 python3 Weft/src/test/unittest/check_explicit_split_d.py /path/to/kernel.ll
```

This executes lane-level memory accesses, MMAC and softmax using NumPy, including
Q preload ordering, tails and empty rows. It does not model asynchronous hardware
hazards or establish GPU performance.

## GraphIR to BlockIR

```bash
cmake --build Weft/build --target WeftGraphOpt weftc -j2
Weft/build/src/test/WeftGraphOpt blockIR_causal_dynshape.graph.mlir \
  --lower-weft-graph --verify-each -o /tmp/attention.block.mlir
# The compiler accepts both the new WeftGraph and legacy Deepgengraph inputs.
Weft/build/bin/weftc --input_ir=weft.graph_ir \
  --input=blockIR_causal_dynshape.graph.mlir \
  --emit=block-ir --output=/tmp/attention.block.mlir
python3 Weft/src/test/unittest/check_weft_graph_lowering.py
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
Exactly seven operations carry `weft.online_softmax="exp2-v1"` and
`weft.softmax_role`: `running_max`, `score_shift`, `rescale_exponent`, `rescale`,
`scale_sum`, `weights`, `scale_output`. The final sum add and reductions have no
softmax-role tag. Scores are already scaled/masked; PV and final normalization
remain outside this expansion. Graph maximum operations/reductions carry
`weft.nan_propagate`, which becomes `maximum` in FragmentIR and `arith.maximumf`
in ThreadIR, preserving NaNs and signed-zero ordering without changing legacy
BlockIR's default maxnum behavior.

Global load/store masks are supported. Unmasked shared-buffer load/store is
supported; **masked shared-buffer IO is rejected**, because the existing BlockIR
copy/backend mask contract only supports global IO. Successful BlockIR lowering
does not imply that every arbitrary graph shape or floating format is supported
by the hardware backend.

## Compile and run the attention example

The executable example is `Weft/python/examples/mha_attention_causal_dynshape.py`.
Its `run()` compiles the captured `Attn_p2` and launches the six-argument HIP
kernel. Use the repository root as the working directory:

```bash
# CPU development host: emit GraphIR, BlockIR and LLVM (no torch/HIP required).
PYTHONPATH=Weft/python python3 Weft/python/examples/mha_attention_causal_dynshape.py \
  --stage compile --q-len 17 --kv-len 11

# AMD GPU host with ROCm/HIP PyTorch and the target DTK toolchain:
PYTHONPATH=Weft/python python3 Weft/python/examples/mha_attention_causal_dynshape.py \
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

SWA uses `attention.swa.pipeline.json`: the widest legal DMA for Q/K/V,
automatic Q/K row swizzles, retained Q fragments, and V double buffering. Its aligned
`fr.maximum` loop lower bound skips expired KV tiles. With BM=BN=128 and a
512-key window, each query block visits at most five tiles for aligned
`kvLen-qLen`, or six for unaligned offsets, independent of prefix length.
The compiler peels tails for nonnegative aligned dynamic lower bounds and
preserves empty loops; full KV tiles retain the unmasked DMA path.
Rebuild `weftc` after updating the compiler, and recompile SWA binaries:

```bash
cmake --build Weft/build --target weftc -j2
PYTHONPATH=Weft/python python3 Weft/python/examples/swa_attention_causal_dynshape.py \
  --q-len 4096 --kv-len 4096 --warmup 20 --repeat 100
```

Run this on the target DCU with `FA_SO_PATH` and the DTK paths configured.
CPU LLVM validation checks numerical output, bounded KV traffic, Q retention
and DMA readiness; it does not establish speedup or hardware register spills.

CPU numerical regression for the compiled example LLVM (repeat with
`--variant gqa` or `--variant swa` and that example's LLVM):

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python3 \
  Weft/src/test/unittest/check_attention_dsl_alignment.py \
  --variant mha --llvm /path/to/kernel.ll --json /tmp/mha-validation.json
```

This checks sampled workgroups against bottom-right SDPA, including all-masked
rows, decode, tail tiles, GQA head sharing and SWA boundaries, with allocation
bounds, exact stores and delayed DMA checks. GPU/FA validation remains separate.

Compiler selection is resolved on each call, in this order:
explicit `compiler=...` (examples: `--compiler`), `WEFT_EXE_PATH`,
this checkout's `Weft/build/bin/weftc`, the legacy
`Weft/build/src/weftc`, then `weftc` on `PATH`.
An invalid explicit/environment path raises an error instead of falling back.
The Python API's `env={"WEFT_EXE_PATH": ...}` overrides the process environment;
importing `weft` before setting the variable is supported. Paths can contain
spaces or `~`.

Code-object generation uses explicit `codegen=...` (examples: `--codegen`),
then `WEFT_CODEGEN_PATH`, then this checkout's `Weft/GenHsaco.sh`.
Custom scripts use the same `input.ll opt_level output.hsaco` arguments and
own their toolchain checks. Explicit `--llvm-dir`,
`--rocm-bc`, and `--gpu-arch` override `LLVM_DIR`, `ROCM_BC`, and `GPU_ARCH`.
Otherwise known DTK/ROCm installation directories are checked. The default GPU
code is `gfx936`; use the LLVM target code understood by your toolchain, not a
board/product name. `GPU_FEATURES` and `DWARF_VERSION` are inherited. Required
LLVM executables and device bitcode are checked before invoking codegen.

Each build gets a fresh directory under `Weft/build/python-kernels` in a
checkout, or `./weft-build` for a detached Python copy. `--output-dir`
overrides either default. The directory contains `kernel.ast.txt`,
`metadata.json`, intermediate IR,
per-stage logs and `build.json`. The causal example prints correctness and
timing results from its own `run` function.
`metadata.json` records the kernel symbol, ordered arguments and ABI types,
shape/stride expression trees, and grid/block. It can be loaded without the
original Python source. `build.json` records pipeline configuration, actual
completed stage, and artifacts; a failed rebuild invalidates later artifacts.

To deploy without cloning/building the repository on the test machine, copy
`Weft/python/weft/`, the desired `Weft/python/examples/` scripts and their
pipeline JSON files, the prebuilt `weftc`, and (for HSACO generation)
`Weft/GenHsaco.sh`. For example, arrange them as:

```text
/opt/weft-runtime/
  python/weft/...
  python/examples/*attention*dynshape.py
  python/examples/attention.*.pipeline.json
  build/bin/weftc
  tools/GenHsaco.sh
```

```bash
export PYTHONPATH=/opt/weft-runtime/python${PYTHONPATH:+:$PYTHONPATH}
export WEFT_EXE_PATH=/opt/weft-runtime/build/bin/weftc
export WEFT_CODEGEN_PATH=/opt/weft-runtime/tools/GenHsaco.sh
python /opt/weft-runtime/python/examples/mha_attention_causal_dynshape.py \
  --stage compile --output-dir ./artifacts
```

This LLVM-only step needs neither torch nor a GPU. For `compile-run`, also
configure the target's `LLVM_DIR`, `ROCM_BC`, `GPU_ARCH`, HIP-enabled PyTorch
and `FA_SO_PATH`. For `run --hsaco ...`, weftc and the codegen toolchain are
not used. Use a weftc build compatible with the copied frontend's IR and
pipeline options, and ship any shared libraries it needs (`ldd weftc`).

The causal attention preset is `Weft/python/examples/attention.causal.pipeline.json`.
It lists backend options and two `WEFT_*` environment settings. For a minimal
configuration using legacy copies, start with the following JSON.

```json
{"options": {"math": "approx"}}
```

Pass `--pipeline /path/to/pipeline.json` to override it. `options` maps backend
option names (without `--`) to values; the backend diagnoses unknown options.
Stage input/output routing and `threads`/`block-warps` cannot be overridden
here: launch geometry belongs to the DSL. `environment` supports `WEFT_*`
variables; target/toolchain settings have separate arguments. The generic
compiler defaults to strict math, while this attention preset uses approximate
math. A supplied options object overlays compiler defaults.

With `math="approx"`, Python sets omitted `mask-add-bypass`, `local-reduce`
and `defer-lane-sum` modes to `"approx"`. Explicit values take priority.
Use `"off"` to disable any of them individually. Direct invocations of
`weftc` still default all three to `"off"`. For switches, JSON `true` and
`false` become `1` and `0` on the command line. Numeric budgets and widths
remain integers. The causal preset takes both tile sizes from the DSL's
`attention_tiles=(32, 32)`.

The causal examples declare `@kernel_global(finite_scores=True)`. This emits
the unit attribute `weft.finite_scores` and promises that scores before causal
mask addition are finite, including masked positions. Leave it unset if NaNs
or infinities are possible. With `math="approx"`, the tiling pass may use
this contract to select the score or negative infinity directly. Otherwise
automatic lowering retains the addition and only narrows proven coordinates.
The contract does not enable global fast-math flags.

### Full attention pipeline options

The inventory follows `src/main.cpp`, its delegated option parsers in
`src/Conversion/ConvertToLLVM`, and the workgroup/swizzle pass definitions.
These are the CLI options exposed by **weftc**, not every internal MLIR pass
option. The causal preset omits most defaults. The compiler infers the query and head
axes from the Q tile origins, tensor shape and launch grid. It skips workgroup
reordering if it cannot establish a consistent mapping. Existing explicit
axis overrides still take precedence.

The scheduler chooses a two- or four-way interleave for independent MMA
chains with ready matrix operands when the register budget permits it.
With `math="approx"`, the compiler can delay rebasing a fully matched online
normalization recurrence. At LLVM O3 it independently rebuilds long, seeded
FP32 min/max reductions over vector elements. Explicit CP-SAT schedules
disable these automatic rewrites.

For triangular masks, the compiler tests whether the whole workgroup can
skip elementwise comparisons on a clear tile. Strict math retains the
floating-point addition. With approximate math and LLVM O3, the compiler
also tries to move the cross-lane maximum into the rebase branch when
local maxima yield the same wave vote and empty-row state.

For approximate attention with LLVM O3, the late LLVM pass
uses the selected GPU architecture and loop dataflow to choose address reuse,
64-bit accumulator initialization, overlap of P packing with PV operations,
and relative mask comparisons with inline constants. The last transformation
checks the clipped row bounds and column mapping independently of the
`softmax-fragments` schedule.
The current hardware model enables these candidates on BW1000 (`gfx936`).
The target recorded in `build.json` also applies when resuming compilation.

| Options | Values / meaning |
| --- | --- |
| `pipeline` | `0/1`: legacy manual software-pipeline scheduling. |
| `reorder`, `pack-shared` | `0/1`: fragment instruction reordering and source-order LDS layout planning. |
| `wmma-layout` | `3.1/shared`, `3.2/shuffle`, `3.3/b-permute`, `3.4/inner-inst-b-permute`. |
| `math` | `strict`, `mmac`, `mmac-exp2`, `mmac-recip`, `approx`. |
| `qk-tile`, `vo-tile` | Nonnegative; `0` uses automatic selection, including DSL attention tile hints. Hardware/lowering restrictions still apply. |
| `register-lifetimes`, `fuse-mask-add` | `0/1` for lifetime optimization and mask/add fusion. |
| `lds-reuse-words` | Nonnegative word budget for LDS reuse. Zero disables this optimization. |
| `dma-pack` | `legacy`, `useKPack`, `noKPack`; non-legacy modes require async copies. |
| `dma-export` | `split32`, `hcu128`, `asm128`; target/toolchain support differs. |
| `shared-copy-constraints` | Empty disables; otherwise `arg:bytes[:src:dst],...`. |
| `k-dma`, `k-dma-arg` | Compatibility spelling for early shared-copy constraints: `128/64/64-swizzle` and a nonnegative argument index. |
| `swizzle-q`, `swizzle-k`, `swizzle-v` | `auto` (Q/K default), `off` (V default), `on` (8:6), or `source:target` LDS byte-bit XOR. Automatic XORs preserve the widest legal DMA packet. |
| `swizzle-q-arg`, `swizzle-k-arg`, `swizzle-v-arg` | `-1` uses DSL role metadata; nonnegative values explicitly select the buffer argument. |
| `auto-pipeline-slots` | Nonnegative; `0` uses loop annotations. |
| `auto-pipeline-distance` | `-1` uses hints; `0` only versions buffers; positive values specify distance. |
| `pipeline-optimize` | Defaults to `true`. Try matrix-copy double buffering and cross-iteration prefetch independently. Use `false` to disable both while retaining dynamic loop hints. |
| `ablate` | Disable one automatic optimization with `global-prefetch`, `fragment-retention`, `lds-prefetch`, `address-hoist`, `acc-init-mov64`, `pv-pack-interleave`, `causal-mask` or `relative-mask-immediates`. These are independent of `pipeline-optimize`. |
| `qk-interleave` | `0/1/2/4`: disabled, guarded serial, or interleaved MMA chains. |
| `qk-guard-group`, `pv-guard-group` | `-1..32`; defaults are `2` and `-1`. |
| `qk-prefetch-words` | Nonnegative per-thread budget; default `32`. |
| `causal-mask` | Defaults to `auto`. Compatibility overrides are `off/i32/finite`. Explicit `finite` assumes finite scores and ignores signed-zero distinctions. |
| `relative-mask-immediates` | Automatic on supported targets. Legacy `0` disables the transform and `1` keeps the target and IR checks. |
| `mask-add-bypass` | `off/approx`; `approx` requires `math=approx`. |
| `softmax-fragments` | `off/fragment/pv`. |
| `rounding` | `rne` (default) rounds to nearest, ties to even. With `math=approx` or `math=mmac-exp2`, `rtz` rounds eligible FP32 softmax weights toward zero when packing them into FP16. |
| `local-reduce` | `off/legal/approx`; `approx` requires `math=approx`. |
| `local-reduce-chains`, `local-reduce-min-inputs` | Chains `2..16`; minimum inputs must be at least twice the chains and at most `2048`. |
| `local-reduce-ops` | `all` or a comma-separated subset of `add,mul,and,or,xor,min,max`. |
| `defer-lane-sum` | `off/legal/approx`; `approx` requires `math=approx`. |
| `defer-lane-sum-wave-size` | `0` leaves the contract to the driver; enabled weftc lowering requires wave64, so an explicit value must be `64`. |
| `workgroup-group-size` | `0` disables; positive values group query tiles by head. |
| `workgroup-reverse` | String `"false"/"true"`; reverses query order when grouping is enabled. |
| `workgroup-flatten-batch` | Group batch and head together for a query/head/batch grid in `x/y/z` order. Defaults to false. |
| `hoist-lds-bases`, `hoist-lane-shuffles` | Both default to `1`. Set either to `0` to disable that hoist. |
| `simplify-loop-control` | `0/1`; default `1`. Local duplicate waits and barriers are always coalesced. |
| `llvm-cleanup` | `both/early/late/none`; strict math skips cleanup. |
| `llvm-opt` | `0/3`: LLVM export optimization, separate from later binary-codegen optimization. |
| `cpsat-export`, `cpsat-import`, `cpsat-baseline` | Empty disables; nonempty paths enable the CP-SAT workflow. |
| `cpsat-loop` | Empty selects automatically; explicit selector is `function:affine-preorder-id`. |
| `cpsat-unroll-max-trip-count`, `cpsat-unroll-max-expanded-ops` | Unsigned preparation limits; defaults `0` and `2048`. |
| `cpsat-dump-ir`, `cpsat-stop-after` | Optional IR dump path and `0/1` stop switch. |
| `dump-weft-passes` | Set to `1` to log MLIR after each Weft pass in `block-to-llvm.log`. Defaults to `0`. |
| `analyze-register-pressure`, `dump-llvm-passes` | `0/1` diagnostic switches. Both default to `0`. |
| `WEFT_GM_TO_SHM_MODE` | Environment string: `legacy/async/sync/hybrid`. |

The compiler infers DMA alignment per tile from shared allocation alignment,
strides and view offsets. For external pointers without a proof, the kernel
checks the tile address and falls back to ordinary copies on misalignment.

ThreadIR always simplifies affine divisions and remainders proven by loop
bounds. Outside CP-SAT, the thread-compute group removes a trailing barrier
only when both the next iteration and the loop exit provide the required waits.

The causal preset pins `llvm-opt=3`. Remove that key to restore the Python
`opt_level`-derived export setting. Binary code generation still follows
`--opt-level`. The preset also pins `dma-export=asm128`. Changing the
environment alone will not override an explicit JSON exporter. Non-legacy `dma-pack` needs
`WEFT_GM_TO_SHM_MODE=async`.

CP-SAT needs `pipeline=0` and takes over fragment scheduling, disabling several
heuristic scheduling paths. Empty path values keep it disabled. Use absolute
paths for external schedule files: the compiler runs inside each build
directory. `cpsat-stop-after=1` intentionally stops before LLVM emission; use
weftc directly for that workflow, since the Python LLVM stage requires an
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
are implemented in `weft/execution.py` and the existing compiler/runtime modules.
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
llvm_path = Attn_p2[dict(stage="compile", output_dir="/tmp/weft-builds")]()
print(llvm_path)  # <build directory>/kernel.ll
llvm_text = llvm_path.read_text()
```

Copy `kernel.ll` and the generated `GenHsaco.sh` to machine B. With the DSL
definition available on B, no metadata file is needed for kernel invocation.
In that directory, run the target toolchain without weftc:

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
the kernel body or invoking weftc/LLVM. It neither reads nor writes an adjacent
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
manifests. To test on B without installing Weft, explicitly export a standalone
runner with `weft.export`; see the standalone runner section above.

### Independent compilation and launch stages

```python
from weft import (parse_and_get_ast, ast_to_graphir, graphir_to_llvmir,
                   llvmir_to_binary, Toolchain, CompiledKernel, build_launcher)

parsed = parse_and_get_ast(kernel)  # AST + declaration metadata; no body lowering
compiled = ast_to_graphir(parsed, output_dir="/tmp/weft-builds")
graphir_to_llvmir(compiled, pipeline="Weft/python/examples/attention.causal.pipeline.json")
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
returns the same context manager. `hip_available()` in `weft.runtime` probes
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
from weft import autotune, kernel_global, compile_candidates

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
import weft.language as fr

kernel = runpy.run_path("Weft/python/examples/mha_attention_causal_dynshape.py")["Attn_p2"]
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

- `fr.global_mem(shape, dtype, strides=..., role=..., alignment=...)` and `fr.shm[shape, dtype]`
  describe buffers, represented by space-1/3 strided memrefs. Rank is at least
  two; shapes may contain named `fr.dim("N")` symbols and integer expressions.
- Optional `alignment` promises the byte alignment of the actual argument
  pointer. Use a positive power of two. The Python launcher checks
  `tensor.data_ptr()`, including the storage offset, and rejects a mismatch.
  Direct HSACO callers must honor the same contract. Omitting the argument
  keeps automatic checks. Shared allocations use `alloc_buffer(..., alignment=...)`.
- Each named dimension binds to a same-named `fr.index` parameter. It remains
  runtime data, not a specialization constant. Symbolic stride formulas are
  retained in `weftgraph.buffer_bindings`; `weftgraph.dim_args` records their
  argument positions. The existing six-argument Q/K/V/O attention pattern also
  emits `weft.seq_len_args = [4,5,5,4]`.
- `fr.tile[(M,N), dtype]` is an immutable static positive 2D tensor value. A tile
  has no user-visible placement. Local annotations check inferred types and do
  not insert casts. Most local annotations can be omitted.
- Supported scalar types are `index`, `i1`, `f16`, `bf16`, `f32`, and `f64`.
  Masks use i1 tiles. Arithmetic tiles use floating-point types.
- `launch_config` evaluates grid expressions and checks positive runtime sizes.
  It is not a runtime launcher and does not inspect actual allocations or
  enforce physical strides against device buffers.

For example, `A = fr.global_mem((M, K), fr.f16, strides=(K, 1), alignment=16)`
lets the dynamic GEMM skip the check on A's pointer. Each FP16 row spans
`2 * K` bytes, so the 16-byte DMA path still checks that K is divisible by 8.
B's pointer and N stride are independent. Copy offsets, tile bounds and
tails retain their own checks.

## Supported syntax and operations

| DSL | Generated IR |
| --- | --- |
| `constant`, scalar arithmetic/comparison | `arith` |
| `zeros`, `full` | scalar constant + `weftgraph.full` |
| `add/sub/mul/div/max`, `exp2`, `cast`, `reduce` | corresponding `weftgraph` ops for tiles |
| `gemm`, `matmul`, `online_softmax` | corresponding `weftgraph` ops |
| `mem_mask`, `mask(..., body=lambda qi,kj: ...)` | boolean mask or scalar mask region |
| `load`, `store`, `alloc_buffer(fr.shm[...])` | explicit memory effects |
| `_BlockIdx/_ThreadIdx/_BlockDim/_GridDim` | `gpu` builtins, `.x/.y/.z` or tuple unpacking |
| `with affine_for(...) as loop`, `yield_` | `affine.for` with SSA iter_args/results |
| `if_value(cond, then, else_)` or conditional expression | `scf.if` for a runtime i1 condition |

Static tuples, tuple unpacking, local annotations, aliases of DSL intrinsics,
compile-time `if`, and closure constants are supported. A runtime integer `/`
is rejected: use `//` or `fr.cdiv`. Runtime boolean conjunction/disjunction use
`&`/`|`, not Python `and`/`or`. Runtime scalar comparisons currently accept index
operands. Index operands also support bitwise `&`/`|`; their results are not
affine loop bounds. Truncating an index with a bit mask requires a range proof
at the call site (the SWA example narrows only its bounded relative distance,
not sequence lengths or addresses). `fr.reduce` takes `axis=0/1` and
`kind="max"/"add"`.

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
is implemented in `Weft/src/Conversion/WeftGraphLowering`.

## Implementation

- `types.py`: scalar/tile/buffer types and immutable symbolic shape expressions.
- `kernel.py`: decorator and source/AST capture.
- `ops.py`: compiler-recognized intrinsic signatures; eager calls are errors.
- `ir.py`: typed SSA values, affine expressions, source locations, region writer.
- `compiler.py`: AST visitor, type checking, scope handling, metadata and verifier.
- `__main__.py`: file-to-GraphIR CLI and optional AST/launch-config artifacts.
