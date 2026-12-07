# Frisk Python AST frontend

This package implements the buffer/tile DSL in `blockIR_causal_dynshape.dsl.py`.
It captures Python syntax, checks types and scopes, and emits registered
`friskgraph` MLIR. The C++ `lower-frisk-graph` pass lowers it to Frisk
BlockIR; this Python package does not launch GPU code.
Python 3.10+ and the standard library are sufficient for generation. The default
verification step additionally uses the repository's `FriskGraphOpt` executable.

From the repository root:

```bash
cmake --build Frisk/build --target FriskGraphOpt -j2
PYTHONPATH=Frisk/python python3 -m frisk.language blockIR_causal_dynshape.dsl.py \
  --kernel Attn_p2 -o blockIR_causal_dynshape.graph.mlir \
  --dump-ast /tmp/attention.ast.txt \
  --dim qLen=4100 --dim kvLen=4097 --launch-config /tmp/attention.launch.json
PYTHONPATH=Frisk/python python3 -m unittest discover -s Frisk/python/tests -v
```

The CLI imports the source using `runpy`: top-level Python executes normally.
The decorated kernel body is captured, not executed. This is not a sandbox for
untrusted source files. `--no-verify` bypasses the external MLIR verifier, while
retaining the frontend's checks; use it only when the verifier is unavailable.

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

## Python API

```python
import ast
import runpy
import frisk.language as fr

kernel = runpy.run_path("blockIR_causal_dynshape.dsl.py")["Attn_p2"]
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
division by a positive constant. `fr.minimum` forms the minimum upper bound of
an affine loop. A product of two runtime values is rejected as non-affine.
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
