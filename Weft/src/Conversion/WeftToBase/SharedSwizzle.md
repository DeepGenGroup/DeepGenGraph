# Shared swizzle and grouped workgroups

Q and K use automatic row swizzles by default. Workgroup reordering is optional. The implementation does not depend on `Attn_p2`, fixed SSA names,
32 heads, a 128-dimensional head, or a fixed number of waves.

Production LDS address canonicalization runs in ThreadIR through
`weft-canonicalize-lds-addresses`, after physical storage planning, unrolling
and bounded-affine simplification. It uses symbolic affine differences and
exact evaluation of the full launch range returned by `getThreadIdRange`;
the pass has no independent hard-coded thread limit. Missing launch bounds
disable enumeration, while symbolic proofs remain available.

The resulting `weft.lds_load` retains a memref anchor, anchor indices, a signed
constant byte offset, proven alignment and the nontemporal flag. It is an
ordinary memory read, with effects bound to its source, and is not speculatable.
LLVM lowering mechanically emits the anchor GEP, a byte GEP without additional
nowrap promises, and the load. These canonicalization proofs no longer run after
LLVM translation in the production pipeline.
Pool/view byte shifts participate in alignment proofs. Unsupported dynamic
strides/offsets, unknown memory contracts and non-dominating anchors are skipped.

The legacy LLVM `CanonicalizeLDSGEPsPass` can still run independently via
`LegacyLLVMExportTest --canonicalize-lds-geps-only input.ll`. This entry point
does not run the MMAC/shared-memory export preparation. The pass considers
ordinary nonvolatile, nonatomic loads from any address-space-3 buffer, including
pointer arguments and arbitrary scalar/vector element types. It uses LLVM's
known alignment (including argument contracts and dynamic offset known bits),
with bounded exact thread-layout evaluation as an additional proof. Constant
offset rebasing requires dominance; unproven cases remain unchanged. Memory
operations are not moved or widened, and matrix-read intrinsics are not rewritten.
`script/optimize_lds_reads.py` exports an unchanged baseline and a candidate with
this pass, plus verifier results and optional matching launch configurations.

## Pipeline

1. `convert-weft-to-base` materializes logical `gpu.block_id` operations.
2. `weft-reorder-workgroups` infers DSL axes in BlockIR. The driver may
   defer the permutation to ThreadIR to preserve bounds for simplification.
   Launch dimensions remain unchanged.
3. The thread and fragment tiling passes infer consumer coordinates with
   LowerInfo. The shared planner uses the source unit stride for physical rows.
   It proves the widest supported DMA for those rows before deriving an XOR
   candidate. It publishes the selected map through `LowerInfo::shmIO` and
   allocation attributes.
4. `pack-shared-memory` (also called by `lower-weft-fragments`) reconstructs
   that `ShmDataIODesc`, rewrites every supported alias/consumer, and uses the
   inverse layout for the DMA source map. Failure of an explicit swizzle
   request is a compilation error, not a partial layout change.
5. `weft-canonicalize-lds-addresses`, after physical shared storage planning and
   thread unrolling, exposes proven constant address differences and alignment.
   `MyTest` enables it automatically when a Q/K/V swizzle is enabled. The
   `weft.lds_load` lowering preserves those facts as LLVM byte GEPs and load
   alignment; the production LLVM canonicalizer invocation has been removed.

The ownership/MMAC layout in `LowerInfo::base_layout` is unchanged. Physical LDS
swizzling belongs to `ShmDataIODesc`, not to the instruction's register layout.

For FP16 Q and K the physical rows contain BK elements. With a 128-byte
bank span and DMA128, start at byte bit 4, stop before the first row bit or
bit 7, and XOR in successive row bits starting above both the row and the
bank span. For BK=32 this gives `7:4` and `8:5`. For BK=128 it gives
`8:4`, `9:5`, `10:6`. Non-power-of-two rows limit the targets to bits
inside an aligned subrow. The planner checks the full inverse source map
and retains the plain row if the XOR gives no benefit.

For a dynamic GM pitch, the planner follows the source view to the parent
strides. A guarded async copy supplies `weft.dynamic_stride_alignment` in
bytes. For each candidate DMA width, every packet must stay on one coordinate
of each dynamic axis, with aligned, contiguous offsets on the known axes.
The inverse map retains source coordinates so lowering can use the actual
runtime pitch. Unguarded dynamic copies, including masked tails in separate
buffers, keep their existing fallback layout.

## User options

`MyTest` accepts named options without shifting its existing positional options:

```text
--swizzle-q=auto|off|on|SOURCE_BIT:TARGET_BIT
--swizzle-k=auto|off|on|SOURCE_BIT:TARGET_BIT
--swizzle-v=auto|off|on|SOURCE_BIT:TARGET_BIT
--swizzle-q-arg=N
--swizzle-k-arg=N
--swizzle-v-arg=N
--workgroup-group-size=N
--workgroup-reverse=true|false
--workgroup-flatten-batch=true|false
```

The corresponding MLIR thread-tiling pass options omit `--`; workgroup options
belong to `weft-reorder-workgroups` and omit the `workgroup-` prefix.

Q/K default to `auto` and V defaults to `off`. `on` / `1` is shorthand for `8:6`, and
`off` / `0` disables the swizzle. Bits are **byte-address bits relative to the
allocation**: target bit XORs source bit. Thus `8:6` implements
`physical_byte ^= ((physical_byte >> 2) & 64)` on the allocation-relative offset.
Explicit bit pairs override the automatically derived choice.

Argument indices refer to the lowered function ABI. They default to `-1`, which
uses string argument attributes `weft.shared_role = "q"`, `"k"`, or `"v"`.
The existing attention K-layout normalization helper adds these attributes after
validating its example ABI. Other frontends can attach them or pass explicit
indices. The generic planner traces views/transposes/casts/subviews and never
assumes that operand B is K, or that identical tensor shapes distinguish K/V.
Duplicate bindings and untraceable enabled producers are rejected in a kernel
being tiled. Functions with no block operations are left alone.

Example for an already lowered Q/V/K/O ABI:

```text
convert-weftbase-to-thread="dma-pack-mode=useKPack swizzle-k=8:6 swizzle-q-arg=0 swizzle-v-arg=1 swizzle-k-arg=2"
```

### Legality and limits

- Static, owned, supported rank-two shared tiles and complete alias components.
- Explicit role overrides require distinct byte bits in `[4,30]`. Automatic
  swizzles preserve the low bits of the widest selected DMA packet.
- Tile byte size must contain complete swizzle periods. No padding is added.
- All async producers of an alias component must agree on the layout and pass
  the all-packet proof for the selected DMA width with their actual source strides and
  alignment. The proof is repeated after view finalization.
- Scalar/vector coalescing preserves packet offsets explicitly. Collective
  matrix readers must have a proven aligned, contiguous 16-byte footprint.
- Unsupported escaping users/alias contracts are rejected for explicit requests.
  The current role planner supports async DMA producers; it does not invent a
  synchronous staging path or split DMA into smaller packets.

### Workgroup ordering

Group size defaults to zero (disabled). Workgroups must be independent.
For DSL kernels the pass matches the Q view origin against the BHSD shape
and launch grid before lowering erases the views. Inconsistent or unknown
mappings disable automatic reordering. The legacy options
`--workgroup-query-axis` and `--workgroup-head-axis` override inference.
Inputs without `weftgraph.grid` retain the legacy query/head defaults `y/x`.

The two selected axes must differ. Head requires a positive static range.
Query can also use a dynamic range derived from `weft.seq_len_args` and
`weft.query_tile`. The third axis is unchanged unless batch flattening is enabled.
For physical IDs, flatten the selected pair with the lower-numbered hardware
axis varying fastest. With query extent `Q`, head extent `H`, and
`G = min(group_size, Q)`:

```text
start  = (linear / (G*H)) * G
width  = min(G, Q-start)
within = linear % (G*H)
head   = within / width
query  = start + within % width
if reverse: query = Q-1-query
```

This remains bijective for a short last group, `group_size > Q`, unequal extents,
and either axis order. A repeated identical pass is a no-op; conflicting second
configurations are rejected. Helpers with no relevant block IDs are skipped.

### Legacy LLVM constant GEP pass

The pass first uses ScalarEvolution to prove constant pointer differences.
For nonlinear XOR layouts it also evaluates the **entire proven legal
workitem-x domain**, bounded to at most 1024 IDs. It accepts only supported pure
integer address expressions and GEPs rooted in the same shared global. Unknown
data, loop-dependent expressions and unknown calls fall back to the SCEV proof.
The register lifetime pass's marked, empty, tied-register identity asm is
recognized explicitly. A wider domain containing counterexamples prevents
rewriting. Proven allocation-relative offsets also establish load alignment.

Loads are not moved, widened, or speculated. Volatile/atomic loads are excluded;
DMA, waits, barriers and stores are untouched. GEPs do not acquire an unproved
`inbounds` promise. Backend scheduling still decides whether to emit `ds_read2`.

## Reproduction and verification

From the repository root:

```bash
cmake --build 3rd/build \
  --target MyTest ThreadTilingTest ShmDataIOTest LegacyLLVMExportTest -j 6
3rd/build/test/ShmDataIOTest
python 3rd/test/check_swizzle_passes.py
python 3rd/test/check_shared_packing.py
python 3rd/test/check_shared_buffer_aliases.py
python 3rd/test/check_thread_lds_addresses.py
bash generated_ir/swizzle_pass/generate.sh k128
OPENBLAS_NUM_THREADS=1 python generated_ir/swizzle_pass/validate.py
OPENBLAS_NUM_THREADS=1 python generated_ir/swizzle_pass/probe.py
```

`generate.sh qkv128` exercises all three independent switches; `generate.sh off`
keeps only grouped/reversed workgroups. Output is isolated under
`generated_ir/swizzle_pass/`; no measured baseline is overwritten.

The generated K-only and Q/K/V variants retain 24 `buffer_load_dwordx4 ... lds`
sites, 144 b64 LDS load sites, and 16384 bytes of shared storage. CPU delayed-DMA
execution for `(head,query)=(0,0),(1,7),(1,31)` is bitwise equal to the measured
hand-patched K/GEP winner, with equal wait/barrier/MMAC counts. The K-only probe
checks 16 unique K addresses across 256 threads, preserves the two-way bank
model, and emits eight `ds_read2_b64` in local gfx900 code generation.

These are semantic and local code-generation checks. Neither the full gfx936
assembly nor GPU runtime has been measured for the new compiler-generated IR;
address arithmetic and scheduling can still differ from the hand-patched winner.
