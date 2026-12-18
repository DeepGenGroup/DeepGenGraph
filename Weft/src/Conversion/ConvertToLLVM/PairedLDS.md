# Generic paired LDS prefetch

## FragmentIR read-ahead in the heuristic MyTest pipeline

The driver estimates the read-ahead window from loop-carried state, retained
fragments and MMA operand widths. Use `--ablate=lds-prefetch` to disable it.
The internal overrides `--k-lds-prefetch=N` and `--k-tail-prefetch=M` still
set explicit distances for replaying experiments. `weft-prefetch-fragment-lds` runs after
invariant fragment retention and before async-copy scheduling. It exposes
small static MMA fragment loops, folds coordinates and deduplicates reads,
then advances shared `load_frag` operations before independent `gemm_frag`
operations. Distance counts MMAs before the first consumer, not block tiles.
Startup is bounded separately for a fresh accumulation: only the next MMA's
operands are additionally issued before MMA 0. Reads for consumers 2 and later
start no earlier than MMA 1. A carried accumulator, traced through ordinary
register dataflow to a preceding MMA in the same block, retains the full
window across memory epochs. A wait does not reset this accumulation state.
The two bootstrap reads can still form a physical pair in ThreadIR. Existing
earlier reads are not sunk.
The second distance permits lane-local reductions. It also caps the window
of an epoch whose MMA results feed a fragment reduction at its boundary,
before the wide sweep moves any reads. The reduction's lane-local work is
not exposed until later lowering, and a second sweep cannot undo an earlier
wide hoist. Unrelated reductions do not cap the window. Wave reductions remain
motion boundaries. All MMA and FP computation order stays unchanged. Writes, DMA,
waits, barriers, unknown operations, nested regions and authored schedules
bound motion. Address dependencies must be available or independently
speculatable integer/descriptor computations. Zero distances disable this
additional pass and its early unrolling. The pre-existing fragment-loop
lookahead is independent.

The pipeline options are `lds-prefetch-distance` and
`lds-reduction-prefetch-distance`. The standalone pass uses `distance` and
`reduction-distance` (both 0..8). Loop expansion has a 16384 added-operation
budget and a 256-iteration limit. Distances bound read-ahead, but are not a
physical VGPR budget; register allocation and performance require target
validation.

FragmentIR records MMA anchors using `weft.lds_prefetch_anchor`. Fragment
lowering and MMA legalization preserve those anchors. After physical LDS
address canonicalization, MyTest runs
`weft-thread-prefetch-paired-lds window=fragment distance=0` before the
remaining ThreadIR compute schedules. This mode closes encodable b64 pairs
inside the FragmentIR issue window and then inserts compiler guards around
the planned anchors. With a FragmentIR plan, a later read can join an earlier
outstanding read across independent MMAs, but never across the earlier read's
first consumer, DMA, waits, writes, regions or existing guards. Only the later
read and proven integer address dependencies move; no new prefetch anchor or
distance is selected. Without a FragmentIR plan, closure stays between MMAs.
Logical issue slots emptied by pair closure no longer need a guard; other
anchors, including those for unsupported reads, remain protected.
For register inline-asm anchors, ThreadIR also records `weft.scheduled_mma`.
LLVM translation preserves their sideeffect bit and gives them an artificial
inaccessible-memory effect matching the compiler guards. Export-contract
completion preserves that annotation. Ordinary unanchored register MMAs keep
their pure contract. This prevents LLVM O3 from sinking a scheduled MMA out of
its guard bracket; bracket placement in MLIR alone is insufficient. No LDS
memory effect, assembly memory clobber or hardware synchronization is added.
Unpairable reads retain their planned overlap and guards.
Pairing is an opportunity for backend read2 selection,
not a promise that read2 will be selected. MyTest no longer runs the legacy
address/reduction prefetch schedules after PV/softmax scheduling.

The initial single-MMA-gap restriction was too narrow: swizzled reads placed
on opposite sides of successive anchors could never pair. In the full-D BK32
noncausal case it produced 16 physical pairs and 32 single reads. Closing
outstanding pairs before materializing guards recovers 32 pairs and removes
16 empty anchors. The supplied gfx936 assembly showed the main QK loop going
from 32 paired instructions to 16 paired plus 32 single instructions, with
wait instructions increasing from 40 to 56; target performance must still be
measured after the correction.

The subsequent gfx936 run recovered all 32 QK pairs and reduced QK waits from
56 to 40, but its speedup was 1.046 versus the reference's 1.054. Its first QK
MMA followed five read2 instructions and both swizzled address bases; the
reference began with one read2 and put later address setup after MMA 0.
The first startup correction applied at every epoch and regressed to 1.043:
all four QK epochs started with one read2 followed by lgkmcnt(0), whereas the
reference used that startup only once and filled the middle epochs eagerly.
The dataflow distinction above limits startup protection to fresh accumulation.
The reduction-tail cap also prevents distance 8 from preempting distance 4
before the reduction is expanded. These changes require another target run;
matching issue structure alone is not a measured guarantee of restored speed.

CP-SAT remains separate and disables this heuristic path. Legacy standalone
ThreadIR `address`, `register` and `reduction` modes remain available.

Regression: `python3 test/unittest/check_fragment_lds_prefetch.py`.

## Standalone ThreadIR scheduling modes

The canonical pass is `weft-thread-prefetch-paired-lds`, with
`distance=0..8 window=address|register|reduction`. The default register window
accepts ordinary speculatable register ALU, including independent add/mul/select
operations. It does not require an attention reduction or a loop-tail position.
Supported aligned 64-bit reads may feed either MMA A or B operands.

```sh
build/test/ThreadTilingTest input.mlir \
  '--weft-thread-prefetch-paired-lds=distance=4 window=register'
```

`address` retains the conservative address/view/MMA window. `reduction`
retains the older reduction-aware selection and is used by the legacy tail
pipeline alias. These modes remain standalone compatibility entry points;
MyTest uses the FragmentIR path described above. No separate tail pass exists.

New pairs use `weft.lds_pair`, with unique identifiers across repeated runs.
Function attributes `weft.lds_prefetch.<window>` record distance and are
preserved in LLVM passthrough attributes. Existing pairs and guards remain
boundaries; another run may schedule newly introduced unprotected regions.
Reapplying the same configuration without new opportunities is a no-op; a
conflicting distance for an already recorded window is rejected.

## Previous ThreadIR production pipeline

Before FragmentIR read-ahead, MyTest performed all three schedules before async/GPU/LLVM lowering, after
physical LDS address canonicalization, thread unrolling, local reductions,
deferred lane sums and PV interleaving:

1. `weft-thread-prefetch-paired-lds` (`distance=0..8 window=address`).
2. `weft-thread-schedule-softmax-fragments` (`mode=off|fragment|pv`).
3. `weft-thread-prefetch-paired-lds` (`distance=0..8 window=reduction`).

The existing MyTest CLI options retain their meanings and defaults. The LDS
passes compare explicit `weft.lds_load` storage/anchor/byte offsets and
alignment, fold exact vector extract/reassemble identities, and deduplicate
ordinary reads only within a write-free epoch. Pairing, distance, SSA checks,
same-block motion and synchronization boundaries follow the LLVM design below.
Pure vector wrappers may remain in ThreadIR regions; only loads and checked
integer address dependencies are hoisted. Tail excludes already protected
loads and requires a local reduction.

The physical-address proof propagates the common guaranteed alignment of
both `arith.select` arms. This includes the byte shift of each pool view;
an unknown or less-aligned arm weakens the result. This preserves alignment
for ping-pong slots without assuming a particular iteration or selected arm.

Softmax matching uses vector `math.exp2 -> arith.truncf` and the actual MMAC A
uses. A same-block pure `arith.subf`, `arith.addf`, or `arith.select` exponent
producer may travel with the packet; other exponent producers stay fixed.
This covers stable score-minus-max and unshifted score-plus-mask forms without
changing either algorithm. Shared producers are emitted once. Matching does
not depend on the register-lifetime pass's empty asm identities.
The existing FP32 sum DAG and vector wrappers are scheduled
when ready, including broadcasts, shape casts and vector FP32 additions in
the lane-local recurrence. Leaving these wrappers fixed would force the entire
exp2 row ahead of PV despite moving the casts. Scheduling preserves arithmetic,
FP flags, the reduction DAG, and memory/MMAC operation order. Unknown effects and nested-region uses reject scheduling.
The same fragment and PV modes remain available. Compiler scheduling guards
are emitted directly in ThreadIR and survive ordinary lowering.

Applied schedules are recorded on functions and in LLVM passthrough attributes.
The LLVM register-lifetime pass preserves an existing softmax schedule while
still materializing its conversion identities for downstream packing. MyTest
does not call the three LLVM scheduling functions. Their LLVM implementations
and public scheduling APIs have been removed.
`LegacyLLVMExportTest` rejects all three options (including off/zero); the two
old source files retain CLI parsing only for MyTest. The LLVM descriptions and
measurements below are historical and cannot be replayed by the current binary.
The generic EarlyCSE/InstCombine cleanup formerly bundled with LLVM LDS
prefetch remains as `canonicalizeLLVMExport`: DMA lowering creates duplicate
resource descriptors which must be folded before cross-iteration K0 analysis.
It contains no pairing or scheduling logic.

Tests: `python3 test/unittest/check_thread_fragment_schedules.py` and
`python3 test/unittest/check_generic_thread_scheduling.py` from this directory.
Reproduction with the parameters of `thread_pv_interleave/noncausal/kernel.o3.ll`:
`python3 generated_ir/thread_fragment_schedules/generate.py`. Output, full
commands and verification records are in that directory's `noncausal/` folder.

## Historical LLVM implementation (removed)

`--k-lds-prefetch=0..8` controls a final LLVM function pass. Zero is the
default and leaves the export unchanged. A nonzero value is the maximum
number of independent MMAC instructions to move a read pair ahead of its
first consumer. `TuneAttention.py` accepts the same key with `--set` or
`--sweep`. `online-vdb-k64-lds2` enables distance 2 on the existing DMA64
configuration; the older `online-vdb-k64` preset remains unchanged.

The pass runs after PV interleaving, V buffering and K DMA/layout conversion.
Enabled runs perform EarlyCSE, InstCombine and EarlyCSE before scheduling,
to eliminate repeated reads and expose common pointer bases. It recognizes
ordinary aligned `<4 x half>` LDS loads used exclusively as the B operand
of supported register MMACs. In attention these are K loads; in another
GEMM they may be B. Matrix V readers and the A operand are not selected.

Within a single basic block, DMA, stores, fences, hardware waits/barriers,
wave operations, existing scheduling hints and unknown operations split
the movable regions. Loads never move across these boundaries. Pairing
requires the same pointer base and an encodable constant byte difference:
normal read2 offsets are preferred, followed by read2st64. Ties use the
first MMAC consumer. Neither SSA names, old assembly register numbers,
fixed tile sizes, nor global argument positions select the pairs.

All selected pairs in a region are first closed by hoisting the later
read and its pure address dependencies. Complete pairs are then hoisted
before an independent MMAC, without delaying any load. Before committing,
the pass checks SSA order and that no scheduling hint splits any selected
pair. It brackets each anchor with a `weft.sched_barrier`, lowered to
`llvm.amdgcn.sched.barrier(mask)`. Ordinary windows protect memory and MATRIX
with allow mask `0x406`; reduction windows also protect VALU with `0x404`.
Finalized Fragment anchors use `0x404` because their shared marker includes
reduction windows. These are compiler scheduling hints, not workgroup
synchronization. It preserves
MMAC order, floating-point flags, DMA and hardware synchronization order,
and shared-memory capacity. Unsupported movements are skipped and reported.

The deterministic address-based pairs can differ from the historical
assembly-derived pairing table. The optimization implements paired prefetch
and protection, not a promise of bit-identical target assembly. Target
code generation still decides read2 selection, waits, registers and speed.

The function attribute `weft.k_lds_prefetch` records the applied distance.
Repeated application with the same distance is a no-op. Conflicting explicit
reapplication fails instead of silently stacking scheduling hints.

Tests: `python 3rd/test/check_paired_lds.py` and
`python -m unittest script.test_tune_attention`. Attention IR and numerical
validation are saved under `generated_ir/noncausal_k_lds_prefetch_pass/`.

## Completion across local reductions

`--k-tail-prefetch=0..8` enables `PrefetchPairedLDSTailPass`, independently of
the original option. The default is zero. It runs after the original K LDS
prefetch and softmax-fragment scheduling in both `MyTest` and
`LegacyLLVMExportTest`; `TuneAttention.py` accepts it in `--set` and `--sweep`
and records `k_tail_prefetch_reports` in the IR facts. For example, retain
`--k-lds-prefetch=8` and add `--k-tail-prefetch=4`.

The name refers to the motivating QK tail, not a hard-coded loop position.
The pass examines every basic block and finds unprotected aligned b64
MMAC B loads in regions containing local FP max/min or addition. It allows
`extractelement`, `insertelement`, `shufflevector`, `extractvalue`,
`insertvalue`, ordinary `fadd`, and unconstrained `maxnum`, `minnum`,
`maximum`, `minimum` intrinsics to remain in a region. These operations do
not move or change their operands, flags or evaluation order. Only whole
read pairs and their pure address dependencies are hoisted, using the same
address-based matching and SSA checks as the original pass. No kernel name,
SSA name, tensor shape, fixed LDS capacity, 128-byte spacing, or particular
softmax layout is required. Supported MMAC operand types and aligned LDS
load types still follow the b64 register-MMAC matcher described above.

Unlike the original entry point, completion does not run CSE/InstCombine
or rebuild an already measured IR. Existing `weft.k_lds_pair` and
`weft.k_tail_pair` loads are boundaries, as are all existing scheduling
hints, other memory accesses, DMA, fences, waits, hardware barriers, wave
operations, constrained FP and unknown calls, even unknown readnone calls.
Regions without a recognized local reduction are not scheduled. `strictfp`
and `optnone` functions are skipped. The pass adds no hardware synchronization
and does not move instructions across basic blocks.

New pairs use `weft.k_tail_pair`; new scheduling guards and the applied
function distance use `weft.k_tail_prefetch`. Successful repeated application
with the same distance is a no-op; a conflicting distance is rejected by the
module entry point. To compare distances, start from the original input.
Skipped functions are not marked. Diagnostics report successful regions,
pairs, moved pairs, anchors and the number of examined reduction regions.
The first pair may still require an immediate wait: it has no earlier
independent MMAC inside its region.

The measured artifact had `1.707992 ms` before completion and `1.691346 ms`
with distance 4 (about 0.97% lower); distances 2 and 8 were also faster in
the supplied `pmc_test.log`. These are artifact measurements, not a claim
that the transformation improves every kernel. The C++ pass reproduces the
2/4/8 experiment's complete instruction sequence, operands and flags on
that baseline, ignoring metadata and attribute numbering after LLVM22 text
legalization. The pass versions still need target GPU measurements.

Tests: `python3 3rd/test/check_paired_lds_tail.py`, the original
paired-LDS and softmax-fragment regressions, and
`python3 -m unittest script.test_tune_attention`. Pass-exported IR,
structural comparisons, CPU numerical/LDS-epoch validation, GPU test scripts
and the full `MyTest` smoke path are in
`generated_ir/noncausal_qk_tail_prefetch_pass/`.

## Cross-iteration K0 prefetch with sum lifetime constraints

In `weftc`, `--pipeline-optimize=true` (default) allows the shared-memory
planner to prefetch the first K slice of the next iteration. LLVM preserves
the sum anchors for accepted plans. `TuneAttention.py` accepts
`--sweep 'pipeline-optimize=false;true'` to compare both stream optimizations.
Only the standalone `LegacyLLVMExportTest` uses `--cross-bn-k0=1` to run
`PrefetchNextKPass` directly on LLVM IR.

The pass implements the measured `k0_sum_anchor.ll` strategy, not the optional
address-rematerialization or delayed-issue experiments. The supplied log
records 1.663345 ms for that strategy versus 1.691346 ms for QK-tail-only.
Earlier cross-iteration prefetch without sum constraints used 256 VGPR and
four spilled values: all 64 denominator FP32 additions were sunk into the
block following the new prefetch guard. The pass therefore combines the
DMA movement with tied-register empty-asm identities after the exact scalar
FP32 additions in loop-carried sum recurrences. The identities are convergent,
nounwind, willreturn and memory(none), with side effects preventing deletion
or sinking of the complete reduction across the guard. FP operands, flags,
order, MMAC order, LDS size, waits and hardware barriers are preserved.

Matching is independent of SSA/kernel names, head count, fixed tile sizes,
packet counts, the numeric loop bound and the absolute LDS slot displacement.
The supported export is an AMDGPU wave64 kernel with a fixed 1D workgroup,
one static LDS allocation, and a single two-block loop (condition/PHIs plus
compute/latch). The loop starts at zero and advances by one. Its invariant
bound must be available in the entry block and proven nonnegative by LLVM
known-bits analysis. Both `IV < bound` (with a proven nonzero bound) and
`IV <= bound` are supported, including inverted exit tests and swapped
comparison operands. This covers causal `IV <= queryTile` without adding
one to the bound or speculatively reading a future tile. It is a final-export
pass before O3 loop canonicalization; already-folded one-block loops,
potentially zero-trip or unproven bounds, nested loops, nonuniform control, strictfp/optnone functions
and unsupported memory/address expressions are skipped with diagnostics.

The first exact buffer_load_dwordx2/x4-to-LDS group is K0. The pass evaluates
the restricted LDS address DAG for every workgroup lane, including swizzles
and readfirstlane, using the shared LDS address evaluator. It rejects
overlapping packet writes, unknown addresses and any overlap with final-PV
reads. It requires the original K0 ready wait/publication, final-PV ready
wait/publication, final reader handoff and a released prologue LDS region.
Unknown calls, memory effects, volatile/atomic reads and unexpected writes
are rejected before mutation. The new DMA source is the original address DAG
with the induction value replaced by its successor, not an assumed tile-byte
offset. Prologue priming uses zero; future issue reuses the loop's unsigned
comparison (`next < bound` or `next <= bound`).
No extra iteration, global load, workgroup barrier or LDS allocation is added.

The sum constraints are discovered by walking loop-carried SSA values back
through arithmetic/aggregate wrappers, stopping at loop PHIs and MMAC/exp/max
calls. They do not depend on temporary names or local-reduction metadata.
Successful application is marked `weft.cross_bn_k0="sum-anchor-v1"`; repeated
application is a no-op. New constraints carry `weft.cross_bn_sum_anchor`.
Failed matching does not mark or partially rewrite the function.

Tests: `python3 3rd/test/check_cross_bn_k0.py`, the V-double-buffer,
softmax-fragment, paired-LDS and tail regressions, and the tuning-script tests.
Pass-exported IR, comparison against the measured instruction graph (ignoring
SSA names, debug metadata and attribute numbering), CPU numerical/delayed-DMA
checks, a complete MyTest smoke export and GPU scripts are under
`generated_ir/noncausal_cross_bn_k0_pass/`. Target register allocation and
performance still require DTK/GPU validation; the GPU script checks scratch
and spill before benchmarking.
