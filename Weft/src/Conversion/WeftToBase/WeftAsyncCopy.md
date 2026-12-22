# Weft GM → SHM copy and buffer readiness

`weft.async_copy_gm_to_shm` describes a **block tile** copy. It does not
produce a register tile or imply completion. It returns a task token of C++
type `weftAsyncTaskType`, printed as `!weft.async_task`.
`weft.wait_buffer_ready` consumes that token to complete and publish the
corresponding task's writes to the whole block:

```mlir
%task = weft.async_copy_gm_to_shm %gm to %shm {alignment = 4 : i64}
    : memref<64x32xf16, 1>, memref<64x32xf16, 3> -> !weft.async_task
// Independent work can go here.
weft.wait_buffer_ready %task : !weft.async_task
// All block threads may now consume the tile.
```

Each issue has its own SSA task identity, even when two issues write the same
buffer. Buffer views, packing, and slot selection do not replace that identity.
The old buffer-operand wait syntax is no longer accepted.

Task tokens can be carried by `affine.for` / `scf.for` iter_args and yielded
through `affine.if` / `scf.if` (or selected with `arith.select`). Automatic
prefetch pipelines carry a FIFO of task tokens alongside rotated storage;
explicit stage schedules carry the producer-to-wait iteration distance.
`weft.async_task_completed : !weft.async_task` supplies a completed task for
an inactive guarded prefetch. A wait must consume the token for the tile being
read, regardless of which newer task has already been issued.

Gfx936 lowering currently emits wait-all (`wait.asyncmark 0`) plus a block
barrier; the token does not encode a hardware wait-group number. After lowering
all issues and waits, token carriers become trivial i1 values for ordinary
control-flow cleanup. Synchronous lowering preserves publication barriers.
Unknown token consumers and function token ABI lowering are rejected rather
than erased. Staging/repack still requires a directly matched local wait;
loop-carried tasks use direct DMA or the existing legal fallback. Storage reuse
remains conservative when a task escapes its local completion scope.

Both operations are block collective: their descriptors and control flow must
be uniform across the block. Ordinary copies have identical static logical
shapes and element types. Slices use `weft.buffer_view` or memref views.
The source must remain unchanged and both buffers must remain live until
completion.
Before overwriting a previously consumed shared tile, its readers must also
finish: readiness is not a release of those readers.

For an aligned, zero-filled masked GM read, block IO specialization checks
whether the contiguous axis is complete in both the mask and the backing
allocation. The other axis must start at the same nonnegative index in both.
When these checks succeed, `weft-promote-gm-to-shm-async` emits one issue
and one wait without splitting each slice into full and partial branches.
The source subview carries the valid extent, clipped by tile size, physical
capacity and mask limit. An empty prefix has extent zero.

The issue keeps `weft.static_pipeline` and records the full logical tile in
`weft.partial_shape`. MultiVersionBuffer and AutoPipeline can schedule the
slices within a peeled tail before shared memory planning selects the packet
width and LDS layout.
After checking the inverse LDS map, each lane either issues a complete
packet or writes a zero vector to its LDS position. The wait and block
barrier remain outside the packet predicate. Synchronous lowering checks
individual elements against the same extent and zero-fills missing elements.
Unproven masks retain checked IO.

### Prefetching across a loop boundary

After physical placement, the cross-iteration planner checks whether the
opening copy of a following loop fits in the same circular LDS slot. The
successor must execute at most once. The planner checks the actual bounds,
the opening copy's storage contract, collective control flow and the local
wait. Its address must be reproducible from the successor's lower bound and
values available before the main loop. Intervening memory effects or an
explicit barrier prevent the transformation.

| Issue point | Main iteration available | Only successor available | Neither |
| --- | --- | --- | --- |
| Prologue | First main copy | Successor copy | Completed task |
| After final readiness in a main iteration | Next main copy | Successor copy | Completed task |

The loop carries the selected task. Its existing exit wait publishes the
successor copy and releases the last readers, including on the zero-trip path.
The successor retains all subsequent pipeline stages. If any check fails,
its original issue and wait remain in place. A successful plan reports
`Cross-loop DMA` with both logical buffer indices.

The `alignment` attribute applies to **both tile origins**, including all
view offsets. A compiler-generated `weft.guard_source_alignment` marks a
conditional GM guarantee. Explicitly authored async copies default to 4 bytes.
For an unaligned slice, specify its actual alignment. Values of 1 or 2 select
the ordinary-copy fallback.

## Passes and modes

1. `weft-promote-gm-to-shm-async` runs on block IR after
   `convert-weft-to-base` (and after attention K layout normalization).
   It rewrites eligible global→shared `weft.copy` operations to issue+wait,
   preserves destination aliases and slice origins, and expands existing
   per-operation pipeline annotations. It deliberately keeps the original
   completion point. Moving a wait into the consumer stage is a separate
   scheduling choice, not an automatic assertion of independence.
2. `weft-pipeline-schedule` recognizes async destinations as writes and waits
   as task dependencies. It rotates storage for copies and consumers, and carries
   task tokens across schedule steps. It rejects schemes that schedule a consumer
   without a wait for its producer's token between issue and consumption.
3. To disable asynchronous semantics, run **`weft-lower-async-to-sync` after
   scheduling and before thread tiling**. It selects ordinary `weft.copy`
   and `weft.sync_threads_in_block`. Copies carry `weft.explicit_wait` so
   their thread lowering does not add an earlier publication barrier. Existing
   barrier analysis may remove synchronization it proves unnecessary.
4. Thread tiling leaves async tile operations intact and recognizes their
   destinations as physical storage, including when adapting register-only
   GEMM producer/consumer layouts. Finalization materializes logical views as
   strided memref descriptors. Shared packing rewrites async destinations and
   readers while preserving the task token consumed by waits. It records `weft.source_map`, an inverse affine
   permutation from flat physical destination elements to logical source
   coordinates. The op verifier checks the permutation is bounded and bijective.
   After layout insertion and hybrid async/sync selection, it invokes
   `weft-sink-wait-buffer-ready`. This standalone function pass delays waits
   past independent arithmetic and descriptor construction to the first
   dependent access. It understands logical Weft views/allocations and
   memref views/casts/selects, protects source writes/frees and destination
   reads/writes/frees, and leaves explicit pipeline schedules alone. Motion
   stays within the original block and stops at regions, unknown effects,
   synchronization or another DMA issue/wait. In the split-D hybrid example,
   K readiness moves after Q scaling and immediately before GEMM. Q readiness
   remains before the K DMA at this stage: direct packet legality is not yet
   established. This high-level pass does not cross DMA or remove waits.

   To run it independently on logical or physical tile IR:

   ```bash
   build/test/ThreadTilingTest input.mlir --weft-sink-wait-buffer-ready \
     --verify-each -o scheduled.mlir
   ```
5. `weft-schedule-async-copies` also runs at the typed fragment boundary,
   after retention and before `convert-fragment-to-thread`. `load_frag` and
   `store_frag` report reads/writes on their specific memref operands. The
   logical storage analysis follows aliases and task completion; register uses
   of a loaded fragment do not extend the source LDS lifetime. Early motion
   requires an understood owned destination and block-uniform control flow,
   stays within the block, preserves explicit pipeline schedules and treats
   deferred thread-tile bridges as boundaries. Early waits never cross another
   DMA launch. No LDS pool is materialized while typed fragments or bridges
   remain. Inspect either logical or physical lifetimes without changing IR:

   ```bash
   build/test/ThreadTilingTest input.mlir --weft-schedule-async-copies \
     --weft-analyze-shm-liveness --verify-each -o scheduled.mlir
   ```

   After thread finalization and physical packing, the same scheduler moves issues earlier
   and waits toward consumers within the same block. Pure descriptor setup and
   static owned LDS allocations move with the issue. Alias checks protect source writes and destination
   reads/writes; barriers, other async operations and unknown effects bound
   issue hoisting. Wait sinking may cross another issue only when both use
   the final lowering's direct packet proof, their storage is independent and
   owned (not an existing reuse pool), and moving the publication barrier
   cannot expose earlier destination readers/writers or source writes.
   Only block-uniform function/loop control flow is accepted; scheduled
   operations, staged/fallback copies and unresolved destinations stay blocked.
   Explicit loop-tail barriers must already protect wrapped old readers;
   fragment lowering establishes them before scheduling and checks again after.
   All named waits and barriers remain, with wait count zero.
   This happens **before** storage reuse, so pending transfers extend
   the allocation lifetime. Storage analysis follows task SSA forward through
   affine/SCF loop carriers and branch yields, independently of destination
   aliases. A least-fixed-point completion proof requires both next-iteration
   consumption and exit drains for carried tasks, including zero-trip init
   paths and every slot of a multi-stage FIFO. Branch-local issues may yield
   their task to a wait outside the branch; a conditional wait on an outer
   task does not prove completion. A select that can discard a pending task,
   an unconsumed cycle or an unknown escape stays conservative. Cross-iteration
   tasks keep storage live across the entire loop and through its exit drains;
   they never qualify for iteration-local reuse. Physical analysis is rebuilt
   after the final schedule. Collective loop backedges and storage handoffs retain barriers
   to protect previous readers. This is intra-iteration scheduling, not
   automatic double buffering or cross-iteration pipelining.
6. `weft-lower-async-copy` runs at the start of `secondLowering`, after
   fragment/storage optimization and before memref/SCF/LLVM conversion. It
   distributes the tile and lowers to ROCDL. Its `use-async-copy=false` option
   also supports late selection of ordinary scalar copies plus block barriers;
   prefer the earlier `weft-lower-async-to-sync` for the existing optimized
   synchronous-copy pipeline.

The normal backend now expands strided metadata before final memref-to-LLVM
conversion, including dynamic origins introduced by async tile views.

## gfx936 implementation

`HWSpecification::dataCopyInfo.dmaTransfers` describes the target-confirmed
4-byte and 16-byte per-lane DMA capabilities, including lane stride and
alignment. This is separate from the widths currently emitted below.
`getBankConflictPhases(bytes, Read/Write)` models ordinary LDS b32/b64/b128
instructions as explicit wave-local lane groups; b128 read and write groups
differ. Unknown instruction widths/targets return no model. For read2/write2,
query each address component's width, not the combined instruction width.

`LowerInfo::shmIO` holds an optional `ShmDataIODesc` after allocation-wide
packing negotiation. Its consumer layout snapshot is owned by value, and a
coordinate transpose invalidates the plan. Packing attributes preserve the
parameters across lowering; `PackSharedMemory` reconstructs the descriptor
and uses it for both consumer addresses and the inverse `weft.source_map`.
Logical/physical maps use element offsets; bank analysis uses byte addresses.

`getShmAccessMap()` composes the full consumer layout with physical packing.
`getGlobalSourceMap()` combines inverse packing with actual source strides and
the view origin. `selectDMATransferBytes()` checks every physical packet for
source contiguity and alignment before choosing a hardware-supported width.
For row-major Q, four-f16 packets usually permit only 4-byte direct DMA;
eight-f16 packets can permit 16 bytes. Final async lowering now uses the same
proof on the composed source map and actual memref strides, selecting the
largest legal direct width without changing packing or computation tiles.
Automatic 16-byte packets require complete waves; partial waves use a legal
4-byte width or the synchronous fallback. Explicit `weft.dma_bytes` remains
a requirement, including the existing staging fallback when necessary.
`getBankConflictWays()` evaluates actual
per-lane addresses with the target phase groups, including inactive lanes and
read broadcasts; it does not infer conflict freedom from packet size alone.

The asynchronous path requires a one-dimensional block of 64, 128, …, 1024
threads (`thread_num`) and wave64 execution. It selects 4- or 16-byte DMA packets:

```text
amdgpu.gather_to_lds async       (temporary memref representation)
  → rocdl.global.load.async.lds  (size = selected packet bytes)
  → rocdl.asyncmark             (once after each logical tile issue)

weft.wait_buffer_ready
  → rocdl.wait.asyncmark 0
  → gpu.barrier → rocdl.barrier
```

The conversion to ROCDL uses the standard LLVM memref descriptor helpers but
does not query upstream's chip database for `gfx936`. The LDS operand is the
**wave base**, made uniform with `rocdl.readfirstlane`. Hardware adds
`lane_id * packet_bytes`; passing a per-thread LDS pointer would add that offset twice.
Inactive tail lanes issue no load. Source row strides and descriptor offsets
are preserved.

MyTest's async/hybrid modes default to `asm128` export, also with legacy
packing. Statically bounded dense attention input allocations supply the
buffer descriptor range. Only 16-byte transfers become buffer inline asm;
4-byte transfers retain their intrinsic. In functions with wide asm,
`s_waitcnt vmcnt(0)` completes both kinds before the existing barrier.
Narrow-only functions retain asyncmark/wait.asyncmark. Explicit `split32`
and `hcu128` exports remain available for toolchain diagnostics.

Full tiles with at most sixteen packets per thread emit constant DMA rounds.
They retain one mark per tile, while removing the per-lane 64-bit copy loop and
its execution-mask bookkeeping. Partial waves and larger tiles keep the
bounded loop; no tail load is speculated.
The register-lifetime pass handles DMA source pointers and the address input
to `readfirstlane`, as well as ordinary loads/stores. It rematerializes pure
address expressions at the existing calls without moving or cloning the
convergent operations. Otherwise constant rounds can leave many wave-base
addresses live across the complete attention loop.

The initial wait implementation conservatively drains all previously committed
groups. The named buffer determines IR dependencies and slot selection; it does
not yet select a minimal hardware wait count. Group counts are not packet or
byte counts. This implementation makes no claim of optimal overlap.

Physical readiness scheduling permits the restricted direct-DMA crossing
described above. It does not merge completions, remove publication barriers,
introduce nonzero wait counts or relax staged-copy ordering. A drain-all wait
after two direct issues completes both, but each named completion is retained.
Historically, both grouped and original/separate-wait hybrid exports failed a
reported gfx936 numerical check. The earlier report that the original passed
was corrected by the user; grouping was NOT established as the cause.
The new restricted scheduling still requires target GPU validation.
The CPU DMA model verified addresses and assumed completion semantics, but did
not validate target code generation or hardware synchronization. The precise
cause remains unverified.

Scheduling still runs **before** LDS storage reuse. It can overlap independent
computation and proven direct transfers; other waits, explicit barriers,
aliasing accesses and unknown effects remain boundaries. This policy applies
to every tile and thread count, without recognizing attention tensor names.

DMA is selected for 8/16/32-bit elements when each physical 32-bit destination
packet maps to consecutive, aligned source elements, the physical destination
is dense, and both tile origins are at least 4-byte aligned. A bounded exact
address proof uses source strides and the inverse packing map. In particular,
FP16 logical transpose views can use DMA when row-axis LDS packing makes their
physically adjacent elements a dword. Logical row-major copying of such a view
still falls back if its physical source dwords are not contiguous.

An external row-major `[S,D]` K tensor viewed as `[D,S]` correctly has strides
`[1,D]`; this is a zero-copy transpose, not column-major external storage.
Neither `LowerInfo` lane ownership nor the logical GEMM axes should be changed
to pretend that the last logical axis is physically contiguous.

If a packed destination dword contains nonconsecutive source halfwords, direct
DMA cannot preserve that layout. With a proven source-order DMA mapping and an
exact same-block wait, lowering instead allocates a static LDS staging tile.
It issues DMA early into staging; at the named wait it drains DMA, synchronizes,
repackages into the original physical destination, and synchronizes again.
Staging allocations are reused for equal-sized, nonoverlapping same-block
issue/wait intervals. Overlapping or incomparable intervals get distinct
storage. Staging never silently replaces the GEMM consumer layout.

For the split-D k5 fixture, Q/K use direct DMA, while four V slices reuse one
8 KiB staging tile. The original consumer pool remains 16 KiB, giving 24 KiB
total static LDS. The first V issue overlaps softmax, and subsequent V issues
overlap the preceding PV computation. This preserves the old packed reads at
the cost of staging space, LDS repacking and synchronization; performance must
be measured rather than inferred from the presence of DMA.

Insufficient alignment, unsupported/dynamic strides or unprovable staging
use bit-preserving ordinary loads/stores **with the same inverse map**. Waits
retain the same block-wide readiness contract. Early sync selection on an
already packed copy preserves its map with `weft.force_sync` for late scalar
lowering; it does not construct an unequal-shaped ordinary copy.

## Entry points

`MyTest` retains its existing behavior by default. Select either implementation
without changing the input or the pipeline scheme:

```bash
WEFT_GM_TO_SHM_MODE=async build/test/MyTest test/test_input.mlir 0 /tmp/async.ll
WEFT_GM_TO_SHM_MODE=sync  build/test/MyTest test/test_input.mlir 0 /tmp/sync.ll
```

`WEFT_GM_TO_SHM_MODE=hybrid` enables synchronous alternatives in the joint
shared-memory planner (`async-direct-only=true`). The planner first considers
physical layouts with direct DMA and uses a synchronous choice only when no
legal direct packet exists for that choice. Explicit DMA-width requests cannot
fall back. An adjacent matching issue/wait pair selected as synchronous becomes
an ordinary vectorized copy; nonlocal waits retain their readiness contract.
The old independent source-axis heuristic has been removed.

Published direct DMA plans carry source and destination maps through physical
packing. Later lowering validates and emits that exact plan, without selecting
another width or allocating staging storage. Unplanned copies retain conservative
lowering. Buffer-asm export supports both 8B and 16B per lane directly; the old
LLVM narrowing and swizzle transformation is no longer available.

### Tile alignment

Promotion uses an explicit `weft.copy` alignment proof when present. Otherwise
it limits the packet width using the LDS allocation, physical strides and
affine view origins, including the loop lower bound and step. A width below
4 bytes keeps the ordinary copy. The planner checks each packet independently.

The optional `global_mem(..., alignment=16)` declaration becomes a per-argument
`weft.base_alignment` in bytes. Python validates the actual pointer at launch.
Offsets and row strides remain independent. For example, FP16 GEMM needs
both K and N divisible by eight for its full-tile 16-byte pipeline.

For an external GM pointer, `weft.guard_source_alignment` makes the selected
width conditional. After scheduling, the kernel tests the actual tile address
(pointer plus descriptor offset in bytes) against the selected packet width.
A misaligned tile uses element loads and stores with the same physical map
and publication wait. A guarded full-tile loop can already provide a proof
and avoid this additional test. Legacy mode skips promotion.

## Validation

```bash
cmake --build build --target ThreadTilingTest MyTest -j4
python3 test/check_weft_async_copy.py
python3 test/check_async_layout_integration.py
python3 test/check_async_task_tokens.py
python3 test/check_auto_pipeline.py
python3 test/check_sink_wait_buffer_ready.py
python3 test/check_direct_dma_wait_motion.py
python3 test/check_async_attention_export.py output.ll output.log
# For the mixed candidate:
python3 test/check_async_attention_export.py output.ll output.log /path/to/llvm/bin hybrid
python3 test/check_async_address_lifetimes.py build/test/LegacyLLVMExportTest
python3 test/check_hybrid_copy_equivalence.py original_k5.ll hybrid.ll
```

The regression checks positive/negative op verification, two-wave and partial
wave copies, both synchronous selection points, dynamic and strided views,
buffer-slot scheduling, and complete LLVM export. It executes the exported
address calculations on x86 with a delayed DMA shim that implements the
hardware's implicit lane offset. Packed/staged cases cover alternate shapes,
transposed and padded source strides, alignment fallback, and malformed maps.
Staged repacking additionally runs concurrent CPU lanes with real block
barriers, checking source data and destination/staging guards bit-for-bit.
Scheduling tests cover descriptor dependencies, aliasing writes, nested writes,
barriers and idempotence. Direct-DMA crossing additionally checks prior readers,
source writes, explicit loop-tail protection, uniform control flow, pending
packing, existing reuse pools, staged/fallback rejection and retained zero-count
waits/barriers; reuse tests reject incomplete/overlapping transfers.
The attention export test checks register provenance of P, LDS sizes, all four
V overlap windows and preservation through LLVM O3. These tests do not measure
gfx936 performance or emulate GPU wave scheduling; device validation remains
necessary for those properties.
