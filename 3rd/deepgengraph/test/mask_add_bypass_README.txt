BlockIR mask-add bypass with ThreadIR fallback
========================================================

Primary implementation: lib/Conversion/FriskToBase/BlockMaskAddBypass.cpp
Pass: --frisk-block-mask-add-bypass=mode=off|approx
Fallback implementation: lib/Conversion/ConvertToLLVM/ThreadMaskAddBypass.cpp
Pass: --frisk-bypass-mask-adds=mode=off|approx
MyTest/TuneAttention: --mask-add-bypass=off|approx (default off)

MyTest runs BlockMaskAddBypass after TileAttention, the second FriskOpFuse and
optional BlockLazySoftmaxBase, before workgroup remapping and layout planning.
It requires uniform-masks and either fuse-mask-add or causal-mask=finite,
preserving the existing fusion switches. The block pass matches adjacent,
single-use MaskOp + AddOp, recognizes scalar select and scalar if masks,
and proves that tile starts are workgroup-uniform. Only computed tiles and
vector scores are eligible; physical memref aliases use the fallback.
The clear branch yields the existing score (with a representation cast if needed); the masked branch
retains the original mask and addition. The frisk.block_tile_if marker opts
into result/yield layout bridges, shared with block lazy rebasing. The mask's
frisk.mask_clear_tile_excluded marker suppresses a duplicate clear-tile branch
in both typed-fragment and direct-thread lowering. Reapplication is a no-op.

Mask specialization runs only in BlockIR before fragment scheduling. Cleanup
stays after fragment loop scheduling: inserting extra canonicalize/CSE beforehand
can share broadcast carriers and change retention and shared-memory scheduling.
Unsigned range-wrap guards are shared with the existing mask lowering. No
score computation, loads or synchronization are moved.

The fallback pass runs after thread loop unrolling, scalar replacement and
register SSA cleanup, before firstLowering and LLVM dialect conversion. The LLVM FunctionPass,
its wrapper and its production/legacy export entry points have been removed.
legal is rejected explicitly; no other pass's legal mode or FP policy changes.
MyTest still requires math=approx when mask-add-bypass=approx is requested.

ThreadIR fallback shapes:
- Frisk uniform-mask lowering with fused additions: remove proven +0 additions
  only in the clear arm. Preserve the masked arm and existing control flow.
- A single-result scf.if whose clear yield is +0: follow static vector views to
  one or more floating additions. Sink mask views/additions into the masked arm
  and extend the existing if with results that yield each score on the clear arm.
  Either then or else can be clear; original region effects/results are retained.
- Scalar/per-lane arith.select with a +0 arm: distribute supported static lane
  views and produce select(clear, score, score+masked). Vector predicates undergo
  exactly the same extract/shuffle/reshape/transpose/slice as the data.
  Select remains select: this does not claim hardware skips inactive-lane fadds,
  and it does not introduce per-lane divergent branches.

Views: static vector.extract, vector.shuffle, vector.shape_cast,
vector.broadcast, vector.transpose, vector.extract_strided_slice and
vector.from_elements register repacking.
GPU wave shuffles are NOT lane views. Every consumed clear lane must fold to
positive zero. Dynamic extraction, poison/undef sources, nonzero/negative-zero
clear values, escaping or unsupported consumers and scalable vectors fall back.

All consumers must lie after the mask in the same block. No loops/regions,
loads, calls, DMA or barriers may be crossed. Scores must dominate the mask,
or consist solely of duplicable static register views/constants of values
that do. Score arithmetic and memory reads are never moved. Add operand order
and FP attributes are retained. Analysis is bounded and reapplication idempotent.

approx explicitly permits signed-zero differences for matched mask additions:
  -0 + +0 -> +0, but bypass returns -0.
It does not imply finite scores, nnan, ninf or global fast-math. StrictFP,
OptNone and explicit denormal FP environments are skipped, even in approx mode.
NaN results remain NaNs, but bypassing arithmetic does not promise identical
NaN payloads, signaling/quiet bits or floating exception behavior. CPU tests
compare NaNs by classification and permit signed-zero differences; they are
not evidence of bitwise equivalence for those cases.
The stronger causal-mask=finite contract remains independent.

MaskAddBypassBlock and MaskAddBypassThread report
function/groups/additions. Block counts are scalar elements per logical tile;
Thread counts are arith.addf operations (which may be vector operations).
None of these counters measures dynamic executions. TuneAttention's
mask_add_bypass_reports includes stage="block" or "thread".
Standalone users run the BlockIR pass after lazy rebasing and before layout
planning, and the fallback pass after thread SSA cleanup.
All passes honor off/approx and share the same FP-environment protection.
Unfused, multi-use and nonuniform patterns remain handled by the fallback.

Build:
  cmake --build 3rd/deepgengraph/build --target ThreadTilingTest MyTest LegacyLLVMExportTest -j 4
Tests:
  python3 3rd/deepgengraph/test/unittest/check_block_mask_add_bypass.py 3rd/deepgengraph/build/test/ThreadTilingTest
  python3 3rd/deepgengraph/test/unittest/check_block_lazy_softmax_base.py
  python3 3rd/deepgengraph/test/unittest/check_mask_add_bypass.py 3rd/deepgengraph/build/test/ThreadTilingTest
  python3 3rd/deepgengraph/test/unittest/check_early_mask_add_bypass.py 3rd/deepgengraph/build/test/ThreadTilingTest
  python3 3rd/deepgengraph/test/unittest/check_fragment_scheduling_pipeline.py 3rd/deepgengraph/build/test/ThreadTilingTest
  python3 -m unittest script.test_tune_attention

The original mask_finite_pk_rtz preset keeps uniform-masks=false and already
has finite-score selects, so zero bypass matches are expected. The adapted
command in generated_ir/fragment_mask_add_bypass enables uniform-masks and
fuse-mask-add and explicitly exports with --llvm-opt=3. It retains causal-mask=finite
for mixed tiles. Earlier thread-only outputs remain in generated_ir/thread_mask_add_bypass.
