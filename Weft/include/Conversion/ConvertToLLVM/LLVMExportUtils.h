#ifndef DEEPGENGRAPH_CONVERSION_CONVERTTOLLVM_LLVMEXPORTUTILS_H
#define DEEPGENGRAPH_CONVERSION_CONVERTTOLLVM_LLVMEXPORTUTILS_H

#include <string>
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include <cstdint>

namespace llvm {
class Module;
}
namespace mlir { class DialectRegistry; }

namespace mlir::weft {
/// Translate validated register-MMA and convert_pack lifetime-anchor contracts
/// on LLVM inline asm at export time. Lifetime anchors retain sideeffect.
void registerWeftLLVMTranslation(mlir::DialectRegistry &registry);
/// Emit LLVM 24 floating-point literals in LLVM 22 syntax without changing
/// their bit patterns. Preserve LLVM 22 memory effects, flags and attributes.
void legalizeLLVMTextForLLVM22(std::string &text);

/// Apply legalizeLLVMText.py's memory-attribute mappings first, then the
/// existing legacy text rewrites. Unmatched memory effects are not stripped.
void legalizeLLVMTextForLegacyLLVM(std::string &text);

/// Complete export contracts without folding instructions or changing the CFG.
/// Validate legacy register MMA, remove its sideeffect and restore convergent,
/// memory(none), nounwind and willreturn. Also annotate empty tied-register
/// lifetime anchors, retaining their sideeffect. Compatibility for LLVM-only
/// input or external translators without the Weft export hook. Idempotent;
/// registered MLIR export already prepares both MMA and lifetime anchors.
void prepareLLVMExportContracts(llvm::Module &module);
/// Compatibility alias for prepareLLVMExportContracts.
void prepareRegisterMMAForLLVM(llvm::Module &module);

/// Fold duplicate export-created DMA descriptors and address expressions.
/// EarlyCSE/InstCombine cleanup only; no fragment or LDS scheduling.
void canonicalizeLLVMExport(llvm::Module &module);

/// Keep all/any NaN and integer bounds predicates in scalar i1 form for GPU export.
/// Undo targetless SLP's vector-i1 bit packing after the final host optimizer;
/// AMDGPU can then retain the comparisons/combines in wave predicate registers.
void scalarizeVectorGuards(llvm::Module &module);

/// Finish register-lifetime optimization after DMA export and targetless O3.
/// Rebuild cheap i32 threshold vectors / buffer DMA offsets at their uses.
/// Requires the existing register-lifetimes opt-in; explicit schedules opt out.
void localizeLateRegisterOperands(llvm::Module &module, bool preserveSchedule = false);

/// Pin each complete global-to-LDS DMA source address before final export.
/// Prevent backend source-offset folding from also shifting the LDS address.
/// Retains DMA and synchronization; safe to call repeatedly.
void protectAsyncDMASourceAddresses(llvm::Module &module);

/// Final DTK export: 16-byte GM->LDS packets use the HCU dwordx4 intrinsic.
/// Its last operands are offset, aux, bps (not byte count, offset, aux).
/// Run after LLVM optimizations; upstream LLVM does not know HCU intrinsics.
void lowerWideAsyncDMAToHCU(llvm::Module &module);

/// Compatibility export for the packed attention fixture: replace each 16B
/// packet with four 4B async instructions, preserving the physical LDS layout.
/// REQUIRES complete active wave64 waves and a wave-uniform LDS base. Do not
/// use on partial-wave tails. Only source addresses cross lanes; data stays DMA.
void splitFullWaveAsyncDMAToDwords(llvm::Module &module);

using StaticDMAInputSizes = llvm::StringMap<llvm::SmallVector<uint32_t>>;

/// Experimental gfx9 buffer DMA export, following example.cpp's offen asm.
/// Sources must resolve to uniform kernel pointer arguments. The static byte
/// range (<4GiB) is indexed by kernel symbol and argument. For a zero entry,
/// try to prove a bounded GEP window with a uniform 64-bit base. Otherwise
/// guard the packet displacement per wave and fall back to a full-width
/// synchronous load. Source validity still comes from the tile-copy proof.
/// Retains per-lane addresses.
/// Replaces wait.asyncmark(0) with an explicit VMEM wait for opaque asm loads.
// With reuseLeaderRead, an LDS base that is already a readfirstlane is passed
// straight to M0 instead of being read a second time at the DMA.
// For the six-argument dynamic ABI, pass the three static bytes-per-sequence
// factors instead. Prefer a proven bounded GEP window with a uniform 64-bit
// base; its capacity is independent of the full allocation. Unproved windows
// use the qLen/kvLen capacity guard and synchronous 64-bit fallback. Both paths
// require the same logical full-tile proof.
void lowerWideAsyncDMAToBufferAsm(llvm::Module &module,
    const StaticDMAInputSizes &staticSourceBytes,
    bool reuseLeaderRead = false, llvm::ArrayRef<uint64_t> dynamicBytesPerSeq = {});

/// Generic instruction cleanup; does not recognize MMA or restore contracts.
/// Runs two InstCombine passes, optionally preceded by SimplifyCFG after late
/// thread-bound/lifetime rewrites. Early cleanup preserves the existing CFG.
/// Requires contracts supplied by registered MLIR export or, for LLVM-only
/// inputs, a separate prepareLLVMExportContracts call before optimization.
void cleanupLLVMInstructions(llvm::Module &module, bool simplifyCFG = false);

/// Compatibility wrapper: prepareLLVMExportContracts + cleanupLLVMInstructions.
void cleanupRegisterMMA(llvm::Module &module, bool simplifyCFG = false);

/// Shorten address, integer-predicate and math/narrowing live ranges on AMDGPU.
/// Repeated i64 predicates with common upper words share those tests and use
/// local i32 low-word operands, preserving the complete signed/unsigned range.
/// Does not reassociate FP arithmetic or replace the math implementation.
/// preserveSchedule restricts the transform to pure address rematerialization
/// and dead code removal; memory operations and math consumers stay in place.
void optimizeRegisterLifetimes(llvm::Module &module, bool preserveSchedule = false);

/// Expose only proven constant LDS pointer differences; does not force read2.
void canonicalizeLDSGEPs(llvm::Module &module);

/// Explicit approximate mode: share reciprocal divisions.
/// Native f32 exp2 is selected during MLIR lowering.
/// Never enabled by the strict export path; no nnan/ninf assumptions are made.
void optimizeApproximateRegisterMath(llvm::Module &module);
/// Optional reciprocal approximation, including register MMA cleanup.
void optimizeRegisterMath(llvm::Module &module, bool reciprocal);
/// Legacy LLVM-only entry point. The main pipeline schedules global packets in
/// late ThreadIR via createThreadPrefetchGlobalPacketsPass.
void prefetchGlobalPackets(llvm::Module &module, unsigned maxWords = 8);
/// Reuse identical vector LDS reads within a synchronization-free block phase.
/// Budget overlapping retained packets; do not move loads, calls or barriers.
void reuseLDSFragments(llvm::Module &module, unsigned maxWords = 8);

/// LLVM 15 LDS lowering can miss shared pointers hidden inside constant memref
/// descriptors. Split aggregate selects/PHIs into scalar joins, then expose
/// constant LDS references as instructions. Scalar joins prevent downstream
/// optimization from rebuilding descriptor selects with hidden LDS references.
/// Call after optimization and before exporting LLVM IR to the legacy backend.
void prepareSharedMemoryForLegacyLLVM(llvm::Module &module);
} // namespace mlir::weft

#endif
