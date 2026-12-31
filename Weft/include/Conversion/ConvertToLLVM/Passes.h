#ifndef CONVERT_THREAD_TO_LLVM_PASS_H
#define CONVERT_THREAD_TO_LLVM_PASS_H

#include "mlir/Pass/Pass.h"
#include "Common.h"
#include "Conversion/ConvertToLLVM/LocalReduction.h"
#include "Conversion/ConvertToLLVM/DeferLaneSum.h"
#include "Conversion/ConvertToLLVM/ScheduleSoftmaxFragments.h"
#include "Conversion/ConvertToLLVM/ThreadLazySoftmaxBase.h"
#include "Conversion/ConvertToLLVM/SoftmaxCvtPack.h"
#include "Conversion/ConvertToLLVM/ThreadScheduling.h"

namespace mlir::weft {

std::unique_ptr<Pass> createGPUToROCDLOrNVVMPass(Target target, unsigned indexBitwidth,
                                              bool nativeExp2 = false);
std::unique_ptr<Pass> createLowerGPUShuffleToROCDLPass();
std::unique_ptr<mlir::Pass> createThreadLevelIRLegalizePass();

std::unique_ptr<OperationPass<ModuleOp>> createLLVMFuncOpAddGPUAttrPass(Target target);
std::unique_ptr<OperationPass<ModuleOp>> createAmendAllocaOpAddrSpacePass(Target target);
std::unique_ptr<mlir::Pass>  createVectorOpLoopUnrollPass();
std::unique_ptr<mlir::Pass> createIRDeepOptimizePass();
std::unique_ptr<mlir::Pass> createBarrierOptimizePass();
std::unique_ptr<mlir::Pass> createCoalesceWaitsAndBarriersPass();
std::unique_ptr<mlir::Pass> createLowerWeftAsyncCopyPass(bool useAsyncCopy = true);
// Keep scheduling boundaries explicit until the final target lowering.
std::unique_ptr<mlir::Pass> createLowerWeftSchedBarrierPass(Target target = Target::ROCm);
// Lower weft.philox_rand4x to a single internal noinline helper call.
std::unique_ptr<mlir::Pass> createLowerWeftPhiloxRand4xPass();
std::unique_ptr<mlir::Pass> createFuseFragmentAccumulatorPass();
std::unique_ptr<mlir::Pass> createApproximateThreadMathPass();
std::unique_ptr<mlir::Pass> createThreadMaskAddBypassPass();
// After thread loop unrolling and reduction rewrites; before async/GPU lowering.
// guardGroup: -1 preserves per-MMA before/after guards, 0 disables guards,
// positive values emit one guard after each group (including a partial tail).
std::unique_ptr<mlir::Pass> createThreadInterleavePVPass(unsigned width = 0,
                                                     int guardGroup = -1);
std::unique_ptr<mlir::Pass> createThreadInterleaveQKPass(unsigned width = 0,
    int guardGroup = 2, unsigned prefetchWords = 32);
// After physical LDS address canonicalization, unrolling and PV interleaving.
// Keep this order: paired loads, softmax fragments, reduction-aware tail loads.
// Compatibility C++ wrappers; canonical options are declared in ThreadScheduling.h.
std::unique_ptr<mlir::Pass> createThreadPrefetchPairedLDSPass(unsigned distance);
std::unique_ptr<mlir::Pass> createThreadScheduleSoftmaxFragmentsPass(
    SoftmaxFragmentMode mode = SoftmaxFragmentMode::Off);
std::unique_ptr<mlir::Pass> createThreadPrefetchPairedLDSTailPass(unsigned distance = 0);
// After every ThreadIR memory schedule, before lowering async readiness.
std::unique_ptr<mlir::Pass> createThreadElideBackedgeBarrierPass();
// Gate barrier-free replicated or statically masked tail compute to active warps.
std::unique_ptr<mlir::Pass> createThreadGateInactiveWarpsPass();
// Only tagged scalar FP reduction chains; run after thread loop unrolling.
std::unique_ptr<mlir::Pass> createThreadLocalReductionPass(
    LocalReductionOptions options = {});
// Run on structured thread SSA before lowering gpu.shuffle.
std::unique_ptr<mlir::Pass> createThreadDeferLaneSumPass(
    DeferLaneSumOptions options = {});
// After unrolling/reduction rewrites, before final LDS/MMA/softmax schedules.
// Only ordinary global reads in the same block; budget counts payload words.
std::unique_ptr<mlir::Pass> createThreadPrefetchGlobalPacketsPass(unsigned maxWords = 8);
std::unique_ptr<mlir::Pass> createSimplifyBoundedAffinePass();
// After physical shared storage and thread unrolling, before LLVM lowering.
std::unique_ptr<mlir::Pass> createCanonicalizeThreadLDSAddressesPass();
std::unique_ptr<mlir::Pass> createHoistWaveInvariantsPass(bool ldsBases = true, bool laneShuffles = true);

// -------- Lower Pipeline ----------
// Report whether the sweep changed IR so an unchanged module can skip a repeat.
LogicalResult runCSE(ModuleOp mod, bool &changed);
void buildFirstLoweringPipeline(OpPassManager &pm, bool runInitialCSE);
LogicalResult buildSecondLoweringPipeline(OpPassManager &pm, ModuleOp mod,
                                         Target target,
                                         bool nativeExp2);
bool firstLowering(mlir::ModuleOp &mod, mlir::MLIRContext *context);
bool firstLowering(mlir::ModuleOp &mod, mlir::MLIRContext *context, bool runInitialCSE);
bool secondLowering(mlir::ModuleOp& mod, mlir::MLIRContext* context, Target target,
                    bool nativeExp2 = false);
std::string translate(mlir::ModuleOp& mod, mlir::weft::Target target) ;

#define GEN_PASS_REGISTRATION
#include "Conversion/ConvertToLLVM/Passes.h.inc"

} // namespace mlir::weft

#endif
