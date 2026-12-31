#include "Conversion/VectorCanonicalization.h"
#include "Common.h"
#include "Analysis/LivelinessAnalyze.h"
#include "Analysis/RegisterPressure.h"
#include "Conversion/ConvertToLLVM/Passes.h"
#include "Conversion/ConvertToLLVM/ThreadReductions.h"
#include "Pipeline/PipelineSchedule.h"
#include "Pipeline/FragmentScheduling.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Pass/PassManager.h"

namespace {
struct TestExp2ToROCDLPass
    : mlir::PassWrapper<TestExp2ToROCDLPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestExp2ToROCDLPass)
  TestExp2ToROCDLPass() = default;
  TestExp2ToROCDLPass(const TestExp2ToROCDLPass &other) : PassWrapper(other) {}
  Option<bool> nativeExp2{*this, "native-exp2", llvm::cl::init(false)};
  llvm::StringRef getArgument() const final { return "test-exp2-to-rocdl"; }
  llvm::StringRef getDescription() const final { return "Exercise native and OCML exp2 lowering"; }
  void getDependentDialects(mlir::DialectRegistry &registry) const final {
    mlir::registerAllDialects(registry);
  }
  void runOnOperation() final {
    mlir::PassManager pm(&getContext());
    pm.addPass(mlir::weft::createGPUToROCDLOrNVVMPass(
        mlir::weft::Target::ROCm, 64, nativeExp2));
    if (failed(pm.run(getOperation()))) signalPassFailure();
  }
};

struct TestAsyncToLLVMPass
    : mlir::PassWrapper<TestAsyncToLLVMPass, mlir::OperationPass<mlir::ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestAsyncToLLVMPass)
  TestAsyncToLLVMPass() = default;
  TestAsyncToLLVMPass(const TestAsyncToLLVMPass &other) : PassWrapper(other) {}
  Option<bool> nativeExp2{*this, "native-exp2", llvm::cl::init(false)};
  Option<bool> cuda{*this, "cuda", llvm::cl::init(false)};
  llvm::StringRef getArgument() const final { return "test-async-to-llvm"; }
  llvm::StringRef getDescription() const final { return "Exercise the complete GPU lowering"; }
  void getDependentDialects(mlir::DialectRegistry &registry) const final {
    mlir::registerAllDialects(registry);
    registry.insert<mlir::weft::WeftDialect>();
  }
  void runOnOperation() final {
    auto module = getOperation();
    mlir::PassManager early(&getContext());
    early.addPass(mlir::weft::createLowerWeftAsyncCopyPass());
    early.addPass(mlir::weft::createLowerGPUShuffleToROCDLPass());
    early.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
    early.addPass(mlir::createCSEPass());
    early.addPass(mlir::weft::createHoistWaveInvariantsPass());
    if (failed(early.run(module))) return signalPassFailure();
    if (!mlir::weft::firstLowering(module, &getContext()) ||
        !mlir::weft::secondLowering(module, &getContext(),
            cuda ? mlir::weft::Target::CUDA : mlir::weft::Target::ROCm,
            nativeExp2))
      signalPassFailure();
  }
};
struct TestShmLoopSyncPass
    : mlir::PassWrapper<TestShmLoopSyncPass,
                       mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestShmLoopSyncPass)
  llvm::StringRef getArgument() const final { return "test-shm-loop-sync"; }
  llvm::StringRef getDescription() const final {
    return "Protect shared-memory loop backedges for regression tests";
  }
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::gpu::GPUDialect>();
  }
  void runOnOperation() override {
    mlir::weft::synchronizeSharedMemoryLoopBackedges(getOperation());
  }
};

struct TestShmReusePass
    : mlir::PassWrapper<TestShmReusePass,
                       mlir::OperationPass<mlir::func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TestShmReusePass)
  llvm::StringRef getArgument() const final { return "test-shm-reuse"; }
  llvm::StringRef getDescription() const final {
    return "Inspect and apply shared-memory reuse for regression tests";
  }
  void getDependentDialects(mlir::DialectRegistry &registry) const override {
    registry.insert<mlir::arith::ArithDialect, mlir::memref::MemRefDialect,
                    mlir::gpu::GPUDialect>();
  }
  void runOnOperation() override {
    auto analysis = mlir::weft::analyzeShmLiveness(getOperation());
    mlir::weft::dumpShmLiveness(analysis, llvm::errs());
    auto plan = mlir::weft::planShmReuse(analysis);
    for (auto placement : plan.placements)
      llvm::errs() << "placement " << placement.bufferIndex << " @ "
                   << placement.offsetBytes << '\n';
    mlir::weft::ShmReuseStats stats;
    mlir::weft::reuseSharedMemory(getOperation(), &stats);
    llvm::errs() << "shm bytes " << stats.originalBytes << " -> "
                 << stats.pooledBytes << ", barriers " << stats.insertedBarriers
                 << '\n';
  }
};
} // namespace

int main(int argc, char **argv) {
  mlir::registerPass([] { return mlir::weft::createPrefetchFragmentLDSPass(); });
  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  registry.insert<mlir::weft::WeftDialect,
                  mlir::deepgengraph::triton::DeepgengraphTritonDialect,
                  mlir::deepgengraph::DeepgengraphDialect>();
  mlir::registerPass([] { return mlir::weft::createWeftOpFusePass(); });
  mlir::registerPass([] { return mlir::weft::createReorderWorkgroupsPass(); });
  mlir::registerPass([] { return mlir::weft::createTileAttentionPass(); });
  mlir::registerPass([] { return mlir::weft::createSpecializeBlockIOPass(); });
  mlir::registerPass([] { return mlir::weft::createPeelMaskedLoopTailsPass(); });
  mlir::registerPass([] { return mlir::weft::createHoistInvariantBlockInputsPass(32); });
  mlir::registerPass([] { return mlir::weft::createBlockLazySoftmaxBasePass(); });
  mlir::registerPass([] { return mlir::weft::createBlockMaskAddBypassPass(); });
  mlir::PassRegistration<TestShmReusePass>();
  mlir::PassRegistration<TestAsyncToLLVMPass>();
  mlir::PassRegistration<TestExp2ToROCDLPass>();
  mlir::registerPass([] { return mlir::weft::createVectorSafeCanonicalizerPass(); });
  mlir::registerPass([] { return mlir::createCSEPass(); });
  mlir::registerPass([] { return mlir::weft::createThreadLevelIRLegalizePass(); });
  mlir::registerPass([] { return mlir::weft::createApproximateThreadMathPass(); });
  mlir::registerPass([] { return mlir::weft::createThreadMaskAddBypassPass(); });
  mlir::registerPass([] { return mlir::weft::createFragmentDeferLaneSumPass(); });
  mlir::registerPass([] {
    return mlir::weft::createThreadReductionsPass(std::nullopt, std::nullopt);
  });
  mlir::registerPass([] { return mlir::weft::createThreadLocalReductionPass(); });
  mlir::registerPass([] { return mlir::weft::createThreadDeferLaneSumPass(); });
  mlir::registerPass([] { return mlir::weft::createThreadPrefetchGlobalPacketsPass(); });
  mlir::registerPass([] { return mlir::weft::createThreadLazySoftmaxBasePass(); });
  mlir::registerPass([] { return mlir::weft::createThreadSoftmaxCvtPackPass(); });
  mlir::registerPass([] { return mlir::weft::createThreadScheduleLDSMMAPass(); });
  mlir::registerPass([] { return mlir::weft::createThreadInterleaveMMAChainsPass(); });
  mlir::weft::registerLegacyThreadSchedulingPipelines();
  mlir::weft::registerFragmentSchedulingPipeline();
  mlir::registerPass([] { return mlir::weft::createThreadElideBackedgeBarrierPass(); });
  mlir::registerPass([] { return mlir::weft::createThreadGateInactiveWarpsPass(); });
  mlir::registerPass([] { return mlir::weft::createThreadPrefetchPairedLDSPass(); });
  mlir::registerPass([] { return mlir::weft::createThreadScheduleSoftmaxFragmentsPass(); });
  mlir::registerPass([] { return mlir::weft::createIRDeepOptimizePass(); });
  mlir::registerPass([] { return mlir::weft::createLowerWeftAsyncCopyPass(); });
  mlir::registerPass([] { return mlir::weft::createLowerWeftSchedBarrierPass(); });
  mlir::registerPass([] { return mlir::weft::createLowerWeftPhiloxRand4xPass(); });
  mlir::registerPass([] { return mlir::weft::createLowerGPUShuffleToROCDLPass(); });
  mlir::registerPass([] { return mlir::pipeline::createPipelineSchedulePass(); });
  mlir::registerPass([] { return mlir::pipeline::createPreparePipelinePass(); });
  mlir::registerPass([] { return mlir::pipeline::createAutoPipelinePass(); });
  mlir::registerPass([] { return mlir::pipeline::createMultiVersionBufferPass(); });
  mlir::registerPass([] { return mlir::pipeline::createSimplifyLoopControlPass(); });
  mlir::registerPass([] { return mlir::weft::createCoalesceWaitsAndBarriersPass(); });
  mlir::registerPass([] { return mlir::weft::createSimplifyBoundedAffinePass(); });
  mlir::registerPass([] { return mlir::weft::createCanonicalizeThreadLDSAddressesPass(); });
  mlir::registerPass([] { return mlir::weft::createHoistWaveInvariantsPass(); });
  mlir::PassRegistration<TestShmLoopSyncPass>();
  mlir::registerPass([] {
    return mlir::weft::createNormalizeAttentionKLayoutPass();
  });
  mlir::registerPass([] {
    return mlir::weft::createPlanWmmaLayoutConversionsPass();
  });
  mlir::registerPass([] {
    return mlir::weft::createConvertWeftBaseToThreadLevelIRPass();
  });
  mlir::registerPass([] {
    return mlir::weft::createFinalizeThreadTilingPass();
  });
  mlir::registerPass([] {
    return mlir::weft::createWeftFragIRReorderPass();
  });
  mlir::registerPass([] { return mlir::weft::createLowerWeftFragmentsPass(); });
  mlir::registerPass([] { return mlir::weft::createRetainInvariantFragmentsPass(); });
  mlir::registerPass([] { return mlir::weft::createFuseFragmentAccumulatorPass(); });
  mlir::registerPass([] { return mlir::weft::createPackSharedMemoryPass(); });
  mlir::registerPass([] { return mlir::weft::createConvertWeftBaseToFragmentIRPass(); });
  mlir::registerPass([] { return mlir::weft::createConvertFragmentToThreadIRPass(); });
  mlir::registerPass([] { return mlir::weft::createPromoteGlobalToSharedAsyncPass(); });
  mlir::registerPass([] { return mlir::weft::createPromoteGemmMatrixLoadsPass(); });
  mlir::registerPass([] { return mlir::weft::createLowerWeftAsyncToSyncPass(); });
  mlir::registerPass([] { return mlir::weft::createScheduleAsyncCopiesPass(); });
  mlir::registerPass([] { return mlir::weft::createAnalyzeShmLivenessPass(); });
  mlir::registerPass([] { return mlir::weft::createAnalyzeRegisterPressurePass(); });
  mlir::registerPass([] { return mlir::weft::createSinkWaitBufferReadyPass(); });
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Thread tiling tests\n", registry));
}
