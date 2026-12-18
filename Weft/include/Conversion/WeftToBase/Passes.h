#ifndef WEFT_CONVERSION_WEFTTOBASE_WEFTTOBASE_PASS_H
#define WEFT_CONVERSION_WEFTTOBASE_WEFTTOBASE_PASS_H

#include "mlir/Pass/Pass.h"
#include <functional>
#include <string>
namespace mlir { class ModuleOp; }
namespace mlir::func { class FuncOp; }

namespace mlir::weft {

std::unique_ptr<mlir::Pass> createConvertWeftToBasePass();
std::unique_ptr<mlir::Pass> createReorderWorkgroupsPass();
// Capture DSL axes before lowering erases the logical buffer views.
std::function<std::unique_ptr<Pass>()> prepareWorkgroupReorder(ModuleOp blockIR);
std::unique_ptr<mlir::Pass> createTileAttentionPass();
std::unique_ptr<mlir::Pass> createSpecializeBlockIOPass();
std::unique_ptr<mlir::Pass> createPeelMaskedLoopTailsPass();
std::unique_ptr<mlir::Pass> createHoistInvariantBlockInputsPass(unsigned maxWords);
std::unique_ptr<mlir::Pass> createBlockLazySoftmaxBasePass(float threshold = 8.0f);
std::unique_ptr<mlir::Pass> createBlockMaskAddBypassPass(bool requireFiniteScores = false);
std::unique_ptr<mlir::Pass> createNormalizeAttentionKLayoutPass();
std::unique_ptr<mlir::Pass> createPlanWmmaLayoutConversionsPass();
std::unique_ptr<mlir::Pass> createConvertWeftBaseToThreadLevelIRPass();
std::unique_ptr<mlir::Pass> createConvertWeftBaseToFragmentIRPass();
std::unique_ptr<mlir::Pass> createConvertFragmentToThreadIRPass();
std::unique_ptr<mlir::Pass> createFragmentDeferLaneSumPass(
    bool approximate = false, unsigned waveSize = 0);
std::unique_ptr<mlir::Pass> createFinalizeThreadTilingPass();
std::unique_ptr<mlir::Pass> createWeftFragIRReorderPass();
std::unique_ptr<mlir::Pass> createPrefetchFragmentLDSPass(unsigned distance = 0,
                                                       unsigned reductionDistance = 0);
std::unique_ptr<mlir::Pass> createRetainInvariantFragmentsPass();
std::unique_ptr<mlir::Pass> createRetainInvariantFragmentsPass(unsigned maxWords);
std::unique_ptr<mlir::Pass> createLowerWeftFragmentsPass();
std::unique_ptr<mlir::Pass> createPackSharedMemoryPass();
std::unique_ptr<mlir::Pass> createPromoteGlobalToSharedAsyncPass();
std::unique_ptr<mlir::Pass> createPromoteGemmMatrixLoadsPass(std::string wmmaLayout = "auto");
std::unique_ptr<mlir::Pass> createLowerWeftAsyncToSyncPass();
std::unique_ptr<mlir::Pass> createScheduleAsyncCopiesPass();
std::unique_ptr<mlir::Pass> createAnalyzeShmLivenessPass();
std::unique_ptr<mlir::Pass> createSinkWaitBufferReadyPass();
void sinkWaitBufferReady(mlir::func::FuncOp kernel);
// Expose register carriers and typed fragment reads without scalarizing them
// or planning physical shared storage. Consumes only serialized layout IR.
mlir::LogicalResult normalizeTypedFragmentIR(mlir::func::FuncOp kernel);
mlir::LogicalResult packSharedMemory(mlir::func::FuncOp kernel);

#define GEN_PASS_DECL_CONVERTWEFTBASETOTHREADLEVELIR
#define GEN_PASS_DECL_LOWERWEFTFRAGMENTS
#define GEN_PASS_DECL_NORMALIZEATTENTIONKLAYOUT
#define GEN_PASS_DECL_REORDERWORKGROUPS
#define GEN_PASS_DECL_PLANWMMALAYOUTCONVERSIONS
#include "Conversion/WeftToBase/Passes.h.inc"

#define GEN_PASS_REGISTRATION
#include "Conversion/WeftToBase/Passes.h.inc"

} // namespace mlir::deepgengraph

#endif
