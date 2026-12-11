#ifndef WEFT_TRANSFORMS_PASSES_H
#define WEFT_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir::weft {

#define GEN_PASS_DECL
#include "Dialect/Weft/Transforms/Passes.h.inc"

std::unique_ptr<Pass> createDeepgenGraphSimplifyPass();
std::unique_ptr<Pass> createAddKernelargPermuteInfoPass();
std::unique_ptr<Pass> createConvertKernelOpToWeftPass();
std::unique_ptr<Pass> createConvertMemAndCalcOpPass();
// std::unique_ptr<Pass> createConvertCalcOpPass();
std::unique_ptr<Pass> createDeepgenGraphMemspaceAnalyzePass();
std::unique_ptr<Pass> createConvertScfForOpPass();
std::unique_ptr<Pass> createMemspaceAnalyzePass();
std::unique_ptr<Pass> createWeftCanonicalizePass();
std::unique_ptr<Pass> createWeftOpFusePass();

std::unique_ptr<Pass> createWeftFuseBlockOpsPass();
std::unique_ptr<Pass> createFuseBlockOpWithDTypeConvertOpPass();
std::unique_ptr<Pass> createOverlapPass();

#define GEN_PASS_REGISTRATION
#include "Dialect/Weft/Transforms/Passes.h.inc"

} // namespace mlir::weft

#endif // WEFT_TRANSFORMS_PASSES_H
