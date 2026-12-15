#ifndef WEFT_PIPELINE_SHARED_MEMORY_BUDGET_H
#define WEFT_PIPELINE_SHARED_MEMORY_BUDGET_H
#include "mlir/IR/BuiltinOps.h"
#include "llvm/ADT/STLFunctionalExtras.h"
namespace mlir::pipeline {
// Standalone passes retain early checks unless this transaction owns rollback.
inline constexpr StringLiteral deferredSharedBudgetAttr = "weft.defer_shared_budget";
// The callback must reach physical allocation/pooling, using the CURRENT owning
// module. Do not retain operation/analysis handles across attempts. False means
// disable optional automatic storage/issue scheduling. Retry from a deep clone:
// requested hints -> stream/K0 scheduling without hints -> serial storage.
LogicalResult runWithSharedMemoryBudget(OwningOpRef<ModuleOp> &module,
    llvm::function_ref<LogicalResult(bool)> lower);
} // namespace mlir::pipeline
#endif
