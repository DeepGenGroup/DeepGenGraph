#ifndef WEFT_DIELACT_H_
#define WEFT_DIELACT_H_

// dialect
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"


#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/IntegerSet.h"

#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "Dialect/Weft/IR/WeftDialect.h.inc"
#include "Dialect/Weft/IR/WeftAttributes.h"
#include "Dialect/Weft/IR/WeftTypes.h"
#include "Dialect/Weft/IR/WeftTraits.h"
#include "Dialect/Weft/IR/WeftInterfaces.h"

#include "Dialect/Weft/Utils/Utils.h"

// #include "Dialect/Weft/IR/WeftEnums.h.inc"

#define GET_OP_CLASSES
#include "Dialect/Weft/IR/WeftOps.h.inc"

namespace mlir::weft {
// Follow task SSA through structured loops/branches; never infer identity from
// a buffer. Unknown provenance fails so analyses can conservatively decline.
LogicalResult collectAsyncTaskIssues(Value token,
    SmallVectorImpl<AsyncCopyGmToShmOp> &issues);
LogicalResult validateAsyncTaskTokens(Operation *root);
// After all issues/waits have been lowered, erase their compile-time tokens.
// Mixed early synchronous/packed lowering retains tokens until the last task.
LogicalResult lowerAsyncTaskTokens(Operation *root);
}

#endif
