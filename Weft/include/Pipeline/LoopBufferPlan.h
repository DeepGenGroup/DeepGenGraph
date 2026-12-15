#ifndef DEEPGENGRAPH_PIPELINE_LOOP_BUFFER_PLAN_H
#define DEEPGENGRAPH_PIPELINE_LOOP_BUFFER_PLAN_H

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::pipeline {
// User-authored DSL pipeline hint.
inline constexpr StringLiteral loopPipelineHintAttr = "weft.pipeline_hint";
inline constexpr StringLiteral loopBufferSlotsAttr = "weft.buffer_slots";
inline constexpr StringLiteral bufferVersionedAttr = "pipeline.buffer_versioned";

inline bool hasLoopPipelineHint(Operation *op) {
  return op->hasAttr(loopPipelineHintAttr);
}

// Storage and scheduling are separate transformations. Storage establishes
// explicit families/versions while preserving serial issue and wait order.
// Scheduling consumes those families; it never creates or resizes storage.
// Prefetch scheduling requires explicit async copies with matching waits.
// Run copy promotion separately before storage/scheduling when starting from
// ordinary copies; a pipeline hint never changes their transfer kind.
LogicalResult applyLoopBufferStorage(func::FuncOp function, int64_t slots = 0);
LogicalResult applyLoopPrefetchSchedule(func::FuncOp function, int64_t distance = -1);

// The block-tile operations whose operands are read-only; their legacy write
// effect denotes a fresh result. Shared by loop and straight-line planning.
bool readsPipelineOperands(Operation *op);
} // namespace mlir::pipeline

#endif
