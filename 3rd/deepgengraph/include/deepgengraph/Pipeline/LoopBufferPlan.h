#ifndef DEEPGENGRAPH_PIPELINE_LOOP_BUFFER_PLAN_H
#define DEEPGENGRAPH_PIPELINE_LOOP_BUFFER_PLAN_H

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::pipeline {
inline constexpr StringLiteral loopPipelineHintAttr = "frisk.pipeline_hint";
inline constexpr StringLiteral loopBufferSlotsAttr = "frisk.buffer_slots";
inline constexpr StringLiteral bufferVersionedAttr = "pipeline.buffer_versioned";

// Storage and scheduling are separate transformations. Storage establishes
// explicit families/versions while preserving serial issue and wait order.
// Scheduling consumes those families; it never creates or resizes storage.
LogicalResult applyLoopBufferStorage(func::FuncOp function, int64_t slots = 0);
LogicalResult applyLoopPrefetchSchedule(func::FuncOp function, int64_t distance = -1);

// The block-tile operations whose operands are read-only; their legacy write
// effect denotes a fresh result. Shared by loop and straight-line planning.
bool readsPipelineOperands(Operation *op);
} // namespace mlir::pipeline

#endif
