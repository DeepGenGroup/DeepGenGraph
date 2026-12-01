#ifndef DEEPGENGRAPH_PIPELINE_LOOP_BUFFER_PLAN_H
#define DEEPGENGRAPH_PIPELINE_LOOP_BUFFER_PLAN_H

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::pipeline {
inline constexpr StringLiteral loopPipelineHintAttr = "frisk.pipeline_hint";
inline constexpr StringLiteral loopBufferSlotsAttr = "frisk.buffer_slots";
inline constexpr StringLiteral bufferVersionedAttr = "pipeline.buffer_versioned";

// Storage capacity and temporal scheduling are independent inputs. Zero slots
// uses the loop's buffer_slots, then pipeline_hint; distance -1 uses hint - 1
// (or zero for a buffer-only hint). A zero distance preserves issue/wait order
// and loop carriers, with no prologue, future address or task FIFO.
struct LoopBufferOptions {
  int64_t slots = 0;
  int64_t prefetchDistance = -1;
};

// Shared transactional ownership, lifetime and completion analysis. A ring
// requires slots > distance: the future write precedes the current consumer.
// Unsupported loops remain unchanged; malformed options/hints are errors.
// Materialize once from a complete plan; do not reschedule materialized slots.
LogicalResult applyLoopBufferPlans(func::FuncOp function,
                                  const LoopBufferOptions &options = {});

// The block-tile operations whose operands are read-only; their legacy write
// effect denotes a fresh result. Shared by loop and straight-line planning.
bool readsPipelineOperands(Operation *op);
} // namespace mlir::pipeline

#endif
