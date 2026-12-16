#ifndef DEEPGENGRAPH_PIPELINE_SHARED_PIPELINE_PLAN_H
#define DEEPGENGRAPH_PIPELINE_SHARED_PIPELINE_PLAN_H

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

namespace mlir::pipeline {
// A static_range is expanded before GraphIR. Preserve the identity of each
// expansion, its ordinal (independent of step), trip count and slot request.
inline constexpr StringLiteral staticPipelineAttr = "weft.static_pipeline";
inline constexpr int64_t automaticGroup = -1;
inline int64_t staticGroup(Operation *op) {
  if (!op->hasAttr(staticPipelineAttr)) return automaticGroup;
  auto attr = op->getAttrOfType<DenseI64ArrayAttr>(staticPipelineAttr);
  return attr && attr.size() == 4 && attr[0] >= 0 ? attr[0] : -2;
}

inline SmallVector<int64_t> streamGroups(Block &block, StringRef plan) {
  SmallVector<int64_t> groups;
  for (Operation &op : block) {
    if (!op.hasAttr(plan)) continue;
    int64_t group = staticGroup(&op);
    if (group >= automaticGroup && !llvm::is_contained(groups, group))
      groups.push_back(group);
  }
  return groups;
}

// An outer compute loop may be versioned by uniform IO guards. Do not cross
// another loop or an opaque region; callers also prove control uniformity.
inline bool isOuterPipelineLoop(Operation *op) {
  if (!isa<affine::AffineForOp, scf::ForOp>(op)) return false;
  for (Operation *parent = op->getParentOp(); parent; parent = parent->getParentOp()) {
    if (isa<func::FuncOp>(parent)) return true;
    if (!isa<scf::IfOp>(parent)) return false;
  }
  return false;
}
// AutoPipeline's provisional straight-line schedule, carried by each DMA:
// [stage, stage count, issue-after stage (-1 = ordinary safe
// hoisting, with no preceding stream readiness constraining the first issue)].
// Stage IDs are local to a stream in one block. Completion is identified by the DMA's task
// SSA, not by proximity to an unrelated wait. Keep the serial IR until physical
// validation succeeds, so rejecting a candidate needs no speculative rollback.
// Storage-only contracts, independent of issue order. Shared streams carry
// [member, member count, slot count, slot]. Cross-iteration storage carries
// [slot count, slot]; its current one-slot policy requires last-reader release.
inline constexpr StringLiteral sharedBufferPlanAttr = "weft.shared_buffer_plan";
inline constexpr StringLiteral crossIterationBufferAttr = "weft.cross_iteration_buffer";
inline constexpr StringLiteral sharedPipelinePlanAttr = "weft.shared_pipeline_plan";
// Provisional cross-iteration contract, scoped to one outer loop. The loop,
// opening DMA and overlap-anchor DMA each carry one unit attribute. Readiness
// is always recovered from the named DMA's task, never from wait proximity.
// The next address substitutes IV + original step; the first issue substitutes
// the original lower bound. Physical validation owns guards/task materialization.
inline constexpr StringLiteral crossIterationPlanAttr = "weft.cross_iteration_plan";
inline constexpr StringLiteral crossIterationIssueAttr = "weft.cross_iteration_issue";
inline constexpr StringLiteral crossIterationAnchorAttr = "weft.cross_iteration_anchor";
} // namespace mlir::pipeline

#endif
