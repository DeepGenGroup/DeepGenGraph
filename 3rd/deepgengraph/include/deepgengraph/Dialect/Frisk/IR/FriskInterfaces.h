#ifndef DEEPGENGRAPH_FRISK_INTERFACES_H
#define DEEPGENGRAPH_FRISK_INTERFACES_H

#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

namespace mlir::frisk {
// Compiler-private scheduling state, unrelated to program memory or hardware
// synchronization. The LLVM counterpart is inaccessiblemem: readwrite.
struct ScheduleResource : SideEffects::Resource::Base<ScheduleResource> {
  StringRef getName() const final { return "frisk.schedule"; }
  bool isAddressable() const override { return false; }
};

enum class ExecutionScope { Unknown, Thread, Warp, Workgroup };
enum class ScheduleKind {
  Unknown, Compute, MMA, Load, Store, Copy, Layout, AsyncIssue, Wait, Barrier,
  SchedBarrier, Region
};
struct ExecutionSemantics {
  ExecutionScope scope = ExecutionScope::Unknown;
  ScheduleKind kind = ScheduleKind::Unknown;
  // SSA register computation, not a promise about physical allocation/spills.
  bool registerOnly = false;
  bool collective = false;
  // A boundary for generic register scheduling. Specialized schedulers must
  // still prove memory, task and participation dependencies before crossing it.
  bool schedulingBoundary = true;
};
// Uniformity is derived from SSA/control semantics. Informational
// frisk.block_uniform / frisk.wave_uniform attributes never establish proof.
enum class ControlUniformity { Unknown, Wave, Workgroup };
ControlUniformity getControlUniformity(Value value, unsigned depth = 0);
// Structured choices of logical block tiles need result/yield layout bridges
// before their types can become per-thread registers. Keep the legacy marker
// readable for serialized lazy-rebase IR.
inline bool hasBlockTileControlResults(Operation *op) {
  return op->hasAttr("frisk.block_tile_if") || op->hasAttr("frisk.lazy_rebase");
}
ExecutionSemantics inferExecutionSemantics(Operation *op);
ExecutionSemantics getExecutionSemantics(Operation *op);
// Legality for ordinary local computation motion, not a scheduling decision.
// Also accepts other dialects through their standard effect/speculation APIs.
bool isOrdinaryRegisterComputation(Operation *op);

// Computed tiles are fresh logical values. Only memref operands are read;
// scalar/vector operands and results do not introduce memory effects.
void getComputedTileReadEffects(Operation *op,
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects);
} // namespace mlir::frisk

#include "deepgengraph/Dialect/Frisk/IR/FriskInterfaces.h.inc"
#endif
