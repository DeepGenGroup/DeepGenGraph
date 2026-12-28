// Opt-in block-tile prefetching. Keep the consumer recurrence in its original
// loop; only invariant-address global reads advance by num_stages - 1 tiles.
#include "Pipeline/PipelineSchedule.h"
#include "Pipeline/LoopBufferPlan.h"
#include "Pipeline/SharedPipelinePlan.h"
#include "Analysis/LivelinessAnalyze.h"
#include "Analysis/ScheduleAttrs.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Affine/Analysis/LoopAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "llvm/ADT/DenseSet.h"
#include <functional>
#include <limits>

namespace mlir::pipeline {
#define GEN_PASS_DEF_AUTOPIPELINE
#include "Pipeline/Passes.h.inc"
} // namespace mlir::pipeline

using namespace mlir;

namespace {
// Consume storage declarations without allocating or assigning slots.
static void planSharedCopyStream(func::FuncOp kernel, Block &block, int64_t group) {
  using namespace weft;
  using namespace pipeline;
  for (Operation *owner = block.getParentOp(); owner; owner = owner->getParentOp())
    if (hasAnyScheduleAttr(owner)) return;
  SmallVector<AsyncCopyGmToShmOp> copies;
  for (Operation &op : block) {
    if (staticGroup(&op) != group) continue;
    if (op.hasAttr(sharedPipelinePlanAttr)) return;
    auto storage = op.getAttrOfType<DenseI64ArrayAttr>(sharedBufferPlanAttr);
    if (!storage) continue;
    auto copy = dyn_cast<AsyncCopyGmToShmOp>(op);
    if (!copy || storage.size() != 4 || storage[0] != int64_t(copies.size()) ||
        !copy.getToken().hasOneUse() || hasAnyScheduleAttr(copy)) return;
    auto ready = dyn_cast<WaitBufferReadyOp>(*copy.getToken().getUsers().begin());
    if (!ready || ready->getBlock() != &block || !copy->isBeforeInBlock(ready)) return;
    copies.push_back(copy);
  }
  if (copies.size() < 2) return;
  for (auto copy : copies)
    if (copy->getAttrOfType<DenseI64ArrayAttr>(sharedBufferPlanAttr)[1] != int64_t(copies.size())) return;
  if (!isInBlockUniformControlFlow(block.getTerminator())) return;
  DenseSet<Operation *> allowed;
  SmallVector<WaitBufferReadyOp> readiness;
  Operation *last = nullptr;
  for (auto copy : copies) {
    auto ready = cast<WaitBufferReadyOp>(*copy.getToken().getUsers().begin());
    auto alloc = copy.getDst().getDefiningOp<AllocBufferOp>();
    if (!alloc || alloc->getBlock() != &block) return;
    allowed.insert(alloc); allowed.insert(copy); allowed.insert(ready);
    bool hasReader = false;
    for (OpOperand &use : copy.getDst().getUses()) {
      Operation *reader = use.getOwner();
      if (reader == copy) continue;
      if (!isa<GemmOp>(reader) || use.getOperandNumber() != 1 ||
          reader->getBlock() != &block || !ready->isBeforeInBlock(reader) ||
          hasAnyScheduleAttr(reader)) return;
      allowed.insert(reader); hasReader = true;
      if (!last || last->isBeforeInBlock(reader)) last = reader;
    }
    if (!hasReader) return;
    readiness.push_back(ready);
  }
  for (Operation *op = readiness.front(); op; op = op->getNextNode()) {
    if (hasAnyScheduleAttr(op) || op->getNumRegions() ||
        (!allowed.contains(op) && !isPure(op) &&
         !(group >= 0 && readsPipelineOperands(op)))) return;
    if (op == last) break;
  }
  DominanceInfo dominance(kernel);
  for (unsigned i = 1; i < copies.size(); ++i) {
    for (Operation *reader : copies[i - 1].getDst().getUsers())
      if (reader != copies[i - 1] && !reader->isBeforeInBlock(copies[i])) return;
    DenseSet<Operation *> visited;
    std::function<bool(Value)> available = [&](Value value) {
      if (dominance.dominates(value, readiness[i - 1])) return true;
      Operation *def = value.getDefiningOp();
      if (!def || def->getBlock() != &block || def->getNumRegions() || !isPure(def)) return false;
      if (!visited.insert(def).second) return true;
      return llvm::all_of(def->getOperands(), available);
    };
    if (!available(copies[i].getSrc())) return;
  }
  OpBuilder b(kernel.getContext());
  for (auto [i, copy] : llvm::enumerate(copies))
    copy->setAttr(sharedPipelinePlanAttr,
        b.getDenseI64ArrayAttr({int64_t(i), int64_t(copies.size()), int64_t(i) - 1}));
  llvm::errs() << "AutoPipeline shared-copy plan: stages=" << copies.size()
               << ", issue=after-previous-ready, function=" << kernel.getSymName() << '\n';
}

static void planSharedCopyStreams(func::FuncOp kernel, Block &block) {
  for (int64_t group : pipeline::streamGroups(block, pipeline::sharedBufferPlanAttr))
    planSharedCopyStream(kernel, block, group);
}

// Block lazy rebasing introduces register-tile conditionals before this plan.
// Leave them at their original position; only prove that advancing a DMA read
// cannot cross a write, synchronization or another scheduled task. In this IR
// elementwise ops may still return memrefs denoting fresh computed tiles.
static bool readOnlyTileConditional(Operation *op) {
  using namespace weft;
  using namespace pipeline;
  if (!isa<scf::IfOp>(op)) return false;
  for (Region &region : op->getRegions())
    for (Block &block : region)
      for (Operation &nested : block) {
        if (hasAnyScheduleAttr(&nested) || nested.hasAttr(crossIterationIssueAttr) ||
            nested.hasAttr(crossIterationAnchorAttr)) return false;
        if (isa<scf::IfOp>(nested)) {
          if (!readOnlyTileConditional(&nested)) return false;
          continue;
        }
        if (auto mask = dyn_cast<MaskOp>(nested)) {
          // A score mask computes a fresh register tile. Its scalar region
          // (including the dynamic KV padding predicate) is not an IO guard.
          // Check every nested operation; effectful masks still block motion.
          bool pure = true;
          mask.getRegion().walk([&](Operation *scalar) {
            if (hasAnyScheduleAttr(scalar) ||
                (!isa<scf::IfOp, scf::YieldOp, MaskYieldOp>(scalar) &&
                 (scalar->getNumRegions() || !isMemoryEffectFree(scalar))))
              pure = false;
          });
          if (!pure) return false;
          continue;
        }
        if (nested.getNumRegions()) return false;
        if (isa<scf::YieldOp, AddOp, SubOp, MaxOp, MulOp, DivOp, Exp2Op, Log2Op, RsqrtOp, CastOp,
                SoftmaxRebaseDeltaOp>(nested))
          continue;
        if (!isOrdinaryRegisterComputation(&nested)) return false;
      }
  return true;
}

static void planCrossIteration(func::FuncOp kernel, Operation *loop) {
  using namespace weft;
  using namespace pipeline;
  Block *body;
  Value iv;
  if (auto affine = dyn_cast<affine::AffineForOp>(loop)) {
    body = affine.getBody(); iv = affine.getInductionVar();
  } else if (auto scf = dyn_cast<scf::ForOp>(loop)) {
    auto step = scf.getStep().getDefiningOp<arith::ConstantIndexOp>();
    if (!step || step.value() <= 0 || !scf.getInductionVar().getType().isIndex()) return;
    body = scf.getBody(); iv = scf.getInductionVar();
  } else return;
  if (loop->hasAttr(crossIterationPlanAttr) || hasLoopPipelineHint(loop) ||
      loop->hasAttr(loopBufferSlotsAttr) ||
      hasAnyScheduleAttr(loop) || !isInBlockUniformControlFlow(body->getTerminator())) return;
  DominanceInfo dominance(kernel);
  auto address = [&](Value source, bool &varies) {
    DenseSet<Operation *> visited;
    std::function<bool(Value)> visit = [&](Value value) {
      if (value == iv) { varies = true; return true; }
      if (dominance.dominates(value, loop)) return true;
      Operation *def = value.getDefiningOp();
      if (!def || def->getBlock() != body || def->getNumRegions() || !isPure(def)) return false;
      if (!visited.insert(def).second) return true;
      return llvm::all_of(def->getOperands(), visit);
    };
    return visit(source);
  };
  auto localDestination = [&](Value value) {
    if (isa<VectorType>(value.getType())) return true;
    auto type = dyn_cast<MemRefType>(value.getType());
    Operation *def = value.getDefiningOp();
    return type && type.getMemorySpaceAsInt() != 1 && def &&
           def->getBlock() == body &&
           (isa<AllocBufferOp, ZeroOp>(def) || pipeline::readsPipelineOperands(def));
  };
  AsyncCopyGmToShmOp opening, tail;
  WaitBufferReadyOp openingReady, tailReady;
  for (Operation &op : *body) {
    if (hasAnyScheduleAttr(&op) || op.hasAttr(crossIterationIssueAttr) ||
        op.hasAttr(crossIterationAnchorAttr)) return;
    if (readOnlyTileConditional(&op)) continue;
    if (op.getNumRegions()) return;
    // This vote only reads the current peak. It stays in the consumer
    // iteration and does not authorize conditional DMA or barriers.
    if (isa<SoftmaxRebaseRequiredOp>(op)) continue;
    if (auto copy = dyn_cast<AsyncCopyGmToShmOp>(op)) {
      auto alloc = copy.getDst().getDefiningOp<AllocBufferOp>();
      auto src = dyn_cast<MemRefType>(copy.getSrc().getType());
      auto dst = dyn_cast<MemRefType>(copy.getDst().getType());
      if (!alloc || alloc->getBlock() != body || !src || !dst ||
          src.getMemorySpaceAsInt() != 1 || dst.getMemorySpaceAsInt() != 3 ||
          !dst.hasStaticShape() || src.getShape() != dst.getShape() ||
          src.getElementType() != dst.getElementType() || !copy.getToken().hasOneUse()) return;
      auto ready = dyn_cast<WaitBufferReadyOp>(*copy.getToken().getUsers().begin());
      if (!ready || ready->getBlock() != body || !copy->isBeforeInBlock(ready)) return;
      bool varies = false;
      if (!address(copy.getSrc(), varies)) return;
      bool matrixB = llvm::any_of(copy.getDst().getUses(), [](OpOperand &use) {
        return isa<GemmOp>(use.getOwner()) && use.getOperandNumber() == 1;
      });
      if (!opening && varies) {
        if (!matrixB) return;
        opening = copy; openingReady = ready;
      }
      tail = copy; tailReady = ready;
      continue;
    }
    if (auto wait = dyn_cast<WaitBufferReadyOp>(op)) {
      auto copy = wait.getToken().getDefiningOp<AsyncCopyGmToShmOp>();
      if (!copy || copy->getBlock() != body || !copy.getToken().hasOneUse()) return;
      continue;
    }
    if (isa<AllocBufferOp, ZeroOp>(op) || pipeline::readsPipelineOperands(&op) ||
        op.hasTrait<OpTrait::IsTerminator>()) continue;
    if (auto copy = dyn_cast<CopyOp>(op)) {
      if (!localDestination(copy.getDst())) return;
      continue;
    }
    if (auto reduce = dyn_cast<ReduceOp>(op)) {
      if (!localDestination(reduce->getOperand(1))) return;
      continue;
    }
    if (!isPure(&op)) return;
  }
  if (!opening || !opening->hasAttr(crossIterationBufferAttr) ||
      opening == tail || !openingReady->isBeforeInBlock(tailReady)) return;
  // The opening buffer must be dead before the anchor; the tail must still
  // have matrix work afterwards. Physical readers/aliases are revalidated late.
  for (OpOperand &use : opening.getDst().getUses()) {
    Operation *user = use.getOwner();
    if (user == opening) continue;
    if (!isa<GemmOp>(user) || use.getOperandNumber() != 1 || user->getBlock() != body ||
        !openingReady->isBeforeInBlock(user) || !user->isBeforeInBlock(tailReady)) return;
  }
  bool finalRead = false;
  for (OpOperand &use : tail.getDst().getUses()) {
    Operation *user = use.getOwner();
    if (user == tail) continue;
    if (!isa<GemmOp>(user) || use.getOperandNumber() != 1 || user->getBlock() != body ||
        !tailReady->isBeforeInBlock(user)) return;
    finalRead = true;
  }
  if (!finalRead) return;
  OpBuilder b(kernel.getContext());
  loop->setAttr(crossIterationPlanAttr, b.getUnitAttr());
  opening->setAttr(crossIterationIssueAttr, b.getUnitAttr());
  tail->setAttr(crossIterationAnchorAttr, b.getUnitAttr());
  llvm::errs() << "AutoPipeline cross-iteration plan: opening DMA, issue-after=tail-ready, function="
               << kernel.getSymName() << '\n';
}

struct AutoPipelinePass : pipeline::impl::AutoPipelineBase<AutoPipelinePass> {
  void runOnOperation() override {
    if (failed(pipeline::applyLoopPrefetchSchedule(getOperation(), prefetchDistance))) {
      signalPassFailure();
      return;
    }
    if ((doubleBuffer || crossIteration) && !getOperation().isExternal()) {
      // Include outer loops versioned by uniform IO guards. Inner compute
      // loops and existing schedule owners remain excluded.
      Block &entry = getOperation().getBody().front();
      if (doubleBuffer) planSharedCopyStreams(getOperation(), entry);
      getOperation().walk([&](Operation *op) {
        if (!pipeline::isOuterPipelineLoop(op)) return;
        if (doubleBuffer) planSharedCopyStreams(getOperation(), op->getRegion(0).front());
        if (crossIteration) planCrossIteration(getOperation(), op);
      });
    }
  }
};
} // namespace

std::unique_ptr<Pass> mlir::pipeline::createAutoPipelinePass() {
  return std::make_unique<AutoPipelinePass>();
}
