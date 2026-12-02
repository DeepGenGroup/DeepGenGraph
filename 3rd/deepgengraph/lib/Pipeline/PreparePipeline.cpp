// Opt-in block-tile prefetching. Keep the consumer recurrence in its original
// loop; only invariant-address global reads advance by num_stages - 1 tiles.
#include "deepgengraph/Pipeline/PipelineSchedule.h"
#include "deepgengraph/Pipeline/LoopBufferPlan.h"
#include "deepgengraph/Pipeline/SharedPipelinePlan.h"
#include "deepgengraph/Analysis/LivelinessAnalyze.h"
#include "deepgengraph/Analysis/ScheduleAttrs.h"
#include "deepgengraph/Dialect/Frisk/IR/FriskDialect.h"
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
#define GEN_PASS_DEF_PREPAREPIPELINE
#include "deepgengraph/Pipeline/Passes.h.inc"
}
using namespace mlir;
namespace {
static LogicalResult exposeMarkedInnerLoops(func::FuncOp kernel) {
  SmallVector<affine::AffineForOp> loops;
  kernel.walk<WalkOrder::PostOrder>([&](affine::AffineForOp loop) {
    auto full = loop->getAttrOfType<BoolAttr>("frisk.loopUnrollFull");
    if (!full || !full.getValue()) return;
    bool inner = false;
    for (Operation *p = loop; p && p != kernel; p = p->getParentOp()) {
      if (p->hasAttr(pipeline::loopPipelineHintAttr) || p->hasAttr(pipeline::loopBufferSlotsAttr) ||
          frisk::hasAnyScheduleAttr(p) ||
          p->hasAttr(pipeline::crossIterationPlanAttr)) return;
      if (p != loop && isa<affine::AffineForOp, scf::ForOp>(p)) inner = true;
    }
    if (inner) loops.push_back(loop);
  });
  uint64_t remaining = 65536;
  bool expanded = false;
  for (auto loop : loops) {
    auto count = affine::getConstantTripCount(loop);
    if (!count || !*count || *count > 64) continue;
    uint64_t size = 0;
    loop.getBody()->walk([&](Operation *) { ++size; });
    uint64_t cost = size * (*count - 1);
    if (cost > remaining) continue;
    // Frisk Base's legacy vector copy mutates subsequent uses of an iter_arg.
    // MLIR's generic unroller only understands SSA yields. Restore that SSA
    // recurrence first, or all clones would write/read the initial carrier.
    SmallVector<frisk::CopyOp> updates;
    DenseSet<Value> destinations;
    bool valid = true;
    loop.walk([&](frisk::CopyOp copy) {
      auto dst = dyn_cast<VectorType>(copy.getDst().getType());
      if (!dst || copy.hasValueResult()) return;
      auto arg = dyn_cast<BlockArgument>(copy.getDst());
      auto src = dyn_cast<ShapedType>(copy.getSrc().getType());
      auto map = copy.getOffsetMap();
      auto rank = map.getNumResults() == 1
                      ? dyn_cast<AffineConstantExpr>(map.getResult(0)) : AffineConstantExpr{};
      if (copy->getBlock() != loop.getBody() || !arg || arg.getOwner() != loop.getBody() ||
          arg.getArgNumber() == 0 || !src || src.getShape() != dst.getShape() ||
          src.getElementType() != dst.getElementType() || map.getNumInputs() != 0 ||
          !rank || rank.getValue() != dst.getRank() || !destinations.insert(arg).second) {
        valid = false;
        return;
      }
      for (Operation *user : arg.getUsers())
        if (user->getBlock() != loop.getBody()) valid = false;
      updates.push_back(copy);
    });
    if (!valid) continue;
    for (auto copy : updates) {
      OpBuilder b(copy);
      Value next = b.create<frisk::CastOp>(copy.getLoc(), copy.getDst().getType(), copy.getSrc());
      for (OpOperand &use : llvm::make_early_inc_range(copy.getDst().getUses()))
        if (use.getOwner() != copy && copy->isBeforeInBlock(use.getOwner())) use.set(next);
      copy.erase();
    }
    if (failed(affine::loopUnrollFull(loop))) return failure();
    remaining -= cost;
    expanded = true;
  }
  if (!expanded) return success();
  // Unrolling makes the temporary vector carriers redundant. Keep the direct
  // computed-tile edges visible to layout inference: otherwise an artificial
  // memref/vector boundary can materialize the QK accumulator in shared memory.
  SmallVector<frisk::CastOp> casts;
  kernel.walk([&](frisk::CastOp cast) { casts.push_back(cast); });
  for (auto outer : casts) {
    auto inner = outer->getOperand(0).getDefiningOp<frisk::CastOp>();
    if (!inner || !isa<VectorType>(inner->getResult(0).getType())) continue;
    Value original = inner->getOperand(0);
    if (original.getType() != outer->getResult(0).getType() ||
        !isa_and_nonnull<frisk::GemmOp, frisk::ZeroOp>(original.getDefiningOp())) continue;
    outer->getResult(0).replaceAllUsesWith(original);
    outer.erase();
    // Do not erase inner until after the traversal: it may be in casts too.
  }
  SmallVector<frisk::CastOp> dead;
  kernel.walk([&](frisk::CastOp cast) {
    if (cast->use_empty()) dead.push_back(cast);
  });
  for (auto cast : llvm::reverse(dead)) cast.erase();
  return success();
}

struct PreparePipelinePass : pipeline::impl::PreparePipelineBase<PreparePipelinePass> {
  void runOnOperation() override {
    if (failed(exposeMarkedInnerLoops(getOperation()))) signalPassFailure();
  }
};
}
std::unique_ptr<Pass> mlir::pipeline::createPreparePipelinePass() {
  return std::make_unique<PreparePipelinePass>();
}
