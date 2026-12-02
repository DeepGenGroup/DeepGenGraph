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
#define GEN_PASS_DEF_MULTIVERSIONBUFFER
#include "deepgengraph/Pipeline/Passes.h.inc"
}
using namespace mlir;
namespace {
// Declare logical storage families before matrix/fragment lowering. Keep each
// serial allocation until physical validation can safely realize slot reuse.
// This pass never assigns issue anchors or changes copy/wait order.
static Value sharedSource(Value value) {
  for (unsigned depth = 0; depth < 32; ++depth) {
    Operation *def = value.getDefiningOp();
    if (auto view = dyn_cast_or_null<frisk::BufferViewOp>(def)) value = view.getSource();
    else if (auto view = dyn_cast_or_null<ViewLikeOpInterface>(def)) value = view.getViewSource();
    else if (auto cast = dyn_cast_or_null<memref::CastOp>(def)) value = cast.getSource();
    else return value;
  }
  return {};
}

static void planSharedCopyStream(func::FuncOp kernel, Block &block, Value stream) {
  using namespace frisk;
  using pipeline::sharedBufferPlanAttr;
  if (!isInBlockUniformControlFlow(block.getTerminator())) return;
  for (Operation *p = block.getParentOp(); p; p = p->getParentOp())
    if (hasAnyScheduleAttr(p)) return;
  struct Stage {
    AsyncCopyGmToShmOp issue;
    WaitBufferReadyOp ready;
    SmallVector<Operation *> readers;
  };
  SmallVector<Stage> stages;
  Value resource;
  MemRefType shape;
  auto origin = [](Value value) {
    for (unsigned depth = 0; depth < 32; ++depth) {
      Operation *def = value.getDefiningOp();
      if (auto view = dyn_cast_or_null<BufferViewOp>(def)) value = view.getSource();
      else if (auto view = dyn_cast_or_null<ViewLikeOpInterface>(def)) value = view.getViewSource();
      else if (auto cast = dyn_cast_or_null<memref::CastOp>(def)) value = cast.getSource();
      else return value;
    }
    return Value{};
  };
  for (Operation &op : block) {
    auto copy = dyn_cast<AsyncCopyGmToShmOp>(op);
    if (!copy) continue;
    if (sharedSource(copy.getSrc()) != stream) continue;
    // A committed or existing provisional schedule must never be rediscovered.
    if (copy->hasAttr(sharedBufferPlanAttr) || hasAnyScheduleAttr(copy)) return;
    auto alloc = copy.getDst().getDefiningOp<AllocBufferOp>();
    auto src = dyn_cast<MemRefType>(copy.getSrc().getType());
    auto dst = dyn_cast<MemRefType>(copy.getDst().getType());
    if (!alloc || alloc->getBlock() != &block || !src || !dst ||
        src.getMemorySpaceAsInt() != 1 || dst.getMemorySpaceAsInt() != 3 ||
        !dst.hasStaticShape() || src.getShape() != dst.getShape() ||
        src.getElementType() != dst.getElementType()) continue;
    if (!copy.getToken().hasOneUse()) return;
    auto ready = dyn_cast<WaitBufferReadyOp>(*copy.getToken().getUsers().begin());
    if (!ready || ready->getBlock() != &block || !copy->isBeforeInBlock(ready)) return;
    bool matrixB = llvm::any_of(copy.getDst().getUses(), [](OpOperand &use) {
      return isa<GemmOp>(use.getOwner()) && use.getOperandNumber() == 1;
    });
    if (!matrixB) continue;
    Stage stage{copy, ready, {}};
    for (OpOperand &use : copy.getDst().getUses()) {
      Operation *user = use.getOwner();
      if (user == copy) continue;
      // Only direct matrix B readers establish this stream. Aliases, mutation,
      // extra readers and nested consumers need a richer logical contract.
      auto gemm = dyn_cast<GemmOp>(user);
      if (!gemm || use.getOperandNumber() != 1 || user->getBlock() != &block ||
          !ready->isBeforeInBlock(user) || hasAnyScheduleAttr(user)) return;
      stage.readers.push_back(user);
    }
    if (stage.readers.empty()) continue;
    Value root = origin(copy.getSrc());
    if (!root) return;
    if (stages.empty()) { resource = root; shape = dst; }
    if (root != resource || dst != shape) return;
    if (!stages.empty())
      for (Operation *reader : stages.back().readers)
        if (!reader->isBeforeInBlock(copy)) return;
    stages.push_back(std::move(stage));
  }
  if (stages.size() < 2 || stages.size() > 32) return;
  DenseSet<Operation *> allowed;
  for (auto &stage : stages) {
    allowed.insert(stage.issue);
    allowed.insert(stage.ready);
    allowed.insert(stage.issue.getDst().getDefiningOp());
    for (Operation *reader : stage.readers) allowed.insert(reader);
  }
  Operation *last = stages.back().ready;
  for (Operation *reader : stages.back().readers)
    if (last->isBeforeInBlock(reader)) last = reader;
  for (Operation *op = stages.front().ready; ; op = op->getNextNode()) {
    if (hasAnyScheduleAttr(op) || op->getNumRegions() ||
        (!allowed.contains(op) && !isPure(op))) return;
    if (op == last) break;
  }
  OpBuilder b(kernel.getContext());
  for (auto [i, stage] : llvm::enumerate(stages))
    stage.issue->setAttr(sharedBufferPlanAttr, b.getDenseI64ArrayAttr(
        {int64_t(i), int64_t(stages.size()), 2, int64_t(i % 2)}));
  llvm::errs() << "MultiVersionBuffer shared-copy storage: stages=" << stages.size()
               << ", slots=2, function="
               << kernel.getSymName() << '\n';
}

static void planSharedCopyStreams(func::FuncOp kernel, Block &block) {
  // Expanded QK and PV now share a block. Analyze source streams separately;
  // effects between stages still prevent an unsafe partial/interleaved stream.
  // The current physical two-slot contract owns one stream per block. Prefer
  // the tail stream and leave other streams to ordinary dependency scheduling.
  SmallVector<Value> sources;
  for (Operation &op : block) {
    if (op.hasAttr(pipeline::sharedBufferPlanAttr)) return;
    if (auto copy = dyn_cast<frisk::AsyncCopyGmToShmOp>(op)) {
      Value source = sharedSource(copy.getSrc());
      if (source && !llvm::is_contained(sources, source)) sources.push_back(source);
    }
  }
  for (Value source : llvm::reverse(sources)) {
    planSharedCopyStream(kernel, block, source);
    if (llvm::any_of(block, [](Operation &op) {
          return op.hasAttr(pipeline::sharedBufferPlanAttr);
        })) break;
  }
}


// The opening induction-dependent matrix copy reuses one buffer across
// iterations. Scheduling must prove that its last reader precedes reissue.
static void planCrossIterationStorage(func::FuncOp kernel, Operation *loop) {
  using namespace frisk;
  using namespace pipeline;
  if (hasAnyScheduleAttr(loop) || loop->hasAttr(loopPipelineHintAttr) ||
      loop->hasAttr(loopBufferSlotsAttr)) return;
  Block *body;
  Value iv;
  if (auto affine = dyn_cast<affine::AffineForOp>(loop)) {
    body = affine.getBody(); iv = affine.getInductionVar();
  } else if (auto scf = dyn_cast<scf::ForOp>(loop)) {
    body = scf.getBody(); iv = scf.getInductionVar();
  } else return;
  if (!isInBlockUniformControlFlow(body->getTerminator())) return;
  DominanceInfo dominance(kernel);
  for (Operation &op : *body) {
    auto copy = dyn_cast<AsyncCopyGmToShmOp>(op);
    if (!copy) continue;
    bool varies = false;
    DenseSet<Operation *> visited;
    std::function<bool(Value)> address = [&](Value value) {
      if (value == iv) { varies = true; return true; }
      if (dominance.dominates(value, loop)) return true;
      Operation *def = value.getDefiningOp();
      if (!def || def->getBlock() != body || def->getNumRegions() || !isPure(def)) return false;
      if (!visited.insert(def).second) return true;
      return llvm::all_of(def->getOperands(), address);
    };
    if (!address(copy.getSrc())) return;
    if (!varies) continue;
    auto alloc = copy.getDst().getDefiningOp<AllocBufferOp>();
    if (!alloc || alloc->getBlock() != body || hasAnyScheduleAttr(copy)) return;
    bool reader = false;
    for (OpOperand &use : copy.getDst().getUses()) {
      if (use.getOwner() == copy) continue;
      if (!isa<GemmOp>(use.getOwner()) || use.getOperandNumber() != 1 ||
          use.getOwner()->getBlock() != body) return;
      reader = true;
    }
    if (reader) {
      OpBuilder b(kernel.getContext());
      copy->setAttr(crossIterationBufferAttr, b.getDenseI64ArrayAttr({1, 0}));
    }
    return;
  }
}
struct MultiVersionBufferPass
    : pipeline::impl::MultiVersionBufferBase<MultiVersionBufferPass> {
  void runOnOperation() override {
    if (failed(pipeline::applyLoopBufferStorage(getOperation(), slots))) {
      signalPassFailure(); return;
    }
    if (getOperation().isExternal()) return;
    Block &entry = getOperation().getBody().front();
    if (doubleBuffer) planSharedCopyStreams(getOperation(), entry);
    for (Operation &op : entry) {
      if (!isa<affine::AffineForOp, scf::ForOp>(op)) continue;
      if (doubleBuffer) planSharedCopyStreams(getOperation(), op.getRegion(0).front());
      if (crossIteration) planCrossIterationStorage(getOperation(), &op);
    }
  }
};
}
std::unique_ptr<Pass> mlir::pipeline::createMultiVersionBufferPass() {
  return std::make_unique<MultiVersionBufferPass>();
}
