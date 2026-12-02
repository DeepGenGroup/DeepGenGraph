// Storage versioning and optional loop prefetch share one validated plan.
#include "LoopBufferPlanInternal.h"
#include "deepgengraph/Pipeline/PipelineSchedule.h"
#include "deepgengraph/Analysis/LivelinessAnalyze.h"
#include "deepgengraph/Dialect/Frisk/IR/FriskDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include <limits>

using namespace mlir;
using namespace mlir::pipeline::detail;

bool LoopBufferPlan::recoverVersions(Transfer &transfer) {
  auto family = transfer.op->getAttrOfType<IntegerAttr>(familyAttr);
  if (!family) return reject("missing buffer-family contract");
  transfer.slots.resize(slots);
  auto function = loop->getParentOfType<func::FuncOp>();
  bool invalid = false;
  DominanceInfo dominance(function);
  function.walk([&](frisk::AllocBufferOp alloc) {
    if (alloc->getAttr(familyAttr) != family) return;
    auto slot = alloc->getAttrOfType<IntegerAttr>("pipeline_slot");
    if (!slot || slot.getInt() < 0 || slot.getInt() >= slots ||
        transfer.slots[slot.getInt()] || !dominance.dominates(alloc.getResult(), loop) ||
        alloc.getResult().getType() != transfer.buffer.getType()) { invalid = true; return; }
    transfer.slots[slot.getInt()] = alloc.getResult();
  });
  if (invalid || llvm::any_of(transfer.slots, [](Value v) { return !v; }))
    return reject("incomplete or invalid buffer-family slots");
  for (Value slot : transfer.slots)
    for (Operation *user : slot.getUsers()) {
      Operation *top = user;
      while (top && top->getBlock() != loop.getBody()) top = top->getParentOp();
      if (!top || (!top->hasAttr(storageIndexAttr) && slot != transfer.buffer))
        return reject("buffer-family storage escapes its versioned loop");
    }
  // Validate the emitted selector, including its logical iteration index.
  // Metadata alone must never authorize rebinding an arbitrary descriptor.
  Value selected = transfer.buffer, ringIndex;
  auto constant = [](Value value, int64_t expected) {
    auto c = value.getDefiningOp<arith::ConstantIndexOp>();
    return c && c.value() == expected;
  };
  for (int64_t i = 0; i < slots - 1; ++i) {
    auto result = dyn_cast<OpResult>(selected);
    auto choose = selected.getDefiningOp<scf::IfOp>();
    if (!result || !choose || !choose->hasAttr(storageIndexAttr) ||
        choose->getBlock() != loop.getBody() || choose.getElseRegion().empty())
      return reject("invalid buffer version selector");
    auto cmp = choose.getCondition().getDefiningOp<arith::CmpIOp>();
    if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::eq ||
        !constant(cmp.getRhs(), i) || (ringIndex && ringIndex != cmp.getLhs()))
      return reject("invalid buffer version index");
    ringIndex = cmp.getLhs();
    auto yes = cast<scf::YieldOp>(choose.getThenRegion().front().getTerminator());
    auto no = cast<scf::YieldOp>(choose.getElseRegion().front().getTerminator());
    if (yes.getOperand(result.getResultNumber()) != transfer.slots[i])
      return reject("buffer version selector names the wrong slot");
    selected = no.getOperand(result.getResultNumber());
  }
  if (selected != transfer.slots.back()) return reject("invalid final buffer version");
  if (ringIndex) {
    auto rem = ringIndex.getDefiningOp<arith::RemUIOp>();
    auto div = rem ? rem.getLhs().getDefiningOp<arith::DivUIOp>() : arith::DivUIOp{};
    auto sub = div ? div.getLhs().getDefiningOp<arith::SubIOp>() : arith::SubIOp{};
    if (!rem || !constant(rem.getRhs(), slots) || !div ||
        !constant(div.getRhs(), loop.getStepAsInt()) || !sub ||
        sub.getLhs() != loop.getInductionVar())
      return reject("buffer version index is not the loop ordinal");
    Value lower = sub.getRhs();
    bool validLower = loop.hasConstantLowerBound() && constant(lower, loop.getConstantLowerBound());
    if (auto apply = lower.getDefiningOp<affine::AffineApplyOp>())
      validLower |= apply.getAffineMap() == loop.getLowerBoundMap() &&
                    llvm::equal(apply.getMapOperands(), loop.getLowerBoundOperands());
    if (auto maximum = lower.getDefiningOp<affine::AffineMaxOp>())
      validLower |= maximum.getAffineMap() == loop.getLowerBoundMap() &&
                    llvm::equal(maximum.getMapOperands(), loop.getLowerBoundOperands());
    auto map = loop.getLowerBoundMap();
    if (map.getNumResults() == 1) {
      if (auto dim = dyn_cast<AffineDimExpr>(map.getResult(0)))
        validLower |= lower == loop.getLowerBoundOperands()[dim.getPosition()];
      if (auto symbol = dyn_cast<AffineSymbolExpr>(map.getResult(0)))
        validLower |= lower == loop.getLowerBoundOperands()[map.getNumDims() + symbol.getPosition()];
    }
    if (!validLower) return reject("buffer version lower bound no longer matches the loop");
  }
  transfer.alloc = transfer.slots.front().getDefiningOp<frisk::AllocBufferOp>();
  return true;
}

SmallVector<Value> LoopBufferPlan::selectVersion(OpBuilder &b, Value ordinal) {
  auto loc = loop.getLoc();
  Value count = b.create<arith::ConstantIndexOp>(loc, slots);
  Value slot = b.create<arith::RemUIOp>(loc, ordinal, count);
  SmallVector<Value> selected;
  for (auto &transfer : transfers)
    selected.push_back(transfer.slots.back());
  // All buffers use the same phase. Select descriptors, never duplicate GEMMs.
  for (int64_t i = slots - 2; i >= 0; --i) {
    Value index = b.create<arith::ConstantIndexOp>(loc, i);
    Value isSlot = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, slot, index);
    SmallVector<Type> types;
    for (Value value : selected)
      types.push_back(value.getType());
    auto choose = b.create<scf::IfOp>(loc, types, isSlot, true);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&choose.getThenRegion().front());
      SmallVector<Value> values;
      for (auto &transfer : transfers)
        values.push_back(transfer.slots[i]);
      b.create<scf::YieldOp>(loc, values);
      b.setInsertionPointToStart(&choose.getElseRegion().front());
      b.create<scf::YieldOp>(loc, selected);
    }
    selected.assign(choose.getResults().begin(), choose.getResults().end());
  }
  return selected;
}

void LoopBufferPlan::allocateVersions(OpBuilder &b) {
  int64_t nextFamily = 0;
  loop->getParentOfType<func::FuncOp>().walk([&](frisk::AllocBufferOp alloc) {
    if (auto id = alloc->getAttrOfType<IntegerAttr>(familyAttr))
      nextFamily = std::max(nextFamily, id.getInt() + 1);
  });
  for (auto &transfer : transfers) {
    auto family = b.getI64IntegerAttr(nextFamily++);
    transfer.op->setAttr(familyAttr, family);
    for (int64_t i = 0; i < slots; ++i) {
      auto *alloc = b.clone(*transfer.alloc);
      alloc->setAttr(familyAttr, family);
      alloc->setAttr("pipeline_slot", b.getI64IntegerAttr(i));
      transfer.slots.push_back(alloc->getResult(0));
    }
  }
}

void LoopBufferPlan::buildVersionedLoop() {
  OpBuilder b(loop);
  auto loc = loop.getLoc();
  allocateVersions(b);
  Value lb = bound(b, true);
  Operation *firstOriginal = &loop.getBody()->front();
  b.setInsertionPointToStart(loop.getBody());
  Value delta = b.create<arith::SubIOp>(loc, loop.getInductionVar(), lb);
  Value step = b.create<arith::ConstantIndexOp>(loc, loop.getStepAsInt());
  Value ordinal = b.create<arith::DivUIOp>(loc, delta, step);
  auto current = selectVersion(b, ordinal);
  for (Operation &op : *loop.getBody()) {
    if (&op == firstOriginal) break;
    op.setAttr(storageIndexAttr, b.getUnitAttr());
  }
  for (auto [i, transfer] : llvm::enumerate(transfers)) {
    transfer.buffer.replaceAllUsesWith(current[i]);
    transfer.alloc.erase();
  }
  // Leave each original copy, copy-result alias and exact task wait in place.
  // The release also closes the final reader lifetime on loop exit.
  b.setInsertionPoint(loop.getBody()->getTerminator());
  auto release = b.create<frisk::SyncThreadsInBlockOp>(loc);
  release->setAttr(storageReleaseAttr, b.getUnitAttr());
  loop->setAttr(pipeline::bufferVersionedAttr, b.getUnitAttr());
  loop->setAttr("pipeline.slots", b.getI64IntegerAttr(slots));
  loop->setAttr("pipeline.prefetch_distance", b.getI64IntegerAttr(0));
}
