// Recognize annotated online-softmax after attention tiling, while complete
// logical rows and output-column states are still explicit. No fragment scan
// or analysis-only loop expansion is needed.
#include "Analysis/HardwareSpecification.h"
#include "Conversion/WeftToBase/Passes.h"
#include "Conversion/MaskAddBypass.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <cmath>
#include <limits>

namespace mlir::weft {
namespace {
using Loop = affine::AffineForOp;
constexpr StringLiteral Marker = "weft.lazy_softmax_base";
Value peel(Value v) {
  while (auto cast = v.getDefiningOp<CastOp>()) {
    auto input = dyn_cast<ShapedType>(cast.getOperand().getType());
    auto output = dyn_cast<ShapedType>(v.getType());
    if (!input || !output || input.getShape() != output.getShape()) break;
    if (getElementTypeOrSelf(cast.getOperand().getType()) !=
        getElementTypeOrSelf(v.getType())) break;
    v = cast.getOperand();
  }
  return v;
}
bool constant(Value v, bool negInf = false) {
  v = peel(v);
  if (v.getDefiningOp<ZeroOp>()) return !negInf;
  Attribute attr;
  if (matchPattern(v, m_Constant(&attr))) {
    if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
      if (!dense.isSplat()) return false;
      attr = dense.getSplatValue<Attribute>();
    }
    if (auto f = dyn_cast<FloatAttr>(attr))
      return negInf ? f.getValue().isNegInfinity() : f.getValue().isZero();
  }
  if (auto add = v.getDefiningOp<AddOp>())
    return (constant(add.getLhs()) && constant(add.getRhs(), negInf)) ||
           (constant(add.getRhs()) && constant(add.getLhs(), negInf));
  return false;
}
bool uniform(Value v) {
  return getControlUniformity(v) == ControlUniformity::Workgroup;
}
bool constantFloat(Value v, float expected) {
  v = peel(v);
  Attribute attr;
  if (matchPattern(v, m_Constant(&attr))) {
    if (auto dense = dyn_cast<DenseElementsAttr>(attr)) {
      if (!dense.isSplat()) return false;
      attr = dense.getSplatValue<Attribute>();
    }
    if (auto f = dyn_cast<FloatAttr>(attr))
      return f.getType().isF32() && f.getValueAsDouble() == expected;
  }
  if (auto add = v.getDefiningOp<AddOp>())
    return (constant(add.getLhs()) && constantFloat(add.getRhs(), expected)) ||
           (constant(add.getRhs()) && constantFloat(add.getLhs(), expected));
  return false;
}
// Read through representation casts, but never through memory aliases. Writes
// are accepted only when explicitly listed by the recurrence matcher.
bool usesOnly(Value v, const llvm::SmallPtrSetImpl<Operation *> &allowed) {
  for (Operation *user : v.getUsers()) {
    if (allowed.contains(user)) continue;
    if (auto cast = dyn_cast<CastOp>(user)) {
      if (peel(cast.getResult()) != peel(v) || !usesOnly(cast, allowed)) return false;
    } else return false;
  }
  return true;
}
bool accumulatorUsesOnly(Value value, GemmOp next) {
  for (OpOperand &use : value.getUses()) {
    if (use.getOwner() == next && use.getOperandNumber() == 2) continue;
    auto cast = dyn_cast<CastOp>(use.getOwner());
    if (!cast || peel(cast.getResult()) != peel(value) ||
        !accumulatorUsesOnly(cast.getResult(), next)) return false;
  }
  return true;
}
bool whole(CopyOp copy) {
  auto map = copy.getOffsetMap();
  return !copy.getNumResults() && map.getNumResults() == 1 &&
      map.getResult(0) == getAffineConstantExpr(2, copy.getContext());
}
struct Plan {
  Loop loop, qk;
  GemmOp directQK;
  MaxOp maximum;
  ReduceOp peak;
  SubOp shift;
  SmallVector<SubOp> diffs;
  SmallVector<Exp2Op> alphas;
  SmallVector<MulOp> scales;
  CopyOp maxWrite;
  unsigned baseIndex;
  Value scores;
  bool finiteMaxInit = false;
};
bool match(MaxOp maximum, Plan &p, std::string &why) {
  auto fail = [&](StringRef reason) { why = reason.str(); return false; };
  p.maximum = maximum;
  p.loop = dyn_cast<Loop>(maximum->getParentOp());
  if (!p.loop || !isa<func::FuncOp>(p.loop->getParentOp()) ||
      !llvm::all_of(p.loop.getControlOperands(), uniform)) return fail("nonuniform or nested key loop");
  auto base = dyn_cast<BlockArgument>(peel(maximum.getRhs()));
  if (!base || base.getOwner() != p.loop.getBody() || base.getArgNumber() == 0)
    return fail("missing running-max carrier");
  p.baseIndex = base.getArgNumber() - 1;
  auto *backedge = p.loop.getBody()->getTerminator();
  // Graph lowering carries immutable tile values through representation
  // casts. Legacy BlockIR instead writes into a vector carrier and yields it.
  // Match both without introducing mutation into the SSA recurrence.
  bool ssa = peel(backedge->getOperand(p.baseIndex)) == maximum;
  auto uniqueYield = [&](Value value) {
    return llvm::count_if(backedge->getOperands(),
                         [&](Value v) { return peel(v) == value; }) == 1;
  };
  if (ssa ? !uniqueYield(maximum) :
      (backedge->getOperand(p.baseIndex) != base || !uniqueYield(base)))
    return fail("invalid running-max backedge");
  auto rowType = dyn_cast<VectorType>(base.getType());
  p.finiteMaxInit = constantFloat(p.loop.getInits()[p.baseIndex],
                                 std::numeric_limits<float>::lowest());
  if (!rowType || rowType.getRank() != 2 || rowType.getDimSize(1) != 1 ||
      !rowType.getElementType().isF32() ||
      !(constant(p.loop.getInits()[p.baseIndex], true) || p.finiteMaxInit) ||
      !p.loop.getResult(p.baseIndex).use_empty()) return fail("invalid or escaped running max");
  Value peak = peel(maximum.getLhs());
  if (!peak.getDefiningOp<AllocBufferOp>()) return fail("peak is not owned reduction storage");
  for (Operation *u : peak.getUsers())
    if (auto r = dyn_cast<ReduceOp>(u); r && r.getDst() == peak) {
      if (p.peak) return fail("multiple peak writers");
      p.peak = r;
    }
  if (!p.peak || p.peak->getBlock() != p.loop.getBody() ||
      p.peak.getKind() != "max" || p.peak.getDim() != 1 ||
      !usesOnly(peak, llvm::SmallPtrSet<Operation *, 4>{maximum, p.peak}))
    return fail("invalid row reduction");
  p.scores = peel(p.peak.getSrc());
  for (Operation *u : maximum->getUsers()) {
    if (auto sub = dyn_cast<SubOp>(u); sub && sub.getRhs() == maximum) {
      if (peel(sub.getLhs()) == base) p.diffs.push_back(sub);
      else if (peel(sub.getLhs()) == p.scores) { if (p.shift) return fail("duplicate score shift"); p.shift = sub; }
      else return fail("unknown max subtraction");
    } else if (auto copy = dyn_cast<CopyOp>(u); copy && copy.getDst() == base && whole(copy)) {
      if (ssa) return fail("mixed SSA and mutable max updates");
      if (p.maxWrite) return fail("duplicate max update"); p.maxWrite = copy;
    } else if (ssa && (u == backedge ||
               (isa<CastOp>(u) && peel(u->getResult(0)) == maximum &&
                usesOnly(u->getResult(0), llvm::SmallPtrSet<Operation *, 4>{backedge})))) {
      // The unique maximum backedge was checked above.
    } else return fail("escaped maximum");
  }
  if (p.diffs.empty() || !p.shift || (!ssa && !p.maxWrite)) return fail("incomplete max recurrence");
  llvm::SmallPtrSet<Operation *, 16> baseUses{maximum};
  for (auto diff : p.diffs) {
    if (diff->getBlock() != p.loop.getBody() || !diff->hasOneUse())
      return fail("escaped alpha exponent");
    auto alpha = dyn_cast<Exp2Op>(*diff->getUsers().begin());
    if (!alpha || alpha->getBlock() != p.loop.getBody()) return fail("rescale is not exp2");
    p.alphas.push_back(alpha);
    baseUses.insert(diff);
  }
  if (!ssa) { baseUses.insert(p.maxWrite); baseUses.insert(backedge); }
  if (!usesOnly(base, baseUses)) return fail("escaped base state");
  llvm::SmallPtrSet<void *, 8> states;
  SmallVector<std::pair<Value, Operation *>> updates;
  for (auto alpha : p.alphas) for (Operation *u : alpha->getUsers()) {
    auto scale = dyn_cast<MulOp>(u);
    if (!scale || scale->getBlock() != p.loop.getBody() || scale.getRhs() != alpha)
      return fail("escaped alpha");
    auto state = dyn_cast<BlockArgument>(peel(scale.getLhs()));
    auto type = state ? dyn_cast<VectorType>(state.getType()) : VectorType();
    if (!state || state.getOwner() != p.loop.getBody() || state.getArgNumber() == 0 ||
        !type || type.getRank() != 2 || !type.getElementType().isF32() ||
        type.getDimSize(0) != rowType.getDimSize(0) ||
        cast<ShapedType>(scale.getType()).getShape() != type.getShape() ||
        !constant(p.loop.getInits()[state.getArgNumber() - 1])) return fail("invalid scaled state");
    CopyOp writer;
    for (Operation *use : state.getUsers()) {
      if (use == scale || (!ssa && use == backedge)) continue;
      if (ssa) return fail("escaped SSA state");
      auto copy = dyn_cast<CopyOp>(use);
      if (!copy || copy.getDst() != state || !whole(copy) || writer) return fail("partial or escaped state");
      writer = copy;
    }
    if (!states.insert(state.getAsOpaquePointer()).second || (!ssa && !writer))
      return fail("missing or duplicate state update");
    Value yielded = backedge->getOperand(state.getArgNumber() - 1);
    if (ssa ? !uniqueYield(peel(yielded)) :
        (yielded != state || !uniqueYield(state)))
      return fail("invalid scaled-state backedge");
    // State is fed back only after its scaled version has been consumed.
    if (!ssa && !scale->isBeforeInBlock(writer)) return fail("state overwritten before rescale");
    p.scales.push_back(scale);
    updates.emplace_back(peel(ssa ? yielded : writer.getSrc()),
                         ssa ? backedge : writer.getOperation());
  }
  if (p.scales.size() < 2) return fail("missing denominator/output states");
  if (!p.shift->hasOneUse()) return fail("escaped shifted scores");
  auto weights = dyn_cast<Exp2Op>(*p.shift->getUsers().begin());
  if (!weights) return fail("weights are not exp2 of shifted scores");
  unsigned denominator = ~0u;
  SmallVector<unsigned> outputs;
  llvm::SmallPtrSet<Operation *, 16> weightUsers;
  llvm::SmallPtrSet<Operation *, 16> weightedProducts;
  SmallVector<Value> probabilityCasts;
  for (auto [i, scale] : llvm::enumerate(p.scales)) {
    auto state = cast<BlockArgument>(peel(scale.getLhs()));
    auto [update, writer] = updates[i];
    auto add = update.getDefiningOp<AddOp>();
    Value increment;
    if (add) {
      if (peel(add.getRhs()) == scale) increment = peel(add.getLhs());
      else if (peel(add.getLhs()) == scale) increment = peel(add.getRhs());
      else return fail("update does not add scaled state");
    }
    auto gemm = (add ? increment : update).getDefiningOp<GemmOp>();
    if (gemm) {
      auto probabilities = gemm.getA().getDefiningOp<CastOp>();
      if (gemm.getTransA() || !probabilities || peel(probabilities.getOperand()) != weights ||
          (add ? !constant(gemm.getAcc()) : peel(gemm.getAcc()) != scale))
        return fail("output is not a weighted PV recurrence");
      weightUsers.insert(probabilities);
      weightedProducts.insert(gemm);
      probabilityCasts.push_back(probabilities.getResult());
      if (add && !usesOnly(gemm, llvm::SmallPtrSet<Operation *, 4>{add}))
        return fail("weighted product escapes accumulation");
      outputs.push_back(state.getArgNumber() - 1);
    } else {
      if (!add || !increment.getDefiningOp<AllocBufferOp>() || denominator != ~0u)
        return fail("invalid denominator update");
      ReduceOp sum;
      for (Operation *use : increment.getUsers())
        if (auto reduce = dyn_cast<ReduceOp>(use); reduce && reduce.getDst() == increment) {
          if (sum) return fail("multiple sum writers"); sum = reduce;
        }
      if (!sum || sum.getKind() != "add" || sum.getDim() != 1 || peel(sum.getSrc()) != weights ||
          !usesOnly(increment, llvm::SmallPtrSet<Operation *, 4>{sum, add}))
        return fail("denominator does not sum weights");
      weightUsers.insert(sum);
      denominator = state.getArgNumber() - 1;
    }
    Operation *consumer = add ? add.getOperation() : gemm.getOperation();
    if (!usesOnly(scale, llvm::SmallPtrSet<Operation *, 4>{consumer}) ||
        !usesOnly(update, llvm::SmallPtrSet<Operation *, 4>{writer}))
      return fail("escaped scaled/update state");
  }
  if (denominator == ~0u || outputs.empty() || !usesOnly(weights, weightUsers))
    return fail("incomplete or escaped weighted recurrence");
  for (Value probabilities : probabilityCasts)
    for (OpOperand &use : probabilities.getUses())
      if (!weightedProducts.contains(use.getOwner()) || use.getOperandNumber() != 0)
        return fail("converted weights escape weighted recurrence");
  llvm::SmallPtrSet<Operation *, 8> normalizers;
  llvm::SmallPtrSet<Operation *, 8> denominatorUsers;
  SmallVector<MaxOp> guards;
  for (unsigned index : outputs) {
    Value result = p.loop.getResult(index);
    for (Operation *use : result.getUsers()) {
      auto divide = dyn_cast<DivOp>(use);
      if (!divide || divide.getLhs() != result)
        return fail("output state escapes normalization");
      Value divisor = peel(divide.getRhs());
      if (divisor != p.loop.getResult(denominator)) {
        auto guard = divisor.getDefiningOp<MaxOp>();
        if (!guard ||
            !((peel(guard.getLhs()) == p.loop.getResult(denominator) && constantFloat(guard.getRhs(), 1)) ||
              (peel(guard.getRhs()) == p.loop.getResult(denominator) && constantFloat(guard.getLhs(), 1))))
          return fail("unsupported denominator guard");
        denominatorUsers.insert(guard);
        guards.push_back(guard);
      } else denominatorUsers.insert(divide);
      normalizers.insert(divide);
    }
  }
  for (auto guard : guards)
    if (!usesOnly(guard, normalizers)) return fail("guarded denominator escapes normalization");
  if (!usesOnly(p.loop.getResult(denominator), denominatorUsers)) return fail("denominator escapes normalization");
  Value product = p.scores;
  if (auto add = product.getDefiningOp<AddOp>()) {
    auto mask = peel(add.getRhs()).getDefiningOp<MaskOp>();
    if (!mask || cast<ShapedType>(mask.getResult().getType()).getShape() !=
                     cast<ShapedType>(peel(add.getLhs()).getType()).getShape())
      return fail("only additive mask score epilogues are supported");
    product = peel(add.getLhs());
  }
  if (!usesOnly(p.scores, llvm::SmallPtrSet<Operation *, 4>{p.peak, p.shift}))
    return fail("escaped scores");
  if (auto result = dyn_cast<OpResult>(product)) p.qk = dyn_cast<Loop>(result.getOwner());
  if (p.qk) {
    if (p.qk->getBlock() != p.loop.getBody() || p.qk.getNumResults() != 1 ||
        !constant(p.qk.getInits()[0])) return fail("invalid QK loop seed");
    GemmOp gemm;
    for (auto g : p.qk.getBody()->getOps<GemmOp>()) { if (gemm) return fail("multiple QK GEMMs"); gemm = g; }
    Value acc = p.qk.getRegionIterArgs()[0];
    if (!gemm || peel(gemm.getAcc()) != acc || !gemm->hasOneUse()) return fail("invalid QK accumulator");
    auto copy = dyn_cast<CopyOp>(*gemm->getUsers().begin());
    auto yield = cast<affine::AffineYieldOp>(p.qk.getBody()->getTerminator());
    if (!copy || copy.getDst() != acc || !whole(copy) || yield.getOperand(0) != acc ||
        !usesOnly(acc, llvm::SmallPtrSet<Operation *, 4>{gemm, copy, yield})) return fail("escaped QK seed");
  } else {
    p.directQK = product.getDefiningOp<GemmOp>();
    if (!p.directQK) return fail("missing zero-seeded QK");
    // Explicit split-D is a straight SSA accumulation chain. Seed only the
    // first GEMM, preserving every partial product and its original order.
    while (!constant(p.directQK.getAcc())) {
      Value previous = peel(p.directQK.getAcc());
      auto gemm = previous.getDefiningOp<GemmOp>();
      if (!gemm || gemm->getBlock() != p.loop.getBody() ||
          !gemm->isBeforeInBlock(p.directQK) ||
          gemm.getType() != p.directQK.getType() ||
          !accumulatorUsesOnly(previous, p.directQK))
        return fail("QK chain is not zero-seeded or has escaped partial scores");
      p.directQK = gemm;
    }
    if (p.directQK->getBlock() != p.loop.getBody())
      return fail("QK seed is outside the key loop");
  }
  Operation *scoreUser = p.scores.getDefiningOp();
  if (!usesOnly(product, llvm::SmallPtrSet<Operation *, 4>{p.peak, p.shift, scoreUser}))
    return fail("escaped QK result");
  return true;
}
Value castTo(OpBuilder &b, Location loc, Value value, Type type) {
  return value.getType() == type ? value : b.create<CastOp>(loc, type, value);
}
void uniformAttrs(scf::IfOp op, bool block, OpBuilder &b) {
  // Informational output of this transformation. Consumers must prove scope
  // from the predicate, not trust arbitrary input annotations.
  op->setAttr("weft.block_uniform", b.getBoolAttr(block));
  op->setAttr("weft.wave_uniform", b.getBoolAttr(true));
  op->setAttr("weft.lazy_rebase", b.getUnitAttr());
  op->setAttr("weft.block_tile_if", b.getUnitAttr());
}
// Keep row visibility independent of the normalization recurrence. In a row
// with finite scores, its first nonempty tile is rebased to peak zero, so its
// mass is positive; every later rebase also contributes exp2(0) = 1. All-masked
// tiles leave zero mass and peak -inf. A NaN/inf-poisoned mass stays observable
// through the final division, irrespective of this auxiliary state. Tracking
// the maximum of previously seen (shifted) peaks thus preserves empty rows
// without observing the full lane sum on every iteration.
Value addSeenPeakState(Plan &p) {
  OpBuilder b(p.loop);
  auto loc = p.loop.getLoc();
  auto row = cast<VectorType>(p.loop.getRegionIterArgs()[p.baseIndex].getType());
  Value initial = b.create<arith::ConstantOp>(loc,
      DenseElementsAttr::get(row, b.getFloatAttr(row.getElementType(), -INFINITY)));
  SmallVector<Value> inits(p.loop.getInits());
  inits.push_back(initial);
  auto next = b.create<Loop>(loc, p.loop.getLowerBoundOperands(),
      p.loop.getLowerBoundMap(), p.loop.getUpperBoundOperands(),
      p.loop.getUpperBoundMap(), p.loop.getStepAsInt(), inits);
  for (NamedAttribute attr : p.loop->getAttrs())
    if (attr.getName() != "operandSegmentSizes")
      next->setAttr(attr.getName(), attr.getValue());
  next.getRegion().takeBody(p.loop.getRegion());
  Value seen = next.getBody()->addArgument(row, loc);
  auto yield = cast<affine::AffineYieldOp>(next.getBody()->getTerminator());
  yield->insertOperands(yield.getNumOperands(), seen);
  for (auto [oldResult, newResult] : llvm::zip(p.loop.getResults(), next.getResults()))
    oldResult.replaceAllUsesWith(newResult);
  p.loop.erase();
  p.loop = next;
  return seen;
}
void apply(Plan &p, float threshold, bool eliminateNaNGuards) {
  // match() proves the complete recurrence, including *all* observers of the
  // weights, running maximum, denominator and unnormalized output. A NaN
  // score survives subtraction/exp2 and poisons the row's sum. The sum remains
  // NaN through either lazy branch (multiply/add or forwarding) and every
  // subsequent iteration, so final output/denominator is NaN regardless of
  // whether the peak propagated it. The maximum itself is never observable.
  // All-masked rows and infinities keep their arithmetic behavior; this is not
  // an nnan/ninf assumption and must not add those fast-math flags.
  // Lazy rebasing already permits approximate finite arithmetic: ignoring a
  // NaN row's peak can change a wave's rebase vote and hence rounding in other
  // rows. Keep this elimination within that existing approximate transform.
  if (eliminateNaNGuards && p.peak->hasAttr("weft.nan_propagate")) {
    p.peak->removeAttr("weft.nan_propagate");
    llvm::errs() << "Whole softmax NaN elimination: row-max=1, propagation=denominator\n";
  }
  Value seenPeak = p.finiteMaxInit ? addSeenPeakState(p) : Value{};
  auto loc = p.maximum.getLoc();
  Value base = p.loop.getRegionIterArgs()[p.baseIndex];
  Type row = base.getType();
  OpBuilder b(p.loop);
  Value zero = b.create<arith::ConstantOp>(loc, row, b.getZeroAttr(row));
  p.loop.getInitsMutable()[p.baseIndex].set(zero);
  b.setInsertionPoint(p.qk ? p.qk.getOperation() : p.directQK.getOperation());
  Type seedType = p.qk ? p.qk.getInits()[0].getType() : p.directQK.getAcc().getType();
  // Broadcast through block arithmetic; only the first K accumulator changes.
  // This approximate rewrite already permits signed-zero changes. Use the
  // additive identity -0 so lowering can forward base without a +0 instruction
  // per owned row at the start of every QK iteration.
  auto seedShape = cast<ShapedType>(seedType);
  auto seedVector = VectorType::get(seedShape.getShape(), seedShape.getElementType());
  Value seedZero = b.create<arith::ConstantOp>(loc, DenseElementsAttr::get(
      seedVector, b.getFloatAttr(seedShape.getElementType(), -0.0)));
  seedZero = castTo(b, loc, seedZero, seedType);
  Value seed = b.create<AddOp>(loc, seedType, seedZero, base);
  if (p.qk) p.qk.getInitsMutable()[0].set(seed);
  else p.directQK.getAccMutable().assign(seed);
  b.setInsertionPoint(p.maximum);
  // Sliding-window loops start at a runtime max lower bound. Their first
  // iteration is still well-defined; comparing against zero disabled the
  // optimization (or would miss the initial rebase) for nonzero windows.
  Value lower = b.create<affine::AffineMaxOp>(loc, p.loop.getLowerBoundMap(),
                                             p.loop.getLowerBoundOperands());
  Value first = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                      p.loop.getInductionVar(), lower);
  Value peak = p.peak.getDst();
  auto take = b.create<SoftmaxRebaseRequiredOp>(loc, b.getI1Type(), peak, first,
      b.getF32FloatAttr(threshold), seenPeak);
  if (seenPeak) take->setAttr("weft.empty_row_peak", b.getUnitAttr());
  SmallVector<Type> types{p.shift.getType()};
  for (auto scale : p.scales) types.push_back(scale.getType());
  types.push_back(p.maximum.getType());
  auto branch = b.create<scf::IfOp>(loc, types, take, true);
  uniformAttrs(branch, false, b);
  branch->setAttr("weft.lazy_rebase_score", b.getI64IntegerAttr(0));
  b.setInsertionPointToStart(&branch.getThenRegion().front());
  Value delta, rescale;
  if (p.finiteMaxInit) {
    // Empty rows keep base=0 until their first visible tile. Clamping -inf to
    // the lowest float would instead seed QK with FLT_MAX and lose its scores.
    // A row may first become visible after iteration zero (e.g. window masks).
    auto shift = b.create<SoftmaxRebaseDeltaOp>(loc, row, peak, seenPeak);
    shift->setAttr("weft.empty_row_peak", b.getUnitAttr());
    delta = shift;
    Value positive = b.create<MaxOp>(loc, row, delta, zero);
    Value negative = b.create<SubOp>(loc, row, zero, positive);
    rescale = b.create<Exp2Op>(loc, row, negative);
  } else {
    // Both choices are workgroup-uniform first-iteration control. Once layouts
    // are resolved they can become register selects. Bound exp2's argument even
    // when speculated on a first tile with a very negative peak.
    auto chooseDelta = b.create<scf::IfOp>(loc, TypeRange{row}, first, true);
    uniformAttrs(chooseDelta, true, b);
    b.setInsertionPointToStart(&chooseDelta.getThenRegion().front());
    b.create<scf::YieldOp>(loc, castTo(b, loc, peak, row));
    b.setInsertionPointToStart(&chooseDelta.getElseRegion().front());
    Value positive = b.create<MaxOp>(loc, row, peak, zero);
    b.create<scf::YieldOp>(loc, positive);
    b.setInsertionPointAfter(chooseDelta);
    delta = chooseDelta.getResult(0);
    auto chooseAlpha = b.create<scf::IfOp>(loc, TypeRange{row}, first, true);
    uniformAttrs(chooseAlpha, true, b);
    b.setInsertionPointToStart(&chooseAlpha.getThenRegion().front());
    Value oneScalar = b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(1));
    Value one = b.create<AddOp>(loc, row, zero, oneScalar);
    b.create<scf::YieldOp>(loc, one);
    b.setInsertionPointToStart(&chooseAlpha.getElseRegion().front());
    Value alphaDelta = b.create<MaxOp>(loc, row, peak, zero);
    Value negative = b.create<SubOp>(loc, row, zero, alphaDelta);
    Value alpha = b.create<Exp2Op>(loc, row, negative);
    b.create<scf::YieldOp>(loc, alpha);
    b.setInsertionPointAfter(chooseAlpha);
    rescale = chooseAlpha.getResult(0);
  }
  SmallVector<Value> slow;
  slow.push_back(b.create<SubOp>(loc, p.shift.getType(), p.scores, delta));
  for (auto scale : p.scales)
    slow.push_back(b.create<MulOp>(loc, scale.getType(), scale.getLhs(), rescale));
  slow.push_back(b.create<SubOp>(loc, p.maximum.getType(), base, delta));
  b.create<scf::YieldOp>(loc, slow);
  b.setInsertionPointToStart(&branch.getElseRegion().front());
  SmallVector<Value> fast{castTo(b, loc, p.scores, p.shift.getType())};
  for (auto scale : p.scales) fast.push_back(castTo(b, loc, scale.getLhs(), scale.getType()));
  fast.push_back(castTo(b, loc, base, p.maximum.getType()));
  b.create<scf::YieldOp>(loc, fast);
  if (seenPeak) {
    // Consume the old marker and peak immediately after the rebase decision;
    // keeping this update at the backedge extends both across all PV GEMMs.
    b.setInsertionPointAfter(branch);
    Value updated = b.create<MaxOp>(loc, row, seenPeak, peak);
    auto yield = cast<affine::AffineYieldOp>(p.loop.getBody()->getTerminator());
    yield.setOperand(yield.getNumOperands() - 1, updated);
  }
  p.shift.replaceAllUsesWith(branch.getResult(0));
  for (auto [i, scale] : llvm::enumerate(p.scales)) {
    scale.replaceAllUsesWith(branch.getResult(i + 1)); scale.erase();
  }
  // Preserve either the SSA cast/yield boundary or the legacy copy writer.
  // The subtraction users are erased immediately below.
  p.maximum.replaceAllUsesWith(branch.getResults().back());
  p.shift.erase();
  for (auto alpha : p.alphas) alpha.erase();
  for (auto diff : p.diffs) diff.erase();
  p.maximum.erase();
}
class BlockLazySoftmaxBasePass : public PassWrapper<BlockLazySoftmaxBasePass, OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BlockLazySoftmaxBasePass)
  BlockLazySoftmaxBasePass() = default;
  BlockLazySoftmaxBasePass(float t) { threshold = t; }
  BlockLazySoftmaxBasePass(const BlockLazySoftmaxBasePass &p) : PassWrapper(p) {}
  Option<float> threshold{*this, "threshold", llvm::cl::init(8.0f)};
  Option<bool> eliminateNaNGuards{*this, "eliminate-nan-guards", llvm::cl::init(true),
      llvm::cl::desc("Eliminate redundant peak NaN guards after proving the complete normalized recurrence")};
  StringRef getArgument() const final { return "weft-block-lazy-softmax-base"; }
  StringRef getDescription() const final { return "Delay annotated online-softmax rebasing after attention tiling"; }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<WeftDialect, arith::ArithDialect, affine::AffineDialect, scf::SCFDialect>();
  }
  void runOnOperation() override {
    auto f = getOperation();
    if (!std::isfinite(threshold) || threshold <= 0 || threshold > 15) {
      f.emitError("lazy softmax threshold must be in (0,15]"); return signalPassFailure();
    }
    if (f.empty() || f->hasAttr(Marker) || mask_add_bypass::isProtected(f)) return;
    auto *hw = GetActiveHWSpecification(f.getContext());
    int64_t warpSize = hw->getWarpsize();
    auto threads = f->getAttrOfType<IntegerAttr>("thread_num");
    if (!threads || threads.getInt() <= 0 || threads.getInt() > 1024 || threads.getInt() % warpSize) return;
    auto waves = f->getAttrOfType<DenseI64ArrayAttr>("weft.block_warps");
    // A row split between waves would require a workgroup vote. Do not
    // introduce the wave-owned predicate unless ownership is already known.
    if (waves) {
      int64_t expectedWarps = threads.getInt() / warpSize;
      bool portableWave64 = hw->getKind() == HW_KIND_NVIDIA && warpSize == 32 &&
                            waves.size() == 2 && waves[1] == 1 && waves[0] * 2 == expectedWarps;
      if (waves.size() != 2 || waves[1] != 1 || (waves[0] != expectedWarps && !portableWave64)) return;
    } else if (threads.getInt() > 3 * warpSize) {
      // The default square-factor placement is Mx1 for one to three waves.
      // Larger unconfigured workgroups conservatively retain exact rebasing.
      return;
    }
    for (NamedAttribute attr : f->getAttrs()) {
      std::string value; llvm::raw_string_ostream os(value); attr.getValue().print(os);
      if (StringRef(value).contains("+wavefrontsize32") || StringRef(value).contains("-wavefrontsize64")) return;
    }
    OwningOpRef<func::FuncOp> trial(cast<func::FuncOp>(f->clone()));
    SmallVector<MaxOp> candidates;
    trial->walk([&](MaxOp op) {
      auto marker = op->getAttrOfType<StringAttr>("weft.online_softmax");
      auto role = op->getAttrOfType<StringAttr>("weft.softmax_role");
      if (marker && marker == "exp2-v1" && role && role == "running_max") candidates.push_back(op);
    });
    for (auto candidate : candidates) {
      Plan p; std::string why;
      if (!match(candidate, p, why)) {
        llvm::errs() << "Block lazy softmax base: skipped, " << why << '\n'; continue;
      }
      unsigned states = p.scales.size();
      apply(p, threshold, eliminateNaNGuards);
      // The replaced -inf/zero initializers are logical computed tiles with
      // conservative memref read effects. Generic DCE cannot remove them;
      // leaving them behind would introduce unanchored layout components.
      bool changed = true;
      while (changed) {
        changed = false;
        trial->walk<WalkOrder::PostOrder>([&](Operation *op) {
          if (op->use_empty() && isa<CastOp, AddOp, SubOp, MulOp, MaxOp, Exp2Op, ZeroOp, arith::ConstantOp>(op)) {
            op->erase(); changed = true;
          }
        });
      }
      if (failed(verify(*trial))) return signalPassFailure();
      f.getBody().takeBody(trial->getBody());
      f->setAttr(Marker, StringAttr::get(f.getContext(), "block-v1"));
      llvm::errs() << "Block lazy softmax base: scaled-state=" << states << ", threshold=" << threshold << '\n';
      return;
    }
  }
};
} // namespace
std::unique_ptr<Pass> createBlockLazySoftmaxBasePass(float threshold) {
  return std::make_unique<BlockLazySoftmaxBasePass>(threshold);
}
} // namespace mlir::weft
