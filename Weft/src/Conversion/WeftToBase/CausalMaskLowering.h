// Conservative range proofs for triangular mask coordinates. Unknown inputs,
// overflow, or unsupported regions keep the original index/FP implementation.
#ifndef DEEPGENGRAPH_CAUSAL_MASK_LOWERING_H
#define DEEPGENGRAPH_CAUSAL_MASK_LOWERING_H

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <cstdint>
#include <optional>

namespace mlir::weft::causal_mask {
struct Range { int64_t lo, hi; };
using Bounds = std::optional<Range>;

inline Bounds combine(Bounds a, Bounds b, char op) {
  if (!a || !b) return {};
  int64_t lo, hi;
  if (op == '+') {
    if (llvm::AddOverflow(a->lo,b->lo,lo) || llvm::AddOverflow(a->hi,b->hi,hi)) return {};
  } else if (op == '-') {
    if (llvm::SubOverflow(a->lo,b->hi,lo) || llvm::SubOverflow(a->hi,b->lo,hi)) return {};
  } else {
    int64_t p[4];
    if (llvm::MulOverflow(a->lo,b->lo,p[0]) || llvm::MulOverflow(a->lo,b->hi,p[1]) ||
        llvm::MulOverflow(a->hi,b->lo,p[2]) || llvm::MulOverflow(a->hi,b->hi,p[3])) return {};
    lo = *std::min_element(p,p+4); hi = *std::max_element(p,p+4);
  }
  return Range{lo,hi};
}

inline Bounds affineRange(AffineExpr e, ArrayRef<Bounds> inputs, unsigned dims) {
  if (auto c = dyn_cast<AffineConstantExpr>(e)) return Range{c.getValue(),c.getValue()};
  if (auto d = dyn_cast<AffineDimExpr>(e)) return inputs[d.getPosition()];
  if (auto s = dyn_cast<AffineSymbolExpr>(e)) return inputs[dims+s.getPosition()];
  auto bin = dyn_cast<AffineBinaryOpExpr>(e);
  if (!bin) return {};
  auto a = affineRange(bin.getLHS(),inputs,dims), b = affineRange(bin.getRHS(),inputs,dims);
  if (!a || !b) return {};
  if (bin.getKind() == AffineExprKind::Add) return combine(a,b,'+');
  if (bin.getKind() == AffineExprKind::Mul) return combine(a,b,'*');
  if (b->lo != b->hi || b->lo <= 0) return {};
  if (bin.getKind() == AffineExprKind::FloorDiv)
    return Range{llvm::divideFloorSigned(a->lo,b->lo),llvm::divideFloorSigned(a->hi,b->lo)};
  if (bin.getKind() == AffineExprKind::Mod) {
    if (llvm::divideFloorSigned(a->lo,b->lo) == llvm::divideFloorSigned(a->hi,b->lo))
      return Range{llvm::mod(a->lo,b->lo),llvm::mod(a->hi,b->lo)};
    return Range{0,b->lo-1};
  }
  return {};
}

inline Bounds indexRange(Value v, unsigned depth = 0);
inline Bounds mapRange(AffineMap map, ValueRange operands, bool upper, unsigned depth) {
  SmallVector<Bounds> inputs;
  for (Value v : operands) inputs.push_back(indexRange(v,depth+1));
  Bounds result;
  for (AffineExpr e : map.getResults()) {
    auto r = affineRange(e,inputs,map.getNumDims());
    // Layout maps often spell modulo as x - (x floordiv c) * c.
    // Enumerate small one-dimensional domains to retain that correlation;
    // every point is evaluated with overflow checks, never by sampling.
    int64_t width;
    if (inputs.size()==1 && inputs[0] &&
        !llvm::SubOverflow(inputs[0]->hi,inputs[0]->lo,width) && width>=0 && width<256) {
      Bounds exact;
      for (int64_t offset=0; offset<=width; ++offset) {
        int64_t point=inputs[0]->lo+offset;
        Bounds singleton=Range{point,point};
        auto value=affineRange(e,ArrayRef<Bounds>(singleton),map.getNumDims());
        if (!value) { exact.reset(); break; }
        if (!exact) exact=value;
        else exact=Range{std::min(exact->lo,value->lo),std::max(exact->hi,value->hi)};
      }
      if (exact) r=exact;
    }
    if (!r) return {};
    if (!result) result = r;
    else if (upper) result = Range{std::min(result->lo,r->lo),std::min(result->hi,r->hi)};
    else result = Range{std::max(result->lo,r->lo),std::max(result->hi,r->hi)};
  }
  return result;
}

inline Bounds indexRange(Value v, unsigned depth) {
  if (depth > 48 || !v.getType().isIndex()) return {};
  APInt constant;
  if (matchPattern(v,m_ConstantInt(&constant))) return Range{constant.getSExtValue(),constant.getSExtValue()};
  if (auto id = v.getDefiningOp<gpu::BlockIdOp>()) {
    if (auto range = id->getAttrOfType<IntegerAttr>("range"); range && range.getInt()>0)
      return Range{0,range.getInt()-1};
  }
  if (auto id = v.getDefiningOp<gpu::ThreadIdOp>()) {
    if (auto range = id->getAttrOfType<IntegerAttr>("range"); range && range.getInt()>0)
      return Range{0,range.getInt()-1};
    if (id.getDimension() == gpu::Dimension::x)
      if (auto f = id->getParentOfType<func::FuncOp>())
        if (auto n = f->getAttrOfType<IntegerAttr>("thread_num"); n && n.getInt()>0)
          return Range{0,n.getInt()-1};
  }
  if (auto loop = affine::getForInductionVarOwner(v)) {
    auto lo = mapRange(loop.getLowerBoundMap(),loop.getLowerBoundOperands(),false,depth);
    auto hi = mapRange(loop.getUpperBoundMap(),loop.getUpperBoundOperands(),true,depth);
    if (lo && hi && hi->hi > lo->lo) return Range{lo->lo,hi->hi-1};
    return {};
  }
  if (auto arg = dyn_cast<BlockArgument>(v))
    if (auto loop = dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
        loop && v == loop.getInductionVar()) {
      auto lo = indexRange(loop.getLowerBound(),depth+1), hi = indexRange(loop.getUpperBound(),depth+1);
      auto step = indexRange(loop.getStep(),depth+1);
      int64_t next;
      if (lo && hi && step && step->lo>0 && hi->hi>lo->lo &&
          !llvm::AddOverflow(hi->hi-1,step->hi,next)) return Range{lo->lo,hi->hi-1};
      return {};
    }
  if (auto apply = v.getDefiningOp<affine::AffineApplyOp>())
    return mapRange(apply.getAffineMap(),apply.getMapOperands(),false,depth);
  auto *op = v.getDefiningOp();
  if (!op || op->getNumOperands()!=2) return {};
  auto a=indexRange(op->getOperand(0),depth+1), b=indexRange(op->getOperand(1),depth+1);
  if (isa<arith::AddIOp>(op)) return combine(a,b,'+');
  if (isa<arith::SubIOp>(op)) return combine(a,b,'-');
  if (isa<arith::MulIOp>(op)) return combine(a,b,'*');
  if (!a || !b || a->lo<0 || b->lo<=0) return {};
  if (isa<arith::DivUIOp,arith::DivSIOp>(op)) return Range{a->lo/b->hi,a->hi/b->lo};
  if (isa<arith::RemUIOp,arith::RemSIOp>(op)) return Range{0,b->hi-1};
  return {};
}

struct Triangle {
  int64_t diagonal;
  Value masked, clear, predicate, keyLimit;
  // Signed, inclusive bottom-right boundary: key > row + runtimeOffset.
  // Keep this distinct from the legacy unsigned row + diagonal <= key.
  Value runtimeOffset;
  Value paddedPredicate;
};

// Only prove alignment from the actual index expression. In particular, a
// dynamic loop IV is aligned only if its lower bound and step both are.
inline bool alignedOrigin(Value value, int64_t alignment, unsigned depth = 0) {
  if (depth > 32 || !value.getType().isIndex()) return false;
  APInt c;
  if (matchPattern(value, m_ConstantInt(&c)))
    return c.srem(APInt(c.getBitWidth(), alignment)).isZero();
  auto mapAligned = [&](AffineMap map, ValueRange operands) {
    return llvm::all_of(map.getResults(), [&](AffineExpr expr) {
      if (expr.isMultipleOf(alignment)) return true;
      if (auto d = dyn_cast<AffineDimExpr>(expr))
        return alignedOrigin(operands[d.getPosition()], alignment, depth + 1);
      if (auto s = dyn_cast<AffineSymbolExpr>(expr))
        return alignedOrigin(operands[map.getNumDims() + s.getPosition()], alignment, depth + 1);
      return false;
    });
  };
  if (auto loop = affine::getForInductionVarOwner(value))
    return loop.getStepAsInt() % alignment == 0 &&
           mapAligned(loop.getLowerBoundMap(), loop.getLowerBoundOperands());
  if (auto apply = value.getDefiningOp<affine::AffineApplyOp>())
    return mapAligned(apply.getAffineMap(), apply.getMapOperands());
  if (auto mul = value.getDefiningOp<arith::MulIOp>()) {
    for (Value operand : mul->getOperands())
      if (matchPattern(operand, m_ConstantInt(&c)) &&
          c.srem(APInt(c.getBitWidth(), alignment)).isZero()) return true;
  }
  if (auto *op = value.getDefiningOp(); op && isa<arith::AddIOp, arith::SubIOp>(op))
    return alignedOrigin(op->getOperand(0), alignment, depth + 1) &&
           alignedOrigin(op->getOperand(1), alignment, depth + 1);
  return false;
}
// Prove the entire logical tile takes the clear arm. This needs only block
// coordinates, not thread ownership or unrolled register indices. Unsigned
// wraparound must fall back to the original elementwise predicate.
inline Value buildClearTileCondition(OpBuilder &b, Location loc,
                                     MemRefType tile, ValueRange starts,
                                     int64_t diagonal) {
  if (tile.getRank() != 2 || !tile.hasStaticShape() || starts.size() != 2 ||
      tile.getDimSize(0) <= 0 || tile.getDimSize(1) <= 0 || diagonal < 0)
    return {};
  auto plus = [&](Value start, int64_t delta) -> Value {
    Value offset = b.create<arith::ConstantIndexOp>(loc, delta);
    return b.create<arith::AddIOp>(loc, start, offset);
  };
  auto uge = [&](Value a, Value c) -> Value {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge, a, c);
  };
  Value row = starts[0], col = starts[1];
  Value rowEnd = plus(row, tile.getDimSize(0) - 1);
  Value colEnd = plus(col, tile.getDimSize(1) - 1);
  Value first = plus(row, diagonal), last = plus(rowEnd, diagonal);
  Value safeRow = b.create<arith::AndIOp>(loc, uge(rowEnd, row), uge(last, rowEnd));
  Value safe = b.create<arith::AndIOp>(loc, safeRow, uge(colEnd, col));
  Value past = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt, first, colEnd);
  return b.create<arith::AndIOp>(loc, safe, past);
}

inline Value buildClearTileCondition(OpBuilder &b, Location loc,
                                     MemRefType tile, ValueRange starts,
                                     const Triangle &triangle) {
  if (!triangle.runtimeOffset)
    return buildClearTileCondition(b, loc, tile, starts, triangle.diagonal);
  if (tile.getRank() != 2 || !tile.hasStaticShape() || starts.size() != 2 ||
      tile.getDimSize(0) <= 0 || tile.getDimSize(1) <= 0) return {};
  auto plus = [&](Value base, int64_t delta) -> Value {
    return b.create<arith::AddIOp>(loc, base,
        b.create<arith::ConstantIndexOp>(loc, delta));
  };
  auto ge = [&](Value a, Value c) -> Value {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, a, c);
  };
  Value first = b.create<arith::AddIOp>(loc, starts[0], triangle.runtimeOffset);
  Value last = plus(first, tile.getDimSize(0) - 1);
  Value colEnd = plus(starts[1], tile.getDimSize(1) - 1);
  // Both signed intervals must be monotone. In particular, never infer a
  // clear tile from endpoints that crossed INT64_MAX. Modular addition keeps
  // (row + local) + offset identical to (row + offset) + local.
  Value safe = b.create<arith::AndIOp>(loc, ge(last, first), ge(colEnd, starts[1]));
  return b.create<arith::AndIOp>(loc, safe, ge(first, colEnd));
}

inline std::optional<Triangle> match(Block *body, bool allowPadding = false) {
  if (body->getNumArguments()!=2 || body->getTerminator()->getNumOperands()!=1) return {};
  Value yielded = body->getTerminator()->getOperand(0);
  Value condition, masked, clear;
  auto select = yielded.getDefiningOp<arith::SelectOp>();
  auto branch = yielded.getDefiningOp<scf::IfOp>();
  if (select) {
    condition = select.getCondition();
    masked = select.getTrueValue(); clear = select.getFalseValue();
  } else if (branch && branch.getNumResults() == 1 && !branch.getElseRegion().empty()) {
    // Frontend masks also spell this scalar choice as scf.if. Recognize it
    // locally; do not run global CSE/canonicalization before layout planning.
    for (Region *region : {&branch.getThenRegion(), &branch.getElseRegion()})
      if (!llvm::all_of(region->front().without_terminator(), [](Operation &op) {
            return isa<arith::ConstantOp>(op);
          })) return {};
    condition = branch.getCondition();
    masked = branch.thenYield().getOperand(0); clear = branch.elseYield().getOperand(0);
  } else return {};
  // No side effects or nontrivial control flow may be dropped by specialization.
  if (!llvm::all_of(body->without_terminator(),[&](Operation &op) {
        return isa<arith::ConstantOp,arith::AddIOp,arith::CmpIOp,arith::SelectOp>(op) ||
               (allowPadding && isa<arith::OrIOp>(op)) ||
               (branch && &op == branch.getOperation());
      })) return {};
  Value keyLimit, paddedPredicate;
  if (allowPadding) {
    if (auto either = condition.getDefiningOp<arith::OrIOp>()) {
      auto padding = either.getRhs().getDefiningOp<arith::CmpIOp>();
      if (!padding || padding.getPredicate() != arith::CmpIPredicate::uge ||
          padding.getLhs() != body->getArgument(1) ||
          padding.getRhs().getParentBlock() == body) return {};
      keyLimit = padding.getRhs();
      paddedPredicate = condition;
      condition = either.getLhs();
    }
  }
  auto cmp=condition.getDefiningOp<arith::CmpIOp>();
  if (cmp && cmp.getPredicate() == arith::CmpIPredicate::sgt &&
      cmp.getLhs() == body->getArgument(1)) {
    auto shifted = cmp.getRhs().getDefiningOp<arith::AddIOp>();
    if (shifted && shifted.getLhs() == body->getArgument(0) &&
        shifted.getRhs().getParentBlock() != body)
      return Triangle{0, masked, clear, condition, keyLimit, shifted.getRhs(), paddedPredicate};
  }
  auto add=cmp ? cmp.getLhs().getDefiningOp<arith::AddIOp>() : arith::AddIOp{};
  APInt diagonal;
  if (!cmp || cmp.getPredicate()!=arith::CmpIPredicate::ule || !add ||
      add.getLhs()!=body->getArgument(0) || cmp.getRhs()!=body->getArgument(1) ||
      !matchPattern(add.getRhs(),m_ConstantInt(&diagonal)) || diagonal.isNegative()) return {};
  return Triangle{diagonal.getSExtValue(),masked,clear,condition,keyLimit,{},paddedPredicate};
}

inline bool isNegativeInfinityAndZero(const Triangle &t) {
  auto masked=t.masked.getDefiningOp<arith::ConstantOp>();
  auto clear=t.clear.getDefiningOp<arith::ConstantOp>();
  auto m=masked ? dyn_cast<FloatAttr>(masked.getValue()) : FloatAttr{};
  auto c=clear ? dyn_cast<FloatAttr>(clear.getValue()) : FloatAttr{};
  return m && c && m.getValue().isInfinity() && m.getValue().isNegative() &&
         c.getValue().isZero() && !c.getValue().isNegative();
}
} // namespace mlir::weft::causal_mask
#endif
