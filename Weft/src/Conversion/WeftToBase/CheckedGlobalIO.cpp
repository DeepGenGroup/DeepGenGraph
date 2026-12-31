#include "CheckedGlobalIO.h"
#include "Analysis/LivelinessAnalyze.h"
#include "CausalMaskLowering.h"
#include "Conversion/WeftToBase/Passes.h"
#include "Conversion/MaskAddBypass.h"
#include "Analysis/ScheduleAttrs.h"
#include "Pipeline/LoopBufferPlan.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Dominance.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/ADT/DenseSet.h"
#include <algorithm>
#include <optional>
#include <numeric>

namespace mlir::weft {
namespace {
// Inclusive index intervals. Reject overflow and unsupported expressions instead
// of speculating about a predicate that guards a memory access.
struct IndexInterval { int64_t low, high; };
using Interval = std::optional<IndexInterval>;

Interval combineIntervals(Interval a, Interval b, bool multiply = false) {
  if (!a || !b) return std::nullopt;
  int64_t low, high;
  if (!multiply) {
    if (llvm::AddOverflow(a->low, b->low, low) ||
        llvm::AddOverflow(a->high, b->high, high)) return std::nullopt;
  } else {
    int64_t products[4];
    if (llvm::MulOverflow(a->low, b->low, products[0]) ||
        llvm::MulOverflow(a->low, b->high, products[1]) ||
        llvm::MulOverflow(a->high, b->low, products[2]) ||
        llvm::MulOverflow(a->high, b->high, products[3])) return std::nullopt;
    low = *std::min_element(products, products + 4);
    high = *std::max_element(products, products + 4);
  }
  return IndexInterval{low, high};
}

Interval divideInterval(Interval a, Interval b, bool remainder) {
  if (!a || !b || a->low < 0 || b->low <= 0 || b->low != b->high)
    return std::nullopt;
  int64_t divisor = b->low;
  if (!remainder) return IndexInterval{a->low / divisor, a->high / divisor};
  if (a->low / divisor == a->high / divisor)
    return IndexInterval{a->low % divisor, a->high % divisor};
  return IndexInterval{0, divisor - 1};
}

static bool isPositiveBufferDim(Value v) {
  auto arg = dyn_cast<BlockArgument>(v);
  if (!arg || !v.getType().isIndex()) return false;
  auto f = dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
  if (!f) return false;
  if (auto dims = f->getAttrOfType<DictionaryAttr>("weftgraph.dim_args")) {
    for (NamedAttribute entry : dims)
      if (auto idx = dyn_cast<IntegerAttr>(entry.getValue());
          idx && idx.getInt() == arg.getArgNumber())
        return true;
  }
  if (auto seqs = f->getAttrOfType<DenseI64ArrayAttr>("weft.seq_len_args")) {
    for (int64_t idx : seqs.asArrayRef())
      if (idx == arg.getArgNumber()) return true;
  }
  return false;
}

class CopyBounds {
  DenseMap<Value, Interval> cache;
public:
  void bind(Value v, Interval interval) { cache[v] = interval; }
  Interval expression(AffineExpr expr, ValueRange operands, unsigned dims,
                      unsigned depth = 0) {
    if (depth > 64) return std::nullopt;
    if (auto c = dyn_cast<AffineConstantExpr>(expr))
      return IndexInterval{c.getValue(), c.getValue()};
    if (auto d = dyn_cast<AffineDimExpr>(expr))
      return value(operands[d.getPosition()], depth + 1);
    if (auto s = dyn_cast<AffineSymbolExpr>(expr))
      return value(operands[dims + s.getPosition()], depth + 1);
    auto binary = dyn_cast<AffineBinaryOpExpr>(expr);
    if (!binary) return std::nullopt;
    auto a = expression(binary.getLHS(), operands, dims, depth + 1);
    auto b = expression(binary.getRHS(), operands, dims, depth + 1);
    switch (expr.getKind()) {
    case AffineExprKind::Add: return combineIntervals(a, b);
    case AffineExprKind::Mul: return combineIntervals(a, b, true);
    case AffineExprKind::FloorDiv: return divideInterval(a, b, false);
    case AffineExprKind::Mod: return divideInterval(a, b, true);
    default: return std::nullopt;
    }
  }

  Interval value(Value v, unsigned depth = 0) {
    if (depth > 64 || !v.getType().isIndex()) return std::nullopt;
    auto it = cache.find(v);
    if (it != cache.end()) return it->second;
    Interval result;
    if (auto c = v.getDefiningOp<arith::ConstantIndexOp>())
      result = IndexInterval{c.value(), c.value()};
    else if (auto id = v.getDefiningOp<gpu::BlockIdOp>()) {
      if (auto range = id->getAttrOfType<IntegerAttr>("range");
          range && range.getInt() > 0)
        result = IndexInterval{0, range.getInt() - 1};
      else
        // GPU block IDs are unsigned 32-bit hardware coordinates, even when
        // the actual dispatch extent is only known at launch time.
        result = IndexInterval{0, UINT32_MAX};
    } else if (auto loop = affine::getForInductionVarOwner(v)) {
      // Affine lower/upper bounds select the max/min of their map results.
      // Bound their operands too: causal attention uses a block-dependent end.
      auto bound = [&](AffineMap map, ValueRange operands, bool lower) -> Interval {
        Interval combined;
        for (AffineExpr expr : map.getResults()) {
          auto next = expression(expr, operands, map.getNumDims(), depth + 1);
          if (!next) {
            if (lower) return std::nullopt;
            next = IndexInterval{INT64_MIN, INT64_MAX};
          }
          if (!combined) combined = next;
          else if (lower)
            combined = IndexInterval{std::max(combined->low, next->low),
                                     std::max(combined->high, next->high)};
          else
            combined = IndexInterval{std::min(combined->low, next->low),
                                     std::min(combined->high, next->high)};
        }
        return combined;
      };
      auto low = bound(loop.getLowerBoundMap(), loop.getLowerBoundOperands(), true);
      auto end = bound(loop.getUpperBoundMap(), loop.getUpperBoundOperands(), false);
      int64_t span, step = loop.getStepAsInt();
      if (low && end && end->high > low->low && step > 0 &&
          !llvm::SubOverflow(end->high, low->low, span)) {
        int64_t last = end->high - 1;
        // Only a fixed lower bound gives every invocation the same IV residue.
        // Rounding from low->low for a varying lower bound could hide a tail.
        if (low->low == low->high) last -= (span - 1) % step;
        result = IndexInterval{low->low, last};
      }
    } else if (auto minimum = v.getDefiningOp<affine::AffineMinOp>()) {
      for (AffineExpr expr : minimum.getAffineMap().getResults()) {
        auto next = expression(expr, minimum.getMapOperands(),
                               minimum.getAffineMap().getNumDims(), depth + 1);
        if (!next) next = IndexInterval{INT64_MIN, INT64_MAX};
        if (!result) result = next;
        else result = IndexInterval{std::min(result->low, next->low),
                                    std::min(result->high, next->high)};
      }
    } else if (auto maximum = v.getDefiningOp<affine::AffineMaxOp>()) {
      for (AffineExpr expr : maximum.getAffineMap().getResults()) {
        auto next = expression(expr, maximum.getMapOperands(),
                               maximum.getAffineMap().getNumDims(), depth + 1);
        if (!next) next = IndexInterval{INT64_MIN, INT64_MAX};
        if (!result) result = next;
        else result = IndexInterval{std::max(result->low, next->low),
                                    std::max(result->high, next->high)};
      }
    } else if (auto apply = v.getDefiningOp<affine::AffineApplyOp>()) {
      auto map = apply.getAffineMap();
      result = expression(map.getResult(0), apply.getMapOperands(),
                          map.getNumDims(), depth + 1);
    } else if (auto sel = v.getDefiningOp<arith::SelectOp>()) {
      auto t = value(sel.getTrueValue(), depth + 1);
      auto f = value(sel.getFalseValue(), depth + 1);
      if (t && f)
        result = IndexInterval{std::min(t->low, f->low), std::max(t->high, f->high)};
    } else if (auto *op = v.getDefiningOp(); op && op->getNumOperands() == 2) {
      auto a = value(op->getOperand(0), depth + 1);
      auto b = value(op->getOperand(1), depth + 1);
      if (isa<arith::AddIOp>(op)) result = combineIntervals(a, b);
      else if (isa<arith::MulIOp>(op)) result = combineIntervals(a, b, true);
      // DSL head grouping uses signed floor division. With a proven
      // nonnegative dividend and positive constant divisor (checked by
      // divideInterval), signed truncation/floor and unsigned division agree.
      else if (isa<arith::DivUIOp, arith::DivSIOp, arith::FloorDivSIOp>(op))
        result = divideInterval(a, b, false);
      else if (isa<arith::CeilDivSIOp>(op) && b && b->low > 0 && b->low == b->high) {
        int64_t d = b->low;
        if (a && a->low >= 0) {
          int64_t lo = a->low == 0 ? 0 : (a->low - 1) / d + 1;
          int64_t hi = a->high == 0 ? 0 : (a->high - 1) / d + 1;
          result = IndexInterval{lo, hi};
        } else if (isPositiveBufferDim(op->getOperand(0))) {
          result = IndexInterval{1, (INT64_MAX - 1) / d + 1};
        }
      } else if (isa<arith::RemUIOp>(op)) {
        result = divideInterval(a, b, true);
        if (!result && b && b->low > 0 && b->low == b->high)
          result = IndexInterval{0, b->low - 1};
      } else if (isa<arith::MaxSIOp>(op) && a && b)
        result = IndexInterval{std::max(a->low, b->low), std::max(a->high, b->high)};
      else if (isa<arith::MinSIOp>(op) && a && b)
        result = IndexInterval{std::min(a->low, b->low), std::min(a->high, b->high)};
      else if (isa<arith::MinUIOp>(op)) {
        bool aNonneg = a && a->low >= 0;
        bool bNonneg = b && b->low >= 0;
        if (aNonneg && bNonneg)
          result = IndexInterval{std::min(a->low, b->low), std::min(a->high, b->high)};
        else if (aNonneg)
          result = IndexInterval{0, a->high};
        else if (bNonneg)
          result = IndexInterval{0, b->high};
      } else if (isa<arith::SubIOp>(op)) {
        if (a && b) {
          int64_t low, high;
          if (!llvm::SubOverflow(a->low, b->high, low) &&
              !llvm::SubOverflow(a->high, b->low, high))
            result = IndexInterval{low, high};
        } else if (isPositiveBufferDim(op->getOperand(0)) &&
                   b && b->low == 1 && b->high == 1) {
          result = IndexInterval{0, INT64_MAX - 1};
        }
      }
    }
    cache.try_emplace(v, result);
    return result;
  }
};

struct Access {
  Operation *op;
  Value buffer, stored;
  SmallVector<Value> indices;
  AffineMap map;
};

Access getAccess(Operation *op) {
  Access a{op, {}, {}, {}, {}};
  if (auto load = dyn_cast<memref::LoadOp>(op)) {
    a.buffer = load.getMemref(); a.indices = load.getIndices();
  } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
    a.buffer = store.getMemref(); a.stored = store.getValueToStore();
    a.indices = store.getIndices();
  } else if (auto load = dyn_cast<affine::AffineLoadOp>(op)) {
    a.buffer = load.getMemRef(); a.indices = load.getMapOperands();
    a.map = load.getAffineMap();
  } else if (auto store = dyn_cast<affine::AffineStoreOp>(op)) {
    a.buffer = store.getMemRef(); a.stored = store.getValueToStore();
    a.indices = store.getMapOperands(); a.map = store.getAffineMap();
  } else if (auto load = dyn_cast<vector::LoadOp>(op)) {
    a.buffer = load.getBase(); a.indices = load.getIndices();
  } else if (auto store = dyn_cast<vector::StoreOp>(op)) {
    a.buffer = store.getBase(); a.stored = store.getValueToStore();
    a.indices = store.getIndices();
  }
  return a;
}

Value inBounds(OpBuilder &b, Location loc, Value buffer,
               ArrayRef<Value> indices, int64_t width = 1) {
  auto type = cast<MemRefType>(buffer.getType());
  Value valid = b.create<arith::ConstantIntOp>(loc, 1, 1);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    int64_t limit = type.getDimSize(dim);
    Value extent;
    if (ShapedType::isDynamic(limit)) {
      extent = b.create<memref::DimOp>(loc, buffer, dim);
      if (dim == type.getRank() - 1 && width > 1) {
        Value tail = b.create<arith::ConstantIndexOp>(loc, width - 1);
        extent = b.create<arith::SubIOp>(loc, extent, tail);
      }
      // An undersized runtime dimension cannot hold the entire packet.
      Value positive = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt,
                                              extent, zero);
      valid = b.create<arith::AndIOp>(loc, valid, positive);
    } else {
      if (dim == type.getRank() - 1) limit -= width - 1;
      if (limit <= 0) return b.create<arith::ConstantIntOp>(loc, 0, 1);
      extent = b.create<arith::ConstantIndexOp>(loc, limit);
    }
    // Unsigned comparison also rejects negative coordinates.
    Value pred = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                       indices[dim], extent);
    valid = b.create<arith::AndIOp>(loc, valid, pred);
  }
  return valid;
}

Value accessInBounds(OpBuilder &b, Location loc, Value buffer,
                     ArrayRef<Value> indices, MaskedIOScopeOp scope,
                     int64_t width = 1) {
  Value valid = inBounds(b, loc, buffer, indices, width);
  if (!scope) return valid;
  auto mask = scope.getMask().getDefiningOp<MemMaskOp>();
  auto shape = cast<RankedTensorType>(mask.getResult().getType()).getShape();
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  for (unsigned axis = 0; axis < 2; ++axis) {
    Value base = axis == 0 ? scope.getRowBase() : scope.getColBase();
    Value origin = axis == 0 ? mask.getRowOrigin() : mask.getColOrigin();
    Value limit = axis == 0 ? mask.getRowLimit() : mask.getColLimit();
    Value local = b.create<arith::SubIOp>(loc, indices[indices.size() - 2 + axis], base);
    int64_t packet = axis == 1 ? width : 1;
    Value extent = b.create<arith::ConstantIndexOp>(loc, std::max<int64_t>(0, shape[axis] - packet + 1));
    Value insideTile = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, local, extent);
    valid = b.create<arith::AndIOp>(loc, valid, insideTile);
    Value coordinate = b.create<arith::AddIOp>(loc, origin, local);
    Value nonnegative = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, coordinate, zero);
    if (packet > 1) {
      Value last = b.create<arith::ConstantIndexOp>(loc, packet - 1);
      coordinate = b.create<arith::AddIOp>(loc, coordinate, last);
    }
    Value belowLimit = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, coordinate, limit);
    valid = b.create<arith::AndIOp>(loc, valid, nonnegative);
    valid = b.create<arith::AndIOp>(loc, valid, belowLimit);
  }
  return valid;
}

// A packet whose coordinates and bounds are aligned to its width is either
// wholly valid or wholly invalid. In particular a partial Q/V row does not
// require a separate guarded load for every element of its D-axis packet.
// Restrict the proof to powers of two so index overflow preserves alignment.
bool alignedIndex(Value value, int64_t width, unsigned depth = 0);
bool alignedExpr(AffineExpr expr, ValueRange operands, unsigned dims,
                 int64_t width, unsigned depth) {
  if (depth > 64) return false;
  if (auto c = dyn_cast<AffineConstantExpr>(expr)) return c.getValue() % width == 0;
  if (auto d = dyn_cast<AffineDimExpr>(expr))
    return alignedIndex(operands[d.getPosition()], width, depth + 1);
  if (auto s = dyn_cast<AffineSymbolExpr>(expr))
    return alignedIndex(operands[dims + s.getPosition()], width, depth + 1);
  auto binary = dyn_cast<AffineBinaryOpExpr>(expr);
  if (!binary) return false;
  auto lhs = binary.getLHS(), rhs = binary.getRHS();
  auto aligned = [&](AffineExpr e, int64_t w) {
    return alignedExpr(e, operands, dims, w, depth + 1);
  };
  switch (expr.getKind()) {
  case AffineExprKind::Add: return aligned(lhs, width) && aligned(rhs, width);
  case AffineExprKind::Mul: return aligned(lhs, width) || aligned(rhs, width);
  case AffineExprKind::FloorDiv: {
    // Unflattened K origins can contain (iv floordiv sequence_length).
    // The loop bounds can prove this term constant even for a dynamic IV.
    CopyBounds bounds;
    auto range = bounds.expression(expr, operands, dims);
    return range && range->low == range->high && range->low % width == 0;
  }
  case AffineExprKind::Mod:
    if (auto c = dyn_cast<AffineConstantExpr>(rhs); c && c.getValue() > 0)
      return c.getValue() % width == 0 && aligned(lhs, width);
    return false;
  default: return false;
  }
}

bool alignedIndex(Value value, int64_t width, unsigned depth) {
  if (depth > 64 || !value.getType().isIndex()) return false;
  if (auto c = value.getDefiningOp<arith::ConstantIndexOp>()) return c.value() % width == 0;
  if (auto loop = affine::getForInductionVarOwner(value)) {
    auto lower = loop.getLowerBoundMap();
    if (loop.getStepAsInt() % width) return false;
    // A lower bound is the maximum of all map results. For example,
    // max(0, -block_id) is always zero even though block_id can be odd.
    CopyBounds bounds;
    std::optional<int64_t> alignedFloor;
    for (AffineExpr expr : lower.getResults())
      if (auto c = dyn_cast<AffineConstantExpr>(expr); c && c.getValue() % width == 0)
        alignedFloor = std::max(alignedFloor.value_or(INT64_MIN), c.getValue());
    return llvm::all_of(lower.getResults(), [&](AffineExpr expr) {
      if (alignedExpr(expr, loop.getLowerBoundOperands(), lower.getNumDims(),
                      width, depth + 1)) return true;
      if (!alignedFloor) return false;
      auto range = bounds.expression(expr, loop.getLowerBoundOperands(), lower.getNumDims());
      return range && range->high <= *alignedFloor;
    });
  }
  if (auto apply = value.getDefiningOp<affine::AffineApplyOp>())
    return alignedExpr(apply.getAffineMap().getResult(0), apply.getMapOperands(),
                       apply.getAffineMap().getNumDims(), width, depth + 1);
  auto *op = value.getDefiningOp();
  if (!op || op->getNumOperands() != 2) return false;
  auto aligned = [&](Value v) { return alignedIndex(v, width, depth + 1); };
  if (isa<arith::AddIOp, arith::SubIOp>(op))
    return aligned(op->getOperand(0)) && aligned(op->getOperand(1));
  if (isa<arith::MulIOp>(op))
    return aligned(op->getOperand(0)) || aligned(op->getOperand(1));
  return false;
}

bool wholePacketValidity(Value buffer, ArrayRef<Value> indices,
                         MaskedIOScopeOp scope, int64_t width) {
  auto type = cast<MemRefType>(buffer.getType());
  if (!llvm::isPowerOf2_64(width) || type.isDynamicDim(type.getRank() - 1) ||
      type.getShape().back() % width ||
      !alignedIndex(indices.back(), width)) return false;
  if (!scope) return true;
  auto mask = scope.getMask().getDefiningOp<MemMaskOp>();
  return cast<RankedTensorType>(mask.getType()).getShape()[1] % width == 0 &&
      alignedIndex(scope.getColBase(), width) &&
      alignedIndex(mask.getColOrigin(), width) &&
      alignedIndex(mask.getColLimit(), width);
}

Value checkedScalar(OpBuilder &b, Location loc, Value buffer,
                    ArrayRef<Value> indices, Value stored, MaskedIOScopeOp scope) {
  auto type = cast<MemRefType>(buffer.getType());
  Value valid = accessInBounds(b, loc, buffer, indices, scope);
  auto guard = b.create<scf::IfOp>(loc,
      stored ? TypeRange{} : TypeRange{type.getElementType()}, valid, !stored);
  {
    OpBuilder::InsertionGuard insertion(b);
    b.setInsertionPointToStart(&guard.getThenRegion().front());
    if (stored) {
      b.create<memref::StoreOp>(loc, stored, buffer, indices);
    } else {
      Value value = b.create<memref::LoadOp>(loc, buffer, indices);
      b.create<scf::YieldOp>(loc, value);
      b.setInsertionPointToStart(&guard.getElseRegion().front());
      Value other = scope ? scope.getOther() : Value{};
      if (!other) other = b.create<arith::ConstantOp>(loc, b.getZeroAttr(type.getElementType()));
      b.create<scf::YieldOp>(loc, other);
    }
  }
  return stored ? Value{} : guard.getResult(0);
}
} // namespace

namespace {
// Keep affine origins symbolic so static proof does not mutate the IR. The
// same footprint supplies a workgroup-uniform runtime test for a tail tile.
struct OriginTerm { AffineExpr expr; SmallVector<Value> operands; unsigned dims; };
struct CopyFootprint {
  Value root;
  MemRefType rootType;
  SmallVector<SmallVector<OriginTerm>> origins;
  SmallVector<int64_t> extents;
};

std::optional<CopyFootprint> copyFootprint(CopyOp copy) {
  auto src = dyn_cast<ShapedType>(copy.getSrc().getType());
  auto dst = dyn_cast<ShapedType>(copy.getDst().getType());
  auto srcMem = dyn_cast<MemRefType>(src);
  bool read = srcMem && srcMem.getMemorySpaceAsInt() == 1;
  Value buffer = read ? copy.getSrc() : copy.getDst();
  auto global = dyn_cast<MemRefType>(buffer.getType());
  auto tile = read ? dst : src;
  if (!src || !dst || !global || global.getMemorySpaceAsInt() != 1 ||
      !tile.hasStaticShape() || tile.getRank() != 2)
    return std::nullopt;
  CopyFootprint footprint;
  footprint.extents.assign(tile.getShape().begin(), tile.getShape().end());
  footprint.origins.resize(2);
  auto map = copy.getOffsetMap();
  bool same = src.getShape() == dst.getShape();
  bool sourceSlice = !same && (src.getRank() != dst.getRank()
      ? map.getNumResults() == src.getRank()
      : (src.hasStaticShape() && dst.hasStaticShape()
          ? src.getNumElements() > dst.getNumElements() : read));
  bool sentinel = map.getNumInputs() == 0 && map.getNumResults() == 1 &&
      map.getResult(0) == getAffineConstantExpr(dst.getRank(), copy.getContext());
  bool zero = llvm::all_of(map.getResults(), [](AffineExpr e) {
    auto c = dyn_cast<AffineConstantExpr>(e); return c && c.getValue() == 0;
  });
  auto compose = [&](AffineMap offsets, ValueRange operands) {
    if (offsets.getNumResults() < footprint.origins.size()) return false;
    unsigned leading = offsets.getNumResults() - footprint.origins.size();
    footprint.origins.insert(footprint.origins.begin(), leading, {});
    footprint.extents.insert(footprint.extents.begin(), leading, 1);
    for (unsigned i = 0; i < offsets.getNumResults(); ++i)
      footprint.origins[i].push_back({offsets.getResult(i),
          SmallVector<Value>(operands), offsets.getNumDims()});
    return true;
  };
  if (!same || (!sentinel && !zero)) {
    if (sourceSlice != read || map.getNumResults() != global.getRank() ||
        !compose(map, copy.getMapOperands())) return std::nullopt;
  }
  while (auto view = buffer.getDefiningOp<BufferViewOp>()) {
    if (!compose(view.getIndexMap(), view.getIndices())) return std::nullopt;
    buffer = view.getSource();
  }
  auto root = dyn_cast<BlockArgument>(buffer);
  footprint.root = buffer;
  footprint.rootType = dyn_cast<MemRefType>(buffer.getType());
  if (!root || !isa<func::FuncOp>(root.getOwner()->getParentOp()) ||
      !footprint.rootType ||
      footprint.rootType.getRank() != int64_t(footprint.origins.size())) return std::nullopt;
  return footprint;
}

Interval originBounds(ArrayRef<OriginTerm> terms, CopyBounds &bounds) {
  Interval result = IndexInterval{0, 0};
  for (const auto &term : terms)
    result = combineIntervals(result, bounds.expression(term.expr, term.operands, term.dims));
  return result;
}

bool coversTile(Interval origin, Interval limit, int64_t extent) {
  int64_t last;
  return origin && limit && origin->low >= 0 && extent > 0 &&
      !llvm::AddOverflow(origin->high, extent - 1, last) && last < limit->low;
}

bool coveredByGrid(Value origin, Value length, int64_t extent);

bool isNonnegativeIndex(Value v, unsigned depth = 0) {
  if (!v || !v.getType().isIndex() || depth > 16) return false;
  CopyBounds bounds;
  if (auto range = bounds.value(v); range && range->low >= 0) return true;
  if (isPositiveBufferDim(v)) return true;
  if (v.getDefiningOp<gpu::BlockIdOp>() || v.getDefiningOp<gpu::ThreadIdOp>())
    return true;
  if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
    APInt one;
    if (matchPattern(sub.getRhs(), m_ConstantInt(&one)) && one == 1) {
      Value lhs = sub.getLhs();
      if (isPositiveBufferDim(lhs)) return true;
      if (auto add = lhs.getDefiningOp<arith::AddIOp>())
        return isPositiveBufferDim(add.getLhs()) && isPositiveBufferDim(add.getRhs());
    }
    return false;
  }
  if (auto div = v.getDefiningOp<arith::DivUIOp>()) {
    APInt c;
    bool posDivisor = isPositiveBufferDim(div.getRhs()) ||
                      (matchPattern(div.getRhs(), m_ConstantInt(&c)) && c.isStrictlyPositive());
    return posDivisor && isNonnegativeIndex(div.getLhs(), depth + 1);
  }
  if (auto mul = v.getDefiningOp<arith::MulIOp>()) {
    // For 0 <= chunk < chunks and size = floor(num / chunks) with num >= 0,
    // 0 <= chunk * size < num, so the product cannot wrap signed indices.
    auto checkChunkScale = [&](Value chunk, Value scale) -> bool {
      auto div = scale.getDefiningOp<arith::DivUIOp>();
      if (!div) return false;
      return coveredByGrid(chunk, div.getRhs(), 1) &&
             isNonnegativeIndex(scale, depth + 1);
    };
    return checkChunkScale(mul.getLhs(), mul.getRhs()) ||
           checkChunkScale(mul.getRhs(), mul.getLhs());
  }
  if (auto sel = v.getDefiningOp<arith::SelectOp>())
    return isNonnegativeIndex(sel.getTrueValue(), depth + 1) &&
           isNonnegativeIndex(sel.getFalseValue(), depth + 1);
  if (auto minOp = v.getDefiningOp<arith::MinSIOp>())
    return isNonnegativeIndex(minOp.getLhs(), depth + 1) &&
           isNonnegativeIndex(minOp.getRhs(), depth + 1);
  if (auto minOp = v.getDefiningOp<arith::MinUIOp>())
    return isNonnegativeIndex(minOp.getLhs(), depth + 1) ||
           isNonnegativeIndex(minOp.getRhs(), depth + 1);
  if (auto maxOp = v.getDefiningOp<arith::MaxSIOp>())
    return isNonnegativeIndex(maxOp.getLhs(), depth + 1) ||
           isNonnegativeIndex(maxOp.getRhs(), depth + 1);
  return false;
}

bool valueBoundedAboveBy(Value v, Value limit, unsigned depth = 0) {
  if (!v || !limit || depth > 16) return false;
  if (v == limit) return true;
  if (auto minOp = v.getDefiningOp<arith::MinSIOp>())
    return valueBoundedAboveBy(minOp.getLhs(), limit, depth + 1) ||
           valueBoundedAboveBy(minOp.getRhs(), limit, depth + 1);
  if (auto minOp = v.getDefiningOp<arith::MinUIOp>())
    return valueBoundedAboveBy(minOp.getLhs(), limit, depth + 1) ||
           valueBoundedAboveBy(minOp.getRhs(), limit, depth + 1);
  if (auto minOp = v.getDefiningOp<affine::AffineMinOp>()) {
    auto map = minOp.getAffineMap();
    auto operands = minOp.getMapOperands();
    for (AffineExpr expr : map.getResults()) {
      if (auto d = dyn_cast<AffineDimExpr>(expr)) {
        if (valueBoundedAboveBy(operands[d.getPosition()], limit, depth + 1))
          return true;
      } else if (auto s = dyn_cast<AffineSymbolExpr>(expr)) {
        if (valueBoundedAboveBy(operands[map.getNumDims() + s.getPosition()],
                                limit, depth + 1))
          return true;
      }
    }
  }
  return false;
}

// Every possible lower-bound result must have the loop's zero residue, and
// at least one result must be proven nonnegative (either a nonnegative
// constant or an interval-bounded expression such as block_id * SPLIT).
// This admits aligned sliding windows and split-KV loops without assuming a
// runtime length fits in i32 or accepting an arbitrary negative/unaligned start.
bool nonnegativeAlignedLower(affine::AffineForOp loop) {
  int64_t step = loop.getStepAsInt();
  if (step <= 0) return false;
  auto lowerMap = loop.getLowerBoundMap();
  auto lowerOperands = loop.getLowerBoundOperands();
  CopyBounds bounds;
  bool nonnegative = false;
  for (AffineExpr expr : lowerMap.getResults()) {
    if (!expr.isMultipleOf(step)) return false;
    if (auto c = dyn_cast<AffineConstantExpr>(expr)) {
      nonnegative |= c.getValue() >= 0;
    } else if (auto range = bounds.expression(expr, lowerOperands,
                                              lowerMap.getNumDims());
               range && range->low >= 0) {
      nonnegative = true;
    } else if (auto d = dyn_cast<AffineDimExpr>(expr);
               d && isNonnegativeIndex(lowerOperands[d.getPosition()])) {
      nonnegative = true;
    } else if (auto s = dyn_cast<AffineSymbolExpr>(expr);
               s && isNonnegativeIndex(
                        lowerOperands[lowerMap.getNumDims() + s.getPosition()])) {
      nonnegative = true;
    }
  }
  return nonnegative;
}

// Relational proof for the runtime peeled main loop. Absolute intervals lose
// the correlation iv + step <= floor(min(..., limit, ...)/step)*step <= limit.
// Recognize the actual bound expression, not just a pass marker. Unknown
// lower bounds, nonmatching residues and optional tail loops remain checked.
bool completeLoopTile(Value origin, Value limit, int64_t extent) {
  auto loop = affine::getForInductionVarOwner(origin);
  if (!loop || !nonnegativeAlignedLower(loop) ||
      extent <= 0 || extent > loop.getStepAsInt() ||
      loop.getUpperBoundMap().getNumResults() != 1 ||
      loop.getUpperBoundOperands().size() != 1) return false;
  auto upper = loop.getUpperBoundMap();
  if (upper.getResult(0) != (upper.getNumDims() ? getAffineDimExpr(0, loop.getContext())
                                               : getAffineSymbolExpr(0, loop.getContext()))) return false;
  // An unpeeled loop with the same bound is also complete when both
  // bounds are multiples of the step, e.g. for d in [0, D) step BD.
  if (loop.getUpperBoundOperands()[0] == limit &&
      llvm::isPowerOf2_64(loop.getStepAsInt()) && alignedIndex(limit, loop.getStepAsInt()))
    return true;
  auto rounded = loop.getUpperBoundOperands()[0].getDefiningOp<affine::AffineApplyOp>();
  if (!rounded || rounded.getMapOperands().size() != 1) return false;
  auto map = rounded.getAffineMap();
  auto x = map.getNumDims() ? getAffineDimExpr(0, loop.getContext())
                            : getAffineSymbolExpr(0, loop.getContext());
  int64_t step = loop.getStepAsInt();
  if (map.getResult(0) != x.floorDiv(step) * step) return false;
  Value end = rounded.getMapOperands()[0];
  if (auto nonnegative = end.getDefiningOp<arith::MaxSIOp>()) {
    APInt zero;
    bool zeroClamp = matchPattern(nonnegative.getRhs(), m_ConstantInt(&zero)) && zero.isZero();
    auto low = nonnegative.getRhs().getDefiningOp<affine::AffineMaxOp>();
    bool lowerClamp = low && low.getAffineMap() == loop.getLowerBoundMap() &&
        llvm::equal(low.getMapOperands(), loop.getLowerBoundOperands());
    // max(end, lower) can exceed the physical limit only when the main loop
    // is empty. In any executing iteration it therefore preserves end<=limit.
    if (!zeroClamp && !lowerClamp) return false;
    end = nonnegative.getLhs();
  }
  auto minimum = end.getDefiningOp<affine::AffineMinOp>();
  if (!minimum) return false;
  for (auto expr : minimum.getAffineMap().getResults()) {
    if (auto s = dyn_cast<AffineSymbolExpr>(expr)) {
      if (minimum.getMapOperands()[minimum.getAffineMap().getNumDims() + s.getPosition()] == limit)
        return true;
    } else if (auto d = dyn_cast<AffineDimExpr>(expr)) {
      if (minimum.getMapOperands()[d.getPosition()] == limit) return true;
    }
  }
  return false;
}

// The peeled interval [floor(max(limit, 0)/step)*step, max(limit, 0))
// contains at most one, necessarily incomplete tile. Prove the relation from
// SSA bounds rather than trusting a peeled-tail marker. A causal min with a
// different limiting dimension is insufficient: KV may still have a full
// physical tile even when the causal loop ends partway through it.
bool incompleteLoopTile(Value origin, Value limit, int64_t extent) {
  auto loop = affine::getForInductionVarOwner(origin);
  if (!loop || extent <= 0 || extent != loop.getStepAsInt()) return false;
  auto identityOperand = [](AffineMap map, ValueRange operands) -> Value {
    if (map.getNumResults() != 1 || operands.size() != 1) return {};
    auto x = map.getNumDims() ? getAffineDimExpr(0, map.getContext())
                              : getAffineSymbolExpr(0, map.getContext());
    return map.getResult(0) == x ? operands.front() : Value{};
  };
  Value low = identityOperand(loop.getLowerBoundMap(), loop.getLowerBoundOperands());
  Value end = identityOperand(loop.getUpperBoundMap(), loop.getUpperBoundOperands());
  if (!low || !end) return false;
  auto rounded = low.getDefiningOp<affine::AffineApplyOp>();
  if (!rounded || rounded.getMapOperands().size() != 1 ||
      rounded.getMapOperands().front() != end ||
      rounded.getAffineMap().getNumResults() != 1) return false;
  auto map = rounded.getAffineMap();
  auto x = map.getNumDims() ? getAffineDimExpr(0, map.getContext())
                            : getAffineSymbolExpr(0, map.getContext());
  if (map.getResult(0) != x.floorDiv(extent) * extent) return false;
  auto clamped = end.getDefiningOp<arith::MaxSIOp>();
  APInt zero;
  if (!clamped || !matchPattern(clamped.getRhs(), m_ConstantInt(&zero)) ||
      !zero.isZero()) return false;
  Value length = clamped.getLhs();
  if (auto minimum = length.getDefiningOp<affine::AffineMinOp>())
    length = identityOperand(minimum.getAffineMap(), minimum.getMapOperands());
  return length == limit;
}

bool cannotFillCopyTile(CopyOp copy) {
  auto mask = copy.getMask().getDefiningOp<MemMaskOp>();
  if (!mask) return false;
  auto shape = cast<RankedTensorType>(mask.getType()).getShape();
  return incompleteLoopTile(mask.getRowOrigin(), mask.getRowLimit(), shape[0]) ||
         incompleteLoopTile(mask.getColOrigin(), mask.getColLimit(), shape[1]);
}

Value singleOrigin(ArrayRef<OriginTerm> terms) {
  if (terms.empty()) return {};
  SmallVector<Value> operands;
  auto *ctx = terms.front().expr.getContext();
  AffineExpr sum = getAffineConstantExpr(0, ctx);
  for (const auto &term : terms) {
    SmallVector<AffineExpr> replacements;
    for (unsigned i = 0; i < term.operands.size(); ++i)
      replacements.push_back(getAffineSymbolExpr(operands.size() + i, ctx));
    sum = sum + term.expr.replaceDimsAndSymbols(
        ArrayRef(replacements).take_front(term.dims), ArrayRef(replacements).drop_front(term.dims));
    operands.append(term.operands);
  }
  auto map = AffineMap::get(0, operands.size(), sum);
  affine::fullyComposeAffineMapAndOperands(&map, &operands);
  affine::canonicalizeMapAndOperands(&map, &operands);
  if (operands.size() != 1 ||
      map.getResult(0) != (map.getNumDims() ? getAffineDimExpr(0, ctx) : getAffineSymbolExpr(0, ctx)))
    return {};
  return operands[0];
}

// A single batch selected by block_id.z is in bounds if grid.z and the
// allocation dimension bind to the same scalar. Require an exact symbol,
// never a rounded grid expression or an offset block coordinate.
bool coveredByGrid(Value origin, Value length, int64_t extent) {
  auto id = origin ? origin.getDefiningOp<gpu::BlockIdOp>() : gpu::BlockIdOp{};
  if (!id || !length || extent != 1) return false;
  auto f = id->getParentOfType<func::FuncOp>();
  auto grid = f->getAttrOfType<ArrayAttr>("weftgraph.grid");
  auto dims = f->getAttrOfType<DictionaryAttr>("weftgraph.dim_args");
  unsigned axis = unsigned(id.getDimension());
  if (!grid || axis >= grid.size() || !dims) return false;
  auto symbol = dyn_cast<StringAttr>(grid[axis]);
  auto arg = symbol ? dims.getAs<IntegerAttr>(symbol.getValue()) : IntegerAttr{};
  return arg && arg.getInt() >= 0 && arg.getInt() < f.getNumArguments() &&
      f.getArgument(arg.getInt()) == length;
}

Value boundSequenceLength(const CopyFootprint &footprint, unsigned axis) {
  auto arg = dyn_cast<BlockArgument>(footprint.root);
  auto f = arg ? dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp()) : func::FuncOp{};
  // Generic kernel ABI: use the declared dimension binding, never an argument
  // position or an assumption that a mask limit equals the allocation size.
  auto signature = f ? f->getAttrOfType<ArrayAttr>("weft.kernel_signature") : ArrayAttr{};
  if (signature && arg.getArgNumber() < signature.size()) {
    auto entry = dyn_cast<DictionaryAttr>(signature[arg.getArgNumber()]);
    auto shape = entry ? entry.getAs<ArrayAttr>("shape") : ArrayAttr{};
    auto dim = shape && axis < shape.size() ? dyn_cast<DictionaryAttr>(shape[axis]) : DictionaryAttr{};
    auto binding = dim ? dim.getAs<IntegerAttr>("argument") : IntegerAttr{};
    if (binding && binding.getInt() >= 0 && binding.getInt() < f.getNumArguments() &&
        f.getArgument(binding.getInt()).getType().isIndex())
      return f.getArgument(binding.getInt());
  }
  auto bindings = f ? f->getAttrOfType<DenseI64ArrayAttr>("weft.seq_len_args") : DenseI64ArrayAttr{};
  if (!bindings || bindings.asArrayRef() != ArrayRef<int64_t>({4, 5, 5, 4}) ||
      f.getNumArguments() != 6 || arg.getArgNumber() >= 4 ||
      footprint.rootType.getRank() != 4 || footprint.rootType.getNumDynamicDims() != 1 ||
      axis != (arg.getArgNumber() == 1 ? 3u : 2u)) return {};
  return f.getArgument(bindings[arg.getArgNumber()]);
}

// A dynamically computed coordinate is in [0, length) when it is an unsigned
// remainder by length or clamped with unsigned min against (length - 1).
bool boundedByLength(Value origin, Value length, int64_t extent) {
  if (!origin || !length || extent != 1) return false;
  if (auto rem = origin.getDefiningOp<arith::RemUIOp>())
    return rem.getRhs() == length;
  if (auto umin = origin.getDefiningOp<arith::MinUIOp>()) {
    auto isLengthMinusOne = [&](Value v) {
      auto sub = v.getDefiningOp<arith::SubIOp>();
      if (!sub || sub.getLhs() != length) return false;
      auto one = sub.getRhs().getDefiningOp<arith::ConstantIndexOp>();
      return one && one.value() == 1;
    };
    return isLengthMinusOne(umin.getLhs()) || isLengthMinusOne(umin.getRhs());
  }
  // A loop IV with nonnegative lower bound and upper bound <= min(..., length)
  // satisfies 0 <= iv < upper <= length on every executing iteration.
  if (auto loop = affine::getForInductionVarOwner(origin)) {
    if (loop.getStepAsInt() > 0 && nonnegativeAlignedLower(loop)) {
      auto upperMap = loop.getUpperBoundMap();
      auto upperOperands = loop.getUpperBoundOperands();
      for (AffineExpr expr : upperMap.getResults()) {
        if (auto d = dyn_cast<AffineDimExpr>(expr)) {
          if (valueBoundedAboveBy(upperOperands[d.getPosition()], length))
            return true;
        } else if (auto s = dyn_cast<AffineSymbolExpr>(expr)) {
          if (valueBoundedAboveBy(
                  upperOperands[upperMap.getNumDims() + s.getPosition()],
                  length))
            return true;
        }
      }
    }
  }
  if (auto loop = scf::getForInductionVarOwner(origin)) {
    APInt step;
    if (matchPattern(loop.getStep(), m_ConstantInt(&step)) &&
        step.isStrictlyPositive() &&
        isNonnegativeIndex(loop.getLowerBound()) &&
        valueBoundedAboveBy(loop.getUpperBound(), length))
      return true;
  }
  return false;
}

bool completeDynamicAxis(const CopyFootprint &footprint, unsigned axis, MemMaskOp mask) {
  Value length = boundSequenceLength(footprint, axis);
  if (!length) return false;
  Value origin = singleOrigin(footprint.origins[axis]);
  int64_t extent = footprint.extents[axis];
  return coveredByGrid(origin, length, extent) ||
      boundedByLength(origin, length, extent) ||
      ((origin == mask.getRowOrigin() || origin == mask.getColOrigin()) &&
       completeLoopTile(origin, length, extent));
}
} // namespace

// A launch contract applies to the passed pointer, before any view offset.
// In particular, it says nothing about the runtime row pitch.
static int64_t declaredBaseAlignment(Value root) {
  auto arg = dyn_cast<BlockArgument>(root);
  if (!arg) return 1;
  auto f = dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
  if (!f || arg.getOwner() != &f.front()) return 1;
  auto attr = f.getArgAttrOfType<IntegerAttr>(arg.getArgNumber(), "weft.base_alignment");
  if (!attr || !attr.getType().isInteger(64) || attr.getInt() <= 0 ||
      !llvm::isPowerOf2_64(attr.getInt())) return 1;
  return attr.getInt();
}

// A symbolic stride such as kvLen * 128 preserves alignment independently
// of kvLen. Only use products from the actual descriptor's ABI expression.
static int64_t strideDivisor(Attribute expr) {
  if (auto c = dyn_cast<IntegerAttr>(expr); c && c.getType().isInteger(64)) {
    int64_t v = c.getInt();
    return v > 0 ? std::gcd<int64_t>(16, v % 16) : 1;
  }
  auto dict = dyn_cast<DictionaryAttr>(expr);
  if (!dict) return 1;
  auto op = dict.getAs<StringAttr>("op");
  auto args = dict.getAs<ArrayAttr>("operands");
  if (!op || op.getValue() != "*" || !args || args.size() != 2) return 1;
  return std::min<int64_t>(16, strideDivisor(args[0]) * strideDivisor(args[1]));
}

int64_t staticDynamicStrideAlignment(Value tile) {
  auto type = dyn_cast<MemRefType>(tile.getType());
  if (!type || type.getMemorySpaceAsInt() != 1 || type.getRank() != 2)
    return 0;
  unsigned bits = type.getElementTypeBitWidth();
  if (bits != 8 && bits != 16 && bits != 32)
    return 0;
  int64_t bytes = bits / 8;
  std::array<unsigned, 2> axes{0, 1};
  while (true) {
    if (auto view = tile.getDefiningOp<BufferViewOp>()) {
      unsigned leading = view.getSourceType().getRank() - view.getViewType().getRank();
      for (auto &axis : axes) axis += leading;
      tile = view.getSource();
    } else if (auto transpose = tile.getDefiningOp<memref::TransposeOp>()) {
      for (auto &axis : axes)
        axis = cast<AffineDimExpr>(transpose.getPermutation().getResult(axis)).getPosition();
      tile = transpose.getIn();
    } else {
      break;
    }
  }
  auto arg = dyn_cast<BlockArgument>(tile);
  if (!arg) return 0;
  auto f = dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
  if (!f || arg.getOwner() != &f.front()) return 0;
  auto root = dyn_cast<MemRefType>(tile.getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  if (!root || root.getMemorySpaceAsInt() != 1 ||
      failed(root.getStridesAndOffset(strides, offset)))
    return 0;
  if (axes[0] >= strides.size() || axes[1] >= strides.size()) return 0;
  int64_t s0 = strides[axes[0]], s1 = strides[axes[1]];
  if (!ShapedType::isDynamic(s0) && !ShapedType::isDynamic(s1)) return 0;
  if (s0 != 1 && s1 != 1) return 0;
  auto signature = f->getAttrOfType<ArrayAttr>("weft.kernel_signature");
  if (!signature || arg.getArgNumber() >= signature.size()) return 0;
  auto entry = dyn_cast<DictionaryAttr>(signature[arg.getArgNumber()]);
  auto strideExprs = entry ? entry.getAs<ArrayAttr>("strides") : ArrayAttr{};
  if (!strideExprs) return 0;
  int64_t align = 16;
  for (unsigned axis : axes) {
    if (!ShapedType::isDynamic(strides[axis])) continue;
    if (axis >= strideExprs.size()) return 0;
    int64_t div = strideDivisor(strideExprs[axis]);
    if (div <= 0) return 0;
    align = std::gcd<int64_t>(align, bytes * div);
  }
  return align >= 4 ? align : 0;
}

TileAlignment tileOriginAlignment(Value tile) {
  Value originalTile = tile;
  auto type = cast<MemRefType>(tile.getType());
  unsigned bits = type.getElementTypeBitWidth();
  if (bits != 8 && bits != 16 && bits != 32) return {1, 1};
  int64_t bytes = bits / 8;
  bool global = type.getMemorySpaceAsInt() == 1;

  // A buffer_view's result type discards its physical strides. Compose its
  // origin in the root's trailing axes, including rank-reducing slices.
  SmallVector<BufferViewOp> views;
  while (auto view = tile.getDefiningOp<BufferViewOp>()) {
    views.push_back(view);
    tile = view.getSource();
  }
  auto root = cast<MemRefType>(tile.getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  if (root.getRank() < type.getRank() || failed(root.getStridesAndOffset(strides, offset)))
    return {bytes, bytes};
  // Dynamic strides within the tile require a separate row-pitch proof.
  // Outer dynamic dimensions only affect the guarded origin. Without this
  // distinction even the synchronous arm of a versioned GEMM gets waits.
  int64_t dynamicPitchAlign = 0;
  if (global && llvm::any_of(ArrayRef<int64_t>(strides).take_back(type.getRank()),
                             [](int64_t stride) { return ShapedType::isDynamic(stride); })) {
    dynamicPitchAlign = staticDynamicStrideAlignment(originalTile);
    if (dynamicPitchAlign < 4)
      return {1, 1};
  }
  int64_t alignment = 16;
  int64_t guaranteed = bytes;
  ArrayAttr strideExprs;
  if (global) {
    guaranteed = std::max(bytes, declaredBaseAlignment(tile));
    if (ShapedType::isDynamic(offset)) guaranteed = bytes;
    if (guaranteed > bytes) {
      auto arg = cast<BlockArgument>(tile);
      auto f = cast<func::FuncOp>(arg.getOwner()->getParentOp());
      auto signature = f->getAttrOfType<ArrayAttr>("weft.kernel_signature");
      if (signature && arg.getArgNumber() < signature.size())
        if (auto entry = dyn_cast<DictionaryAttr>(signature[arg.getArgNumber()]))
          strideExprs = entry.getAs<ArrayAttr>("strides");
    }
  } else {
    auto alloc = tile.getDefiningOp<AllocBufferOp>();
    if (!alloc || !alloc.getAlignment() || ShapedType::isDynamic(offset))
      return {bytes, bytes};
    alignment = std::gcd<int64_t>(alignment, alloc.getAlignment());
  }
  if (!ShapedType::isDynamic(offset))
    alignment = std::gcd(alignment, (offset % alignment) * bytes);
  for (auto view : views) {
    auto map = view.getIndexMap();
    if (map.getNumResults() > strides.size()) return {bytes, bytes};
    auto physical = ArrayRef<int64_t>(strides).take_back(map.getNumResults());
    for (auto [i, expr] : llvm::enumerate(map.getResults())) {
      int64_t stride = physical[i];
      // A runtime GM pitch contributes to the checked byte address. It does
      // not prove anything about packet contiguity or other rows.
      if (ShapedType::isDynamic(stride)) {
        if (!global) return {bytes, bytes};
        unsigned axis = strides.size() - physical.size() + i;
        int64_t divisor = strideExprs && axis < strideExprs.size()
            ? strideDivisor(strideExprs[axis]) : 1;
        guaranteed = std::gcd(guaranteed, bytes * divisor);
        continue;
      }
      int64_t scale = (stride % alignment) * bytes;
      while (alignment > bytes) {
        int64_t multiple = alignment / std::gcd(alignment, scale);
        if (multiple == 1 ||
            alignedExpr(expr, view.getIndices(), map.getNumDims(), multiple, 0))
          break;
        alignment /= 2;
      }
    }
  }
  if (dynamicPitchAlign > 0) {
    alignment = std::gcd(alignment, dynamicPitchAlign);
    guaranteed = std::gcd(guaranteed, dynamicPitchAlign);
  }
  return {alignment, global ? std::min(alignment, guaranteed) : alignment};
}

static bool completeMaskAxis(CopyBounds &bounds, Value start, Value limit, int64_t size) {
  if (coversTile(bounds.value(start), bounds.value(limit), size) ||
      completeLoopTile(start, limit, size)) return true;
  // A multiple of the tile size cannot leave a remainder if the origin
  // is aligned AND strictly inside the range. Divisibility alone is unsafe.
  auto origin = bounds.value(start), end = bounds.value(limit);
  return size > 0 && llvm::isPowerOf2_64(size) && origin && end &&
         origin->low >= 0 && origin->high < end->low &&
         alignedIndex(start, size) && alignedIndex(limit, size);
}

static bool completePhysicalAxis(const CopyFootprint &fp, unsigned i,
                                 MemMaskOp mask, CopyBounds &bounds) {
  if (fp.rootType.isDynamicDim(i)) return completeDynamicAxis(fp, i, mask);
  int64_t limit = fp.rootType.getDimSize(i);
  return coversTile(originBounds(fp.origins[i], bounds), IndexInterval{limit, limit},
                    fp.extents[i]);
}

bool canOmitCopyMask(CopyOp copy) {
  if (!copy.getMask()) return false;
  auto mask = copy.getMask().getDefiningOp<MemMaskOp>();
  auto footprint = copyFootprint(copy);
  if (!mask || !footprint) return false;
  CopyBounds bounds;
  auto shape = cast<RankedTensorType>(mask.getType()).getShape();
  if (!completeMaskAxis(bounds, mask.getRowOrigin(), mask.getRowLimit(), shape[0]) ||
      !completeMaskAxis(bounds, mask.getColOrigin(), mask.getColLimit(), shape[1])) return false;
  for (unsigned i = 0; i < footprint->origins.size(); ++i)
    if (!completePhysicalAxis(*footprint, i, mask, bounds)) return false;
  return true;
}

// Prove that a single collective copy can cover this tile, including an
// empty prefix. Keep the logical tile intact until the physical planner
// chooses a packet width and layout. No per-slice control flow is needed.
static std::optional<unsigned> prefixAxis(CopyOp copy) {
  auto dst = dyn_cast<MemRefType>(copy.getDst().getType());
  if (!copy.getMask() || !dst || dst.getMemorySpaceAsInt() != 3 || !dst.hasStaticShape() ||
      !copy.getOther() || (!matchPattern(copy.getOther(), m_PosZeroFloat()) &&
                           !matchPattern(copy.getOther(), m_Zero())) ||
      !isInBlockUniformControlFlow(copy)) return {};
  auto view = copy.getSrc().getDefiningOp<BufferViewOp>();
  auto footprint = copyFootprint(copy);
  auto mask = copy.getMask().getDefiningOp<MemMaskOp>();
  if (!view || !footprint || !mask || view.getSource() != footprint->root) return {};
  auto uniform = [](Value v) { return getControlUniformity(v) == ControlUniformity::Workgroup; };
  if (!llvm::all_of(mask->getOperands(), uniform) || !llvm::all_of(view.getIndices(), uniform))
    return {};
  auto root = footprint->rootType;
  unsigned rank = root.getRank();
  auto shape = cast<RankedTensorType>(mask.getType()).getShape();
  if (rank < 2 || shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 ||
      shape[0] > (1 << 20) / shape[1] || shape != dst.getShape() ||
      shape != cast<MemRefType>(copy.getSrc().getType()).getShape() ||
      view.getIndexMap().getNumResults() != rank) return {};
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(root.getStridesAndOffset(strides, offset))) return {};
  unsigned minor = strides[rank - 1] == 1 ? 1 : 0, partial = 1 - minor;
  unsigned axis = rank - 2 + partial;
  if (strides[rank - 2 + minor] != 1 || strides[axis] < shape[minor]) return {};
  auto proof = copy->getAttrOfType<IntegerAttr>("alignment");
  int64_t alignment = proof ? proof.getInt() :
      std::min(tileOriginAlignment(copy.getSrc()).guaranteed,
               tileOriginAlignment(copy.getDst()).guaranteed);
  unsigned bits = root.getElementTypeBitWidth();
  if (alignment < 16 || (bits != 8 && bits != 16 && bits != 32) ||
      shape[minor] % (128 / bits) || strides[axis] % (128 / bits)) return {};
  Value starts[] = {mask.getRowOrigin(), mask.getColOrigin()};
  Value limits[] = {mask.getRowLimit(), mask.getColLimit()};
  CopyBounds bounds;
  if (!completeMaskAxis(bounds, starts[minor], limits[minor], shape[minor])) return {};
  // The remaining mask axis must start at the actual source origin. A
  // negative start would make a suffix (not a prefix) valid.
  Value start = starts[partial];
  auto range = bounds.value(start);
  if (!range || range->low < 0 || footprint->origins[axis].size() != 1 ||
      (range->high > INT64_MAX - (shape[partial] - 1) &&
       !(llvm::isPowerOf2_64(shape[partial]) && alignedIndex(start, shape[partial])))) return {};
  auto origin = view.getIndexMap().getResult(axis);
  auto dim = dyn_cast<AffineDimExpr>(origin);
  if ((!dim || view.getIndices()[dim.getPosition()] != start) &&
      singleOrigin(footprint->origins[axis]) != start) {
    auto physical = originBounds(footprint->origins[axis], bounds);
    if (!physical || physical->low != physical->high ||
        range->low != physical->low || range->high != physical->high) return {};
  }
  for (unsigned i = 0; i < rank; ++i) {
    if (i == axis) continue;
    if (!completePhysicalAxis(*footprint, i, mask, bounds)) return {};
  }
  return partial;
}

Value buildPrefixSource(CopyOp copy) {
  auto proven = prefixAxis(copy);
  if (!proven) return {};
  auto view = copy.getSrc().getDefiningOp<BufferViewOp>();
  auto root = view.getSourceType();
  auto mask = copy.getMask().getDefiningOp<MemMaskOp>();
  auto shape = cast<RankedTensorType>(mask.getType()).getShape();
  unsigned partial = *proven, rank = root.getRank(), axis = rank - 2 + partial;
  Value start = partial ? mask.getColOrigin() : mask.getRowOrigin();
  Value limit = partial ? mask.getColLimit() : mask.getRowLimit();
  OpBuilder b(copy);
  auto loc = copy.getLoc();
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value size = b.create<arith::ConstantIndexOp>(loc, shape[partial]);
  Value capacity = b.createOrFold<memref::DimOp>(loc, view.getSource(), axis);
  Value end = b.create<arith::MinSIOp>(loc, limit, capacity);
  Value any = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, start, end);
  Value remaining = b.create<arith::SubIOp>(loc, end, start);
  Value count = b.create<arith::MinSIOp>(loc, remaining, size);
  Value valid = b.create<arith::SelectOp>(loc, any, count, zero);
  SmallVector<OpFoldResult> offsets(rank);
  for (unsigned i = 0; i < rank; ++i)
    if (i != axis)
      offsets[i] = b.createOrFold<affine::AffineApplyOp>(
          loc, view.getIndexMap().getSubMap({i}), view.getIndices());
  offsets[axis] = b.create<arith::SelectOp>(loc, any, start, zero).getResult();
  SmallVector<OpFoldResult> sizes(rank, b.getIndexAttr(1)), steps(rank, b.getIndexAttr(1));
  sizes[axis] = valid;
  sizes[rank - 2 + (1 - partial)] = b.getIndexAttr(shape[1 - partial]);
  SmallVector<int64_t> clipped(shape);
  clipped[partial] = ShapedType::kDynamic;
  auto type = memref::SubViewOp::inferRankReducedResultType(clipped, root, offsets, sizes, steps);
  return b.create<memref::SubViewOp>(loc, cast<MemRefType>(type), view.getSource(),
                                     offsets, sizes, steps);
}

LogicalResult materializeCopyMasks(func::FuncOp kernel) {
  if (!kernel->hasAttr("weft.checked_global_io") || kernel.isExternal()) return success();
  bool generated = false;
  auto result = kernel.walk([&](CopyOp copy) {
    auto src = dyn_cast<MemRefType>(copy.getSrc().getType());
    auto dst = dyn_cast<MemRefType>(copy.getDst().getType());
    bool read = src && src.getMemorySpaceAsInt() == 1;
    bool write = dst && dst.getMemorySpaceAsInt() == 1;
    if (!read && !write) return WalkResult::advance();
    if (copy.getMask()) { generated = true; return WalkResult::advance(); }
    OpBuilder b(copy);
    Location loc = copy.getLoc();
    Value buffer = read ? copy.getSrc() : copy.getDst();
    auto type = cast<MemRefType>(buffer.getType());
    auto tile = cast<ShapedType>((read ? copy.getDst() : copy.getSrc()).getType());
    if (tile.getRank() != 2 || !tile.hasStaticShape()) {
      copy.emitError("tail IO requires a static rank-two tile");
      return WalkResult::interrupt();
    }
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    SmallVector<Value> origin(type.getRank(), zero);
    auto map = copy.getOffsetMap();
    bool sentinel = map.getNumInputs() == 0 && map.getNumResults() == 1 &&
        map.getResult(0) == b.getAffineConstantExpr(cast<ShapedType>(copy.getDst().getType()).getRank());
    if (!sentinel) {
      if (map.getNumResults() != type.getRank()) {
        copy.emitError("tail IO offset map must describe the global tile origin");
        return WalkResult::interrupt();
      }
      for (unsigned i = 0; i < origin.size(); ++i)
        origin[i] = b.create<affine::AffineApplyOp>(loc, map.getSubMap({i}), copy.getMapOperands());
    }
    while (auto view = buffer.getDefiningOp<BufferViewOp>()) {
      auto viewMap = view.getIndexMap();
      unsigned leading = viewMap.getNumResults() - origin.size();
      SmallVector<Value> next;
      for (unsigned i = 0; i < viewMap.getNumResults(); ++i) {
        Value at = b.create<affine::AffineApplyOp>(loc, viewMap.getSubMap({i}), view.getIndices());
        if (i >= leading) at = b.create<arith::AddIOp>(loc, at, origin[i - leading]);
        next.push_back(at);
      }
      origin = std::move(next);
      buffer = view.getSource();
    }
    auto root = cast<MemRefType>(buffer.getType());
    if (!isa<BlockArgument>(buffer) || root.getRank() < 2) {
      copy.emitError("tail IO requires a resolved global argument");
      return WalkResult::interrupt();
    }
    Value rows = b.createOrFold<memref::DimOp>(loc, buffer, root.getRank() - 2);
    Value cols = b.createOrFold<memref::DimOp>(loc, buffer, root.getRank() - 1);
    auto maskType = RankedTensorType::get(tile.getShape(), b.getI1Type());
    Value mask = b.create<MemMaskOp>(loc, maskType, origin[origin.size() - 2], origin.back(), rows, cols);
    copy.getMaskMutable().assign(mask);
    if (read) {
      Value other = b.create<arith::ConstantOp>(loc, b.getZeroAttr(src.getElementType()));
      copy.getOtherMutable().assign(other);
    }
    generated = true;
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) return failure();
  if (generated) kernel->removeAttr("weft.checked_global_io");
  return success();
}

namespace {
// Isolate a partial final iteration before copy specialization introduces
// per-copy branches. Keep the actual allocation sizes, strides and masks;
// only the main loop's IV range becomes smaller and provably all-valid.
struct PeelMaskedLoopTailsPass
    : PassWrapper<PeelMaskedLoopTailsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PeelMaskedLoopTailsPass)
  StringRef getArgument() const final { return "weft-peel-masked-loop-tails"; }
  StringRef getDescription() const final {
    return "Peel bounded partial masked-copy iterations with exact SSA state handoff";
  }
  void runOnOperation() override {
    SmallVector<affine::AffineForOp> loops;
    getOperation().walk([&](affine::AffineForOp loop) {
      if (loop->getBlock() == &getOperation().front()) loops.push_back(loop);
    });
    unsigned peeled = 0;
    for (auto loop : loops) {
      if (hasAnyScheduleAttr(loop) || loop->hasAttr("weft.peeled_tail")) continue;
      bool constantLower = loop.hasConstantLowerBound();
      bool alignedLower = nonnegativeAlignedLower(loop);
      if (!constantLower && !alignedLower) continue;
      int64_t lo = constantLower ? loop.getConstantLowerBound() : 0;
      int64_t step = loop.getStepAsInt();
      if (step <= 0) continue;
      auto upperMap = loop.getUpperBoundMap();
      SmallVector<Value> upperOperands(loop.getUpperBoundOperands());
      // A causal end is block-dependent. Bound the original min expression
      // and peel only when at most one iteration can reach the partial tile.
      // Unknown bounds, nonuniform control and larger tails remain untouched.
      CopyBounds bounds;
      Interval end;
      bool bounded = llvm::all_of(upperOperands, [](Value v) {
        return getControlUniformity(v) == ControlUniformity::Workgroup;
      });
      bool dynamicTail = bounded && alignedLower && !loop.hasConstantUpperBound() &&
          llvm::all_of(loop.getLowerBoundOperands(), [](Value v) {
            return getControlUniformity(v) == ControlUniformity::Workgroup;
          });
      for (AffineExpr expr : upperMap.getResults()) {
        auto next = bounds.expression(expr, upperOperands, upperMap.getNumDims());
        if (!next) { bounded = false; break; }
        if (!end) end = next;
        else end = IndexInterval{std::min(end->low, next->low),
                                 std::min(end->high, next->high)};
      }
      if ((!bounded || !end) && !dynamicTail) continue;
      std::optional<int64_t> tail;
      bool scheduled = false;
      bool dynamicMask = false;
      loop.walk([&](Operation *op) {
        scheduled |= hasAnyScheduleAttr(op);
        if (auto mask = dyn_cast<MemMaskOp>(op)) {
          auto shape = cast<RankedTensorType>(mask.getType()).getShape();
          auto findTail = [&](Value origin, Value limit, int64_t extent) {
            auto c = limit.getDefiningOp<arith::ConstantIndexOp>();
            dynamicMask |= origin == loop.getInductionVar() && !c && extent == step;
            if (!constantLower || origin != loop.getInductionVar() || !c || extent != step) return;
            int64_t span, nextTile;
            if (llvm::SubOverflow(c.value(), lo, span) || span <= step || span % step == 0)
              return;
            int64_t candidate = c.value() - span % step;
            if (!end || llvm::AddOverflow(candidate, step, nextTile) ||
                end->high <= candidate || end->high > nextTile) return;
            // Preserve the original constant-bound contract; a mask alone
            // does not authorize dropping additional loop iterations.
            if (loop.hasConstantUpperBound() && loop.getConstantUpperBound() != c.value())
              return;
            tail = candidate;
          };
          findTail(mask.getRowOrigin(), mask.getRowLimit(), shape[0]);
          findTail(mask.getColOrigin(), mask.getColLimit(), shape[1]);
        }
      });
      dynamicTail &= dynamicMask;
      if ((!tail && !dynamicTail) || scheduled) continue;

      // Preserve the main loop's writeback contract: layout sinking recognizes
      // its whole-vector copies and retains native MMA accumulators across the
      // backedge. Only the peeled copy needs explicit SSA because its carrier
      // is now an OpResult. Refuse nested/partial/multiple updates rather than
      // guessing how to snapshot them.
      DenseSet<Operation *> updates;
      DenseSet<Value> destinations;
      bool valid = true;
      auto topInBody = [&](Operation *op) {
        while (op && op->getBlock() != loop.getBody()) op = op->getParentOp();
        return op;
      };
      loop.walk([&](CopyOp copy) {
        auto arg = dyn_cast<BlockArgument>(copy.getDst());
        if (!arg || arg.getOwner() != loop.getBody()) return;
        auto type = dyn_cast<VectorType>(arg.getType());
        auto source = dyn_cast<ShapedType>(copy.getSrc().getType());
        auto map = copy.getOffsetMap();
        auto rank = map.getNumResults() == 1
            ? dyn_cast<AffineConstantExpr>(map.getResult(0)) : AffineConstantExpr{};
        if (!type || arg.getArgNumber() == 0 || copy.hasValueResult() || copy.getMask() ||
            copy->getBlock() != loop.getBody() || !source || source.getShape() != type.getShape() ||
            source.getElementType() != type.getElementType() || map.getNumInputs() ||
            !rank || rank.getValue() != type.getRank() || !destinations.insert(arg).second) {
          valid = false; return;
        }
        for (Operation *user : arg.getUsers())
          if (!topInBody(user)) valid = false;
        updates.insert(copy);
      });
      if (!valid) continue;
      // Snapshot original external uses before cloning the tail, which itself
      // must continue to consume the main loop's results.
      SmallVector<OpOperand *> uses;
      for (Value result : loop.getResults())
        for (OpOperand &use : result.getUses()) uses.push_back(&use);
      OpBuilder b(loop);
      auto markTail = [&](affine::AffineForOp epilogue) {
        // The request belongs to the full-tile loop, not its <=1-iteration tail.
        for (StringRef name : {pipeline::loopPipelineHintAttr,
                               pipeline::loopBufferSlotsAttr})
          epilogue->removeAttr(name);
        epilogue->setAttr("weft.peeled_tail", b.getUnitAttr());
      };
      if (dynamicTail) {
        // Split at the runtime end rounded down to a whole tile. The second
        // loop runs zero or one iteration and consumes precisely the main
        // loop's O/l/m state, including an empty main loop for lengths < step.
        Value endValue = b.create<affine::AffineMinOp>(loop.getLoc(), upperMap, upperOperands);
        Value lower;
        if (constantLower && lo == 0)
          lower = b.create<arith::ConstantIndexOp>(loop.getLoc(), 0);
        else
          lower = b.create<affine::AffineMaxOp>(loop.getLoc(),
              loop.getLowerBoundMap(), loop.getLowerBoundOperands());
        // Clamping to the original aligned lower bound preserves zero-trip
        // windows: rounding an end below lower must not invent a tail read.
        endValue = b.create<arith::MaxSIOp>(loop.getLoc(), endValue, lower);
        auto symbol = b.getAffineSymbolExpr(0);
        Value start = b.create<affine::AffineApplyOp>(loop.getLoc(),
            AffineMap::get(0, 1, symbol.floorDiv(step) * step), ValueRange{endValue});
        b.setInsertionPointAfter(loop);
        auto epilogue = cast<affine::AffineForOp>(b.clone(*loop));
        auto identity = AffineMap::get(0, 1, symbol);
        epilogue.setLowerBound(ValueRange{start}, identity);
        // Use the same clamped SSA end as the rounding expression. Retaining
        // the original multi-result min obscures the <=1 trip relation after
        // affine lowering and keeps a second large loop alive in LLVM.
        epilogue.setUpperBound(ValueRange{endValue}, identity);
        epilogue.getInitsMutable().assign(loop.getResults());
        markTail(epilogue);
        for (OpOperand *use : uses)
          use->set(epilogue.getResult(cast<OpResult>(use->get()).getResultNumber()));
        loop.setUpperBound(ValueRange{start}, identity);
        loop->setAttr("weft.peeled_tail", b.getUnitAttr());
        ++peeled;
        continue;
      }
      b.setInsertionPointAfter(loop);
      if (!loop.hasConstantUpperBound()) {
        // Keep the optional tail as a zero-or-one-iteration loop. Its existing
        // iter_args/writeback contract preserves the native accumulator layout
        // across the handoff, including lazy softmax's O/l/m state. A result-
        // bearing if would introduce a second public-layout merge boundary.
        auto epilogue = cast<affine::AffineForOp>(b.clone(*loop));
        epilogue.setConstantLowerBound(*tail);
        epilogue.getInitsMutable().assign(loop.getResults());
        markTail(epilogue);
        for (OpOperand *use : uses)
          use->set(epilogue.getResult(cast<OpResult>(use->get()).getResultNumber()));
        SmallVector<AffineExpr> limits(upperMap.getResults());
        limits.push_back(b.getAffineConstantExpr(*tail));
        loop.setUpperBound(upperOperands,
            AffineMap::get(upperMap.getNumDims(), upperMap.getNumSymbols(), limits, &getContext()));
        loop->setAttr("weft.peeled_tail", b.getUnitAttr());
        ++peeled;
        continue;
      }
      IRMapping mapping;
      mapping.map(loop.getInductionVar(), b.create<arith::ConstantIndexOp>(loop.getLoc(), *tail));
      mapping.map(loop.getRegionIterArgs(), loop.getResults());
      for (Operation &op : loop.getBody()->without_terminator()) {
        if (updates.contains(&op)) {
          auto copy = cast<CopyOp>(op);
          Value next = b.create<CastOp>(copy.getLoc(), copy.getDst().getType(),
                                       mapping.lookupOrDefault(copy.getSrc()));
          mapping.map(copy.getDst(), next);
        } else {
          b.clone(op, mapping);
        }
      }
      auto yield = cast<affine::AffineYieldOp>(loop.getBody()->getTerminator());
      for (OpOperand *use : uses) {
        unsigned index = cast<OpResult>(use->get()).getResultNumber();
        use->set(mapping.lookupOrDefault(yield.getOperand(index)));
      }
      loop.setConstantUpperBound(*tail);
      loop->setAttr("weft.peeled_tail", b.getUnitAttr());
      ++peeled;
    }
    llvm::errs() << "Masked loop tails: " << peeled << " iterations peeled\n";
  }
};

void clearMask(CopyOp copy) {
  copy.getOtherMutable().clear();
  copy.getMaskMutable().clear();
}

Value fullCopyCondition(CopyOp copy, OpBuilder &b) {
  auto footprint = copyFootprint(copy);
  auto mask = copy.getMask().getDefiningOp<MemMaskOp>();
  if (!footprint || !mask) return {};
  CopyBounds bounds;
  auto uniform = [](Value v) {
    return getControlUniformity(v) == ControlUniformity::Workgroup;
  };
  if (!llvm::all_of(mask->getOperands(), uniform)) return {};
  auto shape = cast<RankedTensorType>(mask.getType()).getShape();
  for (unsigned axis = 0; axis < 2; ++axis) {
    auto origin = bounds.value(axis ? mask.getColOrigin() : mask.getRowOrigin());
    auto limit = bounds.value(axis ? mask.getColLimit() : mask.getRowLimit());
    if (limit && limit->high < shape[axis]) return {}; // No complete tile possible.
    if (origin && (origin->high < 0 ||
                   (limit && origin->low > limit->high - shape[axis])))
      return {}; // No complete tile possible.
  }
  for (unsigned i = 0; i < footprint->origins.size(); ++i) {
    // Also prove that materializing the composed origins cannot overflow.
    auto ob = originBounds(footprint->origins[i], bounds);
    if (!ob) return {};
    if (!footprint->rootType.isDynamicDim(i)) {
      int64_t dim = footprint->rootType.getDimSize(i);
      if (footprint->extents[i] > dim || ob->high < 0 ||
          ob->low > dim - footprint->extents[i])
        return {};
    }
    for (const auto &term : footprint->origins[i])
      if (!llvm::all_of(term.operands, uniform)) return {};
  }
  Location loc = copy.getLoc();
  Value valid = b.create<arith::ConstantIntOp>(loc, 1, 1);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  auto test = [&](Value origin, Value limit, int64_t extent) {
    if (completeMaskAxis(bounds, origin, limit, extent)) return;
    Value size = b.create<arith::ConstantIndexOp>(loc, extent);
    // Test limit >= size as well: subtraction then cannot wrap on the true
    // path. No origin+size arithmetic can overflow into a false positive.
    Value room = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, limit, size);
    Value nonnegative = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, origin, zero);
    Value lastOrigin = b.create<arith::SubIOp>(loc, limit, size);
    Value fits = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, origin, lastOrigin);
    for (Value predicate : {room, nonnegative, fits})
      valid = b.create<arith::AndIOp>(loc, valid, predicate);
  };
  test(mask.getRowOrigin(), mask.getRowLimit(), shape[0]);
  test(mask.getColOrigin(), mask.getColLimit(), shape[1]);
  for (unsigned i = 0; i < footprint->origins.size(); ++i) {
    if (completeDynamicAxis(*footprint, i, mask)) continue;
    Value origin = zero;
    for (const auto &term : footprint->origins[i]) {
      auto map = AffineMap::get(term.dims, term.operands.size() - term.dims,
                               term.expr);
      SmallVector<Value> operands(term.operands);
      affine::fullyComposeAffineMapAndOperands(&map, &operands);
      affine::canonicalizeMapAndOperands(&map, &operands);
      Value offset = b.create<affine::AffineApplyOp>(loc, map, operands);
      origin = b.create<arith::AddIOp>(loc, origin, offset);
    }
    Value limit = b.createOrFold<memref::DimOp>(loc, footprint->root, i);
    test(origin, limit, footprint->extents[i]);
  }
  return valid;
}

// For nonnegative keys, key >= limit implies key > end if end < limit.
// Remove padding only from this OR: a separate use may still observe it.
static bool impliedPadding(Value other, arith::CmpIOp padding, CopyBounds &bounds) {
  auto causal = other.getDefiningOp<arith::CmpIOp>();
  if (!causal || causal.getPredicate() != arith::CmpIPredicate::sgt ||
      causal.getLhs() != padding.getLhs()) return false;
  auto key = bounds.value(causal.getLhs()), end = bounds.value(causal.getRhs());
  auto limit = bounds.value(padding.getRhs());
  return key && key->low >= 0 && end && limit && limit->low >= 0 && end->high < limit->low;
}

bool foldCompleteScorePadding(MaskOp mask) {
  auto type = dyn_cast<MemRefType>(mask.getType());
  auto &body = mask.getRegion().front();
  if (!type || type.getRank() != 2 || !type.hasStaticShape() ||
      mask.getStarts().size() != 2 || body.getNumArguments() != 2)
    return false;
  // The full-key-tile proof is independent of the other mask predicate.
  // In particular, a sliding window is not a Triangle, but its padding
  // comparison is just as redundant in the peeled main loop. Replace only
  // the proven comparison; preserve all other predicates and computations.
  CopyBounds bounds;
  for (auto [i, arg] : llvm::enumerate(body.getArguments()))
    bounds.bind(arg, combineIntervals(bounds.value(mask.getStarts()[i]),
        IndexInterval{0, type.getDimSize(i) - 1}));
  bool changed = false;
  for (auto cmp : llvm::make_early_inc_range(body.getOps<arith::CmpIOp>())) {
    if (cmp.getPredicate() != arith::CmpIPredicate::uge ||
        cmp.getLhs() != body.getArgument(1))
      continue;
    bool full = completeMaskAxis(bounds, mask.getStarts()[1], cmp.getRhs(), type.getDimSize(1));
    DenseSet<Operation *> users(cmp->user_begin(), cmp->user_end());
    for (Operation *user : users) {
      auto either = dyn_cast<arith::OrIOp>(user);
      if (!either) continue;
      Value other = either.getLhs() == cmp.getResult() ? either.getRhs() : either.getLhs();
      if (!full && !impliedPadding(other, cmp, bounds)) continue;
      either.replaceAllUsesWith(other);
      either.erase();
      changed = true;
    }
    if (!cmp->use_empty()) {
      if (!full) continue;
      OpBuilder b(cmp);
      cmp.replaceAllUsesWith(b.create<arith::ConstantIntOp>(cmp.getLoc(), 0, 1).getResult());
    }
    cmp.erase();
    changed = true;
  }
  return changed;
}

// Fold a padding-only score mask when its comparison is constant over the
// entire block. Causal predicates and actual key tails retain their regions.
bool foldScoreMask(MaskOp mask, bool bypassZeroAdd, unsigned &bypassed) {
  auto type = dyn_cast<MemRefType>(mask.getType());
  auto &body = mask.getRegion().front();
  if (!type || !type.hasStaticShape() || body.getNumArguments() != mask.getStarts().size())
    return false;
  CopyBounds bounds;
  for (auto [i, arg] : llvm::enumerate(body.getArguments()))
    bounds.bind(arg, combineIntervals(bounds.value(mask.getStarts()[i]),
        IndexInterval{0, type.getDimSize(i) - 1}));
  auto yield = dyn_cast<MaskYieldOp>(body.getTerminator());
  if (!yield || yield->getNumOperands() != 1) return false;
  Value selected = yield->getOperand(0);
  while (true) {
    Value condition, onTrue, onFalse;
    if (auto select = selected.getDefiningOp<arith::SelectOp>()) {
      condition = select.getCondition();
      onTrue = select.getTrueValue(); onFalse = select.getFalseValue();
    } else if (auto branch = selected.getDefiningOp<scf::IfOp>()) {
      // GraphIR's if_value may lower to a scalar if instead of select. Only
      // accept forwarding arms: no speculative computation or side effects.
      if (branch.getNumResults() != 1 || branch.getElseRegion().empty() ||
          !llvm::hasSingleElement(branch.getThenRegion().front()) ||
          !llvm::hasSingleElement(branch.getElseRegion().front())) return false;
      condition = branch.getCondition();
      onTrue = branch.thenYield().getOperand(0);
      onFalse = branch.elseYield().getOperand(0);
    } else break;
    auto cmp = condition.getDefiningOp<arith::CmpIOp>();
    if (!cmp) return false;
    std::optional<bool> truth;
    // Intervals cannot express the correlation between a dynamic key length
    // and its rounded loop bound. Reuse the IO proof for a padding-only mask;
    // it deliberately rejects the peeled tail and unrelated length values.
    if (type.getRank() == 2 && body.getNumArguments() == 2 &&
        cmp.getLhs() == body.getArgument(1) &&
        completeLoopTile(mask.getStarts()[1], cmp.getRhs(), type.getDimSize(1))) {
      if (cmp.getPredicate() == arith::CmpIPredicate::uge) truth = false;
      if (cmp.getPredicate() == arith::CmpIPredicate::ult) truth = true;
    }
    if (!truth.has_value()) {
      auto a = bounds.value(cmp.getLhs()), b = bounds.value(cmp.getRhs());
      if (!a || !b) return false;
      switch (cmp.getPredicate()) {
      case arith::CmpIPredicate::uge:
        if (a->low < 0 || b->low < 0) break;
        [[fallthrough]];
      case arith::CmpIPredicate::sge:
        if (a->low >= b->high) truth = true;
        else if (a->high < b->low) truth = false;
        break;
      case arith::CmpIPredicate::ult:
        if (a->low < 0 || b->low < 0) break;
        [[fallthrough]];
      case arith::CmpIPredicate::slt:
        if (a->high < b->low) truth = true;
        else if (a->low >= b->high) truth = false;
        break;
      default: break;
      }
    }
    if (!truth) return false;
    selected = *truth ? onTrue : onFalse;
  }
  auto constant = selected.getDefiningOp<arith::ConstantOp>();
  if (!constant || !isa<FloatAttr, IntegerAttr>(constant.getValue())) return false;
  if (!llvm::all_of(body.without_terminator(), [](Operation &op) {
        return isMemoryEffectFree(&op);
      })) return false;
  // Replacing the mask with a zero tile alone leaves an IEEE +0 addition
  // on every QK accumulator. Under the explicit approximate bypass contract,
  // forward computed scores before layout and register-lifetime planning.
  // Strict mode retains the addition (in particular, its signed-zero result).
  auto clear = dyn_cast<FloatAttr>(constant.getValue());
  if (bypassZeroAdd && clear && clear.getValue().isZero() &&
      !clear.getValue().isNegative()) {
    SmallVector<AddOp> adds;
    for (Operation *user : mask->getUsers())
      if (auto add = dyn_cast<AddOp>(user)) adds.push_back(add);
    for (auto add : adds) {
      Value score = add.getLhs() == mask.getResult() ? add.getRhs() : add.getLhs();
      auto shape = dyn_cast<ShapedType>(score.getType());
      auto result = dyn_cast<MemRefType>(add.getType());
      if (score == mask.getResult() || !shape || !shape.hasStaticShape() ||
          shape.getShape() != type.getShape() ||
          shape.getElementType() != type.getElementType() || !result ||
          result.getShape() != type.getShape() ||
          result.getElementType() != type.getElementType() ||
          result.getLayout() != type.getLayout()) continue;
      if (isa<MemRefType>(shape)) {
        auto *producer = score.getDefiningOp();
        if (!producer || !producer->hasTrait<ComputedTile>()) continue;
      } else if (!isa<VectorType>(shape) || cast<VectorType>(shape).isScalable()) {
        continue;
      }
      OpBuilder b(add);
      Value replacement = score;
      if (score.getType() != result)
        replacement = b.create<CastOp>(add.getLoc(), result, score);
      add.replaceAllUsesWith(replacement);
      add.erase();
      ++bypassed;
    }
  }
  if (mask->use_empty()) {
    mask.erase();
    return true;
  }
  OpBuilder b(mask);
  auto vector = VectorType::get(type.getShape(), type.getElementType());
  Value splat = b.create<arith::ConstantOp>(mask.getLoc(),
      DenseElementsAttr::get(vector, constant.getValue()));
  Value tile = b.create<CastOp>(mask.getLoc(), type, splat);
  mask.replaceAllUsesWith(tile);
  mask.erase();
  return true;
}

// Build a sufficient, loop-invariant 16-byte DMA alignment guard. Every outer
// stride and the descriptor offset is aligned, while the contiguous origin's
// residue is independent of the IV. This does not assume dynamic row strides
// equal the tile width or that a kernel pointer is aligned by its element type.
static Value pipelineDMACondition(CopyOp copy, affine::AffineForOp loop, OpBuilder &b) {
  auto footprint = copyFootprint(copy);
  if (!footprint || footprint->rootType.getRank() == 0) return {};
  SmallVector<int64_t> strides;
  int64_t offset;
  auto type = footprint->rootType;
  unsigned bits = type.getElementTypeBitWidth();
  if ((bits != 8 && bits != 16 && bits != 32) ||
      failed(type.getStridesAndOffset(strides, offset)))
    return {};
  auto contiguous = llvm::find(strides, 1);
  if (contiguous == strides.end()) return {};
  unsigned axis = contiguous - strides.begin();
  int64_t elements = 128 / bits;
  SmallVector<Value> operands;
  AffineExpr origin = b.getAffineConstantExpr(0);
  for (const auto &term : footprint->origins[axis]) {
    SmallVector<AffineExpr> args;
    for (unsigned i = 0; i < term.operands.size(); ++i)
      args.push_back(b.getAffineSymbolExpr(operands.size() + i));
    origin = origin + term.expr.replaceDimsAndSymbols(
        ArrayRef(args).take_front(term.dims), ArrayRef(args).drop_front(term.dims));
    operands.append(term.operands);
  }
  auto map = AffineMap::get(0, operands.size(), origin);
  affine::fullyComposeAffineMapAndOperands(&map, &operands);
  affine::canonicalizeMapAndOperands(&map, &operands);
  origin = map.getResult(0);
  for (auto [i, operand] : llvm::enumerate(operands)) {
    if (operand != loop.getInductionVar()) continue;
    if (!nonnegativeAlignedLower(loop)) return {};
    AffineExpr iv = i < map.getNumDims() ? b.getAffineDimExpr(i)
        : b.getAffineSymbolExpr(i - map.getNumDims());
    auto atZero = origin.replace(iv, b.getAffineConstantExpr(0));
    auto atIteration = origin.replace(iv, iv * loop.getStepAsInt());
    auto delta = simplifyAffineExpr(atIteration - atZero, map.getNumDims(), map.getNumSymbols());
    if (!delta.isMultipleOf(elements)) return {};
    origin = atZero;
  }
  map = AffineMap::get(map.getNumDims(), map.getNumSymbols(), origin);
  affine::canonicalizeMapAndOperands(&map, &operands);
  DominanceInfo dominance(loop->getParentOfType<func::FuncOp>());
  if (!llvm::all_of(operands, [&](Value v) { return dominance.dominates(v, loop); }))
    return {};
  Location loc = copy.getLoc();
  Value valid = b.create<arith::ConstantIntOp>(loc, 1, 1);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  auto aligned = [&](Value value, int64_t multiple) {
    Value divisor = b.create<arith::ConstantIndexOp>(loc, multiple);
    Value residue = b.create<arith::RemUIOp>(loc, value, divisor);
    Value condition = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, residue, zero);
    valid = b.create<arith::AndIOp>(loc, valid, condition);
  };
  auto metadata = b.create<memref::ExtractStridedMetadataOp>(loc, footprint->root);
  if (declaredBaseAlignment(footprint->root) < 16)
    aligned(b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, footprint->root), 16);
  aligned(metadata.getOffset(), elements);
  for (auto [i, stride] : llvm::enumerate(metadata.getStrides())) {
    if (i == axis) continue;
    aligned(stride, elements);
    Value positive = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, stride, zero);
    valid = b.create<arith::AndIOp>(loc, valid, positive);
  }
  aligned(b.create<affine::AffineApplyOp>(loc, map, operands), elements);
  return valid;
}

// Version a hinted loop on conditions independent of its IV. K completeness
// follows from the rounded main-loop bound; M/N and allocation bounds remain
// explicit runtime guards. Only the full-tile branch retains the pipeline hint.
static unsigned specializePipelineLoops(func::FuncOp kernel) {
  SmallVector<affine::AffineForOp> loops;
  kernel.walk([&](affine::AffineForOp loop) {
    if (!pipeline::hasLoopPipelineHint(loop) || hasAnyScheduleAttr(loop)) return;
    Attribute hint = loop->getAttr(pipeline::loopPipelineHintAttr);
    if (auto count = dyn_cast<IntegerAttr>(hint); count && count.getInt() <= 1) return;
    loops.push_back(loop);
  });
  unsigned versioned = 0;
  for (auto loop : loops) {
    // Logical vector carriers use block-tile result bridges. Do not reinterpret
    // a physical memref descriptor or a mixed scalar/tile tuple as such a tile.
    if (llvm::any_of(loop.getResultTypes(), [](Type t) {
          return isa<ShapedType>(t) && !isa<VectorType>(t);
        })) continue;
    bool tileResults = llvm::any_of(loop.getResultTypes(), [](Type t) { return isa<ShapedType>(t); });
    if (tileResults && !llvm::all_of(loop.getResultTypes(), [](Type t) { return isa<ShapedType>(t); }))
      continue;
    SmallVector<CopyOp> copies;
    bool valid = true;
    for (Operation &op : loop.getBody()->without_terminator()) {
      auto copy = dyn_cast<CopyOp>(op);
      if (!copy || !copy.getMask()) continue;
      auto src = dyn_cast<MemRefType>(copy.getSrc().getType());
      auto dst = dyn_cast<MemRefType>(copy.getDst().getType());
      if (!src || !dst || src.getMemorySpaceAsInt() != 1 || dst.getMemorySpaceAsInt() != 3) {
        valid = false; break;
      }
      copies.push_back(copy);
    }
    if (!valid || copies.empty() || copies.size() > 16) continue;
    DominanceInfo dominance(kernel);
    DenseSet<Operation *> seen;
    SmallVector<Operation *> dependencies;
    std::function<bool(Value)> invariant = [&](Value value) {
      if (dominance.dominates(value, loop)) return true;
      Operation *def = value.getDefiningOp();
      if (!def || def->getBlock() != loop.getBody() || def->getNumRegions() ||
          !isMemoryEffectFree(def) || !isSpeculatable(def)) return false;
      if (!seen.insert(def).second) return true;
      for (Value input : def->getOperands()) if (!invariant(input)) return false;
      dependencies.push_back(def);
      return true;
    };
    SmallVector<Value> conditions;
    DenseSet<Operation *> alignedCopies;
    for (auto copy : copies) {
      OpBuilder local(copy);
      Value condition = fullCopyCondition(copy, local);
      if (!condition || !invariant(condition)) { valid = false; break; }
      conditions.push_back(condition);
      if (Value alignment = pipelineDMACondition(copy, loop, local)) {
        if (!invariant(alignment)) { valid = false; break; }
        conditions.push_back(alignment);
        alignedCopies.insert(copy);
      }
    }
    if (!valid) continue;
    OpBuilder b(loop);
    IRMapping mapping;
    for (Operation *op : dependencies) b.clone(*op, mapping);
    Value condition = b.create<arith::ConstantIntOp>(loop.getLoc(), 1, 1);
    for (Value part : conditions)
      condition = b.create<arith::AndIOp>(loop.getLoc(), condition, mapping.lookupOrDefault(part));
    SmallVector<OpOperand *> uses;
    for (Value result : loop.getResults())
      for (OpOperand &use : result.getUses()) uses.push_back(&use);
    auto branch = b.create<scf::IfOp>(loop.getLoc(), loop.getResultTypes(), condition, true);
    // The builder supplies empty yields only for result-free branches.
    if (loop.getNumResults() == 0) {
      branch.thenYield().erase();
      branch.elseYield().erase();
    }
    branch->setAttr("weft.full_tile_pipeline", b.getUnitAttr());
    if (tileResults) branch->setAttr("weft.block_tile_if", b.getUnitAttr());
    branch->setAttr("weft.block_uniform", b.getBoolAttr(true));
    branch->setAttr("weft.wave_uniform", b.getBoolAttr(true));
    b.setInsertionPointToStart(&branch.getThenRegion().front());
    IRMapping fastMapping;
    auto fast = cast<affine::AffineForOp>(b.clone(*loop, fastMapping));
    for (auto copy : copies) {
      auto fastCopy = cast<CopyOp>(fastMapping.lookup(copy.getOperation()));
      clearMask(fastCopy);
      if (alignedCopies.contains(copy)) {
        if (!fastCopy->hasAttr("alignment"))
          fastCopy->setAttr("alignment", b.getI64IntegerAttr(tileOriginAlignment(fastCopy.getDst()).guaranteed));
        fastCopy->setAttr("weft.dynamic_stride_alignment", b.getI64IntegerAttr(16));
      }
    }
    b.create<scf::YieldOp>(loop.getLoc(), fast.getResults());
    loop->moveBefore(&branch.getElseRegion().front(), branch.getElseRegion().front().end());
    for (StringRef name : {pipeline::loopPipelineHintAttr,
                           pipeline::loopBufferSlotsAttr}) loop->removeAttr(name);
    b.setInsertionPointToEnd(&branch.getElseRegion().front());
    b.create<scf::YieldOp>(loop.getLoc(), loop.getResults());
    for (OpOperand *use : uses)
      use->set(branch.getResult(cast<OpResult>(use->get()).getResultNumber()));
    ++versioned;
  }
  return versioned;
}

struct SpecializeBlockIOPass
    : PassWrapper<SpecializeBlockIOPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SpecializeBlockIOPass)
  SpecializeBlockIOPass() = default;
  SpecializeBlockIOPass(const SpecializeBlockIOPass &other) : PassWrapper(other) {}
  Option<bool> bypassZeroScoreAdd{*this, "bypass-zero-score-add", llvm::cl::init(false),
      llvm::cl::desc("Bypass proven +0 score masks, permitting signed-zero differences")};
  StringRef getArgument() const final { return "weft-specialize-block-io"; }
  StringRef getDescription() const final {
    return "Remove complete-tile IO masks and isolate checked tails before scheduling";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<WeftDialect, arith::ArithDialect, affine::AffineDialect,
                    memref::MemRefDialect, scf::SCFDialect>();
  }
  void runOnOperation() override {
    auto kernel = getOperation();
    if (failed(materializeCopyMasks(kernel))) return signalPassFailure();
    unsigned versioned = specializePipelineLoops(kernel);
    SmallVector<CopyOp> copies;
    SmallVector<MaskOp> scores;
    kernel.walk([&](CopyOp copy) { if (copy.getMask()) copies.push_back(copy); });
    kernel.walk([&](MaskOp mask) { scores.push_back(mask); });
    unsigned removed = 0, split = 0, folded = 0, bypassed = 0, padding = 0, partial = 0;
    for (auto copy : copies) {
      if (canOmitCopyMask(copy)) { clearMask(copy); ++removed; continue; }
      // A prefix already handles full and partial tiles with the same
      // descriptor. Splitting would hide sibling issues from AutoPipeline.
      if (copy->hasAttr("weft.tail_copy") || prefixAxis(copy)) continue;
      bool incomplete = cannotFillCopyTile(copy);
      OpBuilder b(copy);
      Value complete = fullCopyCondition(copy, b);
      if (!complete) continue;
      // Copies return an alias of their destination, never a fresh tile. Keep
      // that alias outside the branch to avoid inventing a layout conversion.
      if (copy.hasValueResult()) copy.getValueResult().replaceAllUsesWith(copy.getDst());
      auto branch = b.create<scf::IfOp>(copy.getLoc(), complete, true);
      branch->setAttr("weft.block_uniform", b.getBoolAttr(true));
      branch->setAttr("weft.wave_uniform", b.getBoolAttr(true));
      branch->setAttr("weft.full_tile_io", b.getUnitAttr());
      if (incomplete) {
        // Keep the alternative through shared-layout planning: deleting it
        // now can change the synchronous fallback's physical layout and make
        // its inverse addressing much more expensive. Fold after tiling.
        branch->setAttr("weft.incomplete_tile_io", b.getUnitAttr());
        ++partial;
      }
      b.setInsertionPointToStart(&branch.getThenRegion().front());
      auto fast = cast<CopyOp>(b.clone(*copy));
      clearMask(fast);
      copy->moveBefore(branch.getElseRegion().front().getTerminator());
      copy->setAttr("weft.tail_copy", b.getUnitAttr());
      ++split;
    }
    // Attach statically proven dynamic-stride alignments from kernel_signature
    // so non-loop and unversioned GM->SHM copies can enter async DMA, shared
    // memory planning, and matrix-load promotion without runtime loop guards.
    kernel.walk([&](CopyOp copy) {
      if (copy->hasAttr("weft.dynamic_stride_alignment")) return;
      auto dst = dyn_cast<MemRefType>(copy.getDst().getType());
      if (!dst || dst.getMemorySpaceAsInt() != 3) return;
      if (int64_t align = staticDynamicStrideAlignment(copy.getSrc()); align >= 4)
        copy->setAttr("weft.dynamic_stride_alignment",
                      OpBuilder(copy).getI64IntegerAttr(align));
    });
    bool bypass = bypassZeroScoreAdd && !mask_add_bypass::isProtected(kernel);
    for (auto mask : scores) {
      // The whole-mask proof needs the original comparison and may erase
      // the mask. Only simplify individual padding terms of surviving masks.
      if (foldScoreMask(mask, bypass, bypassed))
        ++folded;
      else
        padding += foldCompleteScorePadding(mask);
    }
    // Remove the now-unused pure mem_mask producers before pipeline analysis.
    SmallVector<MemMaskOp> dead;
    kernel.walk([&](MemMaskOp mask) { if (mask->use_empty()) dead.push_back(mask); });
    for (auto mask : dead) mask.erase();
    llvm::errs() << "Block IO specialization: masks-removed=" << removed
                 << ", pipeline-loops-versioned=" << versioned
                 << ", tail-branches=" << split << ", score-masks-folded=" << folded
                 << ", score-padding-folded=" << padding
                 << ", zero-score-adds-bypassed=" << bypassed << '\n';
    llvm::errs() << "Incomplete tile IO: " << partial << " full-copy alternatives proven unreachable\n";
  }
};
} // namespace

std::unique_ptr<Pass> createSpecializeBlockIOPass() {
  return std::make_unique<SpecializeBlockIOPass>();
}

void foldIncompleteTileIO(func::FuncOp kernel) {
  unsigned folded = 0;
  kernel.walk([&](scf::IfOp branch) {
    if (!branch->hasAttr("weft.incomplete_tile_io")) return;
    OpBuilder b(branch);
    branch.getConditionMutable().assign(b.create<arith::ConstantIntOp>(branch.getLoc(), 0, 1));
    branch->removeAttr("weft.incomplete_tile_io");
    ++folded;
  });
  llvm::errs() << "Incomplete tile IO: " << folded << " planned alternatives folded\n";
}

std::unique_ptr<Pass> createPeelMaskedLoopTailsPass() {
  return std::make_unique<PeelMaskedLoopTailsPass>();
}

LogicalResult lowerCheckedGlobalIO(func::FuncOp kernel) {
  SmallVector<MaskedIOScopeOp> scopes;
  kernel.walk([&](MaskedIOScopeOp scope) { scopes.push_back(scope); });
  bool legacy = kernel->hasAttr("weft.checked_global_io");
  if (scopes.empty() && (!legacy ||
      kernel->hasAttr("weft.checked_global_io_lowered"))) return success();
  SmallVector<Operation *> accesses;
  auto walk = kernel.walk([&](Operation *op) {
    if (isa<MemMaskOp, MaskedIOScopeOp>(op)) return WalkResult::advance();
    auto scope = op->getParentOfType<MaskedIOScopeOp>();
    if (!legacy && !scope) return WalkResult::advance();
    if (isa<AsyncCopyGmToShmOp>(op)) {
      op->emitError("checked global IO requires synchronous copies; DMA has no logical bounds contract");
      return WalkResult::interrupt();
    }
    Access a = getAccess(op);
    if (!a.buffer) {
      if (!isMemoryEffectFree(op) && llvm::any_of(op->getOperandTypes(), [](Type t) {
            auto memref = dyn_cast<MemRefType>(t);
            return memref && memref.getMemorySpaceAsInt() == 1;
          })) {
        op->emitError("unsupported global memory operation in checked global IO kernel");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    }
    auto type = cast<MemRefType>(a.buffer.getType());
    if (type.getMemorySpaceAsInt() != 1) return WalkResult::advance();
    // Unresolved aliases must still be diagnosed below, rather than silently
    // bypassing a mask because its root buffer has not been recovered.
    // Views must have been composed before this point. Checking a tile-shaped
    // alias would miss crossings into adjacent heads/batches.
    auto arg = dyn_cast<BlockArgument>(a.buffer);
    if (scope && (a.buffer != scope.getBuffer() || type.getRank() < 2 ||
        !scope.getMask().getDefiningOp<MemMaskOp>() ||
        bool(a.stored) == bool(scope.getOther()))) {
      op->emitError("masked IO scope does not match its global access");
      return WalkResult::interrupt();
    }
    Type valueType = a.stored ? a.stored.getType() : op->getResult(0).getType();
    auto vector = dyn_cast<VectorType>(valueType);
    if (!arg || arg.getOwner() != &kernel.getBody().front() ||
        (vector && (vector.getRank() != 1 || vector.isScalable()))) {
      op->emitError("checked global IO requires resolved kernel buffers and fixed rank-one vectors");
      return WalkResult::interrupt();
    }
    accesses.push_back(op);
    return WalkResult::advance();
  });
  if (walk.wasInterrupted()) return failure();
  for (Operation *op : accesses) {
    // Earlier guarded loads may feed this access. Refresh operands after RAUW
    // instead of retaining Values owned by an erased load.
    Access a = getAccess(op);
    OpBuilder b(a.op);
    Location loc = a.op->getLoc();
    auto scope = a.op->getParentOfType<MaskedIOScopeOp>();
    if (a.map) {
      SmallVector<Value> coordinates;
      for (unsigned d = 0; d < a.map.getNumResults(); ++d)
        coordinates.push_back(b.create<affine::AffineApplyOp>(
            loc, a.map.getSubMap({d}), a.indices));
      a.indices = std::move(coordinates);
    }
    Type valueType = a.stored ? a.stored.getType() : a.op->getResult(0).getType();
    Value result;
    if (auto vector = dyn_cast<VectorType>(valueType)) {
      // Keep native vector packets for fully valid rows. A packet straddling
      // the final axis is handled element by element, without issuing an OOB
      // vector load and trying to mask its result afterwards.
      int64_t width = vector.getDimSize(0);
      bool wholePacket = wholePacketValidity(a.buffer, a.indices, scope, width);
      Value valid = accessInBounds(b, loc, a.buffer, a.indices, scope, width);
      auto guard = b.create<scf::IfOp>(loc,
          a.stored ? TypeRange{} : TypeRange{valueType}, valid, true);
      {
        auto align = a.op->getAttrOfType<IntegerAttr>("weft.alignment");
        OpBuilder::InsertionGuard insertion(b);
        b.setInsertionPointToStart(&guard.getThenRegion().front());
        if (a.stored) {
          auto st = b.create<vector::StoreOp>(loc, a.stored, a.buffer, a.indices);
          if (align) st->setAttr("weft.alignment", align);
        } else {
          auto ld = b.create<vector::LoadOp>(loc, vector, a.buffer, a.indices);
          if (align) ld->setAttr("weft.alignment", align);
          b.create<scf::YieldOp>(loc, ld.getResult());
        }
        b.setInsertionPointToStart(&guard.getElseRegion().front());
        Value packet;
        if (!a.stored) {
          if (wholePacket && scope)
            packet = b.create<vector::BroadcastOp>(loc, vector, scope.getOther());
          else packet = b.create<arith::ConstantOp>(loc, b.getZeroAttr(vector));
        }
        for (int64_t lane = 0; !wholePacket && lane < width; ++lane) {
          auto indices = a.indices;
          Value offset = b.create<arith::ConstantIndexOp>(loc, lane);
          indices.back() = b.create<arith::AddIOp>(loc, indices.back(), offset);
          Value scalar;
          if (a.stored) scalar = b.create<vector::ExtractOp>(loc, a.stored, lane);
          Value value = checkedScalar(b, loc, a.buffer, indices, scalar, scope);
          if (!a.stored) packet = b.create<vector::InsertOp>(loc, value, packet, lane);
        }
        if (!a.stored) b.create<scf::YieldOp>(loc, packet);
      }
      if (!a.stored) result = guard.getResult(0);
    } else result = checkedScalar(b, loc, a.buffer, a.indices, a.stored, scope);
    if (result) a.op->getResult(0).replaceAllUsesWith(result);
    a.op->erase();
  }
  for (auto scope : llvm::reverse(scopes)) {
    Block &body = scope.getBody().front();
    body.getTerminator()->erase();
    scope->getBlock()->getOperations().splice(scope->getIterator(), body.getOperations());
    scope.erase();
  }
  SmallVector<MemMaskOp> dead;
  kernel.walk([&](MemMaskOp mask) { if (mask->use_empty()) dead.push_back(mask); });
  for (auto mask : dead) mask.erase();
  kernel->setAttr("weft.checked_global_io_lowered", UnitAttr::get(kernel.getContext()));
  return success();
}
} // namespace mlir::weft
