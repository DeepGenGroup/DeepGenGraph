// Gate barrier-free ThreadIR compute segments whose observable effects are
// proven to be restricted to a prefix of warps (warpId < activeWarps).
//
// This covers both:
//   1. Replicated short-M tail layouts (block_layout = {1, 1}) whose stores and
//      LDS handoffs are already guarded by warpId < 1 (e.g. SwinV2 16-row tail).
//   2. Statically masked peeled M-tail loops where row bounds statically prove
//      that trailing warps contain only out-of-bounds rows.
//
// Workgroup-cooperative copies (weft.async_copy_gm_to_shm, 256-thread LDS
// stores) and workgroup barriers (gpu.barrier, weft.wait_buffer_ready) always
// require all warps and remain outside any warp-gated scf.if.
#include "Conversion/ConvertToLLVM/Passes.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "ThreadScheduleUtils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

namespace mlir::weft {
namespace {

struct WarpGeometry {
  int64_t totalThreads = 0;
  int64_t warpSize = 0;
  int64_t totalWarps = 0;
};

std::optional<WarpGeometry> getWarpGeometry(func::FuncOp func) {
  auto threadsAttr = func->getAttrOfType<IntegerAttr>("thread_num");
  if (!threadsAttr || threadsAttr.getInt() <= 0) return std::nullopt;
  int64_t totalThreads = threadsAttr.getInt();

  int64_t warpSize = 0;
  if (auto warps = func->getAttrOfType<DenseI64ArrayAttr>("weft.block_warps");
      warps && warps.size() == 2 && warps[0] > 0 && warps[1] > 0) {
    int64_t count = warps[0] * warps[1];
    if (totalThreads % count == 0) {
      int64_t ws = totalThreads / count;
      if (ws == 32 || ws == 64) warpSize = ws;
    }
  }
  if (warpSize == 0 && totalThreads % 64 == 0) warpSize = 64;
  if (warpSize == 0) return std::nullopt;

  int64_t totalWarps = totalThreads / warpSize;
  if (totalWarps <= 1) return std::nullopt;
  return WarpGeometry{totalThreads, warpSize, totalWarps};
}

int64_t floorDiv(int64_t a, int64_t b) {
  int64_t q = a / b;
  int64_t r = a % b;
  if (r != 0 && ((r < 0) != (b < 0))) --q;
  return q;
}

int64_t ceilDiv(int64_t a, int64_t b) {
  int64_t q = a / b;
  int64_t r = a % b;
  if (r != 0 && ((r > 0) == (b > 0))) ++q;
  return q;
}

int64_t euclideanMod(int64_t a, int64_t b) {
  int64_t r = a % b;
  if (r < 0) r += (b > 0 ? b : -b);
  return r;
}

std::optional<int64_t> evalAffineExpr(AffineExpr expr,
                                      ArrayRef<int64_t> dims,
                                      ArrayRef<int64_t> syms) {
  if (auto c = dyn_cast<AffineConstantExpr>(expr)) return c.getValue();
  if (auto d = dyn_cast<AffineDimExpr>(expr)) {
    if (d.getPosition() >= dims.size()) return std::nullopt;
    return dims[d.getPosition()];
  }
  if (auto s = dyn_cast<AffineSymbolExpr>(expr)) {
    if (s.getPosition() >= syms.size()) return std::nullopt;
    return syms[s.getPosition()];
  }
  auto bin = dyn_cast<AffineBinaryOpExpr>(expr);
  if (!bin) return std::nullopt;
  auto lhs = evalAffineExpr(bin.getLHS(), dims, syms);
  auto rhs = evalAffineExpr(bin.getRHS(), dims, syms);
  if (!lhs || !rhs) return std::nullopt;
  switch (bin.getKind()) {
  case AffineExprKind::Add:
    return *lhs + *rhs;
  case AffineExprKind::Mul:
    return *lhs * *rhs;
  case AffineExprKind::FloorDiv:
    if (*rhs == 0) return std::nullopt;
    return floorDiv(*lhs, *rhs);
  case AffineExprKind::CeilDiv:
    if (*rhs == 0) return std::nullopt;
    return ceilDiv(*lhs, *rhs);
  case AffineExprKind::Mod:
    if (*rhs == 0) return std::nullopt;
    return euclideanMod(*lhs, *rhs);
  default:
    return std::nullopt;
  }
}

bool evalCmpI(arith::CmpIPredicate pred, int64_t lhs, int64_t rhs) {
  uint64_t ul = static_cast<uint64_t>(lhs);
  uint64_t ur = static_cast<uint64_t>(rhs);
  switch (pred) {
  case arith::CmpIPredicate::eq: return lhs == rhs;
  case arith::CmpIPredicate::ne: return lhs != rhs;
  case arith::CmpIPredicate::slt: return lhs < rhs;
  case arith::CmpIPredicate::sle: return lhs <= rhs;
  case arith::CmpIPredicate::sgt: return lhs > rhs;
  case arith::CmpIPredicate::sge: return lhs >= rhs;
  case arith::CmpIPredicate::ult: return ul < ur;
  case arith::CmpIPredicate::ule: return ul <= ur;
  case arith::CmpIPredicate::ugt: return ul > ur;
  case arith::CmpIPredicate::uge: return ul >= ur;
  }
  return false;
}

class WarpPredicateAnalyzer {
public:
  explicit WarpPredicateAnalyzer(WarpGeometry geom) : geom(geom) {}

  // Upper bound K in [0, totalWarps] such that cond == true implies
  // warpId (tid_x / warpSize) < K.
  int64_t proveMaxActiveWarps(Value cond, unsigned depth = 0) {
    if (depth > 32) return geom.totalWarps;
    if (auto it = maxWarpsCache.find(cond); it != maxWarpsCache.end())
      return it->second;

    int64_t result = geom.totalWarps;
    APInt cst;
    if (matchPattern(cond, m_ConstantInt(&cst))) {
      result = cst.isZero() ? 0 : geom.totalWarps;
    } else if (auto andOp = cond.getDefiningOp<arith::AndIOp>()) {
      result = std::min(proveMaxActiveWarps(andOp.getLhs(), depth + 1),
                        proveMaxActiveWarps(andOp.getRhs(), depth + 1));
    } else if (auto orOp = cond.getDefiningOp<arith::OrIOp>()) {
      result = std::max(proveMaxActiveWarps(orOp.getLhs(), depth + 1),
                        proveMaxActiveWarps(orOp.getRhs(), depth + 1));
    } else if (auto sel = cond.getDefiningOp<arith::SelectOp>()) {
      APInt falseCst;
      if (matchPattern(sel.getFalseValue(), m_ConstantInt(&falseCst)) &&
          falseCst.isZero()) {
        result = std::min(proveMaxActiveWarps(sel.getCondition(), depth + 1),
                          proveMaxActiveWarps(sel.getTrueValue(), depth + 1));
      } else {
        result = std::max(proveMaxActiveWarps(sel.getTrueValue(), depth + 1),
                          proveMaxActiveWarps(sel.getFalseValue(), depth + 1));
      }
    } else if (auto cmp = cond.getDefiningOp<arith::CmpIOp>()) {
      if (evalTidExpr(cmp.getLhs(), 0).has_value() &&
          evalTidExpr(cmp.getRhs(), 0).has_value()) {
        int64_t maxActive = 0;
        for (int64_t w = geom.totalWarps - 1; w >= 0; --w) {
          bool anyTrue = false;
          for (int64_t lane = 0; lane < geom.warpSize; ++lane) {
            int64_t tid = w * geom.warpSize + lane;
            auto a = evalTidExpr(cmp.getLhs(), tid);
            auto b = evalTidExpr(cmp.getRhs(), tid);
            if (!a || !b) {
              maxActive = geom.totalWarps;
              anyTrue = true;
              break;
            }
            if (evalCmpI(cmp.getPredicate(), *a, *b)) {
              anyTrue = true;
              break;
            }
          }
          if (anyTrue) {
            maxActive = std::max(maxActive, w + 1);
            break;
          }
        }
        result = maxActive;
      }
    }
    maxWarpsCache[cond] = result;
    return result;
  }

  // Returns true iff cond is proven to evaluate to true for every thread with
  // tid_x < activeWarps * warpSize.
  bool isAlwaysTrueForActiveWarps(Value cond, int64_t activeWarps,
                                  unsigned depth = 0) {
    if (depth > 32 || activeWarps <= 0) return false;
    APInt cst;
    if (matchPattern(cond, m_ConstantInt(&cst))) return !cst.isZero();
    if (auto andOp = cond.getDefiningOp<arith::AndIOp>())
      return isAlwaysTrueForActiveWarps(andOp.getLhs(), activeWarps, depth + 1) &&
             isAlwaysTrueForActiveWarps(andOp.getRhs(), activeWarps, depth + 1);
    if (auto orOp = cond.getDefiningOp<arith::OrIOp>())
      return isAlwaysTrueForActiveWarps(orOp.getLhs(), activeWarps, depth + 1) ||
             isAlwaysTrueForActiveWarps(orOp.getRhs(), activeWarps, depth + 1);
    auto cmp = cond.getDefiningOp<arith::CmpIOp>();
    if (!cmp) return false;
    if (!evalTidExpr(cmp.getLhs(), 0).has_value() ||
        !evalTidExpr(cmp.getRhs(), 0).has_value())
      return false;
    int64_t limit = activeWarps * geom.warpSize;
    for (int64_t tid = 0; tid < limit; ++tid) {
      auto a = evalTidExpr(cmp.getLhs(), tid);
      auto b = evalTidExpr(cmp.getRhs(), tid);
      if (!a || !b || !evalCmpI(cmp.getPredicate(), *a, *b)) return false;
    }
    return true;
  }

private:
  std::optional<int64_t> evalTidExpr(Value v, int64_t tid, unsigned depth = 0) {
    if (depth > 32) return std::nullopt;
    APInt cst;
    if (matchPattern(v, m_ConstantInt(&cst))) return cst.getSExtValue();
    Operation *op = v.getDefiningOp();
    if (!op) return std::nullopt;
    if (auto tidOp = dyn_cast<gpu::ThreadIdOp>(op)) {
      if (tidOp.getDimension() == gpu::Dimension::x) return tid;
      if (auto range = tidOp->getAttrOfType<IntegerAttr>("range");
          range && range.getInt() == 1)
        return 0;
      return std::nullopt;
    }
    if (auto apply = dyn_cast<affine::AffineApplyOp>(op)) {
      AffineMap map = apply.getAffineMap();
      if (map.getNumResults() != 1) return std::nullopt;
      SmallVector<int64_t> dims, syms;
      dims.reserve(map.getNumDims());
      syms.reserve(map.getNumSymbols());
      for (unsigned i = 0; i < map.getNumDims(); ++i) {
        auto val = evalTidExpr(apply.getOperand(i), tid, depth + 1);
        if (!val) return std::nullopt;
        dims.push_back(*val);
      }
      for (unsigned i = 0; i < map.getNumSymbols(); ++i) {
        auto val = evalTidExpr(apply.getOperand(map.getNumDims() + i), tid, depth + 1);
        if (!val) return std::nullopt;
        syms.push_back(*val);
      }
      return evalAffineExpr(map.getResult(0), dims, syms);
    }
    if (auto cast = dyn_cast<arith::IndexCastOp>(op))
      return evalTidExpr(cast.getIn(), tid, depth + 1);
    if (auto ext = dyn_cast<arith::ExtUIOp>(op))
      return evalTidExpr(ext.getIn(), tid, depth + 1);
    if (auto ext = dyn_cast<arith::ExtSIOp>(op))
      return evalTidExpr(ext.getIn(), tid, depth + 1);
    if (auto add = dyn_cast<arith::AddIOp>(op)) {
      auto a = evalTidExpr(add.getLhs(), tid, depth + 1);
      auto b = evalTidExpr(add.getRhs(), tid, depth + 1);
      return (a && b) ? std::optional<int64_t>(*a + *b) : std::nullopt;
    }
    if (auto sub = dyn_cast<arith::SubIOp>(op)) {
      auto a = evalTidExpr(sub.getLhs(), tid, depth + 1);
      auto b = evalTidExpr(sub.getRhs(), tid, depth + 1);
      return (a && b) ? std::optional<int64_t>(*a - *b) : std::nullopt;
    }
    if (auto mul = dyn_cast<arith::MulIOp>(op)) {
      auto a = evalTidExpr(mul.getLhs(), tid, depth + 1);
      auto b = evalTidExpr(mul.getRhs(), tid, depth + 1);
      return (a && b) ? std::optional<int64_t>(*a * *b) : std::nullopt;
    }
    if (auto div = dyn_cast<arith::DivUIOp>(op)) {
      auto a = evalTidExpr(div.getLhs(), tid, depth + 1);
      auto b = evalTidExpr(div.getRhs(), tid, depth + 1);
      if (!a || !b || *a < 0 || *b <= 0) return std::nullopt;
      return static_cast<int64_t>(static_cast<uint64_t>(*a) / static_cast<uint64_t>(*b));
    }
    if (auto div = dyn_cast<arith::DivSIOp>(op)) {
      auto a = evalTidExpr(div.getLhs(), tid, depth + 1);
      auto b = evalTidExpr(div.getRhs(), tid, depth + 1);
      if (!a || !b || *b == 0 || (*a == std::numeric_limits<int64_t>::min() && *b == -1))
        return std::nullopt;
      return *a / *b;
    }
    if (auto rem = dyn_cast<arith::RemUIOp>(op)) {
      auto a = evalTidExpr(rem.getLhs(), tid, depth + 1);
      auto b = evalTidExpr(rem.getRhs(), tid, depth + 1);
      if (!a || !b || *a < 0 || *b <= 0) return std::nullopt;
      return static_cast<int64_t>(static_cast<uint64_t>(*a) % static_cast<uint64_t>(*b));
    }
    if (auto andOp = dyn_cast<arith::AndIOp>(op)) {
      auto a = evalTidExpr(andOp.getLhs(), tid, depth + 1);
      auto b = evalTidExpr(andOp.getRhs(), tid, depth + 1);
      return (a && b) ? std::optional<int64_t>(*a & *b) : std::nullopt;
    }
    if (auto orOp = dyn_cast<arith::OrIOp>(op)) {
      auto a = evalTidExpr(orOp.getLhs(), tid, depth + 1);
      auto b = evalTidExpr(orOp.getRhs(), tid, depth + 1);
      return (a && b) ? std::optional<int64_t>(*a | *b) : std::nullopt;
    }
    if (auto shr = dyn_cast<arith::ShRUIOp>(op)) {
      auto a = evalTidExpr(shr.getLhs(), tid, depth + 1);
      auto b = evalTidExpr(shr.getRhs(), tid, depth + 1);
      if (!a || !b || *a < 0 || *b < 0 || *b >= 64) return std::nullopt;
      return static_cast<int64_t>(static_cast<uint64_t>(*a) >> *b);
    }
    if (auto shl = dyn_cast<arith::ShLIOp>(op)) {
      auto a = evalTidExpr(shl.getLhs(), tid, depth + 1);
      auto b = evalTidExpr(shl.getRhs(), tid, depth + 1);
      if (!a || !b || *b < 0 || *b >= 63) return std::nullopt;
      return static_cast<int64_t>(static_cast<uint64_t>(*a) << *b);
    }
    return std::nullopt;
  }

  WarpGeometry geom;
  DenseMap<Value, int64_t> maxWarpsCache;
};

bool isWorkgroupSyncOrCollective(Operation *op) {
  return isa<gpu::BarrierOp, SyncThreadsInBlockOp, AsyncCopyGmToShmOp,
             WaitBufferReadyOp, GemmWaitOp>(op);
}

bool isStoreOp(Operation *op) {
  return isa<memref::StoreOp, vector::StoreOp, affine::AffineStoreOp>(op);
}

bool isLoadOp(Operation *op) {
  return isa<LDSLoadOp, ReadMatrixFromShmOp, memref::LoadOp, vector::LoadOp,
             affine::AffineLoadOp>(op);
}

bool producesNonRegisterValue(Operation *op) {
  return llvm::any_of(op->getResultTypes(), [](Type t) {
    return !(t.isIntOrIndexOrFloat() || isa<VectorType>(t));
  });
}

bool isGateableValueOp(Operation *op) {
  if (op->getNumRegions() != 0 || isa<CallOpInterface>(op)) return false;
  if (isWorkgroupSyncOrCollective(op) || isStoreOp(op)) return false;
  if (producesNonRegisterValue(op)) return false;
  if (thread_schedule::pure(op) ||
      thread_schedule::mma(op, /*allowShapeAliases=*/true) ||
      isa<gpu::ShuffleOp, SchedBarrierOp, ub::PoisonOp, LLVM::FreezeOp,
          gpu::ThreadIdOp, gpu::BlockIdOp, gpu::BlockDimOp, gpu::GridDimOp>(op) ||
      isLoadOp(op))
    return true;
  // Pure arithmetic/vector/affine/math/memref.dim ops that are memory-effect-free.
  return isMemoryEffectFree(op) &&
         !op->hasTrait<OpTrait::IsTerminator>() &&
         op->getNumSuccessors() == 0;
}

bool isPureNonTrappingRegisterOp(Operation *op) {
  if (op->getNumRegions() != 0) return false;
  if (isa<vector::ExtractOp, vector::FromElementsOp, vector::InsertOp,
          vector::BroadcastOp, vector::ShapeCastOp, vector::BitCastOp,
          vector::ShuffleOp, arith::AddFOp, arith::SubFOp, arith::MulFOp,
          arith::MaximumFOp, arith::MinimumFOp, arith::TruncFOp, arith::ExtFOp,
          arith::NegFOp, LLVM::FreezeOp>(op))
    return true;
  return false;
}

bool isHoistableScalarSetup(Operation *op) {
  if (op->getNumRegions() != 0 || op->getNumResults() != 1) return false;
  Type t = op->getResult(0).getType();
  if (!t.isIntOrIndex()) return false;
  return isa<arith::ConstantOp, arith::CmpIOp, arith::AndIOp, arith::OrIOp,
             arith::XOrIOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
             arith::IndexCastOp, affine::AffineApplyOp, memref::DimOp>(op);
}

bool isHeavyOrSubstantialOp(Operation *op, int64_t targetWarps,
                            WarpPredicateAnalyzer &pred,
                            unsigned &mmaCount, unsigned &heavyMathCount,
                            unsigned &shuffleCount, unsigned &loadCount,
                            unsigned &fpArithCount) {
  if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
    if (pred.proveMaxActiveWarps(ifOp.getCondition()) <= targetWarps &&
        ifOp.getElseRegion().empty())
      return false;
    bool found = false;
    ifOp.walk([&](Operation *nested) {
      if (nested == op) return;
      if (isHeavyOrSubstantialOp(nested, targetWarps, pred, mmaCount,
                                 heavyMathCount, shuffleCount, loadCount,
                                 fpArithCount))
        found = true;
    });
    return found;
  }
  if (thread_schedule::mma(op, /*allowShapeAliases=*/true)) {
    ++mmaCount;
    return true;
  }
  if (isa<math::Exp2Op, math::Log2Op, math::RsqrtOp, PhiloxRand4xOp,
          arith::DivFOp>(op)) {
    ++heavyMathCount;
    return true;
  }
  if (isa<gpu::ShuffleOp>(op)) {
    ++shuffleCount;
    return true;
  }
  if (isLoadOp(op)) {
    ++loadCount;
    return true;
  }
  if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::MaximumFOp,
          arith::MinimumFOp, arith::TruncFOp, arith::ExtFOp>(op)) {
    ++fpArithCount;
    return true;
  }
  return false;
}

bool isWorthGating(ArrayRef<Operation *> ops, int64_t targetWarps,
                   WarpPredicateAnalyzer &pred) {
  if (ops.empty()) return false;
  if (ops.size() == 1) {
    if (auto ifOp = dyn_cast<scf::IfOp>(ops[0]);
        ifOp && ifOp.getElseRegion().empty() &&
        pred.proveMaxActiveWarps(ifOp.getCondition()) <= targetWarps)
      return false;
  }
  unsigned mmaCount = 0, heavyMathCount = 0, shuffleCount = 0, loadCount = 0,
           fpArithCount = 0;
  for (Operation *op : ops)
    isHeavyOrSubstantialOp(op, targetWarps, pred, mmaCount, heavyMathCount,
                           shuffleCount, loadCount, fpArithCount);
  return mmaCount > 0 || heavyMathCount > 0 || shuffleCount >= 2 ||
         loadCount >= 2 || fpArithCount >= 8;
}

struct ThreadGateInactiveWarpsPass
    : PassWrapper<ThreadGateInactiveWarpsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ThreadGateInactiveWarpsPass)
  StringRef getArgument() const final { return "weft-thread-gate-inactive-warps"; }
  StringRef getDescription() const final {
    return "Gate barrier-free ThreadIR compute segments to proven active warps";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<WeftDialect, affine::AffineDialect, arith::ArithDialect,
                    gpu::GPUDialect, scf::SCFDialect, ub::UBDialect>();
  }

  void runOnOperation() final {
    func::FuncOp func = getOperation();
    if (func.isExternal() || !llvm::hasSingleElement(func.getBody()) ||
        thread_schedule::protectedFunction(func))
      return;

    auto geomOpt = getWarpGeometry(func);
    if (!geomOpt) return;
    WarpGeometry geom = *geomOpt;
    WarpPredicateAnalyzer pred(geom);

    // Phase 1: Seed intrinsic active-warp requirements from environment guards
    // and side effects across the whole function.
    DenseMap<Operation *, int64_t> opReq;
    DenseMap<Value, int64_t> valReq;
    DenseMap<Operation *, int64_t> opEnvWarps;
    SmallVector<Operation *> allOps;

    auto bumpOp = [&](Operation *op, int64_t w) -> bool {
      auto &cur = opReq[op];
      if (w > cur) {
        cur = w;
        return true;
      }
      return false;
    };
    auto bumpVal = [&](Value v, int64_t w) -> bool {
      auto &cur = valReq[v];
      if (w > cur) {
        cur = w;
        return true;
      }
      return false;
    };

    std::function<void(Block &, int64_t)> seedBlock = [&](Block &block, int64_t envWarps) {
      for (Operation &op : block) {
        allOps.push_back(&op);
        opEnvWarps[&op] = envWarps;
        if (isa<func::ReturnOp, affine::AffineYieldOp, scf::YieldOp>(&op)) {
          continue;
        }
        if (auto ifOp = dyn_cast<scf::IfOp>(&op)) {
          int64_t thenEnv = std::min(envWarps, pred.proveMaxActiveWarps(ifOp.getCondition()));
          seedBlock(ifOp.getThenRegion().front(), thenEnv);
          if (!ifOp.getElseRegion().empty())
            seedBlock(ifOp.getElseRegion().front(), envWarps);
          if (producesNonRegisterValue(&op))
            bumpOp(&op, geom.totalWarps);
          continue;
        }
        if (auto forOp = dyn_cast<affine::AffineForOp>(&op)) {
          seedBlock(*forOp.getBody(), envWarps);
          bumpOp(&op, geom.totalWarps);
          continue;
        }
        if (auto forOp = dyn_cast<scf::ForOp>(&op)) {
          seedBlock(*forOp.getBody(), envWarps);
          bumpOp(&op, geom.totalWarps);
          continue;
        }
        if (isWorkgroupSyncOrCollective(&op)) {
          bumpOp(&op, geom.totalWarps);
        } else if (isStoreOp(&op)) {
          bumpOp(&op, envWarps);
        } else if (!isGateableValueOp(&op)) {
          bumpOp(&op, geom.totalWarps);
        }
      }
    };
    seedBlock(func.front(), geom.totalWarps);

    // Phase 2: Backward fixed-point propagation of required active warps.
    bool changed = true;
    while (changed) {
      changed = false;
      for (Operation *op : llvm::reverse(allOps)) {
        if (isa<func::ReturnOp, affine::AffineYieldOp, scf::YieldOp>(op))
          continue;

        if (auto ifOp = dyn_cast<scf::IfOp>(op)) {
          int64_t r = opReq.lookup(op);
          for (Value res : ifOp.getResults())
            r = std::max(r, valReq.lookup(res));
          for (Operation &inner : ifOp.getThenRegion().front().without_terminator()) {
            if (isWorkgroupSyncOrCollective(&inner) || isStoreOp(&inner) ||
                isa<scf::IfOp, affine::AffineForOp, scf::ForOp>(&inner) ||
                !isGateableValueOp(&inner))
              r = std::max(r, opReq.lookup(&inner));
          }
          if (!ifOp.getElseRegion().empty()) {
            for (Operation &inner : ifOp.getElseRegion().front().without_terminator()) {
              if (isWorkgroupSyncOrCollective(&inner) || isStoreOp(&inner) ||
                  isa<scf::IfOp, affine::AffineForOp, scf::ForOp>(&inner) ||
                  !isGateableValueOp(&inner))
                r = std::max(r, opReq.lookup(&inner));
            }
          }
          changed |= bumpOp(op, r);
          changed |= bumpVal(ifOp.getCondition(), r);
          auto thenYield = cast<scf::YieldOp>(ifOp.getThenRegion().front().getTerminator());
          for (auto [i, res] : llvm::enumerate(ifOp.getResults())) {
            int64_t rv = valReq.lookup(res);
            changed |= bumpVal(thenYield.getOperand(i), rv);
            if (!ifOp.getElseRegion().empty()) {
              auto elseYield = cast<scf::YieldOp>(ifOp.getElseRegion().front().getTerminator());
              changed |= bumpVal(elseYield.getOperand(i), rv);
            }
          }
          continue;
        }

        if (auto forOp = dyn_cast<affine::AffineForOp>(op)) {
          auto yield = cast<affine::AffineYieldOp>(forOp.getBody()->getTerminator());
          for (unsigned i = 0; i < forOp.getNumResults(); ++i) {
            int64_t r = std::max({valReq.lookup(forOp.getResult(i)),
                                  valReq.lookup(forOp.getRegionIterArgs()[i]),
                                  valReq.lookup(yield.getOperand(i))});
            changed |= bumpVal(forOp.getResult(i), r);
            changed |= bumpVal(forOp.getRegionIterArgs()[i], r);
            changed |= bumpVal(yield.getOperand(i), r);
            changed |= bumpVal(forOp.getInits()[i], r);
          }
          int64_t ctrlReq = opReq.lookup(op);
          for (Value bound : forOp.getControlOperands())
            changed |= bumpVal(bound, ctrlReq);
          continue;
        }

        if (auto forOp = dyn_cast<scf::ForOp>(op)) {
          auto yield = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
          for (unsigned i = 0; i < forOp.getNumResults(); ++i) {
            int64_t r = std::max({valReq.lookup(forOp.getResult(i)),
                                  valReq.lookup(forOp.getRegionIterArgs()[i]),
                                  valReq.lookup(yield.getOperand(i))});
            changed |= bumpVal(forOp.getResult(i), r);
            changed |= bumpVal(forOp.getRegionIterArgs()[i], r);
            changed |= bumpVal(yield.getOperand(i), r);
            changed |= bumpVal(forOp.getInitArgs()[i], r);
          }
          int64_t ctrlReq = opReq.lookup(op);
          changed |= bumpVal(forOp.getLowerBound(), ctrlReq);
          changed |= bumpVal(forOp.getUpperBound(), ctrlReq);
          changed |= bumpVal(forOp.getStep(), ctrlReq);
          continue;
        }

        int64_t r = opReq.lookup(op);
        for (Value res : op->getResults())
          r = std::max(r, valReq.lookup(res));
        changed |= bumpOp(op, r);
        for (Value operand : op->getOperands())
          changed |= bumpVal(operand, r);
      }
    }

    // Collect candidate top-level blocks (function body and loop bodies).
    SmallVector<Block *> targetBlocks;
    targetBlocks.push_back(&func.front());
    func.walk([&](Operation *op) {
      if (auto forOp = dyn_cast<affine::AffineForOp>(op))
        targetBlocks.push_back(forOp.getBody());
      else if (auto forOp = dyn_cast<scf::ForOp>(op))
        targetBlocks.push_back(forOp.getBody());
    });

    // Phase 3: Identify contiguous runs of ops with 0 < opReq < totalWarps
    // inside each target block, plan gating, and rewrite.
    struct PlannedRun {
      Block *block;
      int64_t activeWarps;
      SmallVector<Operation *> ops;
    };
    SmallVector<PlannedRun> plannedRuns;
    DenseMap<Operation *, int64_t> gatedOpWarps;

    for (Block *block : targetBlocks) {
      SmallVector<Operation *> currentOps;
      int64_t currentK = 0;

      auto flushRun = [&]() {
        // Trim leading and trailing sched_barriers / zero-req ops.
        while (!currentOps.empty() &&
               (isa<SchedBarrierOp>(currentOps.front()) ||
                opReq.lookup(currentOps.front()) == 0))
          currentOps.erase(currentOps.begin());
        while (!currentOps.empty() &&
               (isa<SchedBarrierOp>(currentOps.back()) ||
                opReq.lookup(currentOps.back()) == 0))
          currentOps.pop_back();
        if (currentK > 0 && currentK < geom.totalWarps &&
            isWorthGating(currentOps, currentK, pred)) {
          for (Operation *op : currentOps) gatedOpWarps[op] = currentK;
          plannedRuns.push_back({block, currentK, currentOps});
        }
        currentOps.clear();
        currentK = 0;
      };

      for (Operation &op : block->without_terminator()) {
        int64_t r = opReq.lookup(&op);
        if (isa<SchedBarrierOp>(&op)) {
          if (!currentOps.empty()) currentOps.push_back(&op);
          continue;
        }
        if (r == 0) {
          // Dead pure op (no observed uses): keep inside an open run only if
          // it is gateable; otherwise break.
          if (!currentOps.empty() && isGateableValueOp(&op))
            currentOps.push_back(&op);
          else
            flushRun();
          continue;
        }
        if (r >= geom.totalWarps || producesNonRegisterValue(&op) ||
            isa<affine::AffineForOp, scf::ForOp>(&op)) {
          flushRun();
          continue;
        }
        if (!currentOps.empty() && r != currentK) {
          flushRun();
        }
        currentK = r;
        currentOps.push_back(&op);
      }
      flushRun();
    }

    if (plannedRuns.empty()) return;

    // Locate or create tid_x at function entry, ensure it is never moved inside
    // any gated run, and pre-materialize all needed warpId < k predicates at
    // function entry so they dominate every planned run (even if a run begins
    // at the first operation of the entry block).
    OpBuilder entryBuilder(&func.front(), func.front().begin());
    Operation *tidXOp = nullptr;
    for (Operation &op : func.front()) {
      if (auto tid = dyn_cast<gpu::ThreadIdOp>(&op);
          tid && tid.getDimension() == gpu::Dimension::x) {
        tidXOp = &op;
        break;
      }
    }
    if (!tidXOp) {
      auto tid = entryBuilder.create<gpu::ThreadIdOp>(func.getLoc(), gpu::Dimension::x);
      tid->setAttr("range", entryBuilder.getIndexAttr(geom.totalThreads));
      tidXOp = tid.getOperation();
    } else {
      tidXOp->moveBefore(&func.front(), func.front().begin());
    }
    Value tidX = tidXOp->getResult(0);
    entryBuilder.setInsertionPointAfter(tidXOp);

    // Strip tidXOp from any planned run so it always stays at function entry.
    gatedOpWarps.erase(tidXOp);
    for (auto &run : plannedRuns) {
      llvm::erase(run.ops, tidXOp);
    }

    Value warpId;
    DenseMap<int64_t, Value> warpConds;
    auto getWarpCond = [&](int64_t activeWarps) -> Value {
      if (auto it = warpConds.find(activeWarps); it != warpConds.end())
        return it->second;
      if (!warpId) {
        MLIRContext *ctx = func.getContext();
        AffineExpr s0 = getAffineSymbolExpr(0, ctx);
        AffineMap map = AffineMap::get(0, 1, s0.floorDiv(geom.warpSize), ctx);
        warpId = entryBuilder.create<affine::AffineApplyOp>(func.getLoc(), map, ValueRange{tidX});
      }
      Value kConst = entryBuilder.create<arith::ConstantIndexOp>(func.getLoc(), activeWarps);
      Value cond = entryBuilder.create<arith::CmpIOp>(
          func.getLoc(), arith::CmpIPredicate::ult, warpId, kConst);
      warpConds[activeWarps] = cond;
      return cond;
    };
    for (const auto &run : plannedRuns) {
      if (!run.ops.empty()) getWarpCond(run.activeWarps);
    }

    unsigned gatedRegions = 0;
    unsigned gatedMMAs = 0;

    for (auto &run : plannedRuns) {
      DenseSet<Operation *> runSet(run.ops.begin(), run.ops.end());

      // Hoist pure integer/index/boolean setup ops that have outside uses and
      // whose operands are all available outside the run so we never yield
      // conditions/addresses out of the gated region.
      SmallVector<Operation *> hoisted;
      bool hoistedAny = true;
      while (hoistedAny) {
        hoistedAny = false;
        SmallVector<Operation *> remaining;
        remaining.reserve(run.ops.size());
        for (Operation *op : run.ops) {
          bool usedOutside = llvm::any_of(op->getUsers(), [&](Operation *u) {
            return !runSet.contains(u);
          });
          bool operandsOutside = llvm::all_of(op->getOperands(), [&](Value v) {
            Operation *def = v.getDefiningOp();
            return !def || !runSet.contains(def);
          });
          if (usedOutside && operandsOutside && isHoistableScalarSetup(op)) {
            hoisted.push_back(op);
            runSet.erase(op);
            gatedOpWarps.erase(op);
            hoistedAny = true;
          } else {
            remaining.push_back(op);
          }
        }
        run.ops = std::move(remaining);
      }

      if (run.ops.empty() || !isWorthGating(run.ops, run.activeWarps, pred))
        continue;

      // Move hoisted scalar setup ops right before the first op of the run.
      Operation *anchor = run.ops.front();
      for (Operation *op : hoisted) op->moveBefore(anchor);

      // Collect live-out values defined inside run and used outside run.
      SmallVector<Value> liveOuts;
      SmallVector<Type> resultTypes;
      bool unsafeLiveOut = false;

      for (Operation *op : run.ops) {
        for (Value res : op->getResults()) {
          bool usedOutside = false;
          for (Operation *user : res.getUsers()) {
            // Walk up to the direct child of run.block (or enclosing region).
            Operation *topUser = user;
            while (topUser && topUser->getBlock() != run.block)
              topUser = topUser->getParentOp();
            if (topUser && runSet.contains(topUser)) continue;
            usedOutside = true;

            // Verify every outside user either runs only for warps < run.activeWarps
            // or is a pure non-trapping register op / yield.
            bool userGated = topUser &&
                gatedOpWarps.contains(topUser) &&
                gatedOpWarps.lookup(topUser) <= run.activeWarps;
            bool userUnderTightEnv = opEnvWarps.contains(user) &&
                opEnvWarps.lookup(user) <= run.activeWarps;
            bool userSafeYield = isa<affine::AffineYieldOp, scf::YieldOp>(user);
            bool userSafePure = isPureNonTrappingRegisterOp(user);
            if (!userGated && !userUnderTightEnv && !userSafeYield && !userSafePure) {
              // If the live-out is an integer/index/i1 feeding an ungated
              // control/memory op, bail out on this run rather than risking poison.
              if (res.getType().isIntOrIndex()) {
                unsafeLiveOut = true;
                break;
              }
            }
          }
          if (unsafeLiveOut) break;
          if (usedOutside) {
            if (!(res.getType().isIntOrIndexOrFloat() || isa<VectorType>(res.getType()))) {
              unsafeLiveOut = true;
              break;
            }
            liveOuts.push_back(res);
            resultTypes.push_back(res.getType());
          }
        }
        if (unsafeLiveOut) break;
      }
      if (unsafeLiveOut) continue;

      unsigned runMMAs = 0;
      for (Operation *op : run.ops)
        if (thread_schedule::mma(op, /*allowShapeAliases=*/true)) ++runMMAs;

      OpBuilder b(anchor);
      Location loc = anchor->getLoc();
      Value warpCond = getWarpCond(run.activeWarps);
      bool hasResults = !resultTypes.empty();
      auto guardIf = b.create<scf::IfOp>(loc, resultTypes, warpCond,
                                         /*withElseRegion=*/hasResults);
      guardIf->setAttr("weft.active_warps", b.getI64IntegerAttr(run.activeWarps));
      guardIf->setAttr("weft.wave_uniform", b.getBoolAttr(true));

      Block *thenBlock = &guardIf.getThenRegion().front();
      if (hasResults) {
        for (Operation *op : run.ops)
          op->moveBefore(thenBlock, thenBlock->end());
        b.setInsertionPointToEnd(thenBlock);
        b.create<scf::YieldOp>(loc, liveOuts);

        Block *elseBlock = &guardIf.getElseRegion().front();
        b.setInsertionPointToEnd(elseBlock);
        SmallVector<Value> elseVals;
        elseVals.reserve(resultTypes.size());
        for (Type t : resultTypes) {
          if (t.isIntOrIndex()) {
            elseVals.push_back(b.create<arith::ConstantOp>(loc, b.getZeroAttr(t)));
          } else {
            elseVals.push_back(b.create<ub::PoisonOp>(loc, t, nullptr));
          }
        }
        b.create<scf::YieldOp>(loc, elseVals);

        // Redirect outside uses of liveOuts to the scf.if results.
        for (auto [v, res] : llvm::zip(liveOuts, guardIf.getResults())) {
          v.replaceUsesWithIf(res, [&](OpOperand &use) {
            return !guardIf.getThenRegion().isAncestor(use.getOwner()->getParentRegion());
          });
        }
      } else {
        Operation *thenTerm = thenBlock->getTerminator();
        for (Operation *op : run.ops)
          op->moveBefore(thenTerm);
      }

      // Simplify redundant warp-prefix guards inside the then region.
      Value trueConst;
      SmallVector<scf::IfOp> innerIfs;
      guardIf.getThenRegion().walk([&](scf::IfOp inner) { innerIfs.push_back(inner); });
      for (scf::IfOp inner : innerIfs) {
        Value c = inner.getCondition();
        if (c == warpCond || pred.isAlwaysTrueForActiveWarps(c, run.activeWarps)) {
          if (!trueConst) {
            OpBuilder tb(thenBlock, thenBlock->begin());
            trueConst = tb.create<arith::ConstantIntOp>(loc, 1, 1);
          }
          inner.getConditionMutable().set(trueConst);
        } else if (auto andOp = c.getDefiningOp<arith::AndIOp>()) {
          if (andOp.getLhs() == warpCond ||
              pred.isAlwaysTrueForActiveWarps(andOp.getLhs(), run.activeWarps)) {
            inner.getConditionMutable().set(andOp.getRhs());
          } else if (andOp.getRhs() == warpCond ||
                     pred.isAlwaysTrueForActiveWarps(andOp.getRhs(), run.activeWarps)) {
            inner.getConditionMutable().set(andOp.getLhs());
          }
        }
      }

      ++gatedRegions;
      gatedMMAs += runMMAs;
    }

    // Clean up any pre-materialized warp predicate ops that ended up unused.
    for (auto &[k, cond] : warpConds) {
      if (cond.use_empty()) {
        Operation *cmpOp = cond.getDefiningOp();
        Operation *kOp = cmpOp->getOperand(1).getDefiningOp();
        cmpOp->erase();
        if (kOp && kOp->use_empty()) kOp->erase();
      }
    }
    if (warpId && warpId.use_empty()) {
      warpId.getDefiningOp()->erase();
    }

    if (gatedRegions > 0) {
      llvm::errs() << "Thread gate inactive warps: gated " << gatedRegions
                   << " regions (" << gatedMMAs << " MMAs), function="
                   << func.getSymName() << "\n";
    }
  }
};

} // namespace

std::unique_ptr<Pass> createThreadGateInactiveWarpsPass() {
  return std::make_unique<ThreadGateInactiveWarpsPass>();
}

} // namespace mlir::weft
