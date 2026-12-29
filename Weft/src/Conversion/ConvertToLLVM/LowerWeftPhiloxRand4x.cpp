#include "Conversion/ConvertToLLVM/Passes.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "llvm/ADT/DenseMap.h"

namespace mlir::weft {
namespace {

constexpr StringRef kPhiloxHelperName = "__weft_philox_rand4x";

static std::optional<int64_t> getConstInt(Value v) {
  auto c = v.getDefiningOp<arith::ConstantOp>();
  if (!c)
    return std::nullopt;
  if (auto attr = dyn_cast<IntegerAttr>(c.getValue()))
    return attr.getInt();
  return std::nullopt;
}

static bool isMultipleOf4(Value v, unsigned depth = 0) {
  if (!v || depth > 16)
    return false;
  if (auto c = getConstInt(v))
    return (*c & 3) == 0;
  Operation *def = v.getDefiningOp();
  if (!def)
    return false;
  if (auto mul = dyn_cast<arith::MulIOp>(def))
    return isMultipleOf4(mul.getLhs(), depth + 1) ||
           isMultipleOf4(mul.getRhs(), depth + 1);
  if (auto shl = dyn_cast<arith::ShLIOp>(def)) {
    if (auto amt = getConstInt(shl.getRhs()); amt && *amt >= 2)
      return true;
    return isMultipleOf4(shl.getLhs(), depth + 1);
  }
  if (auto andOp = dyn_cast<arith::AndIOp>(def))
    return isMultipleOf4(andOp.getLhs(), depth + 1) ||
           isMultipleOf4(andOp.getRhs(), depth + 1);
  if (isa<arith::AddIOp, arith::SubIOp, arith::OrIOp, arith::XOrIOp>(def))
    return isMultipleOf4(def->getOperand(0), depth + 1) &&
           isMultipleOf4(def->getOperand(1), depth + 1);
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::TruncIOp,
          arith::ExtUIOp, arith::ExtSIOp>(def))
    return isMultipleOf4(def->getOperand(0), depth + 1);
  return false;
}

// Structural key for reusing existing pure integer ops in the same block so
// that (base + 0)>>2, (base + 1)>>2, (base + 2)>>2, (base + 3)>>2 collapse
// to the exact same counter SSA value.
struct ExprCache {
  struct BinKey {
    unsigned kind;
    Value lhs;
    Value rhs;
    bool operator==(const BinKey &o) const {
      return kind == o.kind && lhs == o.lhs && rhs == o.rhs;
    }
  };
  struct BinKeyInfo {
    static BinKey getEmptyKey() { return {~0u, Value{}, Value{}}; }
    static BinKey getTombstoneKey() { return {~1u, Value{}, Value{}}; }
    static unsigned getHashValue(const BinKey &k) {
      return llvm::hash_combine(k.kind, k.lhs.getAsOpaquePointer(),
                                k.rhs.getAsOpaquePointer());
    }
    static bool isEqual(const BinKey &a, const BinKey &b) { return a == b; }
  };

  DenseMap<BinKey, Value, BinKeyInfo> binOps;
  DenseMap<std::pair<Type, int64_t>, Value> consts;

  void clear() {
    binOps.clear();
    consts.clear();
  }

  void record(Operation *op) {
    if (!op || op->getNumResults() != 1)
      return;
    Value res = op->getResult(0);
    if (auto c = getConstInt(res))
      consts.try_emplace({res.getType(), *c}, res);
    else if (auto add = dyn_cast<arith::AddIOp>(op)) {
      binOps.try_emplace({1, add.getLhs(), add.getRhs()}, res);
      binOps.try_emplace({1, add.getRhs(), add.getLhs()}, res);
    } else if (auto ori = dyn_cast<arith::OrIOp>(op)) {
      binOps.try_emplace({2, ori.getLhs(), ori.getRhs()}, res);
      binOps.try_emplace({2, ori.getRhs(), ori.getLhs()}, res);
    } else if (auto shrui = dyn_cast<arith::ShRUIOp>(op)) {
      binOps.try_emplace({3, shrui.getLhs(), shrui.getRhs()}, res);
    } else if (auto ic = dyn_cast<arith::IndexCastOp>(op)) {
      binOps.try_emplace({4, ic.getIn(), Value{}}, res);
    } else if (auto icu = dyn_cast<arith::IndexCastUIOp>(op)) {
      binOps.try_emplace({5, icu.getIn(), Value{}}, res);
    } else if (auto tr = dyn_cast<arith::TruncIOp>(op)) {
      binOps.try_emplace({6, tr.getIn(), Value{}}, res);
    }
  }

  Value getOrCreateConst(OpBuilder &b, Location loc, Type ty, int64_t val) {
    if (auto it = consts.find({ty, val}); it != consts.end())
      return it->second;
    Value c = b.create<arith::ConstantOp>(loc, b.getIntegerAttr(ty, val));
    consts[{ty, val}] = c;
    return c;
  }

  Value getOrCreateAdd(OpBuilder &b, Location loc, Value lhs, Value rhs) {
    if (auto c = getConstInt(lhs); c && *c == 0)
      return rhs;
    if (auto c = getConstInt(rhs); c && *c == 0)
      return lhs;
    if (auto it = binOps.find({1, lhs, rhs}); it != binOps.end())
      return it->second;
    Value res = b.create<arith::AddIOp>(loc, lhs, rhs);
    binOps[{1, lhs, rhs}] = res;
    binOps[{1, rhs, lhs}] = res;
    return res;
  }

  Value getOrCreateOr(OpBuilder &b, Location loc, Value lhs, Value rhs) {
    if (auto c = getConstInt(lhs); c && *c == 0)
      return rhs;
    if (auto c = getConstInt(rhs); c && *c == 0)
      return lhs;
    if (auto it = binOps.find({2, lhs, rhs}); it != binOps.end())
      return it->second;
    Value res = b.create<arith::OrIOp>(loc, lhs, rhs);
    binOps[{2, lhs, rhs}] = res;
    binOps[{2, rhs, lhs}] = res;
    return res;
  }

  Value getOrCreateShRUI(OpBuilder &b, Location loc, Value lhs, Value rhs) {
    if (auto it = binOps.find({3, lhs, rhs}); it != binOps.end())
      return it->second;
    Value res = b.create<arith::ShRUIOp>(loc, lhs, rhs);
    binOps[{3, lhs, rhs}] = res;
    return res;
  }

  Value getOrCreateCast(OpBuilder &b, Location loc, Operation *orig,
                        Value in) {
    unsigned kind = isa<arith::IndexCastOp>(orig)     ? 4
                    : isa<arith::IndexCastUIOp>(orig) ? 5
                                                      : 6;
    if (auto it = binOps.find({kind, in, Value{}}); it != binOps.end())
      if (it->second.getType() == orig->getResult(0).getType())
        return it->second;
    Type dstTy = orig->getResult(0).getType();
    Value res;
    if (kind == 4)
      res = b.create<arith::IndexCastOp>(loc, dstTy, in);
    else if (kind == 5)
      res = b.create<arith::IndexCastUIOp>(loc, dstTy, in);
    else
      res = b.create<arith::TruncIOp>(loc, dstTy, in);
    binOps[{kind, in, Value{}}] = res;
    return res;
  }
};

// Decompose v into (alignedBase, k) where 4 | alignedBase, 0 <= k <= 3, and
// v == alignedBase + k (mod 2^W) with no carry from bits [0..1] into bit 2.
static std::optional<std::pair<Value, int64_t>>
splitAlignedMod4(Value v, OpBuilder &b, Location loc, ExprCache &cache,
                 unsigned depth = 0) {
  if (!v || depth > 16)
    return std::nullopt;
  if (isMultipleOf4(v))
    return std::make_pair(v, int64_t(0));
  if (auto c = getConstInt(v)) {
    int64_t k = *c & 3;
    Value base = cache.getOrCreateConst(b, loc, v.getType(), *c & ~int64_t(3));
    return std::make_pair(base, k);
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return std::nullopt;
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::TruncIOp>(def)) {
    auto inner = splitAlignedMod4(def->getOperand(0), b, loc, cache, depth + 1);
    if (!inner)
      return std::nullopt;
    if (inner->second == 0)
      return std::make_pair(v, int64_t(0));
    Value casted = cache.getOrCreateCast(b, loc, def, inner->first);
    return std::make_pair(casted, inner->second);
  }
  if (auto add = dyn_cast<arith::AddIOp>(def)) {
    auto a = splitAlignedMod4(add.getLhs(), b, loc, cache, depth + 1);
    auto r = splitAlignedMod4(add.getRhs(), b, loc, cache, depth + 1);
    if (!a || !r || a->second + r->second >= 4)
      return std::nullopt;
    if (a->second == 0 && r->second == 0)
      return std::make_pair(v, int64_t(0));
    Value aligned = cache.getOrCreateAdd(b, loc, a->first, r->first);
    return std::make_pair(aligned, a->second + r->second);
  }
  if (auto ori = dyn_cast<arith::OrIOp>(def)) {
    auto a = splitAlignedMod4(ori.getLhs(), b, loc, cache, depth + 1);
    auto r = splitAlignedMod4(ori.getRhs(), b, loc, cache, depth + 1);
    if (!a || !r || (a->second & r->second) != 0)
      return std::nullopt;
    if (a->second == 0 && r->second == 0)
      return std::make_pair(v, int64_t(0));
    Value aligned = cache.getOrCreateOr(b, loc, a->first, r->first);
    return std::make_pair(aligned, a->second | r->second);
  }
  return std::nullopt;
}

static LLVM::LLVMFuncOp buildPhiloxHelper(ModuleOp module, Location loc) {
  MLIRContext *ctx = module.getContext();
  OpBuilder b(ctx);
  b.setInsertionPointToStart(module.getBody());

  Type i32 = b.getI32Type();
  Type i64 = b.getI64Type();
  Type f32 = b.getF32Type();
  auto vec4f32 = VectorType::get({4}, f32);
  auto funcType = LLVM::LLVMFunctionType::get(vec4f32, {i32, i32}, false);

  auto func = b.create<LLVM::LLVMFuncOp>(loc, kPhiloxHelperName, funcType,
                                         LLVM::Linkage::Internal);
  auto noMemory = LLVM::MemoryEffectsAttr::get(
      ctx, {LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef,
            LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef,
            LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef});
  func.setNoInline(true);
  func.setWillReturn(true);
  func.setMemoryEffectsAttr(noMemory);
  func.setPassthroughAttr(b.getArrayAttr({b.getStringAttr("nounwind")}));

  Block *entry = func.addEntryBlock(b);
  Block *loop = new Block();
  Block *exit = new Block();
  func.getBody().push_back(loop);
  func.getBody().push_back(exit);

  // ^loop(iter, x, y, u, v, k0, k1)
  for (int i = 0; i < 7; ++i)
    loop->addArgument(i32, loc);
  // ^exit(rx, ry, ru, rv)
  for (int i = 0; i < 4; ++i)
    exit->addArgument(i32, loc);

  // Entry block: initialize Philox4x32 state and branch to 10-round loop.
  b.setInsertionPointToStart(entry);
  Value seed = entry->getArgument(0);
  Value counter = entry->getArgument(1);
  Value c0 = b.create<LLVM::ConstantOp>(loc, i32, b.getI32IntegerAttr(0));
  b.create<LLVM::BrOp>(loc, ValueRange{c0, counter, c0, c0, c0, seed, c0},
                       loop);

  // Loop body: one Philox4x32 round.
  b.setInsertionPointToStart(loop);
  Value iter = loop->getArgument(0);
  Value x = loop->getArgument(1);
  Value y = loop->getArgument(2);
  Value u = loop->getArgument(3);
  Value v = loop->getArgument(4);
  Value k0 = loop->getArgument(5);
  Value k1 = loop->getArgument(6);

  Value c1 = b.create<LLVM::ConstantOp>(loc, i32, b.getI32IntegerAttr(1));
  Value c10 = b.create<LLVM::ConstantOp>(loc, i32, b.getI32IntegerAttr(10));
  Value c32 = b.create<LLVM::ConstantOp>(loc, i64, b.getI64IntegerAttr(32));
  Value m0 = b.create<LLVM::ConstantOp>(
      loc, i64, b.getI64IntegerAttr(static_cast<int64_t>(0xD2511F53ULL)));
  Value m1 = b.create<LLVM::ConstantOp>(
      loc, i64, b.getI64IntegerAttr(static_cast<int64_t>(0xCD9E8D57ULL)));
  Value w0 = b.create<LLVM::ConstantOp>(
      loc, i32, b.getI32IntegerAttr(static_cast<int32_t>(0x9E3779B9U)));
  Value w1 = b.create<LLVM::ConstantOp>(
      loc, i32, b.getI32IntegerAttr(static_cast<int32_t>(0xBB67AE85U)));

  Value x64 = b.create<LLVM::ZExtOp>(loc, i64, x);
  Value u64 = b.create<LLVM::ZExtOp>(loc, i64, u);
  Value ax = b.create<LLVM::MulOp>(loc, x64, m0);
  Value bu = b.create<LLVM::MulOp>(loc, u64, m1);
  Value al = b.create<LLVM::TruncOp>(loc, i32, ax);
  Value ah = b.create<LLVM::TruncOp>(loc, i32,
                                     b.create<LLVM::LShrOp>(loc, ax, c32));
  Value bl = b.create<LLVM::TruncOp>(loc, i32, bu);
  Value bh = b.create<LLVM::TruncOp>(loc, i32,
                                     b.create<LLVM::LShrOp>(loc, bu, c32));

  Value newX =
      b.create<LLVM::XOrOp>(loc, b.create<LLVM::XOrOp>(loc, bh, y), k0);
  Value newY = bl;
  Value newU =
      b.create<LLVM::XOrOp>(loc, b.create<LLVM::XOrOp>(loc, ah, v), k1);
  Value newV = al;
  Value newK0 = b.create<LLVM::AddOp>(loc, k0, w0);
  Value newK1 = b.create<LLVM::AddOp>(loc, k1, w1);
  Value nextIter = b.create<LLVM::AddOp>(loc, iter, c1);
  Value cont =
      b.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::ult, nextIter, c10);
  b.create<LLVM::CondBrOp>(
      loc, cont, loop,
      ValueRange{nextIter, newX, newY, newU, newV, newK0, newK1}, exit,
      ValueRange{newX, newY, newU, newV});

  // Exit block: convert all four 32-bit words to uniform f32 in [0, 1).
  b.setInsertionPointToStart(exit);
  Value c31 = b.create<LLVM::ConstantOp>(loc, i32, b.getI32IntegerAttr(31));
  Value scale = b.create<LLVM::ConstantOp>(
      loc, f32, b.getF32FloatAttr(4.6566127342e-10f));
  Value result = b.create<LLVM::PoisonOp>(loc, vec4f32);
  for (int i = 0; i < 4; ++i) {
    Value word = exit->getArgument(i);
    Value sign = b.create<LLVM::AShrOp>(loc, word, c31);
    Value mag = b.create<LLVM::XOrOp>(loc, word, sign);
    Value flt = b.create<LLVM::SIToFPOp>(loc, f32, mag);
    Value uni = b.create<LLVM::FMulOp>(loc, flt, scale);
    Value idx = b.create<LLVM::ConstantOp>(loc, i32, b.getI32IntegerAttr(i));
    result = b.create<LLVM::InsertElementOp>(loc, vec4f32, result, uni, idx);
  }
  b.create<LLVM::ReturnOp>(loc, result);
  return func;
}

struct LowerWeftPhiloxRand4xPass
    : PassWrapper<LowerWeftPhiloxRand4xPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerWeftPhiloxRand4xPass)

  StringRef getArgument() const final { return "weft-lower-philox-rand4x"; }
  StringRef getDescription() const final {
    return "Lower weft.philox_rand4x to calls to a single noinline Philox4x32-10 helper";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<WeftDialect, arith::ArithDialect, LLVM::LLVMDialect>();
  }

  void runOnOperation() final {
    ModuleOp module = getOperation();
    SmallVector<Block *> blocksWithPhilox;
    DenseSet<Block *> seenBlocks;
    Location firstLoc = module.getLoc();
    module.walk([&](PhiloxRand4xOp op) {
      if (blocksWithPhilox.empty())
        firstLoc = op.getLoc();
      if (seenBlocks.insert(op->getBlock()).second)
        blocksWithPhilox.push_back(op->getBlock());
    });
    if (blocksWithPhilox.empty())
      return;

    MLIRContext *ctx = &getContext();
    auto vec4f32 = VectorType::get({4}, Float32Type::get(ctx));
    auto expectedType = LLVM::LLVMFunctionType::get(
        vec4f32, {IntegerType::get(ctx, 32), IntegerType::get(ctx, 32)}, false);

    LLVM::LLVMFuncOp helper;
    if (Operation *existing = module.lookupSymbol(kPhiloxHelperName)) {
      helper = dyn_cast<LLVM::LLVMFuncOp>(existing);
      if (!helper || helper.getFunctionType() != expectedType) {
        existing->emitOpError("conflicting declaration for ")
            << kPhiloxHelperName;
        return signalPassFailure();
      }
    } else {
      helper = buildPhiloxHelper(module, firstLoc);
    }

    auto noMemory = LLVM::MemoryEffectsAttr::get(
        ctx, {LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef,
              LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef,
              LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef});

    OpBuilder b(ctx);
    ExprCache cache;
    for (Block *block : blocksWithPhilox) {
      cache.clear();
      DenseMap<std::pair<Value, Value>, Value> callCache;
      DenseSet<Operation *> erasedOps;
      SmallVector<Operation *> blockOps;
      for (Operation &op : *block)
        blockOps.push_back(&op);
      for (Operation *rawOp : blockOps) {
        if (erasedOps.contains(rawOp))
          continue;
        auto op = dyn_cast<PhiloxRand4xOp>(rawOp);
        if (!op) {
          cache.record(rawOp);
          continue;
        }
        b.setInsertionPoint(op);
        Value seed = op.getSeed();
        Value counter = op.getCounter();
        // Normalize ((aligned_base + k) >> 2) with 4 | aligned_base and
        // 0 <= k <= 3 to (aligned_base >> 2), so adjacent 4-way lanes share
        // one Philox4x32-10 call instead of recomputing it 4 times.
        if (auto shrui = counter.getDefiningOp<arith::ShRUIOp>()) {
          if (auto amt = getConstInt(shrui.getRhs()); amt && *amt == 2) {
            Value offset = shrui.getLhs();
            if (auto split = splitAlignedMod4(offset, b, op.getLoc(), cache)) {
              Value aligned = split->first;
              int64_t laneK = split->second;
              if (laneK != 0)
                counter = cache.getOrCreateShRUI(b, op.getLoc(), aligned,
                                                 shrui.getRhs());
              // Fold dynamic vector.extract lane = index_cast(offset & 3) -> k.
              for (Operation *user : llvm::make_early_inc_range(op->getUsers())) {
                auto ext = dyn_cast<vector::ExtractOp>(user);
                if (!ext || ext.getDynamicPosition().size() != 1)
                  continue;
                Value dynIdx = ext.getDynamicPosition()[0];
                Value laneVal = dynIdx;
                if (auto ic = laneVal.getDefiningOp<arith::IndexCastOp>())
                  laneVal = ic.getIn();
                else if (auto icu = laneVal.getDefiningOp<arith::IndexCastUIOp>())
                  laneVal = icu.getIn();
                if (auto andOp = laneVal.getDefiningOp<arith::AndIOp>()) {
                  bool matches =
                      (andOp.getLhs() == offset && getConstInt(andOp.getRhs()) == 3) ||
                      (andOp.getRhs() == offset && getConstInt(andOp.getLhs()) == 3);
                  if (matches) {
                    OpBuilder eb(ext);
                    auto staticExt = eb.create<vector::ExtractOp>(
                        ext.getLoc(), ext.getSource(), ArrayRef<int64_t>{laneK});
                    ext.replaceAllUsesWith(staticExt.getResult());
                    erasedOps.insert(ext);
                    ext.erase();
                  }
                }
              }
            }
          }
        }
        auto key = std::make_pair(seed, counter);
        Value result;
        if (auto it = callCache.find(key); it != callCache.end()) {
          result = it->second;
        } else {
          auto call =
              b.create<LLVM::CallOp>(op.getLoc(), helper, ValueRange{seed, counter});
          call.setWillReturn(true);
          call.setMemoryEffectsAttr(noMemory);
          result = call.getResult();
          callCache[key] = result;
        }
        op.replaceAllUsesWith(result);
        erasedOps.insert(op);
        op.erase();
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass> createLowerWeftPhiloxRand4xPass() {
  return std::make_unique<LowerWeftPhiloxRand4xPass>();
}

} // namespace mlir::weft
