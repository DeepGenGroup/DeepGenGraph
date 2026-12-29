#include "Conversion/ConvertToLLVM/Passes.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace mlir::weft {
namespace {

constexpr StringRef kPhiloxHelperName = "__weft_philox_rand4x";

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
    registry.insert<WeftDialect, LLVM::LLVMDialect>();
  }

  void runOnOperation() final {
    ModuleOp module = getOperation();
    SmallVector<PhiloxRand4xOp> ops;
    module.walk([&](PhiloxRand4xOp op) { ops.push_back(op); });
    if (ops.empty())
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
      helper = buildPhiloxHelper(module, ops.front().getLoc());
    }

    auto noMemory = LLVM::MemoryEffectsAttr::get(
        ctx, {LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef,
              LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef,
              LLVM::ModRefInfo::NoModRef, LLVM::ModRefInfo::NoModRef});

    OpBuilder b(ctx);
    for (PhiloxRand4xOp op : ops) {
      b.setInsertionPoint(op);
      auto call = b.create<LLVM::CallOp>(
          op.getLoc(), helper, ValueRange{op.getSeed(), op.getCounter()});
      call.setWillReturn(true);
      call.setMemoryEffectsAttr(noMemory);
      op.replaceAllUsesWith(call.getResult());
      op.erase();
    }
  }
};

} // namespace

std::unique_ptr<Pass> createLowerWeftPhiloxRand4xPass() {
  return std::make_unique<LowerWeftPhiloxRand4xPass>();
}

} // namespace mlir::weft
