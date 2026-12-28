#include "Common.h"
#include "Analysis/ThreadBounds.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"
#include <dlfcn.h>
#include <type_traits>
#include "Conversion/ConvertToLLVM/Passes.h"

using namespace mlir;
using namespace mlir::weft;
namespace {

// ===================================================================
//                  amend memerf alloca Addrspace       
// ===================================================================
// 将memref.alloca的地址空间进行修改，local=0为cuda/loacl=5为rocm
struct AmendAllocaOpAddrSpace : public OpRewritePattern<memref::AllocaOp> {
  AmendAllocaOpAddrSpace(MLIRContext *context, Target target)
    : OpRewritePattern(context), target(target) {}

  LogicalResult matchAndRewrite(memref::AllocaOp allocaOp, PatternRewriter &rewriter) const override {
    MemRefType originalType = allocaOp.getType();
    int requiredSpace = (target == Target::ROCm) ? 5 : 0;
    if (static_cast<int>(originalType.getMemorySpaceAsInt()) == requiredSpace) {
      return failure();
    }
    MLIRContext *ctx = allocaOp.getContext();
    Attribute memorySpaceAttr = IntegerAttr::get(IntegerType::get(ctx, 64), requiredSpace);
    MemRefType newType = MemRefType::get(originalType.getShape(), originalType.getElementType(), 
                                         originalType.getLayout(),memorySpaceAttr);

    rewriter.setInsertionPoint(allocaOp);
    auto newAlloca = rewriter.create<memref::AllocaOp>(
        allocaOp.getLoc(), newType, allocaOp.getDynamicSizes(),
        allocaOp.getSymbolOperands(), allocaOp.getAlignmentAttr());
    rewriter.replaceOp(allocaOp, newAlloca.getResult());
    return success();
  }
  private:
    Target target;
};

struct AmendAllocaOpAddrSpacePass : public PassWrapper<AmendAllocaOpAddrSpacePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AmendAllocaOpAddrSpacePass)
  StringRef getArgument() const final { return "weft-amend-alloca-addr-space"; }

  AmendAllocaOpAddrSpacePass(Target target) : target(target) {}
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<AmendAllocaOpAddrSpace>(&getContext(), target);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns)))) {
      signalPassFailure();
    }
  }
  private:
    Target target;
};



// ===================================================================
//                 gpu index to nvvm/rocdl index 
// ===================================================================
// 将 GUP 的IdOp转成 rocdl/nvvm的IdOp，读取func的attr加到新的IdOp上
template <typename Op, typename XOp, typename YOp, typename ZOp>
struct GPUIndexIntrinsicOpLowering : public OpConversionPattern<Op> {
private:
  unsigned indexBitwidth;
  StringRef boundsAttrName;

public:
  explicit GPUIndexIntrinsicOpLowering(LLVMTypeConverter &typeConverter,
                                       MLIRContext *context)
      : OpConversionPattern<Op>(typeConverter, context),
        indexBitwidth(typeConverter.getIndexTypeBitwidth()),
        boundsAttrName("") {}

  explicit GPUIndexIntrinsicOpLowering(LLVMTypeConverter &typeConverter,
                                       MLIRContext *context,
                                       StringRef boundsAttrName)
      :  OpConversionPattern<Op>(typeConverter, context),
        indexBitwidth(typeConverter.getIndexTypeBitwidth()),
        boundsAttrName(boundsAttrName) {}

  // Convert the kernel arguments to an LLVM type, preserve the rest.
  LogicalResult
  matchAndRewrite(Op op, typename Op::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = op->getLoc();
    MLIRContext *context = rewriter.getContext();
    Operation *newOp = nullptr;
    // ROCDL/NVVM hardware id intrinsics return i32. Extend the result only
    // after creating the intrinsic so its native LLVM type stays correct.
    Type intrinsicType = IntegerType::get(context, 32);
    switch (op.getDimension()) {
    case gpu::Dimension::x:
      newOp = rewriter.create<XOp>(loc, intrinsicType);
      break;
    case gpu::Dimension::y:
      newOp = rewriter.create<YOp>(loc, intrinsicType);
      break;
    case gpu::Dimension::z:
      newOp = rewriter.create<ZOp>(loc, intrinsicType);
      break;
    }

    Operation *function = nullptr;
    if (auto Func = op->template getParentOfType<func::FuncOp>())
      function = Func;
    if (auto llvmFunc = op->template getParentOfType<LLVM::LLVMFuncOp>())
      function = llvmFunc;
    if constexpr (std::is_same_v<Op, gpu::ThreadIdOp> &&
                  (std::is_same_v<XOp, ROCDL::ThreadIdXOp> ||
                   std::is_same_v<XOp, NVVM::ThreadIdXOp>)) {
      // The launch contract is already known in ThreadIR. Export it on the
      // intrinsic itself, before the index extension and LLVM optimizations.
      if (auto range = getThreadIdRange(op, op.getDimension()))
        newOp->setAttr("range", LLVM::ConstantRangeAttr::get(
            context, 32, range->lower, range->upper));
    } else if (!boundsAttrName.empty() && function) {
      if (auto attr = function->template getAttrOfType<DenseI64ArrayAttr>(
              boundsAttrName)) {
        unsigned axis = static_cast<unsigned>(op.getDimension());
        if (axis < attr.size() && attr[axis] > 0 && attr[axis] <= INT32_MAX) {
          int64_t maximum = attr[axis];
          if constexpr (std::is_same_v<XOp, ROCDL::BlockIdXOp> ||
                        std::is_same_v<XOp, NVVM::BlockIdXOp>)
            newOp->setAttr("range", LLVM::ConstantRangeAttr::get(
                context, 32, 0, maximum));
          else
            newOp->setAttr("range", rewriter.getDenseI64ArrayAttr({0, maximum}));
        }
      }
    }

    if (indexBitwidth > 32) {
      newOp = rewriter.create<LLVM::SExtOp>(
          loc, IntegerType::get(context, indexBitwidth), newOp->getResult(0));
    } else if (indexBitwidth < 32) {
      newOp = rewriter.create<LLVM::TruncOp>(
          loc, IntegerType::get(context, indexBitwidth), newOp->getResult(0));
    }

    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};

Value getLaneId(ConversionPatternRewriter &rewriter, Location loc) {
  // Mbcnt operates on 32-bit masks and returns a 32-bit lane index.
  auto i32 = rewriter.getI32Type();
  Value zero = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
  Value minus1 = rewriter.create<arith::ConstantIntOp>(loc, -1, 32);
  Value mbcntLo = rewriter.create<ROCDL::MbcntLoOp>(loc, i32,
                                                    ValueRange{minus1, zero});
  Value laneId = rewriter.create<ROCDL::MbcntHiOp>(loc, i32,
                                                  ValueRange{minus1, mbcntLo});
  return laneId;
}

static unsigned getBitWidth(Type type) {
  if (type.isIntOrFloat())
    return type.getIntOrFloatBitWidth();

  auto vec = cast<VectorType>(type);
  assert(!vec.isScalable() && "scalable vectors are not supported");
  return vec.getNumElements() * getBitWidth(vec.getElementType());
}

static Value createI32Constant(OpBuilder &builder, Location loc,
                               int32_t value) {
  Type i32 = builder.getI32Type();
  return builder.create<LLVM::ConstantOp>(loc, i32, value);
}

SmallVector<Value> decomposeValue(OpBuilder &builder, Location loc,
                                              Value src, Type dstType) {
  Type srcType = src.getType();
  if (srcType == dstType)
    return {src};

  unsigned srcBitWidth = getBitWidth(srcType);
  unsigned dstBitWidth = getBitWidth(dstType);
  if (srcBitWidth == dstBitWidth) {
    Value cast = builder.create<LLVM::BitcastOp>(loc, dstType, src);
    return {cast};
  }

  if (dstBitWidth > srcBitWidth) {
    auto smallerInt = builder.getIntegerType(srcBitWidth);
    if (srcType != smallerInt)
      src = builder.create<LLVM::BitcastOp>(loc, smallerInt, src);

    auto largerInt = builder.getIntegerType(dstBitWidth);
    Value res = builder.create<LLVM::ZExtOp>(loc, largerInt, src);
    return {res};
  }
  assert(srcBitWidth % dstBitWidth == 0 &&
         "src bit width must be a multiple of dst bit width");
  int64_t numElements = srcBitWidth / dstBitWidth;
  auto vecType = VectorType::get(numElements, dstType);

  src = builder.create<LLVM::BitcastOp>(loc, vecType, src);

  SmallVector<Value> res;
  for (auto i : llvm::seq(numElements)) {
    Value idx = createI32Constant(builder, loc, i);
    Value elem = builder.create<LLVM::ExtractElementOp>(loc, src, idx);
    res.emplace_back(elem);
  }

  return res;
}


Value composeValue(OpBuilder &builder, Location loc, ValueRange src,
                               Type dstType) {
  assert(!src.empty() && "src range must not be empty");
  if (src.size() == 1) {
    Value res = src.front();
    if (res.getType() == dstType)
      return res;

    unsigned srcBitWidth = getBitWidth(res.getType());
    unsigned dstBitWidth = getBitWidth(dstType);
    if (dstBitWidth < srcBitWidth) {
      auto largerInt = builder.getIntegerType(srcBitWidth);
      if (res.getType() != largerInt)
        res = builder.create<LLVM::BitcastOp>(loc, largerInt, res);

      auto smallerInt = builder.getIntegerType(dstBitWidth);
      res = builder.create<LLVM::TruncOp>(loc, smallerInt, res);
    }

    if (res.getType() != dstType)
      res = builder.create<LLVM::BitcastOp>(loc, dstType, res);

    return res;
  }

  int64_t numElements = src.size();
  auto srcType = VectorType::get(numElements, src.front().getType());
  Value res = builder.create<LLVM::PoisonOp>(loc, srcType);
  for (auto &&[i, elem] : llvm::enumerate(src)) {
    Value idx = createI32Constant(builder, loc, i);
    res = builder.create<LLVM::InsertElementOp>(loc, srcType, res, elem, idx);
  }

  if (res.getType() != dstType)
    res = builder.create<LLVM::BitcastOp>(loc, dstType, res);

  return res;
}

struct GPUShuffleOpToROCDLLowering : public OpConversionPattern<gpu::ShuffleOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(gpu::ShuffleOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override 
  {
    Location loc = op->getLoc();
    Value initShflValue = adaptor.getValue();

    // This pattern also runs before general type conversion. LLVM bitcasts
    // cannot consume higher-rank or scalable vectors.
    Type valueType = initShflValue.getType();
    if (!LLVM::isCompatibleType(valueType) ||
        (!valueType.isIntOrFloat() && !isa<VectorType>(valueType)))
      return rewriter.notifyMatchFailure(op, "expected an LLVM-compatible scalar or vector");
    if (auto vector = dyn_cast<VectorType>(valueType); vector && vector.isScalable())
      return rewriter.notifyMatchFailure(op, "scalable shuffle is unsupported");

    auto int32Type = rewriter.getI32Type();
    Value srcLaneId = getLaneId(rewriter, loc);

    auto boolType = mlir::IntegerType::get(rewriter.getContext(), 1);
    Value width = adaptor.getWidth();
    Value offset = adaptor.getOffset();
    Value trueVal = rewriter.create<LLVM::ConstantOp>(loc, boolType, 1);

    Value add = rewriter.create<LLVM::AddOp>(loc, int32Type, srcLaneId, width);  // selfLane + width

    Value dstLane;

    switch (op.getMode()) {
    case gpu::ShuffleMode::UP:
      dstLane = rewriter.create<LLVM::SubOp>(loc, int32Type, srcLaneId,
                                             offset);  // read from lane[srcLaneId - offs]
      break;
    case gpu::ShuffleMode::DOWN:
      dstLane = rewriter.create<LLVM::AddOp>(loc, int32Type, srcLaneId,
                                             offset);  // read from lane[srcLaneId + offs]
      break;
    case gpu::ShuffleMode::XOR:
      dstLane = rewriter.create<LLVM::XOrOp>(loc, int32Type, srcLaneId,
                                             offset);
      break;
    case gpu::ShuffleMode::IDX:
      // width 代表了划分的组长度。 offset 表示组内偏移
      auto rem = rewriter.create<LLVM::SRemOp>(loc, int32Type, srcLaneId, width);
      auto sub = rewriter.create<LLVM::SubOp>(loc, int32Type, srcLaneId, rem);  
      dstLane = rewriter.create<LLVM::AddOp>(loc, int32Type, sub, offset);  // read from lane[srcLaneId - srcLaneId % width + offset]
      break;
    }
    Value selectDstLane;
    Value isActiveSrcLane;
    if(op.getMode() != gpu::ShuffleMode::IDX){
      Value zero = rewriter.create<LLVM::ConstantOp>(loc, int32Type, 0);
      Value negwidth = rewriter.create<LLVM::SubOp>(loc, int32Type, zero, width);
      Value widthOrZeroIfOutside = rewriter.create<LLVM::AndOp>(loc, int32Type, add, negwidth);  // (selfLane + width) & (-width)
      isActiveSrcLane = rewriter.create<LLVM::ICmpOp>(
          loc, LLVM::ICmpPredicate::slt, dstLane, widthOrZeroIfOutside);
      selectDstLane = rewriter.create<LLVM::SelectOp>(loc, isActiveSrcLane,
                                                            dstLane, srcLaneId);
    }
    else{
      // 对于 shuffle idx，不必检查 dstLane 和 width的关系
      selectDstLane = dstLane;
      isActiveSrcLane = trueVal;
    }
    Value two = rewriter.create<LLVM::ConstantOp>(loc, int32Type, 2);
    Value dwordAlignedDstLane =
        rewriter.create<LLVM::ShlOp>(loc, int32Type, selectDstLane, two);

    SmallVector<Value> decomposed =
        decomposeValue(rewriter, loc, initShflValue, int32Type);
    SmallVector<Value> swizzled;
    for (Value v : decomposed) {
      Value res = rewriter.create<ROCDL::DsBpermuteOp>(loc, int32Type,
                                                       dwordAlignedDstLane, v);
      swizzled.emplace_back(res);
    }
    Value shflValue =
        composeValue(rewriter, loc, swizzled, initShflValue.getType());
    rewriter.replaceOp(op, {shflValue, isActiveSrcLane});
    return success();
  }
};

// Expose lane/index arithmetic while affine/scf loops and the other GPU ops
// retain their original representation. Share the pattern with late lowering.
struct LowerGPUShuffleToROCDLPass
    : PassWrapper<LowerGPUShuffleToROCDLPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerGPUShuffleToROCDLPass)
  StringRef getArgument() const final { return "weft-lower-gpu-shuffle"; }
  StringRef getDescription() const final {
    return "Lower only GPU shuffles to ROCDL, preserving structured control flow";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, LLVM::LLVMDialect, ROCDL::ROCDLDialect>();
  }
  void runOnOperation() final {
    RewritePatternSet patterns(&getContext());
    patterns.add<GPUShuffleOpToROCDLLowering>(&getContext());
    ConversionTarget target(getContext());
    target.addIllegalOp<gpu::ShuffleOp>();
    target.markUnknownOpDynamicallyLegal([](Operation *) { return true; });
    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};

static NVVM::ShflKind convertShflKind(gpu::ShuffleMode mode) {
  switch (mode) {
  case gpu::ShuffleMode::XOR:
    return NVVM::ShflKind::bfly;
  case gpu::ShuffleMode::UP:
    return NVVM::ShflKind::up;
  case gpu::ShuffleMode::DOWN:
    return NVVM::ShflKind::down;
  case gpu::ShuffleMode::IDX:
    return NVVM::ShflKind::idx;
  }
  llvm_unreachable("unknown shuffle mode");
}

struct GPUShuffleOpToNVVMLowering : public OpConversionPattern<gpu::ShuffleOp> {
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(gpu::ShuffleOp op, OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    Location loc = op->getLoc();
    Value initShflValue = adaptor.getValue();
    Type valueType = initShflValue.getType();
    if (!LLVM::isCompatibleType(valueType) ||
        (!valueType.isIntOrFloat() && !isa<VectorType>(valueType)))
      return rewriter.notifyMatchFailure(op, "expected an LLVM-compatible scalar or vector");
    if (auto vector = dyn_cast<VectorType>(valueType); vector && vector.isScalable())
      return rewriter.notifyMatchFailure(op, "scalable shuffle is unsupported");

    auto i32Type = rewriter.getI32Type();
    auto predTy = rewriter.getI1Type();
    Value activeMask = rewriter.create<LLVM::ConstantOp>(loc, i32Type, -1);
    Value thirtyTwo = rewriter.create<LLVM::ConstantOp>(loc, i32Type, 32);
    Value eight = rewriter.create<LLVM::ConstantOp>(loc, i32Type, 8);
    Value segMask = rewriter.create<LLVM::ShlOp>(
        loc, i32Type, rewriter.create<LLVM::SubOp>(loc, i32Type, thirtyTwo, adaptor.getWidth()),
        eight);
    int32_t clampVal = (op.getMode() == gpu::ShuffleMode::UP) ? 0 : 31;
    Value clamp = rewriter.create<LLVM::ConstantOp>(loc, i32Type, clampVal);
    Value maskAndClamp = rewriter.create<LLVM::OrOp>(loc, i32Type, segMask, clamp);

    NVVM::ShflKind nvvmMode = convertShflKind(op.getMode());
    bool predIsUsed = !op->getResult(1).use_empty();
    UnitAttr returnValueAndIsValidAttr = predIsUsed ? rewriter.getUnitAttr() : nullptr;

    SmallVector<Value> decomposed = decomposeValue(rewriter, loc, initShflValue, i32Type);
    SmallVector<Value> swizzled;
    Value isActiveSrcLane;
    Type shflResultTy = predIsUsed
                            ? Type(LLVM::LLVMStructType::getLiteral(rewriter.getContext(), {i32Type, predTy}))
                            : Type(i32Type);
    for (Value v : decomposed) {
      Value shfl = rewriter.create<NVVM::ShflOp>(
          loc, shflResultTy, activeMask, v, adaptor.getOffset(), maskAndClamp,
          nvvmMode, returnValueAndIsValidAttr);
      if (predIsUsed) {
        swizzled.push_back(rewriter.create<LLVM::ExtractValueOp>(loc, shfl, 0));
        isActiveSrcLane = rewriter.create<LLVM::ExtractValueOp>(loc, shfl, 1);
      } else {
        swizzled.push_back(shfl);
      }
    }
    Value shflValue = composeValue(rewriter, loc, swizzled, valueType);
    if (!isActiveSrcLane)
      isActiveSrcLane = rewriter.create<LLVM::ConstantOp>(loc, predTy, 1);
    rewriter.replaceOp(op, {shflValue, isActiveSrcLane});
    return success();
  }
};


LLVM::LLVMFuncOp getOrDefineFunction(mlir::ModuleOp moduleOp,
                                           Location loc, OpBuilder &b,
                                           StringRef name,
                                           LLVM::LLVMFunctionType type) {
  LLVM::LLVMFuncOp ret;
  if (!(ret = moduleOp.template lookupSymbol<LLVM::LLVMFuncOp>(name))) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(moduleOp.getBody());
    ret = b.create<LLVM::LLVMFuncOp>(loc, name, type, LLVM::Linkage::External);
  }
  return ret;
}

SmallString<16> getUniqueSymbolName(mlir::ModuleOp moduleOp,
                                           StringRef prefix) {
  // Get a unique global name.
  unsigned stringNumber = 0;
  SmallString<16> stringConstName;
  do {
    stringConstName.clear();
    (prefix + Twine(stringNumber++)).toStringRef(stringConstName);
  } while (moduleOp.lookupSymbol(stringConstName));
  return stringConstName;
}

LLVM::GlobalOp getOrCreateStringConstant(OpBuilder &b, Location loc,
                                mlir::ModuleOp moduleOp, Type llvmI8,
                                StringRef namePrefix, StringRef str,
                                uint64_t alignment = 0, unsigned addrSpace = 0) {
  llvm::SmallString<20> nullTermStr(str);
  nullTermStr.push_back('\0'); // Null terminate for C
  auto globalType =
      LLVM::LLVMArrayType::get(llvmI8, nullTermStr.size_in_bytes());
  StringAttr attr = b.getStringAttr(nullTermStr);

  // Try to find existing global.
  for (auto globalOp : moduleOp.getOps<LLVM::GlobalOp>())
    if (globalOp.getGlobalType() == globalType && globalOp.getConstant() &&
        globalOp.getValueAttr() == attr &&
        globalOp.getAlignment().value_or(0) == alignment &&
        globalOp.getAddrSpace() == addrSpace)
      return globalOp;

  // Not found: create new global.
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(moduleOp.getBody());
  SmallString<16> name = getUniqueSymbolName(moduleOp, namePrefix);
  return b.create<LLVM::GlobalOp>(loc, globalType,
                                  /*isConstant=*/true, LLVM::Linkage::Internal,
                                  name, attr, alignment, addrSpace);
}



// 将gpu barrier转成rocdl的barrier
struct GPUBarrierToROCDLLowering : public OpRewritePattern<gpu::BarrierOp> {
  using OpRewritePattern<gpu::BarrierOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(gpu::BarrierOp brOp, PatternRewriter &rewriter) const final {
    rewriter.replaceOpWithNewOp<ROCDL::BarrierOp>(brOp);
    return success();
  }
};

// 将gpu barrier转成NVVM的barrier0
struct GPUBarrierToNVVMLowering : public OpRewritePattern<gpu::BarrierOp> {
  using OpRewritePattern<gpu::BarrierOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(gpu::BarrierOp brOp, PatternRewriter &rewriter) const final {
    rewriter.replaceOpWithNewOp<NVVM::BarrierOp>(brOp);
    return success();
  }
};

// HCU intrinsics are vendor extensions not known to upstream ROCDL/LLVM.
// Emit their exact overloaded declarations and calls instead of asking the
// host LLVM intrinsic registry to recognize a target it does not support.
struct ReadMatrixFromShmLowering
    : ConvertOpToLLVMPattern<weft::ReadMatrixFromShmOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(weft::ReadMatrixFromShmOp op,
      OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    auto loc = op.getLoc();
    auto resultType = dyn_cast_or_null<VectorType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    if (!resultType || !LLVM::isCompatibleType(resultType))
      return rewriter.notifyMatchFailure(op, "result vector is not LLVM-compatible");
    auto module = op->getParentOfType<ModuleOp>();
    auto ptrType = LLVM::LLVMPointerType::get(rewriter.getContext(), 3);
    auto functionType = LLVM::LLVMFunctionType::get(
        resultType, {ptrType, rewriter.getI32Type()}, false);

    // HCUDsReadMatrixIntrinsic overloads both anyvector and anyptr, in that
    // order: llvm.hcu.ds.read.<variant>.v<N><element>.p3.
    std::string name = op.getIntrinsicName().str() + ".v" +
                       std::to_string(resultType.getNumElements());
    llvm::raw_string_ostream suffix(name);
    resultType.getElementType().print(suffix);
    suffix << ".p3";
    suffix.flush();
    auto symbol = module.lookupSymbol(name);
    auto function = dyn_cast_or_null<LLVM::LLVMFuncOp>(symbol);
    if (symbol && (!function || function.getFunctionType() != functionType ||
                   !function.isExternal()))
      return op.emitOpError("conflicting declaration for ") << name;

    auto readOnly = LLVM::MemoryEffectsAttr::get(rewriter.getContext(),
        {LLVM::ModRefInfo::Ref, LLVM::ModRefInfo::Ref,
         LLVM::ModRefInfo::Ref, LLVM::ModRefInfo::Ref,
         LLVM::ModRefInfo::Ref, LLVM::ModRefInfo::Ref});
    if (!function) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      function = rewriter.create<LLVM::LLVMFuncOp>(loc, name, functionType);
      function.setConvergent(true);
      function.setWillReturn(true);
      function.setMemoryEffectsAttr(readOnly);
    }
    Value pointer = getStridedElementPtr(rewriter, loc,
        cast<MemRefType>(op.getSrc().getType()), adaptor.getSrc(),
        adaptor.getIndices());
    Value offset = rewriter.create<LLVM::ConstantOp>(
        loc, rewriter.getI32Type(), op.getOffsetAttr());
    auto call = rewriter.create<LLVM::CallOp>(
        loc, function, ValueRange{pointer, offset});
    call.setConvergent(true);
    call.setWillReturn(true);
    call.setMemoryEffectsAttr(readOnly);
    rewriter.replaceOp(op, call.getResult());
    return success();
  }
};

// All selection/rounding proofs belong to ThreadIR. This lowering preserves
// lane order and both lifetime boundaries, without rediscovering softmax.
struct ConvertPackLowering : ConvertOpToLLVMPattern<weft::ConvertPackOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(weft::ConvertPackOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &r) const override {
    auto loc = op.getLoc();
    auto anchor = [&](Value value) -> Value {
      auto assembly = r.create<LLVM::InlineAsmOp>(
          loc, value.getType(), ValueRange{value}, "", "=v,0",
          /*has_side_effects=*/true, /*is_align_stack=*/false,
          LLVM::tailcallkind::TailCallKind::None, /*convergent=*/true,
          /*asm_dialect=*/nullptr, /*operand_attrs=*/nullptr);
      assembly->setAttr("weft.register_anchor", r.getUnitAttr());
      return assembly.getResult(0);
    };
    Value input = anchor(adaptor.getInput());
    Value elements[4];
    for (unsigned lane = 0; lane < 4; ++lane) {
      Value index = r.create<LLVM::ConstantOp>(loc, r.getI32Type(), lane);
      elements[lane] = r.create<LLVM::ExtractElementOp>(loc, input, index);
    }
    Value packed = r.create<LLVM::PoisonOp>(loc, VectorType::get({2}, r.getI32Type()));
    for (unsigned pair = 0; pair < 2; ++pair) {
      Value word = r.create<LLVM::InlineAsmOp>(
          loc, r.getI32Type(), ValueRange{elements[2 * pair], elements[2 * pair + 1]},
          "v_cvt_pkrtz_f16_f32 $0, $1, $2", "=v,v,v",
          /*has_side_effects=*/false, /*is_align_stack=*/false,
          LLVM::tailcallkind::TailCallKind::None, /*convergent=*/false,
          /*asm_dialect=*/nullptr, /*operand_attrs=*/nullptr).getResult(0);
      Value index = r.create<LLVM::ConstantOp>(loc, r.getI32Type(), pair);
      packed = r.create<LLVM::InsertElementOp>(loc, packed, word, index);
    }
    Value result = r.create<LLVM::BitcastOp>(loc, op.getType(), packed);
    r.replaceOp(op, anchor(result));
    return success();
  }
};

// Registered only in approximate math modes. The existing ROCDL
// scalarization pattern handles vectors before this scalar pattern is retried.
// Higher benefit wins over the default OCML call pattern for f32 only.
template <typename Op>
struct NativeUnaryLowering : ConvertOpToLLVMPattern<Op> {
  explicit NativeUnaryLowering(const LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern<Op>(converter, /*benefit=*/2) {}

  LogicalResult matchAndRewrite(Op op, typename Op::Adaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (!op.getType().isF32())
      return rewriter.notifyMatchFailure(op, "native math requires scalar f32");
    // Preserve the exclusions of the former LLVM call-replacement pass.
    if (auto function = op->template getParentOfType<LLVM::LLVMFuncOp>()) {
      if (function.getOptimizeNone())
        return failure();
      if (auto attrs = function.getPassthrough())
        for (Attribute attr : *attrs) {
          if (auto pair = dyn_cast<ArrayAttr>(attr))
            if (!pair.empty()) attr = pair[0];
          if (auto name = dyn_cast<StringAttr>(attr))
            if (name.getValue() == "strictfp" || name.getValue() == "optnone")
              return failure();
        }
    }
    if constexpr (std::is_same_v<Op, math::Exp2Op>) {
      rewriter.replaceOpWithNewOp<ROCDL::ROCDLExp2>(
          op, adaptor.getOperand().getType(), adaptor.getOperand());
    } else {
      StringRef intrinsic = std::is_same_v<Op, math::RsqrtOp>
          ? "llvm.amdgcn.rsq" : "llvm.amdgcn.log";
      rewriter.replaceOpWithNewOp<LLVM::CallIntrinsicOp>(
          op, op.getType(), rewriter.getStringAttr(intrinsic), ValueRange{adaptor.getOperand()});
    }
    return success();
  }
};

// Lower NVIDIA ldmatrix collective reads directly to nvvm.ldmatrix.
struct ReadMatrixFromShmToNVVMLowering
    : ConvertOpToLLVMPattern<weft::ReadMatrixFromShmOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;

  LogicalResult matchAndRewrite(weft::ReadMatrixFromShmOp op,
      OpAdaptor adaptor, ConversionPatternRewriter &rewriter) const override {
    if (!op.getIntrinsicName().starts_with("nvvm.ldmatrix."))
      return rewriter.notifyMatchFailure(op, "not an NVVM ldmatrix op");
    auto loc = op.getLoc();
    auto *ctx = rewriter.getContext();
    auto resultType = dyn_cast_or_null<VectorType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    if (!resultType || !LLVM::isCompatibleType(resultType))
      return rewriter.notifyMatchFailure(op, "result vector is not LLVM-compatible");
    int32_t num = static_cast<int32_t>(op.getAlt());
    if (num != 1 && num != 2 && num != 4)
      return op.emitOpError("nvvm.ldmatrix requires num in {1, 2, 4}");
    auto i32 = rewriter.getI32Type();
    Value pointer = getStridedElementPtr(rewriter, loc,
        cast<MemRefType>(op.getSrc().getType()), adaptor.getSrc(),
        adaptor.getIndices());
    if (op.getOffset() != 0) {
      Value byteOff = rewriter.create<LLVM::ConstantOp>(loc, rewriter.getI64Type(), op.getOffset());
      pointer = rewriter.create<LLVM::GEPOp>(loc, pointer.getType(), rewriter.getI8Type(),
                                             pointer, ValueRange{byteOff});
    }
    Type ldResultType = num == 1
        ? Type(i32)
        : Type(LLVM::LLVMStructType::getLiteral(ctx, SmallVector<Type>(num, i32)));
    auto layout = op.getTranspose() ? NVVM::MMALayout::col : NVVM::MMALayout::row;
    Value loaded = rewriter.create<NVVM::LdMatrixOp>(
        loc, ldResultType, pointer, rewriter.getI32IntegerAttr(num),
        NVVM::MMALayoutAttr::get(ctx, layout),
        NVVM::LdStMatrixShapeAttr::get(ctx, static_cast<int>(op.getM()), static_cast<int>(op.getN())),
        NVVM::LdStMatrixEltTypeAttr::get(ctx, NVVM::LdStMatrixEltType::B16));
    auto vecI32Type = VectorType::get({num}, i32);
    Value packed = rewriter.create<LLVM::PoisonOp>(loc, vecI32Type);
    if (num == 1) {
      Value idx = rewriter.create<LLVM::ConstantOp>(loc, i32, 0);
      packed = rewriter.create<LLVM::InsertElementOp>(loc, vecI32Type, packed, loaded, idx);
    } else {
      for (int32_t i = 0; i < num; ++i) {
        Value elem = rewriter.create<LLVM::ExtractValueOp>(loc, loaded, i);
        Value idx = rewriter.create<LLVM::ConstantOp>(loc, i32, i);
        packed = rewriter.create<LLVM::InsertElementOp>(loc, vecI32Type, packed, elem, idx);
      }
    }
    if (packed.getType() != resultType)
      packed = rewriter.create<LLVM::BitcastOp>(loc, resultType, packed);
    rewriter.replaceOp(op, packed);
    return success();
  }
};

// Lower weft.convert_pack on CUDA via LLVM FPTrunc.
struct ConvertPackToNVVMLowering : ConvertOpToLLVMPattern<weft::ConvertPackOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(weft::ConvertPackOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &r) const override {
    Type resTy = getTypeConverter()->convertType(op.getType());
    r.replaceOpWithNewOp<LLVM::FPTruncOp>(op, resTy, adaptor.getInput());
    return success();
  }
};

// Fast approximate exp2 on CUDA using nvvm.ex2 (ex2.approx.f32).
struct NativeExp2ToNVVMLowering : ConvertOpToLLVMPattern<math::Exp2Op> {
  explicit NativeExp2ToNVVMLowering(const LLVMTypeConverter &converter)
      : ConvertOpToLLVMPattern(converter, /*benefit=*/20) {}

  LogicalResult matchAndRewrite(math::Exp2Op op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (!op.getType().isF32())
      return rewriter.notifyMatchFailure(op, "native exp2 requires scalar f32");
    rewriter.replaceOpWithNewOp<NVVM::Ex2Op>(
        op, adaptor.getOperand().getType(), adaptor.getOperand(),
        rewriter.getBoolAttr(false));
    return success();
  }
};

// 将上述重写加到这个pass中
struct GPUToROCDLOrNVVMPass : public PassWrapper<GPUToROCDLOrNVVMPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(GPUToROCDLOrNVVMPass)
  StringRef getArgument() const final { return "weft-gpu-to-rocdl-or-nvvm"; }

  explicit GPUToROCDLOrNVVMPass(Target target_, unsigned indexBitwidth_, bool nativeExp2_) :
      target(target_), indexBitwidth(indexBitwidth_), nativeExp2(nativeExp2_) {};
  private:
    Target target;
    unsigned indexBitwidth;
    bool nativeExp2;
    StringRef amdgcnDataLayout =
    "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32"
    "-p7:160:256:256:32-p8:128:128-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:"
    "32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:"
    "64-S32-A5-G1-ni:7:8:9";
    StringRef nvptxDataLayout =
    "e-p:64:64:64-p3:32:32:32-p6:32:32:32-i1:8:8-i8:8:8-i16:16:16-i32:32:32-"
    "i64:64:64-i128:128:128-f32:32:32-f64:64:64-v16:16:16-v32:32:32-v64:64:64-"
    "v128:128:128-n16:32:64";

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<ROCDL::ROCDLDialect>();
    registry.insert<NVVM::NVVMDialect>();
  }
  
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    LLVMConversionTarget Codetarget(getContext());
    LowerToLLVMOptions options(&getContext());
    if (target == Target::ROCm) {
      options.dataLayout = llvm::DataLayout(amdgcnDataLayout);
    } else if (target == Target::CUDA) {
      options.dataLayout = llvm::DataLayout(nvptxDataLayout);
    }
    options.overrideIndexBitwidth(indexBitwidth);
    LLVMTypeConverter typeConverter(&getContext(), options);

    Codetarget.addIllegalDialect<gpu::GPUDialect>();
    Codetarget.addIllegalOp<weft::ReadMatrixFromShmOp, weft::ConvertPackOp>();
    Codetarget.addLegalDialect<LLVM::LLVMDialect, ROCDL::ROCDLDialect, NVVM::NVVMDialect>();

    if (target == Target::ROCm) {
      Codetarget.addLegalDialect<arith::ArithDialect>();
      patterns.add<ReadMatrixFromShmLowering>(typeConverter);
      patterns.add<ConvertPackLowering>(typeConverter);
      // populateGpuToROCDLConversionPatterns(typeConverter, patterns, gpu::amd::Runtime::HIP);
      patterns.add<GPUIndexIntrinsicOpLowering<gpu::BlockIdOp, ROCDL::BlockIdXOp, 
                                               ROCDL::BlockIdYOp, ROCDL::BlockIdZOp>>(typeConverter, &getContext(), "range");
      patterns.add<GPUIndexIntrinsicOpLowering<gpu::ThreadIdOp, ROCDL::ThreadIdXOp,
                                               ROCDL::ThreadIdYOp, ROCDL::ThreadIdZOp>>(typeConverter, &getContext(), "range");
      // patterns.add<GPUPrintfOpToLLVMCallLowering>(typeConverter);
      patterns.add<GPUShuffleOpToROCDLLowering>(typeConverter, &getContext());
      patterns.add<GPUBarrierToROCDLLowering>(&getContext());
      populateMathToROCDLConversionPatterns(typeConverter, patterns, std::nullopt);  // exp仅支持fp64/16
      if (nativeExp2)
        patterns.add<NativeUnaryLowering<math::Exp2Op>, NativeUnaryLowering<math::RsqrtOp>,
                     NativeUnaryLowering<math::Log2Op>>(typeConverter);
    } else if (target == Target::CUDA) {
      Codetarget.addLegalDialect<arith::ArithDialect>();
      patterns.add<ReadMatrixFromShmToNVVMLowering>(typeConverter);
      patterns.add<ConvertPackToNVVMLowering>(typeConverter);
      // populateGpuToNVVMConversionPatterns(typeConverter, patterns, 10);
      patterns.add<GPUIndexIntrinsicOpLowering<gpu::BlockIdOp, NVVM::BlockIdXOp, 
                                               NVVM::BlockIdYOp, NVVM::BlockIdZOp>>(typeConverter, &getContext(), "range");
      patterns.add<GPUIndexIntrinsicOpLowering<gpu::ThreadIdOp, NVVM::ThreadIdXOp,
                                               NVVM::ThreadIdYOp, NVVM::ThreadIdZOp>>(typeConverter, &getContext(), "range");
      // patterns.add<GPUPrintfOpToVPrintfLowering>(typeConverter);
      patterns.add<GPUShuffleOpToNVVMLowering>(typeConverter, &getContext());
      patterns.add<GPUBarrierToNVVMLowering>(&getContext());
      populateLibDeviceConversionPatterns(typeConverter, patterns, /*benefit*/10);  // 大部分只支持fp32/fp16
      if (nativeExp2)
        patterns.add<NativeExp2ToNVVMLowering>(typeConverter);
    }

    if (failed(applyPartialConversion(getOperation(), Codetarget, std::move(patterns)))){
      return signalPassFailure();
    }

  }
};


// ===================================================================
//         LLVMFuncOp add attribute (nvvm.kernel, nvvm.maxnid)
// ===================================================================
// LLVMFunc 添加 nvvm.kernel 和 nvvm.maxnid 属性给func
struct LLVMFuncOpAddGPUAttrPass : public PassWrapper<LLVMFuncOpAddGPUAttrPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LLVMFuncOpAddGPUAttrPass)
  StringRef getArgument() const final { return "weft-llvm-func-add-gpu-attr"; }
  explicit LLVMFuncOpAddGPUAttrPass(Target target_) : target(target_) {};
  private:
    Target target;
  void runOnOperation() override {
    auto module = dyn_cast<ModuleOp>(getOperation());
    OpBuilder builder(module);
    module.walk<WalkOrder::PreOrder>([&](LLVM::LLVMFuncOp funcOp) {
      auto blockdims = funcOp->getAttrOfType<IntegerAttr>(THREAD_NUM);
      if (!blockdims) {
        llvm::errs() << "[LLVMFuncOpAddGPUAttrPass] missing attr " << THREAD_NUM
                     << " on function: " << funcOp.getName() << "\n";
        return;
      }
      int32_t flatSize = blockdims.getInt();
      // auto len = blockdims.asArrayRef().size();
      // for (int32_t size : blockdims.asArrayRef()) {
      //   flatSize *= size;
      // }
      auto reqdAttr =  DenseI32ArrayAttr::get(funcOp->getContext(), llvm::ArrayRef<int32_t>({flatSize,1,1}));
      if (target == Target::CUDA) {
        funcOp->setAttr(mlir::NVVM::NVVMDialect::getKernelFuncAttrName(), builder.getIntegerAttr(builder.getI1Type(), 1));
        funcOp->setAttr(mlir::NVVM::NVVMDialect::getMaxntidAttrName(), reqdAttr);
      } else {
        funcOp->setAttr(ROCDL::ROCDLDialect::getKernelFuncAttrName(), builder.getIntegerAttr(builder.getI1Type(), 1));
        funcOp->setAttr(ROCDL::ROCDLDialect::getReqdWorkGroupSizeAttrName(), reqdAttr);
        StringAttr flatSizeAttr = StringAttr::get(funcOp->getContext(), Twine(flatSize) + "," + Twine(flatSize));
        funcOp->setAttr(ROCDL::ROCDLDialect::getFlatWorkGroupSizeAttrName(),flatSizeAttr);
        auto wavesPerEU = IntegerAttr::get(IntegerType::get(funcOp->getContext(), 32), 1 );
        auto wavesPerEUAttrName = ROCDL::ROCDLDialect::WavesPerEuAttrHelper::getNameStr();
        funcOp->setAttr("rocdl.waves_per_eu", wavesPerEU);
      }
    });
  }
};

// ###################################################################################################
}  // end namespace


namespace mlir::weft {
  std::unique_ptr<Pass> createLowerGPUShuffleToROCDLPass() {
    return std::make_unique<LowerGPUShuffleToROCDLPass>();
  }
  std::unique_ptr<OperationPass<ModuleOp>> createAmendAllocaOpAddrSpacePass(Target target) {
    return std::make_unique<AmendAllocaOpAddrSpacePass>(target);
  }
  
  std::unique_ptr<Pass> createGPUToROCDLOrNVVMPass(Target target, unsigned indexBitwidth,
                                               bool nativeExp2) {
    return std::make_unique<GPUToROCDLOrNVVMPass>(target, indexBitwidth, nativeExp2);
  }
  
  std::unique_ptr<OperationPass<ModuleOp>> createLLVMFuncOpAddGPUAttrPass(Target target) {
    return std::make_unique<LLVMFuncOpAddGPUAttrPass>(target);
  }
}



// ================================================================
