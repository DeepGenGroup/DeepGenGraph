#include "Conversion/VectorCanonicalization.h"
#include "Common.h"
#include "Conversion/ConvertToLLVM/Passes.h"
#include "SynchronizationCleanup.h"
#include "llvm/ADT/DenseSet.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Conversion/VectorToSCF/VectorToSCF.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorRewritePatterns.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/CSE.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include <memory>
#include <optional>
#include <tuple>

namespace mlir::weft {

static constexpr unsigned kLLVMIndexBitwidth = 64;

// All proofs and anchor selection were completed in ThreadIR. This conversion
// only preserves that contract; it performs no address search or enumeration.
struct LDSLoadToLLVM : ConvertOpToLLVMPattern<LDSLoadOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(LDSLoadOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &r) const override {
    Value anchor = getStridedElementPtr(r, op.getLoc(),
        cast<MemRefType>(op.getSource().getType()), adaptor.getSource(),
        adaptor.getIndices());
    Value pointer = anchor;
    if (op.getByteOffset()) {
      Value offset = r.create<LLVM::ConstantOp>(op.getLoc(), r.getI64Type(),
                                               op.getByteOffset());
      pointer = r.create<LLVM::GEPOp>(op.getLoc(), anchor.getType(), r.getI8Type(),
                                     anchor, ValueRange{offset});
    }
    bool nontemporal = op.getNontemporal();
    auto load = r.replaceOpWithNewOp<LLVM::LoadOp>(op,
        getTypeConverter()->convertType(op.getResult().getType()), pointer,
        op.getAlignment());
    load.setNontemporal(nontemporal);
    return success();
  }
};

struct AlignedVectorStoreToLLVM : ConvertOpToLLVMPattern<vector::StoreOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(vector::StoreOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &r) const override {
    auto alignAttr = op->getAttrOfType<IntegerAttr>("weft.alignment");
    auto vecTy = op.getVectorType();
    auto memTy = op.getMemRefType();
    if (!alignAttr || alignAttr.getInt() <= 0 ||
        !llvm::isPowerOf2_64(alignAttr.getInt()) ||
        vecTy.getRank() != 1 || vecTy.isScalable() ||
        !memTy.isLastDimUnitStride())
      return failure();
    Type llvmVecTy = getTypeConverter()->convertType(vecTy);
    if (!llvmVecTy)
      return failure();
    Value dataPtr = getStridedElementPtr(r, op.getLoc(), memTy,
                                         adaptor.getBase(), adaptor.getIndices());
    r.replaceOpWithNewOp<LLVM::StoreOp>(
        op, adaptor.getValueToStore(), dataPtr,
        static_cast<unsigned>(alignAttr.getInt()));
    return success();
  }
};

struct AlignedVectorLoadToLLVM : ConvertOpToLLVMPattern<vector::LoadOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(vector::LoadOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &r) const override {
    auto alignAttr = op->getAttrOfType<IntegerAttr>("weft.alignment");
    auto vecTy = op.getVectorType();
    auto memTy = op.getMemRefType();
    if (!alignAttr || alignAttr.getInt() <= 0 ||
        !llvm::isPowerOf2_64(alignAttr.getInt()) ||
        vecTy.getRank() != 1 || vecTy.isScalable() ||
        !memTy.isLastDimUnitStride())
      return failure();
    Type llvmVecTy = getTypeConverter()->convertType(vecTy);
    if (!llvmVecTy)
      return failure();
    Value dataPtr = getStridedElementPtr(r, op.getLoc(), memTy,
                                         adaptor.getBase(), adaptor.getIndices());
    r.replaceOpWithNewOp<LLVM::LoadOp>(
        op, llvmVecTy, dataPtr, static_cast<unsigned>(alignAttr.getInt()));
    return success();
  }
};

// LLVM represents an n-D vector as nested arrays of 1-D vectors.  Array
// indices on llvm.extractvalue/insertvalue have to be constants, so the
// standard Vector-to-LLVM patterns cannot lower a scalar access with a
// dynamic index in any non-trailing dimension.  Flatten those accesses while
// they are still in the Vector dialect; the resulting 1-D dynamic access maps
// directly to llvm.extractelement/insertelement.
static Value linearizeVectorPosition(PatternRewriter &rewriter, Location loc,
                                     VectorType vectorType,
                                     ArrayRef<OpFoldResult> position) {
  assert(static_cast<int64_t>(position.size()) == vectorType.getRank() &&
         "expected a full-rank vector position");

  Value linear = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  for (auto [dim, index] : llvm::enumerate(position)) {
    Value dimSize = rewriter.create<arith::ConstantIndexOp>(
        loc, vectorType.getDimSize(dim));
    linear = rewriter.create<arith::MulIOp>(loc, linear, dimSize);
    linear = rewriter.create<arith::AddIOp>(
        loc, linear,
        getValueOrCreateConstantIndexOp(rewriter, loc, index));
  }
  return linear;
}

struct FlattenDynamicVectorExtract
    : public OpRewritePattern<vector::ExtractOp> {
  using OpRewritePattern<vector::ExtractOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::ExtractOp op,
                                PatternRewriter &rewriter) const override {
    VectorType sourceType = op.getSourceVectorType();
    if (sourceType.getRank() < 2 || !op.hasDynamicPosition() ||
        op.getNumIndices() != static_cast<unsigned>(sourceType.getRank()) ||
        isa<VectorType>(op.getType()))
      return failure();

    Location loc = op.getLoc();
    VectorType flatType = VectorType::get(
        {sourceType.getNumElements()}, sourceType.getElementType());
    Value flatVector = rewriter.create<vector::ShapeCastOp>(
        loc, flatType, op.getSource());
    Value linearIndex = linearizeVectorPosition(
        rewriter, loc, sourceType, op.getMixedPosition());
    rewriter.replaceOpWithNewOp<vector::ExtractOp>(op, flatVector,
                                                    linearIndex);
    return success();
  }
};

struct FlattenDynamicVectorInsert
    : public OpRewritePattern<vector::InsertOp> {
  using OpRewritePattern<vector::InsertOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vector::InsertOp op,
                                PatternRewriter &rewriter) const override {
    VectorType destType = op.getDestVectorType();
    if (destType.getRank() < 2 || !op.hasDynamicPosition() ||
        op.getNumIndices() != static_cast<unsigned>(destType.getRank()) ||
        isa<VectorType>(op.getValueToStoreType()))
      return failure();

    Location loc = op.getLoc();
    VectorType flatType = VectorType::get(
        {destType.getNumElements()}, destType.getElementType());
    Value flatVector =
        rewriter.create<vector::ShapeCastOp>(loc, flatType, op.getDest());
    Value linearIndex = linearizeVectorPosition(
        rewriter, loc, destType, op.getMixedPosition());
    Value flatResult = rewriter.create<vector::InsertOp>(
        loc, op.getValueToStore(), flatVector, linearIndex);
    rewriter.replaceOpWithNewOp<vector::ShapeCastOp>(op, destType, flatResult);
    return success();
  }
};

static std::optional<SmallVector<int64_t, 4>>
computeContiguousStrides(MemRefType memRefType) {
  int64_t offset;
  SmallVector<int64_t, 4> strides;
  if (failed(memRefType.getStridesAndOffset(strides, offset)))
    return std::nullopt;
  if (!strides.empty() && strides.back() != 1)
    return std::nullopt;
  if (memRefType.getLayout().isIdentity())
    return strides;

  auto sizes = memRefType.getShape();
  for (int index = 0, e = strides.size() - 1; index < e; ++index) {
    if (ShapedType::isDynamic(sizes[index + 1]) ||
        ShapedType::isDynamic(strides[index]) ||
        ShapedType::isDynamic(strides[index + 1]))
      return std::nullopt;
    if (strides[index] != strides[index + 1] * sizes[index + 1])
      return std::nullopt;
  }
  return strides;
}

struct VectorTypeCastOpIndexBitwidthConversion
    : public ConvertOpToLLVMPattern<vector::TypeCastOp> {
  using ConvertOpToLLVMPattern<vector::TypeCastOp>::ConvertOpToLLVMPattern;

  LogicalResult
  matchAndRewrite(vector::TypeCastOp castOp, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto loc = castOp->getLoc();
    MemRefType sourceMemRefType =
        cast<MemRefType>(castOp.getOperand().getType());
    MemRefType targetMemRefType = castOp.getType();

    if (!sourceMemRefType.hasStaticShape() ||
        !targetMemRefType.hasStaticShape())
      return failure();

    auto llvmSourceDescriptorTy =
        dyn_cast<LLVM::LLVMStructType>(adaptor.getOperands()[0].getType());
    if (!llvmSourceDescriptorTy)
      return failure();
    MemRefDescriptor sourceMemRef(adaptor.getOperands()[0]);

    auto llvmTargetDescriptorTy = dyn_cast_or_null<LLVM::LLVMStructType>(
        getTypeConverter()->convertType(targetMemRefType));
    if (!llvmTargetDescriptorTy)
      return failure();

    auto sourceStrides = computeContiguousStrides(sourceMemRefType);
    if (!sourceStrides)
      return failure();
    auto targetStrides = computeContiguousStrides(targetMemRefType);
    if (!targetStrides)
      return failure();
    if (llvm::any_of(*targetStrides, ShapedType::isDynamic))
      return failure();

    Type indexType = getIndexType();
    auto desc =
        MemRefDescriptor::poison(rewriter, loc, llvmTargetDescriptorTy);
    desc.setAllocatedPtr(rewriter, loc,
                         sourceMemRef.allocatedPtr(rewriter, loc));
    desc.setAlignedPtr(rewriter, loc, sourceMemRef.alignedPtr(rewriter, loc));
    desc.setOffset(rewriter, loc,
                   createIndexAttrConstant(rewriter, loc, indexType, 0));

    for (const auto &indexedSize :
         llvm::enumerate(targetMemRefType.getShape())) {
      int64_t index = indexedSize.index();
      desc.setSize(rewriter, loc, index,
                   createIndexAttrConstant(rewriter, loc, indexType,
                                           indexedSize.value()));
      desc.setStride(rewriter, loc, index,
                     createIndexAttrConstant(rewriter, loc, indexType,
                                             (*targetStrides)[index]));
    }

    rewriter.replaceOp(castOp, {desc});
    return success();
  }
};


// =====================================================================
//                  Vecotr Dialect To LLVM Dialect
// =====================================================================
// 将memref lowering到llvm上，因为 passes.h.inc中的base类没有提供可以选择indexBitWidth的options，所以自己写了一个
struct VectorToLLVMPass : public PassWrapper<VectorToLLVMPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VectorToLLVMPass)
  StringRef getArgument() const final { return "weft-vector-to-llvm"; }

  VectorToLLVMPass(unsigned indexBitWidth_=kLLVMIndexBitwidth) : indexBitWidth(indexBitWidth_) {};

  unsigned indexBitWidth;

  void runOnOperation() override {
    LowerToLLVMOptions options(&getContext());
    options.overrideIndexBitwidth(indexBitWidth);
    bool force32BitVectorIndices = indexBitWidth == 32;

    {
      RewritePatternSet patterns(&getContext());
      mlir::vector::populateVectorToVectorCanonicalizationPatterns(patterns);
      mlir::vector::populateVectorBitCastLoweringPatterns(patterns);
      mlir::vector::populateVectorBroadcastLoweringPatterns(patterns);
      mlir::vector::populateVectorContractLoweringPatterns(
          patterns, mlir::vector::VectorContractLowering::Dot);
      mlir::vector::populateVectorMaskOpLoweringPatterns(patterns);
      mlir::vector::populateVectorShapeCastLoweringPatterns(patterns);
      mlir::vector::populateVectorInterleaveLoweringPatterns(patterns);
      mlir::vector::populateVectorTransposeLoweringPatterns(
          patterns, mlir::vector::VectorTransposeLowering::EltWise);
      mlir::vector::populateVectorTransferLoweringPatterns(
          patterns, /*maxTransferRank=*/1);
      mlir::vector::populateVectorMaskMaterializationPatterns(
          patterns, force32BitVectorIndices);
      mlir::vector::populateVectorInsertExtractStridedSliceTransforms(patterns);
      mlir::vector::populateVectorStepLoweringPatterns(patterns);
      mlir::vector::populateVectorRankReducingFMAPattern(patterns);
      mlir::vector::populateVectorGatherLoweringPatterns(patterns);
      mlir::vector::populateVectorFromElementsUnrollPatterns(patterns);
      mlir::vector::populateVectorToElementsUnrollPatterns(patterns);
      patterns.add<FlattenDynamicVectorExtract, FlattenDynamicVectorInsert>(
          &getContext(), PatternBenefit(2));
      (void)applyPatternsGreedily(getOperation(), std::move(patterns));
    }

    LLVMConversionTarget target(getContext());
    target.addLegalDialect<arith::ArithDialect>();
    target.addLegalDialect<memref::MemRefDialect>();
    target.addLegalOp<UnrealizedConversionCastOp>();
    target.addIllegalDialect<vector::VectorDialect>();
    target.addIllegalOp<LDSLoadOp>();

    LLVMTypeConverter converter(&getContext(), options);
    RewritePatternSet patterns(&getContext());
    patterns.add<LDSLoadToLLVM>(converter);
    patterns.add<AlignedVectorStoreToLLVM, AlignedVectorLoadToLLVM>(
        converter, PatternBenefit(2));
    mlir::vector::populateVectorTransferLoweringPatterns(patterns);
    patterns.add<VectorTypeCastOpIndexBitwidthConversion>(
        converter, PatternBenefit(2));
    mlir::populateVectorToLLVMConversionPatterns(
        converter, patterns, false, force32BitVectorIndices);
    // mlir::populateVectorToLLVMMatrixConversionPatterns(converter, patterns);

    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};

std::unique_ptr<Pass> createVectorToLLVMPass(int indexBitwidth) {
  return std::make_unique<VectorToLLVMPass>(indexBitwidth);
}

LogicalResult runCSE(ModuleOp mod, bool &changed) {
  IRRewriter rewriter(mod.getContext());
  DominanceInfo dominance(mod);
  eliminateCommonSubExpressions(rewriter, dominance, mod, &changed);
  return changed ? verify(mod) : success();
}

bool firstLowering(mlir::ModuleOp &mod, mlir::MLIRContext *context) {
  return firstLowering(mod, context, /*runInitialCSE=*/true);
}

bool firstLowering(mlir::ModuleOp &mod, mlir::MLIRContext *context, bool runInitialCSE) {
  mlir::PassManager pm(context);
  buildFirstLoweringPipeline(pm, runInitialCSE);
  return succeeded(pm.run(mod));
}

void buildFirstLoweringPipeline(OpPassManager &pm, bool runInitialCSE) {
  if (runInitialCSE)
    pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createLowerAffinePass());                     // affine -> scf/vector
  // pm.addPass(mlir::createParallelLoopToGpuPass());               // scf.parallelOp -> gpu...
  pm.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createSymbolDCEPass());
}

// Kernel.signature supplies typed arguments and structured shape/stride trees.
// Scalar positions are preserved. Each global buffer becomes one bare pointer;
// its descriptor is reconstructed from its own declaration, independent of
// attention roles, argument count/order, rank, dtype or other buffers' shapes.
static bool validSignatureExpr(Attribute attr, func::FuncOp function) {
  if (auto integer = dyn_cast<IntegerAttr>(attr))
    return integer.getType().isInteger(64);
  auto expr = dyn_cast<DictionaryAttr>(attr);
  if (!expr) return false;
  if (auto argument = expr.getAs<IntegerAttr>("argument"))
    return expr.size() == 1 && argument.getType().isInteger(64) &&
        argument.getInt() >= 0 && argument.getInt() < function.getNumArguments() &&
        function.getArgument(argument.getInt()).getType().isIndex();
  auto op = expr.getAs<StringAttr>("op");
  auto operands = expr.getAs<ArrayAttr>("operands");
  if (expr.size() != 2 || !op || !operands || operands.size() != 2)
    return false;
  StringRef name = op.getValue();
  if (name != "+" && name != "-" && name != "*" && name != "//" && name != "ceildiv")
    return false;
  if (!llvm::all_of(operands, [&](Attribute operand) {
        return validSignatureExpr(operand, function);
      }))
    return false;
  if (name == "//" || name == "ceildiv")
    if (auto divisor = dyn_cast<IntegerAttr>(operands[1]); divisor && divisor.getInt() <= 0)
      return false;
  return true;
}

static Value materializeSignatureExpr(Attribute attr, func::FuncOp function,
                                      OpBuilder &builder) {
  Location loc = function.getLoc();
  if (auto integer = dyn_cast<IntegerAttr>(attr))
    return builder.create<arith::ConstantIndexOp>(loc, integer.getInt());
  auto expr = cast<DictionaryAttr>(attr);
  if (auto argument = expr.getAs<IntegerAttr>("argument"))
    return function.getArgument(argument.getInt());
  auto operands = expr.getAs<ArrayAttr>("operands");
  Value lhs = materializeSignatureExpr(operands[0], function, builder);
  Value rhs = materializeSignatureExpr(operands[1], function, builder);
  StringRef op = expr.getAs<StringAttr>("op").getValue();
  if (op == "+") return builder.create<arith::AddIOp>(loc, lhs, rhs);
  if (op == "-") return builder.create<arith::SubIOp>(loc, lhs, rhs);
  if (op == "*") return builder.create<arith::MulIOp>(loc, lhs, rhs);
  if (op == "//") return builder.create<arith::FloorDivSIOp>(loc, lhs, rhs);
  return builder.create<arith::CeilDivSIOp>(loc, lhs, rhs);
}

static LogicalResult materializeSignatureABI(ModuleOp module) {
  for (auto function : module.getOps<func::FuncOp>()) {
    Attribute attr = function->getAttr("weft.kernel_signature");
    if (!attr) continue;
    auto signature = dyn_cast<ArrayAttr>(attr);
    auto reject = [&](StringRef message) { return function.emitError(message); };
    if (!signature || signature.size() != function.getNumArguments() ||
        function.isDeclaration() || function.getNumResults() ||
        !function->hasAttr("thread_num") ||
        !SymbolTable::symbolKnownUseEmpty(function, module))
      return reject("kernel signature ABI requires one declaration per argument of an externally launched void kernel");
    llvm::SmallDenseSet<StringRef> names;
    // Validate the complete contract before rewriting any function arguments.
    for (auto [position, entry] : llvm::enumerate(signature)) {
      auto declaration = dyn_cast<DictionaryAttr>(entry);
      if (!declaration) return reject("kernel signature entries must be dictionaries");
      auto name = declaration.getAs<StringAttr>("name");
      auto declaredType = declaration.getAs<TypeAttr>("type");
      Type type = function.getArgument(position).getType();
      if (!name || name.getValue().empty() || !names.insert(name.getValue()).second ||
          !declaredType || declaredType.getValue() != type)
        return reject("kernel signature names must be unique and declared types must match function arguments");
      auto buffer = dyn_cast<MemRefType>(type);
      if (!buffer) {
        if (!(type.isIndex() || type.isInteger(1) || type.isF16() || type.isBF16() ||
              type.isF32() || type.isF64()) || declaration.size() != 2)
          return reject("kernel signature contains an unsupported scalar declaration");
        continue;
      }
      auto shape = declaration.getAs<ArrayAttr>("shape");
      auto strides = declaration.getAs<ArrayAttr>("strides");
      SmallVector<int64_t> typeStrides;
      int64_t offset;
      Type element = buffer.getElementType();
      if (declaration.size() != 4 || buffer.getMemorySpaceAsInt() != 1 ||
          !(element.isF16() || element.isBF16() || element.isF32() || element.isF64() ||
            (element.isInteger(32) && buffer.getShape() == ArrayRef<int64_t>({1, 1}))) ||
          !shape || !strides || shape.size() != buffer.getRank() ||
          strides.size() != buffer.getRank() ||
          failed(buffer.getStridesAndOffset(typeStrides, offset)) || offset != 0)
        return reject("kernel signature buffers require global floating-point or 1x1 i32 memrefs with zero-offset strided layouts and rank-matched shape/strides");
      for (unsigned dim = 0; dim < shape.size(); ++dim) {
        for (auto [expr, expected, isShape] : {
                 std::tuple<Attribute, int64_t, bool>{shape[dim], buffer.getDimSize(dim), true},
                 std::tuple<Attribute, int64_t, bool>{strides[dim], typeStrides[dim], false}}) {
          if (!validSignatureExpr(expr, function))
            return reject("kernel signature shape/stride expressions must reference index arguments and supported integer operators");
          auto constant = dyn_cast<IntegerAttr>(expr);
          if ((!ShapedType::isDynamic(expected) && (!constant || constant.getInt() != expected)) ||
              (constant && (isShape ? constant.getInt() <= 0 : constant.getInt() < 0)))
            return reject("kernel signature shape/stride expressions disagree with static memref dimensions or strides");
        }
      }
    }
    OpBuilder builder(&function.front(), function.front().begin());
    SmallVector<Type> inputs(function.getArgumentTypes());
    for (auto [position, entry] : llvm::enumerate(signature)) {
      auto type = dyn_cast<MemRefType>(inputs[position]);
      if (!type) continue;
      auto declaration = cast<DictionaryAttr>(entry);
      auto expand = [&](ArrayAttr expressions) {
        SmallVector<OpFoldResult> result;
        for (Attribute expr : expressions) {
          if (auto constant = dyn_cast<IntegerAttr>(expr))
            result.push_back(builder.getIndexAttr(constant.getInt()));
          else
            result.push_back(materializeSignatureExpr(expr, function, builder));
        }
        return result;
      };
      auto sizes = expand(declaration.getAs<ArrayAttr>("shape"));
      auto strides = expand(declaration.getAs<ArrayAttr>("strides"));
      auto carrier = MemRefType::get({1}, type.getElementType(), AffineMap(), type.getMemorySpace());
      BlockArgument pointer = function.getArgument(position);
      pointer.setType(carrier);
      inputs[position] = carrier;
      auto descriptor = builder.create<memref::ReinterpretCastOp>(
          function.getLoc(), type, pointer, builder.getIndexAttr(0), sizes, strides);
      pointer.replaceAllUsesExcept(descriptor.getResult(), descriptor);
    }
    function.setType(FunctionType::get(module.getContext(), inputs, {}));
    function->removeAttr("weft.kernel_signature");
    function->removeAttr("weft.seq_len_args");
  }
  return success();
}

// Compatibility path for handwritten legacy IR without Kernel.signature.
// External attention ABI: four allocation pointers followed by qLen/kvLen
// (index, lowered to i64). The explicit binding is independent of SSA names.
// Only sequence-major dense BHSD storage is supported; K exposes its logical
// BHDS transpose. Local tiles remain static throughout the pipeline.
static LogicalResult materializeDynamicAttentionABI(ModuleOp module) {
  for (auto function : module.getOps<func::FuncOp>()) {
    auto lengths = function->getAttrOfType<DenseI64ArrayAttr>("weft.seq_len_args");
    bool dynamic = llvm::any_of(function.getArgumentTypes(), [](Type type) {
      auto memref = dyn_cast<MemRefType>(type);
      return memref && !memref.hasStaticShape();
    });
    if (!lengths && !dynamic) continue;
    auto reject = [&](StringRef message) { return function.emitError(message); };
    if (!lengths || lengths.asArrayRef() != ArrayRef<int64_t>({4, 5, 5, 4}) ||
        function.isDeclaration() || function.getNumArguments() != 6 ||
        function.getNumResults() || !function->hasAttr("thread_num") ||
        !function.getArgument(4).getType().isIndex() ||
        !function.getArgument(5).getType().isIndex())
      return reject("dynamic attention ABI requires Q/K/V/O, qLen/kvLen index arguments and weft.seq_len_args = array<i64: 4, 5, 5, 4>");
    if (!SymbolTable::symbolKnownUseEmpty(function, module))
      return reject("dynamic attention ABI requires an externally launched kernel without symbol uses");

    SmallVector<MemRefType> types;
    for (unsigned arg = 0; arg < 4; ++arg) {
      auto type = dyn_cast<MemRefType>(function.getArgument(arg).getType());
      unsigned sequenceDim = arg == 1 ? 3 : 2;
      unsigned channelDim = arg == 1 ? 2 : 3;
      if (!type || type.getRank() != 4 || type.getMemorySpaceAsInt() != 1 ||
          !type.getElementType().isF16() || type.getNumDynamicDims() != 1 ||
          !type.isDynamicDim(sequenceDim) || type.getDimSize(0) <= 0 ||
          type.getDimSize(1) <= 0 || type.getDimSize(channelDim) <= 0)
        return reject("dynamic attention ABI expects rank-four global FP16 Q/V/O BHSD and K BHDS with only S dynamic");
      SmallVector<int64_t> strides;
      int64_t offset;
      if (failed(type.getStridesAndOffset(strides, offset)) || offset != 0 ||
          !ShapedType::isDynamic(strides[0]) || !ShapedType::isDynamic(strides[1]) ||
          strides[sequenceDim] != type.getDimSize(channelDim) || strides[channelDim] != 1)
        return reject("dynamic attention ABI requires zero-offset dense sequence-major strides [?, ?, D, 1] (K: [?, ?, 1, D])");
      if (!types.empty() && (type.getDimSize(0) != types[0].getDimSize(0) ||
          type.getDimSize(1) != types[0].getDimSize(1) ||
          type.getDimSize(channelDim) != types[0].getDimSize(3)))
        return reject("dynamic attention ABI requires matching static batch, head and channel dimensions");
      types.push_back(type);
    }

    OpBuilder b(&function.front(), function.front().begin());
    Location loc = function.getLoc();
    SmallVector<Type> inputs(function.getArgumentTypes());
    for (unsigned arg = 0; arg < 4; ++arg) {
      auto type = types[arg];
      unsigned sequenceDim = arg == 1 ? 3 : 2;
      unsigned channelDim = arg == 1 ? 2 : 3;
      Value length = function.getArgument(lengths[arg]);
      Value channels = b.create<arith::ConstantIndexOp>(loc, type.getDimSize(channelDim));
      Value heads = b.create<arith::ConstantIndexOp>(loc, type.getDimSize(1));
      Value headStride = b.create<arith::MulIOp>(loc, length, channels);
      Value batchStride = b.create<arith::MulIOp>(loc, heads, headStride);
      SmallVector<OpFoldResult> sizes, strides{batchStride, headStride};
      for (unsigned dim = 0; dim < 4; ++dim)
        sizes.push_back(dim == sequenceDim ? OpFoldResult(length)
                                          : OpFoldResult(b.getIndexAttr(type.getDimSize(dim))));
      strides.push_back(b.getIndexAttr(arg == 1 ? 1 : type.getDimSize(channelDim)));
      strides.push_back(b.getIndexAttr(arg == 1 ? type.getDimSize(channelDim) : 1));
      // A static one-element memref is only a pointer carrier for MLIR's bare
      // pointer conversion. No allocation or access uses its nominal extent;
      // reinterpret_cast supplies all actual sizes and strides below.
      auto carrier = MemRefType::get({1}, type.getElementType(), AffineMap(),
                                     type.getMemorySpace());
      BlockArgument pointer = function.getArgument(arg);
      pointer.setType(carrier);
      inputs[arg] = carrier;
      auto descriptor = b.create<memref::ReinterpretCastOp>(
          loc, type, pointer, b.getIndexAttr(0), sizes, strides);
      pointer.replaceAllUsesExcept(descriptor.getResult(), descriptor);
    }
    function.setType(FunctionType::get(module.getContext(), inputs, {}));
    function->removeAttr("weft.seq_len_args");
  }
  return success();
}

bool secondLowering(mlir::ModuleOp &mod, mlir::MLIRContext *context,
                    Target target, bool nativeExp2) {
  mlir::PassManager pm(context);
  return succeeded(buildSecondLoweringPipeline(pm, mod, target, nativeExp2)) &&
         succeeded(pm.run(mod));
}

LogicalResult buildSecondLoweringPipeline(OpPassManager &pm, ModuleOp mod,
                                         Target target,
                                         bool nativeExp2) {
  if (failed(materializeSignatureABI(mod)) ||
      failed(materializeDynamicAttentionABI(mod)))
    return failure();
  bool preserveSchedule = false;
  mod.walk([&](mlir::func::FuncOp f) {
    preserveSchedule |= f->hasAttr("cpsat.preserve_schedule");
  });
  // DMA and shuffle lowering run before firstLowering, while their invariant
  // setup can still be hoisted using structured loops.

  // 1. 结构与高阶方言转换 (SCF, Affine, Vector -> SCF)
  pm.addNestedPass<mlir::func::FuncOp>(mlir::createLoopInvariantCodeMotionPass());
  pm.addPass(mlir::weft::createAmendAllocaOpAddrSpacePass(target));
  // Tile descriptors can now contain subviews with dynamic origins. The
  // final memref-to-LLVM pass expects those metadata operations expanded.
  pm.addPass(mlir::memref::createExpandStridedMetadataPass());
  pm.addPass(mlir::createConvertVectorToSCFPass());
  pm.addPass(mlir::createLowerAffinePass());
  pm.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  // CP-SAT permits local duplicate cleanup but owns the remaining barriers.
  pm.addNestedPass<mlir::func::FuncOp>(createSynchronizationCleanupPass(
      /*analyzeDependencies=*/!preserveSchedule));
  pm.addPass(mlir::createSCFToControlFlowPass()); // scf -> cf

  // 2. 基础控制流、MemRef、Func 降级到 LLVM
  ConvertControlFlowToLLVMPassOptions cfOptions;
  cfOptions.indexBitwidth = kLLVMIndexBitwidth;
  pm.addPass(mlir::createConvertControlFlowToLLVMPass(cfOptions));

  FinalizeMemRefToLLVMConversionPassOptions memrefOptions;
  memrefOptions.indexBitwidth = kLLVMIndexBitwidth;
  pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass(memrefOptions));

  ConvertFuncToLLVMPassOptions funcOptions;
  funcOptions.indexBitwidth = kLLVMIndexBitwidth;
  funcOptions.useBarePtrCallConv = true;
  pm.addPass(mlir::createConvertFuncToLLVMPass(funcOptions));

  // 3. GPU / ROCDL / NVVM 降级
  pm.addPass(createLowerWeftSchedBarrierPass(target));
  pm.addPass(mlir::weft::createLLVMFuncOpAddGPUAttrPass(target));
  pm.addPass(createLowerWeftPhiloxRand4xPass());
  pm.addPass(mlir::weft::createGPUToROCDLOrNVVMPass(target, kLLVMIndexBitwidth,
                                                 nativeExp2));

  // 4. Vector lowering can create arith constants and UB poison values, so it
  // must run before the scalar dialects are finalized.
  pm.addPass(createVectorToLLVMPass(kLLVMIndexBitwidth));

  // 5. 标量类型与计算降级 (Arith, UB, Index)
  ArithToLLVMConversionPassOptions arithOptions;
  arithOptions.indexBitwidth = kLLVMIndexBitwidth;
  pm.addPass(mlir::createArithToLLVMConversionPass(arithOptions));

  UBToLLVMConversionPassOptions ubOptions;
  ubOptions.indexBitwidth = kLLVMIndexBitwidth;
  pm.addPass(mlir::createUBToLLVMConversionPass(ubOptions));

  ConvertIndexToLLVMPassOptions convertIndexToLLVMPassOpt;
  convertIndexToLLVMPassOpt.indexBitwidth = kLLVMIndexBitwidth; // 修复：统一使用 kLLVMIndexBitwidth
  pm.addPass(mlir::createConvertIndexToLLVMPass(convertIndexToLLVMPassOpt));

  // 6. 清理多余的类型转换 Cast 及优化
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
  pm.addPass(mlir::weft::createVectorSafeCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addPass(mlir::createSymbolDCEPass());

  return success();
}
}  // namespace mlir::weft
