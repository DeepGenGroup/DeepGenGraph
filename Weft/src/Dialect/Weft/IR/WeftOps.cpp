#include "Dialect/Weft/IR/PartialDMA.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Interfaces/FunctionImplementation.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/IR/Visitors.h"

#include "Dialect/Weft/IR/WeftDialect.h"
#include "Dialect/Weft/IR/WeftAttributes.h"
#include "Dialect/Weft/IR/WeftEnums.h"

#define GET_OP_CLASSES
#include "Dialect/Weft/IR/WeftOps.cpp.inc"

// move dialect def in this file to make compiler happy
#include "Dialect/Weft/IR/WeftDialect.cpp.inc"
namespace mlir {
namespace weft {

} // namespace weft
} // namespace mlir

namespace mlir {
namespace weft {

LogicalResult SchedBarrierOp::verify() {
  if (getMaskAttr().getValue().getZExtValue() & ~uint64_t(0x0fff))
    return emitOpError("mask must contain only supported bits (0x0000..0x0fff)");
  return success();
}

LogicalResult MemMaskOp::verify() {
  auto type = cast<RankedTensorType>(getResult().getType());
  if (type.getRank() != 2 || !type.hasStaticShape() ||
      llvm::any_of(type.getShape(), [](int64_t dim) { return dim <= 0; }))
    return emitOpError("requires a positive static rank-two i1 tensor");
  return success();
}

LogicalResult ConvertPackOp::verify() {
  if (getInput().getType() != VectorType::get({4}, Float32Type::get(getContext())) ||
      getResult().getType() != VectorType::get({4}, Float16Type::get(getContext())))
    return emitOpError("requires vector<4xf32> -> vector<4xf16>");
  if (getRounding() != "rtz")
    return emitOpError("requires rounding = \"rtz\"");
  return success();
}

LogicalResult PhiloxRand4xOp::verify() {
  if (getResult().getType() !=
      VectorType::get({4}, Float32Type::get(getContext())))
    return emitOpError("requires vector<4xf32> result");
  return success();
}

LogicalResult LDSLoadOp::verify() {
  auto type = cast<MemRefType>(getSource().getType());
  auto space = dyn_cast_or_null<IntegerAttr>(type.getMemorySpace());
  if (!space || space.getInt() != 3)
    return emitOpError("requires address-space-3 storage");
  if (getIndices().size() != unsigned(type.getRank()))
    return emitOpError("requires one anchor index per memref dimension");
  Type element = getResult().getType();
  if (auto vector = dyn_cast<VectorType>(element)) {
    if (vector.getRank() != 1 || vector.isScalable())
      return emitOpError("requires a fixed one-dimensional vector or scalar");
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(type.getStridesAndOffset(strides, offset)) ||
        (!strides.empty() && strides.back() != 1))
      return emitOpError("requires contiguous vector elements");
    element = vector.getElementType();
  }
  if (element != type.getElementType() || !element.isIntOrFloat() ||
      element.getIntOrFloatBitWidth() < 8 ||
      !llvm::isPowerOf2_64(element.getIntOrFloatBitWidth()))
    return emitOpError("requires matching power-of-two byte-sized integer or float elements");
  if (!llvm::isPowerOf2_64(getAlignment()))
    return emitOpError("requires power-of-two alignment");
  return success();
}

llvm::StringRef ReadMatrixFromShmOp::getIntrinsicName() {
  struct Instruction {
    int64_t m, n, bits;
    bool transpose;
    int64_t alt;
    const char *name;
  };
  // Exact fixed-shape HCUDsReadMatrixIntrinsic entries in IntrinsicsHCU.log
  // and NVIDIA Ampere ldmatrix.m8n8.x{1,2,4}[.trans].b16 instructions.
  static constexpr Instruction instructions[] = {
      {32,64,4,false,0,"llvm.hcu.ds.read.m32x64.b4"},
      {32,32,8,false,0,"llvm.hcu.ds.read.m32x32.b8"},
      {32,16,16,false,0,"llvm.hcu.ds.read.m32x16.b16"},
      {32,16,16,false,1,"llvm.hcu.ds.read.m32x16.b16.alt"},
      {32,8,32,false,0,"llvm.hcu.ds.read.m32x8.b32"},
      {32,32,8,false,2,"llvm.hcu.ds.read.m32x32.b8.alt2"},
      {64,16,8,false,4,"llvm.hcu.ds.read.m64x16.b8.alt4"},
      {16,16,32,false,0,"llvm.hcu.ds.read.m16x16.b32"},
      {16,16,32,true,0,"llvm.hcu.ds.read.mt16x16.b32"},
      {16,32,16,true,2,"llvm.hcu.ds.read.mt16x32.b16.alt2"},
      {8,8,16,false,1,"nvvm.ldmatrix.m8n8.x1.b16"},
      {8,8,16,false,2,"nvvm.ldmatrix.m8n8.x2.b16"},
      {8,8,16,false,4,"nvvm.ldmatrix.m8n8.x4.b16"},
      {8,8,16,true,1,"nvvm.ldmatrix.m8n8.x1.trans.b16"},
      {8,8,16,true,2,"nvvm.ldmatrix.m8n8.x2.trans.b16"},
      {8,8,16,true,4,"nvvm.ldmatrix.m8n8.x4.trans.b16"}};
  for (const auto &inst : instructions)
    if (getM() == inst.m && getN() == inst.n &&
        getElementBitWidth() == inst.bits && getTranspose() == inst.transpose &&
        getAlt() == inst.alt)
      return inst.name;
  return {};
}

LogicalResult ReadMatrixFromShmOp::verify() {
  if (getIntrinsicName().empty())
    return emitOpError("unsupported HCU matrix-read combination of m, n, "
                       "element_bit_width, transpose and alt");
  auto src = cast<MemRefType>(getSrc().getType());
  auto space = dyn_cast_or_null<IntegerAttr>(src.getMemorySpace());
  if (!space || space.getInt() != 3)
    return emitOpError("requires shared memory (address space 3)");
  if (!isBlockForm() && getIndices().size() != unsigned(src.getRank()))
    return emitOpError("requires one source index per memref dimension");
  if (!src.getElementType().isIntOrFloat() ||
      src.getElementTypeBitWidth() % 8 != 0)
    return emitOpError("requires byte-addressable integer or floating-point "
                       "source storage; use i8 storage for packed b4 data");
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(src.getStridesAndOffset(strides, offset)))
    return emitOpError("requires a strided source memref");
  if (isBlockForm()) {
    auto result = cast<MemRefType>(getResult().getType());
    if (!getIndices().empty() || getOffset() != 0)
      return emitOpError("block form requires no lane indices and offset=0");
    if (src.getRank() != 2 || !src.hasStaticShape() ||
        result.getShape() != src.getShape() ||
        result.getElementType() != src.getElementType() ||
        !result.getLayout().isIdentity() ||
        (result.getMemorySpaceAsInt() != 0 && result.getMemorySpaceAsInt() != 5))
      return emitOpError("block form requires equal static rank-two source/result "
                         "tiles and a register-space result");
    if (src.getElementTypeBitWidth() != getElementBitWidth())
      return emitOpError("block form element type must match element_bit_width");
    return success();
  }
  auto result = cast<VectorType>(getResult().getType());
  if (result.getRank() != 1 || result.isScalable() ||
      !result.getElementType().isIntOrFloat())
    return emitOpError("requires a fixed one-dimensional integer or "
                       "floating-point result vector");
  return success();
}

#if ENABLE_LAYOUT_INFER

class GemmOp;

namespace {

struct TargetInfo {
  bool isCuda = false;
  bool isCDNA = false;
  unsigned smVersion = 0;
  unsigned warpSize = 32;
  StringRef rawName;
};

enum class GemmInst { MMA, WGMMA };

static bool isHopper(const TargetInfo &info) {
  return info.isCuda && info.smVersion >= 90;
}

static bool isAmpere(const TargetInfo &info) {
  return info.isCuda && info.smVersion >= 80 && info.smVersion < 90;
}

static std::optional<TargetInfo> detectTargetInfo(Operation *op) {
  Operation *cur = op;
  while (cur) {
    if (auto attr = cur->getAttrOfType<StringAttr>("weft.target")) {
      TargetInfo info;
      info.rawName = attr.getValue();
      StringRef value = info.rawName;
      if (value.consume_front("sm_") || value.consume_front("sm")) {
        info.isCuda = true;
        unsigned parsed = 0;
        if (!value.getAsInteger(/*Radix=*/10, parsed)) {
          info.smVersion = parsed;
          info.warpSize = 32;
        }
        return info;
      }
      if (value.consume_front("gfx")) {
        info.isCDNA = value.consume_front("9");
        info.warpSize = info.isCDNA ? 64 : 32;
        return info;
      }
      // Fallthrough—treat unknown string as CUDA-like for now.
      info.isCuda = true;
      info.warpSize = 32;
      return info;
    }
    cur = cur->getParentOp();
  }
  return std::nullopt;
}

static std::string valueToString(OpAsmPrinter &p, Value v) {
  std::string out;
  llvm::raw_string_ostream os(out);
  p.printOperand(v, os);
  os.flush();
  return out;
}

static std::string substituteDimsAndSymbols(AffineExpr expr,
                                            ArrayRef<std::string> dimNames,
                                            ArrayRef<std::string> symNames) {
  std::string raw;
  llvm::raw_string_ostream os(raw);
  expr.print(os);
  os.flush();

  std::string result;
  result.reserve(raw.size() + 32);
  for (size_t i = 0; i < raw.size();) {
    char c = raw[i];
    if ((c == 'd' || c == 's') && i + 1 < raw.size() &&
        std::isdigit(static_cast<unsigned char>(raw[i + 1]))) {
      bool isDim = (c == 'd');
      size_t j = i + 1;
      int idx = 0;
      while (j < raw.size() &&
             std::isdigit(static_cast<unsigned char>(raw[j]))) {
        idx = idx * 10 + (raw[j] - '0');
        ++j;
      }
      if (isDim && idx >= 0 && static_cast<size_t>(idx) < dimNames.size()) {
        result += dimNames[idx];
      } else if (!isDim && idx >= 0 &&
                 static_cast<size_t>(idx) < symNames.size()) {
        result += symNames[idx];
      } else {
        result.append(raw, i, j - i);
      }
      i = j;
      continue;
    }
    result.push_back(c);
    ++i;
  }
  return result;
}

static std::optional<int64_t> inferThreadBlockSize(Operation *op) {
  Operation *cur = op;
  while (cur) {
    if (auto attr = cur->getAttrOfType<IntegerAttr>("weft.threads"))
      return attr.getInt();
    if (auto parallel = dyn_cast<ParallelOp>(cur))
      return parallel.getThreads();
    cur = cur->getParentOp();
  }
  return std::nullopt;
}

static AffineExpr getDimExpr(unsigned idx, MLIRContext *ctx) {
  return mlir::getAffineDimExpr(idx, ctx);
}

static AffineExpr getConstExpr(int64_t value, MLIRContext *ctx) {
  return mlir::getAffineConstantExpr(value, ctx);
}

static AffineExpr floorDivConst(AffineExpr expr, int64_t divisor,
                                MLIRContext *ctx) {
  return expr.floorDiv(divisor);
}

static AffineExpr modConst(AffineExpr expr, int64_t divisor, MLIRContext *ctx) {
  return expr - getConstExpr(divisor, ctx) * floorDivConst(expr, divisor, ctx);
}

static AffineExpr xor2x2(AffineExpr a, AffineExpr b, MLIRContext *ctx) {
  AffineExpr sum = a + b;
  AffineExpr two = getConstExpr(2, ctx);
  return sum - two * floorDivConst(sum, 2, ctx);
}

static AffineExpr xor4x4(AffineExpr a, AffineExpr b, MLIRContext *ctx) {
  AffineExpr i0 = modConst(a, 2, ctx);
  AffineExpr j0 = modConst(b, 2, ctx);
  AffineExpr i1 = floorDivConst(a, 2, ctx);
  AffineExpr j1 = floorDivConst(b, 2, ctx);
  return getConstExpr(2, ctx) * xor2x2(i1, j1, ctx) + xor2x2(i0, j0, ctx);
}

static AffineExpr xor8x8(AffineExpr a, AffineExpr b, MLIRContext *ctx) {
  AffineExpr i0 = modConst(a, 2, ctx);
  AffineExpr j0 = modConst(b, 2, ctx);
  AffineExpr i1 = floorDivConst(a, 2, ctx);
  AffineExpr j1 = floorDivConst(b, 2, ctx);
  return getConstExpr(2, ctx) * xor4x4(i1, j1, ctx) + xor2x2(i0, j0, ctx);
}

static LayoutAttr makeLayoutAttr(OpBuilder &builder,
                                 ArrayRef<int64_t> shape,
                                 ArrayRef<AffineExpr> results) {
  MLIRContext *ctx = builder.getContext();
  auto shapeAttr = builder.getDenseI64ArrayAttr(shape);
  auto map = AffineMap::get(shape.size(), 0, results, ctx);
  return LayoutAttr::get(ctx, shapeAttr, AffineMapAttr::get(map),
                         AffineMapAttr(), IntegerAttr());
}

struct FragmentExpr {
  MLIRContext *ctx;
  SmallVector<int64_t, 2> shape;
  AffineExpr indexExpr;
  int64_t indexExtent = 1;
  AffineExpr threadExpr;
  int64_t threadExtent = 1;
  int64_t replicateSize = 1;

  FragmentExpr repeat(ArrayRef<int64_t> repeats, bool repeatOnThread,
                      bool lowerDimFirst) const {
    assert(repeats.size() == shape.size());
    FragmentExpr next = *this;
    SmallVector<int64_t, 2> oldShape = shape;
    for (size_t i = 0; i < repeats.size(); ++i)
      next.shape[i] *= repeats[i];

    auto substituteDims = [&](AffineExpr expr) {
      for (size_t i = 0; i < oldShape.size(); ++i) {
        if (oldShape[i] <= 0)
          continue;
        AffineExpr dim = getDimExpr(i, ctx);
        expr = expr.replace(dim, modConst(dim, oldShape[i], ctx));
      }
      return expr;
    };

    AffineExpr localIndex = substituteDims(indexExpr);
    AffineExpr localThread = substituteDims(threadExpr);

    AffineExpr repeatsIndex = getConstExpr(0, ctx);
    AffineExpr repeatStride = getConstExpr(1, ctx);

    auto addContribution = [&](int64_t dimIdx) {
      AffineExpr dim = getDimExpr(dimIdx, ctx);
      if (oldShape[dimIdx] <= 0)
        return;
      AffineExpr quotient = floorDivConst(dim, oldShape[dimIdx], ctx);
      repeatsIndex = repeatsIndex + quotient * repeatStride;
      repeatStride =
          repeatStride * getConstExpr(repeats[dimIdx], ctx);
    };

    if (lowerDimFirst) {
      for (int64_t i = static_cast<int64_t>(oldShape.size()) - 1; i >= 0; --i)
        addContribution(i);
    } else {
      for (size_t i = 0; i < oldShape.size(); ++i)
        addContribution(i);
    }

    int64_t repeatProduct = 1;
    for (int64_t value : repeats)
      repeatProduct *= value;

    if (repeatOnThread) {
      next.threadExpr = localThread +
                        getConstExpr(threadExtent, ctx) * repeatsIndex;
      next.threadExtent *= repeatProduct;
      next.indexExpr = localIndex;
    } else {
      next.threadExpr = localThread;
      next.indexExpr =
          localIndex + getConstExpr(indexExtent, ctx) * repeatsIndex;
      next.indexExtent *= repeatProduct;
    }
    next.replicateSize = replicateSize;
    return next;
  }

  FragmentExpr replicate(int64_t repeats) const {
    assert(repeats >= 1 && "replicate factor must be positive");
    FragmentExpr next = *this;
    next.replicateSize *= repeats;
    return next;
  }
};

static FragmentExpr makeFragment8x4(MLIRContext *ctx) {
  FragmentExpr frag;
  frag.ctx = ctx;
  frag.shape = {8, 4};
  AffineExpr i = getDimExpr(0, ctx);
  AffineExpr j = getDimExpr(1, ctx);
  frag.indexExpr = modConst(j, 1, ctx);
  frag.indexExtent = 1;
  frag.threadExpr = floorDivConst(j, 1, ctx) + getConstExpr(4, ctx) * i;
  frag.threadExtent = 32;
  frag.replicateSize = 1;
  return frag;
}

static FragmentExpr makeFragment8x8(MLIRContext *ctx) {
  FragmentExpr frag;
  frag.ctx = ctx;
  frag.shape = {8, 8};
  AffineExpr i = getDimExpr(0, ctx);
  AffineExpr j = getDimExpr(1, ctx);
  frag.indexExpr = modConst(j, 2, ctx);
  frag.indexExtent = 2;
  frag.threadExpr = floorDivConst(j, 2, ctx) + getConstExpr(4, ctx) * i;
  frag.threadExtent = 32;
  frag.replicateSize = 1;
  return frag;
}

static FragmentExpr makeFragment8x16(MLIRContext *ctx) {
  FragmentExpr frag;
  frag.ctx = ctx;
  frag.shape = {8, 16};
  AffineExpr i = getDimExpr(0, ctx);
  AffineExpr j = getDimExpr(1, ctx);
  frag.indexExpr = modConst(j, 4, ctx);
  frag.indexExtent = 4;
  frag.threadExpr = floorDivConst(j, 4, ctx) + getConstExpr(4, ctx) * i;
  frag.threadExtent = 32;
  frag.replicateSize = 1;
  return frag;
}

static FragmentExpr makeFragment8x8Transposed(MLIRContext *ctx) {
  FragmentExpr frag;
  frag.ctx = ctx;
  frag.shape = {8, 8};
  AffineExpr i = getDimExpr(0, ctx);
  AffineExpr j = getDimExpr(1, ctx);
  frag.indexExpr = modConst(i, 2, ctx);
  frag.indexExtent = 2;
  frag.threadExpr = floorDivConst(i, 2, ctx) + getConstExpr(4, ctx) * j;
  frag.threadExtent = 32;
  frag.replicateSize = 1;
  return frag;
}

static LayoutAttr makeFragmentLayout(OpBuilder &builder,
                                     const FragmentExpr &frag) {
  MLIRContext *ctx = builder.getContext();
  auto shapeAttr = builder.getDenseI64ArrayAttr(frag.shape);
  SmallVector<AffineExpr, 1> indexResults = {frag.indexExpr};
  SmallVector<AffineExpr, 1> threadResults = {frag.threadExpr};
  auto indexMap =
      AffineMap::get(frag.shape.size(), 0, indexResults, ctx);
  auto threadMap =
      AffineMap::get(frag.shape.size(), 0, threadResults, ctx);
  auto replicateAttr = builder.getI64IntegerAttr(frag.replicateSize);
  return LayoutAttr::get(ctx, shapeAttr, AffineMapAttr::get(indexMap),
                         AffineMapAttr::get(threadMap), replicateAttr);
}

static std::optional<FragmentExpr>
buildAmpereFragmentC(MLIRContext *ctx, int64_t blockM, int64_t blockN,
                     int64_t warpTileM, int64_t warpTileN) {
  if (warpTileM % 16 != 0 || warpTileN % 8 != 0)
    return std::nullopt;
  if (blockM % warpTileM != 0 || blockN % warpTileN != 0)
    return std::nullopt;

  FragmentExpr base = makeFragment8x8(ctx).repeat({2, 1}, /*repeatOnThread=*/false,
                                                  /*lowerDimFirst=*/true);
  int64_t warpRepeatM = std::max<int64_t>(1, blockM / warpTileM);
  int64_t warpRepeatN = std::max<int64_t>(1, blockN / warpTileN);
  FragmentExpr warpLayout =
      base.repeat({warpRepeatM, warpRepeatN}, /*repeatOnThread=*/true,
                  /*lowerDimFirst=*/false);
  int64_t innerRepeatM = std::max<int64_t>(1, warpTileM / 16);
  int64_t innerRepeatN = std::max<int64_t>(1, warpTileN / 8);
  FragmentExpr blockLayout =
      warpLayout.repeat({innerRepeatM, innerRepeatN},
                        /*repeatOnThread=*/false, /*lowerDimFirst=*/false);
  return blockLayout;
}

static std::optional<FragmentExpr>
buildHopperFragmentC(MLIRContext *ctx, int64_t blockM, int64_t blockN,
                     int64_t warpTileM, int64_t warpTileN) {
  if (warpTileM % 16 != 0 || warpTileN % 8 != 0)
    return std::nullopt;
  if (blockM % warpTileM != 0 || blockN % warpTileN != 0)
    return std::nullopt;

  int64_t warpRepeatN = std::max<int64_t>(1, warpTileN / 8);
  FragmentExpr warpLayout =
      makeFragment8x8(ctx).repeat({2, warpRepeatN}, /*repeatOnThread=*/false,
                                  /*lowerDimFirst=*/false);
  FragmentExpr blockLayout =
      warpLayout.repeat({std::max<int64_t>(1, blockM / warpTileM),
                         std::max<int64_t>(1, blockN / warpTileN)},
                        /*repeatOnThread=*/true, /*lowerDimFirst=*/false);
  FragmentExpr finalLayout =
      blockLayout.repeat({std::max<int64_t>(1, warpTileM / 16), 1},
                         /*repeatOnThread=*/false, /*lowerDimFirst=*/false);
  return finalLayout;
}

static std::optional<FragmentExpr>
buildGemmFragmentA(MLIRContext *ctx, int64_t blockM, int64_t blockN,
                   int64_t blockK, int64_t warpTileM, int64_t warpTileN,
                   int64_t elementBits, bool transposed) {
  if (blockM <= 0 || blockN <= 0 || blockK <= 0 || warpTileM <= 0 ||
      warpTileN <= 0)
    return std::nullopt;
  if (blockM % warpTileM != 0 || blockN % warpTileN != 0)
    return std::nullopt;
  if (warpTileM % 16 != 0 || blockK % 16 != 0)
    return std::nullopt;
  if (elementBits != 8 && elementBits != 16 && elementBits != 32)
    return std::nullopt;

  int64_t warpRepeatM = blockM / warpTileM;
  int64_t warpRepeatN = blockN / warpTileN;

  if (transposed) {
    FragmentExpr base = makeFragment8x8Transposed(ctx).repeat({2, 2}, /*repeatOnThread=*/false,
                                                              /*lowerDimFirst=*/true);
    FragmentExpr warpLayout = base.repeat({1, warpRepeatM}, /*repeatOnThread=*/true,
                                          /*lowerDimFirst=*/false)
                                  .replicate(warpRepeatN);
    FragmentExpr blockLayout = warpLayout.repeat({blockK / 16, warpTileM / 16},
                                                  /*repeatOnThread=*/false,
                                                  /*lowerDimFirst=*/true);
    return blockLayout;
  }

  if (elementBits == 8) {
    if (blockK % 32 != 0)
      return std::nullopt;
    FragmentExpr base = makeFragment8x16(ctx).repeat({2, 2}, /*repeatOnThread=*/false,
                                                     /*lowerDimFirst=*/false);
    FragmentExpr warpLayout = base.repeat({warpRepeatM, 1}, /*repeatOnThread=*/true,
                                          /*lowerDimFirst=*/true)
                                  .replicate(warpRepeatN);
    FragmentExpr blockLayout = warpLayout.repeat({warpTileM / 16, blockK / 32},
                                                  /*repeatOnThread=*/false,
                                                  /*lowerDimFirst=*/false);
    return blockLayout;
  }
  if (elementBits == 16) {
    FragmentExpr base = makeFragment8x8(ctx).repeat({2, 2}, /*repeatOnThread=*/false,
                                    /*lowerDimFirst=*/false);
    FragmentExpr warpLayout = base.repeat({warpRepeatM, 1}, /*repeatOnThread=*/true,
                                          /*lowerDimFirst=*/true)
                                  .replicate(warpRepeatN);
    FragmentExpr blockLayout = warpLayout.repeat({warpTileM / 16, blockK / 16},
                                                  /*repeatOnThread=*/false,
                                                  /*lowerDimFirst=*/false);
    return blockLayout;
  }
  if (blockK % 8 != 0)
    return std::nullopt;
  FragmentExpr base = makeFragment8x4(ctx).repeat({2, 2}, /*repeatOnThread=*/false,
                                                  /*lowerDimFirst=*/false);
  FragmentExpr warpLayout = base.repeat({warpRepeatM, 1}, /*repeatOnThread=*/true,
                                        /*lowerDimFirst=*/true)
                                .replicate(warpRepeatN);
  FragmentExpr blockLayout = warpLayout.repeat({warpTileM / 16, blockK / 8},
                                              /*repeatOnThread=*/false,
                                              /*lowerDimFirst=*/false);
  return blockLayout;
}

static std::optional<FragmentExpr>
buildGemmFragmentB(MLIRContext *ctx, int64_t blockM, int64_t blockN,
                   int64_t blockK, int64_t warpTileM, int64_t warpTileN,
                   bool transposed) {
  if (blockM <= 0 || blockN <= 0 || blockK <= 0 || warpTileM <= 0 ||
      warpTileN <= 0)
    return std::nullopt;
  if (blockM % warpTileM != 0 || blockN % warpTileN != 0)
    return std::nullopt;
  if (warpTileN % 8 != 0 || blockK % 16 != 0)
    return std::nullopt;

  int64_t warpRepeatM = blockM / warpTileM;
  int64_t warpRepeatN = blockN / warpTileN;

  if (transposed) {
    FragmentExpr base = makeFragment8x8(ctx).repeat({1, 2}, /*repeatOnThread=*/false,
                                                    /*lowerDimFirst=*/false);
    FragmentExpr warpLayout = base.replicate(warpRepeatM)
                                  .repeat({warpRepeatN, 1}, /*repeatOnThread=*/true,
                                          /*lowerDimFirst=*/false);
    FragmentExpr blockLayout = warpLayout.repeat({warpTileN / 8, blockK / 16},
                                                  /*repeatOnThread=*/false,
                                                  /*lowerDimFirst=*/false);
    return blockLayout;
  }

  FragmentExpr base = makeFragment8x8Transposed(ctx).repeat({2, 1}, /*repeatOnThread=*/false,
                                                            /*lowerDimFirst=*/false);
  FragmentExpr warpLayout = base.replicate(warpRepeatM)
                                .repeat({1, warpRepeatN}, /*repeatOnThread=*/true,
                                        /*lowerDimFirst=*/true);
  FragmentExpr blockLayout = warpLayout.repeat({blockK / 16, warpTileN / 8},
                                                /*repeatOnThread=*/false,
                                                /*lowerDimFirst=*/true);
  return blockLayout;
}

static LayoutAttr makeLinearLayout(OpBuilder &builder, int64_t rows,
                                   int64_t cols, int64_t linearStride = -1) {
  MLIRContext *ctx = builder.getContext();
  AffineExpr i = getDimExpr(0, ctx);
  AffineExpr j = getDimExpr(1, ctx);
  int64_t stride = (linearStride < 0) ? cols : linearStride;
  AffineExpr expr = i * getConstExpr(stride, ctx) + j;
  SmallVector<AffineExpr, 1> results = {expr};
  return makeLayoutAttr(builder, {rows, cols}, results);
}

static LayoutAttr makePaddedLayout(OpBuilder &builder, int64_t rows,
                                   int64_t cols, int64_t elementBits) {
  int64_t padded = cols;
  if (elementBits > 0 && (elementBits * cols) % 256 == 0)
    padded += 128 / elementBits;
  return makeLinearLayout(builder, rows, cols, padded);
}

static LayoutAttr makeLayoutF64_Kinner(OpBuilder &builder, int64_t rows, int64_t cols) {
  MLIRContext *ctx = builder.getContext();
  AffineExpr i = getDimExpr(0, ctx);
  AffineExpr j = getDimExpr(1, ctx);
  AffineExpr tc = floorDivConst(j, 16, ctx);
  AffineExpr ts = floorDivConst(i, 4, ctx);
  AffineExpr c = modConst(j, 16, ctx);
  AffineExpr s = modConst(i, 4, ctx);
  AffineExpr cSwizzle = floorDivConst(c, 4, ctx) * 4 + xor4x4(modConst(c, 4, ctx), s, ctx);
  AffineExpr index = cSwizzle + s * getConstExpr(16, ctx);
  SmallVector<AffineExpr, 3> results = {tc, ts, index};
  return makeLayoutAttr(builder, {rows, cols}, results);
}

static LayoutAttr makeLayoutF64_Kouter(OpBuilder &builder, int64_t rows, int64_t cols) {
  MLIRContext *ctx = builder.getContext();
  AffineExpr i = getDimExpr(0, ctx);
  AffineExpr j = getDimExpr(1, ctx);
  AffineExpr tc = floorDivConst(j, 16, ctx);
  AffineExpr ts = floorDivConst(i, 4, ctx);
  AffineExpr c = modConst(j, 16, ctx);
  AffineExpr s = modConst(i, 4, ctx);
  AffineExpr cSwizzle = floorDivConst(c, 4, ctx) + xor4x4(modConst(c, 4, ctx), s, ctx) * 4;
  AffineExpr index = cSwizzle + s * getConstExpr(16, ctx);
  SmallVector<AffineExpr, 3> results = {tc, ts, index};
  return makeLayoutAttr(builder, {rows, cols}, results);
}

static LayoutAttr makeQuarterBankSwizzle(OpBuilder &builder, int64_t rows,
                                         int64_t cols, int64_t elementBits) {
  MLIRContext *ctx = builder.getContext();
  int64_t vectorSize = 128 / elementBits;
  AffineExpr i = getDimExpr(0, ctx);
  AffineExpr j = getDimExpr(1, ctx);
  AffineExpr ts = floorDivConst(i, 8, ctx);
  AffineExpr s = modConst(i, 8, ctx);
  AffineExpr block = floorDivConst(j, vectorSize, ctx);
  AffineExpr tc = floorDivConst(block, 2, ctx);
  AffineExpr c = modConst(block, 2, ctx);
  AffineExpr vec = modConst(j, vectorSize, ctx);
  AffineExpr cSwizzle = xor2x2(c, floorDivConst(s, 4, ctx), ctx);
  AffineExpr index = vec +
                     (cSwizzle + s * getConstExpr(2, ctx)) *
                         getConstExpr(vectorSize, ctx);
  SmallVector<AffineExpr, 3> results = {tc, ts, index};
  return makeLayoutAttr(builder, {rows, cols}, results);
}

static LayoutAttr makeHalfBankSwizzle(OpBuilder &builder, int64_t rows,
                                      int64_t cols, int64_t elementBits) {
  MLIRContext *ctx = builder.getContext();
  int64_t vectorSize = 128 / elementBits;
  AffineExpr i = getDimExpr(0, ctx);
  AffineExpr j = getDimExpr(1, ctx);
  AffineExpr ts = floorDivConst(i, 8, ctx);
  AffineExpr s = modConst(i, 8, ctx);
  AffineExpr block = floorDivConst(j, vectorSize, ctx);
  AffineExpr tc = floorDivConst(block, 4, ctx);
  AffineExpr c = modConst(block, 4, ctx);
  AffineExpr vec = modConst(j, vectorSize, ctx);
  AffineExpr cSwizzle = xor4x4(c, floorDivConst(s, 2, ctx), ctx);
  AffineExpr index = vec +
                     (cSwizzle + s * getConstExpr(4, ctx)) *
                         getConstExpr(vectorSize, ctx);
  SmallVector<AffineExpr, 3> results = {tc, ts, index};
  return makeLayoutAttr(builder, {rows, cols}, results);
}

static LayoutAttr makeFullBankSwizzle(OpBuilder &builder, int64_t rows,
                                      int64_t cols, int64_t elementBits) {
  MLIRContext *ctx = builder.getContext();
  int64_t vectorSize = 128 / elementBits;
  AffineExpr i = getDimExpr(0, ctx);
  AffineExpr j = getDimExpr(1, ctx);
  AffineExpr ts = floorDivConst(i, 8, ctx);
  AffineExpr s = modConst(i, 8, ctx);
  AffineExpr block = floorDivConst(j, vectorSize, ctx);
  AffineExpr tc = floorDivConst(block, 8, ctx);
  AffineExpr c = modConst(block, 8, ctx);
  AffineExpr vec = modConst(j, vectorSize, ctx);
  AffineExpr cSwizzle = xor8x8(c, s, ctx);
  AffineExpr index = vec +
                     (cSwizzle + s * getConstExpr(8, ctx)) *
                         getConstExpr(vectorSize, ctx);
  SmallVector<AffineExpr, 3> results = {tc, ts, index};
  return makeLayoutAttr(builder, {rows, cols}, results);
}

static LayoutAttr buildAmpereSharedLayout(OpBuilder &builder, MemRefType type,
                                          bool kInner) {
  if (type.getRank() < 2)
    return LayoutAttr();
  ArrayRef<int64_t> shape = type.getShape();
  int64_t stride = shape[shape.size() - 2];
  int64_t cont = shape.back();
  int64_t elementBits = type.getElementTypeBitWidth();
  if (elementBits == 0)
    return LayoutAttr();

  if (elementBits == 64){
    if (!kInner && cont % 16 == 0) //float64 KxN
      return makeLayoutF64_Kouter(builder, stride, cont);
    if (kInner && cont % 16 == 0) //float64 NxK
      return makeLayoutF64_Kinner(builder, stride, cont);
    return makePaddedLayout(builder, stride, cont, elementBits);
  }

  int64_t vectorSize = 128 / elementBits;
  if (!kInner && elementBits == 8)
    return makePaddedLayout(builder, stride, cont, elementBits);
  if (cont % (vectorSize * 8) == 0)
    return makeFullBankSwizzle(builder, stride, cont, elementBits);
  if (cont % (vectorSize * 4) == 0)
    return makeHalfBankSwizzle(builder, stride, cont, elementBits);
  return makePaddedLayout(builder, stride, cont, elementBits);
}

static LayoutAttr buildHopperSharedLayout(OpBuilder &builder, MemRefType type,
                                          bool kInner) {
  if (type.getRank() < 2)
    return LayoutAttr();
  ArrayRef<int64_t> shape = type.getShape();
  int64_t stride = shape[shape.size() - 2];
  int64_t cont = shape.back();
  int64_t elementBits = type.getElementTypeBitWidth();
  if (elementBits == 0)
    return LayoutAttr();
  
  if (elementBits == 64){
    if (!kInner && cont % 16 == 0) //float64 KxN
      return makeLayoutF64_Kouter(builder, stride, cont);
    if (kInner && cont % 16 == 0) //float64 NxK
      return makeLayoutF64_Kinner(builder, stride, cont);
    return makeQuarterBankSwizzle(builder, stride, cont, elementBits);
  }

  int64_t vectorSize = 128 / elementBits;
  if (cont % (vectorSize * 8) == 0)
    return makeFullBankSwizzle(builder, stride, cont, elementBits);
  if (cont % (vectorSize * 4) == 0)
    return makeHalfBankSwizzle(builder, stride, cont, elementBits);
  if (cont % (vectorSize * 2) == 0)
    return makeQuarterBankSwizzle(builder, stride, cont, elementBits);
  if (cont % vectorSize == 0)
    return makeLinearLayout(builder, stride, cont);
  return LayoutAttr();
}

static GemmInst inferGemmInst(const TargetInfo &info, int64_t blockSize,
                              int64_t M, int64_t N) {
  if (isHopper(info) && blockSize % 128 == 0 && M >= 64 && N >= 64)
    return GemmInst::WGMMA;
  return GemmInst::MMA;
}

static FailureOr<std::array<int64_t, 2>> extractMatrixShape(MemRefType type) {
  if (type.getRank() < 2)
    return failure();
  int64_t rows = type.getDimSize(type.getRank() - 2);
  int64_t cols = type.getDimSize(type.getRank() - 1);
  if (rows < 0 || cols < 0)
    return failure();
  return std::array<int64_t, 2>{rows, cols};
}

static DenseI64ArrayAttr buildShapeAttr(OpBuilder &builder,
                                        ArrayRef<int64_t> dims) {
  return builder.getDenseI64ArrayAttr(dims);
}

static LayoutAttr buildLinearLayoutAttr(OpBuilder &builder,
                                        ArrayRef<int64_t> dims, int64_t stride,
                                        bool transpose) {
  assert(dims.size() == 2 && "expect 2-D layout");
  int64_t rows = dims[0];
  int64_t cols = dims[1];
  if (transpose)
    std::swap(rows, cols);
  DenseI64ArrayAttr shapeAttr = buildShapeAttr(builder, {rows, cols});

  MLIRContext *ctx = builder.getContext();
  AffineExpr row = builder.getAffineDimExpr(0);
  AffineExpr col = builder.getAffineDimExpr(1);
  AffineExpr expr = row * builder.getAffineConstantExpr(stride) + col;
  auto indexMap = AffineMapAttr::get(AffineMap::get(2, 0, expr, ctx));

  return LayoutAttr::get(ctx, shapeAttr, indexMap, AffineMapAttr(),
                         IntegerAttr());
}

static LayoutAttr buildSharedLayoutForType(OpBuilder &builder, MemRefType type,
                                           bool transpose) {
  auto maybeShape = extractMatrixShape(type);
  if (failed(maybeShape))
    return LayoutAttr();
  auto dims = *maybeShape;
  int64_t elementBits = type.getElementTypeBitWidth();
  int64_t cols = transpose ? dims[0] : dims[1];
  int64_t padded = cols;
  if (elementBits > 0 && (elementBits * cols) % 256 == 0)
    padded += 128 / elementBits;
  return buildLinearLayoutAttr(builder, {dims[0], dims[1]}, padded, transpose);
}

static LayoutAttr buildFragmentLayoutAttr(OpBuilder &builder,
                                          MemRefType type,
                                          int64_t tileRows, int64_t tileCols,
                                          unsigned warpSize) {
  auto maybeShape = extractMatrixShape(type);
  if (failed(maybeShape))
    return LayoutAttr();
  auto dims = *maybeShape;
  DenseI64ArrayAttr shapeAttr = buildShapeAttr(builder, {dims[0], dims[1]});
  MLIRContext *ctx = builder.getContext();

  AffineExpr row = builder.getAffineDimExpr(0);
  AffineExpr col = builder.getAffineDimExpr(1);
  AffineExpr index =
      row * builder.getAffineConstantExpr(dims[1]) + col;
  auto indexMap = AffineMapAttr::get(AffineMap::get(2, 0, index, ctx));

  int64_t laneM = std::max<int64_t>(1, std::min<int64_t>(tileRows, 16));
  int64_t laneN = std::max<int64_t>(1, std::min<int64_t>(tileCols, 8));
  // Clamp to warp size to avoid producing values outside of lane bounds.
  if (laneM * laneN > static_cast<int64_t>(warpSize)) {
    laneN = std::max<int64_t>(1, warpSize / laneM);
  }
  AffineExpr lane =
      (row % laneM) * builder.getAffineConstantExpr(laneN) + (col % laneN);
  auto threadMap = AffineMapAttr::get(AffineMap::get(2, 0, lane, ctx));
  auto replicate = builder.getI64IntegerAttr(1);
  return LayoutAttr::get(ctx, shapeAttr, indexMap, threadMap, replicate);
}

static std::optional<int64_t> tryComputeStaticElementCount(MemRefType type) {
  int64_t total = 1;
  for (int64_t dim : type.getShape()) {
    if (dim < 0)
      return std::nullopt;
    total *= dim;
  }
  return total;
}

static LayoutAttr buildDefaultLinearLayout(OpBuilder &builder, MemRefType type,
                                           bool attachThreadMap) {
  ArrayRef<int64_t> shape = type.getShape();
  for (int64_t dim : shape) {
    if (dim < 0)
      return LayoutAttr();
  }
  SmallVector<int64_t> dims(shape.begin(), shape.end());
  if (dims.empty())
    dims.push_back(1);
  auto shapeAttr = builder.getDenseI64ArrayAttr(dims);
  MLIRContext *ctx = builder.getContext();
  AffineExpr expr = builder.getAffineConstantExpr(0);
  if (!dims.empty()) {
    int64_t stride = 1;
    for (int64_t dim = static_cast<int64_t>(dims.size()) - 1; dim >= 0; --dim) {
      AffineExpr dimExpr = builder.getAffineDimExpr(dim);
      expr = expr + dimExpr * builder.getAffineConstantExpr(stride);
      int64_t size = std::max<int64_t>(1, dims[dim]);
      stride *= size;
    }
  }
  auto indexMap =
      AffineMapAttr::get(AffineMap::get(dims.size(), 0, expr, ctx));
  AffineMapAttr threadMap;
  if (attachThreadMap) {
    AffineExpr lane = builder.getAffineConstantExpr(0);
    threadMap =
        AffineMapAttr::get(AffineMap::get(dims.size(), 0, lane, ctx));
  }
  return LayoutAttr::get(ctx, shapeAttr, indexMap, threadMap, IntegerAttr());
}

static LayoutAttr attachReplicate(LayoutAttr layout, OpBuilder &builder,
                                  int64_t replicate) {
  if (!layout || replicate <= 1)
    return layout;
  return LayoutAttr::get(layout.getContext(), layout.getInputShape(),
                         layout.getForwardIndex(), layout.getForwardThread(),
                         builder.getI64IntegerAttr(replicate));
}

static LayoutAttr inferSharedLayoutForType(OpBuilder &builder,
                                           MemRefType type) {
  LayoutAttr layout = buildSharedLayoutForType(builder, type,
                                               /*transpose=*/false);
  if (!layout)
    layout = buildDefaultLinearLayout(builder, type,
                                      /*attachThreadMap=*/false);
  return layout;
}

static LayoutAttr inferFragmentLayoutForType(OpBuilder &builder,
                                             MemRefType type,
                                             const TargetInfo *targetInfo) {
  unsigned warpSize = targetInfo ? targetInfo->warpSize : 32;
  LayoutAttr layout;
  auto maybeShape = extractMatrixShape(type);
  if (succeeded(maybeShape)) {
    int64_t tileRows = (*maybeShape)[0];
    int64_t tileCols = (*maybeShape)[1];
    layout =
        buildFragmentLayoutAttr(builder, type, tileRows, tileCols, warpSize);
  }
  if (!layout)
    layout = buildDefaultLinearLayout(builder, type,
                                      /*attachThreadMap=*/true);
  return layout;
}

static bool valueHandledBySpecializedInference(Value buffer) {
  return llvm::any_of(buffer.getUsers(), [](Operation *user) {
    return isa<GemmOp>(user);
  });
}

static LayoutAttr inferLayoutForAllocBuffer(OpBuilder &builder,
                                            AllocBufferOp alloc,
                                            const TargetInfo *targetInfo,
                                            int64_t threadCount) {
  auto memType = dyn_cast<MemRefType>(alloc.getResult().getType());
  if (!memType)
    return LayoutAttr();

  LayoutAttr layout;
  switch (alloc.getMemorySpace()) {
  case attr::MemorySpace::Shared:
    layout = inferSharedLayoutForType(builder, memType);
    break;
  case attr::MemorySpace::Local:
    layout = inferFragmentLayoutForType(builder, memType, targetInfo);
    break;
  case attr::MemorySpace::Global:
  default:
    layout = buildDefaultLinearLayout(builder, memType,
                                      /*attachThreadMap=*/false);
    break;
  }
  if (!layout)
    return LayoutAttr();

  if (auto elements = tryComputeStaticElementCount(memType)) {
    if (*elements == 1)
      layout = attachReplicate(
          layout, builder, std::max<int64_t>(int64_t(1), threadCount));
  }
  return layout;
}

static std::pair<int64_t, int64_t>
computeWarpPartition(attr::GemmWarpPolicy policy, int64_t M, int64_t N,
                     int64_t blockSize, const TargetInfo &target) {
  int64_t warpSize = target.warpSize;
  int64_t numWarps = warpSize ? blockSize / warpSize : 1;
  int64_t kMPerWarp = 16;
  int64_t kNPerWarp = target.isCuda && target.smVersion >= 70 ? 8 : 16;
  if (M == 0 || N == 0 || numWarps == 0)
    return {1, 1};

  int64_t mWarp = 1;
  int64_t nWarp = numWarps;
  switch (policy) {
  case attr::GemmWarpPolicy::FullRow: {
    mWarp = numWarps;
    if (M % (mWarp * kMPerWarp) != 0) {
      int64_t maxMWarp = std::max<int64_t>(1, M / kMPerWarp);
      mWarp = std::max<int64_t>(1, std::min<int64_t>(numWarps, maxMWarp));
      nWarp = std::max<int64_t>(1, numWarps / mWarp);
    } else {
      nWarp = std::max<int64_t>(1, numWarps / mWarp);
    }
    break;
  }
  case attr::GemmWarpPolicy::FullCol: {
    nWarp = numWarps;
    if (N % (nWarp * kNPerWarp) != 0) {
      int64_t maxNWarp = std::max<int64_t>(1, N / kNPerWarp);
      nWarp = std::max<int64_t>(1, std::min<int64_t>(numWarps, maxNWarp));
      mWarp = std::max<int64_t>(1, numWarps / nWarp);
    } else {
      mWarp = std::max<int64_t>(1, numWarps / nWarp);
    }
    break;
  }
  case attr::GemmWarpPolicy::Square:
  default: {
    float idealRatio = N > 0 ? static_cast<float>(M) / static_cast<float>(N)
                             : 1.0f;
    float bestScore = std::numeric_limits<float>::max();
    for (int64_t m = 1; m <= numWarps; ++m) {
      if (numWarps % m != 0)
        continue;
      int64_t n = numWarps / m;
      float mPerWarp = static_cast<float>(M) / (m * kMPerWarp);
      float nPerWarp = static_cast<float>(N) / (n * kNPerWarp);
      if (mPerWarp < 1 || nPerWarp < 1)
        continue;
      float score = std::abs(mPerWarp / nPerWarp - idealRatio);
      if (score < bestScore) {
        bestScore = score;
        mWarp = m;
        nWarp = n;
      }
    }
    break;
  }
  }
  if (mWarp <= 0)
    mWarp = 1;
  if (nWarp <= 0)
    nWarp = 1;
  return {mWarp, nWarp};
}

} // namespace

#endif

//===----------------------------------------------------------------------===//
// -- KernelOp --
//===----------------------------------------------------------------------===//
void KernelOp::build(OpBuilder &builder, OperationState &state, StringRef name, FunctionType type) {
  state.addAttribute(SymbolTable::getSymbolAttrName(), builder.getStringAttr(name));
  state.addAttribute(getFunctionTypeAttrName(state.name), TypeAttr::get(type));
  state.addRegion();
}

LogicalResult KernelOp::verify() {
  auto typeAttr = getFunctionTypeAttr();
  if (!typeAttr)
    return emitOpError("requires a 'function_type' attribute");

  auto functionType = llvm::dyn_cast<FunctionType>(typeAttr.getValue());
  if (!functionType)
    return emitOpError("requires a function type");

  // 验证区域参数
  if (getBody(0)->getNumArguments() != functionType.getNumInputs())
    return emitOpError("region argument count does not match function type");

  for (unsigned i = 0; i < getBody(0)->getNumArguments(); ++i) {
    if (getBody(0)->getArgument(i).getType() != functionType.getInput(i))
      return emitOpError("region argument type mismatch");
  }

  return success();
}

ParseResult KernelOp::parse(OpAsmParser &parser, OperationState &result) {
  auto buildFuncType = [](Builder &builder, ArrayRef<Type> argTypes,
                          ArrayRef<Type> results,
                          function_interface_impl::VariadicFlag,
                          std::string &) {
    return builder.getFunctionType(argTypes, results);
  };

  return function_interface_impl::parseFunctionOp(
      parser, result, /*allowVariadic=*/false,
      getFunctionTypeAttrName(result.name), buildFuncType,
      getArgAttrsAttrName(result.name), getResAttrsAttrName(result.name));
}

void KernelOp::print(OpAsmPrinter &p) {
  function_interface_impl::printFunctionOp(
      p, *this, /*isVariadic=*/false, getFunctionTypeAttrName(),
      getArgAttrsAttrName(), getResAttrsAttrName());
}

//===----------------------------------------------------------------------===//
// -- ParallelOp --
//===----------------------------------------------------------------------===//
void ParallelOp::getAsmBlockArgumentNames(::mlir::Region &region,
                                          ::mlir::OpAsmSetValueNameFn setNameFn) {
  if (&region != &getRegion() || region.empty())
    return;
  static constexpr const char *kNames[] = {"bz", "by", "bx"};
  unsigned count = std::min<unsigned>(region.front().getNumArguments(),
                                      std::size(kNames));
  for (unsigned i = 0; i < count; ++i)
    setNameFn(region.front().getArgument(i), kNames[i]);
}

void ParallelOp::build(OpBuilder &builder, OperationState &state,
                      llvm::ArrayRef<int64_t> ranges, int64_t thread_num) {
  state.addAttribute("threads", builder.getI64IntegerAttr(thread_num));
  state.addAttribute("ranges", builder.getDenseI64ArrayAttr(ranges));
  state.addRegion();
  // Region *region = state.regions[0].get();
  // Block *entry = new Block();
  // region->push_back(entry);
  // for (unsigned i=0; i<ranges.size(); ++i) {
  //   entry->addArgument(builder.getIndexType(), state.location);
  // }
}

ParseResult ParallelOp::parse(OpAsmParser &parser, OperationState &result) {
  // 解析迭代变量列表: (%arg1, %arg2)
  SmallVector<OpAsmParser::Argument, 4> inductionVars;
  if (parser.parseArgumentList(inductionVars, AsmParser::Delimiter::Paren))
    return failure();
  // 解析等号和范围: = (8, 8)
  if (parser.parseEqual() || parser.parseLParen())
    return failure();
  SmallVector<int64_t> ranges;
  if (parser.parseCommaSeparatedList([&]() {
        int64_t range;
        if (parser.parseInteger(range))
          return failure();
        ranges.push_back(range);
        return success();
      }) || parser.parseRParen())
    return failure();
  // 解析线程数量: , threads=128
  int64_t threads = 0;
  if (parser.parseComma() || parser.parseKeyword("threads") || 
      parser.parseEqual() || parser.parseInteger(threads))
    return failure();
  // 添加属性
  result.addAttribute("ranges", parser.getBuilder().getDenseI64ArrayAttr(ranges));
  result.addAttribute("threads", parser.getBuilder().getI64IntegerAttr(threads));
  // 解析区域
  Region *body = result.addRegion();
  if (parser.parseRegion(*body, inductionVars))
    return failure();
  return success();
}

void ParallelOp::print(OpAsmPrinter &p) {
  // 打印迭代变量: (%arg1, %arg2)
  p << " (";
  llvm::interleaveComma(getBody(0)->getArguments(), p, [&](BlockArgument arg) {
    p << arg;
  });
  p << ")";
  // 打印范围和线程配置: = (8, 8), threads=128
  p << " = (";
  auto grid = getGrid();
  llvm::interleaveComma(grid, p);
  p << "), threads = " << getThreadNum();
  // 打印区域（不打印终止符）
  p << " ";
  p.printRegion(getRegion(), /*printEntryBlockArgs=*/false, /*printBlockTerminators=*/false);
}

#if ENABLE_LAYOUT_INFER
LogicalResult ParallelOp::inferLayout(OpBuilder &builder,
                                      DenseMap<Value, Attribute> &layoutMap) {
  bool updated = false;
  auto targetInfo = detectTargetInfo(getOperation());
  int64_t threadCount = getThreadNum();

  // Seed layouts for buffers that do not have a dedicated inference routine.
  getRegion().walk([&](AllocBufferOp alloc) {
    if (auto parent = alloc->getParentOfType<ParallelOp>())
      if (parent != *this)
        return;
    Value buffer = alloc.getResult();
    if (layoutMap.count(buffer))
      return;
    if (valueHandledBySpecializedInference(buffer))
      return;
    LayoutAttr layout =
        inferLayoutForAllocBuffer(builder, alloc,
                                  targetInfo ? &*targetInfo : nullptr,
                                  threadCount);
    if (!layout)
      return;
    if (layoutMap.try_emplace(buffer, layout).second)
      updated = true;
  });

  WalkResult walkResult =
      getRegion().walk([&](Operation *nested) -> WalkResult {
        if (auto innerParallel = dyn_cast<ParallelOp>(nested)) {
          if (innerParallel == *this)
            return WalkResult::advance();
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPoint(innerParallel);
          auto result = innerParallel.inferLayout(builder, layoutMap);
          if (failed(result))
            return WalkResult::interrupt();
          updated |= succeeded(result);
          return WalkResult::skip();
        }
        if (auto gemm = dyn_cast<GemmOp>(nested)) {
          OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPoint(gemm);
          auto result = gemm.inferLayout(builder, layoutMap);
          if (failed(result))
            return WalkResult::interrupt();
          updated |= succeeded(result);
        }
        return WalkResult::advance();
      });
  if (walkResult.wasInterrupted())
    return failure();
  return success(updated);
}
#endif

//===----------------------------------------------------------------------===//
// -- BlockOp --
//===----------------------------------------------------------------------===//
void BlockOp::build(OpBuilder &builder, OperationState &state, ArrayRef<int64_t> ranges, BodyBuilderFn bodyBuilder) {
  OpBuilder::InsertionGuard guard(builder);
  
  state.addAttribute("ranges", builder.getDenseI64ArrayAttr(ranges));

  Region *bodyRegion = state.addRegion();
  Block *bodyBlock = builder.createBlock(bodyRegion);
  llvm::SmallVector<Value> inductionVars;
  for (int64_t range : ranges) {
    inductionVars.push_back(bodyBlock->addArgument(builder.getIndexType(), state.location));
  }
  if (!bodyBuilder) {
    ensureTerminator(*bodyRegion, builder, state.location);
  } else {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(bodyBlock);
    bodyBuilder(inductionVars);
    builder.create<EndOp>(state.location);
  }
}

ParseResult BlockOp::parse(OpAsmParser &parser, OperationState &result) {
  // 解析参数列表: (%arg3, %arg4)
  SmallVector<OpAsmParser::Argument, 4> blockArgs;
  if (parser.parseArgumentList(blockArgs, OpAsmParser::Delimiter::Paren))  // 解析 "to" 关键字
    return failure();
  if (parser.parseKeyword("to"))  // 解析边界列表: (128, 128)
    return failure();
  SmallVector<int64_t, 4> ranges;
  if (parser.parseCommaSeparatedList(
        OpAsmParser::Delimiter::Paren,
        [&]() -> ParseResult {
          int64_t range;
          if (parser.parseInteger(range))
            return failure();
          ranges.push_back(range);
          return success();
        }))
    return failure();
  Region *body = result.addRegion();
  if (parser.parseRegion(*body, blockArgs))  // 解析区域 { ... }
    return failure();
  if (parser.parseOptionalAttrDict(result.attributes))  // 解析可选的属性字典
    return failure();
  if (!ranges.empty()) {  // 将边界添加到属性中
    result.addAttribute("ranges", parser.getBuilder().getDenseI64ArrayAttr(ranges));
  }
  return success();
}

void BlockOp::print(OpAsmPrinter &p) {
  // 打印迭代变量: (%arg1, %arg2)
  p << " (";
  llvm::interleaveComma(getBody(0)->getArguments(), p, [&](BlockArgument arg) {
    p << arg;
  });
  p << ")";
  // 打印范围和线程配置: = (8, 8), threads=128
  p << " to (";
  auto ranges = getBlockRanges();
  llvm::interleaveComma(ranges, p);
  p << ")";
  // 打印区域（不打印终止符）
  p << " ";
  p.printRegion(getRegion(), /*printEntryBlockArgs=*/false, /*printBlockTerminators=*/false);
}

LogicalResult BlockOp::verify() {   // 暂时关闭block op的验证方法
  // auto &blockBody = getRegion();
  // if (blockBody.empty()) {
  //   return emitOpError("block must have a body");
  // }
  // auto &block = blockBody.front();
  // bool hasAffineLoadOp = false;
  // bool hasAffineStoreOp = false;
  
  // for (auto &op : block.getOperations()) {
  //   if (isa<affine::AffineLoadOp>(op)) {    // 检查是否是affine.load操作
  //     hasAffineLoadOp = true;
  //   }
  //   else if (isa<affine::AffineStoreOp>(op)) {    // 检查是否是affine.store操作  
  //     hasAffineStoreOp = true;
  //   }
  //   // 如果已经找到两种操作，可以提前退出
  //   if (hasAffineLoadOp && hasAffineStoreOp) {
  //     break;
  //   }
  // }
  // // 验证结果
  // if (!hasAffineLoadOp) {
  //   return emitOpError("block must contain at least one affine.load operation");
  // }
  // if (!hasAffineStoreOp) {
  //   return emitOpError("block must contain at least one affine.store operation");
  // }
  return success();
}

//===----------------------------------------------------------------------===//
// -- ForOp --
//===----------------------------------------------------------------------===//
void ForOp::build(OpBuilder &builder, OperationState &state, 
                  int64_t lowerBound, int64_t upperBound, int64_t step, 
                  BodyBuilderFn bodyBuilder) {
  OpBuilder::InsertionGuard guard(builder);

  state.addAttribute("lower", builder.getI64IntegerAttr(lowerBound));
  state.addAttribute("upper", builder.getI64IntegerAttr(upperBound));
  state.addAttribute("step", builder.getI64IntegerAttr(step));

  Region *bodyRegion = state.addRegion();
  Block *bodyBlock = builder.createBlock(bodyRegion);
  auto iv = bodyBlock->addArgument(builder.getIndexType(), state.location);
  if (!bodyBuilder) {
    ensureTerminator(*bodyRegion, builder, state.location);
  } else {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToStart(bodyBlock);
    bodyBuilder(iv);
    builder.create<EndOp>(state.location);
  }
}

ParseResult ForOp::parse(OpAsmParser &parser, OperationState &result) {
  // 解析格式：weft.for %arg1 = 0 to 1024 step = 32 { ... }
  OpAsmParser::UnresolvedOperand inductionVar;
  IntegerAttr lowerAttr, upperAttr, stepAttr;

  if (parser.parseOperand(inductionVar) || parser.parseEqual())  // 解析循环变量 "%arg1 ="
    return failure();
  auto builder = parser.getBuilder();
  if (parser.parseAttribute(lowerAttr, builder.getIntegerType(64), "lower", result.attributes))  // 解析下界
    return failure();
  if (parser.parseKeyword("to"))  // 解析 "to"
    return failure();
  if (parser.parseAttribute(upperAttr, builder.getIntegerType(64), "upper", result.attributes))  // 解析上界
    return failure();
  if (parser.parseKeyword("step") || parser.parseEqual())  // 解析 "step ="
    return failure();
  if (parser.parseAttribute(stepAttr, builder.getIntegerType(64), "step", result.attributes))  // 解析步长
    return failure();

  std::unique_ptr<Region> region = std::make_unique<Region>();  // 解析区域
  llvm::SmallVector<OpAsmParser::Argument, 4> regionArgs;  // 解析区域参数类型（循环变量）
  llvm::SmallVector<Type, 4> regionArgTypes;

  regionArgTypes.push_back(builder.getIndexType());  // 循环变量类型为index
  if (parser.parseArgumentList(regionArgs, OpAsmParser::Delimiter::Paren, true) || parser.parseRegion(*region, regionArgs))
    return failure();
  result.addRegion(std::move(region));
  return success();
}

void ForOp::print(OpAsmPrinter &p) {
  p << " ";
  p << getInductionVar() << " = " << getLower();  // 打印循环变量 //打印下界
  p << " to " << getUpper(); // 打印上界
  if (getStep() > 1) {
    p << " step = " << getStep();  // 打印步长
  }
  p << " ";
  p.printRegion(getRegion(), /*printEntryBlockArgs=*/false, /*printBlockTerminators=*/false);
}

//===----------------------------------------------------------------------===//
// -- IfOp --
//===----------------------------------------------------------------------===//
LogicalResult IfOp::verify() {
  IntegerSet set = getCondition();
  if (getOperands().size() != set.getNumInputs()) {
    return emitOpError("expects ")
           << set.getNumInputs() << " condition operands ("
           << set.getNumDims() << " dims + " << set.getNumSymbols()
           << " symbols), but got " << getOperands().size();
  }
  return success();
}

ParseResult IfOp::parse(OpAsmParser &parser, OperationState &result) {
  Builder &builder = parser.getBuilder();
  IntegerSetAttr conditionAttr;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> dimOperands;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> symbolOperands;
  SmallVector<OpAsmParser::UnresolvedOperand, 8> allOperands;

  // Syntax:
  //   weft.ifop #set(%d0, %d1)[%s0] { ... } else { ... }
  if (parser.parseAttribute(conditionAttr))
    return failure();
  result.addAttribute("condition", conditionAttr);

  if (parser.parseOperandList(dimOperands, OpAsmParser::Delimiter::Paren))
    return failure();

  if (succeeded(parser.parseOptionalLSquare())) {
    if (parser.parseOperandList(symbolOperands) || parser.parseRSquare())
      return failure();
  }

  IntegerSet set = conditionAttr.getValue();
  if (dimOperands.size() != set.getNumDims()) {
    return parser.emitError(parser.getCurrentLocation())
           << "expected " << set.getNumDims()
           << " dim operands for IntegerSet, but got " << dimOperands.size();
  }
  if (symbolOperands.size() != set.getNumSymbols()) {
    return parser.emitError(parser.getCurrentLocation())
           << "expected " << set.getNumSymbols()
           << " symbol operands for IntegerSet, but got "
           << symbolOperands.size();
  }

  allOperands.append(dimOperands.begin(), dimOperands.end());
  allOperands.append(symbolOperands.begin(), symbolOperands.end());
  if (parser.resolveOperands(allOperands, builder.getIndexType(), result.operands))
    return failure();

  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();

  Region *thenRegion = result.addRegion();
  if (parser.parseRegion(*thenRegion))
    return failure();

  if (succeeded(parser.parseOptionalKeyword("else"))) {
    Region *elseRegion = result.addRegion();
    if (parser.parseRegion(*elseRegion))
      return failure();
  } else {
    result.addRegion();
  }

  return success();
}

void IfOp::print(OpAsmPrinter &p) {
  IntegerSet set = getCondition();
  auto operands = getOperands();
  const unsigned numDims = set.getNumDims();
  const unsigned numSymbols = set.getNumSymbols();

  auto valueToStringLocal = [&](Value v) {
    std::string out;
    llvm::raw_string_ostream os(out);
    p.printOperand(v, os);
    os.flush();
    return out;
  };
  auto substituteLocal = [&](AffineExpr expr,
                             ArrayRef<std::string> dimNames,
                             ArrayRef<std::string> symNames) {
    std::string raw;
    llvm::raw_string_ostream os(raw);
    expr.print(os);
    os.flush();

    std::string result;
    result.reserve(raw.size() + 32);
    for (size_t i = 0; i < raw.size();) {
      char c = raw[i];
      if ((c == 'd' || c == 's') && i + 1 < raw.size() &&
          std::isdigit(static_cast<unsigned char>(raw[i + 1]))) {
        bool isDim = (c == 'd');
        size_t j = i + 1;
        int idx = 0;
        while (j < raw.size() &&
               std::isdigit(static_cast<unsigned char>(raw[j]))) {
          idx = idx * 10 + (raw[j] - '0');
          ++j;
        }
        if (isDim && idx >= 0 && static_cast<size_t>(idx) < dimNames.size()) {
          result += dimNames[idx];
        } else if (!isDim && idx >= 0 &&
                   static_cast<size_t>(idx) < symNames.size()) {
          result += symNames[idx];
        } else {
          result.append(raw, i, j - i);
        }
        i = j;
        continue;
      }
      result.push_back(c);
      ++i;
    }
    return result;
  };

  SmallVector<std::string, 4> dimNames;
  SmallVector<std::string, 4> symNames;
  dimNames.reserve(numDims);
  symNames.reserve(numSymbols);
  for (Value v : operands.take_front(numDims))
    dimNames.push_back(valueToStringLocal(v));
  for (Value v : operands.drop_front(numDims).take_front(numSymbols))
    symNames.push_back(valueToStringLocal(v));

  p << " (";
  auto constraints = set.getConstraints();
  auto eqFlags = set.getEqFlags();
  if (constraints.empty()) {
    p << "true";
  } else {
    for (size_t i = 0; i < constraints.size(); ++i) {
      if (i)
        p << " && ";
      p << substituteLocal(constraints[i], dimNames, symNames)
        << (eqFlags[i] ? " == 0" : " >= 0");
    }
  }
  p << ")";

  p.printOptionalAttrDict((*this)->getAttrs(), {"condition"});
  p << " ";
  p.printRegion(getThenRegion(),
                /*printEntryBlockArgs=*/false,
                /*printBlockTerminators=*/false);
  if (hasElse()) {
    p << " else ";
    p.printRegion(getElseRegion(),
                  /*printEntryBlockArgs=*/false,
                  /*printBlockTerminators=*/false);
  }
}

//===----------------------------------------------------------------------===//
// -- WarpGroupOp --
//===----------------------------------------------------------------------===//
void WarpGroupOp::build(OpBuilder &builder,
                        OperationState &state,
                        uint64_t warpGroupNum) {
  state.addAttribute(
      getWarpGroupNumAttrName(state.name),
      builder.getI64IntegerAttr(warpGroupNum));

  Region *region = state.addRegion();
  Block *body = new Block();
  region->push_back(body);

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToEnd(body);
  builder.create<weft::EndOp>(state.location);
}

LogicalResult WarpGroupOp::verify() {
  if (getWarpGroupNum() <= 0)
    return emitOpError("expects warpGroupNum to be positive");

  if (getRegion().empty())
    return emitOpError("expects non-empty region");

  return success();
}

ParseResult WarpGroupOp::parse(OpAsmParser &parser,
                               OperationState &result) {
  Builder &builder = parser.getBuilder();

  int64_t warpGroupNum = 0;
  if (parser.parseInteger(warpGroupNum))
    return failure();

  result.addAttribute(
      getWarpGroupNumAttrName(result.name),
      builder.getI64IntegerAttr(warpGroupNum));

  Region *region = result.addRegion();
  if (parser.parseRegion(*region))
    return failure();

  return success();
}

void WarpGroupOp::print(OpAsmPrinter &printer) {
  printer << " " << getWarpGroupNum();
  printer << " ";
  printer.printRegion(getRegion());
}

//===----------------------------------------------------------------------===//
// -- GemmOp --
//===----------------------------------------------------------------------===//
LogicalResult GemmOp::verify() {
  auto a = dyn_cast<ShapedType>(getA().getType());
  auto b = dyn_cast<ShapedType>(getB().getType());
  auto c = dyn_cast<ShapedType>(getC().getType());
  if (!a || !b || !c || !a.hasRank() || !b.hasRank() || !c.hasRank() ||
      a.getRank() != 2 || b.getRank() != 2 || c.getRank() != 2)
    return emitOpError("A, B and C must be rank-two shaped values");
  if (getAcc().getType() != getC().getType())
    return emitOpError("accumulator type must match result type");
  if (a.getElementType() != b.getElementType())
    return emitOpError("A and B operands must have the same element type");
  auto compatible = [](int64_t x, int64_t y) {
    return ShapedType::isDynamic(x) || ShapedType::isDynamic(y) || x == y;
  };
  if (!compatible(a.getDimSize(getTransA() ? 0 : 1),
                  b.getDimSize(getTransB() ? 1 : 0)))
    return emitOpError("A columns must equal B rows after transpose");
  if (!compatible(a.getDimSize(getTransA() ? 1 : 0), c.getDimSize(0)) ||
      !compatible(b.getDimSize(getTransB() ? 0 : 1), c.getDimSize(1)))
    return emitOpError("C dimensions must match matrix multiplication result");
  return success();
}

LogicalResult GemmOp::inferLayout(OpBuilder &builder,
                                  DenseMap<Value, Attribute> &layoutMap) {
#if ENABLE_LAYOUT_INFER
  Operation *op = getOperation();
  auto targetInfo = detectTargetInfo(op);
  if (!targetInfo)
    return emitOpError()
           << "layout inference requires a 'weft.target' string attribute";
  auto blockSize = inferThreadBlockSize(op);
  if (!blockSize)
    return emitOpError()
           << "layout inference requires an enclosing 'weft.parallel' "
              "operation to provide a thread count";

  auto memA = dyn_cast<MemRefType>(getA().getType());
  auto memB = dyn_cast<MemRefType>(getB().getType());
  auto memC = dyn_cast<MemRefType>(getC().getType());
  if (!memA || !memB || !memC)
    return emitOpError("all operands must be memref values for layout inference");

  auto parseMemorySpace = [&](MemRefType type,
                              StringRef label) -> std::optional<attr::MemorySpace> {
    unsigned memSpace = type.getMemorySpaceAsInt();
    if (auto symbolic = attr::symbolizeMemorySpace(memSpace))
      return *symbolic;
    emitOpError() << "operand " << label
                  << " resides in unsupported memory space " << memSpace;
    return std::nullopt;
  };

  auto aSpace = parseMemorySpace(memA, "A");
  auto bSpace = parseMemorySpace(memB, "B");
  auto cSpace = parseMemorySpace(memC, "C");
  if (!aSpace || !bSpace || !cSpace)
    return failure();

  if (*cSpace != attr::MemorySpace::Local)
    return emitOpError("operand C must reside in local memory space");
  auto isSupportedOperandSpace = [&](attr::MemorySpace space,
                                     StringRef label) -> LogicalResult {
    if (space != attr::MemorySpace::Shared && space != attr::MemorySpace::Local)
      return emitOpError()
             << "operand " << label
             << " must reside in shared or local memory space for layout inference";
    return success();
  };
  if (failed(isSupportedOperandSpace(*aSpace, "A")) ||
      failed(isSupportedOperandSpace(*bSpace, "B")))
    return failure();

  bool hopper = isHopper(*targetInfo);
  bool ampere = isAmpere(*targetInfo);
  if (!hopper && !ampere)
    return emitOpError(
        "layout inference currently supports only Ampere or Hopper targets");
  
   
  
  int64_t blockM = memC.getShape()[0];
  int64_t blockN = memC.getShape()[1];
  int64_t blockK = 0; 
  if(getTransA()){
    blockK = memA.getShape()[0];
  }
  else{
    blockK = memA.getShape()[1];
  }


  auto warpPartition =
      computeWarpPartition(getPolicyAttr().getValue(), blockM, blockN,
                           *blockSize, *targetInfo);
  int64_t warpCountM = std::max<int64_t>(warpPartition.first, 1);
  int64_t warpCountN = std::max<int64_t>(warpPartition.second, 1);
  if (warpCountM == 0 || warpCountN == 0)
    return emitOpError("invalid warp partition derived from warp policy");
  if (blockM % warpCountM != 0 || blockN % warpCountN != 0)
    return emitOpError("block shape must be divisible by warp partition");
  int64_t warpTileM = blockM / warpCountM;
  int64_t warpTileN = blockN / warpCountN;
  GemmInst inst = inferGemmInst(*targetInfo, *blockSize, blockM, blockN);

  LayoutAttr layoutA;
  if (*aSpace == attr::MemorySpace::Shared) {
    layoutA = hopper ? buildHopperSharedLayout(builder, memA, !getTransA())
                     : buildAmpereSharedLayout(builder, memA, !getTransA());
    if (!layoutA)
      return emitOpError("unable to materialize shared-memory layout for operand A");
  } else {
    auto fragmentA = buildGemmFragmentA(builder.getContext(), blockM, blockN,
                                        blockK, warpTileM, warpTileN,
                                        memA.getElementTypeBitWidth(),
                                        getTransA());
    if (!fragmentA)
      return emitOpError("unable to build fragment layout for operand A; "
                         "check tile shape and element type");
    layoutA = makeFragmentLayout(builder, *fragmentA);
  }

  LayoutAttr layoutB;
  if (*bSpace == attr::MemorySpace::Shared) {
    layoutB = hopper ? buildHopperSharedLayout(builder, memB, getTransB())
                     : buildAmpereSharedLayout(builder, memB, getTransB());
    if (!layoutB)
      return emitOpError("unable to materialize shared-memory layout for operand B");
  } else {
    auto fragmentB = buildGemmFragmentB(builder.getContext(), blockM, blockN,
                                        blockK, warpTileM, warpTileN,
                                        getTransB());
    if (!fragmentB)
      return emitOpError("unable to build fragment layout for operand B; "
                         "check warp policy and tile shape");
    layoutB = makeFragmentLayout(builder, *fragmentB);
  }

  std::optional<FragmentExpr> fragment;
  if (hopper && inst == GemmInst::WGMMA)
    fragment = buildHopperFragmentC(builder.getContext(), getM(), getN(),
                                    warpTileM, warpTileN);
  else
    fragment = buildAmpereFragmentC(builder.getContext(), getM(), getN(),
                                    warpTileM, warpTileN);
  if (!fragment)
    return emitOpError("unable to build accumulator fragment for current warp "
                       "shape; check warp policy and target");
  LayoutAttr layoutC = makeFragmentLayout(builder, *fragment);

  bool updated = false;
  updated |= layoutMap.try_emplace(getA(), layoutA).second;
  updated |= layoutMap.try_emplace(getB(), layoutB).second;
  updated |= layoutMap.try_emplace(getC(), layoutC).second;
  updated |= layoutMap.try_emplace(getAcc(), layoutC).second;
  return success(updated);
  #else
  return success();
#endif
}

//===----------------------------------------------------------------------===//
// -- AllocBufferOp --
//===----------------------------------------------------------------------===//
// void AllocBufferOp::build(OpBuilder &builder, OperationState &state,
//                           ArrayRef<int64_t> shape, Type elementType) {
//   build(builder, state, shape, elementType, /*alignment=*/0, /*memorySpace=*/0);
// }

// void AllocBufferOp::build(OpBuilder &builder, OperationState &state,
//                           ArrayRef<int64_t> shape, Type elementType, 
//                           int64_t alignment) {
//   build(builder, state, shape, elementType, alignment, /*memorySpace=*/0);
// }

// void AllocBufferOp::build(OpBuilder &builder, OperationState &state,
//                           ArrayRef<int64_t> shape, Type elementType,
//                           int64_t alignment, int64_t memorySpace) {
//   // 创建 memref 类型
//   auto memrefType = MemRefType::get(shape, elementType, /*layout=*/{}, memorySpace);
//   // 添加属性
//   state.addAttribute("shape", builder.getDenseI64ArrayAttr(shape));
//   state.addAttribute("elementType", TypeAttr::get(elementType));
//   state.addAttribute("alignment", builder.getI64IntegerAttr(alignment));
//   state.addAttribute("memorySpace", builder.getI64IntegerAttr(memorySpace));
//   // 添加结果类型
//   state.addTypes(memrefType);
// }

// LogicalResult AllocBufferOp::verify() {
//   auto resultType = getResult().getType();
  
//   // 检查结果类型是否是 memref
//   if (!isa<MemRefType>(resultType)) {
//     return emitOpError("result must be a memref type");
//   }
  
//   auto memrefType = cast<MemRefType>(resultType);
//   // 检查属性与结果类型是否一致
//   auto attrShape = getShape();
//   auto attrElementType = getElementType();
//   auto attrMemorySpace = getMemorySpace();
//   if (memrefType.getShape() != attrShape) {
//     return emitOpError("shape attribute must match result memref shape");
//   }
//   if (memrefType.getElementType() != attrElementType) {
//     return emitOpError("elementType attribute must match result memref element type");
//   }

//   unsigned resultMemorySpace = memrefType.getMemorySpaceAsInt();
//   if (resultMemorySpace != static_cast<unsigned>(attrMemorySpace)) {
//     return emitOpError("memorySpace attribute must match result memref memory space");
//   }
//   // 检查对齐值是否有效
//   int64_t alignment = getAlignment();
//   if (alignment < 0) {
//     return emitOpError("alignment must be non-negative");
//   }
//   // 检查对齐值是否是 2 的幂（可选，但推荐）
//   if (alignment > 0 && (alignment & (alignment - 1)) != 0) {
//     return emitOpError("alignment must be a power of 2");
//   }
//   // 检查 memorySpace 是否有效
//   switch (attrMemorySpace) {
//     case ::mlir::weft::attr::MemorySpace::Local:
//       break;
//     case ::mlir::weft::attr::MemorySpace::Global:
//       break;
//     case ::mlir::weft::attr::MemorySpace::Shared:
//       break;
//     default:
//       return emitOpError("memorySpace must be Local, Global, or Shared");
//   }
//   return success();
// }

// ParseResult AllocBufferOp::parse(OpAsmParser &parser, OperationState &result) {
//   // 直接解析属性字典
//   if (parser.parseOptionalAttrDict(result.attributes))
//     return failure();
//   // 解析结果类型: -> memref<32x128xf32>
//   if (parser.parseArrow())
//     return failure();
//   Type resultType;
//   if (parser.parseType(resultType))
//     return failure();
//   // 检查结果类型是否是 memref
//   if (!isa<MemRefType>(resultType)) {
//     return parser.emitError(parser.getCurrentLocation(), "expected memref type for result");
//   }
//   auto memrefType = cast<MemRefType>(resultType);
//   // 从结果类型提取 shape 和 elementType
//   auto shape = memrefType.getShape();
//   auto elementType = memrefType.getElementType();
//   auto memorySpace = memrefType.getMemorySpace();
//   // 添加结果类型
//   result.addTypes(resultType);
//   // 添加必要的属性（如果属性字典中没有）
//   auto &builder = parser.getBuilder();
//   if (!result.attributes.get("shape")) {
//     result.addAttribute("shape", builder.getDenseI64ArrayAttr(shape));
//   }
//   if (!result.attributes.get("elementType")) {
//     result.addAttribute("elementType", TypeAttr::get(elementType));
//   }
//   if (!result.attributes.get("memorySpace")) {
//     result.addAttribute("memorySpace", memorySpace);
//   }
//   return success();
// }

// // 自定义汇编格式打印
// void AllocBufferOp::print(OpAsmPrinter &p) {
//   // 打印属性字典
//   p << " {";
//   auto memorySpace = getMemorySpace();
//   p << "scope = \"";
//   switch (memorySpace) {
//     case ::mlir::weft::attr::MemorySpace::Local:
//       p << "local";
//       break;
//     case ::mlir::weft::attr::MemorySpace::Global:
//       p << "global";
//       break;
//     case ::mlir::weft::attr::MemorySpace::Shared:
//       p << "shared";
//       break;
//     default:
//       p << "unknown";
//       break;
//   }
//   p << "\"";
//   // 打印 alignment（如果不是默认值）
//   if (getAlignment() != 0)
//     p << ", alignment = " << getAlignment();
//   p << "}";
//   // 打印结果类型
//   p << " -> " << getResult().getType();
// }

void AllocBufferOp::build(OpBuilder &builder, OperationState &state,
                          ArrayRef<int64_t> shape, Type elementType) {
  build(builder, state, shape, elementType, /*alignment=*/0, /*memorySpace=*/0);
}

void AllocBufferOp::build(OpBuilder &builder, OperationState &state,
                          ArrayRef<int64_t> shape, Type elementType, 
                          int64_t alignment) {
  build(builder, state, shape, elementType, alignment, /*memorySpace=*/0);
}

void AllocBufferOp::build(OpBuilder &builder, OperationState &state,
                          ArrayRef<int64_t> shape, Type elementType,
                          int64_t alignment, int64_t memorySpace) {
  // 创建 memref 类型
  auto memrefType = MemRefType::get(shape, elementType, /*layout=*/{}, memorySpace);
  // 添加属性
  state.addAttribute("shape", builder.getDenseI64ArrayAttr(shape));
  state.addAttribute("elementType", TypeAttr::get(elementType));
  state.addAttribute("alignment", builder.getI64IntegerAttr(alignment));
  state.addAttribute("memorySpace", builder.getI64IntegerAttr(memorySpace));
  // 添加结果类型
  state.addTypes(memrefType);
}

LogicalResult AllocBufferOp::verify() {
  auto resultType = getResult().getType();
  
  // 检查结果类型是否是 memref
  if (!isa<MemRefType>(resultType)) {
    return emitOpError("result must be a memref type");
  }
  
  // auto memrefType = cast<MemRefType>(resultType);
  // // 检查属性与结果类型是否一致
  // auto attrShape = getShape();
  // auto attrElementType = getElementType();
  // auto attrMemorySpace = getMemorySpace();
  // if (memrefType.getShape() != attrShape) {
  //   return emitOpError("shape attribute must match result memref shape");
  // }
  // if (memrefType.getElementType() != attrElementType) {
  //   return emitOpError("elementType attribute must match result memref element type");
  // }

  // unsigned resultMemorySpace = memrefType.getMemorySpaceAsInt();
  // if (resultMemorySpace != static_cast<unsigned>(attrMemorySpace)) {
  //   return emitOpError("memorySpace attribute must match result memref memory space");
  // }
  // // 检查对齐值是否有效
  // int64_t alignment = getAlignment();
  // if (alignment < 0) {
  //   return emitOpError("alignment must be non-negative");
  // }
  // // 检查对齐值是否是 2 的幂（可选，但推荐）
  // if (alignment > 0 && (alignment & (alignment - 1)) != 0) {
  //   return emitOpError("alignment must be a power of 2");
  // }
  // // 检查 memorySpace 是否有效
  // switch (attrMemorySpace) {
  //   case 0:
  //     break;
  //   case 1:
  //     break;
  //   case 3:
  //     break;
  //   case 5:
  //     break;
  //   default:
  //     return emitOpError("memorySpace must be Local, Global, or Shared");
  // }
  return success();
}

ParseResult AllocBufferOp::parse(OpAsmParser &parser, OperationState &result) {
  // 直接解析属性字典
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();
  // 解析结果类型: -> memref<32x128xf32>
  if (parser.parseArrow())
    return failure();
  Type resultType;
  if (parser.parseType(resultType))
    return failure();
  // 检查结果类型是否是 memref
  if (!isa<MemRefType>(resultType)) {
    return parser.emitError(parser.getCurrentLocation(), "expected memref type for result");
  }
  auto memrefType = cast<MemRefType>(resultType);
  // 从结果类型提取 shape 和 elementType
  auto shape = memrefType.getShape();
  auto elementType = memrefType.getElementType();
  auto memorySpace = memrefType.getMemorySpace();
  // 添加结果类型
  result.addTypes(resultType);
  // 添加必要的属性（如果属性字典中没有）
  auto &builder = parser.getBuilder();
  if (!result.attributes.get("shape")) {
    result.addAttribute("shape", builder.getDenseI64ArrayAttr(shape));
  }
  if (!result.attributes.get("elementType")) {
    result.addAttribute("elementType", TypeAttr::get(elementType));
  }
  if (!result.attributes.get("memorySpace")) {
    // MLIR represents the default (local) space with a null attribute.
    result.addAttribute("memorySpace", memorySpace ? memorySpace
                                                  : builder.getI64IntegerAttr(0));
  }
  return success();
}

// 自定义汇编格式打印
void AllocBufferOp::print(OpAsmPrinter &p) {
  // 打印属性字典
  p << " {";
  auto memorySpace = getMemorySpace();
  p << "scope = \"";
  switch (memorySpace) {
    case 0:
      p << "local";
      break;
    case 1:
      p << "global";
      break;
    case 3:
      p << "shared";
      break;
    case 5:
      p << "local";
      break;
    default:
      p << "unknown";
      break;
  }
  p << "\"";
  // 打印 alignment（如果不是默认值）
  if (getAlignment() != 0)
    p << ", alignment = " << getAlignment();
  if (auto gpuLayout = (*this)->getAttr("gpu_layout")) {
    p << ", gpu_layout = ";
    p.printAttribute(gpuLayout);
  }
  // Preserve pass contracts when storage IR is saved and parsed again.
  for (NamedAttribute attr : (*this)->getAttrs()) {
    StringRef name = attr.getName().getValue();
    if (name == "scope" || name == "alignment" || name == "gpu_layout" ||
        name == "shape" || name == "elementType" || name == "memorySpace") continue;
    p << ", " << name << " = ";
    p.printAttribute(attr.getValue());
  }
  p << "}";
  // 打印结果类型
  p << " -> " << getResult().getType();
}

//===----------------------------------------------------------------------===//
// -- BufferViewOp --
//===----------------------------------------------------------------------===//
void BufferViewOp::build(OpBuilder &builder, OperationState &state,
                         Value source, ValueRange indices, AffineMap indexMap,
                         ArrayRef<int64_t> ranges) {
  auto srcType = dyn_cast<MemRefType>(source.getType());
  SmallVector<int64_t> viewShape;
  for (int64_t r : ranges)
    viewShape.push_back(r);

  Type elemType = srcType ? srcType.getElementType() : builder.getNoneType();
  Attribute memSpace = srcType ? srcType.getMemorySpace() : Attribute{};
  MemRefLayoutAttrInterface layout;
  if (srcType && static_cast<int64_t>(viewShape.size()) <= srcType.getRank()) {
    SmallVector<int64_t> srcStrides;
    int64_t srcOffset = 0;
    if (succeeded(srcType.getStridesAndOffset(srcStrides, srcOffset))) {
      int64_t viewRank = viewShape.size();
      int64_t leading = srcType.getRank() - viewRank;
      SmallVector<int64_t> viewStrides(srcStrides.begin() + leading,
                                       srcStrides.end());
      int64_t viewOffset = srcOffset;
      if (!ShapedType::isDynamic(viewOffset) && indexMap &&
          indexMap.getNumResults() == static_cast<unsigned>(srcType.getRank())) {
        for (int64_t i = 0; i < srcType.getRank(); ++i) {
          auto c = dyn_cast<AffineConstantExpr>(indexMap.getResult(i));
          if (!c) {
            viewOffset = ShapedType::kDynamic;
            break;
          }
          if (c.getValue() == 0)
            continue;
          if (ShapedType::isDynamic(srcStrides[i])) {
            viewOffset = ShapedType::kDynamic;
            break;
          }
          viewOffset += c.getValue() * srcStrides[i];
        }
      } else {
        viewOffset = ShapedType::kDynamic;
      }
      bool isCompactIdentity = (viewOffset == 0);
      if (isCompactIdentity) {
        int64_t expectedStride = 1;
        for (int64_t i = viewRank - 1; i >= 0; --i) {
          if (viewStrides[i] != expectedStride) {
            isCompactIdentity = false;
            break;
          }
          expectedStride = ShapedType::isDynamic(viewShape[i])
              ? ShapedType::kDynamic
              : expectedStride * viewShape[i];
        }
      }
      if (!isCompactIdentity)
        layout = StridedLayoutAttr::get(builder.getContext(), viewOffset,
                                        viewStrides);
    }
  }
  auto viewType = layout
      ? MemRefType::get(viewShape, elemType, layout, memSpace)
      : MemRefType::get(viewShape, elemType, AffineMap(), memSpace);

  state.addOperands(source);
  state.addOperands(indices);
  state.addAttribute("indexMap", AffineMapAttr::get(indexMap));
  state.addAttribute("ranges", builder.getDenseI64ArrayAttr(ranges));
  state.addTypes(viewType);
}

void BufferViewOp::build(OpBuilder &builder, OperationState &state,
                         Value source, ValueRange indices, AffineMapAttr indexMap,
                         DenseI64ArrayAttr ranges) {
  build(builder, state, source, indices, indexMap.getValue(), ranges.asArrayRef());
}

LogicalResult BufferViewOp::verify() {
  auto srcType = dyn_cast<MemRefType>(getSource().getType());
  auto viewType = dyn_cast<MemRefType>(getView().getType());
  if (!srcType || !viewType)
    return emitOpError("source and result must be memref types");

  if (srcType.getElementType() != viewType.getElementType())
    return emitOpError("result element type must match source element type");

  if (srcType.getMemorySpace() != viewType.getMemorySpace())
    return emitOpError("result memory space must match source memory space");

  auto ranges = getRanges();
  auto map = getIndexMap();
  auto indices = getIndices();

  if (viewType.getRank() > srcType.getRank())
    return emitOpError("slice rank must not exceed source rank");

  if (map.getNumInputs() != indices.size()) {
    return emitOpError("indices size (")
           << indices.size() << ") must match map input count ("
           << map.getNumInputs() << ")";
  }
  if (map.getNumResults() != static_cast<unsigned>(srcType.getRank())) {
    return emitOpError("index map result count (")
           << map.getNumResults() << ") must match source rank ("
           << srcType.getRank() << ")";
  }

  if (viewType.getRank() != static_cast<int64_t>(ranges.size())) {
    return emitOpError("result rank (")
           << viewType.getRank() << ") must match slice ranges size ("
           << ranges.size() << ")";
  }
  for (int64_t i = 0; i < viewType.getRank(); ++i) {
    if (viewType.getDimSize(i) != ranges[i]) {
      return emitOpError("result shape at dim ")
             << i << " (" << viewType.getDimSize(i)
             << ") must equal range (" << ranges[i] << ")";
    }
  }
  if (!viewType.getLayout().isIdentity()) {
    SmallVector<int64_t> srcStrides, viewStrides;
    int64_t srcOffset = 0, viewOffset = 0;
    if (failed(srcType.getStridesAndOffset(srcStrides, srcOffset)) ||
        failed(viewType.getStridesAndOffset(viewStrides, viewOffset)))
      return emitOpError("non-identity view requires strided source and result memrefs");
    int64_t leading = srcType.getRank() - viewType.getRank();
    for (int64_t i = 0; i < viewType.getRank(); ++i) {
      int64_t expected = srcStrides[leading + i];
      int64_t actual = viewStrides[i];
      if (actual != expected && !ShapedType::isDynamic(actual))
        return emitOpError("result stride at dim ")
               << i << " (" << actual
               << ") must match source trailing stride (" << expected << ")";
    }
  }

  return success();
}

ParseResult BufferViewOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand source;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> indices;
  SmallVector<int64_t, 4> ranges;
  Attribute indexMapAttr;
  Type sourceType, viewType;

  // The indices are printed as an affine map over the SSA ids of the enclosing
  // scope, e.g. `%buf[0, (%i + 4) floordiv 8, %j]`, so parse them back the
  // same way (this also fills in the `indexMap` attribute).
  if (parser.parseOperand(source) ||
      parser.parseAffineMapOfSSAIds(indices, indexMapAttr, "indexMap",
                                    result.attributes) ||
      parser.parseComma() || parser.parseKeyword("ranges") ||
      parser.parseEqual() || parser.parseLSquare())
    return failure();

  if (parser.parseCommaSeparatedList([&]() {
        int64_t v = 0;
        if (parser.parseInteger(v))
          return failure();
        ranges.push_back(v);
        return success();
      }) ||
      parser.parseRSquare() || parser.parseOptionalAttrDict(result.attributes) ||
      parser.parseColonType(sourceType) ||
      parser.parseArrowTypeList(result.types))
    return failure();

  if (result.types.size() != 1)
    return parser.emitError(parser.getCurrentLocation(),
                            "expected exactly one result type");
  viewType = result.types.front();

  if (!isa<MemRefType>(sourceType) || !isa<MemRefType>(viewType))
    return parser.emitError(parser.getCurrentLocation(),
                            "source and result types must be memref");

  auto srcMemRef = cast<MemRefType>(sourceType);
  auto indexMap = cast<AffineMapAttr>(indexMapAttr).getValue();
  if (indexMap.getNumResults() != static_cast<unsigned>(srcMemRef.getRank())) {
    return parser.emitError(parser.getCurrentLocation())
           << "expected " << srcMemRef.getRank()
           << " affine results for source rank, but got "
           << indexMap.getNumResults();
  }

  if (parser.resolveOperand(source, sourceType, result.operands))
    return failure();
  if (parser.resolveOperands(indices, parser.getBuilder().getIndexType(), result.operands))
    return failure();

  result.addAttribute("ranges", parser.getBuilder().getDenseI64ArrayAttr(ranges));
  return success();
}

void BufferViewOp::print(OpAsmPrinter &p) {
  p << " " << getSource() << "[";
  // llvm::interleaveComma(getIndices(), p);
  if (AffineMapAttr mapAttr = (*this)->getAttrOfType<AffineMapAttr>("indexMap")) {
    p.printAffineMapOfSSAIds(mapAttr, getIndices());
  }
  p << "], ranges = [";
  auto ranges = getRanges();
  for (size_t i = 0; i < ranges.size(); ++i) {
    if (i)
      p << ", ";
    p << ranges[i];
  }
  p << "]";
  p.printOptionalAttrDict((*this)->getAttrs(), {"indexMap", "ranges"});
  p << " : " << getSource().getType() << " -> " << getView().getType();
}


//===----------------------------------------------------------------------===//
// -- CopyOp --
//===----------------------------------------------------------------------===//

ParseResult CopyOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand src;
  OpAsmParser::UnresolvedOperand dst;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> mapOperands;
  Attribute offsetMapAttr;
  Type srcType;
  Type dstType;
  Type maskType;
  OpAsmParser::UnresolvedOperand mask, other;
  bool hasMask = false, hasOther = false;

  if (parser.parseOperand(src) || parser.parseKeyword("to") ||
      parser.parseOperand(dst)) {
    return failure();
  }

  if (succeeded(parser.parseOptionalKeyword("at"))) {
    if (parser.parseLParen() || parser.parseOperandList(mapOperands) ||
        parser.parseRParen()) {
      return failure();
    }
  }

  if (parser.parseLSquare() ||
      parser.parseAttribute(offsetMapAttr, "offset_map", result.attributes) ||
      parser.parseRSquare()) return failure();
  if (succeeded(parser.parseOptionalKeyword("mask"))) {
    hasMask = true;
    if (parser.parseOperand(mask) || parser.parseColonType(maskType)) return failure();
    if (succeeded(parser.parseOptionalKeyword("other"))) {
      hasOther = true;
      if (parser.parseOperand(other)) return failure();
    }
  }
  if (parser.parseOptionalAttrDict(result.attributes) ||
      parser.parseColonType(srcType) || parser.parseComma() ||
      parser.parseType(dstType)) {
    return failure();
  }

  if (succeeded(parser.parseOptionalArrow())) {
    Type resultType;
    if (parser.parseType(resultType)) {
      return failure();
    }
    result.addTypes(resultType);
  }

  if (parser.resolveOperand(src, srcType, result.operands) ||
      parser.resolveOperand(dst, dstType, result.operands) ||
      parser.resolveOperands(mapOperands, parser.getBuilder().getIndexType(),
                             result.operands)) {
    return failure();
  }

  if (hasMask && parser.resolveOperand(mask, maskType, result.operands)) return failure();
  if (hasOther && parser.resolveOperand(other, getElementTypeOrSelf(srcType), result.operands))
    return failure();
  result.addAttribute("operandSegmentSizes", parser.getBuilder().getDenseI32ArrayAttr(
      {1, 1, static_cast<int32_t>(mapOperands.size()), hasMask ? 1 : 0, hasOther ? 1 : 0}));
  return success();
}

void CopyOp::print(OpAsmPrinter &p) {
  p << " " << getSrc() << " to " << getDst();
  if (!getMapOperands().empty()) {
    p << " at (";
    llvm::interleaveComma(getMapOperands(), p);
    p << ")";
  }
  p << " [";
  p.printAttributeWithoutType(getOffsetMapAttr());
  p << "]";
  if (getMask()) {
    p << " mask " << getMask() << " : " << getMask().getType();
    if (getOther()) p << " other " << getOther();
  }
  p.printOptionalAttrDict((*this)->getAttrs(), {"offset_map", "operandSegmentSizes"});
  p << " : " << getSrc().getType() << ", " << getDst().getType();
  if (getNumResults() != 0) {
    p << " -> " << getOperation()->getResult(0).getType();
  }
}

LogicalResult CopyOp::verify() {
  if (getOther() && !getMask()) return emitOpError("other requires a mask");
  if (getMask()) {
    auto mask = getMask().getDefiningOp<MemMaskOp>();
    if (!mask) return emitOpError("mask must be produced by weft.mem_mask");
    auto src = cast<ShapedType>(getSrc().getType());
    auto dst = cast<ShapedType>(getDst().getType());
    auto global = [](Type t) {
      auto m = dyn_cast<MemRefType>(t);
      return m && m.getMemorySpaceAsInt() == 1;
    };
    bool read = global(src), write = global(dst);
    auto shared = dyn_cast<MemRefType>(read ? dst : src);
    if (read == write || (read && (!shared || shared.getMemorySpaceAsInt() != 3)) ||
        (write && shared && shared.getMemorySpaceAsInt() != 3))
      return emitOpError("masked copy requires global-to-shared or shared/register-to-global IO");
    Value root = read ? getSrc() : getDst();
    while (auto view = root.getDefiningOp<BufferViewOp>()) root = view.getSource();
    auto rootType = cast<MemRefType>(root.getType());
    if (!isa<BlockArgument>(root) || rootType.getRank() < 2)
      return emitOpError("masked copy requires a global argument or buffer_view chain");
    auto tile = read ? dst : src;
    auto maskType = cast<RankedTensorType>(getMask().getType());
    if (!tile.hasStaticShape() || tile.getRank() != 2 || tile.getShape() != maskType.getShape())
      return emitOpError("mask shape must match the rank-two copy tile");
    if (read != bool(getOther()) ||
        (getOther() && getOther().getType() != src.getElementType()))
      return emitOpError("masked reads require a matching scalar other; masked writes forbid other");
  }
  if (getNumResults() > 1)
    return emitOpError("expects at most one SSA result");
  if (getNumResults() == 1 &&
      getOperation()->getResult(0).getType() != getDst().getType())
    return emitOpError("SSA result type must match destination type");
  return success();
}

//===----------------------------------------------------------------------===//
// -- FillOp --
//===----------------------------------------------------------------------===//
ParseResult FillOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand memref;
  Type memrefType;

  if (parser.parseOperand(memref) ||
      parser.parseOptionalAttrDict(result.attributes) ||
      parser.parseColonType(memrefType)) {
    return failure();
  }

  if (succeeded(parser.parseOptionalArrow())) {
    Type resultType;
    if (parser.parseType(resultType)) {
      return failure();
    }
    result.addTypes(resultType);
  }

  if (parser.resolveOperand(memref, memrefType, result.operands)) {
    return failure();
  }

  return success();
}

void FillOp::print(OpAsmPrinter &p) {
  p << " " << getMemref();
  p.printOptionalAttrDict((*this)->getAttrs());
  p << " : " << getMemref().getType();
  if (getNumResults() != 0) {
    p << " -> " << getOperation()->getResult(0).getType();
  }
}

LogicalResult FillOp::verify() {
  auto memrefType = dyn_cast<MemRefType>(getMemref().getType());
  auto elemType = memrefType.getElementType();
  if (getNumResults() > 1)
    return emitOpError("expects at most one SSA result");
  if (getNumResults() == 1 &&
      getOperation()->getResult(0).getType() != getMemref().getType())
    return emitOpError("SSA result type must match filled memref type");
  auto valueAttr = getValueAttr();
  if (auto floatAttr = dyn_cast<FloatAttr>(valueAttr)) {
    Type valueType = floatAttr.getType();
    if (elemType != valueType) {
      return emitOpError("value type ") << valueType << " does not match memref element type " << elemType;
    }
  } else {
    return emitOpError("fill value must be a float attribute");
  }
  return success();
}

// ParseResult FillOp::parse(OpAsmParser &parser, OperationState &result) {
//   OpAsmParser::UnresolvedOperand dstOperand;
//   Attribute valueAttr;
//   Type dstType;
//   if (parser.parseOperand(dstOperand) || parser.parseComma() ||
//       parser.parseAttribute(valueAttr, "value", result.attributes))// 解析目标操作数
//     return failure();
//   if (parser.parseColonType(dstType))// 解析类型
//     return failure();
//   if (parser.resolveOperand(dstOperand, dstType, result.operands))// 解析操作数
//     return failure();
//   return success();
// }

// void FillOp::print(OpAsmPrinter &p) {
//   p << " " << getMemref() << ", value = " << getValueAttr();
//   p << " : " << getMemref().getType();
// }

//===----------------------------------------------------------------------===//
// -- ReduceOp --
//===----------------------------------------------------------------------===//
// void ReduceOp::build(OpBuilder &builder, OperationState &state, 
//                     Value src, Value dst, StringRef kind, int64_t dim, bool clear) {
//   state.addOperands({src, dst});
//   state.addAttribute("kind", builder.getStringAttr(kind));
//   state.addAttribute("dim", builder.getI64IntegerAttr(dim));
//   state.addAttribute("clear", builder.getBoolAttr(clear));
// }

LogicalResult ReduceOp::verify() {
  auto srcType = getSrcType();
  auto dstType = getDstType();
  auto kind = getKind();
  auto dim = getDim();
  if (!isa<MemRefType>(srcType) || !isa<MemRefType>(dstType)) {  // 检查源和目标是否是 memref 类型
    return emitOpError("source and destination must be memref types");
  }
  if (dim < 0 || dim >= srcType.getRank()) {  // 检查维度有效性
    return emitOpError("dimension ") << dim << " is out of range for source of rank " << srcType.getRank();
  }
  if (kind != "add" && kind != "mul" && kind != "min" && kind != "max") {  // 检查 reduce 类型有效性
    return emitOpError("unsupported reduce kind: ") << kind << ". Supported: add, mul, min, max";
  }
  bool keepDim = srcType.getRank() == dstType.getRank();
  if (!keepDim && srcType.getRank() != dstType.getRank() + 1)
    return emitOpError("destination must retain or remove the reduced dimension");
  if (keepDim && dstType.getDimSize(dim) != 1)
    return emitOpError("retained reduction dimension must have extent one");
  for (int64_t i = 0, j = 0; i < srcType.getRank(); ++i) {
    if (i == dim) {
      if (keepDim) ++j;
      continue;
    }
    if (srcType.getDimSize(i) != dstType.getDimSize(j))
      return emitOpError("non-reduced dimension mismatch: source[")
             << i << "] = " << srcType.getDimSize(i) << " vs destination["
             << j << "] = " << dstType.getDimSize(j);
    ++j;
  }
  if (srcType.getElementType() != dstType.getElementType()) {  // 检查元素类型兼容性
    return emitOpError("source and destination must have the same element type");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// -- InitBarrierOp --
//===----------------------------------------------------------------------===//
void InitBarrierOp::build(OpBuilder &builder, OperationState &state, int64_t num) {
  state.addAttribute("num", builder.getI64IntegerAttr(num));
  if (num <= 0)
    return;
  SmallVector<Type> resultTypes(static_cast<size_t>(num),
                                BarrierType::get(builder.getContext()));
  state.addTypes(resultTypes);
}

LogicalResult InitBarrierOp::verify() {
  int64_t num = getNum();
  if (num < 0)
    return emitOpError("num must be non-negative");
  if (static_cast<int64_t>(getBarriers().size()) != num) {
    return emitOpError("result count (")
           << getBarriers().size()
           << ") must match num attribute (" << num << ")";
  }
  return success();
}

LogicalResult AsyncCopyGmToShmOp::verify() {
  auto src = cast<MemRefType>(getSrc().getType());
  if (auto attr = (*this)->getAttr(partialShapeAttr)) {
    auto shape = dyn_cast<DenseI64ArrayAttr>(attr);
    if (!shape || shape.size() != 2 || src.getRank() != 2 ||
        src.getNumDynamicDims() != 1)
      return emitOpError("partial DMA requires a rank-two prefix subview");
    unsigned minor = src.isDynamicDim(0) ? 1 : 0;
    SmallVector<int64_t> strides;
    int64_t offset;
    if (shape[0] <= 0 || shape[1] <= 0 || shape[0] > (1 << 20) / shape[1] ||
        shape[minor] != src.getDimSize(minor) ||
        failed(src.getStridesAndOffset(strides, offset)) || strides[minor] != 1 ||
        strides[1 - minor] < shape[minor])
      return emitOpError("partial DMA requires a complete contiguous packet axis");
    src = dmaTileType(*this);
  }
  auto dst = dyn_cast<MemRefType>(getDst().getType());
  auto sourceMap = (*this)->getAttrOfType<AffineMapAttr>("weft.source_map");
  if (!src || !dst || !src.hasStaticShape() || !dst.hasStaticShape() ||
      src.getRank() == 0 || dst.getRank() == 0 ||
      (!sourceMap && src.getShape() != dst.getShape()))
    return emitOpError("requires equal, static, non-scalar tile shapes");
  if (sourceMap) {
    auto map = sourceMap.getValue();
    if (dst.getRank() != 1 || src.getNumElements() != dst.getNumElements() ||
        map.getNumDims() != 1 || map.getNumSymbols() != 0 ||
        map.getNumResults() != unsigned(src.getRank()))
      return emitOpError("source_map must map flat destination elements to source coordinates");
    // A bounded exact proof rejects out-of-range and duplicate coordinates.
    // The packing pass uses finite owned tiles; do not trust an arbitrary map.
    int64_t count = src.getNumElements();
    if (count <= 0 || count > (1 << 20))
      return emitOpError("source_map tile exceeds the bounded permutation proof");
    SmallVector<bool> seen(count, false);
    for (int64_t i = 0; i < count; ++i) {
      SmallVector<Attribute> coordinates;
      if (failed(map.constantFold({IntegerAttr::get(IndexType::get(getContext()), i)}, coordinates)))
        return emitOpError("source_map must be a static permutation");
      int64_t flat = 0;
      for (auto [dim, coordinate] : llvm::enumerate(coordinates)) {
        int64_t c = cast<IntegerAttr>(coordinate).getInt();
        if (c < 0 || c >= src.getDimSize(dim))
          return emitOpError("source_map coordinate outside source tile");
        flat = flat * src.getDimSize(dim) + c;
      }
      if (seen[flat]) return emitOpError("source_map must be bijective");
      seen[flat] = true;
    }
  }
  if (src.getElementType() != dst.getElementType() ||
      !src.getElementType().isIntOrFloat())
    return emitOpError("requires identical integer or floating-point element types");
  auto srcSpace = dyn_cast_or_null<IntegerAttr>(src.getMemorySpace());
  auto dstSpace = dyn_cast_or_null<IntegerAttr>(dst.getMemorySpace());
  if (!srcSpace || !dstSpace || srcSpace.getInt() != 1 || dstSpace.getInt() != 3)
    return emitOpError("requires global (1) source and shared (3) destination");
  if (getAlignment() <= 0 || !llvm::isPowerOf2_64(getAlignment()))
    return emitOpError("alignment must be a positive power of two");
  return success();
}

LogicalResult AsyncCopy::verify(){
  return success();
}

LogicalResult GetGlobalDescOp::verify(){
  return success();
}

LogicalResult MaskOp::inferReturnTypes(::mlir::MLIRContext *context, std::optional<::mlir::Location> location,
                                       Adaptor adaptor, ::llvm::SmallVectorImpl<::mlir::Type> &inferredReturnTypes) {
  auto shape = adaptor.getSizes();
  auto type = adaptor.getElementType();
  auto ret_type = MemRefType::get(shape, type);
  inferredReturnTypes.push_back(ret_type);
  return success();
}

} // namespace weft
} // namespace mlir

namespace mlir::weft {
// Task provenance is a graph: loop backedges may revisit a token. Visiting a
// cycle once is sufficient because both the entry and backedge are explored.
LogicalResult collectAsyncTaskIssues(Value token,
    SmallVectorImpl<AsyncCopyGmToShmOp> &issues) {
  SmallVector<Value> work{token};
  llvm::DenseSet<Value> seen;
  while (!work.empty()) {
    Value value = work.pop_back_val();
    if (!seen.insert(value).second) continue;
    if (!isa<weftAsyncTaskType>(value.getType())) return failure();
    if (auto issue = value.getDefiningOp<AsyncCopyGmToShmOp>()) {
      if (!llvm::is_contained(issues, issue)) issues.push_back(issue);
      continue;
    }
    if (value.getDefiningOp<AsyncTaskCompletedOp>()) continue;
    if (auto arg = dyn_cast<BlockArgument>(value)) {
      Operation *parent = arg.getOwner()->getParentOp();
      unsigned n = arg.getArgNumber();
      if (!n) return failure();
      if (auto loop = dyn_cast<affine::AffineForOp>(parent)) {
        work.push_back(loop.getInits()[n - 1]);
        work.push_back(loop.getBody()->getTerminator()->getOperand(n - 1));
      } else if (auto loop = dyn_cast<scf::ForOp>(parent)) {
        work.push_back(loop.getInitArgs()[n - 1]);
        work.push_back(loop.getBody()->getTerminator()->getOperand(n - 1));
      } else return failure();
      continue;
    }
    auto result = cast<OpResult>(value);
    Operation *op = result.getOwner();
    unsigned n = result.getResultNumber();
    if (auto loop = dyn_cast<affine::AffineForOp>(op)) {
      work.push_back(loop.getInits()[n]);
      work.push_back(loop.getBody()->getTerminator()->getOperand(n));
    } else if (auto loop = dyn_cast<scf::ForOp>(op)) {
      work.push_back(loop.getInitArgs()[n]);
      work.push_back(loop.getBody()->getTerminator()->getOperand(n));
    } else if (isa<scf::IfOp, affine::AffineIfOp>(op)) {
      for (Region &region : op->getRegions()) {
        if (region.empty()) return failure();
        work.push_back(region.front().getTerminator()->getOperand(n));
      }
    } else if (auto select = dyn_cast<arith::SelectOp>(op)) {
      work.push_back(select.getTrueValue()); work.push_back(select.getFalseValue());
    } else return failure();
  }
  return success();
}

LogicalResult validateAsyncTaskTokens(Operation *root) {
  auto isTask = [](Type t) { return isa<weftAsyncTaskType>(t); };
  auto walked = root->walk([&](Operation *op) {
    if (auto fn = dyn_cast<func::FuncOp>(op)) {
      if (llvm::any_of(fn.getFunctionType().getInputs(), isTask) ||
          llvm::any_of(fn.getFunctionType().getResults(), isTask)) {
        op->emitError("async task function ABI lowering is unsupported");
        return WalkResult::interrupt();
      }
    }
    if ((llvm::any_of(op->getOperandTypes(), isTask) || llvm::any_of(op->getResultTypes(), isTask)) &&
        !isa<AsyncCopyGmToShmOp, WaitBufferReadyOp, AsyncTaskCompletedOp,
             affine::AffineForOp, affine::AffineIfOp, affine::AffineYieldOp,
             scf::ForOp, scf::IfOp, scf::YieldOp, arith::SelectOp>(op)) {
      op->emitError("unsupported async task token consumer/producer");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(walked.wasInterrupted());
}

LogicalResult lowerAsyncTaskTokens(Operation *root) {
  bool pending = false;
  root->walk([&](Operation *op) {
    pending |= isa<AsyncCopyGmToShmOp, WaitBufferReadyOp>(op);
  });
  if (pending) return success();
  if (failed(validateAsyncTaskTokens(root))) return failure();
  SmallVector<Operation *> completed;
  auto convert = [&](Type type) -> Type {
    return isa<weftAsyncTaskType>(type) ? Type(IntegerType::get(root->getContext(), 1)) : type;
  };
  root->walk([&](Operation *op) {
    if (isa<AsyncTaskCompletedOp>(op)) completed.push_back(op);
    for (Value result : op->getResults()) result.setType(convert(result.getType()));
    for (Region &region : op->getRegions())
      for (Block &block : region)
        for (BlockArgument arg : block.getArguments()) arg.setType(convert(arg.getType()));
  });
  // gfx936 currently waits for all outstanding groups. Token values have no
  // runtime representation after those waits; an i1 carrier is folded away by
  // ordinary control-flow canonicalization, without changing issue/wait order.
  for (Operation *op : completed) {
    OpBuilder b(op);
    Value done = b.create<arith::ConstantIntOp>(op->getLoc(), 1, 1);
    op->getResult(0).replaceAllUsesWith(done);
    op->erase();
  }
  return success();
}

} // namespace mlir::weft
