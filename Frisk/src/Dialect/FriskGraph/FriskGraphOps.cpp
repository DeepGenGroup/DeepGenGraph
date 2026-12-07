#include "Dialect/FriskGraph/IR/FriskGraphOps.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>

#include "Dialect/FriskGraph/IR/FriskGraphDialect.cpp.inc"

using namespace mlir;
using namespace mlir::friskgraph;

void FriskGraphDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Dialect/FriskGraph/IR/FriskGraphOps.cpp.inc"
      >();
}

namespace {
Type elementType(Type type) {
  if (auto tile = dyn_cast<RankedTensorType>(type))
    return tile.getElementType();
  return type;
}

LogicalResult verifyBinary(Operation *op, Value lhs, Value rhs,
                           RankedTensorType result) {
  auto left = dyn_cast<RankedTensorType>(lhs.getType());
  auto right = dyn_cast<RankedTensorType>(rhs.getType());
  if (!left && !right)
    return op->emitOpError("requires at least one tile operand");
  if (elementType(lhs.getType()) != result.getElementType() ||
      elementType(rhs.getType()) != result.getElementType())
    return op->emitOpError("requires matching element types; use an explicit cast");
  for (unsigned axis = 0; axis < 2; ++axis) {
    int64_t a = left ? left.getDimSize(axis) : 1;
    int64_t b = right ? right.getDimSize(axis) : 1;
    if (a != b && a != 1 && b != 1)
      return op->emitOpError("has incompatible broadcast dimensions at axis ") << axis;
    if (result.getDimSize(axis) != std::max(a, b))
      return op->emitOpError("result must have the exact broadcast shape");
  }
  return success();
}

LogicalResult verifyMatmul(Operation *op, RankedTensorType lhs,
                           RankedTensorType rhs, RankedTensorType result,
                           bool transA = false, bool transB = false) {
  if (lhs.getElementType() != rhs.getElementType())
    return op->emitOpError("requires matching lhs/rhs element types");
  auto inputFloat = cast<FloatType>(lhs.getElementType());
  auto outputFloat = cast<FloatType>(result.getElementType());
  // Width alone is insufficient (e.g. bf16 and f16 both have 16 bits).
  if (!llvm::APFloat::isRepresentableBy(inputFloat.getFloatSemantics(),
                                       outputFloat.getFloatSemantics()))
    return op->emitOpError("accumulation type must represent the input floating-point type");
  if (lhs.getDimSize(transA ? 0 : 1) != rhs.getDimSize(transB ? 1 : 0))
    return op->emitOpError("has mismatched contracting dimensions");
  if (result.getDimSize(0) != lhs.getDimSize(transA ? 1 : 0) ||
      result.getDimSize(1) != rhs.getDimSize(transB ? 0 : 1))
    return op->emitOpError("result shape must match the matrix product");
  return success();
}

LogicalResult verifyIO(Operation *op, MemRefType buffer, ValueRange starts,
                       RankedTensorType tile, Value mask) {
  if (starts.size() != static_cast<size_t>(buffer.getRank()))
    return op->emitOpError("requires one start index per buffer dimension");
  if (buffer.getElementType() != tile.getElementType())
    return op->emitOpError("buffer and tile element types must match");
  if (mask) {
    if (cast<RankedTensorType>(mask.getType()).getShape() != tile.getShape())
      return op->emitOpError("mask shape must match the accessed tile");
    if (!mask.getDefiningOp<MemMaskOp>())
      return op->emitOpError("mask must be produced directly by friskgraph.mem_mask");
  }
  return success();
}
} // namespace

LogicalResult FullOp::verify() {
  if (getValue().getType() != getResult().getType().getElementType())
    return emitOpError("scalar and tile element types must match");
  return success();
}

LogicalResult CastOp::verify() {
  auto input = dyn_cast<RankedTensorType>(getInput().getType());
  auto result = dyn_cast<RankedTensorType>(getResult().getType());
  if (static_cast<bool>(input) != static_cast<bool>(result))
    return emitOpError("must preserve scalar versus tile category");
  if (input && input.getShape() != result.getShape())
    return emitOpError("must preserve the tile shape");
  return success();
}

#define VERIFY_BINARY(OP)                                                       \
  LogicalResult OP::verify() {                                                  \
    return verifyBinary(*this, getLhs(), getRhs(), getResult().getType());        \
  }
VERIFY_BINARY(AddOp)
VERIFY_BINARY(SubOp)
VERIFY_BINARY(MulOp)
VERIFY_BINARY(DivOp)
VERIFY_BINARY(MaxOp)
#undef VERIFY_BINARY

LogicalResult ReduceOp::verify() {
  if (getAxis() != 0 && getAxis() != 1)
    return emitOpError("axis must be 0 or 1");
  if (getKind() != "max" && getKind() != "add")
    return emitOpError("kind must be 'max' or 'add'");
  auto input = getInput().getType(), result = getResult().getType();
  if (input.getElementType() != result.getElementType())
    return emitOpError("input and result element types must match");
  SmallVector<int64_t> shape(input.getShape());
  shape[getAxis()] = 1;
  if (result.getShape() != ArrayRef<int64_t>(shape))
    return emitOpError("result must retain the reduced dimension with extent one");
  return success();
}

LogicalResult GemmOp::verify() {
  if (getAccumulator().getType() != getResult().getType())
    return emitOpError("accumulator and result types must be identical");
  return verifyMatmul(*this, getLhs().getType(), getRhs().getType(),
                      getResult().getType(), getTransA(), getTransB());
}

LogicalResult MatmulOp::verify() {
  return verifyMatmul(*this, getLhs().getType(), getRhs().getType(),
                      getResult().getType());
}

LogicalResult OnlineSoftmaxOp::verify() {
  if (getAxis() != 1)
    return emitOpError("axis must be 1");
  if (getExpMode() != "exp2-v1")
    return emitOpError("exp_mode must be 'exp2-v1'");
  auto scores = getScores().getType();
  auto rows = RankedTensorType::get({scores.getDimSize(0), 1}, scores.getElementType());
  for (Value value : ValueRange{getPrevSum(), getPrevMax(), getNextSum(), getNextMax()})
    if (value.getType() != rows)
      return emitOpError("sum/max states must have shape [BM, 1] and type f32");
  if (getWeights().getType() != scores)
    return emitOpError("weights type must match scores");
  if (getPrevAcc().getType().getDimSize(0) != scores.getDimSize(0) ||
      getScaledAcc().getType() != getPrevAcc().getType())
    return emitOpError("accumulators must have matching [BM, D] types");
  return success();
}

LogicalResult MaskOp::verifyRegions() {
  Block &block = getBody().front();
  if (block.getNumArguments() != 2 ||
      !block.getArgument(0).getType().isIndex() ||
      !block.getArgument(1).getType().isIndex())
    return emitOpError("body must have exactly two index arguments");
  auto yield = dyn_cast<MaskYieldOp>(block.getTerminator());
  if (!yield || yield.getValue().getType() != getResult().getType().getElementType())
    return emitOpError("body must end with mask_yield of the result element type");
  WalkResult effects = getBody().walk([&](Operation *nested) {
    if (!isMemoryEffectFree(nested)) {
      nested->emitOpError("is not allowed in a mask body: expected no memory effects");
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return failure(effects.wasInterrupted());
}

LogicalResult LoadOp::verify() {
  if (failed(verifyIO(*this, cast<MemRefType>(getSource().getType()), getStarts(),
                      getResult().getType(), getMask())))
    return failure();
  if (static_cast<bool>(getMask()) != static_cast<bool>(getOther()))
    return emitOpError("masked load requires other; unmasked load forbids other");
  if (getOther() && getOther().getType() != getResult().getType().getElementType())
    return emitOpError("other must have the buffer element type");
  return success();
}

LogicalResult StoreOp::verify() {
  return verifyIO(*this, cast<MemRefType>(getDestination().getType()), getStarts(),
                  getValue().getType(), getMask());
}

LogicalResult AllocShmOp::verify() {
  int64_t alignment = getAlignmentAttr().getInt();
  if (alignment <= 0 || !llvm::isPowerOf2_64(alignment))
    return emitOpError("alignment must be a positive power of two");
  for (int64_t extent : getResult().getType().getShape())
    if (extent <= 0)
      return emitOpError("allocation extents must be positive");
  return success();
}

#define GET_OP_CLASSES
#include "Dialect/FriskGraph/IR/FriskGraphOps.cpp.inc"
