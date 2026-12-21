#ifndef WEFT_DIALECT_PARTIAL_DMA_H
#define WEFT_DIALECT_PARTIAL_DMA_H

#include "Dialect/Weft/IR/WeftDialect.h"

namespace mlir::weft {
// A prefix copy reads a bounded, rank-two subview and zero-fills its missing
// rows/columns. Only planning uses the padded shape. Never issue a memory
// access through this type: the real descriptor keeps the valid extent.
inline constexpr StringLiteral partialShapeAttr = "weft.partial_shape";

inline MemRefType dmaTileType(AsyncCopyGmToShmOp op) {
  auto src = cast<MemRefType>(op.getSrc().getType());
  auto shape = op->getAttrOfType<DenseI64ArrayAttr>(partialShapeAttr);
  if (!shape) return src;
  return MemRefType::get(shape.asArrayRef(), src.getElementType(),
                         src.getLayout(), src.getMemorySpace());
}
} // namespace mlir::weft

#endif
