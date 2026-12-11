#ifndef WEFT_ATTRIBUTES_H
#define WEFT_ATTRIBUTES_H

#include <string>

#include "llvm/Support/raw_ostream.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/IR/AttributeSupport.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributeInterfaces.h"

#include "Dialect/Weft/IR/WeftEnums.h"

namespace mlir::weft {
class WeftDialect;
} // namespace mlir::weft

#define GET_ATTRDEF_CLASSES
#include "Dialect/Weft/IR/WeftAttributes.h.inc"

namespace mlir::weft {
// Emit a compact description of the layout/fragment that mirrors tilelang's
// LayoutNode::DebugOutput()/FragmentNode::DebugOutput() helpers.
void printLayoutDebug(LayoutAttr layout, llvm::raw_ostream &os);

// Convenience wrapper that returns the debug string instead of writing it to
// an ostream.
std::string layoutDebugString(LayoutAttr layout);
} // namespace mlir::weft

#endif // WEFT_ATTRIBUTES_H
