#ifndef DEEPGENGRAPH_CONVERSION_CHECKEDGLOBALIO_H
#define DEEPGENGRAPH_CONVERSION_CHECKEDGLOBALIO_H

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::weft {
class CopyOp;
// The GM candidate may require a runtime pointer check. LDS must always
// provide an unconditional guarantee from its allocation and view offsets.
struct TileAlignment {
  int64_t candidate;
  int64_t guaranteed;
};
TileAlignment tileOriginAlignment(Value tile);
// Prove both logical validity and physical global bounds for a complete tile,
// for reads or writes (including copy offsets and nested buffer views).
// A partial mask needs a separate prefix proof or checked-copy lowering.
bool canOmitCopyMask(CopyOp copy);
// Convert the frontend's static tail-IO attribute into per-copy SSA masks.
LogicalResult materializeCopyMasks(func::FuncOp kernel);
// Build a bounded source descriptor for an eligible zero-filled prefix.
Value buildPrefixSource(CopyOp copy);
// Apply proven partial-tile conditions after shared-layout planning and tiling,
// so dead DMA alternatives do not change the checked fallback's layout.
void foldIncompleteTileIO(func::FuncOp kernel);
// Evaluate each masked copy's predicates after buffer_view composition, before
// flattening addresses. Legacy checked_global_io remains supported.
LogicalResult lowerCheckedGlobalIO(func::FuncOp kernel);
}

#endif
