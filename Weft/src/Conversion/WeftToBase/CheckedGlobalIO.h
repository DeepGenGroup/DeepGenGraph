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
// If `tile` is a 2D global view with a dynamic tile stride and a known
// unit-stride axis, return the byte alignment (4, 8, or 16) statically proven
// for every dynamic tile stride from `weft.kernel_signature`, or 0 if unproven.
int64_t staticDynamicStrideAlignment(Value tile);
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
