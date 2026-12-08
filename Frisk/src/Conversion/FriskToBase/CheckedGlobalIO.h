#ifndef DEEPGENGRAPH_CONVERSION_CHECKEDGLOBALIO_H
#define DEEPGENGRAPH_CONVERSION_CHECKEDGLOBALIO_H

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::frisk {
class CopyOp;
// Prove both logical validity and physical global bounds for a complete tile,
// for reads or writes (including copy offsets and nested buffer views).
// Unknown/partial masks must retain synchronous checked-copy lowering.
bool canOmitCopyMask(CopyOp copy);
// Convert the frontend's static tail-IO attribute into per-copy SSA masks.
LogicalResult materializeCopyMasks(func::FuncOp kernel);
// Apply proven partial-tile conditions after shared-layout planning and tiling,
// so dead DMA alternatives do not change the checked fallback's layout.
void foldIncompleteTileIO(func::FuncOp kernel);
// Evaluate each masked copy's predicates after buffer_view composition, before
// flattening addresses. Legacy checked_global_io remains supported.
LogicalResult lowerCheckedGlobalIO(func::FuncOp kernel);
}

#endif
