// Shared analysis and explicit storage-family access used by independent passes.
#ifndef DEEPGENGRAPH_LOOP_BUFFER_PLAN_INTERNAL_H
#define DEEPGENGRAPH_LOOP_BUFFER_PLAN_INTERNAL_H
#include "Pipeline/LoopBufferPlan.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "llvm/ADT/DenseSet.h"
namespace mlir::pipeline::detail {
inline constexpr StringLiteral familyAttr = "pipeline.buffer_family";
inline constexpr StringLiteral storageIndexAttr = "pipeline.storage_index";
inline constexpr StringLiteral storageReleaseAttr = "pipeline.storage_release";
struct Transfer {
  Operation *op;
  Value source, buffer;
  weft::AllocBufferOp alloc;
  SmallVector<Value> handles;
  SmallVector<Value> slots;
};

class LoopBufferPlan {
public:
  LoopBufferPlan(affine::AffineForOp loop, int64_t slots, int64_t distance)
      : loop(loop), slots(slots), distance(distance) {}

  // Analysis is transactional: a rejected hint never leaves half a schedule.
  bool analyze();
  bool fitsSharedMemoryBudget(uint64_t budget);
  void allocateVersions(OpBuilder &b);
  void buildVersionedLoop();
  void buildPrefetchLoop();
  void protectReaders(OpBuilder &b);
  StringRef reason = "unsupported loop";

private:
  bool recoverVersions(Transfer &transfer);
  bool reject(StringRef why) { reason = why; return false; }
  bool address(Value value);
  bool safeEffects(Operation *op);
  bool localDestination(Value value);
  Value bound(OpBuilder &b, bool lower);
  Value offset(OpBuilder &b, Value iv, int64_t tiles);
  SmallVector<Value> selectVersion(OpBuilder &b, Value ordinal);
  SmallVector<Value> issue(OpBuilder &b, Value iv, ValueRange slots);

  affine::AffineForOp loop;
  int64_t slots, distance;
  SmallVector<Transfer> transfers;
  DenseSet<Operation *> producers, allocations, addresses, waits;
  DenseSet<Value> rotated;
};
}
#endif
