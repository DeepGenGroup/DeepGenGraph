#ifndef DEEPGENGRAPH_ANALYSIS_SCHEDULINGBUDGET_H
#define DEEPGENGRAPH_ANALYSIS_SCHEDULINGBUDGET_H

#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>

namespace mlir::weft::scheduling {
// Internal request from the driver. Zero remains an explicit opt-out.
inline constexpr unsigned Automatic = std::numeric_limits<unsigned>::max();

// Soft wave64 planning limit for persistent state and speculative reads.
// Leave headroom for transient MMA results, reductions and addressing. These
// are packed payload estimates, not physical VGPR or occupancy predictions.
inline constexpr unsigned StateWords = 128;
inline constexpr unsigned GlobalWords = 8;
inline constexpr unsigned LDSWords = 16;
inline constexpr unsigned RetentionWords = 32;

inline uint64_t payloadWords(Type type, unsigned threads = 1) {
  if (auto fragment = dyn_cast<FragmentType>(type))
    type = fragment.getRegisterType();
  if (auto vector = dyn_cast<VectorType>(type)) {
    if (vector.isScalable()) return StateWords;
    return llvm::divideCeil(uint64_t(vector.getNumElements()) *
                            vector.getElementTypeBitWidth(), uint64_t(32) * threads);
  }
  return type.isIntOrFloat() ? llvm::divideCeil(type.getIntOrFloatBitWidth(), 32u) : 0;
}

// BlockIR carries whole workgroup tiles. After distribution, fragment and
// thread loop results already describe one lane. Charge retained inputs once.
inline unsigned availableWords(affine::AffineForOp loop, unsigned threads = 1) {
  uint64_t used = 0;
  if (auto retained = loop->getAttrOfType<IntegerAttr>("weft.retained_words"))
    used = retained.getValue().getLimitedValue(StateWords);
  for (Type type : loop.getResultTypes())
    used += payloadWords(type, threads);
  return used < StateWords ? StateWords - used : 0;
}

// Only the outer tile loop persists across successive scheduling windows.
// Inner fragment loops are unrolled and their temporaries share storage.
inline unsigned windowBudget(Operation *op) {
  auto loop = op->getParentOfType<affine::AffineForOp>();
  if (!loop) return StateWords;
  while (auto outer = loop->getParentOfType<affine::AffineForOp>())
    loop = outer;
  return availableWords(loop);
}

inline unsigned retentionBudget(affine::AffineForOp loop, unsigned threads = 1) {
  unsigned free = availableWords(loop, threads);
  constexpr unsigned reserve = GlobalWords + LDSWords;
  return free > reserve ? std::min(RetentionWords, free - reserve) : 0;
}
} // namespace mlir::weft::scheduling
#endif
