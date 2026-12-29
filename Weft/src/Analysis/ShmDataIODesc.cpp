#include "Dialect/Weft/IR/PartialDMA.h"
#include "Analysis/LowerInfo.h"
#include "llvm/Support/MathExtras.h"
#include <algorithm>
#include <limits>
#include <map>
#include <set>

namespace mlir::weft {

// gfx936's direct-to-LDS operation adds lane_id * packetBytes to a
// wave-uniform destination base. Never pass the per-thread destination.
// Restrict DMA to layouts for which that mapping is exactly the logical copy.
unsigned selectAsyncDMATransferBytes(AsyncCopyGmToShmOp op, unsigned requestedBytes,
                                     AffineMap sourceMap,
                                     ArrayRef<int64_t> sourceViewStrides) {
  auto src = dmaTileType(op);
  auto dst = cast<MemRefType>(op.getDst().getType());
  if (!src.hasStaticShape() || !dst.hasStaticShape())
    return 0;
  unsigned bits = src.getElementTypeBitWidth();
  auto *hw = GetActiveHWSpecification(op.getContext());
  if (bits != 8 && bits != 16 && bits != 32)
    return 0;
  SmallVector<int64_t> srcStrides, dstStrides;
  int64_t offset;
  if (!sourceViewStrides.empty()) {
    if (sourceViewStrides.size() != src.getRank()) return 0;
    srcStrides.assign(sourceViewStrides.begin(), sourceViewStrides.end());
  } else if (failed(src.getStridesAndOffset(srcStrides, offset))) {
    return 0;
  }
  if (failed(dst.getStridesAndOffset(dstStrides, offset)))
    return 0;
  int64_t stride = 1;
  for (int64_t dim = dst.getRank() - 1; dim >= 0; --dim) {
    if (dst.getDimSize(dim) > 1 && dstStrides[dim] != stride)
      return 0;
    stride *= dst.getDimSize(dim);
  }
  // Check actual source addresses for each physical destination packet. The
  // physically contiguous source axis need not be the last logical axis.
  auto mapAttr = op->getAttrOfType<AffineMapAttr>("weft.source_map");
  if (!sourceMap && mapAttr) sourceMap = mapAttr.getValue();
  if (dst.getNumElements() > (1 << 20) ||
      llvm::any_of(srcStrides, [](int64_t s) {
        return !ShapedType::isDynamic(s) && s <= 0;
      })) return 0;
  if (!sourceMap) {
    SmallVector<AffineExpr> coords(src.getRank());
    auto flat = getAffineDimExpr(0, op.getContext());
    for (int64_t dim = src.getRank() - 1; dim >= 0; --dim) {
      coords[dim] = flat % src.getDimSize(dim);
      flat = flat.floorDiv(src.getDimSize(dim));
    }
    sourceMap = AffineMap::get(1, 0, coords, op.getContext());
  }
  if (sourceMap.getNumDims() != 1 || sourceMap.getNumSymbols() ||
      sourceMap.getNumResults() != unsigned(src.getRank())) return 0;
  auto address = getAffineConstantExpr(0, op.getContext());
  SmallVector<unsigned> dynamicAxes;
  for (unsigned dim = 0; dim < unsigned(src.getRank()); ++dim) {
    if (src.getDimSize(dim) == 1) continue;
    if (ShapedType::isDynamic(srcStrides[dim])) dynamicAxes.push_back(dim);
    else address = address + sourceMap.getResult(dim) * srcStrides[dim];
  }
  auto offsets = AffineMap::get(1, 0, address);
  if (!dynamicAxes.empty()) {
    // A guarded contract supplies only stride alignment, never a fake static
    // pitch. Unknown-stride coordinates must remain constant within EVERY
    // packet; the known-stride contribution must be contiguous and aligned.
    auto contract = op->getAttrOfType<IntegerAttr>("weft.dynamic_stride_alignment");
    if (!contract || contract.getInt() <= 0) return 0;
    unsigned best = 0;
    for (const auto &dma : hw->dataCopyInfo.dmaTransfers) {
      unsigned bytes = dma.bytesPerLane;
      if (bytes <= best || (requestedBytes && bytes != requestedBytes) ||
          !dma.alignmentBytes || contract.getInt() % dma.alignmentBytes ||
          bytes % (bits / 8)) continue;
      int64_t elements = bytes * 8 / bits;
      if (!requestedBytes && bytes > 4 &&
          dst.getNumElements() % (hw->getWarpsize() * elements)) continue;
      if (!weft::ShmDataIODesc::selectDMATransferBytes(
              *hw, offsets, dst.getNumElements(), bits / 8, op.getAlignment(), bytes))
        continue;
      bool legal = true;
      for (int64_t base = 0; base < dst.getNumElements() && legal; base += elements) {
        auto start = sourceMap.compose({base});
        for (int64_t lane = 1; lane < elements && legal; ++lane) {
          auto next = sourceMap.compose({base + lane});
          for (unsigned axis : dynamicAxes)
            if (start[axis] != next[axis]) { legal = false; break; }
        }
      }
      if (legal) best = bytes;
    }
    return best;
  }
  unsigned bytes = weft::ShmDataIODesc::selectDMATransferBytes(
      *hw, offsets, dst.getNumElements(), bits / 8, op.getAlignment(), requestedBytes);
  // Automatic wide DMA uses complete waves, including the final round. This
  // also keeps the wide export's wave-uniform LDS-base contract explicit.
  if (!requestedBytes && bytes > 4 &&
      dst.getNumElements() % (hw->getWarpsize() * bytes * 8 / bits))
    bytes = weft::ShmDataIODesc::selectDMATransferBytes(
        *hw, offsets, dst.getNumElements(), bits / 8, op.getAlignment(), 4);
  return bytes;
}

std::optional<ShmDataIODesc> ShmDataIODesc::getPacked(
    coordXY_t shape, int64_t elementBytes, int64_t axis, int64_t pack,
    int64_t pairStride, int64_t storeStride, int64_t storePair, int64_t packetRows) {
  if ((axis != 0 && axis != 1) || shape[0] <= 0 || shape[1] <= 0 ||
      shape[0] > std::numeric_limits<int64_t>::max() / shape[1] ||
      shape[0] > std::numeric_limits<int64_t>::max() / 32 ||
      shape[1] > std::numeric_limits<int64_t>::max() / 32 ||
      elementBytes <= 0 || elementBytes > 16 || pack < 1 ||
      !llvm::isPowerOf2_64(pack) || pack > 16 / elementBytes ||
      shape[axis] % pack || pairStride < 0 || storeStride < 0 || storePair < 0 || packetRows < 0)
    return std::nullopt;
  if (packetRows && (axis != 1 || pairStride || storeStride || storePair ||
      packetRows > shape[0] || !llvm::isPowerOf2_64(packetRows) || shape[0] % packetRows))
    return std::nullopt;
  if (pairStride && (axis != 0 || pairStride < pack ||
      pairStride > shape[0] / 2 || pairStride % pack ||
      shape[0] % (2 * pairStride) || pack * elementBytes > 8))
    return std::nullopt;
  if ((storeStride || storePair) && (axis != 1 || pairStride ||
      storeStride < 2 || !llvm::isPowerOf2_64(storeStride) ||
      storePair < storeStride || storePair > shape[1] / 2 ||
      storePair % storeStride || shape[1] % (2 * storePair)))
    return std::nullopt;
  ShmDataIODesc desc;
  desc.shape = shape;
  desc.elementBytes = elementBytes;
  desc.packAxis = axis;
  desc.packElements = pack;
  desc.pairStride = pairStride;
  desc.storeStride = storeStride;
  desc.storePair = storePair;
  desc.packetRows = packetRows;
  desc.plannedVectorAccessBytes = pack * elementBytes;
  return desc;
}

namespace {
bool legalXor(const ShmDataIODesc &io, int source, int target) {
  if (source < 0 || target < 0 || source == target || source > 30 || target > 30 ||
      !llvm::isPowerOf2_64(io.elementBytes) ||
      (int64_t(1) << std::min(source, target)) < io.elementBytes)
    return false;
  int64_t period = int64_t(1) << (std::max(source, target) + 1);
  return io.shape[0] > 0 && io.shape[1] > 0 &&
      io.shape[0] <= std::numeric_limits<int64_t>::max() / io.shape[1] / io.elementBytes &&
      (io.shape[0] * io.shape[1] * io.elementBytes) % period == 0;
}
using XorBits = std::pair<int, int>;

AffineExpr applyXors(AffineExpr p, ArrayRef<XorBits> bits, int64_t elementBytes,
                     bool inverse = false) {
  if (bits.empty()) return p;
  // Independent bit flips all read the original packet. Nesting the whole
  // affine expression for each bit makes map composition grow exponentially.
  // Keep sequential semantics when a later operation reads a modified bit.
  unsigned used = 0;
  int low = 4;
  for (auto [source, target] : bits) {
    unsigned mask = (1u << source) | (1u << target);
    if (used & mask) {
      for (size_t i = 0; i < bits.size(); ++i)
        p = applyXors(p, bits.slice(inverse ? bits.size() - 1 - i : i, 1), elementBytes);
      return p;
    }
    used |= mask;
    low = std::min({low, source, target});
  }
  // Keep the unchanged low bits outside the nonlinear expression, allowing
  // scalar-to-vector coalescing to prove adjacent elements.
  // Keep the legacy 16B granule even when more low bits are unchanged. A
  // larger divisor obscures cancellation of offsets inside a 16B vector.
  int64_t packet = (int64_t(1) << low) / elementBytes;
  unsigned dims = 0, symbols = 0;
  p.walk([&](AffineExpr e) {
    if (auto d = dyn_cast<AffineDimExpr>(e)) dims = std::max(dims, d.getPosition() + 1);
    if (auto s = dyn_cast<AffineSymbolExpr>(e)) symbols = std::max(symbols, s.getPosition() + 1);
  });
  auto simplify = [&](AffineExpr e) { return simplifyAffineExpr(e, dims, symbols); };
  auto high = simplify(p.floorDiv(packet));
  auto result = high;
  for (auto [source, target] : bits) {
    int64_t src = int64_t(1) << (source - low);
    int64_t dst = int64_t(1) << (target - low);
    auto a = simplify(high.floorDiv(src) % 2), b = simplify(high.floorDiv(dst) % 2);
    result = result - b * dst + ((a + b) % 2) * dst;
  }
  return result * packet + simplify(p % packet);
}
} // namespace

bool ShmDataIODesc::setXorSwizzle(int source, int target) {
  // Preserve the legacy single-swizzle API and its 16-byte packet contract.
  if (source < 4 || target < 4 || !legalXor(*this, source, target)) return false;
  clearSwizzles();
  swizzleSourceBit = source;
  swizzleTargetBit = target;
  return true;
}
bool ShmDataIODesc::appendXorSwizzle(int source, int target) {
  if (!legalXor(*this, source, target)) return false;
  xorSwizzles.emplace_back(source, target);
  return true;
}
void ShmDataIODesc::clearSwizzles() {
  swizzleSourceBit = swizzleTargetBit = -1;
  xorSwizzles.clear();
}
bool ShmDataIODesc::hasSwizzle() const {
  return swizzleSourceBit >= 0 || !xorSwizzles.empty();
}
AffineExpr ShmDataIODesc::swizzleElementOffset(AffineExpr p) const {
  if (swizzleSourceBit >= 0) p = applyXors(p, {{swizzleSourceBit, swizzleTargetBit}}, elementBytes);
  return applyXors(p, xorSwizzles, elementBytes);
}
AffineExpr ShmDataIODesc::unswizzleElementOffset(AffineExpr p) const {
  p = applyXors(p, xorSwizzles, elementBytes, /*inverse=*/true);
  if (swizzleSourceBit >= 0) p = applyXors(p, {{swizzleSourceBit, swizzleTargetBit}}, elementBytes);
  return p;
}

AffineMap ShmDataIODesc::getLogicalToPhysicalMap(MLIRContext *ctx) const {
  return mapLogicalToPhysical(AffineMap::getMultiDimIdentityMap(2, ctx));
}

AffineMap ShmDataIODesc::mapLogicalToPhysical(AffineMap logical) const {
  assert(logical && logical.getNumResults() == 2);
  auto simplify = [&](AffineExpr expr) {
    return simplifyAffineExpr(expr, logical.getNumDims(), logical.getNumSymbols());
  };
  auto row = logical.getResult(0), col = logical.getResult(1);
  int64_t pack = packElements;
  AffineExpr physical;
  if (pairStride) {
    // Simplification before pairing preserves proofs that adjacent register
    // elements share the same fragment, enabling vector coalescing later.
    auto fragment = simplify(row.floorDiv(pack));
    auto element = simplify(row % pack);
    int64_t groups = pairStride / pack;
    auto group = fragment.floorDiv(2 * groups) * groups + fragment % groups;
    if (2 * pack * elementBytes == 16 && shape[1] % 8 == 0) {
      auto columnGroup = col.floorDiv(8);
      col = columnGroup * 8 +
            ((col.floorDiv(4) + columnGroup.floorDiv(4) +
              group.floorDiv(groups == 1 ? 1 : 2)) % 2) * 4 +
            (col + columnGroup) % 4;
    }
    physical = (group * shape[1] + col) * (2 * pack) +
               (fragment.floorDiv(groups) % 2) * pack + element;
  } else if (storeStride) {
    auto reg = col.floorDiv(storeStride);
    int64_t group = storePair / storeStride;
    auto paired = reg.floorDiv(2 * group) * (2 * group) +
                  (reg % group) * 2 + (reg.floorDiv(group) % 2);
    physical = (col % storeStride * shape[0] + row) *
               (shape[1] / storeStride) + paired;
  } else if (packetRows) {
    physical = ((row.floorDiv(packetRows) * (shape[1] / pack) + col.floorDiv(pack)) *
                packetRows + row % packetRows) * pack + col % pack;
  } else if (packAxis == 1) {
    physical = (col.floorDiv(pack) * shape[0] + row) * pack + col % pack;
  } else {
    physical = (row.floorDiv(pack) * shape[1] + col) * pack + row % pack;
  }
  return simplifyAffineMap(AffineMap::get(logical.getNumDims(),
      logical.getNumSymbols(), swizzleElementOffset(physical)));
}

AffineMap ShmDataIODesc::getPhysicalToLogicalMap(MLIRContext *ctx) const {
  // Undo the ordered XOR composition before undoing the packed layout.
  auto p = unswizzleElementOffset(getAffineDimExpr(0, ctx));
  int64_t pack = packElements;
  auto row = p.floorDiv(pack * shape[1]) * pack + p % pack;
  auto col = p.floorDiv(pack) % shape[1];
  if (packAxis == 1) {
    row = p.floorDiv(pack) % shape[0];
    col = p.floorDiv(pack * shape[0]) * pack + p % pack;
  }
  if (packetRows) {
    row = p.floorDiv(packetRows * shape[1]) * packetRows + p.floorDiv(pack) % packetRows;
    col = (p.floorDiv(pack * packetRows) % (shape[1] / pack)) * pack + p % pack;
  }
  if (storeStride) {
    int64_t rowSize = shape[1] / storeStride;
    int64_t groups = storePair / storeStride;
    auto paired = p % rowSize;
    auto reg = paired.floorDiv(2 * groups) * (2 * groups) +
               (paired % 2) * groups + paired.floorDiv(2) % groups;
    row = p.floorDiv(rowSize) % shape[0];
    col = p.floorDiv(rowSize * shape[0]) + storeStride * reg;
  }
  if (pairStride) {
    int64_t groups = pairStride / pack;
    auto group = p.floorDiv(2 * pack * shape[1]);
    auto column = p.floorDiv(2 * pack) % shape[1];
    row = (group.floorDiv(groups) * (2 * groups) +
           (p.floorDiv(pack) % 2) * groups + group % groups) * pack + p % pack;
    col = column;
    if (2 * pack * elementBytes == 16 && shape[1] % 8 == 0) {
      auto columnGroup = column.floorDiv(8);
      col = columnGroup * 8 +
            ((column.floorDiv(4) - columnGroup.floorDiv(4) -
              group.floorDiv(groups == 1 ? 1 : 2)) % 2) * 4 +
            (column - columnGroup) % 4;
    }
  }
  return AffineMap::get(1, 0, {row, col}, ctx);
}

AffineMap ShmDataIODesc::getGlobalSourceMap(MLIRContext *ctx,
    coordXY_t sourceStrides, int64_t sourceOffset) const {
  auto inverse = getPhysicalToLogicalMap(ctx);
  return simplifyAffineMap(AffineMap::get(1, 0,
      inverse.getResult(0) * sourceStrides[0] +
      inverse.getResult(1) * sourceStrides[1] + sourceOffset));
}

unsigned ShmDataIODesc::selectDMATransferBytes(const HWSpecification &hw,
    MLIRContext *ctx, coordXY_t sourceStrides,
    unsigned sourceAlignmentBytes) const {
  if (!hw.dataCopyInfo.supportAsyncCopy || elementBytes <= 0 ||
      shape[0] <= 0 || shape[1] <= 0 || sourceStrides[0] <= 0 ||
      sourceStrides[1] <= 0 || sourceAlignmentBytes == 0 ||
      shape[0] > (1 << 20) / shape[1])
    return 0;
  int64_t total = shape[0] * shape[1];
  // Bound address arithmetic for the static proof.
  int64_t limit = std::numeric_limits<int64_t>::max() / elementBytes;
  if (sourceStrides[0] > limit / shape[0] ||
      sourceStrides[1] > limit / shape[1] ||
      sourceStrides[0] * shape[0] > limit - sourceStrides[1] * shape[1])
    return 0;
  auto source = getGlobalSourceMap(ctx, sourceStrides);
  return selectDMATransferBytes(hw, source, total, elementBytes,
                                sourceAlignmentBytes);
}

unsigned ShmDataIODesc::selectDMATransferBytes(
    const HWSpecification &hw, AffineMap source, int64_t total,
    int64_t elementBytes, unsigned sourceAlignmentBytes,
    unsigned requestedBytes) {
  if (!hw.dataCopyInfo.supportAsyncCopy || !source ||
      source.getNumDims() != 1 || source.getNumSymbols() ||
      source.getNumResults() != 1 || total <= 0 || total > (1 << 20) ||
      elementBytes <= 0 || elementBytes > 16 || !sourceAlignmentBytes)
    return 0;
  unsigned best = 0;
  for (const auto &dma : hw.dataCopyInfo.dmaTransfers) {
    if ((requestedBytes && dma.bytesPerLane != requestedBytes) ||
        dma.bytesPerLane <= best || dma.alignmentBytes == 0 ||
        dma.ldsLaneStrideBytes != dma.bytesPerLane ||
        dma.bytesPerLane % elementBytes ||
        sourceAlignmentBytes % dma.alignmentBytes)
      continue;
    int64_t elements = dma.bytesPerLane / elementBytes;
    if (total % elements) continue;
    bool legal = true;
    int64_t base = 0;
    for (int64_t p = 0; p < total; ++p) {
      int64_t address = source.compose({p})[0];
      if (address < 0 ||
          address > std::numeric_limits<int64_t>::max() / elementBytes) {
        legal = false;
        break;
      }
      if (p % elements == 0) {
        base = address;
        legal = (address * elementBytes) % dma.alignmentBytes == 0;
      } else {
        legal = address >= base && address - base == p % elements;
      }
      if (!legal) break;
    }
    if (legal) best = dma.bytesPerLane;
  }
  return best;
}

std::optional<unsigned> ShmDataIODesc::getBankConflictWays(
    const HWSpecification &hw, ArrayRef<int64_t> addresses,
    ShmAccessKind kind) const {
  return getBankConflictWays(hw, addresses, plannedVectorAccessBytes, kind);
}

std::optional<unsigned> ShmDataIODesc::getBankConflictWays(
    const HWSpecification &hw, ArrayRef<int64_t> addresses, unsigned accessBytes,
    ShmAccessKind kind) const {
  auto phases = hw.getBankConflictPhases(accessBytes, kind);
  int64_t bankBytes = hw.dataCopyInfo.singleBankBytes;
  int64_t banks = hw.dataCopyInfo.bankcount;
  if (!phases || bankBytes <= 0 || banks <= 0 ||
      addresses.size() != unsigned(hw.getWarpsize()))
    return std::nullopt;
  for (int64_t address : addresses)
    if (address < -1 || (address >= 0 &&
        (address % bankBytes || address > std::numeric_limits<int64_t>::max() -
                                              accessBytes)))
      return std::nullopt;
  unsigned worst = 0;
  for (const auto &phase : *phases) {
    std::map<int64_t, std::set<int64_t>> readWords;
    std::map<int64_t, unsigned> writes;
    for (unsigned lane : phase) {
      int64_t address = addresses[lane];
      if (address == -1) continue;
      for (int64_t word = address / bankBytes;
           word < (address + accessBytes) / bankBytes; ++word) {
        unsigned ways;
        if (kind == ShmAccessKind::Read) {
          auto &words = readWords[word % banks];
          words.insert(word);
          ways = words.size();
        } else {
          ways = ++writes[word % banks];
        }
        worst = std::max(worst, ways);
      }
    }
  }
  return worst;
}

} // namespace mlir::weft
