#include "Dialect/Weft/IR/PartialDMA.h"
#include "Conversion/ConvertToLLVM/Passes.h"
#include "Conversion/ConvertToLLVM/AsyncDMA.h"
#include "Analysis/HardwareSpecification.h"
#include "Analysis/LowerInfo.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Conversion/LLVMCommon/ConversionTarget.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/AMDGPU/IR/AMDGPUDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include "mlir/Transforms/DialectConversion.h"

using namespace mlir;

namespace {
Value indexConstant(OpBuilder &b, Location loc, int64_t n) {
  return b.create<arith::ConstantIndexOp>(loc, n);
}

SmallVector<Value> coordinates(OpBuilder &b, Location loc, Value linear,
                               ArrayRef<int64_t> shape) {
  SmallVector<Value> result(shape.size());
  for (int64_t dim = shape.size() - 1; dim >= 0; --dim) {
    Value size = indexConstant(b, loc, shape[dim]);
    result[dim] = b.create<arith::RemUIOp>(loc, linear, size);
    linear = b.create<arith::DivUIOp>(loc, linear, size);
  }
  return result;
}

// Walk source storage in stride order; the tile may have padded rows or a
// logical transpose. This defines staging order without changing its ABI.
AffineMap sourceStorageOrder(weft::AsyncCopyGmToShmOp op) {
  auto type = cast<MemRefType>(op.getSrc().getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  if (failed(type.getStridesAndOffset(strides, offset)) ||
      llvm::any_of(strides, [](int64_t s) { return ShapedType::isDynamic(s) || s <= 0; })) return {};
  SmallVector<unsigned> order;
  for (unsigned i = 0; i < type.getRank(); ++i) order.push_back(i);
  llvm::stable_sort(order, [&](unsigned a, unsigned b) { return strides[a] < strides[b]; });
  SmallVector<AffineExpr> indices(type.getRank());
  auto p = getAffineDimExpr(0, op.getContext());
  int64_t scale = 1;
  for (unsigned dim : order) {
    indices[dim] = p.floorDiv(scale) % type.getDimSize(dim);
    scale *= type.getDimSize(dim);
  }
  return AffineMap::get(1, 0, indices, op.getContext());
}

SmallVector<Value> mappedCoordinates(OpBuilder &b, Location loc, Value flat,
                                     AffineMap map) {
  SmallVector<Value> result;
  for (unsigned dim = 0; dim < map.getNumResults(); ++dim)
    result.push_back(b.create<affine::AffineApplyOp>(loc, map.getSubMap({dim}), ValueRange{flat}));
  return result;
}

// Use upstream's memref-level gather representation, but lower the pointer
// operation ourselves: upstream's chip database does not recognize gfx936.
struct GatherToGfx936 : ConvertOpToLLVMPattern<amdgpu::GatherToLDSOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(amdgpu::GatherToLDSOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &r) const final {
    if (!op->hasAttr("weft.gfx936_dma"))
      return failure();
    auto loc = op.getLoc();
    Value src = getStridedElementPtr(r, loc, cast<MemRefType>(op.getSrc().getType()),
                                     adaptor.getSrc(), adaptor.getSrcIndices());
    Value dst = getStridedElementPtr(r, loc, cast<MemRefType>(op.getDst().getType()),
                                     adaptor.getDst(), adaptor.getDstIndices());
    auto i32 = r.getI32Type();
    Value address = r.create<LLVM::PtrToIntOp>(loc, i32, dst);
    address = r.create<ROCDL::ReadfirstlaneOp>(loc, i32, address);
    dst = r.create<LLVM::IntToPtrOp>(loc, dst.getType(), address);
    auto bytes = op->getAttrOfType<IntegerAttr>("weft.dma_bytes");
    if (bytes.getInt() == 8) {
      auto module = op->getParentOfType<ModuleOp>();
      auto type = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(r.getContext()),
          {src.getType(), dst.getType(), i32, i32, i32});
      auto *symbol = module.lookupSymbol(weft::PlannedAsyncDMA);
      auto function = dyn_cast_or_null<LLVM::LLVMFuncOp>(symbol);
      if (symbol && (!function || !function.isExternal() || function.getFunctionType() != type))
        return op.emitOpError("conflicting planned DMA emission declaration");
      if (!function) {
        OpBuilder::InsertionGuard guard(r);
        r.setInsertionPointToStart(module.getBody());
        function = r.create<LLVM::LLVMFuncOp>(loc, weft::PlannedAsyncDMA, type);
        function.setConvergent(true);
        function.setNoUnwind(true);
      }
      Value width = r.create<LLVM::ConstantOp>(loc, i32, bytes.getInt());
      Value zero = r.create<LLVM::ConstantOp>(loc, i32, 0);
      auto call = r.create<LLVM::CallOp>(loc, function, ValueRange{src, dst, width, zero, zero});
      call.setConvergent(true);
      call.setNoUnwind(true);
      r.eraseOp(op);
      return success();
    }
    r.replaceOpWithNewOp<ROCDL::GlobalLoadAsyncLDSOp>(op, src, dst,
        r.getI32IntegerAttr(bytes.getInt()), r.getI32IntegerAttr(0), r.getI32IntegerAttr(0),
        ArrayAttr{}, ArrayAttr{}, ArrayAttr{});
    return success();
  }
};

// Lower NVIDIA cp.async carriers directly to nvvm.cp.async.shared.global.
struct GatherToNVVM : ConvertOpToLLVMPattern<amdgpu::GatherToLDSOp> {
  using ConvertOpToLLVMPattern::ConvertOpToLLVMPattern;
  LogicalResult matchAndRewrite(amdgpu::GatherToLDSOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &r) const final {
    if (!op->hasAttr("weft.nv_cp_async"))
      return failure();
    auto loc = op.getLoc();
    Value src = getStridedElementPtr(r, loc, cast<MemRefType>(op.getSrc().getType()),
                                     adaptor.getSrc(), adaptor.getSrcIndices());
    Value dst = getStridedElementPtr(r, loc, cast<MemRefType>(op.getDst().getType()),
                                     adaptor.getDst(), adaptor.getDstIndices());
    auto bytes = op->getAttrOfType<IntegerAttr>("weft.dma_bytes");
    int32_t size = static_cast<int32_t>(bytes.getInt());
    auto modifier = size == 16 ? NVVM::LoadCacheModifierKind::CG
                               : NVVM::LoadCacheModifierKind::CA;
    r.replaceOpWithNewOp<NVVM::CpAsyncOp>(
        op, dst, src, r.getI32IntegerAttr(size),
        NVVM::LoadCacheModifierKindAttr::get(r.getContext(), modifier),
        Value{});
    return success();
  }
};

struct LowerWeftAsyncCopyPass
    : PassWrapper<LowerWeftAsyncCopyPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerWeftAsyncCopyPass)
  LowerWeftAsyncCopyPass() = default;
  explicit LowerWeftAsyncCopyPass(bool enabled) { useAsyncCopy = enabled; }
  LowerWeftAsyncCopyPass(const LowerWeftAsyncCopyPass &other) : PassWrapper(other) {}
  Option<bool> useAsyncCopy{*this, "use-async-copy",
      llvm::cl::desc("Use gfx936 wave64 asyncmark DMA; false uses ordinary copies"),
      llvm::cl::init(true)};
  StringRef getArgument() const final { return "weft-lower-async-copy"; }
  StringRef getDescription() const final {
    return "Lower tile copies and buffer readiness for gfx936 or synchronous mode";
  }
  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<weft::WeftDialect, amdgpu::AMDGPUDialect, affine::AffineDialect, vector::VectorDialect,
        ROCDL::ROCDLDialect, NVVM::NVVMDialect, LLVM::LLVMDialect, arith::ArithDialect,
        memref::MemRefDialect, scf::SCFDialect, gpu::GPUDialect>();
  }
  void runOnOperation() final {
    if (failed(weft::validateAsyncTaskTokens(getOperation()))) return signalPassFailure();
    SmallVector<weft::AsyncCopyGmToShmOp> copies;
    SmallVector<weft::WaitBufferReadyOp> waits;
    getOperation().walk([&](weft::AsyncCopyGmToShmOp op) { copies.push_back(op); });
    getOperation().walk([&](weft::WaitBufferReadyOp op) { waits.push_back(op); });
    // Validate all launches before changing IR. These ops are block collective
    // and must execute in block-uniform control flow (the caller's contract).
    struct StagingPool { Value buffer; weft::WaitBufferReadyOp lastWait; };
    struct Repack { Value staging, destination; AffineMap map; int64_t threads; };
    SmallVector<StagingPool> pools;
    DenseMap<Operation *, Repack> repacks;
    unsigned directCount = 0, stagedCount = 0, fallbackCount = 0;
    int64_t stagingBytes = 0;
    auto *hw = GetActiveHWSpecification(&getContext());
    const bool isNvidia = hw->getKind() == HW_KIND_NVIDIA;
    const int64_t warpSize = hw->getWarpsize();
    for (auto op : copies) {
      auto function = op->getParentOfType<func::FuncOp>();
      auto threads = function ? function->getAttrOfType<IntegerAttr>("thread_num")
                              : IntegerAttr{};
      if (!threads || threads.getInt() <= 0 || threads.getInt() > 1024 ||
          (useAsyncCopy && threads.getInt() % warpSize)) {
        op.emitOpError("requires thread_num in [1,1024], a multiple of warp size in async mode");
        return signalPassFailure();
      }
      if (op.getSrc().getDefiningOp<weft::BufferViewOp>() ||
          op.getDst().getDefiningOp<weft::BufferViewOp>()) {
        op.emitOpError("run finalize-thread-tiling to materialize tile views first");
        return signalPassFailure();
      }
    }
    for (auto op : copies) {
      OpBuilder b(op);
      auto loc = op.getLoc();
      auto srcType = weft::dmaTileType(op);
      auto dstType = cast<MemRefType>(op.getDst().getType());
      int64_t threads = op->getParentOfType<func::FuncOp>()
                            ->getAttrOfType<IntegerAttr>("thread_num").getInt();
      const int64_t blockThreads = threads;
      auto requestedBytes = op->getAttrOfType<IntegerAttr>("weft.dma_bytes");
      bool enabled = useAsyncCopy && !op->hasAttr("weft.force_sync");
      unsigned dmaBytes = enabled ? weft::selectAsyncDMATransferBytes(op, requestedBytes ? requestedBytes.getInt() : 0) : 0;
      bool dma = dmaBytes != 0;
      if (auto copying = op->getAttrOfType<IntegerAttr>("weft.copy_threads")) {
        if (copying.getInt() <= 0 || copying.getInt() > threads || copying.getInt() % warpSize) {
          op.emitError("copy_threads must select complete waves within the block");
          return signalPassFailure();
        }
        threads = copying.getInt();
      }
      auto sourceMapAttr = op->getAttrOfType<AffineMapAttr>("weft.source_map");
      AffineMap sourceMap = sourceMapAttr ? sourceMapAttr.getValue() : AffineMap{};
      auto plannedDestination = op->getAttrOfType<AffineMapAttr>("weft.dma_destination_map");
      if (plannedDestination) {
        auto plannedSource = op->getAttrOfType<AffineMapAttr>("weft.dma_source_map");
        auto total = op->getAttrOfType<IntegerAttr>("weft.dma_total_elements");
        auto tid = b.getAffineDimExpr(0), round = b.getAffineDimExpr(1);
        auto expected = requestedBytes ? AffineMap::get(2, 0,
            (round * threads + tid) * (requestedBytes.getInt() * 8 / srcType.getElementTypeBitWidth()))
            : AffineMap{};
        if (!dma || !requestedBytes || dmaBytes != requestedBytes.getInt() ||
            !plannedSource || plannedSource.getValue() != sourceMap ||
            !total || total.getInt() != dstType.getNumElements() ||
            total.getInt() != srcType.getNumElements() ||
            plannedDestination.getValue() != expected) {
          op.emitError("published shared copy plan invalidated before DMA emission");
          return signalPassFailure();
        }
      }
      // The actual source descriptor is clipped along one logical axis.
      // Validate packet ownership against the published inverse LDS map,
      // even when two consecutive rows are physically adjacent in GM.
      Value valid;
      unsigned partial = 0;
      if (op->hasAttr(weft::partialShapeAttr)) {
        partial = cast<MemRefType>(op.getSrc().getType()).isDynamicDim(0) ? 0 : 1;
        valid = b.create<memref::DimOp>(loc, op.getSrc(), partial);
        // An unplanned or synchronous prefix still owns all destination
        // elements. Use the scalar guard below, never stage an unclipped read.
        if (!plannedDestination) dma = false;
      }
      if (valid && dma) {
        int64_t width = dmaBytes * 8 / srcType.getElementTypeBitWidth();
        for (int64_t i = 0; i < srcType.getNumElements(); i += width) {
          auto first = sourceMap.compose({i});
          for (int64_t j = 1; j < width; ++j) {
            auto next = sourceMap.compose({i + j});
            if (next[partial] != first[partial] ||
                next[1 - partial] != first[1 - partial] + j) {
              op.emitError("DMA packet crosses a masked axis");
              return signalPassFailure();
            }
          }
        }
      }
      Value destination = op.getDst();
      weft::WaitBufferReadyOp ready;
      if (!valid && !plannedDestination && !dma && useAsyncCopy && !op->hasAttr("weft.force_sync") && sourceMap) {
        for (Operation *next = op->getNextNode(); next; next = next->getNextNode()) {
          if (auto wait = dyn_cast<weft::WaitBufferReadyOp>(next);
              wait && wait.getToken() == op.getToken()) { ready = wait; break; }
          if (auto copy = dyn_cast<weft::AsyncCopyGmToShmOp>(next);
              copy && copy.getDst() == op.getDst()) break;
        }
        auto storageMap = sourceStorageOrder(op);
        unsigned stagedBytes = ready && storageMap
            ? weft::selectAsyncDMATransferBytes(op, requestedBytes ? requestedBytes.getInt() : 0, storageMap) : 0;
        if (stagedBytes) {
          auto stageType = MemRefType::get({srcType.getNumElements()}, srcType.getElementType(),
                                         AffineMap{}, dstType.getMemorySpace());
          Value staging;
          for (auto &pool : pools)
            if (pool.buffer.getType() == stageType && pool.lastWait->getBlock() == op->getBlock() &&
                pool.lastWait->isBeforeInBlock(op)) {
              staging = pool.buffer;
              pool.lastWait = ready;
              break;
            }
          if (!staging) {
            OpBuilder::InsertionGuard guard(b);
            // This pass runs after thread legalization, so a new memref.alloc
            // would become device malloc. Materialize static LDS explicitly.
            unsigned suffix = pools.size();
            std::string name;
            do { name = "async_lds_staging_" + std::to_string(suffix++); }
            while (getOperation().lookupSymbol(name));
            b.setInsertionPointToStart(getOperation().getBody());
            b.create<memref::GlobalOp>(loc, name, b.getStringAttr("private"), stageType,
                                       b.getUnitAttr(), false, b.getI64IntegerAttr(16));
            b.setInsertionPointToStart(&op->getParentOfType<func::FuncOp>().front());
            staging = b.create<memref::GetGlobalOp>(loc, stageType, name);
            pools.push_back({staging, ready});
            stagingBytes += srcType.getNumElements() * srcType.getElementTypeBitWidth() / 8;
          }
          // Compose logical source coordinates with their staging linear index.
          SmallVector<int64_t> strides;
          int64_t offset;
          (void)srcType.getStridesAndOffset(strides, offset);
          SmallVector<unsigned> order;
          for (unsigned dim = 0; dim < srcType.getRank(); ++dim) order.push_back(dim);
          llvm::stable_sort(order, [&](unsigned a, unsigned c) { return strides[a] < strides[c]; });
          AffineExpr flat = b.getAffineConstantExpr(0);
          int64_t scale = 1;
          for (unsigned dim : order) {
            flat = flat + sourceMap.getResult(dim) * scale;
            scale *= srcType.getDimSize(dim);
          }
          repacks[ready] = {staging, op.getDst(), AffineMap::get(1, 0, flat), threads};
          destination = staging;
          sourceMap = storageMap;
          dstType = stageType;
          dma = true;
          dmaBytes = stagedBytes;
          ++stagedCount;
        }
      }
      // A matrix-read packet may run across the global storage order. Keep
      // the requested width when staging can satisfy it, and reject only
      // after both direct and staged DMA have been considered.
      if (requestedBytes && !dma) {
        op.emitError("requested full-width DMA is not legal for this copy");
        return signalPassFailure();
      }
      if (dma && destination == op.getDst()) ++directCount;
      if (!dma) ++fallbackCount;
      Value tid = b.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
      // Disable complete waves, preserving hardware lane IDs within every DMA
      // packet. Completion/publication below remains block collective.
      scf::IfOp participants;
      // The published plan also records full-block participation. Do not
      // introduce a thread-dependent region in that case: it obscures the
      // uniform control flow needed to hoist DMA wave-base calculations.
      if (threads < blockThreads) {
        Value active = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
            tid, indexConstant(b, loc, threads));
        participants = b.create<scf::IfOp>(loc, active, false);
        b.setInsertionPointToStart(participants.thenBlock());
      }
      auto emitCopy = [&](bool direct) {
        int64_t width = direct ? dmaBytes * 8 / srcType.getElementTypeBitWidth() : 1;
        int64_t packets = srcType.getNumElements() / width;
        auto emitPacket = [&](Value linear) {
          Value flat;
          if (direct && plannedDestination) {
            Value round = b.create<arith::DivUIOp>(loc, linear, indexConstant(b, loc, threads));
            flat = b.create<affine::AffineApplyOp>(loc, plannedDestination.getValue(), ValueRange{tid, round});
          } else {
            flat = b.create<arith::MulIOp>(loc, linear, indexConstant(b, loc, width));
          }
          SmallVector<Value> srcIndices;
          if (sourceMap) srcIndices = mappedCoordinates(b, loc, flat, sourceMap);
          else srcIndices = coordinates(b, loc, flat, srcType.getShape());
          scf::IfOp guard;
          if (valid) {
            // flat = waveBase + lane * width. Inactive lanes must explicitly
            // initialize their own LDS packet before the collective wait.
            Value inside = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                                   srcIndices[partial], valid);
            guard = b.create<scf::IfOp>(loc, inside, true);
            b.setInsertionPointToStart(guard.elseBlock());
            if (direct) {
              auto packet = VectorType::get({width}, dstType.getElementType());
              Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(packet));
              b.create<vector::StoreOp>(loc, zero, destination, ValueRange{flat});
            } else {
              Value zero = b.create<arith::ConstantOp>(loc, b.getZeroAttr(dstType.getElementType()));
              b.create<memref::StoreOp>(loc, zero, destination,
                                        coordinates(b, loc, flat, dstType.getShape()));
            }
            b.setInsertionPointToStart(guard.thenBlock());
          }
          if (direct) {
            if (isNvidia) {
              // NVIDIA cp.async is per-thread: pass this thread's exact dst element index.
              auto dstIndices = coordinates(b, loc, flat, dstType.getShape());
              auto gather = b.create<amdgpu::GatherToLDSOp>(loc, op.getSrc(), srcIndices,
                  destination, dstIndices, b.getI32Type(), true);
              gather->setAttr("weft.nv_cp_async", b.getUnitAttr());
              gather->setAttr("weft.dma_bytes", b.getI64IntegerAttr(dmaBytes));
            } else {
              Value wave = b.create<arith::DivUIOp>(loc, flat,
                                                   indexConstant(b, loc, 64 * width));
              Value base = b.create<arith::MulIOp>(loc, wave,
                                                   indexConstant(b, loc, 64 * width));
              auto dstIndices = coordinates(b, loc, base, dstType.getShape());
              auto gather = b.create<amdgpu::GatherToLDSOp>(loc, op.getSrc(), srcIndices,
                  destination, dstIndices, b.getI32Type(), true);
              gather->setAttr("weft.gfx936_dma", b.getUnitAttr());
              gather->setAttr("weft.dma_bytes", b.getI64IntegerAttr(dmaBytes));
            }
          } else {
            Value value = b.create<memref::LoadOp>(loc, op.getSrc(), srcIndices);
            b.create<memref::StoreOp>(loc, value, destination,
                                      coordinates(b, loc, flat, dstType.getShape()));
          }
          if (guard) b.setInsertionPointAfter(guard);
        };
        // A full, small tile has the same packet count in every lane. Emit
        // constant rounds so LLVM need not keep a divergent 64-bit induction
        // variable, loop bound and execution mask alive alongside MMA values.
        // Keep the bounded loop for large tiles and partial waves.
        if (direct && packets % threads == 0 && packets / threads <= 16) {
          for (int64_t round = 0; round < packets; round += threads) {
            Value linear = b.create<arith::AddIOp>(loc, tid, indexConstant(b, loc, round));
            emitPacket(linear);
          }
        } else {
          Value end = indexConstant(b, loc, packets);
          Value step = indexConstant(b, loc, threads);
          auto loop = b.create<scf::ForOp>(loc, tid, end, step);
          loop->setAttr("weft.copy_implementation", b.getStringAttr(direct ? "gfx936-dma" : "synchronous"));
          b.setInsertionPointToStart(loop.getBody());
          emitPacket(loop.getInductionVar());
          b.setInsertionPointAfter(loop);
        }
      };
      if (dma && op->hasAttr("weft.guard_source_alignment")) {
        // Check the materialized view, including descriptor offset, once per
        // collective issue. Packet alignment relative to this origin has
        // already been proved by selectAsyncDMATransferBytes. Both paths use
        // the same physical map, staging buffer and publication wait.
        Value pointer = b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, op.getSrc());
        Value offset = b.create<memref::ExtractStridedMetadataOp>(loc, op.getSrc()).getOffset();
        Value bytes = b.create<arith::MulIOp>(loc, offset,
            indexConstant(b, loc, srcType.getElementTypeBitWidth() / 8));
        Value address = b.create<arith::AddIOp>(loc, pointer, bytes);
        Value residue = b.create<arith::AndIOp>(loc, address, indexConstant(b, loc, dmaBytes - 1));
        Value aligned = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
            residue, indexConstant(b, loc, 0));
        auto branch = b.create<scf::IfOp>(loc, aligned, true);
        b.setInsertionPointToStart(branch.thenBlock());
        emitCopy(true);
        b.setInsertionPointToStart(branch.elseBlock());
        emitCopy(false);
        b.setInsertionPointAfter(branch);
      } else {
        emitCopy(dma);
      }
      if (participants) b.setInsertionPointAfter(participants);
      if (dma) {
        if (isNvidia) b.create<NVVM::CpAsyncCommitGroupOp>(loc);
        else b.create<ROCDL::AsyncmarkOp>(loc);
      }
      Value completed = b.create<weft::AsyncTaskCompletedOp>(loc,
          weft::weftAsyncTaskType::get(&getContext()));
      op.getToken().replaceAllUsesWith(completed);
      op.erase();
    }
    for (auto op : waits) {
      OpBuilder b(op);
      // Keep every named completion and its publication barrier while target
      // numerics remain unresolved. The CPU DMA model alone does not establish
      // target synchronization safety, nor explain a target numerical failure.
      // Count is groups, not bytes or per-thread packets. Zero is deliberately
      // conservative across loops, branches, fallback copies and buffer slots.
      if (useAsyncCopy) {
        if (isNvidia) b.create<NVVM::CpAsyncWaitGroupOp>(op.getLoc(), b.getI32IntegerAttr(0));
        else b.create<ROCDL::WaitAsyncmarkOp>(op.getLoc(), 0);
      }
      b.create<gpu::BarrierOp>(op.getLoc());
      if (auto found = repacks.find(op); found != repacks.end()) {
        auto &repack = found->second;
        auto type = cast<MemRefType>(repack.destination.getType());
        auto loc = op.getLoc();
        int64_t width = 32 / type.getElementTypeBitWidth();
        auto packet = VectorType::get({width}, type.getElementType());
        Value tid = b.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
        Value end = indexConstant(b, loc, type.getNumElements() / width);
        Value step = indexConstant(b, loc, repack.threads);
        auto loop = b.create<scf::ForOp>(loc, tid, end, step);
        loop->setAttr("weft.copy_implementation", b.getStringAttr("lds-repack"));
        b.setInsertionPointToStart(loop.getBody());
        Value flat = b.create<arith::MulIOp>(loc, loop.getInductionVar(), indexConstant(b, loc, width));
        Value values = b.create<arith::ConstantOp>(loc, packet, b.getZeroAttr(packet));
        for (int64_t i = 0; i < width; ++i) {
          Value at = b.create<arith::AddIOp>(loc, flat, indexConstant(b, loc, i));
          auto indices = mappedCoordinates(b, loc, at, repack.map);
          Value value = b.create<memref::LoadOp>(loc, repack.staging, indices);
          values = b.create<vector::InsertOp>(loc, value, values,
                                              ArrayRef<OpFoldResult>{b.getIndexAttr(i)});
        }
        b.create<vector::StoreOp>(loc, values, repack.destination, ValueRange{flat});
        b.setInsertionPointAfter(loop);
        // Publish the packed destination and release all staging readers before
        // another issue may reuse the same staging allocation.
        b.create<gpu::BarrierOp>(loc);
      }
      op.erase();
    }
    if (failed(weft::lowerAsyncTaskTokens(getOperation()))) return signalPassFailure();
    if (!copies.empty())
      llvm::errs() << "LowerWeftAsyncCopy: " << directCount << " direct, " << stagedCount
                   << " staged, " << fallbackCount << " fallback; staging bytes " << stagingBytes << "\n";
    LowerToLLVMOptions options(&getContext());
    options.overrideIndexBitwidth(64);
    LLVMTypeConverter converter(&getContext(), options);
    RewritePatternSet patterns(&getContext());
    patterns.add<GatherToGfx936, GatherToNVVM>(converter);
    ConversionTarget target(getContext());
    target.markUnknownOpDynamicallyLegal([](Operation *op) {
      return !isa<amdgpu::GatherToLDSOp>(op) ||
             (!op->hasAttr("weft.gfx936_dma") && !op->hasAttr("weft.nv_cp_async"));
    });
    if (failed(applyPartialConversion(getOperation(), target, std::move(patterns))))
      signalPassFailure();
  }
};
} // namespace

std::unique_ptr<Pass> mlir::weft::createLowerWeftAsyncCopyPass(bool enabled) {
  return std::make_unique<LowerWeftAsyncCopyPass>(enabled);
}
