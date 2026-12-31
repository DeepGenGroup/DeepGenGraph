//===----------------------------------------------------------------------===//
// Weft block-level -> thread-level tiling (plan2).
// Every pattern checks `tiled`, consumes explicit ToThreadTile bridges and
// produces block tiles through FromThreadTile. Loops keep their block-level
// signatures. Destination-style operations retain explicit writebacks at the
// original program point; slice-copy results alias the complete destination.
// Bridge elimination is a later stage.
//===----------------------------------------------------------------------===//

// 中文阅读导航：block tile -> thread tile -> fragment
// 配套文档：同目录 WeftBaseToTheadlevelIR_plan2_中文说明.md。
//
// 【概念】block tile 是整个线程块协作处理的逻辑矩阵；thread tile 是当前线程
// 实际持有的元素集合，在这里打包成小 vector，或放在线程私有 memref 中。
// thread tile 的相邻下标未必对应 block 矩阵中的相邻元素，必须结合布局解释。
// fragment 是 thread tile 中一次计算/搬运处理的寄存器小片段；MMA 的 fragment
// 只是单条 warp 指令在当前 lane 上的操作数，warp 内所有 lane 协作完成该指令。
// 普通二维计算布局中，逐维有：
//   fragmentShape = thread_widths * warp_repeat
//   fragmentCount = block_repeat * warpInstUnroll
//   threadTileShape = fragmentCount * fragmentShape
// 例如 thread tile 为 2x32、fragment 为 1x4，片段网格为 2x8，共 16 次迭代。
// fragment 内偏移是静态的；加上当前片段 origin 得到 thread tile 下标，
// 再结合 tid 和 LowerInfo 才能得到 block tile 的逻辑坐标。
//
// 【第一阶段】ConvertWeftBaseToThreadLevelIR：
//   LowerInfoAnalysis 推断每个 (Value, 使用它的 Operation) 的布局；
//   插入必要的 ConvertLayoutOp；各 pattern 将计算改写为线程级计算；
//   用 ToThreadTile(block) 读入，用 FromThreadTile(thread) 保留原 block 类型；
//   在线程 tile 内生成 fragment 循环和显式 load/compute/store 操作；
//   尽量折叠布局一致的 To(From(...))，暂时保留外层循环的 block 类型接口。
// 【第二阶段】FinalizeThreadTiling：
//   调整可转换的 affine 循环携带值，折叠桥接，展开剩余桥接为实际访存；
//   处理 buffer_view、cast 和私有暂存，再检查中间桥接是否全部消除。
//   此时仍保留 fragment 边界供后续融合/预取；lower-weft-fragments 再内联
//   region、规划共享内存复用并按预算展开标记循环，它不在本文件中实现。
//
// 【LowerInfo 的三个用途】
//   1. 决定线程 tile 形状：thread_widths * warp_repeat * warpInstUnroll * block_repeat。
//   2. 决定元素归属：(threadIdx.x, 线程内下标) -> block 内逻辑坐标。
//   3. 判断生产者/消费者布局是否相容；WMMA C 优先 wave shuffle，其余通过共享内存交换。
// 以上乘法均为二维数组逐维相乘；单例轴、归约轴需要额外投影。
//
// 建议阅读顺序：两个 pass 的 runOnOperation -> getFullThreadTileType ->
// buildMappedAccessIndices -> FragmentTileLoopNest -> GemmOpTiling -> writeBackBlockTile ->
// ThreadTileAccess / ToThreadTileFinalization。桥接本身不等于内存写回，
// FromThreadTile 也不表示已经把所有线程的数据实际拼成一个大矩阵。
// ===========================================================================
// 本文件实现的 Pass 与 优化汇总.py 的对应关系（上面的导航写于 fragment IR 引入之前，只提到两个 Pass）：
//
//   PromoteGemmMatrixLoadsPass                第 5 项   GEMM B 改用矩阵读。
//   ConvertWeftBaseToThreadLevelIR<true>     第 6 项   ConvertWeftBaseToFragmentIR，block tile -> typed fragment。
//   ConvertFragmentToThreadIR                 第 13 项  typed fragment -> 寄存器 vector 和线程级访问。
//   FinalizeThreadTiling                      第 14 项  消除 to/from_thread_tile 桥接和 buffer_view。
//   ConvertWeftBaseToThreadLevelIR<false>    旧路径，不走 fragment IR，直接到线程级。
//
// 第 6 项不只是 lowering，下面这些优化决策都发生在它的 runOnOperation 里：
//   promoteGemmMatrixLoads      选择矩阵读（matrixLoads 选项，和第 5 项是同一个函数）。
//   sinkLoopLayoutConversions   把布局转换移出循环。优化汇总.py 把它记在第 14 项，实际在这里调用。
//   Shared 物理布局与 DMA         SharedMemoryPlan 联合规划并发布。
//   sinkWaitBufferReady         推迟 wait。
// 这里只是在 alloc 和 DMA 上打属性，真正改写地址的是 PackSharedMemory.cpp（第 15 项）。
// ===========================================================================
#include "Dialect/Weft/IR/PartialDMA.h"
#include "CheckedGlobalIO.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/LLVMIR/ROCDLDialect.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "llvm/Support/SaveAndRestore.h"

#include "Analysis/HardwareSpecification.h"
#include "Analysis/LivelinessAnalyze.h"
#include "Analysis/LowerInfo.h"
#include "Analysis/SharedMemoryPlan.h"
#include "Analysis/MatrixLoad.h"
#include "Common.h"
#include "Conversion/WeftToBase/Passes.h"
#include "Conversion/FragmentLDSPrefetch.h"
#include "SharedBufferAliases.h"
#include "WmmaLayoutConversion.h"
#include "CausalMaskLowering.h"
#include "Conversion/MaskAddBypass.h"
#include "Dialect/Weft/IR/WeftAttributes.h"
#include "Dialect/Weft/IR/WeftEnums.h"
#include "Dialect/Weft/Utils/Utils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeRange.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "Dialect/Weft/IR/WeftDialect.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir::weft {

namespace {

using weftMs = weft::attr::MemorySpace;

// Only layout analysis is shared. All block/thread value transitions live in IR.
// 第一阶段使用的布局分析入口；key 是 (Value, Operation*)，不是单独一个 Value。
// 同一逻辑矩阵在不同消费者处可能需要不同分布，所以不能只按 SSA 值缓存布局。
// 第一阶段完成后清空 s_info；第二阶段依靠桥接属性恢复信息，不依赖旧分析对象。
static LowerInfoMap *s_info = nullptr;
// emitTypedFragments：true 时各 Tiling pattern 生成 typed fragment（第 6 项），false 时生成 vector（旧路径和第 13 项）。
// s_hw：硬件规格，由 runOnOperation 设置。
// 注意：只有这个变量是 thread_local，s_info、s_hw、convertLayoutInfo 都是普通全局变量，
// 多个函数并行执行这些 Pass 时不安全。
static thread_local bool emitTypedFragments = false;
static HWSpecification *s_hw = nullptr;
// 记录显式 ConvertLayoutOp 的源布局和目标布局，供该 op 的重写使用。
// 这里存的是布局描述，不是 block SSA 值到 thread SSA 值的替换表。
static DenseMap<weft::ConvertLayoutOp, std::pair<LowerInfo, LowerInfo>>
    convertLayoutInfo;

// 判断是否已经处理过。当前实现只检查 tiled 属性是否存在，
// 即使属性值为 false 也会视为已处理；不要把它当作普通布尔条件读取。
static bool isTiled(Operation *op) { return op->hasAttr("tiled"); }
// 给新生成且不应再次切分的操作设置 tiled=true，使重复执行转换保持稳定。
static void markTiled(Operation *op, OpBuilder &builder) {
  op->setAttr("tiled", builder.getBoolAttr(true));
}

// 沿 buffer_view 的 source 链找到底层 buffer，用于识别真实内存空间。
// 这里只追踪来源，不计算偏移；实际坐标合成由 resolveViewAccess 完成。
// Stop at memref.transpose: its strided type is needed by copy vectorization
// and shared packing to avoid treating a transposed logical row as contiguous.
static Value getViewBuffer(Value value) {
  while (auto view = value.getDefiningOp<weft::BufferViewOp>())
    value = view.getSource();
  return value;
}

// Which logical tile axis is contiguous in storage? Explicit input layouts
// can put it on a non-final axis; vector loads then use a linear storage view.
static std::optional<unsigned> getPhysicalMinorCopyAxis(Value source) {
  auto type = dyn_cast<MemRefType>(source.getType());
  if (!type || type.getRank() != 2)
    return std::nullopt;
  for (unsigned axis : {0u, 1u}) {
    Value buffer = source;
    unsigned mappedAxis = axis;
    while (true) {
      if (auto view = buffer.getDefiningOp<weft::BufferViewOp>()) {
        mappedAxis += view.getSourceType().getRank() - view.getViewType().getRank();
        buffer = view.getSource();
      } else if (auto transpose = buffer.getDefiningOp<memref::TransposeOp>()) {
        mappedAxis = cast<AffineDimExpr>(
            transpose.getPermutation().getResult(mappedAxis)).getPosition();
        buffer = transpose.getIn();
      } else {
        break;
      }
    }
    auto rootType = cast<MemRefType>(buffer.getType());
    SmallVector<int64_t> strides;
    int64_t offset;
    if (succeeded(rootType.getStridesAndOffset(strides, offset)) &&
        strides[mappedAxis] == 1 &&
        ((mappedAxis + 1 == unsigned(rootType.getRank())) ||
         (rootType.hasStaticShape() && !ShapedType::isDynamic(offset) &&
          llvm::all_of(strides, [](int64_t s) {
            return !ShapedType::isDynamic(s) && s > 0;
          }))))
      return axis;
  }
  return std::nullopt;
}

// BufferView's two-dimensional type does not carry its parent's real strides.
// Follow the same trailing-axis/transpose composition as resolveViewAccess,
// without creating IR. Origins affect alignment, but not these local strides.
static std::optional<coordXY_t> getGlobalCopyStrides(Value source) {
  auto type = dyn_cast<MemRefType>(source.getType());
  if (!type || type.getRank() != 2) return std::nullopt;
  std::array<unsigned, 2> axes{0, 1};
  while (true) {
    if (auto view = source.getDefiningOp<weft::BufferViewOp>()) {
      unsigned leading = view.getSourceType().getRank() - view.getViewType().getRank();
      for (auto &axis : axes) axis += leading;
      source = view.getSource();
    } else if (auto transpose = source.getDefiningOp<memref::TransposeOp>()) {
      for (auto &axis : axes)
        axis = cast<AffineDimExpr>(transpose.getPermutation().getResult(axis)).getPosition();
      source = transpose.getIn();
    } else {
      break;
    }
  }
  type = dyn_cast<MemRefType>(source.getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  if (!type || type.getMemorySpaceAsInt() != int(weftMs::Global) ||
      failed(type.getStridesAndOffset(strides, offset))) return std::nullopt;
  return coordXY_t{strides[axes[0]], strides[axes[1]]};
}

// An owned operand's GM producers determine which logical axis is physically
// contiguous without transposing DMA packets through staging. Return the
// common contiguous axis (0 or 1), defaulting to 1 when no GM producers exist,
// or std::nullopt if producers disagree or fail alignment checks.
static std::optional<unsigned> getProducerMatrixPacketAxis(
    const SharedBufferAliases &aliases) {
  std::optional<unsigned> axis;
  for (OpOperand *use : aliases.accesses) {
    Value source;
    if (auto copy = dyn_cast<weft::AsyncCopyGmToShmOp>(use->getOwner());
        copy && use->getOperandNumber() == 1)
      source = copy.getSrc();
    else if (auto copy = dyn_cast<weft::CopyOp>(use->getOwner());
             copy && use->getOperandNumber() == 1)
      source = copy.getSrc();
    if (!source) continue;
    auto type = cast<MemRefType>(source.getType());
    if (type.getMemorySpaceAsInt() != int(weftMs::Global)) continue;
    auto strides = getGlobalCopyStrides(source);
    if (!strides) return std::nullopt;
    unsigned copyAxis;
    if ((*strides)[1] == 1) copyAxis = 1;
    else if ((*strides)[0] == 1) copyAxis = 0;
    else return std::nullopt;
    if (axis && *axis != copyAxis) return std::nullopt;
    axis = copyAxis;
    // A contiguous packet only needs unit stride along copyAxis. For dynamic
    // pitches on the outer axis, require the full-tile specialization's proof
    // for every producer.
    int64_t outerStride = (*strides)[1 - copyAxis];
    if (ShapedType::isDynamic(outerStride)) {
      auto proof = use->getOwner()->getAttrOfType<IntegerAttr>("weft.dynamic_stride_alignment");
      if (!proof || proof.getInt() < 16 || proof.getInt() % 16) return std::nullopt;
    } else if (outerStride <= 0) {
      return std::nullopt;
    }
  }
  return axis.value_or(1u);
}

// Run after instruction/layout selection and before thread tiling. A separate
// pass exposes the same block IR boundary immediately after async promotion.
// 第 5 项的核心。对每个 GEMM 的操作数，如果硬件有匹配的矩阵读指令，就插入 ReadMatrixFromShmOp，
// GEMM 改用读出来的结果。一次读 16 B，供多条 MMA 使用。
// 不满足条件时不改写，保留普通 load。
static void promoteGemmMatrixLoads(func::FuncOp kernel, LowerInfoMap &layouts,
                                   HWSpecification &hw) {
  kernel.walk([&](weft::GemmOp gemm) {
    if (isTiled(gemm)) return;
    auto tryPromote = [&](bool isA) {
      if (isA ? gemm.getTransA() : gemm.getTransB()) return;
      Value operand = isA ? gemm.getA() : gemm.getB();
      auto type = dyn_cast<MemRefType>(operand.getType());
      auto *layout = layouts.getLowerInfo(operand, gemm);
      if (!type || !layout || getPhysicalMinorCopyAxis(operand) != 1)
        return;
      if (auto *producer = getViewBuffer(operand).getDefiningOp();
          producer && producer->hasTrait<weft::ComputedTile>())
        return; // A computed memref tile is not physical shared storage.
      SharedBufferAliases aliases;
      bool hasAliases = aliases.collect(getViewBuffer(operand));
      unsigned producerAxis = 1;
      if (hasAliases) {
        auto resolvedAxis = getProducerMatrixPacketAxis(aliases);
        if (!resolvedAxis) return;
        producerAxis = *resolvedAxis;
      }
      // selected：hw.matrixLoadInsts 中第一条形状、布局和物理连续轴都匹配的指令。
      const WarpMatrtixCopyShmToRegInfo *selected = nullptr;
      for (const auto &inst : hw.matrixLoadInsts) {
        auto instAxis = matrixLoadPacketAxis(inst);
        if (instAxis && *instAxis == producerAxis &&
            matchesMatrixLoad(inst, type, *layout)) {
          selected = &inst;
          break;
        }
      }
      if (!selected) return;
      // Existing physical contracts cannot be discarded. Plain input and the
      // packet packing used by matrix reads are both supported.
      if (hasAliases) {
        for (Operation *storage : aliases.allocations) {
          auto width = storage->getAttrOfType<IntegerAttr>("weft.shared_pack");
          auto axis = storage->getAttrOfType<IntegerAttr>("weft.shared_pack_axis");
          if (width) {
            bool okRow = producerAxis == 1 && axis && axis.getInt() == 1 &&
                width.getInt() == selected->inShmLayout.thread_creg[1];
            bool okCol = producerAxis == 0 && axis && axis.getInt() == 1 &&
                width.getInt() == 1 && !storage->hasAttr("weft.shared_packet_rows");
            if ((!okRow && !okCol) ||
                storage->hasAttr("weft.shared_pair_stride") ||
                storage->hasAttr("weft.shared_store_stride")) return;
          }
        }
      }
      LowerInfo info = *layout;
      OpBuilder b(gemm);
      // Preserve an explicit software-pipeline schedule: the read belongs to
      // the consumer stage, after the existing wait, immediately before GEMM.
      auto loop = dyn_cast<affine::AffineForOp>(gemm->getParentOp());
      if (loop) {
        auto stages = loop->getAttrOfType<DenseI64ArrayAttr>("pipeline.stage");
        auto orders = loop->getAttrOfType<DenseI64ArrayAttr>("pipeline.order");
        if (stages && orders && stages.size() == orders.size() &&
            stages.size() == std::distance(loop.getBody()->begin(),
                                          std::prev(loop.getBody()->end()))) {
          auto index = std::distance(loop.getBody()->begin(), gemm->getIterator());
          SmallVector<int64_t> s(stages.asArrayRef()), o(orders.asArrayRef());
          s.insert(s.begin() + index, stages[index]);
          o.insert(o.begin() + index, orders[index]);
          loop->setAttr("pipeline.stage", b.getDenseI64ArrayAttr(s));
          loop->setAttr("pipeline.order", b.getDenseI64ArrayAttr(o));
        }
      }
      auto resultType = MemRefType::get(type.getShape(), type.getElementType());
      auto read = b.create<weft::ReadMatrixFromShmOp>(gemm.getLoc(), resultType,
          operand, ValueRange{}, selected->m, selected->n,
          type.getElementTypeBitWidth(), selected->transpose, selected->alt, 0);
      info.convertFrom = nullptr;
      info.buffer = read.getSrc();
      info.pos = LowerInfo::BufPos::In;
      layouts.addLowerInfo(read, info);
      info.buffer = read.getResult();
      layouts.addLowerInfo(gemm, info);
      info.pos = LowerInfo::BufPos::Out;
      layouts.addLowerInfo(read, info);
      if (isA) gemm.getAMutable().assign(read.getResult());
      else gemm.getBMutable().assign(read.getResult());
    };
    tryPromote(/*isA=*/true);
    tryPromote(/*isA=*/false);
  });
}

// 识别 global -> shared 搬运的特殊路径；忽略外层 view 后检查两端内存空间。
// 该路径按连续区间分工，不使用 MMA 的 LowerInfo 分布。
static bool isGlobalToSharedCopy(weft::CopyOp op) {
  auto src = dyn_cast<MemRefType>(getViewBuffer(op.getSrc()).getType());
  auto dst = dyn_cast<MemRefType>(getViewBuffer(op.getDst()).getType());
  return src && dst && src.getMemorySpaceAsInt() == int(weftMs::Global) &&
         dst.getMemorySpaceAsInt() == int(weftMs::Shared);
}

// Compatibility boundary only: translate legacy argument-based switches into
// allocation constraints. The generic planner never sees roles or ABI indices.
static LogicalResult bindSharedPlanningConstraints(func::FuncOp kernel,
    ArrayRef<StringRef> options, ArrayRef<int> arguments, SharedPlanningOptions &plan) {
  const StringRef roles[] = {"q", "k", "v"};
  for (unsigned i = 0; i < options.size(); ++i) {
    StringRef spec = options[i];
    if (spec == "auto") continue;
    bool disabled = spec == "off" || spec == "0";
    if (spec == "on" || spec == "1") spec = "8:6";
    auto pair = spec.split(':');
    int src = -1, dst = -1;
    if (!disabled && (pair.first.getAsInteger(10, src) || pair.second.getAsInteger(10, dst) ||
        src < 4 || dst < 4 || src > 30 || dst > 30 || src == dst))
      return kernel.emitError("legacy swizzle requires distinct byte bits in [4,30]");
    int argument = arguments[i];
    if (argument == -1)
      for (unsigned n = 0; n < kernel.getNumArguments(); ++n)
        if (auto role = kernel.getArgAttrOfType<StringAttr>(n, "weft.shared_role");
            role && role.getValue() == roles[i]) {
          if (argument != -1) return kernel.emitError("ambiguous shared role");
          argument = n;
        }
    if (disabled && argument < 0) continue;
    if (argument < 0 || unsigned(argument) >= kernel.getNumArguments())
      return kernel.emitError("enabled legacy swizzle requires an explicit argument binding");
    bool matched = false, invalid = false;
    kernel.walk([&](AsyncCopyGmToShmOp copy) {
      Value source = copy.getSrc();
      while (true) {
        if (auto view = source.getDefiningOp<BufferViewOp>()) source = view.getSource();
        else if (auto view = source.getDefiningOp<memref::TransposeOp>()) source = view.getIn();
        else if (auto view = source.getDefiningOp<memref::CastOp>()) source = view.getSource();
        else if (auto view = source.getDefiningOp<memref::SubViewOp>()) source = view.getSource();
        else break;
      }
      if (source != kernel.getArgument(argument)) return;
      matched = true;
      SharedBufferAliases aliases;
      if (!aliases.collect(copy.getDst())) { invalid = true; return; }
      SmallVector<std::pair<int, int>, 2> bits;
      if (!disabled) bits.emplace_back(src, dst);
      for (auto *alloc : aliases.allocations) {
        auto [it, inserted] = plan.requestedSwizzles.try_emplace(alloc, bits);
        if (!inserted && it->second != bits) invalid = true;
      }
    });
    if ((!matched && !disabled) || invalid)
      return kernel.emitError("legacy swizzle binding has no complete, consistent shared allocation");
  }
  return success();
}

// Frontend bindings stop here: the planner receives operation/allocation
// constraints and has no knowledge of argument positions or tensor roles.
static LogicalResult bindSharedCopyConstraints(func::FuncOp kernel,
    StringRef specifications, SharedPlanningOptions &plan) {
  if (specifications.empty()) return success();
  SmallVector<StringRef> entries;
  specifications.split(entries, ',');
  for (StringRef entry : entries) {
    SmallVector<StringRef> fields;
    entry.split(fields, ':');
    unsigned argument, bytes;
    int src = -1, dst = -1;
    if ((fields.size() != 2 && fields.size() != 4) ||
        fields[0].getAsInteger(10, argument) || fields[1].getAsInteger(10, bytes) ||
        argument >= kernel.getNumArguments() || (bytes != 4 && bytes != 8 && bytes != 16) ||
        (fields.size() == 4 && (fields[2].getAsInteger(10, src) ||
          fields[3].getAsInteger(10, dst) || src < 0 || dst < 0 ||
          src > 30 || dst > 30 || src == dst)))
      return kernel.emitError("shared-copy-constraints expects argument:bytes[:xor-source:xor-target]");
    bool matched = false, invalid = false;
    llvm::SmallPtrSet<Operation *, 8> constrained;
    kernel.walk([&](AsyncCopyGmToShmOp copy) {
      Value source = copy.getSrc();
      while (true) {
        if (auto view = source.getDefiningOp<BufferViewOp>()) source = view.getSource();
        else if (auto view = source.getDefiningOp<memref::TransposeOp>()) source = view.getIn();
        else if (auto view = source.getDefiningOp<memref::CastOp>()) source = view.getSource();
        else if (auto view = source.getDefiningOp<memref::SubViewOp>()) source = view.getSource();
        else break;
      }
      if (source != kernel.getArgument(argument)) return;
      matched = true;
      auto [it, inserted] = plan.requestedDMABytes.try_emplace(copy, bytes);
      if (!inserted && it->second != bytes) { invalid = true; return; }
      if (src < 0) return;
      SharedBufferAliases aliases;
      if (!aliases.collect(copy.getDst())) { invalid = true; return; }
      for (auto *alloc : aliases.allocations) {
        if (!constrained.insert(alloc).second) continue;
        auto [swizzle, fresh] = plan.requestedSwizzles.try_emplace(alloc);
        if (fresh) {
          auto layout = readSharedLayout(alloc, cast<MemRefType>(alloc->getResult(0).getType()));
          if (!layout) { invalid = true; return; }
          if (layout->swizzleSourceBit >= 0)
            swizzle->second.emplace_back(layout->swizzleSourceBit, layout->swizzleTargetBit);
          llvm::append_range(swizzle->second, layout->xorSwizzles);
        }
        swizzle->second.emplace_back(src, dst);
      }
    });
    if (!matched || invalid)
      return kernel.emitError("shared copy constraint has no complete, consistent producer group");
  }
  return success();
}

// 把 affine map 应用到 operands，并合成已有 affine.apply，返回单个索引值。
// 用于将切片偏移与局部坐标拼成底层 buffer 的访问坐标。
static Value composeAccessIndex(OpBuilder &b, Location loc, AffineMap map,
                                ValueRange operands) {
  return affine::makeComposedAffineApply(
      b, loc, map, llvm::to_vector_of<OpFoldResult>(operands));
}

// 上一个函数的单表达式版本：将 expr 包装成无 symbol 的单结果 map。
static Value composeAccessIndex(OpBuilder &b, Location loc, AffineExpr expr,
                                ValueRange operands) {
  return composeAccessIndex(
      b, loc, AffineMap::get(operands.size(), 0, expr, b.getContext()), operands);
}

// A buffer_view is an index mapping, not a physical memref descriptor.
// Its map gives the source origin; local coordinates occupy the trailing
// source axes. Compose views and transpose permutations out to the input.
// 将 view 内 indices 原地改写为真实 buffer 的 indices，同时更新 buffer。
// 每层 view 的 index_map 给出切片起点；局部坐标叠加到源的末尾若干轴。
// 例如二维 tile 位于四维张量 [batch, head, row0, col0]，局部 [i,j]
// 变为 [batch, head, row0+i, col0+j]；嵌套 view 从内向外依次组合。
// 保留原 buffer 类型，因此真实行跨度不会被误写成切片的宽度。
static void resolveViewAccess(OpBuilder &b, Location loc, Value &buffer,
                              SmallVectorImpl<Value> &indices) {
  while (true) {
    if (auto transpose = buffer.getDefiningOp<memref::TransposeOp>()) {
      SmallVector<Value> mapped(indices.size());
      for (auto [dim, expr] : llvm::enumerate(transpose.getPermutation().getResults()))
        mapped[cast<AffineDimExpr>(expr).getPosition()] = indices[dim];
      indices.assign(mapped.begin(), mapped.end());
      buffer = transpose.getIn();
      continue;
    }
    auto view = buffer.getDefiningOp<weft::BufferViewOp>();
    if (!view)
      break;
    auto map = view.getIndexMap();
    unsigned leading = map.getNumResults() - indices.size();
    SmallVector<Value> mapped;
    for (unsigned dim = 0; dim < map.getNumResults(); ++dim) {
      Value origin = composeAccessIndex(
          b, loc, map.getSubMap({dim}), view.getIndices());
      if (dim >= leading)
        origin = composeAccessIndex(
            b, loc, b.getAffineDimExpr(0) + b.getAffineDimExpr(1),
            ValueRange{origin, indices[dim - leading]});
      mapped.push_back(origin);
    }
    indices.assign(mapped.begin(), mapped.end());
    buffer = view.getSource();
  }
}

// vector.load walks the final memref axis. For a statically strided input
// whose contiguous axis is elsewhere, expose its storage as a rank-one view
// and linearize the already-resolved coordinates. No data is moved. Include
// padding in the span and preserve the source offset exactly once.
static Value loadContiguousGlobalPacket(OpBuilder &b, Location loc,
                                        VectorType vectorType, Value buffer,
                                        ArrayRef<Value> indices) {
  auto type = cast<MemRefType>(buffer.getType());
  if (type.isLastDimUnitStride())
    return b.create<vector::LoadOp>(loc, vectorType, buffer, indices);
  SmallVector<int64_t> strides;
  int64_t offset;
  auto status = type.getStridesAndOffset(strides, offset);
  assert(succeeded(status) && type.hasStaticShape());
  (void)status;
  int64_t span = 1;
  AffineExpr linear = b.getAffineConstantExpr(0);
  for (auto [i, stride] : llvm::enumerate(strides)) {
    span += (type.getDimSize(i) - 1) * stride;
    linear = linear + b.getAffineDimExpr(i) * stride;
  }
  auto flatType = MemRefType::get({span}, type.getElementType(),
      StridedLayoutAttr::get(b.getContext(), offset, {1}), type.getMemorySpace());
  Value flat = b.create<memref::ReinterpretCastOp>(loc, flatType, buffer,
      b.getIndexAttr(offset), ArrayRef<OpFoldResult>{b.getIndexAttr(span)},
      ArrayRef<OpFoldResult>{b.getIndexAttr(1)});
  Value at = composeAccessIndex(b, loc,
      AffineMap::get(indices.size(), 0, linear), indices);
  return b.create<vector::LoadOp>(loc, vectorType, flat, ValueRange{at});
}

static std::optional<LowerInfo> readTileLayout(Value value, DictionaryAttr attrs) {
  auto warpThreads = attrs.getAs<IntegerAttr>("warp_threads");
  auto ignored = attrs.getAs<IntegerAttr>("ignore_dim");
  if (!warpThreads || !ignored)
    return std::nullopt;
  LowerInfo info(warpThreads.getInt());
  info.buffer = value;
  info.ignoreDim = ignored.getInt();
  if (auto divisor = attrs.getAs<IntegerAttr>("warp_id_divisor"))
    info.warpIdDivisor = divisor.getInt();
  if (auto transform = attrs.getAs<AffineMapAttr>("logical_transform"))
    info.logicalTransform = transform.getValue();
  auto read = [&](StringRef name, coordXY_t &field) {
    auto attr = attrs.getAs<DenseI64ArrayAttr>(name);
    if (!attr || attr.size() != 2)
      return false;
    field = {attr[0], attr[1]};
    return true;
  };
  if (!read("thread_widths", info.base_layout.thread_creg) ||
      !read("thread_creg_order", info.base_layout.thread_creg_order) ||
      !read("warp_repeat", info.base_layout.warp_repeat) ||
      !read("warp_repeat_order", info.base_layout.warp_repeat_order) ||
      !read("warp_layout", info.base_layout.warp_layout) ||
      !read("warp_layout_order", info.base_layout.warp_layout_order) ||
      !read("warp_inst_unroll", info.warpInstUnroll) ||
      !read("block_repeat", info.block_repeat) ||
      !read("block_layout", info.block_layout) ||
      !read("block_layout_order", info.block_layout_order))
    return std::nullopt;
  info.thread_own_data_size = info.get_thread_widths() * info.get_warp_repeat() *
                              info.warpInstUnroll * info.get_block_repeat();
  return info;
}

// 查询 value 在 consumer 处的布局，按以下顺序寻找：
//   精确 (value, consumer) -> value 的其他用户 -> 表中同 buffer 的条目。
// 后两项是兼容改写过程中旧分析键失配的回退，不代表求出了新的最优布局。
// 若分析表不可用或未命中，尝试从定义 value 的 FromThreadTile 属性恢复。
// 返回 LowerInfo 副本，便于调用方调整切片/广播轴而不修改共享分析结果。
// 桥接恢复只重建地址映射所需字段，不恢复 mmaInst、convertFrom 等分析关系。
static std::optional<LowerInfo> findLowerInfoForValue(Value value, Operation *consumer) {
  if (s_info) {
    if (auto *info = s_info->getLowerInfo(value, consumer))
      return *info;
    for (Operation *user : value.getUsers())
      if (auto *info = s_info->getLowerInfo(value, user))
        return *info;
    for (auto &entry : *s_info)
      if (entry.second.buffer == value)
        return entry.second;
  }
  // A preceding legacy vector update can change an operand before its pattern
  // runs. Recover its layout from the bridge itself, not an SSA replacement map.
  auto bridge = value.getDefiningOp<weft::FromThreadTileOp>();
  if (!bridge)
    return std::nullopt;
  return readTileLayout(value, bridge->getAttrDictionary());
}

// A/B layouts may only budget one MMA's registers. A bridge represents the
// complete tile, so include block_repeat and preserve singleton broadcast axes.
// 输入 block tile 及其布局，返回当前线程持有“完整 tile”的 vector 类型。
// 对普通二维轴：T[d] = thread_widths[d] * warp_repeat[d] *
//                         warpInstUnroll[d] * block_repeat[d]。
// warp_layout、block_layout 不直接乘入 T，因为它们分配的是其他线程/warp 的工作。
// 不能直接使用旧 thread_own_data_size：GEMM A/B 的该字段可能只预算一次 MMA。
// 原 shape 为 1 的轴或二维 ignoreDim 轴压到 1；一维且 ignoreDim=0 时，
// 唯一的物理轴对应布局的第 1 轴。只接受静态 rank 1/2 和正的有效大小。
static FailureOr<VectorType> getFullThreadTileType(Value blockTile,
                                                   const LowerInfo &info) {
  auto type = dyn_cast<ShapedType>(blockTile.getType());
  if (!type || !type.hasStaticShape() || type.getRank() < 1 ||
      type.getRank() > 2)
    return failure();
  auto full = info.get_thread_widths() * info.get_warp_repeat() *
              info.warpInstUnroll * info.get_block_repeat();
  SmallVector<int64_t, 2> shape;
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    unsigned layoutDim = type.getRank() == 1 && info.ignoreDim == 0 ? 1 : dim;
    int64_t size = type.getDimSize(dim) == 1 ||
                          (type.getRank() == 2 && info.ignoreDim == dim)
                      ? 1 : full[layoutDim];
    if (size <= 0 || size > std::numeric_limits<int>::max())
      return failure();
    shape.push_back(size);
  }
  return VectorType::get(shape, type.getElementType());
}

// A copy slice can have different extents from the buffer whose layout was
// inferred. Preserve lane/warp ownership while recomputing the repeat counts.
// 将已知 buffer 的布局调整到实际 copy 切片的大小，只更新副本 info。
// 保持 lane/warp 分工不变，用 shape[d] / get_block_widths()[axis] 重算 block_repeat。
// 切片必须整除一个布局覆盖单元；单例轴设置 ignoreDim，变成非单例时取消该轴忽略。
// 因此这个函数不支持任意尾块补零或带掩码的不整除切片。
static LogicalResult setCopyTileShape(LowerInfo &info, ArrayRef<int64_t> shape) {
  if (shape.empty() || shape.size() > 2)
    return failure();
  auto widths = info.get_block_widths();
  for (unsigned dim = 0; dim < shape.size(); ++dim) {
    unsigned axis = shape.size() == 1 && info.ignoreDim == 0 ? 1 : dim;
    if (shape[dim] == 1) {
      info.block_repeat[axis] = 1;
      info.ignoreDim = axis;
    } else {
      if (widths[axis] <= 0 || shape[dim] % widths[axis] != 0)
        return failure();
      info.block_repeat[axis] = shape[dim] / widths[axis];
      if (info.ignoreDim == static_cast<int>(axis))
        info.ignoreDim = -1;
    }
  }
  return success();
}

// Keep layout metadata on each bridge: equal vector shapes do not imply equal
// distributions across lanes. No Value -> Value replacement table is needed.
// 把 LowerInfo 的地址映射及各层布局序列化到桥接 op 上。
// tile_layout 保存最终七输入、二输出 affine map；其余属性保留分解参数，
// 用于从线程内 packed 下标构造 map 操作数、比较布局、或恢复 LowerInfo。
// 相同 vector shape 不意味着 lane 所有权相同，不能只记录形状。
// getAffineMap 会更新 LowerInfo 内部辅助字段，所以这里对副本调用。
static DictionaryAttr tileLayoutAttrs(const LowerInfo &info, OpBuilder &builder) {
  NamedAttrList attrs;
  LowerInfo layout = info;
  attrs.set("tile_layout", AffineMapAttr::get(layout.getAffineMap()));
  if (info.warpIdDivisor != 1)
    attrs.set("warp_id_divisor", builder.getI64IntegerAttr(info.warpIdDivisor));
  if (info.logicalTransform)
    attrs.set("logical_transform", AffineMapAttr::get(info.logicalTransform));
  attrs.set("thread_widths", builder.getDenseI64ArrayAttr(info.get_thread_widths()));
  attrs.set("warp_repeat", builder.getDenseI64ArrayAttr(info.get_warp_repeat()));
  attrs.set("warp_inst_unroll", builder.getDenseI64ArrayAttr(info.warpInstUnroll));
  attrs.set("thread_creg_order", builder.getDenseI64ArrayAttr(info.base_layout.thread_creg_order));
  attrs.set("warp_repeat_order", builder.getDenseI64ArrayAttr(info.base_layout.warp_repeat_order));
  attrs.set("warp_layout", builder.getDenseI64ArrayAttr(info.get_warp_layout()));
  attrs.set("warp_layout_order", builder.getDenseI64ArrayAttr(info.base_layout.warp_layout_order));
  attrs.set("block_repeat", builder.getDenseI64ArrayAttr(info.get_block_repeat()));
  attrs.set("block_layout", builder.getDenseI64ArrayAttr(info.get_block_layout()));
  attrs.set("block_layout_order", builder.getDenseI64ArrayAttr(info.get_block_layout_order()));
  attrs.set("warp_threads", builder.getI64IntegerAttr(info.warp_threads));
  attrs.set("ignore_dim", builder.getI64IntegerAttr(info.ignoreDim));
  attrs.set("tiled", builder.getBoolAttr(true));
  return attrs.getDictionary(builder.getContext());
}

static void setTileLayout(Operation *bridge, const LowerInfo &info,
                          OpBuilder &builder) {
  for (NamedAttribute attr : tileLayoutAttrs(info, builder))
    bridge->setAttr(attr.getName(), attr.getValue());
}

// 创建 block -> thread 的显式表示边界，并附上完整布局属性。
// tileType 决定返回 SSA vector 还是可写的线程 memref；此时尚未展开实际 load。
// 后续可能与 FromThreadTile 抵消，也可能在 finalization 生成取数/布局交换。
static Value toThreadTile(Value value, Type tileType, const LowerInfo &info,
                           OpBuilder &builder, Location loc) {
  auto bridge = builder.create<weft::ToThreadTileOp>(loc, tileType, value);
  setTileLayout(bridge, info, builder);
  return bridge.getResult();
}

// 将线程数据包装为原 blockType，供尚未改写的用户和循环接口继续使用。
// 这是逻辑表示桥接，不会自动分配完整 block buffer，也不会自动写回目的地址。
static Value fromThreadTile(Value value, Type blockType, const LowerInfo &info,
                             OpBuilder &builder, Location loc) {
  auto bridge = builder.create<weft::FromThreadTileOp>(loc, blockType, value);
  setTileLayout(bridge, info, builder);
  return bridge.getResult();
}

// 在当前 builder 插入点生成 gpu.thread_id x；尽管名字叫 find，实际会创建 op。
// 在使用位置生成保证支配关系。这里的 tid 是整个 block 内的线程编号，
// LowerInfo 的 map 还会把它分解为 laneId 和 warpId。
static Value findThreadIdxOp(Operation *op, OpBuilder &builder) {
  // Materialize at the use site, so the value always dominates its consumer.
  return builder.create<gpu::ThreadIdOp>(op->getLoc(), gpu::Dimension::x);
}

// A whole-tile store into independent shared storage can use the producer's
// register distribution. The consumer redistributes by loading that storage;
// converting the registers first would introduce a second LDS round trip.
// Keep slices and potentially aliasing storage on the existing path. A copy
// result aliases the physical destination and does not constrain store layout.
static bool canStoreProducerLayout(weft::CopyOp copy, Value input) {
  SharedBufferAliases aliases;
  if (input != copy.getSrc() || !aliases.collect(copy.getDst()))
    return false;
  auto src = dyn_cast<MemRefType>(input.getType());
  auto dst = dyn_cast<MemRefType>(copy.getDst().getType());
  if (!src || !dst || !src.hasStaticShape() ||
      src.getShape() != dst.getShape() ||
      dst.getMemorySpaceAsInt() != int(weftMs::Shared))
    return false;
  // Use the IR's value/storage contract, not a list of producer op names.
  // In particular, memory-effect-free views are still aliases, not values.
  Operation *producer = input.getDefiningOp();
  if (!producer || !producer->hasTrait<weft::ComputedTile>())
    return false;
  auto map = copy.getOffsetMap();
  if (map.getNumInputs() != 0)
    return false;
  bool whole = map.getNumResults() == 1 &&
      map.getResult(0) == getAffineConstantExpr(dst.getRank(), copy.getContext());
  bool zero = map.getNumResults() == unsigned(dst.getRank()) &&
      llvm::all_of(map.getResults(), [](AffineExpr e) {
        auto c = dyn_cast<AffineConstantExpr>(e);
        return c && c.getValue() == 0;
      });
  return whole || zero;
}

// Owned shared storage has an address layout, not a register distribution.
// Copy results retain that identity; each reader can load its requested lanes
// directly. Do not classify computed memref-typed values as physical storage.
static bool isSharedCopyStorage(Value value) {
  SharedBufferAliases aliases;
  if (!aliases.collect(value))
    return false;
  // Other destination-style operations can still forward their temporary
  // registers through a ConvertLayoutOp (e.g. singleton-axis reductions).
  // Leave those candidates intact until their own lowering decides whether
  // the allocation must actually be materialized.
  return llvm::any_of(aliases.accesses, [&](OpOperand *use) {
    return isa<weft::CopyOp, weft::AsyncCopyGmToShmOp>(use->getOwner()) &&
           use->getOperandNumber() == 1;
  });
}

static AffineMap effectiveThreadTileMap(LowerInfo info, ShapedType block,
                                        VectorType tile, MLIRContext *ctx);
static bool sameThreadTileCoordinates(AffineMap a, AffineMap b, VectorType tile,
                                       int64_t threads);

// B-permuted C registers already hold contiguous groups, but their K groups
// need not have the order of a conventional A fragment. Consume those registers
// in place by permuting BOTH reduction operands. B must be physical storage:
// changing the coordinates of another computed register tile is not a load.
// The exhaustive coordinate proof below also rejects incompatible wave tilings.
static void adaptGemmReductionLayouts(func::FuncOp kernel, LowerInfoMap &infos) {
  auto threads = kernel->getAttrOfType<IntegerAttr>("thread_num");
  if (!threads)
    return;
  kernel.walk([&](weft::GemmOp gemm) {
    if (isTiled(gemm))
      return;
    Operation *producer = gemm.getA().getDefiningOp();
    if (!producer || !producer->hasTrait<weft::ComputedTile>())
      return;
    auto *source = infos.getLowerInfo(gemm.getA(), producer);
    auto *a = infos.getLowerInfo(gemm.getA(), gemm);
    auto *b = infos.getLowerInfo(gemm.getB(), gemm);
    if (!source || !a || !b ||
        a->logicalTransform || !a->mmaInst || !b->mmaInst)
      return;
    auto matrixRead = gemm.getB().getDefiningOp<weft::ReadMatrixFromShmOp>();
    // A selected block read still obtains its distribution from physical LDS.
    // Reanalysis must adapt that read together with the GEMM, otherwise the
    // register-valued result hides the storage and forces P through LDS.
    // Shared reads with multiple consumers keep their existing contract.
    if (matrixRead && (!matrixRead.isBlockForm() || !matrixRead.getResult().hasOneUse() ||
        !infos.getLowerInfo(matrixRead.getSrc(), matrixRead) ||
        !infos.getLowerInfo(matrixRead.getResult(), matrixRead)))
      return;
    Value bStorage = matrixRead ? matrixRead.getSrc() : gemm.getB();
    auto aType = dyn_cast<MemRefType>(gemm.getA().getType());
    auto bType = dyn_cast<MemRefType>(bStorage.getType());
    // Layout 3.4 or native compatible layouts (e.g. NVIDIA m16n8k16 C -> A):
    // the producer's registers already match the consumer's A tile coordinates,
    // so no conversion and no B change is needed. Proven per element.
    if (aType && aType.getRank() == 2 && aType.hasStaticShape()) {
      auto sourceTile = getFullThreadTileType(gemm.getA(), *source);
      auto targetTile = getFullThreadTileType(gemm.getA(), *a);
      if (succeeded(sourceTile) && succeeded(targetTile) && *sourceTile == *targetTile &&
          sameThreadTileCoordinates(
              effectiveThreadTileMap(*source, aType, *sourceTile, kernel.getContext()),
              effectiveThreadTileMap(*a, aType, *targetTile, kernel.getContext()),
              *targetTile, threads.getInt())) {
        a->convertFrom = nullptr;
        return;
      }
    }
    if (!source->logicalTransform)
      return;
    if (!aType || !bType || aType.getRank() != 2 || bType.getRank() != 2 ||
        !aType.hasStaticShape() || !bType.hasStaticShape() ||
        aType.getDimSize(1) != bType.getDimSize(0) ||
        bType.getMemorySpaceAsInt() != int(weftMs::Shared))
      return;
    Value root = getViewBuffer(bStorage);
    auto argument = dyn_cast<BlockArgument>(root);
    bool external = argument && isa<func::FuncOp>(argument.getOwner()->getParentOp());
    if (!external && !isSharedCopyStorage(root))
      return;

    int64_t g = source->get_warp_layout()[1];
    if (g <= 1 || g > 64 || !llvm::isPowerOf2_64(g))
      return;
    int64_t span = g * g * g;
    if (aType.getDimSize(1) % span != 0)
      return;
    auto *ctx = kernel.getContext();
    auto row = getAffineDimExpr(0, ctx), col = getAffineDimExpr(1, ctx);
    // For g=4, hardware K=16*q+4*lane+reg becomes 16*lane+4*q+reg
    // inside each 64-element group. This is a bijection of the full K axis.
    auto permute = [&](AffineExpr k) {
      return k.floorDiv(span) * span + (k.floorDiv(g) % g) * g * g +
             (k.floorDiv(g * g) % g) * g + k % g;
    };
    LowerInfo target = *a;
    target.logicalTransform = AffineMap::get(2, 0, {row, permute(col)}, ctx);
    auto fromType = getFullThreadTileType(gemm.getA(), *source);
    auto toType = getFullThreadTileType(gemm.getA(), target);
    if (failed(fromType) || failed(toType) || *fromType != *toType ||
        !sameThreadTileCoordinates(
            effectiveThreadTileMap(*source, aType, *fromType, ctx),
            effectiveThreadTileMap(target, aType, *toType, ctx),
            *toType, threads.getInt()))
      return;
    // Preserve a possible independent N permutation of B/C (GEMM chains).
    auto bMap = b->logicalTransform;
    if (bMap && (bMap.getNumDims() != 2 || bMap.getNumSymbols() != 0 ||
                 bMap.getNumResults() != 2 || bMap.getResult(0) != row ||
                 bMap.getResult(1).isFunctionOfDim(0)))
      return;
    LowerInfo adaptedB = *b;
    adaptedB.logicalTransform = AffineMap::get(
        2, 0, {permute(row), bMap ? bMap.getResult(1) : col}, ctx);
    if (matrixRead) {
      auto *hw = GetActiveHWSpecification(ctx);
      const auto *inst = getMatrixLoadInstruction(matrixRead, *hw);
      if (!inst || !matchesMatrixLoad(*inst, bType, adaptedB)) return;
    }
    target.convertFrom = nullptr;
    adaptedB.convertFrom = nullptr;
    *a = target;
    *b = adaptedB;
    if (matrixRead) {
      // Update the resolved entries, not the candidate collection: inference
      // has already finished. Packing and fragment lowering must see exactly
      // the same distribution as this single-use read's GEMM consumer.
      adaptedB.buffer = matrixRead.getSrc();
      adaptedB.pos = LowerInfo::BufPos::In;
      adaptedB.op = matrixRead;
      *infos.getLowerInfo(matrixRead.getSrc(), matrixRead) = adaptedB;
      adaptedB.buffer = matrixRead.getResult();
      adaptedB.pos = LowerInfo::BufPos::Out;
      *infos.getLowerInfo(matrixRead.getResult(), matrixRead) = adaptedB;
    }
  });
}

static void splitMultiUseZeroOps(func::FuncOp kernel) {
  SmallVector<weft::ZeroOp> zeros;
  kernel.walk([&](weft::ZeroOp op) {
    if (!isTiled(op) && !op.getResult().use_empty() && !op.getResult().hasOneUse())
      zeros.push_back(op);
  });
  for (weft::ZeroOp zero : zeros) {
    for (OpOperand &use : llvm::make_early_inc_range(zero.getResult().getUses())) {
      Operation *insertBefore = use.getOwner();
      while (Operation *parent = insertBefore->getParentOp()) {
        if (isa<weft::BlockOp, weft::MaskOp>(parent))
          insertBefore = parent;
        else
          break;
      }
      OpBuilder builder(insertBefore);
      auto clone = cast<weft::ZeroOp>(builder.clone(*zero));
      use.set(clone.getResult());
    }
    if (zero.use_empty())
      zero.erase();
  }
}

static std::optional<TypedAttr> getStaticSplatValue(Value value) {
  while (value) {
    Attribute attr;
    if (matchPattern(value, m_Constant(&attr))) {
      if (auto dense = dyn_cast<DenseElementsAttr>(attr); dense && dense.isSplat())
        return dyn_cast<TypedAttr>(dense.getSplatValue<Attribute>());
      if (auto typed = dyn_cast<TypedAttr>(attr);
          typed && isa<FloatAttr, IntegerAttr>(typed))
        return typed;
      return std::nullopt;
    }
    if (auto zero = value.getDefiningOp<weft::ZeroOp>()) {
      if (auto shaped = dyn_cast<ShapedType>(zero.getResult().getType()))
        return dyn_cast<TypedAttr>(
            Builder(zero.getContext()).getZeroAttr(shaped.getElementType()));
      return std::nullopt;
    }
    if (auto from = value.getDefiningOp<weft::FromThreadTileOp>()) {
      value = from.getThreadTile();
      continue;
    }
    if (auto to = value.getDefiningOp<weft::ToThreadTileOp>()) {
      value = to.getBlockTile();
      continue;
    }
    if (auto pack = value.getDefiningOp<weft::PackFragOp>()) {
      value = pack.getSource();
      continue;
    }
    if (auto unpack = value.getDefiningOp<weft::UnpackFragOp>()) {
      value = unpack.getSource();
      continue;
    }
    if (auto bcast = value.getDefiningOp<vector::BroadcastOp>()) {
      value = bcast.getSource();
      continue;
    }
    return std::nullopt;
  }
  return std::nullopt;
}

static void insertConvertLayoutOps(LowerInfoMap &infoMap) {
  struct Conversion { Operation *user; Value input; LowerInfo from; LowerInfo to; };
  SmallVector<Conversion, 8> conversions;
  // Snapshot first: adding conversion layouts can rehash the analysis map.
  for (auto &entry : infoMap) {
    auto &info = entry.second;
    if (auto copy = dyn_cast_or_null<weft::CopyOp>(info.op);
        copy && isGlobalToSharedCopy(copy))
      continue;
    if (info.convertFrom && info.buffer && info.op && !isTiled(info.op))
      conversions.push_back({info.op, info.buffer, *info.convertFrom, info});
  }
  for (auto &conversion : conversions) {
    // A preceding conversion may already serve this use.
    if (conversion.user->getNumOperands() &&
        !llvm::is_contained(conversion.user->getOperands(), conversion.input))
      continue;
    if (auto zeroOp = conversion.input.getDefiningOp<weft::ZeroOp>()) {
      // A zero has no lane ownership constraint. Give this consumer a private
      // zero in its target layout instead of inserting a layout conversion.
      OpBuilder builder(conversion.user);
      auto fresh = cast<weft::ZeroOp>(builder.clone(*zeroOp));
      Value freshVal = fresh.getResult();
      LowerInfo targetOut = conversion.to;
      targetOut.buffer = freshVal;
      targetOut.pos = LowerInfo::BufPos::Out;
      targetOut.convertFrom = nullptr;
      infoMap.addLowerInfo(fresh, targetOut);
      LowerInfo targetIn = targetOut;
      targetIn.pos = LowerInfo::BufPos::In;
      infoMap.addLowerInfo(conversion.user, targetIn);
      if (isa<weft::BlockOp>(conversion.user))
        conversion.input.replaceUsesWithIf(freshVal, [&](OpOperand &use) {
          return conversion.user->isAncestor(use.getOwner());
        });
      else
        conversion.user->replaceUsesOfWith(conversion.input, freshVal);
      if (auto *oldInfo = infoMap.getLowerInfo(conversion.input, conversion.user))
        oldInfo->convertFrom = nullptr;
      continue;
    }
    if (isSharedCopyStorage(conversion.input)) {
      // The previous user's access distribution does not constrain this
      // memory read. Keep the consumer layout without staging through scratch.
      infoMap.getLowerInfo(conversion.input, conversion.user)->convertFrom = nullptr;
      continue;
    }
    if (auto copy = dyn_cast<weft::CopyOp>(conversion.user);
        copy && canStoreProducerLayout(copy, conversion.input)) {
      // Change only this copy's source layout. Destination readers (including
      // MMA) retain their own layouts and the store's existing block barrier.
      auto *info = infoMap.getLowerInfo(conversion.input, conversion.user);
      *info = conversion.from;
      info->buffer = conversion.input;
      info->op = conversion.user;
      info->pos = LowerInfo::BufPos::In;
      info->convertFrom = nullptr;
      continue;
    }
    if (auto block = dyn_cast<ShapedType>(conversion.input.getType())) {
      auto kernel = conversion.user->getParentOfType<func::FuncOp>();
      auto threads =
          kernel ? kernel->getAttrOfType<IntegerAttr>("thread_num") : IntegerAttr{};
      auto fromType = getFullThreadTileType(conversion.input, conversion.from);
      auto toType = getFullThreadTileType(conversion.input, conversion.to);
      // Do not elide a layout handoff when a replicated short-M producer
      // (fewer active warps) feeds a full-workgroup consumer: staging the
      // small scalar/tile through shared memory lets inactive warps skip the
      // entire replicated producer compute chain.
      int64_t fromActiveWarps =
          flat_size(conversion.from.get_block_layout()) * conversion.from.warpIdDivisor;
      int64_t toActiveWarps =
          flat_size(conversion.to.get_block_layout()) * conversion.to.warpIdDivisor;
      bool crossesActiveWarpDomain = fromActiveWarps < toActiveWarps;
      if (!crossesActiveWarpDomain && threads && succeeded(fromType) &&
          succeeded(toType) && *fromType == *toType &&
          sameThreadTileCoordinates(
              effectiveThreadTileMap(conversion.from, block, *fromType,
                                     conversion.user->getContext()),
              effectiveThreadTileMap(conversion.to, block, *toType,
                                     conversion.user->getContext()),
              *fromType, threads.getInt())) {
        if (auto *info = infoMap.getLowerInfo(conversion.input, conversion.user))
          info->convertFrom = nullptr;
        continue;
      }
    }
    OpBuilder builder(conversion.user);
    auto op = builder.create<weft::ConvertLayoutOp>(conversion.user->getLoc(),
        conversion.input.getType(), conversion.input, builder.getStringAttr("lowerinfo.convert"));
    infoMap.updateLowerInfoForLayoutConvertOp(op, conversion.to);
    annotateWmmaLayoutConversion(op, conversion.from, conversion.to);
    convertLayoutInfo.insert({op, {conversion.from, conversion.to}});
    // Share a dominating conversion with every consumer requesting the same
    // logical coordinates. Otherwise later GEMMs can materialize the entire
    // producer tile inside each fragment load. This is a value/dominance and
    // layout proof, independent of attention, tile dimensions, or MMA names.
    auto kernel = op->getParentOfType<func::FuncOp>();
    auto threads = kernel->getAttrOfType<IntegerAttr>("thread_num");
    auto block = dyn_cast<ShapedType>(conversion.input.getType());
    auto targetType = getFullThreadTileType(conversion.input, conversion.to);
    Operation *producer = conversion.input.getDefiningOp();
    bool immutableTile = isa<VectorType>(conversion.input.getType()) ||
        (producer && producer->hasTrait<weft::ComputedTile>());
    if (immutableTile && threads && block && succeeded(targetType)) {
      DominanceInfo dominance(kernel);
      auto targetMap = effectiveThreadTileMap(conversion.to, block, *targetType,
                                              op.getContext());
      SmallVector<Operation *> users(conversion.input.getUsers());
      for (Operation *user : users) {
        if (user == op || !dominance.properlyDominates(op, user))
          continue;
        auto *info = infoMap.getLowerInfo(conversion.input, user);
        if (!info)
          continue;
        auto type = getFullThreadTileType(conversion.input, *info);
        if (succeeded(type) && *type == *targetType &&
            sameThreadTileCoordinates(targetMap,
                effectiveThreadTileMap(*info, block, *type, op.getContext()),
                *type, threads.getInt()))
          user->replaceUsesOfWith(conversion.input, op->getResult(0));
      }
    }
    conversion.user->replaceUsesOfWith(conversion.input, op->getResult(0));
  }
}

// Inference propagates the contiguous public C layout to all consumers. Keep
// the instruction accumulator in its hardware layout and make the boundary
// explicit, once per GEMM result (including branched uses).
static void insertWmmaCLayoutOps(func::FuncOp kernel, LowerInfoMap &infoMap) {
  kernel.walk([&](weft::GemmOp gemm) {
    const auto *layouts = infoMap.getGemmLayouts(gemm);
    if (!layouts)
      return;
    LowerInfo source = layouts->computation, target = layouts->result;
    auto threads = kernel->getAttrOfType<IntegerAttr>("thread_num");
    auto block = cast<ShapedType>(gemm.getC().getType());
    auto sourceTile = getFullThreadTileType(gemm.getC(), source);
    auto targetTile = getFullThreadTileType(gemm.getC(), target);
    if (threads && succeeded(sourceTile) && succeeded(targetTile) &&
        *sourceTile == *targetTile && sameThreadTileCoordinates(
            effectiveThreadTileMap(source, block, *sourceTile, kernel.getContext()),
            effectiveThreadTileMap(target, block, *targetTile, kernel.getContext()),
            *sourceTile, threads.getInt()))
      return;
    // Inference keeps the public contract on both acc and C. Materialize the
    // instruction boundary in both directions; loop sinking may subsequently
    // keep the carrier in computation layout and restore the public exit.
    OpBuilder seedBuilder(gemm);
    Value acc = gemm.getAcc();
    Value seed;
    if (acc.getDefiningOp<weft::ZeroOp>()) {
      // A zero has no lane ownership constraint. Give this use a native
      // zero without altering the layout of other users of the public zero.
      seed = seedBuilder.create<weft::ZeroOp>(gemm.getLoc(), acc.getType());
    } else {
      auto convert = seedBuilder.create<weft::ConvertLayoutOp>(gemm.getLoc(),
          acc.getType(), acc, seedBuilder.getStringAttr("wmma_acc"));
      annotateWmmaLayoutConversion(convert, target, source);
      convertLayoutInfo.insert({convert, {target, source}});
      LowerInfo seedIn = target;
      seedIn.buffer = acc;
      seedIn.pos = LowerInfo::BufPos::In;
      seedIn.convertFrom = nullptr;
      infoMap.addLowerInfo(convert, seedIn);
      seed = convert->getResult(0);
    }
    LowerInfo seedOut = source;
    seedOut.buffer = seed;
    seedOut.pos = LowerInfo::BufPos::Out;
    infoMap.addLowerInfo(seed.getDefiningOp(), seedOut);
    seedOut.pos = LowerInfo::BufPos::In;
    infoMap.addLowerInfo(gemm, seedOut);
    gemm.getAccMutable().assign(seed);
    OpBuilder b(gemm);
    b.setInsertionPointAfter(gemm);
    auto convert = b.create<weft::ConvertLayoutOp>(gemm.getLoc(),
        gemm.getC().getType(), gemm.getC(), b.getStringAttr("wmmaC"));
    annotateWmmaLayoutConversion(convert, source, target);
    infoMap.updateLowerInfoForLayoutConvertOp(convert, target);
    // A scalar block records layouts on its enclosing weft.block, whereas
    // the actual SSA use is a nested affine.load. Preserve these analysis
    // keys too; updateLowerInfoForLayoutConvertOp handles only direct users.
    SmallVector<LowerInfo, 4> nestedUses;
    for (auto &entry : infoMap)
      if (entry.second.buffer == gemm.getC() && entry.second.op != gemm &&
          entry.second.op != convert) {
        LowerInfo use = entry.second;
        use.buffer = convert->getResult(0);
        nestedUses.push_back(use);
      }
    for (const LowerInfo &use : nestedUses)
      infoMap.addLowerInfo(use.op, use);
    convertLayoutInfo.insert({convert, {source, target}});
    gemm.getC().replaceAllUsesExcept(convert->getResult(0), convert);
    // Reacquire after inserting map entries, which can invalidate pointers.
    *infoMap.getLowerInfo(gemm.getC(), gemm) = source;
  });
}

// Adjacent inverse boundaries (e.g. between GEMMs) need no exchange. Prove
// equality of every lane/register coordinate before removing them; equal
// shapes alone are not sufficient. Loop exits still retain their public contract.
static void foldInverseLayoutConversions(func::FuncOp kernel, LowerInfoMap &infos) {
  auto threads = kernel->getAttrOfType<IntegerAttr>("thread_num");
  if (!threads) return;
  SmallVector<weft::ConvertLayoutOp> candidates;
  kernel.walk([&](weft::ConvertLayoutOp op) { candidates.push_back(op); });
  // Consumers first so erased producers cannot remain in the candidate list.
  for (auto outer : llvm::reverse(candidates)) {
    auto inner = outer.getMemref().getDefiningOp<weft::ConvertLayoutOp>();
    if (!inner || !inner->hasOneUse()) continue;
    auto a = convertLayoutInfo.find(inner), b = convertLayoutInfo.find(outer);
    if (a == convertLayoutInfo.end() || b == convertLayoutInfo.end()) continue;
    Value input = inner.getMemref(), result = outer->getResult(0);
    auto block = dyn_cast<ShapedType>(input.getType());
    if (!block || input.getType() != result.getType()) continue;
    auto fromType = getFullThreadTileType(input, a->second.first);
    auto toType = getFullThreadTileType(result, b->second.second);
    if (failed(fromType) || failed(toType) || *fromType != *toType ||
        !sameThreadTileCoordinates(
            effectiveThreadTileMap(a->second.first, block, *fromType, kernel.getContext()),
            effectiveThreadTileMap(b->second.second, block, *toType, kernel.getContext()),
            *toType, threads.getInt())) continue;
    SmallVector<LowerInfo, 4> uses;
    for (auto &entry : infos)
      if (entry.second.buffer == result && entry.second.op != outer) {
        auto info = entry.second;
        info.buffer = input;
        info.convertFrom = nullptr;
        uses.push_back(info);
      }
    for (auto &info : uses) infos.addLowerInfo(info.op, info);
    result.replaceAllUsesWith(input);
    // Leave the now-dead inner op until the traversal has finished.
    convertLayoutInfo.erase(outer);
    outer.erase();
  }
  SmallVector<weft::ConvertLayoutOp> dead;
  kernel.walk([&](weft::ConvertLayoutOp op) {
    if (op->use_empty()) dead.push_back(op);
  });
  for (auto op : dead) {
    convertLayoutInfo.erase(op);
    op.erase();
  }
}

// A layout permutation commutes with an elementwise recurrence. Keep the
// carrier in the producer's layout and convert only the loop result. Support
// both GEMM + Add and the explicit GEMM acc recurrence, without changing their
// respective FP grouping or requiring an Add to recover the public contract.
// Match whole-vector copy writeback or an SSA cast/yield backedge explicitly;
// do not move physical memory, partial updates, extra carrier reads, or
// nonuniform initial values.
// 优化汇总.py 第 14 项记录的“布局转换移出循环”，实际在第 6 项调用。
//   before:  for { pv = mmac(...); s = convert(pv); O = alpha * O + s; copy(O) }
//   after:   for { pv = mmac(...); O = alpha * O + pv; copy(O) }  然后 convert(O)
// 跨 lane 重排（ds.bpermute）从每轮一次变成循环结束一次。
// 显式 GEMM acc 也沿用 C 布局，避免每轮在 alpha * O 和 MMAC 之间做布局转换。
static void sinkLoopLayoutConversions(func::FuncOp kernel, LowerInfoMap &infos) {
  // 候选为 GEMM 的结果转换；后续同时匹配 Add 递推和已融合的 acc 递推。
  SmallVector<weft::ConvertLayoutOp> candidates;
  kernel.walk([&](weft::ConvertLayoutOp op) {
    if (op.getMemref().getDefiningOp<weft::GemmOp>())
      candidates.push_back(op);
  });
  for (auto convert : candidates) {
    auto loop = dyn_cast<affine::AffineForOp>(convert->getParentOp());
    auto found = convertLayoutInfo.find(convert);
    if (!loop || found == convertLayoutInfo.end() ||
        !getWmmaShufflePlan(convert) || !convert->hasOneUse())
      continue;
    auto add = dyn_cast<weft::AddOp>(*convert->getUsers().begin());
    auto gemm = convert.getMemref().getDefiningOp<weft::GemmOp>();
    weft::ConvertLayoutOp seedConvert;
    weft::CastOp seedCast;
    Value carrier;
    Value writeback;
    Operation *recurrence = nullptr;
    if (add && add->getBlock() == loop.getBody() && add->hasOneUse()) {
      carrier = add.getLhs() == convert->getResult(0)
                    ? add.getRhs() : add.getLhs();
      writeback = add.getResult();
      recurrence = add;
    } else if (gemm && gemm->getBlock() == loop.getBody() && gemm->hasOneUse()) {
      seedConvert = gemm.getAcc().getDefiningOp<weft::ConvertLayoutOp>();
      if (!seedConvert || !seedConvert->hasOneUse())
        continue;
      auto seedLayout = convertLayoutInfo.find(seedConvert);
      auto threads = kernel->getAttrOfType<IntegerAttr>("thread_num");
      if (seedLayout == convertLayoutInfo.end() || !threads)
        continue;
      // The input and output boundaries must be exact inverses, not merely
      // same-shaped tiles. Check both endpoints, including logical transforms.
      auto equivalent = [&](LowerInfo lhs, LowerInfo rhs) {
        Value value = convert.getMemref();
        auto type = cast<ShapedType>(value.getType());
        auto l = getFullThreadTileType(value, lhs);
        auto r = getFullThreadTileType(value, rhs);
        return succeeded(l) && succeeded(r) && *l == *r &&
            sameThreadTileCoordinates(
                effectiveThreadTileMap(lhs, type, *l, kernel.getContext()),
                effectiveThreadTileMap(rhs, type, *r, kernel.getContext()),
                *l, threads.getInt());
      };
      if (!equivalent(seedLayout->second.first, found->second.second) ||
          !equivalent(seedLayout->second.second, found->second.first))
        continue;
      carrier = seedConvert.getMemref();
      seedCast = carrier.getDefiningOp<weft::CastOp>();
      if (seedCast) {
        auto src = dyn_cast<ShapedType>(seedCast->getOperand(0).getType());
        auto dst = dyn_cast<ShapedType>(carrier.getType());
        if (!seedCast->hasOneUse() || seedCast->getBlock() != loop.getBody() ||
            !src || !dst || src.getShape() != dst.getShape() ||
            src.getElementType() != dst.getElementType())
          continue;
        carrier = seedCast->getOperand(0);
      }
      writeback = convert->getResult(0);
      recurrence = seedCast ? seedCast.getOperation() : seedConvert.getOperation();
    } else {
      continue;
    }
    // Online softmax carries alpha * O + PV. Only a single-use, row-wise
    // scale is eligible; prove that projecting the C permutation onto rows
    // leaves alpha's lane/register coordinates unchanged before moving it.
    Value conditionalState;
    scf::IfOp conditional = carrier.getDefiningOp<scf::IfOp>();
    weft::CastOp bypassCast;
    weft::MulOp scale = carrier.getDefiningOp<weft::MulOp>();
    if (conditional) {
      if (!conditional->hasAttr("weft.lazy_rebase") ||
          conditional->getBlock() != loop.getBody() || !carrier.hasOneUse() ||
          getControlUniformity(conditional.getCondition()) == ControlUniformity::Unknown)
        continue;
      unsigned slot = cast<OpResult>(carrier).getResultNumber();
      scale = conditional.thenYield().getOperand(slot).getDefiningOp<weft::MulOp>();
      Value bypass = conditional.elseYield().getOperand(slot);
      bypassCast = bypass.getDefiningOp<weft::CastOp>();
      if (bypassCast) {
        auto a = dyn_cast<ShapedType>(bypassCast.getOperand().getType());
        auto b = dyn_cast<ShapedType>(bypass.getType());
        if (!bypassCast->hasOneUse() || !a || !b || a.getShape() != b.getShape() ||
            a.getElementType() != b.getElementType()) continue;
        bypass = bypassCast.getOperand();
      }
      if (!scale || !scale->hasOneUse() ||
          scale->getBlock() != &conditional.getThenRegion().front() ||
          (scale.getLhs() != bypass && scale.getRhs() != bypass)) continue;
      conditionalState = carrier;
    }
    Value alpha;
    if (scale) {
      if ((!conditional && scale->getBlock() != loop.getBody()) || !scale->hasOneUse())
        continue;
      carrier = scale.getLhs();
      alpha = scale.getRhs();
      auto lhsArg = dyn_cast<BlockArgument>(carrier);
      if (!lhsArg || lhsArg.getOwner() != loop.getBody())
        std::swap(carrier, alpha);
    }
    auto arg = dyn_cast<BlockArgument>(carrier);
    if (!arg || arg.getOwner() != loop.getBody() || arg.getArgNumber() == 0 ||
        !isa<VectorType>(arg.getType()))
      continue;
    // index：carrier 在 iter_args 中的下标。
    // initial / splat：初值必须是 splat 常量，重排后不变，所以不需要转换。
    // copy：把结果写回 carrier 的 whole-tile copy。yield：循环终结符。
    unsigned index = arg.getArgNumber() - 1;
    auto initial = loop.getInits()[index].getDefiningOp<arith::ConstantOp>();
    auto splat = initial ? dyn_cast<DenseElementsAttr>(initial.getValue())
                         : DenseElementsAttr{};
    auto initialBoundary = loop.getInits()[index].getDefiningOp<weft::ConvertLayoutOp>();
    bool nativeInitial = false;
    if (initialBoundary) {
      auto layout = convertLayoutInfo.find(initialBoundary);
      auto threads = kernel->getAttrOfType<IntegerAttr>("thread_num");
      auto shape = dyn_cast<ShapedType>(carrier.getType());
      auto equivalent = [&](LowerInfo lhs, LowerInfo rhs) {
        auto l = getFullThreadTileType(carrier, lhs);
        auto r = getFullThreadTileType(carrier, rhs);
        return succeeded(l) && succeeded(r) && *l == *r &&
            sameThreadTileCoordinates(
                effectiveThreadTileMap(lhs, shape, *l, kernel.getContext()),
                effectiveThreadTileMap(rhs, shape, *r, kernel.getContext()),
                *l, threads.getInt());
      };
      nativeInitial = layout != convertLayoutInfo.end() && threads && shape &&
          initialBoundary.getMemref().getType() == carrier.getType() &&
          equivalent(layout->second.first, found->second.first) &&
          equivalent(layout->second.second, found->second.second);
    }
    auto copy = dyn_cast<weft::CopyOp>(*writeback.getUsers().begin());
    Operation *yield = loop.getBody()->getTerminator();
    if (!(splat && splat.isSplat()) && !nativeInitial) continue;
    SmallVector<Value> backedgeCasts;
    if (copy) {
      if (copy.getSrc() != writeback || copy.getDst() != carrier ||
          copy->getBlock() != loop.getBody() || !copy->use_empty() ||
          yield->getOperand(index) != carrier)
        continue;
      auto map = copy.getOffsetMap();
      if (map.getNumInputs() || map.getNumResults() != 1 ||
          map.getResult(0) != getAffineConstantExpr(2, kernel.getContext()))
        continue;
    } else {
      // Graph lowering uses immutable SSA states. Only representation casts
      // may intervene, with no observer or second yielded state on this edge.
      Value edge = writeback;
      while (edge.hasOneUse()) {
        auto castOp = dyn_cast<weft::CastOp>(*edge.getUsers().begin());
        if (!castOp || castOp->getBlock() != loop.getBody()) break;
        auto src = dyn_cast<ShapedType>(edge.getType());
        auto dst = dyn_cast<ShapedType>(castOp.getResult().getType());
        if (!src || !dst || src.getShape() != dst.getShape() ||
            src.getElementType() != dst.getElementType()) break;
        edge = castOp.getResult();
        backedgeCasts.push_back(edge);
      }
      if (!edge.hasOneUse() || *edge.getUsers().begin() != yield ||
          yield->getOperand(index) != edge)
        continue;
    }
    if (llvm::any_of(carrier.getUses(), [&](OpOperand &use) {
          return use.getOwner() != (scale ? scale.getOperation() : recurrence) &&
                 !(conditional && use.getOwner() == (bypassCast ? bypassCast.getOperation()
                                                         : conditional.elseYield().getOperation())) &&
                 !(copy && (use.getOwner() == copy || use.getOwner() == yield));
        }))
      continue;
    // No carrier may be yielded in a second result with a different layout.
    if (llvm::count(yield->getOperands(), carrier) != (copy ? 1 : 0))
      continue;
    auto [source, target] = found->second;
    auto type = cast<ShapedType>(carrier.getType());
    if (type.getShape() != cast<ShapedType>(convert.getMemref().getType()).getShape())
      continue;
    // alpha 原来按目标布局读取，现在要按 source 布局读取。
    // 逐线程坐标必须证明不变，否则 alpha 会乘到错误的行上。
    std::optional<LowerInfo> alphaLayout;
    if (scale && isa<ShapedType>(alpha.getType())) {
      auto alphaType = dyn_cast<ShapedType>(alpha.getType());
      auto *oldAlpha = infos.getLowerInfo(alpha, scale);
      auto threads = kernel->getAttrOfType<IntegerAttr>("thread_num");
      if (!alphaType || alphaType.getRank() != 2 ||
          alphaType.getDimSize(0) != type.getDimSize(0) ||
          alphaType.getDimSize(1) != 1 || !oldAlpha || !threads)
        continue;
      LowerInfo projected = source;
      projected.buffer = alpha;
      projected.op = scale;
      projected.pos = LowerInfo::BufPos::In;
      projected.ignoreDim = 1;
      projected.thread_own_data_size[1] = 1;
      projected.convertFrom = nullptr;
      auto oldTile = getFullThreadTileType(alpha, *oldAlpha);
      auto newTile = getFullThreadTileType(alpha, projected);
      if (failed(oldTile) || failed(newTile) || *oldTile != *newTile ||
          !sameThreadTileCoordinates(
              effectiveThreadTileMap(*oldAlpha, alphaType, *oldTile, kernel.getContext()),
              effectiveThreadTileMap(projected, alphaType, *newTile, kernel.getContext()),
              *newTile, threads.getInt()))
        continue;
      alphaLayout = projected;
    }
    // 开始改写：循环结果后插入 boundary 转换，再把循环内相关值的 LowerInfo 改成 source 布局，最后删除原 convert。
    OpBuilder b(loop);
    b.setInsertionPointAfter(loop);
    Value result = loop.getResult(index);
    auto boundary = b.create<weft::ConvertLayoutOp>(loop.getLoc(),
        result.getType(), result, b.getStringAttr("loop_result"));
    infos.updateLowerInfoForLayoutConvertOp(boundary, target);
    annotateWmmaLayoutConversion(boundary, source, target);
    convertLayoutInfo.insert({boundary, {source, target}});
    result.replaceAllUsesExcept(boundary->getResult(0), boundary);
    // Initial splats are permutation-invariant; other uses retain their layout.
    for (auto &entry : infos) {
      auto &info = entry.second;
      if (info.buffer != carrier && info.buffer != writeback &&
          !llvm::is_contained(backedgeCasts, info.buffer) &&
          !(seedCast && info.buffer == seedCast->getResult(0)) &&
          !(scale && info.buffer == scale.getResult()) &&
          !(conditionalState && info.buffer == conditionalState) &&
          !(bypassCast && info.buffer == bypassCast.getResult()) &&
          !(info.buffer == result && info.op == loop) &&
          !(info.buffer == loop.getInits()[index] && info.op == loop))
        continue;
      Value buffer = info.buffer;
      Operation *owner = info.op;
      auto pos = info.pos;
      info = source;
      info.buffer = buffer;
      info.op = owner;
      info.pos = pos;
      info.convertFrom = nullptr;
    }
    if (nativeInitial) {
      // The preceding loop already produces this exact native distribution.
      // Bypass only this init edge; other public consumers keep their boundary.
      Value native = initialBoundary.getMemref();
      loop.getInitsMutable()[index].set(native);
      LowerInfo init = source;
      init.buffer = native;
      init.op = loop;
      init.pos = LowerInfo::BufPos::In;
      init.convertFrom = nullptr;
      if (auto *existing = infos.getLowerInfo(native, loop)) *existing = init;
      else infos.addLowerInfo(loop, init);
      llvm::errs() << "Loop layout handoff: native initial accumulator retained\n";
    }
    LowerInfo input = source;
    input.buffer = convert.getMemref();
    input.pos = LowerInfo::BufPos::In;
    Operation *inputUser = add ? add.getOperation() : *writeback.getUsers().begin();
    input.op = inputUser;
    input.convertFrom = nullptr;
    // addLowerInfo appends inference candidates; it does not overwrite an
    // already-resolved use. Restoring the original C SSA edge must replace
    // that use's old public layout as well, or Copy recreates an implicit
    // exchange and changes the loop carrier back to the public distribution.
    if (auto *existing = infos.getLowerInfo(input.buffer, inputUser))
      *existing = input;
    else
      infos.addLowerInfo(inputUser, input);
    if (seedConvert) {
      LowerInfo seed = source;
      seed.buffer = seedConvert.getMemref();
      seed.pos = LowerInfo::BufPos::In;
      seed.convertFrom = nullptr;
      // This key may already exist for acc; update the resolved entry too.
      if (auto *existing = infos.getLowerInfo(seed.buffer, gemm)) {
        seed.op = gemm;
        *existing = seed;
      } else {
        infos.addLowerInfo(gemm, seed);
      }
      seedConvert->getResult(0).replaceAllUsesWith(seedConvert.getMemref());
      convertLayoutInfo.erase(seedConvert);
      seedConvert.erase();
    }
    if (alphaLayout)
      infos.addLowerInfo(scale, *alphaLayout);
    convert->getResult(0).replaceAllUsesWith(convert.getMemref());
    convertLayoutInfo.erase(convert);
    convert.erase();
  }
}

// The peeled epilogue consumes the loop's accumulator through the same
// wave-uniform rebase as a regular iteration. Cancel its public/native
// round-trip across that rebase, retaining the final GEMM's public boundary.
// Prove both layouts and alpha's row projection before changing any analysis
// entries; extra reads or a lane-divergent rebase keep the original contract.
static void foldRebasedLoopResultLayouts(func::FuncOp kernel, LowerInfoMap &infos) {
  auto threads = kernel->getAttrOfType<IntegerAttr>("thread_num");
  if (!threads) return;
  SmallVector<weft::ConvertLayoutOp> seeds;
  kernel.walk([&](weft::GemmOp gemm) {
    if (auto seed = gemm.getAcc().getDefiningOp<weft::ConvertLayoutOp>())
      seeds.push_back(seed);
  });
  unsigned folded = 0;
  for (auto seed : seeds) {
    if (!seed->hasOneUse()) continue;
    Value state = seed.getMemref();
    auto conditional = state.getDefiningOp<scf::IfOp>();
    if (!conditional || !conditional->hasAttr("weft.lazy_rebase") ||
        !state.hasOneUse() || conditional->getBlock() != seed->getBlock() ||
        getControlUniformity(conditional.getCondition()) == ControlUniformity::Unknown)
      continue;
    unsigned slot = cast<OpResult>(state).getResultNumber();
    auto scale = conditional.thenYield().getOperand(slot).getDefiningOp<weft::MulOp>();
    auto bypass = conditional.elseYield().getOperand(slot).getDefiningOp<weft::CastOp>();
    if (!scale || !bypass || !scale->hasOneUse() || !bypass->hasOneUse() ||
        scale->getBlock() != &conditional.getThenRegion().front() ||
        bypass->getBlock() != &conditional.getElseRegion().front()) continue;
    auto boundary = bypass.getOperand().getDefiningOp<weft::ConvertLayoutOp>();
    if (!boundary || boundary->getBlock() != conditional->getBlock() ||
        !isa<VectorType>(boundary.getMemref().getType()) ||
        !boundary.getMemref().getDefiningOp<affine::AffineForOp>()) continue;
    auto role = boundary->getAttrOfType<StringAttr>("value");
    if (!role || role.getValue() != "loop_result") continue;
    Value carrier = boundary->getResult(0);
    Value alpha;
    if (scale.getLhs() == carrier) alpha = scale.getRhs();
    else if (scale.getRhs() == carrier) alpha = scale.getLhs();
    else continue;
    if (llvm::any_of(carrier.getUsers(), [&](Operation *user) {
          return user != scale && user != bypass;
        })) continue;
    auto a = convertLayoutInfo.find(boundary), b = convertLayoutInfo.find(seed);
    if (a == convertLayoutInfo.end() || b == convertLayoutInfo.end()) continue;
    auto [native, publicLayout] = a->second;
    auto shape = dyn_cast<ShapedType>(carrier.getType());
    auto sameShape = [&](Value value) {
      auto type = dyn_cast<ShapedType>(value.getType());
      return type && shape && type.getShape() == shape.getShape() &&
             type.getElementType() == shape.getElementType();
    };
    if (!sameShape(state) || !sameShape(scale.getResult()) ||
        !sameShape(bypass.getResult())) continue;
    auto equivalent = [&](LowerInfo lhs, LowerInfo rhs) {
      auto l = getFullThreadTileType(carrier, lhs);
      auto r = getFullThreadTileType(carrier, rhs);
      return succeeded(l) && succeeded(r) && *l == *r &&
          sameThreadTileCoordinates(
              effectiveThreadTileMap(lhs, shape, *l, kernel.getContext()),
              effectiveThreadTileMap(rhs, shape, *r, kernel.getContext()),
              *l, threads.getInt());
    };
    if (!equivalent(publicLayout, b->second.first) ||
        !equivalent(native, b->second.second)) continue;
    auto alphaType = dyn_cast<ShapedType>(alpha.getType());
    auto *oldAlpha = infos.getLowerInfo(alpha, scale);
    if (!alphaType || alphaType.getRank() != 2 || shape.getRank() != 2 ||
        alphaType.getDimSize(0) != shape.getDimSize(0) ||
        alphaType.getDimSize(1) != 1 || !oldAlpha) continue;
    LowerInfo projected = native;
    projected.buffer = alpha;
    projected.op = scale;
    projected.pos = LowerInfo::BufPos::In;
    projected.ignoreDim = 1;
    projected.thread_own_data_size[1] = 1;
    projected.convertFrom = nullptr;
    auto oldTile = getFullThreadTileType(alpha, *oldAlpha);
    auto newTile = getFullThreadTileType(alpha, projected);
    if (failed(oldTile) || failed(newTile) || *oldTile != *newTile ||
        !sameThreadTileCoordinates(
            effectiveThreadTileMap(*oldAlpha, alphaType, *oldTile, kernel.getContext()),
            effectiveThreadTileMap(projected, alphaType, *newTile, kernel.getContext()),
            *newTile, threads.getInt())) continue;

    *oldAlpha = projected;
    SmallVector<LowerInfo, 4> replacementUses;
    for (auto &entry : infos) {
      auto &info = entry.second;
      if (info.op == boundary || info.op == seed) continue;
      if (info.buffer != carrier && info.buffer != state &&
          info.buffer != scale.getResult() && info.buffer != bypass.getResult() &&
          info.buffer != seed->getResult(0)) continue;
      Value buffer = info.buffer;
      Operation *owner = info.op;
      auto pos = info.pos;
      info = native;
      info.buffer = buffer;
      info.op = owner;
      info.pos = pos;
      info.convertFrom = nullptr;
      if (buffer == carrier || buffer == seed->getResult(0)) {
        auto replacement = info;
        replacement.buffer = buffer == carrier ? boundary.getMemref() : state;
        replacementUses.push_back(replacement);
      }
    }
    for (auto &info : replacementUses) {
      if (auto *existing = infos.getLowerInfo(info.buffer, info.op)) *existing = info;
      else infos.addLowerInfo(info.op, info);
    }
    carrier.replaceAllUsesWith(boundary.getMemref());
    seed->getResult(0).replaceAllUsesWith(state);
    convertLayoutInfo.erase(seed);
    convertLayoutInfo.erase(boundary);
    seed.erase();
    boundary.erase();
    ++folded;
  }
  if (folded)
    llvm::errs() << "Rebased loop-result layouts: " << folded
                 << " native accumulator handoffs; row coordinates retained\n";
}

// 生成 index 类型常量，供循环下标、取模、向量位置和地址计算共用。
static Value createIndexConstant(OpBuilder &builder, Location loc,
                                 int64_t value) {
  return builder.create<arith::ConstantIndexOp>(loc, value);
}

// 将只依赖一个 index 值的表达式构造成 affine.apply，返回计算后的 index。
static Value createSingleDimAffineApply(OpBuilder &builder, Location loc,
                                        AffineExpr expr, Value operand) {
  auto map = AffineMap::get(1, 0, expr, builder.getContext());
  return builder.create<affine::AffineApplyOp>(loc, map, operand);
}

// 计算 operand % divisor，用来拆出某层局部坐标；除数为 1 时直接返回 0。
static Value modBy(OpBuilder &builder, Location loc, Value operand,
                   int64_t divisor) {
  assert(divisor > 0 && "affine modulo divisor must be positive");
  if (divisor == 1) {
    return createIndexConstant(builder, loc, 0);
  }
  auto d0 = builder.getAffineDimExpr(0);
  return createSingleDimAffineApply(builder, loc, d0 % divisor, operand);
}

// 计算 operand floordiv divisor，用来去掉更内层坐标；除数为 1 时返回原值。
static Value floorDivBy(OpBuilder &builder, Location loc, Value operand,
                        int64_t divisor) {
  assert(divisor > 0 && "affine floordiv divisor must be positive");
  if (divisor == 1) {
    return operand;
  }
  auto d0 = builder.getAffineDimExpr(0);
  return createSingleDimAffineApply(builder, loc, d0.floorDiv(divisor),
                                    operand);
}

// 生成 lhs + rhs 的 affine 索引表达式，例如 mask 的起点加 block 内坐标。
static Value addIndexValues(OpBuilder &builder, Location loc, Value lhs,
                            Value rhs) {
  auto d0 = builder.getAffineDimExpr(0);
  auto d1 = builder.getAffineDimExpr(1);
  auto map = AffineMap::get(2, 0, d0 + d1, builder.getContext());
  return builder.create<affine::AffineApplyOp>(loc, map, ValueRange{lhs, rhs});
}

// 按 order 将二维坐标展平：flat = xy[order[0]] +
// xy[order[1]] * layout[order[0]]，其中 order[0] 是变化最快的轴。
// 例如 shape=[2,3]、xy=[1,2]：order=[0,1] 得 1+2*2；
// order=[1,0] 得 2+1*3。不能把 order 固定理解为 C 数组行优先。
// 只有一个元素时直接生成 0；这与 LowerInfo 中 UnflattenIndexToXY 互为对应。
static Value flattenXY(OpBuilder &builder, Location loc, ArrayRef<Value> xy,
                       coordXY_t order, coordXY_t layout) {
  assert(xy.size() == 2 && "expected two coordinates");
  if (flat_size(layout) == 1) {
    return createIndexConstant(builder, loc, 0);
  }
  auto d0 = builder.getAffineDimExpr(0);
  auto d1 = builder.getAffineDimExpr(1);
  AffineExpr dims[] = {d0, d1};
  AffineExpr flat = dims[order[0]] + dims[order[1]] * layout[order[0]];
  auto map = AffineMap::get(2, 0, flat, builder.getContext());
  return builder.create<affine::AffineApplyOp>(loc, map, xy);
}

/// LowerInfo map 固定接收七个参数：
/// [tid, br0, br1, iu0, iu1, flattened_warp_repeat, flattened_register]。
/// wr/reg 的展平顺序由 layout 指定，不能假定行优先。
// 把分层坐标整理成 LowerInfo::getAffineMap 约定的七个实参。
// br/iu 保留每轴独立参数；wr/reg 分别按各自 order 展平成一个参数。
// tid 已隐含 lane 与 warp 坐标，所以不再额外传入 laneId、warpId。
static SmallVector<Value, 7>
buildLowerInfoMapOperands(OpBuilder &builder, Location loc, LowerInfo &info,
                          Value tidx, Value br0, Value br1, Value iu0,
                          Value iu1, Value wr0, Value wr1, Value reg0,
                          Value reg1) {
  SmallVector<Value, 7> operands;
  operands.push_back(tidx);
  operands.push_back(br0);
  operands.push_back(br1);
  operands.push_back(iu0);
  operands.push_back(iu1);
  SmallVector<Value, 2> wrXY{wr0, wr1};
  SmallVector<Value, 2> regXY{reg0, reg1};
  operands.push_back(flattenXY(builder, loc, wrXY,
                               info.base_layout.warp_repeat_order,
                               info.get_warp_repeat()));
  operands.push_back(flattenXY(builder, loc, regXY,
                               info.base_layout.thread_creg_order,
                               info.get_thread_widths()));
  return operands;
}

// 应用 LowerInfo 的二维地址 map，并投影成实际 rank 个索引。
// 二维 ignoreDim 轴返回 0；归约掉第 0 轴的一维结果使用 map 的第 1 个结果。
// 返回的是 block tile 内逻辑坐标；如果底层还有 buffer_view，需要再加 view 偏移。
static SmallVector<Value, 2> applyLowerInfoMap(OpBuilder &builder, Location loc,
                                               LowerInfo &info,
                                               ArrayRef<Value> mapOperands,
                                               unsigned rank) {
  SmallVector<Value, 2> indices;
  auto map = info.getAffineMap();
  for (unsigned i = 0; i < rank && i < map.getNumResults(); ++i) {
    unsigned layoutDim = rank == 1 && info.ignoreDim == 0 ? 1 : i;
    if (rank == 2 && info.ignoreDim >= 0 &&
        static_cast<unsigned>(info.ignoreDim) == layoutDim) {
      indices.push_back(createIndexConstant(builder, loc, 0));
      continue;
    }
    auto oneResultMap = AffineMap::get(map.getNumDims(), map.getNumSymbols(),
                                       map.getResult(layoutDim), builder.getContext());
    indices.push_back(
        builder.create<affine::AffineApplyOp>(loc, oneResultMap, mapOperands));
  }
  return indices;
}

/// 将线程 tile 下标拆为 br/iu/wr/reg，再应用含 tid 的布局 map 得到 block 坐标。
/// 每维满足 iv = (((br * instUnroll + iu) * warpRepeat + wr) * threadWidth +
/// reg)。
// 核心逆打包函数：输入当前线程的 tileIvs，输出它们在 block tile 中的坐标。
// 记 W=thread_widths[d]、R=warp_repeat[d]、U=warpInstUnroll[d]：
//   br = iv / (U*R*W)，iu = (iv / (R*W)) % U，
//   wr = (iv % (R*W)) / W，reg = iv % W。
// 线程内部排列为 [br][iu][wr][reg]，reg 最内层；这里不把 tid 加到 iv 上，
// 而是把 tid 与上述分层坐标一起交给 LowerInfo map。
// 在 LowerInfo.h 中，每轴 block 坐标是：
//   br*blockWidth + warpCoord*warpInstWidth*U + iu*warpInstWidth
//   + wr*warpWidth + laneCoord*W + reg。
// laneCoord 来自 tid%warp_threads；warpCoord 来自 tid/warp_threads，
// 各自再按 warp_layout_order、block_layout_order 拆成二维。
static SmallVector<Value, 2>
buildMappedAccessIndices(OpBuilder &builder, Location loc, LowerInfo &info,
                         Value tidx, ArrayRef<Value> tileIvs, unsigned rank) {
  Value zero = createIndexConstant(builder, loc, 0);
  SmallVector<Value, 2> brs;
  SmallVector<Value, 2> ius;
  SmallVector<Value, 2> wrs;
  SmallVector<Value, 2> regs;

  for (int i = 0; i < 2; ++i) {
    Value iv = i < static_cast<int>(tileIvs.size()) ? tileIvs[i] : zero;
    if (rank == 1 && info.ignoreDim == 0)
      iv = i == 1 ? tileIvs[0] : zero;
    int64_t threadWidth = info.get_thread_widths()[i];
    int64_t warpRepeat = info.get_warp_repeat()[i];
    int64_t instUnroll = info.warpInstUnroll[i];
    int64_t repeatWidth = warpRepeat * threadWidth;
    int64_t unrollWidth = instUnroll * repeatWidth;

    brs.push_back(floorDivBy(builder, loc, iv, unrollWidth));
    ius.push_back(modBy(builder, loc, floorDivBy(builder, loc, iv, repeatWidth),
                        instUnroll));
    Value withinInst = modBy(builder, loc, iv, repeatWidth);
    wrs.push_back(floorDivBy(builder, loc, withinInst, threadWidth));
    regs.push_back(modBy(builder, loc, withinInst, threadWidth));
  }

  auto operands = buildLowerInfoMapOperands(builder, loc, info, tidx, brs[0],
                                            brs[1], ius[0], ius[1], wrs[0],
                                            wrs[1], regs[0], regs[1]);
  return applyLowerInfoMap(builder, loc, info, operands, rank);
}


// 控制 fragment 网格循环的属性：marker 标记已处理，label 用于阅读 IR，
// unrollFull 请求后续 lower-weft-fragments 在预算允许时完全展开循环。
struct FragmentLoopOptions {
  StringRef marker;
  StringRef label;
  bool unrollFull = false;
};

static Value transferFragment(OpBuilder &b, Location loc, Value tile,
                              VectorType fragmentType, ArrayRef<Value> origins,
                              Value fragment = {});

static FragmentType localFragmentType(VectorType registers) {
  return FragmentType::get(registers.getContext(), registers,
                          DictionaryAttr::get(registers.getContext()));
}
static Value packFragment(OpBuilder &b, Location loc, Value value, FragmentType type) {
  if (auto unpack = value.getDefiningOp<UnpackFragOp>();
      unpack && unpack.getSource().getType() == type)
    return unpack.getSource();
  return b.create<PackFragOp>(loc, type, value);
}
static Value unpackFragment(OpBuilder &b, Location loc, Value value) {
  return b.create<UnpackFragOp>(loc,
      cast<FragmentType>(value.getType()).getRegisterType(), value);
}
static SmallVector<Value> fragmentCoordinates(OpBuilder &b, Location loc,
    ArrayRef<Value> origins, VectorType registers) {
  SmallVector<Value> indices;
  for (auto [d, origin] : llvm::enumerate(origins))
    indices.push_back(floorDivBy(b, loc, origin, registers.getDimSize(d)));
  return indices;
}
static Value elementwiseFragment(OpBuilder &b, Location loc, StringRef kind,
                                ValueRange values, VectorType output) {
  SmallVector<Value> inputs;
  for (Value value : values)
    inputs.push_back(packFragment(b, loc, value,
        localFragmentType(cast<VectorType>(value.getType()))));
  Value result = b.create<ElementwiseFragOp>(loc, localFragmentType(output),
                                           b.getStringAttr(kind), inputs);
  return unpackFragment(b, loc, result);
}

// A fragment is one instruction's per-thread register tile. Singleton and
// reduced axes are projected before constructing the fragment iteration space.
// 从完整 thread tile 的形状求单片段形状 F=W*R，不包含 U、BR 两层重复。
// 单例轴固定为 1；rank-1 且忽略第 0 轴时，使用布局的第 1 轴参数。
// 要求每轴完整长度能被片段宽度整除，后面的循环因此无需处理残缺片段。
static SmallVector<int64_t> getFragmentShape(ArrayRef<int64_t> shape,
                                             const LowerInfo &info) {
  auto widths = info.get_thread_widths() * info.get_warp_repeat();
  SmallVector<int64_t> fragment;
  for (auto [dim, size] : llvm::enumerate(shape)) {
    unsigned axis = shape.size() == 1 && info.ignoreDim == 0 ? 1 : dim;
    int64_t width = size == 1 ? 1 : widths[axis];
    assert(width > 0 && size % width == 0 && "incomplete register fragment");
    fragment.push_back(width);
  }
  return fragment;
}

// Flatten only the fragment grid (br * instUnroll + iu), never the register
// shape. The body receives a fragment origin; registers inside it are static.
// One SSA carrier may be a vector, a memref, or a scalar reduction accumulator.
// 两层遍历：外层生成 IR 中的 affine.for 遍历片段，内层在 C++ 中枚举寄存器。
// shape 是完整线程形状 T，fragment 是单片段形状 F；网格大小 G[d]=T[d]/F[d]。
// 注意网格的行优先展平只决定遍历次序，元素归属仍由 LowerInfo 的布局决定。
class FragmentTileLoopNest {
public:
  // 未显式传入 fragmentShape 时，把整个线程 tile 当作一个 fragment。
  FragmentTileLoopNest(OpBuilder &builder, Location loc, ArrayRef<int64_t> shape,
                    FragmentLoopOptions options = {},
                    ArrayRef<int64_t> fragmentShape = {})
      : builder(builder), loc(loc), shape(shape), options(options),
        fragment(fragmentShape.empty() ? shape : fragmentShape) {}

  template <typename Callback>
  // body 接收片段起点和当前累积值，返回更新后的值；空 initial 表示仅有副作用。
  // initial 非空时通过 iter_args/yield 串起各次更新，避免生成脱离 SSA 的可变值。
  Value emitFragments(Value initial, Callback body, bool colMajor = false) {
    int64_t count = 1;
    for (auto [size, width] : llvm::zip(shape, fragment)) {
      assert(width > 0 && size % width == 0);
      count *= size / width;
    }
    SmallVector<Value> init;
    if (initial)
      init.push_back(initial);
    auto loop = builder.create<affine::AffineForOp>(loc, 0, count, 1, init);
    loop->setAttr("weft.fragment_loop", builder.getUnitAttr());
    loop->setAttr("weft.fragment_shape", builder.getDenseI64ArrayAttr(fragment));
    loop->setAttr("weft.tile_shape", builder.getDenseI64ArrayAttr(shape));
    if (!options.marker.empty())
      loop->setAttr(options.marker, builder.getBoolAttr(true));
    if (options.unrollFull)
      loop->setAttr("weft.loopUnrollFull", builder.getBoolAttr(true));
    if (!options.label.empty())
      loop->setAttr("iterLabel", builder.getStringAttr(options.label));
    builder.setInsertionPointToStart(loop.getBody());
    // 将一维片段编号拆成网格坐标，再乘 F 得到线程 vector 内的 origin。
    // 例如 T=2x32、F=1x4：origin=[iv/8, (iv%8)*4]。
    SmallVector<Value> origins(shape.size());
    int64_t stride = 1;
    auto assignOrigin = [&](int dim) {
      int64_t extent = shape[dim] / fragment[dim];
      origins[dim] = extent == 1 ? createIndexConstant(builder, loc, 0)
          : composeAccessIndex(builder, loc,
              (builder.getAffineDimExpr(0).floorDiv(stride) % extent) * fragment[dim],
              loop.getInductionVar());
      stride *= extent;
    };
    if (colMajor) {
      for (int dim = 0; dim < static_cast<int>(shape.size()); ++dim)
        assignOrigin(dim);
    } else {
      for (int dim = shape.size() - 1; dim >= 0; --dim)
        assignOrigin(dim);
    }
    Value result = body(origins, initial ? loop.getRegionIterArgs()[0] : Value{});
    if (initial) {
      builder.setInsertionPointToEnd(loop.getBody());
      builder.create<affine::AffineYieldOp>(loc, result);
    }
    builder.setInsertionPointAfter(loop);
    return initial ? loop.getResult(0) : Value{};
  }

  template <typename BodyEmitter>
  // 把逐元素 emitter 适配成 fragment：indices=origin+静态寄存器偏移。
  // vector carrier：body 返回标量，先组装片段，再插回完整线程 vector；
  // 标量/memref carrier：依次传递 body 返回值（例如归约累加器）；
  // 无 carrier：body 只生成 store 等副作用，fragment 不返回值。
  Value emit(Value initial, BodyEmitter &body) {
    return emitFragments(initial, [&](ArrayRef<Value> origins, Value current) {
      auto vectorType = initial ? dyn_cast<VectorType>(initial.getType()) : VectorType{};
      Type resultType = vectorType ? Type(VectorType::get(fragment, vectorType.getElementType()))
                                   : initial ? initial.getType() : Type{};
      Value result = [&]() -> Value {
        Value packed = vectorType ? builder.create<arith::ConstantOp>(
            loc, resultType, builder.getZeroAttr(resultType)).getResult() : current;
        int64_t registers = ShapedType::getNumElements(fragment);
        for (int64_t reg = 0; reg < registers; ++reg) {
          SmallVector<Value> indices(shape.size());
          SmallVector<OpFoldResult> local(shape.size());
          int64_t remaining = reg;
          for (int dim = shape.size() - 1; dim >= 0; --dim) {
            int64_t offset = remaining % fragment[dim];
            remaining /= fragment[dim];
            local[dim] = builder.getIndexAttr(offset);
            indices[dim] = offset == 0 ? origins[dim]
                : composeAccessIndex(builder, loc, builder.getAffineDimExpr(0) + offset,
                                     origins[dim]);
          }
          Value element = body.emit(indices, vectorType ? Value{} : packed);
          packed = vectorType ? builder.create<vector::InsertOp>(loc, element, packed, local)
                              : element;
        }
        return packed;
      }();
      return vectorType ? transferFragment(builder, loc, current,
          cast<VectorType>(resultType), origins, result) : result;
    });
  }

private:
  OpBuilder &builder;
  Location loc;
  SmallVector<int64_t> shape;
  FragmentLoopOptions options;
  SmallVector<int64_t> fragment;
};

// Dynamic vector slice offsets are not supported by extract_strided_slice.
// Gather/scatter the statically sized register fragment using scalar positions.
// fragment 为空时，从 tile 的 origins 起点抽取片段；非空时将片段插回 tile。
// 局部寄存器坐标静态展开，完整 tile 坐标允许动态；这里只搬运当前线程的 SSA
// vector 元素，不进行跨线程通信，也不直接产生 shared/global 内存访问。
static Value transferFragment(OpBuilder &b, Location loc, Value tile,
                              VectorType fragmentType, ArrayRef<Value> origins,
                              Value fragment) {
  if (emitTypedFragments) {
    auto type = localFragmentType(fragmentType);
    auto indices = fragmentCoordinates(b, loc, origins, fragmentType);
    if (fragment)
      return b.create<InsertFragOp>(loc, tile.getType(),
          packFragment(b, loc, fragment, type), tile, indices);
    Value extracted = b.create<ExtractFragOp>(loc, type, tile, indices);
    return unpackFragment(b, loc, extracted);
  }
  bool insert = bool(fragment);
  if (!insert)
    fragment = b.create<arith::ConstantOp>(loc, fragmentType,
                                         b.getZeroAttr(fragmentType));
  for (int64_t reg = 0; reg < fragmentType.getNumElements(); ++reg) {
    SmallVector<OpFoldResult> local(fragmentType.getRank()), position(local.size());
    int64_t remaining = reg;
    for (int dim = fragmentType.getRank() - 1; dim >= 0; --dim) {
      int64_t offset = remaining % fragmentType.getDimSize(dim);
      remaining /= fragmentType.getDimSize(dim);
      local[dim] = b.getIndexAttr(offset);
      position[dim] = offset == 0 ? origins[dim]
          : composeAccessIndex(b, loc, b.getAffineDimExpr(0) + offset, origins[dim]);
    }
    if (insert) {
      Value scalar = b.create<vector::ExtractOp>(loc, fragment, local);
      tile = b.create<vector::InsertOp>(loc, scalar, tile, position);
    } else {
      Value scalar = b.create<vector::ExtractOp>(loc, tile, position);
      fragment = b.create<vector::InsertOp>(loc, scalar, fragment, local);
    }
  }
  return insert ? tile : fragment;
}

template <typename Callback>
// 通用逐片段计算：零初始化完整结果 -> compute(origin, fragmentType)
// -> 片段结果插回完整 vector。算术 op 在 region 内，插回 tile 在 region 外，
// 便于后续融合 pass 分析各迭代写入哪些位置。
static Value mapFragments(OpBuilder &b, Location loc, VectorType type,
                          ArrayRef<int64_t> fragment, Callback compute) {
  auto fragmentType = VectorType::get(fragment, type.getElementType());
  Value initial = b.create<arith::ConstantOp>(loc, type, b.getZeroAttr(type));
  return FragmentTileLoopNest(b, loc, type.getShape(), {"tiled", "fragment"}, fragment)
      .emitFragments(initial, [&](ArrayRef<Value> origins, Value tile) {
        Value value = [&]() {
          Value result = compute(origins, fragmentType);
          markTiled(result.getDefiningOp(), b);
          return result;
        }();
        return transferFragment(b, loc, tile, fragmentType, origins, value);
      });
}

// Legacy destination-style operations write memory at the original program
// point. Local destinations are thread memrefs; shared/global destinations keep
// physical block addresses. The explicit To(From(...)) chain is foldable later.
// 把 FromThreadTile 包装的计算结果实际写入 destination，保留原 op 的副作用。
// 输入 block 必须直接由 FromThreadTile 定义；先 To(block) 获得可读取的 vector。
// local/空间 5：目标转为线程私有 memref，直接以线程局部 iv 写入。
// shared/global：目标仍是物理 block 存储，以 LowerInfo 映射后的坐标写入。
// 若归约轴、广播轴或跨 warp 复用导致多个线程拥有同一逻辑元素，仅 leader 写。
// shared 写完后在条件分支外发出 barrier，保证所有线程都参加同步。
// 调用点位置很重要：不能把写回随意移到消费者处，否则会改变可见的内存顺序。
static void writeBackBlockTile(Value block, Value destination, LowerInfo info,
                                OpBuilder &builder, Location loc,
                                bool transposeDst = false) {
  auto bridge = block.getDefiningOp<weft::FromThreadTileOp>();
  auto threadType = cast<ShapedType>(bridge.getThreadTile().getType());
  auto vectorType = VectorType::get(threadType.getShape(), threadType.getElementType());
  Value source = toThreadTile(block, vectorType, info, builder, loc);
  auto dstType = cast<MemRefType>(destination.getType());
  bool local = dstType.getMemorySpaceAsInt() == int(weftMs::Local) ||
               dstType.getMemorySpaceAsInt() == 5;
  Value target = destination;
  if (local)
    target = toThreadTile(destination,
        MemRefType::get(threadType.getShape(), threadType.getElementType()),
        info, builder, loc);
  Value tid;
  if (!local)
    tid = builder.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);

  // Reduced/broadcast axes are replicated among lanes. Only the leader writes
  // each physical output element, avoiding overlapping shared/global stores.
  scf::IfOp leader;
  if (!local) {
    // A/B layouts may be replicated across warps that compute different C
    // fragments. Only the first instance of that layout writes shared memory.
    Value physicalWarp = floorDivBy(builder, loc, tid, info.warp_threads);
    Value warp = floorDivBy(builder, loc, physicalWarp, info.warpIdDivisor);
    Value warpCount = createIndexConstant(builder, loc, flat_size(info.get_block_layout()));
    Value isLeader = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                                   warp, warpCount);
    if (info.warpIdDivisor != 1) {
      Value replica = modBy(builder, loc, physicalWarp, info.warpIdDivisor);
      Value first = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
          replica, createIndexConstant(builder, loc, 0));
      isLeader = builder.create<arith::AndIOp>(loc, isLeader, first);
    }
    SmallVector<unsigned, 2> replicatedAxes;
    if (info.ignoreDim >= 0)
      replicatedAxes.push_back(info.ignoreDim);
    for (unsigned dim = 0; dim < dstType.getRank(); ++dim) {
      unsigned axis = dstType.getRank() == 1 && info.ignoreDim == 0 ? 1 : dim;
      if (transposeDst && dstType.getRank() == 2)
        axis = 1 - dim;
      if (dstType.getDimSize(dim) == 1 && !llvm::is_contained(replicatedAxes, axis))
        replicatedAxes.push_back(axis);
    }
    for (unsigned dim : replicatedAxes) {
      auto order = info.base_layout.warp_layout_order;
      int64_t stride = order[0] == dim ? 1 : info.get_warp_layout()[order[0]];
      Value lane = modBy(builder, loc, tid, info.warp_threads);
      Value coordinate = modBy(builder, loc, floorDivBy(builder, loc, lane, stride),
                                info.get_warp_layout()[dim]);
      auto blockOrder = info.get_block_layout_order();
      int64_t warpStride = blockOrder[0] == dim ? 1 : info.get_block_layout()[blockOrder[0]];
      Value warpCoordinate = modBy(builder, loc, floorDivBy(builder, loc, warp, warpStride),
                                    info.get_block_layout()[dim]);
      coordinate = addIndexValues(builder, loc, coordinate, warpCoordinate);
      Value zero = createIndexConstant(builder, loc, 0);
      Value axisLeader = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                                       coordinate, zero);
      isLeader = builder.create<arith::AndIOp>(loc, isLeader, axisLeader);
    }
    leader = builder.create<scf::IfOp>(loc, isLeader, false);
    builder.setInsertionPointToStart(&leader.getThenRegion().front());
  }
  auto emitStore = [&](ArrayRef<Value> ivs, Value) -> Value {
  SmallVector<OpFoldResult, 2> position(ivs.begin(), ivs.end());
  Value scalar = builder.create<vector::ExtractOp>(loc, source, position);
  SmallVector<Value, 2> indices(ivs.begin(), ivs.end());
  if (!local)
    indices = buildMappedAccessIndices(builder, loc, info, tid, ivs, dstType.getRank());
  if (transposeDst && indices.size() == 2)
    std::swap(indices[0], indices[1]);
  for (unsigned dim = 0; dim < dstType.getRank(); ++dim)
    if (dstType.getDimSize(dim) == 1)
      indices[dim] = createIndexConstant(builder, loc, 0);
  auto store = builder.create<affine::AffineStoreOp>(loc, scalar, target, indices);
  markTiled(store, builder);
  return {};
  };
  struct StoreBody {
    decltype(emitStore) &fn;
    Value emit(ArrayRef<Value> ivs, Value current) { return fn(ivs, current); }
  } body{emitStore};
  auto fragmentShape = getFragmentShape(threadType.getShape(), info);
  FragmentTileLoopNest stores(builder, loc, threadType.getShape(), {"tiled", "store"},
                             fragmentShape);
  if (emitTypedFragments && !transposeDst) {
    auto registers = VectorType::get(fragmentShape, threadType.getElementType());
    stores.emitFragments({}, [&](ArrayRef<Value> origins, Value) -> Value {
      [&]() -> Value {
        auto indices = fragmentCoordinates(builder, loc, origins, registers);
        Value value = builder.create<ExtractFragOp>(loc, localFragmentType(registers), source, indices);
        auto store = builder.create<StoreFragOp>(loc, value, target, indices, TypeAttr::get(vectorType));
        if (!local) setTileLayout(store, info, builder);
        return {};
      }();
      return {};
    });
  } else {
    stores.emit({}, body);
  }
  if (leader)
    builder.setInsertionPointAfter(leader);
  if (dstType.getMemorySpaceAsInt() == int(weftMs::Shared)) {
    auto barrier = builder.create<gpu::BarrierOp>(loc);
    markTiled(barrier, builder);
  }
}

// 局部广播的单元素 emitter：源的单例轴固定取 0，其他轴使用当前 tile 下标。
// 返回一个标量，由 FragmentTileLoopNest::emit 组装片段；不执行跨 lane 通信。
struct BroadcastTileElement {
  OpBuilder &rewriter;
  Location loc;
  VectorType sourceTy;
  Value sourceVector;
  // 为目标 tile 的一个位置取源标量；currentTile 在 vector 模式下不使用。
  Value emit(ArrayRef<Value> tileIvs, Value currentTile) {
    SmallVector<Value, 2> sourceIndices;
    sourceIndices.reserve(tileIvs.size());
    for (auto [idx, iv] : llvm::enumerate(tileIvs)) {
      sourceIndices.push_back(sourceTy.getDimSize(idx) == 1
                                  ? createIndexConstant(rewriter, loc, 0)
                                  : iv);
    }
    SmallVector<int64_t, 2> staticSourcePosition(sourceIndices.size(),
                                                 ShapedType::kDynamic);
    auto scalar = rewriter.create<vector::ExtractOp>(
        loc, sourceTy.getElementType(), sourceVector, sourceIndices,
        rewriter.getDenseI64ArrayAttr(staticSourcePosition));

    return scalar.getResult();
  }
};

// 将线程内 sourceVector 广播到 tileTy；要求元素类型、rank 相同，
// 每个不匹配的源维度必须为 1。相同类型直接复用，否则用逐元素循环构造结果。
// 正确的跨线程元素归属应由调用前的 ToThreadTile 布局保证。
static FailureOr<Value> broadcastLocalVectorToTile(Value sourceVector,
                                                   VectorType tileTy,
                                                   OpBuilder &rewriter,
                                                   Location loc,
                                                   const LowerInfo &info) {
  auto sourceTy = mlir::dyn_cast<VectorType>(sourceVector.getType());
  if (!sourceTy || sourceTy == tileTy) {
    return sourceVector;
  }
  if (sourceTy.getElementType() != tileTy.getElementType() ||
      sourceTy.getRank() != tileTy.getRank()) {
    return failure();
  }

  bool needsBroadcast = false;
  for (int64_t dim = 0; dim < sourceTy.getRank(); ++dim) {
    int64_t sourceSize = sourceTy.getDimSize(dim);
    int64_t tileSize = tileTy.getDimSize(dim);
    if (sourceSize == tileSize) {
      continue;
    }
    if (sourceSize != 1) {
      return failure();
    }
    needsBroadcast = true;
  }
  if (!needsBroadcast) {
    return sourceVector;
  }

  if (emitTypedFragments) {
    auto fragmentShape = getFragmentShape(tileTy.getShape(), info);
    return mapFragments(rewriter, loc, tileTy, fragmentShape,
        [&](ArrayRef<Value> origins, VectorType output) -> Value {
          SmallVector<int64_t> shape(fragmentShape);
          SmallVector<Value> positions(origins);
          for (unsigned d = 0; d < shape.size(); ++d)
            if (sourceTy.getDimSize(d) == 1) {
              shape[d] = 1;
              positions[d] = createIndexConstant(rewriter, loc, 0);
            }
          auto inputType = VectorType::get(shape, sourceTy.getElementType());
          Value input = transferFragment(rewriter, loc, sourceVector, inputType, positions);
          Value result = rewriter.create<BroadcastFragOp>(loc, localFragmentType(output),
              packFragment(rewriter, loc, input, localFragmentType(inputType)));
          return unpackFragment(rewriter, loc, result);
        });
  }

  Value result =
      rewriter
          .create<arith::ConstantOp>(
              loc, tileTy, mlir::cast<TypedAttr>(rewriter.getZeroAttr(tileTy)))
          .getResult();

  BroadcastTileElement element{rewriter, loc, sourceTy, sourceVector};
  return FragmentTileLoopNest(rewriter, loc, tileTy.getShape(), {},
                            getFragmentShape(tileTy.getShape(), info))
      .emit(result, element);
}


// 后序扫描并反复删除 MLIR 判定为 trivially dead 的操作，直到不再变化。
// 避免把未使用但仍有写内存副作用的操作当作普通死 SSA 计算删除。
static void eraseTriviallyDeadOps(Operation *root) {
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<Operation *> deadOps;
    root->walk<WalkOrder::PostOrder>([&](Operation *op) {
      if (op != root && !op->hasTrait<OpTrait::IsTerminator>() &&
          isOpTriviallyDead(op)) {
        deadOps.push_back(op);
      }
    });
    for (Operation *op : deadOps) {
      op->erase();
      changed = true;
    }
  }
}


// 反复展开只有一次迭代的 affine.for，让循环体直接进入父 block。
// 这是单次迭代简化，与 weft.loopUnrollFull 请求的多次循环完全展开不同。
static void promoteSingleIterationAffineFors(Operation *root) {
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<affine::AffineForOp, 16> loops;
    root->walk<WalkOrder::PostOrder>(
        [&](affine::AffineForOp forOp) { loops.push_back(forOp); });
    for (affine::AffineForOp forOp : loops) {
      if (!forOp->hasAttr("weft.fragment_loop") &&
          succeeded(affine::promoteIfSingleIteration(forOp))) {
        changed = true;
      }
    }
  }
}

// 把 fill 使用的标量常量属性转换为目标元素类型。
// 支持浮点属性到浮点、整数属性到整数/index；不支持时返回空属性。
static Attribute convertScalarAttrForElementType(TypedAttr valueAttr,
                                                 Type elementType,
                                                 Builder &builder) {
  if (valueAttr.getType() == elementType) {
    return valueAttr;
  }
  if (auto floatAttr = dyn_cast<FloatAttr>(valueAttr)) {
    if (mlir::isa<FloatType>(elementType)) {
      return builder.getFloatAttr(elementType, floatAttr.getValueAsDouble());
    }
  }
  if (auto integerAttr = dyn_cast<IntegerAttr>(valueAttr)) {
    if (mlir::isa<IntegerType, IndexType>(elementType)) {
      return builder.getIntegerAttr(elementType, integerAttr.getValue());
    }
  }
  return {};
}


// 保持 vector 形状，只转换浮点元素位宽；同类型直接返回。
// 位宽增大生成 arith.extf，其他不同浮点类型走 arith.truncf；非浮点转换失败。
// 它不是通用数值转换器，后面的 finalizeNumericCast 有独立且更细的类型检查。
static FailureOr<Value>
castFloatVectorElementType(Value vector, Type dstElementType,
                           ConversionPatternRewriter &rewriter, Location loc,
                           const LowerInfo *info = nullptr) {
  auto srcVecTy = mlir::dyn_cast<VectorType>(vector.getType());
  if (!srcVecTy) {
    return failure();
  }
  Type srcElementType = srcVecTy.getElementType();
  if (srcElementType == dstElementType) {
    return vector;
  }
  auto srcFloatTy = mlir::dyn_cast<FloatType>(srcElementType);
  auto dstFloatTy = mlir::dyn_cast<FloatType>(dstElementType);
  if (!srcFloatTy || !dstFloatTy) {
    return failure();
  }

  auto dstVecTy = VectorType::get(srcVecTy.getShape(), dstElementType);
  SmallVector<int64_t> fragment = info ? getFragmentShape(srcVecTy.getShape(), *info)
                                      : SmallVector<int64_t>(srcVecTy.getShape());
  return mapFragments(rewriter, loc, dstVecTy, fragment,
      [&](ArrayRef<Value> origins, VectorType dst) -> Value {
        auto src = VectorType::get(fragment, srcElementType);
        Value value = transferFragment(rewriter, loc, vector, src, origins);
        if (emitTypedFragments)
          return elementwiseFragment(rewriter, loc, "cast", ValueRange{value}, dst);
        if (srcFloatTy.getWidth() < dstFloatTy.getWidth())
          return rewriter.create<arith::ExtFOp>(loc, dst, value);
        return rewriter.create<arith::TruncFOp>(loc, dst, value);
      });
}


// 为逐元素计算准备完整线程操作数：标量直接广播，矩阵按结果布局取数，
// 再转换元素类型并广播单例轴。相同 vector 形状不代表相同的 block 元素归属。
static FailureOr<Value> materializeElementwiseOperand(
    Value original, Value adapted, const LowerInfo &resultInfo, VectorType resultType,
    ConversionPatternRewriter &rewriter, Location loc) {
  if (isa<FloatType>(original.getType())) {
    if (original.getType() != resultType.getElementType())
      return failure();
    if (emitTypedFragments)
      return mapFragments(rewriter, loc, resultType,
          getFragmentShape(resultType.getShape(), resultInfo),
          [&](ArrayRef<Value>, VectorType fragment) -> Value {
            return unpackFragment(rewriter, loc,
                rewriter.create<BroadcastFragOp>(loc, localFragmentType(fragment), adapted));
          });
    return rewriter.create<vector::BroadcastOp>(loc, resultType, adapted).getResult();
  }
  // Each operand must supply the logical coordinates owned by the result.
  // Equal packed vector shapes do not guarantee equal row ownership: e.g.
  // block_repeat=[2,1] and warp_inst_unroll=[2,1] can both yield two rows
  // per thread while exchanging rows between warps. Project the result layout
  // onto singleton operand axes before broadcasting locally. The bridge keeps
  // the producer's layout separate and materializes a conversion when needed.
  LowerInfo info = resultInfo;
  info.buffer = original;
  auto shape = dyn_cast<ShapedType>(original.getType());
  if (!shape || !shape.hasStaticShape())
    return failure();
  if (shape.getRank() == 2) {
    info.ignoreDim = -1;
    for (unsigned dim = 0; dim < 2; ++dim) {
      if (shape.getDimSize(dim) == 1) {
        info.ignoreDim = dim;
        info.thread_own_data_size[dim] = 1;
      }
    }
  }
  auto type = getFullThreadTileType(original, info);
  if (failed(type))
    return failure();
  Value tile = toThreadTile(adapted, *type, info, rewriter, loc);
  auto casted = castFloatVectorElementType(tile, resultType.getElementType(),
                                          rewriter, loc, &resultInfo);
  if (failed(casted))
    return failure();
  return broadcastLocalVectorToTile(*casted, resultType, rewriter, loc, resultInfo);
}

// Lower block control results with explicit layout bridges on BOTH arms.
// A vector at block level still denotes all logical rows, not lane registers.
class BlockTileIfTiling : public OpConversionPattern<scf::IfOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(scf::IfOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &b) const override {
    if (!hasBlockTileControlResults(op) || isTiled(op)) return failure();
    if (op->hasAttr("weft.mask_add_bypass") &&
        getControlUniformity(op.getCondition()) != ControlUniformity::Workgroup)
      return b.notifyMatchFailure(op, "block mask bypass requires workgroup-uniform control");
    SmallVector<LowerInfo, 0> layouts;
    SmallVector<Type> types;
    for (Value result : op.getResults()) {
      auto info = findLowerInfoForValue(result, op);
      if (!info) return b.notifyMatchFailure(op, "missing conditional result layout");
      auto type = getFullThreadTileType(result, *info);
      if (failed(type)) return failure();
      layouts.push_back(*info); types.push_back(*type);
    }
    auto next = b.create<scf::IfOp>(op.getLoc(), types, adaptor.getCondition(), true);
    next->setAttrs(op->getAttrs());
    markTiled(next, b);
    for (auto pair : {std::make_pair(&op.getThenRegion(), &next.getThenRegion()),
                      std::make_pair(&op.getElseRegion(), &next.getElseRegion())}) {
      b.inlineRegionBefore(*pair.first, *pair.second, pair.second->begin());
      // Discard the builder's empty region block.
      b.eraseBlock(&pair.second->back());
      auto yield = cast<scf::YieldOp>(pair.second->front().getTerminator());
      b.setInsertionPoint(yield);
      SmallVector<Value> values;
      for (auto [i, value] : llvm::enumerate(yield.getOperands()))
        values.push_back(toThreadTile(value, types[i], layouts[i], b, op.getLoc()));
      b.replaceOpWithNewOp<scf::YieldOp>(yield, values);
    }
    b.setInsertionPointAfter(next);
    SmallVector<Value> results;
    for (auto [i, result] : llvm::enumerate(next.getResults()))
      results.push_back(fromThreadTile(result, op.getResult(i).getType(), layouts[i], b, op.getLoc()));
    b.replaceOp(op, results);
    return success();
  }
};

class SoftmaxRebaseRequiredTiling : public OpConversionPattern<SoftmaxRebaseRequiredOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(SoftmaxRebaseRequiredOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &b) const override {
    auto info = findLowerInfoForValue(op.getPeak(), op);
    if (!info || (info->warp_threads != 32 && info->warp_threads != 64) ||
        info->get_block_layout()[1] != 1)
      return b.notifyMatchFailure(op, "lazy rebasing requires wave32/wave64 with wave-owned complete rows");
    auto type = getFullThreadTileType(op.getPeak(), *info);
    if (failed(type)) return failure();
    Value tile = toThreadTile(adaptor.getPeak(), *type, *info, b, op.getLoc());
    Value mass, initialize;
    Value zero = b.create<arith::ConstantOp>(op.getLoc(), b.getF32FloatAttr(0));
    Value negInf = b.create<arith::ConstantOp>(op.getLoc(), b.getF32FloatAttr(-INFINITY));
    if (op.getMass()) {
      auto input = materializeElementwiseOperand(op.getMass(), adaptor.getMass(),
          *info, *type, b, op.getLoc());
      if (failed(input)) return failure();
      mass = *input;
    }
    Value peak;
    for (int64_t r = 0; r < type->getDimSize(0); ++r) {
      Value scalar = b.create<vector::ExtractOp>(op.getLoc(), tile, ArrayRef<int64_t>{r, 0});
      peak = peak ? b.create<arith::MaxNumFOp>(op.getLoc(), peak, scalar) : scalar;
      if (mass) {
        Value sum = b.create<vector::ExtractOp>(op.getLoc(), mass, ArrayRef<int64_t>{r, 0});
        Value sentinel = op->hasAttr("weft.empty_row_peak") ? negInf : zero;
        Value empty = b.create<arith::CmpFOp>(op.getLoc(), arith::CmpFPredicate::OEQ, sum, sentinel);
        Value visible = b.create<arith::CmpFOp>(op.getLoc(), arith::CmpFPredicate::OGT, scalar, negInf);
        Value fresh = b.create<arith::AndIOp>(op.getLoc(), empty, visible);
        initialize = initialize ? b.create<arith::OrIOp>(op.getLoc(), initialize, fresh) : fresh;
      }
    }
    Value threshold = b.create<arith::ConstantOp>(op.getLoc(), op.getThresholdAttr());
    Value over = b.create<arith::CmpFOp>(op.getLoc(), arith::CmpFPredicate::OGT, peak, threshold);
    if (initialize) over = b.create<arith::OrIOp>(op.getLoc(), over, initialize);
    Value any = b.create<WaveAnyOp>(op.getLoc(), b.getI1Type(), over, info->warp_threads);
    b.replaceOpWithNewOp<arith::OrIOp>(op, adaptor.getFirst(), any);
    return success();
  }
};

// The mass is zero until a row sees its first key. Do not turn an all-masked
// peak into an infinite base, and normalize a late first tile even if negative.
static Value softmaxRebaseDelta(OpBuilder &b, Location loc, Value peak, Value mass,
                               bool seenPeak = false) {
  auto type = cast<VectorType>(peak.getType());
  Value zero = b.create<arith::ConstantOp>(loc, type, b.getZeroAttr(type));
  Value negInf = b.create<arith::ConstantOp>(loc,
      DenseElementsAttr::get(type, b.getFloatAttr(type.getElementType(), -INFINITY)));
  Value masked = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, peak, negInf);
  Value initial = b.create<arith::SelectOp>(loc, masked, zero, peak);
  Value positive = b.create<arith::MaxNumFOp>(loc, peak, zero);
  Value empty = b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, mass,
                                      seenPeak ? negInf : zero);
  return b.create<arith::SelectOp>(loc, empty, initial, positive);
}

// add/sub/mul/div 共用的重写模板：查询结果 LowerInfo -> 推导线程形状 ->
// 物化两端线程操作数 -> 逐 fragment 创建 arith 向量计算 ->
// 将片段插回完整线程 vector -> FromThreadTile 恢复原结果类型。
// matchAndRewrite 成功后替换原 op；缺布局或不兼容的广播/类型则匹配失败。
template <typename FromOp, typename ToOp>
class WeftBinaryOpTiling : public OpConversionPattern<FromOp> {
public:
  using OpConversionPattern<FromOp>::OpConversionPattern;
  LogicalResult matchAndRewrite(FromOp op, typename FromOp::Adaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (isTiled(op))
      return failure();
    auto resultInfo = findLowerInfoForValue(op.getResult(), op);
    if (!resultInfo)
      return rewriter.notifyMatchFailure(op, "missing result layout");
    auto resultType = getFullThreadTileType(op.getResult(), *resultInfo);
    if (failed(resultType))
      return rewriter.notifyMatchFailure(op, "invalid result thread tile");
    auto lhs = materializeElementwiseOperand(op.getLhs(), adaptor.getLhs(),
        *resultInfo, *resultType, rewriter, op.getLoc());
    auto rhs = materializeElementwiseOperand(op.getRhs(), adaptor.getRhs(),
        *resultInfo, *resultType, rewriter, op.getLoc());
    if (failed(lhs) || failed(rhs))
      return rewriter.notifyMatchFailure(op, "incompatible operand thread tiles");
    auto fragment = getFragmentShape(resultType->getShape(), *resultInfo);
    Value result = mapFragments(rewriter, op.getLoc(), *resultType, fragment,
        [&](ArrayRef<Value> origins, VectorType type) -> Value {
          Value a = transferFragment(rewriter, op.getLoc(), *lhs, type, origins);
          Value b = transferFragment(rewriter, op.getLoc(), *rhs, type, origins);
          if (emitTypedFragments) {
            StringRef name = FromOp::getOperationName();
            StringRef kind = name.split('.').second;
            if (kind == "max" && op->hasAttr("weft.nan_propagate")) kind = "maximum";
            if (kind == "softmax_rebase_delta" && op->hasAttr("weft.empty_row_peak"))
              kind = "softmax_rebase_delta_seen";
            return elementwiseFragment(rewriter, op.getLoc(), kind,
                                       ValueRange{a, b}, type);
          }
          if (isa<weft::MaxOp>(op) && op->hasAttr("weft.nan_propagate"))
            return rewriter.create<arith::MaximumFOp>(op.getLoc(), a, b);
          if (isa<SoftmaxRebaseDeltaOp>(op))
            return softmaxRebaseDelta(rewriter, op.getLoc(), a, b,
                                     op->hasAttr("weft.empty_row_peak"));
          auto newop = rewriter.create<ToOp>(op.getLoc(), a, b);
          newop->setAttr("origin",rewriter.getStringAttr(op->getName().getStringRef()));
          return newop;
        });
    Value block = fromThreadTile(result, op.getResult().getType(),
                                 *resultInfo, rewriter, op.getLoc());
    rewriter.replaceOp(op, block);
    return success();
  }
};

// Unary math preserves the element ownership of the result tile.
template <typename Op, typename MathOp>
class UnaryMathTiling : public OpConversionPattern<Op> {
public:
  using OpConversionPattern<Op>::OpConversionPattern;
  LogicalResult matchAndRewrite(Op op, typename Op::Adaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (isTiled(op))
      return failure();
    auto info = findLowerInfoForValue(op.getResult(), op);
    // Lazy rebase is wave-local. A separately inferred layout for the row
    // scale can move rows across warps, even when both tile shapes match.
    // Keep the producer's ownership for both the exp2 and its output bridge.
    if (auto branch = op->template getParentOfType<scf::IfOp>();
        branch && branch->hasAttr("weft.lazy_rebase")) {
      if (auto producer = adaptor.getOperand().template getDefiningOp<FromThreadTileOp>())
        if (auto layout = readTileLayout(adaptor.getOperand(), producer->getAttrDictionary()))
          info = *layout;
    }
    if (!info)
      return rewriter.notifyMatchFailure(op, "missing unary math layout");
    auto type = getFullThreadTileType(op.getResult(), *info);
    if (failed(type))
      return failure();
    // Exp2 preserves element ownership. Materialize the operand in the result
    // layout before computing: equal thread-vector shapes can still describe
    // different rows (block_repeat versus warp_inst_unroll). Computing in the
    // input layout and labelling with *info silently permutes online-softmax
    // alpha when the two layouts differ.
    auto input = materializeElementwiseOperand(op.getOperand(), adaptor.getOperand(),
        *info, *type, rewriter, op.getLoc());
    if (failed(input))
      return failure();
    Value result = mapFragments(rewriter, op.getLoc(), *type,
        getFragmentShape(type->getShape(), *info),
        [&](ArrayRef<Value> origins, VectorType fragmentType) -> Value {
          Value fragment = transferFragment(rewriter, op.getLoc(), *input, fragmentType, origins);
          if (emitTypedFragments)
            return elementwiseFragment(rewriter, op.getLoc(), op->getName().stripDialect(), fragment, fragmentType);
          return rewriter.create<MathOp>(op.getLoc(), fragment);
        });
    rewriter.replaceOp(op, fromThreadTile(result, op.getResult().getType(),
                                          *info, rewriter, op.getLoc()));
    return success();
  }
};

// Numeric conversion supports scalars and vectors. Equal-width floating point
// formats are not bitcasts; reject formats requiring a separate conversion.
static FailureOr<Value> finalizeNumericCast(OpBuilder &b, Location loc,
                                           Value value, Type resultType) {
  if (value.getType() == resultType)
    return value;
  Type src = getElementTypeOrSelf(value.getType());
  Type dst = getElementTypeOrSelf(resultType);
  if (auto sf = dyn_cast<FloatType>(src)) {
    if (auto df = dyn_cast<FloatType>(dst)) {
      if (sf.getWidth() < df.getWidth())
        return b.create<arith::ExtFOp>(loc, resultType, value).getResult();
      if (sf.getWidth() > df.getWidth())
        return b.create<arith::TruncFOp>(loc, resultType, value).getResult();
    }
    if (auto di = dyn_cast<IntegerType>(dst); di && di.isSignless())
      return b.create<arith::FPToSIOp>(loc, resultType, value).getResult();
  }
  if (auto si = dyn_cast<IntegerType>(src); si && si.isSignless()) {
    if (isa<FloatType>(dst))
      return b.create<arith::SIToFPOp>(loc, resultType, value).getResult();
    if (auto di = dyn_cast<IntegerType>(dst); di && di.isSignless()) {
      if (si.getWidth() < di.getWidth())
        return b.create<arith::ExtSIOp>(loc, resultType, value).getResult();
      return b.create<arith::TruncIOp>(loc, resultType, value).getResult();
    }
  }
  if ((isa<IndexType>(src) && isa<IntegerType>(dst)) ||
      (isa<IntegerType>(src) && isa<IndexType>(dst)))
    return b.create<arith::IndexCastOp>(loc, resultType, value).getResult();
  return failure();
}

// Casts share the same fragment boundary as arithmetic, including integer
// conversions. Scalar casts have no fragment iteration space.
class CastOpTiling : public OpConversionPattern<weft::CastOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(weft::CastOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (isTiled(op))
      return failure();
    auto result = dyn_cast<ShapedType>(op.getResult().getType());
    if (!result) {
      auto value = finalizeNumericCast(rewriter, op.getLoc(), adaptor.getOperand(),
                                       op.getResult().getType());
      if (failed(value))
        return failure();
      rewriter.replaceOp(op, *value);
      return success();
    }
    auto source = dyn_cast<ShapedType>(op.getOperand().getType());
    if (!source || !source.hasStaticShape() || !result.hasStaticShape() ||
        (isa<VectorType>(source) && cast<VectorType>(source).isScalable()) ||
        (isa<VectorType>(result) && cast<VectorType>(result).isScalable()) ||
        source.getShape() != result.getShape())
      return rewriter.notifyMatchFailure(op, "cast requires matching static shapes");
    auto info = findLowerInfoForValue(op.getResult(), op);
    if (!info)
      info = findLowerInfoForValue(op.getOperand(), op);
    if (!info && (isa<MemRefType>(source) || isa<MemRefType>(result)))
      return rewriter.notifyMatchFailure(op, "missing cast layout");
    auto type = info ? getFullThreadTileType(op.getResult(), *info)
                     : FailureOr<VectorType>(cast<VectorType>(result));
    if (failed(type))
      return failure();
    auto srcType = VectorType::get(type->getShape(), source.getElementType());
    Value input = info ? toThreadTile(adaptor.getOperand(), srcType, *info, rewriter, op.getLoc())
                       : adaptor.getOperand();
    SmallVector<int64_t> shape = info ? getFragmentShape(type->getShape(), *info)
                                      : SmallVector<int64_t>(type->getShape());
    bool supported = true;
    Value value = mapFragments(rewriter, op.getLoc(), *type, shape,
        [&](ArrayRef<Value> origins, VectorType dst) -> Value {
          Value fragment = transferFragment(rewriter, op.getLoc(), input,
              VectorType::get(shape, source.getElementType()), origins);
          if (emitTypedFragments && isa<FloatType>(source.getElementType()) &&
              isa<FloatType>(dst.getElementType()))
            return elementwiseFragment(rewriter, op.getLoc(), "cast", fragment, dst);
          auto converted = finalizeNumericCast(rewriter, op.getLoc(), fragment, dst);
          if (failed(converted)) {
            supported = false;
            // ConversionPatternRewriter rolls back this speculative IR.
            return rewriter.create<arith::ConstantOp>(op.getLoc(), dst, rewriter.getZeroAttr(dst));
          }
          return *converted;
        });
    if (!supported)
      return rewriter.notifyMatchFailure(op, "unsupported fragment numeric conversion");
    if (info)
      value = fromThreadTile(value, result, *info, rewriter, op.getLoc());
    rewriter.replaceOp(op, value);
    return success();
  }
};

class ZeroOpTiling : public OpConversionPattern<weft::ZeroOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(weft::ZeroOp op, OpAdaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (isTiled(op))
      return failure();
    auto info = findLowerInfoForValue(op.getResult(), op);
    if (!info)
      return rewriter.notifyMatchFailure(op, "missing zero layout");
    auto type = getFullThreadTileType(op.getResult(), *info);
    if (failed(type))
      return failure();
    Value zero = rewriter.create<arith::ConstantOp>(
        op.getLoc(), *type, rewriter.getZeroAttr(*type));
    rewriter.replaceOp(op, fromThreadTile(zero, op.getResult().getType(),
                                          *info, rewriter, op.getLoc()));
    return success();
  }
};

// fill 有写目标内存的语义：先生成线程 memref，循环写入目标常量，
// 再用 writeBackBlockTile 保留物理写回；有结果时返回 block 表示，否则删除原 op。
// 与 ZeroOpTiling 不同，不能只用零/常量 vector 替换而丢失写内存副作用。
class FillOpTiling : public OpConversionPattern<weft::FillOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(weft::FillOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (isTiled(op))
      return failure();
    auto info = findLowerInfoForValue(op.getMemref(), op);
    if (!info && op.hasValueResult())
      info = findLowerInfoForValue(op.getValueResult(), op);
    if (!info)
      return rewriter.notifyMatchFailure(op, "missing fill layout");
    auto type = getFullThreadTileType(op.getMemref(), *info);
    auto attr = dyn_cast<TypedAttr>(op.getValueAttr());
    if (failed(type) || !attr)
      return failure();
    auto element = convertScalarAttrForElementType(attr, type->getElementType(), rewriter);
    if (!element)
      return failure();
    auto loc = op.getLoc();
    if (emitTypedFragments) {
      Value scalar = rewriter.create<arith::ConstantOp>(loc, type->getElementType(), cast<TypedAttr>(element));
      Value tile = mapFragments(rewriter, loc, *type, getFragmentShape(type->getShape(), *info),
          [&](ArrayRef<Value>, VectorType fragment) -> Value {
            return unpackFragment(rewriter, loc,
                rewriter.create<BroadcastFragOp>(loc, localFragmentType(fragment), scalar));
          });
      Value block = fromThreadTile(tile, op.getMemref().getType(), *info, rewriter, loc);
      writeBackBlockTile(block, adaptor.getMemref(), *info, rewriter, loc);
      if (op.hasValueResult()) rewriter.replaceOp(op, block);
      else rewriter.eraseOp(op);
      return success();
    }
    auto memType = MemRefType::get(type->getShape(), type->getElementType());
    Value tile = toThreadTile(adaptor.getMemref(), memType, *info, rewriter, loc);
    Value value = rewriter.create<arith::ConstantOp>(loc, type->getElementType(),
                                                     cast<TypedAttr>(element));
    struct FillElement {
      OpBuilder &builder;
      Location loc;
      Value value, tile;
      Value emit(ArrayRef<Value> ivs, Value) {
        auto store = builder.create<affine::AffineStoreOp>(loc, value, tile, ivs);
        markTiled(store, builder);
        return {};
      }
    } elementBody{rewriter, loc, value, tile};
    FragmentTileLoopNest(rewriter, loc, type->getShape(), {"tiled", "fill"},
                      getFragmentShape(type->getShape(), *info)).emit({}, elementBody);
    Value block = fromThreadTile(tile, op.getMemref().getType(), *info, rewriter, loc);
    writeBackBlockTile(block, adaptor.getMemref(), *info, rewriter, loc);
    if (op.hasValueResult())
      rewriter.replaceOp(op, block);
    else
      rewriter.eraseOp(op);
    return success();
  }
};

// shared/global 分配保留原来的 block 大小和内存空间。
// 其他分配根据 LowerInfo 缩小为线程 tile 大小的 memref.alloca，
// 再用 FromThreadTile 保持用户看到的 block 类型。
class AllocBufferOpTiling : public OpConversionPattern<weft::AllocBufferOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(weft::AllocBufferOp op, OpAdaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (isTiled(op))
      return failure();
    auto type = cast<MemRefType>(op.getResult().getType());
    // Shared/global allocations remain physical block storage. Only register
    // allocations change representation, and their users still see block types.
    if (type.getMemorySpaceAsInt() == int(weftMs::Shared) ||
        type.getMemorySpaceAsInt() == int(weftMs::Global)) {
      auto alloc = rewriter.create<memref::AllocOp>(op.getLoc(), type, op.getAlignmentAttr());
      if (auto pack = op->getAttr("weft.shared_pack"))
        alloc->setAttr("weft.shared_pack", pack);
      if (auto axis = op->getAttr("weft.shared_pack_axis"))
        alloc->setAttr("weft.shared_pack_axis", axis);
      if (auto stride = op->getAttr("weft.shared_pair_stride"))
        alloc->setAttr("weft.shared_pair_stride", stride);
      for (StringRef name : {"weft.shared_store_stride", "weft.shared_store_pair",
                             "weft.shared_packet_rows", "weft.shared_swizzle_src",
                             "weft.shared_swizzle_dst", "weft.shared_swizzles",
                             "weft.shared_plan"})
        if (auto attr = op->getAttr(name)) alloc->setAttr(name, attr);
      markTiled(alloc, rewriter);
      rewriter.replaceOp(op, alloc.getResult());
      return success();
    }
    auto info = findLowerInfoForValue(op.getResult(), op);
    if (!info)
      return rewriter.notifyMatchFailure(op, "missing local allocation layout");
    auto tileType = getFullThreadTileType(op.getResult(), *info);
    if (failed(tileType))
      return failure();
    auto alloc = rewriter.create<memref::AllocaOp>(op.getLoc(),
        MemRefType::get(tileType->getShape(), type.getElementType()), op.getAlignmentAttr());
    markTiled(alloc, rewriter);
    rewriter.replaceOp(op, fromThreadTile(alloc, type, *info, rewriter, op.getLoc()));
    return success();
  }
};

// mask 的逐元素 emitter：线程下标先映射为 block 坐标，再叠加 starts。
// 用这些逻辑坐标替换原 region 参数，克隆标量表达式，将 mask_yield 的值
// 插入当前线程 vector。否则使用局部 iv 会让不同线程误算同一组 mask 坐标。
struct MaskTileElement {
  OpBuilder &rewriter;
  Location loc;
  LowerInfo *resultInfo;
  Value tidx;
  MemRefType resultTy;
  ValueRange starts;
  Block *body;
  weft::MaskYieldOp yieldOp;
  Value addend;
  bool maskOnLhs = false;
  Value clear;
  StringRef causalMask = "off";
  unsigned compactCount = 0, selectCount = 0;
  Value sameTile, futureTile, wrappingTile;
  int64_t relativeExtent = 0;
  unsigned relativeCount = 0;
  Value lastValidKey;
  scf::IfOp inlineIf;
  // 计算 mask 中一个线程拥有的元素；IRMapping 仅用于本次 region 克隆。
  Value emit(ArrayRef<Value> tileIvs, Value initVector) {
    Value scalar = clear;
    if (!scalar) {
      auto accessIndices = buildMappedAccessIndices(
          rewriter, loc, *resultInfo, tidx, tileIvs, resultTy.getRank());
      SmallVector<Value, 2> regionArgs;
      regionArgs.reserve(accessIndices.size());
      for (auto [start, accessIndex] :
           llvm::zip(starts, accessIndices)) {
        regionArgs.push_back(addIndexValues(rewriter, loc, start, accessIndex));
      }

      Value compactPredicate;
      auto triangle = causalMask != "off" ? causal_mask::match(body, /*allowPadding=*/true) : std::nullopt;
      if (triangle && triangle->runtimeOffset && relativeExtent) {
        auto col = causal_mask::indexRange(accessIndices[1]);
        if (col && col->lo >= 0 && col->hi < relativeExtent) {
          // Aligned power-of-two key tiles cannot cross the signed index
          // boundary. Clamp each row's inclusive boundary to [-1, BN-1],
          // then compare local i32 keys. Wide arithmetic is shared per row,
          // with the original modular row+offset addition preserved.
          Value end = rewriter.create<arith::AddIOp>(loc, regionArgs[0], triangle->runtimeOffset);
          Value last = rewriter.create<arith::AddIOp>(loc, starts[1],
              rewriter.create<arith::ConstantIndexOp>(loc, relativeExtent - 1));
          Value before = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, end, starts[1]);
          Value after = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, end, last);
          Value delta = rewriter.create<arith::SubIOp>(loc, end, starts[1]);
          Value boundary = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), delta);
          Value upper = rewriter.create<arith::ConstantIntOp>(loc, relativeExtent - 1, 32);
          Value lower = rewriter.create<arith::ConstantIntOp>(loc, -1, 32);
          boundary = rewriter.create<arith::SelectOp>(loc, after, upper, boundary);
          boundary = rewriter.create<arith::SelectOp>(loc, before, lower, boundary);
          // Both conditions mask an upper suffix of this tile. Combine the
          // cutoffs once per row, including rows outside the output mask.
          if (lastValidKey)
            boundary = rewriter.create<arith::MinSIOp>(loc, boundary, lastValidKey);
          Value c = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), accessIndices[1]);
          auto local = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sgt, c, boundary);
          local->setAttr("weft.causal_mask_relative", rewriter.getUnitAttr());
          compactPredicate = local;
          ++relativeCount;
        }
      }
      if (triangle && triangle->diagonal == 1 && relativeExtent) {
        auto row = causal_mask::indexRange(accessIndices[0]);
        auto col = causal_mask::indexRange(accessIndices[1]);
        if (row && col && row->lo >= 0 && col->lo >= 0 &&
            row->hi < relativeExtent && col->hi < relativeExtent) {
          // Aligned origins occupy disjoint unsigned intervals. Compare the
          // tile origins once, and compare only local coordinates per score.
          // Preserve (qi + 1) wrapping to zero at the unsigned index maximum.
          Value r = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), accessIndices[0]);
          Value c = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), accessIndices[1]);
          auto local = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, r, c);
          local->setAttr("weft.causal_mask_relative", rewriter.getUnitAttr());
          Value last = rewriter.create<arith::ConstantIntOp>(loc, relativeExtent - 1, 32);
          Value wraps = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, r, last);
          wraps = rewriter.create<arith::AndIOp>(loc, wrappingTile, wraps);
          Value diagonal = rewriter.create<arith::AndIOp>(loc, sameTile, local);
          Value masked = rewriter.create<arith::OrIOp>(loc, futureTile, diagonal);
          compactPredicate = rewriter.create<arith::OrIOp>(loc, masked, wraps);
          ++relativeCount;
        }
      }
      if (triangle && !triangle->runtimeOffset && !compactPredicate) {
        auto row = causal_mask::indexRange(regionArgs[0]);
        auto col = causal_mask::indexRange(regionArgs[1]);
        auto shifted = causal_mask::combine(row,
            causal_mask::Range{triangle->diagonal,triangle->diagonal}, '+');
        // Keep all arithmetic inside nonnegative signed i32. The original
        // unsigned index comparison then has exactly the same result, without
        // relying on launch sizes guessed from names or a particular MMA tile.
        if (row && col && shifted && row->lo >= 0 && col->lo >= 0 &&
            shifted->hi <= INT32_MAX && col->hi <= INT32_MAX) {
          auto i32 = rewriter.getI32Type();
          Value r = rewriter.create<arith::IndexCastOp>(loc,i32,regionArgs[0]);
          Value c = rewriter.create<arith::IndexCastOp>(loc,i32,regionArgs[1]);
          Value d = rewriter.create<arith::ConstantIntOp>(loc,triangle->diagonal,32);
          Value end = rewriter.create<arith::AddIOp>(loc,r,d);
          auto cmp = rewriter.create<arith::CmpIOp>(loc,arith::CmpIPredicate::ule,end,c);
          cmp->setAttr("weft.causal_mask_i32",rewriter.getUnitAttr());
          compactPredicate = cmp;
          ++compactCount;

        }
      }

      // Finite-score fusion is independent of index narrowing. Dynamic
      // coordinates retain the original index comparison semantics; padding
      // remains part of the predicate, including in the partial KV tile.
      if (triangle && causalMask == "finite" && addend &&
          causal_mask::isNegativeInfinityAndZero(*triangle)) {
        Value predicate = compactPredicate;
        if (!predicate) {
          Value diagonal = triangle->runtimeOffset;
          if (!diagonal)
            diagonal = rewriter.create<arith::ConstantIndexOp>(loc, triangle->diagonal);
          Value end = rewriter.create<arith::AddIOp>(loc, regionArgs[0], diagonal);
          predicate = rewriter.create<arith::CmpIOp>(loc,
              triangle->runtimeOffset ? arith::CmpIPredicate::slt : arith::CmpIPredicate::ule,
                                                    end, regionArgs[1]);
        }
        if (triangle->keyLimit && !(compactPredicate && lastValidKey)) {
          Value padding = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge,
                                                        regionArgs[1], triangle->keyLimit);
          predicate = rewriter.create<arith::OrIOp>(loc, predicate, padding);
        }
        SmallVector<OpFoldResult> positions(tileIvs.begin(), tileIvs.end());
        Value score = rewriter.create<vector::ExtractOp>(loc, addend, positions);
        Value masked = rewriter.create<arith::ConstantOp>(loc,
            triangle->masked.getDefiningOp<arith::ConstantOp>().getValue());
        auto selected = rewriter.create<arith::SelectOp>(loc, predicate, masked, score);
        selected->setAttr("weft.causal_mask_select", rewriter.getUnitAttr());
        ++selectCount;
        return selected;
      }

      IRMapping mapper;
      for (auto [oldArg, newArg] : llvm::zip(body->getArguments(), regionArgs)) {
        mapper.map(oldArg, newArg);
      }
      if (inlineIf) {
        for (auto &childOp : body->without_terminator()) {
          if (&childOp == inlineIf.getOperation())
            break;
          auto *cloned = rewriter.clone(childOp, mapper);
          for (auto [oldResult, newResult] :
               llvm::zip(childOp.getResults(), cloned->getResults())) {
            mapper.map(oldResult, newResult);
          }
        }
        Block &thenBlock = inlineIf.getThenRegion().front();
        for (auto &childOp : thenBlock.without_terminator()) {
          auto *cloned = rewriter.clone(childOp, mapper);
          for (auto [oldResult, newResult] :
               llvm::zip(childOp.getResults(), cloned->getResults())) {
            mapper.map(oldResult, newResult);
          }
        }
        auto thenYield = cast<scf::YieldOp>(thenBlock.getTerminator());
        scalar = mapper.lookupOrDefault(thenYield.getOperand(0));
      } else {
        for (auto &childOp : body->without_terminator()) {
          if (compactPredicate && &childOp == (lastValidKey ? triangle->paddedPredicate
                                                           : triangle->predicate).getDefiningOp()) {
            mapper.map(childOp.getResult(0), compactPredicate);
            continue;
          }
          auto *cloned = rewriter.clone(childOp, mapper);
          for (auto [oldResult, newResult] :
               llvm::zip(childOp.getResults(), cloned->getResults())) {
            mapper.map(oldResult, newResult);
          }
        }

        scalar = mapper.lookupOrDefault(yieldOp->getOperand(0));
      }
    }
    if (addend) {
      SmallVector<OpFoldResult> positions(tileIvs.begin(), tileIvs.end());
      Value other = rewriter.create<vector::ExtractOp>(loc, addend, positions);
      // Keep the original operand order and the addition even for a clear
      // mask: x + +0 is not an identity for -0 under strict FP semantics.
      auto add = rewriter.create<arith::AddFOp>(
          loc, maskOnLhs ? scalar : other, maskOnLhs ? other : scalar);
      add->setAttr("weft.fused_mask_add", rewriter.getUnitAttr());
      scalar = add;
    }
    return scalar;
  }
};

static Value lowerFragmentMask(OpBuilder &rewriter, Location loc, MemRefType resultTy,
    VectorType vecTy, LowerInfo resultInfo, ValueRange starts, Block *body,
    Value addend, bool maskOnLhs, bool uniformMasks, ArrayRef<int64_t> fragmentShape,
    StringRef causalMask = "off") {
    auto vectorShape = vecTy.getShape();
    Value resultVector = rewriter.create<arith::ConstantOp>(loc, vecTy, rewriter.getZeroAttr(vecTy));
    auto yieldOp = cast<MaskYieldOp>(body->getTerminator());
    Value tidx = rewriter.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
    MaskTileElement element{rewriter, loc,     &resultInfo, tidx,
                            resultTy, starts, body,       yieldOp,
                            addend, maskOnLhs, {}, causalMask};
    auto triangle = causalMask != "off" ? causal_mask::match(body, /*allowPadding=*/true) : std::nullopt;
    if (triangle && triangle->runtimeOffset && resultTy.getRank() == 2 && starts.size() == 2) {
      int64_t extent = resultTy.getDimSize(1);
      if (extent > 0 && extent <= INT32_MAX && llvm::isPowerOf2_64(extent) &&
          causal_mask::alignedOrigin(starts[1], extent))
        element.relativeExtent = extent;
      if (element.relativeExtent && triangle->keyLimit) {
        // Aligned power-of-two tiles cannot straddle unsigned wraparound.
        // count = min(BN, limit - min(start, limit)), so even limit == 0
        // or a high-bit-set unsigned limit has a well-defined local cutoff.
        Value limit = triangle->keyLimit;
        Value first = rewriter.create<arith::MinUIOp>(loc, starts[1], limit);
        Value count = rewriter.create<arith::SubIOp>(loc, limit, first);
        count = rewriter.create<arith::MinUIOp>(loc, count,
            rewriter.create<arith::ConstantIndexOp>(loc, extent));
        Value valid = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), count);
        element.lastValidKey = rewriter.create<arith::SubIOp>(loc, valid,
            rewriter.create<arith::ConstantIntOp>(loc, 1, 32));
      }
    }
    if (triangle && triangle->diagonal == 1 && resultTy.getRank() == 2 &&
        resultTy.getDimSize(0) == resultTy.getDimSize(1)) {
      int64_t extent = resultTy.getDimSize(0);
      if (extent > 0 && extent <= INT32_MAX && llvm::isPowerOf2_64(extent) &&
          starts.size() == 2 && causal_mask::alignedOrigin(starts[0], extent) &&
          causal_mask::alignedOrigin(starts[1], extent)) {
        element.relativeExtent = extent;
        element.sameTile = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, starts[0], starts[1]);
        element.futureTile = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, starts[0], starts[1]);
        Value lastOrigin = rewriter.create<arith::ConstantIndexOp>(loc, -extent);
        element.wrappingTile = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, starts[0], lastOrigin);
      }
    }
    auto emitMask = [&]() -> Value {
      return
        FragmentTileLoopNest(rewriter, loc, vectorShape, {"tiled", "mask_fragment"},
                           fragmentShape)
            .emit(resultVector, element);
    };
    Value complete, unmasked;
    if (uniformMasks) {
      auto triangle = causal_mask::match(body);
      auto clear = triangle ? triangle->clear.getDefiningOp<arith::ConstantOp>()
                            : arith::ConstantOp{};
      auto uniform = [](Value v) {
        return getControlUniformity(v) == ControlUniformity::Workgroup;
      };
      if (clear && llvm::all_of(starts, uniform) &&
          (!triangle->runtimeOffset || uniform(triangle->runtimeOffset))) {
        complete = causal_mask::buildClearTileCondition(
            rewriter, loc, resultTy, starts, *triangle);
        if (complete)
          unmasked = rewriter.create<arith::ConstantOp>(loc, clear.getValue());
      }
    }
    auto collectUniformSlice = [](Value root, ArrayRef<Block *> localBlocks,
                                  SmallVectorImpl<Operation *> &ordered) {
      llvm::SmallPtrSet<Operation *, 16> visited;
      auto isLocal = [&](Block *blk) {
        return llvm::is_contained(localBlocks, blk);
      };
      std::function<bool(Value)> visit = [&](Value v) -> bool {
        if (auto arg = dyn_cast<BlockArgument>(v))
          return !isLocal(arg.getOwner());
        Operation *def = v.getDefiningOp();
        if (!def || !isLocal(def->getBlock()))
          return true;
        if (!visited.insert(def).second)
          return true;
        if (!isMemoryEffectFree(def) || def->getNumRegions() != 0)
          return false;
        for (Value operand : def->getOperands())
          if (!visit(operand))
            return false;
        ordered.push_back(def);
        return true;
      };
      return visit(root);
    };

    scf::IfOp hoistedIf;
    SmallVector<Operation *, 8> condSlice, elseSlice;
    Value elseYieldVal;
    if (!complete) {
      if (auto topIf = yieldOp->getOperand(0).getDefiningOp<scf::IfOp>();
          topIf && topIf->getBlock() == body &&
          topIf->getNextNode() == yieldOp.getOperation() &&
          topIf.getNumResults() == 1 &&
          topIf.getThenRegion().hasOneBlock() &&
          topIf.getElseRegion().hasOneBlock() &&
          getControlUniformity(topIf.getCondition()) == ControlUniformity::Workgroup) {
        auto thenYield = dyn_cast<scf::YieldOp>(topIf.getThenRegion().front().getTerminator());
        auto elseYield = dyn_cast<scf::YieldOp>(topIf.getElseRegion().front().getTerminator());
        if (thenYield && elseYield && thenYield.getNumOperands() == 1 &&
            elseYield.getNumOperands() == 1 &&
            collectUniformSlice(topIf.getCondition(), {body}, condSlice) &&
            collectUniformSlice(elseYield.getOperand(0),
                                {body, &topIf.getElseRegion().front()}, elseSlice)) {
          hoistedIf = topIf;
          elseYieldVal = elseYield.getOperand(0);
        }
      }
    }

    if (complete) {
      auto choose = rewriter.create<scf::IfOp>(loc, TypeRange{vecTy}, complete, true);
      choose->setAttr("weft.uniform_mask", rewriter.getUnitAttr());
      rewriter.setInsertionPointToStart(&choose.getThenRegion().front());
      Value vector;
      if (addend) {
        element.clear = unmasked;
        vector = emitMask();
        element.clear = {};
      } else {
        vector = rewriter.create<vector::BroadcastOp>(loc, vecTy, unmasked);
      }
      rewriter.create<scf::YieldOp>(loc, vector);
      rewriter.setInsertionPointToStart(&choose.getElseRegion().front());
      rewriter.create<scf::YieldOp>(loc, emitMask());
      rewriter.setInsertionPointAfter(choose);
      resultVector = choose.getResult(0);
    } else if (hoistedIf) {
      IRMapping condMap;
      for (Operation *op : condSlice)
        rewriter.clone(*op, condMap);
      Value hoistedCond = condMap.lookupOrDefault(hoistedIf.getCondition());
      auto choose = rewriter.create<scf::IfOp>(loc, TypeRange{vecTy}, hoistedCond, true);
      choose->setAttr("weft.uniform_mask", rewriter.getUnitAttr());
      rewriter.setInsertionPointToStart(&choose.getThenRegion().front());
      element.inlineIf = hoistedIf;
      Value activeVector = emitMask();
      element.inlineIf = {};
      rewriter.create<scf::YieldOp>(loc, activeVector);
      rewriter.setInsertionPointToStart(&choose.getElseRegion().front());
      IRMapping elseMap;
      for (Operation *op : elseSlice)
        rewriter.clone(*op, elseMap);
      Value elseScalar = elseMap.lookupOrDefault(elseYieldVal);
      Value inactiveVector;
      if (addend) {
        element.clear = elseScalar;
        inactiveVector = emitMask();
        element.clear = {};
      } else {
        inactiveVector = rewriter.create<vector::BroadcastOp>(loc, vecTy, elseScalar);
      }
      rewriter.create<scf::YieldOp>(loc, inactiveVector);
      rewriter.setInsertionPointAfter(choose);
      resultVector = choose.getResult(0);
    } else {
      resultVector = emitMask();
    }
    if (causalMask != "off")
      llvm::errs() << "Causal mask lowering: mode=" << causalMask
                   << ", i32-elements=" << element.compactCount
                   << ", relative-elements=" << element.relativeCount
                   << ", direct-selects=" << element.selectCount << "\n";
    return resultVector;
}

/// 匹配：rank <= 2、带 LowerInfo 的 memref mask，region yield 一个标量。
/// 对线程持有的每个元素执行 region，经 FromThreadTile 返回原 block 类型。
// 校验 mask 的静态结果形状、LowerInfo、region 参数数和单标量 yield，
// 创建线程 vector，并通过 MaskTileElement 遍历填充，最终桥接回原结果类型。
class MaskOpTiling : public OpConversionPattern<weft::MaskOp> {
  bool uniformMasks, fuseMaskAdd;
  std::string causalMask;
public:
  MaskOpTiling(MLIRContext *context, bool uniformMasks, bool fuseMaskAdd,
               StringRef causalMask)
      : OpConversionPattern(context), uniformMasks(uniformMasks), fuseMaskAdd(fuseMaskAdd),
        causalMask(causalMask.str()) {}

  LogicalResult
  matchAndRewrite(weft::MaskOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (isTiled(op))
      return failure();
    auto loc = op->getLoc();
    auto resultTy = mlir::dyn_cast<MemRefType>(op.getResult().getType());
    if (!resultTy) {
      return rewriter.notifyMatchFailure(op, "mask result must be a memref");
    }
    if (resultTy.getRank() > 2) {
      return rewriter.notifyMatchFailure(
          op, "mask vector lowering currently supports rank <= 2");
    }

    auto resultInfo = findLowerInfoForValue(op.getResult(), op);
    if (!resultInfo)
      return rewriter.notifyMatchFailure(op, "LowerInfo not found for mask");

    // Fuse only an adjacent, sole consumer. This keeps memory reads at their
    // original program point and leaves escaping/multi-use masks untouched.
    // Coordinates are derived from the CONSUMER layout, not a fixed MMA shape.
    weft::AddOp add;
    Value other;
    auto triangle = causal_mask::match(&op.getRegion().front(), /*allowPadding=*/true);
    bool finiteFusion = causalMask == "finite" && triangle &&
                        causal_mask::isNegativeInfinityAndZero(*triangle);
    if ((fuseMaskAdd || finiteFusion) && op.getResult().hasOneUse() &&
        isa<FloatType>(resultTy.getElementType()) &&
        llvm::all_of(op.getRegion().front().without_terminator(),
                     [](Operation &child) { return isMemoryEffectFree(&child); })) {
      auto candidate = dyn_cast<weft::AddOp>(*op.getResult().getUsers().begin());
      auto candidateTy = candidate ? dyn_cast<MemRefType>(candidate.getResult().getType()) : MemRefType{};
      // The score addition may carry the downstream reduction's shared-memory
      // annotation. It still denotes a register tile here; preserve its type
      // on the replacement bridge and derive coordinates from its LowerInfo.
      // This is ordinary fusion, independent of the finite-score contract:
      // the fused operation retains the addition and its operand order.
      bool compatibleResult = candidateTy == resultTy ||
          (candidateTy && candidateTy.getShape() == resultTy.getShape() &&
           candidateTy.getElementType() == resultTy.getElementType() &&
           candidateTy.getLayout() == resultTy.getLayout());
      if (candidate && op->getNextNode() == candidate.getOperation() && !isTiled(candidate) &&
          compatibleResult) {
        Value operand = candidate.getLhs() == op.getResult() ? candidate.getRhs() : candidate.getLhs();
        auto info = findLowerInfoForValue(candidate.getResult(), candidate);
        auto shape = dyn_cast<ShapedType>(operand.getType());
        bool compatible = shape && shape.hasStaticShape() &&
            shape.getShape() == resultTy.getShape() &&
            shape.getElementType() == resultTy.getElementType() &&
            (isa<MemRefType>(shape) ||
             (isa<VectorType>(shape) && !cast<VectorType>(shape).isScalable()));
        if (compatible && info &&
            succeeded(getFullThreadTileType(candidate.getResult(), *info))) {
          add = candidate;
          other = operand;
          resultInfo = info;
          resultTy = candidateTy;
        }
      }
    }
    auto tileType = getFullThreadTileType(op.getResult(), *resultInfo);
    if (failed(tileType))
      return rewriter.notifyMatchFailure(op, "invalid mask thread tile");
    auto vecTy = *tileType;
    auto vectorShape = vecTy.getShape();
    Value resultVector =
        rewriter
            .create<arith::ConstantOp>(
                loc, vecTy, mlir::cast<TypedAttr>(rewriter.getZeroAttr(vecTy)))
            .getResult();

    Block *body = &op.getRegion().front();
    auto yieldOp = dyn_cast<weft::MaskYieldOp>(body->getTerminator());
    if (!yieldOp || yieldOp->getNumOperands() != 1) {
      return rewriter.notifyMatchFailure(
          op, "mask vector lowering expects one mask_yield operand");
    }
    if (body->getNumArguments() != static_cast<unsigned>(resultTy.getRank())) {
      return rewriter.notifyMatchFailure(
          op, "mask region argument count must match result rank");
    }

    auto tidx = findThreadIdxOp(op, rewriter);

    Value addend;
    if (add) {
      auto operand = materializeElementwiseOperand(other, rewriter.getRemappedValue(other),
          *resultInfo, vecTy, rewriter, loc);
      if (failed(operand))
        return rewriter.notifyMatchFailure(op, "incompatible fused mask operand");
      addend = *operand;
    }

    if (emitTypedFragments) {
      Value input = addend ? packFragment(rewriter, loc, addend, localFragmentType(vecTy)) : Value{};
      auto mask = rewriter.create<MaskFragOp>(loc, localFragmentType(vecTy),
          adaptor.getStarts(), input, TypeAttr::get(resultTy), tileLayoutAttrs(*resultInfo, rewriter),
          rewriter.getDenseI64ArrayAttr(getFragmentShape(vectorShape, *resultInfo)),
          rewriter.getBoolAttr(add && add.getLhs() == op.getResult()),
          rewriter.getBoolAttr(uniformMasks && !op->hasAttr("weft.mask_clear_tile_excluded")));
      if (causalMask != "off")
        mask->setAttr("weft.causal_mask_mode",rewriter.getStringAttr(causalMask));
      IRMapping mapping;
      rewriter.cloneRegionBefore(op.getRegion(), mask.getRegion(), mask.getRegion().end(), mapping);
      resultVector = unpackFragment(rewriter, loc, mask);
    } else {
      resultVector = lowerFragmentMask(rewriter, loc, resultTy, vecTy, *resultInfo,
          adaptor.getStarts(), body, addend, add && add.getLhs() == op.getResult(),
          uniformMasks && !op->hasAttr("weft.mask_clear_tile_excluded"),
          getFragmentShape(vectorShape, *resultInfo), causalMask);
    }
    Value block = fromThreadTile(resultVector, add ? add.getResult().getType() : op.getResult().getType(),
                                *resultInfo, rewriter, loc);
    if (add) {
      rewriter.replaceOp(add, block);
      rewriter.eraseOp(op);
    } else {
      rewriter.replaceOp(op, block);
    }
    return success();
  }
};


// 为浮点归约生成单位元：add=0、mul=1、min=+∞、max=-∞。
// 未知 kind 返回 failure，调用方据此拒绝该归约。
static FailureOr<Value> createReduceIdentity(Location loc, StringRef kind, Type elemTy,
                                             OpBuilder &rewriter) {
  double identity = 0.0;
  if (kind == "add") {
    identity = 0.0;
  } else if (kind == "mul") {
    identity = 1.0;
  } else if (kind == "min") {
    identity = std::numeric_limits<double>::infinity();
  } else if (kind == "max" || kind == "maximum") {
    identity = -std::numeric_limits<double>::infinity();
  } else {
    return failure();
  }
  auto attr = rewriter.getFloatAttr(elemTy, identity);
  return rewriter.create<arith::ConstantOp>(loc, attr).getResult();
}

// 按 reduce.kind 合并两个浮点值，生成 addf/mulf/minnumf/maxnumf。
static FailureOr<Value> combineReduceValues(Location loc, StringRef kind, Value lhs,
                                            Value rhs, OpBuilder &rewriter) {
  if (kind == "add") {
    return rewriter.create<arith::AddFOp>(loc, lhs, rhs).getResult();
  }
  if (kind == "mul") {
    return rewriter.create<arith::MulFOp>(loc, lhs, rhs).getResult();
  }
  if (kind == "min") {
    return rewriter.create<arith::MinNumFOp>(loc, lhs, rhs)
        .getResult();
  }
  if (kind == "maximum")
    return rewriter.create<arith::MaximumFOp>(loc, lhs, rhs).getResult();
  if (kind == "max") {
    return rewriter.create<arith::MaxNumFOp>(loc, lhs, rhs)
        .getResult();
  }
  return failure();
}


// 对一个输出位置先在线程内部归约，再在同一 warp 的相关 lanes 间归约。
// laneExtent 是归约轴上的 lane 数；laneStride 由该轴在 warp_layout_order
// 中的位置决定，因此 XOR shuffle 的偏移不是一律 1、2、4。
struct ReduceTileElement {
  OpBuilder &rewriter;
  Location loc;
  StringRef kind;
  int64_t dim;
  Value source;
  VectorType sourceType;
  Value identity;
  int64_t laneExtent;
  int64_t laneStride;
  int64_t warpThreads;
  int64_t fragmentWidth;

  // 沿源线程 vector 的归约轴循环累加，再按 offset*laneStride 做 XOR shuffle，
  // 最后返回归约标量，由外层 emitter 组装输出片段。支持保留或去掉归约轴。
  Value emit(ArrayRef<Value> outputIvs, Value output) {
    struct ReductionElement {
      ReduceTileElement &self;
      ArrayRef<Value> outputIvs;
      Value emit(ArrayRef<Value> reductionIvs, Value accumulator) {
        SmallVector<OpFoldResult, 2> indices;
        unsigned out = 0;
        bool keepDim = outputIvs.size() == static_cast<size_t>(self.sourceType.getRank());
        for (int64_t i = 0; i < self.sourceType.getRank(); ++i) {
          if (i == self.dim) {
            indices.push_back(reductionIvs[0]);
            if (keepDim)
              ++out;
          } else {
            indices.push_back(outputIvs[out++]);
          }
        }
        Value value = self.rewriter.create<vector::ExtractOp>(self.loc, self.source, indices);
        Value combined = *combineReduceValues(
            self.loc, self.kind, accumulator, value, self.rewriter);
        // Only the local recurrence is a multichain candidate. In particular,
        // do not tag the cross-lane shuffle combines below. Unrolling clones
        // this attribute onto the scalar SSA chain in thread IR.
        combined.getDefiningOp()->setAttr("weft.try_multichain",
                                         self.rewriter.getUnitAttr());
        return combined;
      }
    } element{*this, outputIvs};
    // Keep the original left-to-right FP association across all fragments.
    Value reduced = FragmentTileLoopNest(rewriter, loc, {sourceType.getDimSize(dim)},
        {"tiled", "reduce_axis_fragment"}, {fragmentWidth}).emit(identity, element);
    for (int64_t offset = 1; offset < laneExtent; offset <<= 1) {
      auto shuffle = rewriter.create<gpu::ShuffleOp>(loc, reduced,
          static_cast<int32_t>(offset * laneStride), static_cast<int32_t>(warpThreads),
          gpu::ShuffleMode::XOR);
      reduced = *combineReduceValues(loc, kind, reduced, shuffle.getShuffleResult(), rewriter);
    }
    return reduced;
  }
};

static FailureOr<Value> lowerFragmentReduction(OpBuilder &b, Location loc,
    Value source, VectorType resultType, StringRef kind, int64_t dim,
    int64_t lanes, int64_t stride, int64_t wave, int64_t width,
    ArrayRef<int64_t> outputFragment) {
  auto sourceType = cast<VectorType>(source.getType());
  auto identity = createReduceIdentity(loc, kind, sourceType.getElementType(), b);
  if (failed(identity)) return failure();
  Value initial = b.create<arith::ConstantOp>(loc, resultType, b.getZeroAttr(resultType));
  ReduceTileElement element{b, loc, kind, dim, source, sourceType, *identity,
                            lanes, stride, wave, width};
  return FragmentTileLoopNest(b, loc, resultType.getShape(),
      {"tiled", "reduce_fragment"}, outputFragment).emit(initial, element);
}

// Compose the same tid/thread-index decomposition as buildMappedAccessIndices.
// Project singleton axes before comparing: their layout metadata may differ
// even though every lane holds exactly the same surviving coordinates.
static AffineMap effectiveThreadTileMap(AffineMap layout, coordXY_t widths,
    coordXY_t repeats, coordXY_t unrolls, coordXY_t regOrder,
    coordXY_t repeatOrder, int64_t ignoreDim, ShapedType block, VectorType tile) {
  MLIRContext *ctx = layout.getContext();
  auto zero = getAffineConstantExpr(0, ctx);
  SmallVector<AffineExpr> br, iu, wr, reg;
  for (unsigned axis = 0; axis < 2; ++axis) {
    int dim = tile.getRank() == 1 ? (axis == (ignoreDim == 0 ? 1 : 0) ? 0 : -1)
                                  : int(axis);
    AffineExpr iv = dim < 0 || tile.getDimSize(dim) == 1
        ? zero : getAffineDimExpr(dim + 1, ctx);
    int64_t width = widths[axis];
    int64_t repeat = repeats[axis];
    int64_t unroll = unrolls[axis];
    br.push_back(iv.floorDiv(width * repeat * unroll));
    iu.push_back(iv.floorDiv(width * repeat) % unroll);
    wr.push_back((iv % (width * repeat)).floorDiv(width));
    reg.push_back(iv % width);
  }
  auto flatten = [](ArrayRef<AffineExpr> xy, coordXY_t order, coordXY_t shape) {
    return xy[order[0]] + xy[order[1]] * shape[order[0]];
  };
  SmallVector<AffineExpr> operands{
      getAffineDimExpr(0, ctx), br[0], br[1], iu[0], iu[1],
      flatten(wr, repeatOrder, repeats),
      flatten(reg, regOrder, widths)};
  auto map = layout.replaceDimsAndSymbols(
      operands, {}, tile.getRank() + 1, 0);
  SmallVector<AffineExpr> results;
  for (int dim = 0; dim < tile.getRank(); ++dim) {
    int axis = tile.getRank() == 1 && ignoreDim == 0 ? 1 : dim;
    results.push_back(block.getDimSize(dim) == 1 ||
                              (tile.getRank() == 2 && ignoreDim == axis)
                          ? zero : map.getResult(axis));
  }
  return simplifyAffineMap(AffineMap::get(tile.getRank() + 1, 0, results, ctx));
}

static AffineMap effectiveThreadTileMap(LowerInfo info, ShapedType block,
                                        VectorType tile, MLIRContext *) {
  return effectiveThreadTileMap(info.getAffineMap(), info.get_thread_widths(),
      info.get_warp_repeat(), info.warpInstUnroll, info.base_layout.thread_creg_order,
      info.base_layout.warp_repeat_order, info.ignoreDim, block, tile);
}

// Affine simplification does not in general know the finite lane/register
// domains (e.g. x mod 4 == x for a register index in [0,4)). Exhaustive folding
// on these small static domains is an exact proof, not sampling addresses.
static bool sameThreadTileCoordinates(AffineMap a, AffineMap b, VectorType tile,
                                       int64_t threads) {
  if (a == b) return true;
  if (threads <= 0 || tile.getNumElements() > 262144 / threads) return false;
  MLIRContext *ctx = a.getContext();
  for (int64_t tid = 0; tid < threads; ++tid) {
    for (int64_t reg = 0; reg < tile.getNumElements(); ++reg) {
      SmallVector<Attribute> operands(tile.getRank() + 1);
      operands[0] = IntegerAttr::get(IndexType::get(ctx), tid);
      int64_t remaining = reg;
      for (int dim = tile.getRank() - 1; dim >= 0; --dim) {
        operands[dim + 1] = IntegerAttr::get(IndexType::get(ctx),
                                           remaining % tile.getDimSize(dim));
        remaining /= tile.getDimSize(dim);
      }
      SmallVector<Attribute> x, y;
      if (failed(a.constantFold(operands, x)) || failed(b.constantFold(operands, y)) || x != y)
        return false;
    }
  }
  return true;
}

// A hoisted reduction temporary may serve independent producer/reader pairs
// in several blocks. Forward only locally proven pairs, never across a branch
// or loop boundary. Equal vector shapes alone do not prove lane ownership.
static bool forwardReductionTemporary(weft::ReduceOp op, Value adaptedDst,
                                      Value result, LowerInfo resultInfo,
                                      ConversionPatternRewriter &rewriter) {
  Value dst = op.getDst();
  Operation *allocation = dst.getDefiningOp();
  if (!isa_and_nonnull<weft::AllocBufferOp, memref::AllocOp>(allocation) ||
      cast<MemRefType>(dst.getType()).getMemorySpaceAsInt() != int(weftMs::Shared))
    return false;
  // A lazy-rebase predicate and nested pure branches read one dominating
  // reduction. Preserve that SSA value instead of storing it to LDS and
  // reloading under a wave-uniform (not workgroup-uniform) branch.
  if (llvm::any_of(dst.getUsers(), [](Operation *u) { return isa<SoftmaxRebaseRequiredOp>(u); })) {
    SmallVector<OpOperand *> readers;
    SmallVector<LowerInfo, 0> targets;
    auto type = cast<VectorType>(result.getType());
    auto blockType = cast<ShapedType>(dst.getType());
    auto function = op->getParentOfType<func::FuncOp>();
    auto threads = function->getAttrOfType<IntegerAttr>("thread_num");
    for (OpOperand &use : dst.getUses()) {
      Operation *reader = use.getOwner();
      if (reader == op && use.getOperandNumber() == 1) continue;
      if (!reader->hasTrait<ComputedTile>() && !isa<SoftmaxRebaseRequiredOp>(reader)) return false;
      Operation *root = reader;
      while (root->getBlock() != op->getBlock()) {
        root = root->getParentOp();
        if (!root || !isa<scf::IfOp>(root)) return false;
      }
      if (!op->isBeforeInBlock(root)) return false;
      auto target = findLowerInfoForValue(dst, reader);
      auto targetType = target ? getFullThreadTileType(dst, *target) : FailureOr<VectorType>(failure());
      if (!threads || !target || failed(targetType) || *targetType != type ||
          !sameThreadTileCoordinates(effectiveThreadTileMap(resultInfo, blockType, type, op.getContext()),
                                     effectiveThreadTileMap(*target, blockType, type, op.getContext()),
                                     type, threads.getInt())) return false;
      readers.push_back(&use); targets.push_back(*target);
    }
    for (auto [use, target] : llvm::zip(readers, targets)) {
      Value value = fromThreadTile(result, dst.getType(), target, rewriter, op.getLoc());
      rewriter.modifyOpInPlace(use->getOwner(), [&] { use->set(value); });
    }
    return true;
  }
  struct LocalPair {
    weft::ReduceOp writer;
    SmallVector<OpOperand *> readers;
  };
  DenseMap<Block *, LocalPair> pairs;
  for (OpOperand &use : dst.getUses()) {
    auto &pair = pairs[use.getOwner()->getBlock()];
    if (auto writer = dyn_cast<weft::ReduceOp>(use.getOwner())) {
      if (use.getOperandNumber() == 1) {
        if (pair.writer) return false;
        pair.writer = writer;
      } else if (use.getOperandNumber() == 0) {
        pair.readers.push_back(&use);
      } else {
        return false;
      }
    } else if (auto convert = dyn_cast<weft::ConvertLayoutOp>(use.getOwner())) {
      // A layout conversion can also feed a destination-style writer. Such
      // a use is not a read of this reduction and cannot become an SSA value.
      if (!llvm::all_of(convert->getUsers(), [](Operation *reader) {
            return reader->hasTrait<weft::ComputedTile>() ||
                   isa<weft::CopyToRegOp>(reader);
          }))
        return false;
      pair.readers.push_back(&use);
    } else if (use.getOwner()->hasTrait<weft::ComputedTile>())
      pair.readers.push_back(&use);
    else
      return false;
  }
  for (auto &[block, pair] : pairs) {
    if (!pair.writer)
      return false;
    for (OpOperand *use : pair.readers) {
      Operation *reader = use->getOwner();
      if (!pair.writer->isBeforeInBlock(reader))
        return false;
      // A nested region between this pair might write the same allocation.
      // Known readers can occur between one another; nothing else may touch it.
      for (Operation *next = pair.writer->getNextNode(); next != reader;
           next = next->getNextNode()) {
        bool touches = false;
        next->walk([&](Operation *nested) {
          for (OpOperand &operand : nested->getOpOperands())
            if (operand.get() == dst && !llvm::is_contained(pair.readers, &operand))
              touches = true;
        });
        if (touches) return false;
      }
    }
  }
  auto &readers = pairs[op->getBlock()].readers;
  if (readers.empty()) return false;
  SmallVector<LowerInfo, 2> targets;
  auto resultType = cast<VectorType>(result.getType());
  auto blockType = cast<ShapedType>(dst.getType());
  auto function = op->getParentOfType<func::FuncOp>();
  auto threads = function ? function->getAttrOfType<IntegerAttr>("thread_num") : IntegerAttr{};
  for (OpOperand *use : readers) {
    std::optional<LowerInfo> target;
    if (auto consumer = dyn_cast<weft::ConvertLayoutOp>(use->getOwner())) {
      auto found = convertLayoutInfo.find(consumer);
      if (found != convertLayoutInfo.end()) target = found->second.second;
    } else {
      target = findLowerInfoForValue(dst, use->getOwner());
    }
    if (!target) return false;
    auto type = getFullThreadTileType(dst, *target);
    if (!threads || failed(type) || *type != resultType ||
        !sameThreadTileCoordinates(
            effectiveThreadTileMap(resultInfo, blockType, resultType, op.getContext()),
            effectiveThreadTileMap(*target, blockType, resultType, op.getContext()),
            resultType, threads.getInt()))
      return false;
    targets.push_back(*target);
  }
  // When this allocation has a single local writer and all readers follow it
  // in the same block, replace the allocation op directly rather than calling
  // modifyOpInPlace on consumers. Modifying a multi-operand consumer (such as
  // weft.max/add combining two reductions) triggers DialectConversion to
  // legalize that consumer eagerly before the sibling reduction runs.
  Operation *adaptedAlloc = adaptedDst ? adaptedDst.getDefiningOp() : nullptr;
  if (pairs.size() == 1 &&
      isa_and_nonnull<memref::AllocOp, weft::AllocBufferOp>(adaptedAlloc) &&
      adaptedAlloc->getBlock() == op->getBlock()) {
    Value forwarded = fromThreadTile(result, dst.getType(), resultInfo,
                                     rewriter, op.getLoc());
    for (auto [use, target] : llvm::zip(readers, targets)) {
      if (auto consumer = dyn_cast<weft::ConvertLayoutOp>(use->getOwner())) {
        convertLayoutInfo.erase(consumer);
        rewriter.replaceOp(consumer,
                           fromThreadTile(result, dst.getType(), target,
                                          rewriter, op.getLoc()));
      }
    }
    rewriter.replaceOp(adaptedAlloc, forwarded);
    return true;
  }
  // Validate every reader before changing any of them. They all observe the
  // same local reduction, so the physical store and its barrier are redundant.
  for (auto [use, target] : llvm::zip(readers, targets)) {
    Operation *reader = use->getOwner();
    Value forwarded = fromThreadTile(result, dst.getType(), target,
                                      rewriter, op.getLoc());
    if (auto consumer = dyn_cast<weft::ConvertLayoutOp>(reader)) {
      convertLayoutInfo.erase(consumer);
      rewriter.replaceOp(consumer, forwarded);
    } else {
      rewriter.modifyOpInPlace(reader, [&] { use->set(forwarded); });
    }
  }
  return true;
}

// For an M-partitioned block each wave has already reduced its own rows.
// One lane per surviving column group publishes its partials. All waves
// read them in the same order, so consumers can reuse the result directly.
static Value combineRowWavePartials(OpBuilder &b, Location loc, Value partial,
                                    StringRef kind, const LowerInfo &info,
                                    int64_t lanes, int64_t stride) {
  auto type = cast<VectorType>(partial.getType());
  int64_t waves = info.get_block_layout()[0];
  int64_t groups = info.warp_threads / lanes;
  int64_t cols = type.getDimSize(1);
  auto scratchType = MemRefType::get({waves * cols, groups}, type.getElementType(),
      AffineMap{}, b.getI64IntegerAttr(int(weftMs::Shared)));
  auto scratch = b.create<memref::AllocOp>(loc, scratchType, b.getI64IntegerAttr(16));
  markTiled(scratch, b);
  Value tid = b.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
  Value wave = floorDivBy(b, loc, tid, info.warp_threads);
  Value lane = modBy(b, loc, tid, info.warp_threads);
  Value row = modBy(b, loc, floorDivBy(b, loc, lane, stride), lanes);
  Value group = stride == 1 ? floorDivBy(b, loc, lane, lanes) : modBy(b, loc, lane, stride);
  Value leader = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, row,
                                         createIndexConstant(b, loc, 0));
  auto publish = b.create<scf::IfOp>(loc, leader, false);
  b.setInsertionPointToStart(&publish.getThenRegion().front());
  for (int64_t col = 0; col < cols; ++col) {
    Value index = createSingleDimAffineApply(b, loc, b.getAffineDimExpr(0) * cols + col, wave);
    Value value = b.create<vector::ExtractOp>(loc, partial, ArrayRef<int64_t>{0, col});
    auto store = b.create<memref::StoreOp>(loc, value, scratch, ValueRange{index, group});
    markTiled(store, b);
  }
  b.setInsertionPointAfter(publish);
  auto ready = b.create<gpu::BarrierOp>(loc);
  markTiled(ready, b);
  Value result = b.create<arith::ConstantOp>(loc, type, b.getZeroAttr(type));
  for (int64_t col = 0; col < cols; ++col) {
    Value combined;
    for (int64_t w = 0; w < waves; ++w) {
      Value index = createIndexConstant(b, loc, w * cols + col);
      auto load = b.create<memref::LoadOp>(loc, scratch, ValueRange{index, group});
      markTiled(load, b);
      combined = w ? *combineReduceValues(loc, kind, combined, load, b) : load.getResult();
    }
    result = b.create<vector::InsertOp>(loc, combined, result, ArrayRef<int64_t>{0, col});
  }
  // A following reduction or loop iteration can reuse this LDS allocation.
  auto done = b.create<gpu::BarrierOp>(loc);
  markTiled(done, b);
  return result;
}

class ReduceOpTiling : public OpConversionPattern<weft::ReduceOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(weft::ReduceOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (isTiled(op))
      return failure();
    auto sourceInfo = findLowerInfoForValue(op.getSrc(), op);
    auto resultInfo = findLowerInfoForValue(op.getDst(), op);
    if (!sourceInfo || !resultInfo)
      return rewriter.notifyMatchFailure(op, "missing reduce layouts");
    auto sourceType = getFullThreadTileType(op.getSrc(), *sourceInfo);
    auto resultType = getFullThreadTileType(op.getDst(), *resultInfo);
    if (failed(sourceType) || failed(resultType) ||
        !isa<FloatType>(sourceType->getElementType()) ||
        sourceType->getElementType() != resultType->getElementType())
      return rewriter.notifyMatchFailure(op, "requires compatible floating-point tiles");
    int64_t dim = op.getDim();
    if (dim < 0 || dim >= sourceType->getRank())
      return rewriter.notifyMatchFailure(op, "invalid reduction axis");
    auto waveGrid = sourceInfo->get_block_layout();
    bool crossWave = waveGrid[dim] > 1;
    if (crossWave) {
      auto kernel = op->getParentOfType<func::FuncOp>();
      auto threads = kernel->getAttrOfType<IntegerAttr>("thread_num");
      if (dim != 0 || waveGrid[1] != 1 || resultType->getRank() != 2 ||
          sourceInfo->warpIdDivisor != 1 || !threads ||
          threads.getInt() != waveGrid[0] * sourceInfo->warp_threads)
        return rewriter.notifyMatchFailure(op, "cross-wave reduction requires one column of waves");
    }
    int64_t lanes = sourceInfo->get_warp_layout()[dim];
    auto order = sourceInfo->base_layout.warp_layout_order;
    if (lanes <= 0 || !llvm::isPowerOf2_64(lanes) ||
        (order[0] != dim && order[1] != dim))
      return rewriter.notifyMatchFailure(op, "invalid reduction lane layout");
    int64_t stride = order[0] == dim ? 1 : sourceInfo->get_warp_layout()[order[0]];
    // Retain the surviving source axes; a destination's inferred register
    // budget can still describe the unreduced matrix.
    SmallVector<int64_t, 2> shape;
    for (int64_t i = 0; i < sourceType->getRank(); ++i) {
      if (i != dim)
        shape.push_back(sourceType->getDimSize(i));
      else if (resultType->getRank() == sourceType->getRank())
        shape.push_back(1);
    }
    if (shape.empty() || shape.size() != static_cast<size_t>(resultType->getRank()))
      return failure();
    auto dstType = VectorType::get(shape, resultType->getElementType());
    auto loc = op.getLoc();
    Value source = toThreadTile(adaptor.getSrc(), *sourceType, *sourceInfo, rewriter, loc);
    int64_t width = getFragmentShape(sourceType->getShape(), *sourceInfo)[dim];
    auto outputFragment = getFragmentShape(shape, *resultInfo);
    StringRef reductionKind = op.getKind();
    if (reductionKind == "max" && op->hasAttr("weft.nan_propagate"))
      reductionKind = "maximum";
    Value result;
    if (emitTypedFragments) {
      Value reduced = rewriter.create<ReduceFragOp>(loc, localFragmentType(dstType),
          packFragment(rewriter, loc, source, localFragmentType(*sourceType)),
          rewriter.getStringAttr(reductionKind), rewriter.getI64IntegerAttr(dim),
          rewriter.getI64IntegerAttr(lanes), rewriter.getI64IntegerAttr(stride),
          rewriter.getI64IntegerAttr(sourceInfo->warp_threads),
          rewriter.getI64IntegerAttr(width), rewriter.getDenseI64ArrayAttr(outputFragment));
      result = unpackFragment(rewriter, loc, reduced);
    } else {
      auto reduced = lowerFragmentReduction(rewriter, loc, source, dstType, reductionKind,
          dim, lanes, stride, sourceInfo->warp_threads, width, outputFragment);
      if (failed(reduced)) return failure();
      result = *reduced;
    }
    if (crossWave)
      result = combineRowWavePartials(rewriter, loc, result, reductionKind, *sourceInfo,
                                      lanes, stride);
    if (forwardReductionTemporary(op, adaptor.getDst(), result, *resultInfo, rewriter)) {
      rewriter.eraseOp(op);
      return success();
    }
    Value block = fromThreadTile(result, op.getDst().getType(), *resultInfo, rewriter, loc);
    writeBackBlockTile(block, adaptor.getDst(), *resultInfo, rewriter, loc);
    rewriter.eraseOp(op);
    return success();
  }
};

// Partition a logical row-major tile into consecutive per-thread intervals.
// Vector stores never cross a row, even when an interval spans several rows.
// A short final interval is guarded, while every thread reaches the barrier.
// global -> shared 的专用搬运：源的物理连续轴决定搬运顺序，
// GEMM LowerInfo 决定后续 shared packing，二者通过逻辑坐标衔接。
// 每线程负责 ceil(总元素数/thread_num) 个元素；向量宽度取该数量与末轴长度的 gcd，
// 保证一次 vector.store 不跨行。连续源显式使用至多 128-bit 的读取包；
// 非连续源保留标量读取，随后组装向量，可做浮点位宽转换。
// 尾部无任务线程跳过访存，但所有线程都在分支外执行 block 同步。
// 源/目标 view 的偏移会合成到真实 buffer；带结果的 copy 返回传入的完整目标。
static LogicalResult lowerGlobalToSharedCopy(
    weft::CopyOp op, Value source, Value destination, Value result,
    ArrayRef<int64_t> shape, ConversionPatternRewriter &rewriter) {
  auto kernel = op->getParentOfType<func::FuncOp>();
  auto threadsAttr = kernel->getAttrOfType<IntegerAttr>("thread_num");
  if (!threadsAttr || threadsAttr.getInt() <= 0 || shape.empty() ||
      llvm::any_of(shape, [](int64_t size) { return size <= 0; }))
    return rewriter.notifyMatchFailure(op, "copy requires positive shape and thread_num");
  auto srcType = cast<MemRefType>(source.getType());
  auto dstType = cast<MemRefType>(destination.getType());
  auto physicalDst = cast<MemRefType>(getViewBuffer(destination).getType());
  if (!physicalDst.isLastDimUnitStride())
    return rewriter.notifyMatchFailure(op, "vector copy requires unit destination row stride");
  auto loc = op.getLoc();
  // Checked IO must retain the original multidimensional coordinates until
  // bounds guards are inserted. A linear view would hide cross-axis OOB.
  bool columnMajorSource = getPhysicalMinorCopyAxis(source) == 0 &&
                           !op.getMask() &&
                           !kernel->hasAttr("weft.checked_global_io");
  int64_t total = ShapedType::getNumElements(shape);
  int64_t perThread = llvm::divideCeil(total, threadsAttr.getInt());
  SharedBufferAliases aliases;
  bool owned = aliases.collect(getViewBuffer(destination));
  auto packing = owned ? dyn_cast_or_null<IntegerAttr>(aliases.commonAttribute("weft.shared_pack"))
                       : IntegerAttr{};
  auto packAxis = owned ? dyn_cast_or_null<IntegerAttr>(aliases.commonAttribute("weft.shared_pack_axis"))
                        : IntegerAttr{};
  bool columnPacking = packing && packAxis && packAxis.getInt() == 1;
  int64_t pack = packing && !columnPacking ? packing.getInt() : 1;
  // For a transposed input, transfer ownership follows the physical source
  // order [0,1]. Shared packing remains a separate consumer-driven mapping.
  if (columnMajorSource)
    pack = 1;
  if (pack < 2 || !llvm::isPowerOf2_64(pack) || shape.size() != 2 ||
      pack > 128 / dstType.getElementTypeBitWidth() || shape[0] % pack ||
      total % threadsAttr.getInt() || perThread % pack)
    pack = 1;
  int64_t width = std::gcd(perThread, shape.back() * pack);
  int64_t minorLanes = 1, minorRepeats = 1;
  if (columnMajorSource) {
    int64_t limit = std::max<int64_t>(1, 128 / srcType.getElementTypeBitWidth());
    width = 1;
    while (width * 2 <= limit && shape[0] % (width * 2) == 0)
      width *= 2;
    // A 128-byte contiguous lane group balances GLOBAL coalescing with the
    // consumer's packed LDS stores. Letting all lanes advance along D can
    // concentrate writes in the same banks. In LowerInfo terms this adjusts
    // the transfer's lane shape as well as its fastest-axis-first order.
    int64_t laneLimit = 1024 / (width * srcType.getElementTypeBitWidth());
    while (minorLanes * 2 <= laneLimit &&
           (shape[0] / width) % (minorLanes * 2) == 0 &&
           threadsAttr.getInt() % (minorLanes * 2) == 0)
      minorLanes *= 2;
    minorRepeats = shape[0] / (width * minorLanes);
    perThread = minorRepeats *
        llvm::divideCeil(shape[1], threadsAttr.getInt() / minorLanes) * width;
  }
  auto vectorType = VectorType::get({width}, srcType.getElementType());
  Value tid = findThreadIdxOp(op, rewriter);
  Value transferTid = tid;
  if (columnPacking && !columnMajorSource && shape.size() == 2 &&
      total % threadsAttr.getInt() == 0 && shape[1] % perThread == 0) {
    // With multiple transfer threads per row, contiguous thread IDs would
    // write different column packs of the same row to identical banks.
    // Assign one row to each lane of a 128-byte LDS write phase instead.
    // This is a bijection of transfer ownership; source packets and the
    // consumer's physical layout are unchanged.
    int64_t rowThreads = shape[1] / perThread;
    auto phases = s_hw->getBankConflictPhases(
        packing.getInt() * dstType.getElementTypeBitWidth() / 8,
        ShmAccessKind::Write);
    int64_t phase = phases ? phases->front().size() : 0;
    int64_t group = rowThreads * phase;
    if (rowThreads > 1 && phase > 0 && threadsAttr.getInt() % group == 0) {
      auto t = rewriter.getAffineDimExpr(0);
      transferTid = composeAccessIndex(rewriter, loc,
          t.floorDiv(group) * group + (t % phase) * rowThreads +
              (t.floorDiv(phase) % rowThreads), tid);
    }
  }
  auto pair = owned ? dyn_cast_or_null<IntegerAttr>(
      aliases.commonAttribute("weft.shared_pair_stride")) : IntegerAttr{};
  if (pack > 1 && pair && !columnMajorSource &&
      (shape[1] * pack) % perThread == 0) {
    // Pairing places one row-group bit in the low/high 64-bit half of a
    // 128-bit LDS packet. Bring that bit into each 16-lane write phase.
    // Swap two ownership bits, not the physical layout: every logical value
    // is still copied once, with the original per-thread GLOBAL packets.
    int64_t low = shape[1] * pack / perThread;
    int64_t high = low * (pair.getInt() / pack);
    if (llvm::isPowerOf2_64(low) && llvm::isPowerOf2_64(high) &&
        low < high && high < 32 && threadsAttr.getInt() % (2 * high) == 0) {
      auto t = rewriter.getAffineDimExpr(0);
      transferTid = composeAccessIndex(rewriter, loc,
          t + ((t.floorDiv(low) % 2) - (t.floorDiv(high) % 2)) *
                  (high - low), tid);
    }
  }
  auto chunk = rewriter.create<affine::AffineForOp>(loc, 0, perThread / width, 1);
  markTiled(chunk, rewriter);
  chunk->setAttr("weft.fragment_loop", rewriter.getUnitAttr());
  chunk->setAttr("weft.fragment_shape", rewriter.getDenseI64ArrayAttr({width}));
  chunk->setAttr("iterLabel", rewriter.getStringAttr("copy_transfer_fragment"));
  if (columnMajorSource)
    chunk->setAttr("weft.loopUnrollFull", rewriter.getBoolAttr(true));
  rewriter.setInsertionPointToStart(chunk.getBody());
  Value start = composeAccessIndex(
      rewriter, loc,
      columnMajorSource
          ? (rewriter.getAffineDimExpr(1).floorDiv(minorRepeats) *
                 (threadsAttr.getInt() / minorLanes) +
             rewriter.getAffineDimExpr(0).floorDiv(minorLanes)) * shape[0] +
                ((rewriter.getAffineDimExpr(1) % minorRepeats) * minorLanes +
                 rewriter.getAffineDimExpr(0) % minorLanes) * width
          : rewriter.getAffineDimExpr(0) * perThread +
                rewriter.getAffineDimExpr(1) * width,
      ValueRange{transferTid, chunk.getInductionVar()});
  scf::IfOp active;
  if (total % perThread != 0 || total / perThread < threadsAttr.getInt()) {
    Value limit = createIndexConstant(rewriter, loc, total);
    Value inBounds = rewriter.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ult, start, limit);
    active = rewriter.create<scf::IfOp>(loc, inBounds, false);
    rewriter.setInsertionPointToStart(&active.getThenRegion().front());
  }
  auto coordinates = [&](Value flat, int64_t reg = 0) {
    if (columnMajorSource) {
      // Same fastest-axis-first convention as LowerInfo's *_order fields.
      auto xy = UnflattenIndexToXY(rewriter.getAffineDimExpr(0),
                                  coordXY_t{0, 1}, coordXY_t{shape[0], shape[1]});
      return SmallVector<Value>{composeAccessIndex(rewriter, loc, xy[0], flat),
                                composeAccessIndex(rewriter, loc, xy[1], flat)};
    }
    if (pack > 1) {
      auto d = rewriter.getAffineDimExpr(0);
      // Each thread transfers a consecutive interval in the basic row-pack
      // layout. Optional K pairing later permutes its four-element chunks;
      // keep this producer ownership to preserve 128-bit GLOBAL loads.
      // Retain logical
      // coordinates here, so even an unexecuted packing pass is semantically
      // valid. The later pass folds the inverse permutation and widens stores.
      // width divides N*pack and is a multiple of pack; start is a multiple
      // of width. The packet cannot cross a packed row. Keep its shared base
      // explicit, avoiding hard-to-simplify floorDiv(start + reg) expressions.
      return SmallVector<Value>{
          composeAccessIndex(rewriter, loc, d.floorDiv(shape[1] * pack) * pack + reg % pack, flat),
          composeAccessIndex(rewriter, loc, d.floorDiv(pack) % shape[1] + reg / pack, flat)};
    }
    SmallVector<Value> indices(shape.size());
    int64_t stride = 1;
    for (int dim = shape.size() - 1; dim >= 0; --dim) {
      indices[dim] = composeAccessIndex(
          rewriter, loc,
          rewriter.getAffineDimExpr(0).floorDiv(stride) % shape[dim], flat);
      stride *= shape[dim];
    }
    return indices;
  };
  Value packet = [&]() {
    if (columnMajorSource) {
      auto at = coordinates(start);
      Value buffer = source;
      resolveViewAccess(rewriter, loc, buffer, at);
      return loadContiguousGlobalPacket(rewriter, loc, vectorType, buffer, at);
    }
    Value packet = rewriter.create<arith::ConstantOp>(
      loc, vectorType, rewriter.getZeroAttr(vectorType));
    if (cast<MemRefType>(getViewBuffer(source).getType()).isLastDimUnitStride()) {
      // A transfer contains pack rows by width/pack columns (one row for
      // ordinary copies). Bound GLOBAL loads independently of the thread's
      // transfer size and of LDS packing. In particular, scalar loads assembled
      // into a large vector can become an oversized, element-aligned LLVM load
      // that the backend scalarizes again. Explicit native-size packets avoid
      // relying on SLP and do not assume stronger alignment for external buffers
      // or offset views. Only exact elements of this row are accessed.
      int64_t columns = width / pack;
      int64_t limit = std::max<int64_t>(1, 128 / srcType.getElementTypeBitWidth());
      for (int64_t row = 0; row < pack; ++row) {
        for (int64_t col = 0; col < columns;) {
          int64_t count = 1;
          while (count * 2 <= std::min(limit, columns - col))
            count *= 2;
          auto at = coordinates(start, row);
          at.back() = composeAccessIndex(rewriter, loc,
              rewriter.getAffineDimExpr(0) + col, at.back());
          Value buffer = source;
          resolveViewAccess(rewriter, loc, buffer, at);
          auto loadType = VectorType::get({count}, srcType.getElementType());
          Value values = rewriter.create<vector::LoadOp>(loc, loadType, buffer, at);
          for (int64_t i = 0; i < count; ++i) {
            Value value = rewriter.create<vector::ExtractOp>(loc, values,
                ArrayRef<OpFoldResult>{rewriter.getIndexAttr(i)});
            packet = rewriter.create<vector::InsertOp>(loc, value, packet,
                ArrayRef<OpFoldResult>{rewriter.getIndexAttr((col + i) * pack + row)});
          }
          col += count;
        }
      }
      return packet;
    }
  // Static register positions within one transfer fragment; only the packet
  // grid is represented by an affine loop, just like computation fragments.
  for (int64_t reg = 0; reg < width; ++reg) {
    Value flat = composeAccessIndex(
        rewriter, loc, rewriter.getAffineDimExpr(0) + reg, start);
    auto indices = pack > 1 ? coordinates(start, reg) : coordinates(flat);
    Value buffer = source;
    resolveViewAccess(rewriter, loc, buffer, indices);
    Value scalar = rewriter.create<affine::AffineLoadOp>(loc, buffer, indices);
    packet = rewriter.create<vector::InsertOp>(
        loc, scalar, packet, ArrayRef<OpFoldResult>{rewriter.getIndexAttr(reg)});
  }
    return packet;
  }();
  auto converted = castFloatVectorElementType(
      packet, dstType.getElementType(), rewriter, loc);
  if (failed(converted))
    return rewriter.notifyMatchFailure(op, "unsupported global copy element conversion");
  auto indices = coordinates(start);
  Value buffer = destination;
  resolveViewAccess(rewriter, loc, buffer, indices);
  [&]() -> Value {
    // A masked/synchronous alternative shares its destination with the DMA
    // arm. Even a plain row may cross an XOR packet boundary. Keep logical
    // stores until the physical map can prove which elements stay adjacent.
    bool planned = owned && aliases.commonAttribute("weft.shared_plan");
    if (pack == 1 && !columnPacking && !columnMajorSource && !planned) {
      auto store = rewriter.create<vector::StoreOp>(loc, *converted, buffer, indices);
      markTiled(store, rewriter);
    } else {
      for (int64_t reg = 0; reg < width; ++reg) {
        // The transfer width divides the contiguous dimension and start is
        // width-aligned. Keep one row base so adjacent stores can coalesce
        // after applying the physical map, even on a partial tile.
        auto at = coordinates(start, reg);
        if (pack == 1) {
          Value &minor = columnMajorSource ? at.front() : at.back();
          minor = composeAccessIndex(rewriter, loc, rewriter.getAffineDimExpr(0) + reg, minor);
        }
        Value target = destination;
        resolveViewAccess(rewriter, loc, target, at);
        Value scalar = rewriter.create<vector::ExtractOp>(loc, *converted,
            ArrayRef<OpFoldResult>{rewriter.getIndexAttr(reg)});
        auto store = rewriter.create<memref::StoreOp>(loc, scalar, target, at);
        markTiled(store, rewriter);
      }
    }
    return {};
  }();
  rewriter.setInsertionPointAfter(chunk);
  if (!op->hasAttr("weft.explicit_wait")) {
    auto sync = rewriter.create<weft::SyncThreadsInBlockOp>(loc);
    markTiled(sync, rewriter);
  }
  if (op.hasValueResult())
    rewriter.replaceOp(op, result);
  else
    rewriter.eraseOp(op);
  return success();
}

// 处理整块/切片 copy，并保留写目标及返回目标的语义。
//   1. 解析 offset_map；旧式 ()->(rank) 是整块复制哨兵，不是实际偏移。
//   2. 必要时对较大一端建立 buffer_view，并调整切片的 block_repeat。
//   3. global->shared 走连续搬运；其他路径按 LowerInfo 取得源线程 tile。
//   4. vector 目标更新 SSA；memref 目标写线程暂存，再执行物理写回。
//   5. 若切片类型不同于 copy 结果类型，返回完整原目标，不能只返回切片。
// 旧式无结果 vector copy 只替换被新定义支配的后续使用，以保留 copy 前的读取。
class CopyOpTiling : public OpConversionPattern<weft::CopyOp> {
public:
  // 注册为允许有界递归的 pattern：一次改写删除一个旧 copy 且不创建新 copy，
  // 即使替换后续 vector 使用立即触发另一个 copy 重写，也会有限终止。
  explicit CopyOpTiling(MLIRContext *context) : OpConversionPattern(context) {
    // Updating a legacy vector destination can trigger legalization of the
    // next copy immediately. Each invocation erases one original copy and
    // creates none, so this recursion is bounded by the original IR.
    setHasBoundedRewriteRecursion();
  }
  LogicalResult matchAndRewrite(weft::CopyOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (isTiled(op))
      return failure();
    auto srcTy = dyn_cast<ShapedType>(op.getSrc().getType());
    auto dstTy = dyn_cast<ShapedType>(op.getDst().getType());
    auto global = [](ShapedType type) {
      auto memref = dyn_cast_if_present<MemRefType>(type);
      return memref && memref.getMemorySpaceAsInt() == 1;
    };
    if (!srcTy || !dstTy ||
        (!srcTy.hasStaticShape() && !global(srcTy)) ||
        (!dstTy.hasStaticShape() && !global(dstTy)))
      return rewriter.notifyMatchFailure(op, "copy expects static local block tiles");
    Value source = adaptor.getSrc();
    Value destination = adaptor.getDst();
    Value layoutValue = op.getSrc();
    bool naiveCopy = isGlobalToSharedCopy(op);
    std::optional<LowerInfo> info;
    if (!naiveCopy) {
      info = findLowerInfoForValue(layoutValue, op);
      if (!info) {
        layoutValue = op.getDst();
        info = findLowerInfoForValue(layoutValue, op);
      }
      if (!info)
        return rewriter.notifyMatchFailure(op, "missing copy layout");
    }
    auto loc = op.getLoc();
    // The legacy () -> (rank) map denotes a whole-buffer copy. Other maps
    // describe a slice on the larger side, as in the old copy lowering.
    bool sameShape = srcTy.getShape() == dstTy.getShape();
    auto map = op.getOffsetMap();
    // The mapped rank identifies the global side even when a tail tile is
    // larger than the entire tensor (e.g. S=1, BM=64).
    bool sourceSlice = !sameShape &&
        (srcTy.getRank() != dstTy.getRank()
             ? map.getNumResults() == srcTy.getRank()
             : srcTy.hasStaticShape() && dstTy.hasStaticShape()
                 ? srcTy.getNumElements() > dstTy.getNumElements()
                 : global(srcTy));
    auto copyShape = sourceSlice ? dstTy.getShape() : srcTy.getShape();
    if (llvm::any_of(copyShape, ShapedType::isDynamic))
      return rewriter.notifyMatchFailure(op, "copy requires a statically sized tile");
    bool sentinel = map.getNumInputs() == 0 && map.getNumResults() == 1 &&
        isa<AffineConstantExpr>(map.getResult(0)) &&
        cast<AffineConstantExpr>(map.getResult(0)).getValue() == dstTy.getRank();
    bool zeroMap = llvm::all_of(map.getResults(), [](AffineExpr e) {
      auto c = dyn_cast<AffineConstantExpr>(e);
      return c && c.getValue() == 0;
    });
    if (!sameShape || (!sentinel && !zeroMap)) {
      auto mappedType = sourceSlice ? srcTy : dstTy;
      if (!isa<MemRefType>(mappedType) ||
          map.getNumResults() != mappedType.getRank() ||
          map.getNumInputs() != adaptor.getMapOperands().size())
        return rewriter.notifyMatchFailure(op, "incompatible copy offset map");
      auto view = rewriter.create<weft::BufferViewOp>(loc,
          sourceSlice ? source : destination, adaptor.getMapOperands(), map, copyShape);
      markTiled(view, rewriter);
      if (sourceSlice)
        source = view;
      else
        destination = view;
      layoutValue = sourceSlice ? op.getDst() : op.getSrc();
    }
    auto enterMaskedScope = [&]() -> FailureOr<MaskedIOScopeOp> {
      if (!op.getMask())
        return MaskedIOScopeOp{};
      // Keep this IO's mask attached to its emitted accesses, even while
      // fragment lowering and view composition rewrite those accesses.
      Value global = naiveCopy ? source : destination;
      auto globalType = cast<MemRefType>(global.getType());
      SmallVector<Value> origin(globalType.getRank(),
          createIndexConstant(rewriter, loc, 0));
      Value root = global;
      resolveViewAccess(rewriter, loc, root, origin);
      auto argument = dyn_cast<BlockArgument>(root);
      auto kernel = op->getParentOfType<func::FuncOp>();
      if (!argument || argument.getOwner() != &kernel.getBody().front() || origin.size() < 2)
        return rewriter.notifyMatchFailure(op, "masked copy requires a resolved global argument");
      auto scope = rewriter.create<MaskedIOScopeOp>(loc, root, adaptor.getMask(),
          origin[origin.size() - 2], origin.back(), adaptor.getOther());
      Block &body = scope.getBody().emplaceBlock();
      rewriter.setInsertionPointToStart(&body);
      auto end = rewriter.create<EndOp>(loc);
      rewriter.setInsertionPoint(end);
      return scope;
    };
    if (naiveCopy) {
      if (failed(enterMaskedScope()))
        return failure();
      return lowerGlobalToSharedCopy(op, source, destination, adaptor.getDst(),
                                     copyShape, rewriter);
    }
    if (!sameShape && failed(setCopyTileShape(*info, copyShape)))
      return rewriter.notifyMatchFailure(op, "copy slice must cover complete layout tiles");

    // Stage uncoalesced register -> global stores through a bank-conflict-free
    // shared memory buffer so each warp emits 128-bit coalesced global stores:
    //   1) Row-major NVIDIA epilogue stores (e.g. MMA C/D 16B/row layout).
    //   2) Column-major (unit-stride dim 0) unmasked global stores on DCU and
    //      NVIDIA, transposed in LDS so packets read/write along dim 0.
    bool stageGlobalStore = false;
    bool stageColMajor = false;
    unsigned stageUnitAxis = 0;
    int64_t stagePaddedMinor = 0;
    int64_t stageVecWidth = 0;
    int64_t stageThreads = 0;
    if (s_hw && !isa<VectorType>(dstTy) &&
        cast<MemRefType>(dstTy).getMemorySpaceAsInt() == int(weftMs::Global) &&
        copyShape.size() == 2 && copyShape[0] > 0 && copyShape[1] > 0 &&
        dstTy.getElementType().isIntOrFloat()) {
      unsigned dstBits = dstTy.getElementTypeBitWidth();
      auto kernel = op->getParentOfType<func::FuncOp>();
      auto threadsAttr = kernel ? kernel->getAttrOfType<IntegerAttr>("thread_num") : IntegerAttr{};
      if ((dstBits == 8 || dstBits == 16 || dstBits == 32) &&
          threadsAttr && threadsAttr.getInt() > 0) {
        int64_t elemBytes = dstBits / 8;
        int64_t vecWidth = 16 / elemBytes;
        int64_t threads = threadsAttr.getInt();
        int64_t budget = 65536;
        if (auto budgetAttr = kernel->getAttrOfType<IntegerAttr>("weft.shm_max_budget"))
          budget = budgetAttr.getInt();

        auto copyStrides = getGlobalCopyStrides(destination);
        bool isColMajorGlobal =
            copyStrides && (*copyStrides)[0] == 1 && (*copyStrides)[1] != 1;
        bool inLoop = op->getParentOfType<affine::AffineForOp>() ||
                      op->getParentOfType<scf::ForOp>();
        if (isColMajorGlobal && !op.getMask() &&
            (s_hw->getKind() == HW_KIND_DCU || s_hw->getKind() == HW_KIND_NVIDIA)) {
          Value root = destination;
          unsigned unitAxis = 0;
          while (true) {
            if (auto view = root.getDefiningOp<weft::BufferViewOp>()) {
              unitAxis += view.getSourceType().getRank() - view.getViewType().getRank();
              root = view.getSource();
            } else if (auto tr = root.getDefiningOp<memref::TransposeOp>()) {
              unitAxis = cast<AffineDimExpr>(
                  tr.getPermutation().getResult(unitAxis)).getPosition();
              root = tr.getIn();
            } else {
              break;
            }
          }
          auto rootTy = cast<MemRefType>(root.getType());
          SmallVector<int64_t> rootStrides;
          int64_t rootOffset = 0;
          bool validRoot = succeeded(rootTy.getStridesAndOffset(rootStrides, rootOffset)) &&
                           unitAxis < rootStrides.size() && rootStrides[unitAxis] == 1;
          int64_t packetsPerCol = copyShape[0] / vecWidth;
          int64_t totalPackets = copyShape[1] * packetsPerCol;
          if (validRoot && copyShape[0] % vecWidth == 0 &&
              totalPackets >= threads && totalPackets % threads == 0) {
            int64_t pad = ((copyShape[0] * elemBytes) % 128 == 0) ? vecWidth : 0;
            int64_t paddedRows = copyShape[0] + pad;
            int64_t stageBytes = copyShape[1] * paddedRows * elemBytes;
            if (stageBytes > budget && pad > 0) {
              paddedRows = copyShape[0];
              stageBytes = copyShape[1] * paddedRows * elemBytes;
            }
            if (stageBytes <= budget) {
              stageGlobalStore = true;
              stageColMajor = true;
              stageUnitAxis = unitAxis;
              stagePaddedMinor = paddedRows;
              stageVecWidth = vecWidth;
              stageThreads = threads;
            }
          }
        } else if (s_hw->getKind() == HW_KIND_NVIDIA && !inLoop &&
                   cast<MemRefType>(getViewBuffer(destination).getType()).isLastDimUnitStride()) {
          int64_t warpRowBytes = info->get_warp_widths()[1] * elemBytes;
          int64_t totalPackets = (copyShape[0] * copyShape[1]) / vecWidth;
          if (warpRowBytes < 128 && copyShape[1] % vecWidth == 0 &&
              totalPackets >= threads && totalPackets % threads == 0) {
            int64_t pad = ((copyShape[1] * elemBytes) % 128 == 0) ? vecWidth : 0;
            int64_t paddedCols = copyShape[1] + pad;
            int64_t stageBytes = copyShape[0] * paddedCols * elemBytes;
            if (stageBytes > budget && pad > 0) {
              paddedCols = copyShape[1];
              stageBytes = copyShape[0] * paddedCols * elemBytes;
            }
            if (stageBytes <= budget) {
              stageGlobalStore = true;
              stagePaddedMinor = paddedCols;
              stageVecWidth = vecWidth;
              stageThreads = threads;
            }
          }
        }
      }
    }

    if (!stageGlobalStore) {
      if (failed(enterMaskedScope()))
        return failure();
    }
    auto tileTy = getFullThreadTileType(layoutValue, *info);
    if (failed(tileTy))
      return failure();
    auto sourceTileTy = VectorType::get(tileTy->getShape(), srcTy.getElementType());
    Value tile = toThreadTile(source, sourceTileTy, *info, rewriter, loc);
    auto converted = castFloatVectorElementType(tile, dstTy.getElementType(), rewriter, loc, &*info);
    if (failed(converted))
      return rewriter.notifyMatchFailure(op, "unsupported copy element conversion");
    if (srcTy.getElementType() == dstTy.getElementType()) {
      auto resultType = VectorType::get(tileTy->getShape(), dstTy.getElementType());
      converted = mapFragments(rewriter, loc, resultType,
          getFragmentShape(tileTy->getShape(), *info),
          [&](ArrayRef<Value> origins, VectorType fragmentType) {
            return transferFragment(rewriter, loc, tile, fragmentType, origins);
          });
    }
    if (isa<VectorType>(dstTy)) {
      if (!sameShape)
        return rewriter.notifyMatchFailure(op, "vector destination requires a whole-tile copy");
      Value block = fromThreadTile(*converted, dstTy, *info, rewriter, loc);
      if (op.hasValueResult()) {
        rewriter.replaceOp(op, block);
      } else {
        // Legacy vector destinations denote an update to subsequent uses in
        // this iteration. Replace only dominated block-tile uses, including
        // yields, while retaining pre-copy reads and loop initial values.
        DominanceInfo dominance(op->getParentOfType<func::FuncOp>());
        // Conditional replacement is unavailable in conversion rollback mode.
        // These same-type operand edits can be tracked and rolled back in place.
        for (OpOperand &use : llvm::make_early_inc_range(op.getDst().getUses())) {
          if (use.getOwner() != op &&
              dominance.properlyDominates(block.getDefiningOp(), use.getOwner()))
            rewriter.modifyOpInPlace(use.getOwner(), [&] { use.set(block); });
        }
        rewriter.eraseOp(op);
      }
      return success();
    }
    Value block;
    if (stageGlobalStore) {
      auto elemTy = dstTy.getElementType();
      int64_t elemBytes = elemTy.getIntOrFloatBitWidth() / 8;
      SmallVector<int64_t, 2> scratchShape = stageColMajor
          ? SmallVector<int64_t, 2>{copyShape[1], stagePaddedMinor}
          : SmallVector<int64_t, 2>{copyShape[0], stagePaddedMinor};
      auto scratchType = MemRefType::get(scratchShape, elemTy,
          AffineMap{}, rewriter.getI64IntegerAttr(int(weftMs::Shared)));
      auto scratch = rewriter.create<memref::AllocOp>(
          loc, scratchType, rewriter.getI64IntegerAttr(16));
      markTiled(scratch, rewriter);
      scratch->setAttr("weft.output_stage", rewriter.getUnitAttr());
      auto logicalBlockType = stageColMajor
          ? MemRefType::get(copyShape, elemTy, AffineMap{},
                            rewriter.getI64IntegerAttr(int(weftMs::Shared)))
          : scratchType;
      block = fromThreadTile(*converted, logicalBlockType, *info, rewriter, loc);
      writeBackBlockTile(block, scratch, *info, rewriter, loc,
                         /*transposeDst=*/stageColMajor);

      auto scopeOrErr = enterMaskedScope();
      if (failed(scopeOrErr))
        return failure();
      MaskedIOScopeOp scope = *scopeOrErr;

      int64_t outerExtent = stageColMajor ? copyShape[1] : copyShape[0];
      int64_t innerExtent = stageColMajor ? copyShape[0] : copyShape[1];
      int64_t packetsPerLine = innerExtent / stageVecWidth;
      int64_t totalPackets = outerExtent * packetsPerLine;
      int64_t rounds = totalPackets / stageThreads;
      Value tid = findThreadIdxOp(op, rewriter);
      int64_t originAlign = tileOriginAlignment(destination).guaranteed;
      int64_t lineAlign = elemBytes;
      if (stageColMajor) {
        auto copyStrides = getGlobalCopyStrides(destination);
        int64_t colStride = copyStrides ? (*copyStrides)[1] : ShapedType::kDynamic;
        if (!ShapedType::isDynamic(colStride) && colStride > 0)
          lineAlign = std::gcd<int64_t>(16, colStride * elemBytes);
        else if (int64_t dynAlign = staticDynamicStrideAlignment(destination);
                 dynAlign >= elemBytes)
          lineAlign = std::gcd<int64_t>(16, dynAlign);
      } else {
        Value rootVal = getViewBuffer(destination);
        auto rootTy = cast<MemRefType>(rootVal.getType());
        SmallVector<int64_t> rootStrides;
        int64_t rootOffset = 0;
        if (succeeded(rootTy.getStridesAndOffset(rootStrides, rootOffset)) &&
            rootStrides.size() >= 2) {
          int64_t rowStride = rootStrides[rootStrides.size() - 2];
          if (!ShapedType::isDynamic(rowStride) && rowStride > 0)
            lineAlign = std::gcd<int64_t>(16, rowStride * elemBytes);
        }
      }
      int64_t provenAlign = std::gcd<int64_t>(
          originAlign, std::gcd<int64_t>(lineAlign, stageVecWidth * elemBytes));
      auto vecTy = VectorType::get({stageVecWidth}, elemTy);
      auto loop = rewriter.create<affine::AffineForOp>(loc, 0, rounds, 1);
      markTiled(loop, rewriter);
      loop->setAttr("weft.loopUnrollFull", rewriter.getBoolAttr(true));
      {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToStart(loop.getBody());
        Value r = loop.getInductionVar();
        auto d0 = rewriter.getAffineDimExpr(0);
        auto d1 = rewriter.getAffineDimExpr(1);
        AffineExpr pkt = d0 * stageThreads + d1;
        Value outerIdx = composeAccessIndex(rewriter, loc,
            AffineMap::get(2, 0, pkt.floorDiv(packetsPerLine), rewriter.getContext()),
            {r, tid});
        Value innerIdx = composeAccessIndex(rewriter, loc,
            AffineMap::get(2, 0, (pkt % packetsPerLine) * stageVecWidth, rewriter.getContext()),
            {r, tid});
        auto vload = rewriter.create<vector::LoadOp>(
            loc, vecTy, scratch, ValueRange{outerIdx, innerIdx});
        vload->setAttr("weft.alignment", rewriter.getI64IntegerAttr(16));
        markTiled(vload, rewriter);
        if (stageColMajor) {
          SmallVector<Value> resolvedIndices{innerIdx, outerIdx};
          Value root = destination;
          resolveViewAccess(rewriter, loc, root, resolvedIndices);
          auto resolvedRootTy = cast<MemRefType>(root.getType());
          SmallVector<OpFoldResult> subOffsets(resolvedIndices.begin(),
                                               resolvedIndices.end());
          SmallVector<OpFoldResult> subSizes(resolvedRootTy.getRank(),
                                             rewriter.getIndexAttr(1));
          subSizes[stageUnitAxis] = rewriter.getIndexAttr(stageVecWidth);
          SmallVector<OpFoldResult> subStrides(resolvedRootTy.getRank(),
                                               rewriter.getIndexAttr(1));
          auto subviewType = MemRefType::get(
              {stageVecWidth}, elemTy,
              StridedLayoutAttr::get(rewriter.getContext(),
                                     ShapedType::kDynamic, {1}),
              resolvedRootTy.getMemorySpace());
          Value slice = rewriter.create<memref::SubViewOp>(
              loc, subviewType, root, subOffsets, subSizes, subStrides);
          markTiled(slice.getDefiningOp(), rewriter);
          Value zero = createIndexConstant(rewriter, loc, 0);
          auto vstore = rewriter.create<vector::StoreOp>(
              loc, vload.getResult(), slice, ValueRange{zero});
          vstore->setAttr("weft.alignment", rewriter.getI64IntegerAttr(provenAlign));
          markTiled(vstore, rewriter);
        } else {
          auto vstore = rewriter.create<vector::StoreOp>(
              loc, vload.getResult(), destination, ValueRange{outerIdx, innerIdx});
          if (provenAlign > elemBytes)
            vstore->setAttr("weft.alignment", rewriter.getI64IntegerAttr(provenAlign));
          markTiled(vstore, rewriter);
        }
      }
      if (scope)
        rewriter.setInsertionPointAfter(scope);
      if (stageColMajor) {
        auto barrier = rewriter.create<gpu::BarrierOp>(loc);
        markTiled(barrier, rewriter);
      }
    } else {
      block = fromThreadTile(*converted, destination.getType(), *info, rewriter, loc);
      writeBackBlockTile(block, destination, *info, rewriter, loc);
    }
    if (op.hasValueResult()) {
      auto destinationSpace = cast<MemRefType>(dstTy).getMemorySpaceAsInt();
      if (destinationSpace == int(weftMs::Shared) ||
          destinationSpace == int(weftMs::Global) ||
          block.getType() != op.getValueResult().getType()) {
        // The FromThreadTile above represents only the copied slice. Its
        // writeback has updated the original destination in place, so the
        // copy result aliases that complete block-level memref. Do not tile
        // the enclosing buffer: it may be a rank-4 global tensor, and the
        // slice layout says nothing about elements outside this block's tile.
        // Whole physical copies also return the destination, not the source
        // register snapshot: readers use their own layouts and observe later
        // writes through either alias, without an extra layout scratch buffer.
        block = adaptor.getDst();
      }
      rewriter.replaceOp(op, block);
    } else {
      rewriter.eraseOp(op);
    }
    return success();
  }
};

// 识别 copy_to_reg 的整块形式：源和结果 shape 相同，offset_map 为 ()->(rank)。
// 这种形式的 vector 仍表示逻辑 block tile，不能误认为已经是线程寄存器片段。
static bool isWholeTileCopyToReg(weft::CopyToRegOp op) {
  auto src = cast<MemRefType>(op.getSrc().getType());
  auto dst = cast<VectorType>(op.getResult().getType());
  auto map = op.getOffsetMap();
  return src.getShape() == dst.getShape() && map.getNumInputs() == 0 &&
         map.getNumResults() == 1 &&
         map.getResult(0) == getAffineConstantExpr(src.getRank(), op.getContext());
}

// A rank sentinel denotes a whole block tile (used by pipeline prologue and
// epilogue). Other maps specify one thread's contiguous slice.
// copy_to_reg 分两种语义：整块形式使用 LowerInfo 缩成线程 tile，再桥接回
// 原 block vector；显式偏移形式已经描述一个线程的连续切片，直接建 view。
// 后者不附 tile_layout，后续要求切片与线程形状一致，按局部索引读取即可。
class CopyToRegOpTiling : public OpConversionPattern<weft::CopyToRegOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(weft::CopyToRegOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (isTiled(op))
      return failure();
    auto srcType = cast<MemRefType>(op.getSrc().getType());
    auto resultType = cast<VectorType>(op.getResult().getType());
    if (isWholeTileCopyToReg(op)) {
      auto info = findLowerInfoForValue(op.getSrc(), op);
      if (!info)
        info = findLowerInfoForValue(op.getResult(), op);
      if (!info)
        return rewriter.notifyMatchFailure(op, "missing whole-tile copy_to_reg layout");
      auto tileType = getFullThreadTileType(op.getSrc(), *info);
      if (failed(tileType))
        return failure();
      Value tile = toThreadTile(adaptor.getSrc(), *tileType, *info,
                                rewriter, op.getLoc());
      auto converted = castFloatVectorElementType(
          tile, resultType.getElementType(), rewriter, op.getLoc(), &*info);
      if (failed(converted))
        return failure();
      rewriter.replaceOp(op, fromThreadTile(*converted, resultType, *info,
                                            rewriter, op.getLoc()));
      return success();
    }
    if (op.getOffsetMap().getNumResults() != srcType.getRank() ||
        op.getOffsetMap().getNumInputs() != adaptor.getMapOperands().size())
      return rewriter.notifyMatchFailure(op, "incompatible copy_to_reg offset map");
    auto view = rewriter.create<weft::BufferViewOp>(op.getLoc(), adaptor.getSrc(),
        adaptor.getMapOperands(), op.getOffsetMap(), resultType.getShape());
    markTiled(view, rewriter);
    auto tileType = VectorType::get(resultType.getShape(), srcType.getElementType());
    auto tile = rewriter.create<weft::ToThreadTileOp>(op.getLoc(), tileType, view);
    markTiled(tile, rewriter);
    auto converted = castFloatVectorElementType(tile, resultType.getElementType(), rewriter, op.getLoc());
    if (failed(converted))
      return failure();
    auto block = rewriter.create<weft::FromThreadTileOp>(op.getLoc(), resultType, *converted);
    markTiled(block, rewriter);
    rewriter.replaceOp(op, block.getResult());
    return success();
  }
};

// 布局转换的回读 emitter：以目标 LowerInfo 把线程下标映射到共享 scratch，
// 读回标量并组装新的线程 vector；生产者在 scratch 中使用的是源布局地址。
struct LayoutReadBackElement {
  OpBuilder &rewriter;
  Location loc;
  LowerInfo &info;
  Value tid;
  Value scratch;
  // 从共享中转矩阵读取目标线程应持有的一个元素，返回更新后的 vector。
  Value emit(ArrayRef<Value> ivs, Value output) {
    auto indices = buildMappedAccessIndices(rewriter, loc, info, tid, ivs, ivs.size());
    auto scratchTy = cast<MemRefType>(scratch.getType());
    for (unsigned dim = 0; dim < scratchTy.getRank(); ++dim)
      if (scratchTy.getDimSize(dim) == 1)
        indices[dim] = createIndexConstant(rewriter, loc, 0);
    Value scalar = rewriter.create<affine::AffineLoadOp>(loc, scratch, indices);
    return scalar;
  }
};

// Verify a serialized shuffle against the complete lane/register ownership
// maps. A hand-edited or stale recipe must never silently permute logical data.
static bool validFragmentShufflePlan(Operation *op, VectorType tile, ShapedType block,
    LowerInfo from, LowerInfo to, DictionaryAttr plan) {
  if (!plan) return true;
  auto kernel = op->getParentOfType<func::FuncOp>();
  auto threads = kernel ? kernel->getAttrOfType<IntegerAttr>("thread_num") : IntegerAttr{};
  if (!threads || threads.getInt() <= 0 || tile.getNumElements() > 262144 / threads.getInt())
    return false;
  auto source = effectiveThreadTileMap(from, block, tile, op->getContext());
  auto target = effectiveThreadTileMap(to, block, tile, op->getContext());
  auto masks = plan.getAs<DenseI64ArrayAttr>("xor_masks");
  int64_t registers = plan.getAs<IntegerAttr>("registers").getInt();
  auto coordinate = [&](AffineMap map, int64_t tid, int64_t row, int64_t col) {
    SmallVector<Attribute> values, result;
    for (int64_t n : {tid, row, col})
      values.push_back(IntegerAttr::get(IndexType::get(op->getContext()), n));
    if (failed(map.constantFold(values, result))) result.clear();
    return result;
  };
  for (int64_t tid = 0; tid < threads.getInt(); ++tid)
    for (int64_t row = 0; row < tile.getDimSize(0); ++row)
      for (int64_t col = 0; col < tile.getDimSize(1); ++col) {
        int64_t lane = tid, reg = col % registers;
        for (int stage = masks.size() - 1; stage >= 0; --stage) {
          int64_t bit = int64_t(1) << stage, mask = masks[stage];
          if (bool(lane & mask) != bool(reg & bit)) { lane ^= mask; reg ^= bit; }
        }
        auto expected = coordinate(target, tid, row, col);
        auto actual = coordinate(source, lane, row, col / registers * registers + reg);
        if (expected.empty() || expected != actual) return false;
      }
  return true;
}

static Value lowerFragmentLayout(Operation *op, OpBuilder &rewriter, Value source,
    ShapedType blockTy, VectorType toTy, LowerInfo fromInfo, LowerInfo toInfo,
    DictionaryAttr plan) {
    auto loc = op->getLoc();
    if (auto splat = getStaticSplatValue(source);
        splat && splat->getType() == toTy.getElementType()) {
      return rewriter.create<arith::ConstantOp>(
          loc, toTy, DenseElementsAttr::get(toTy, *splat));
    }
    // Do not trust a stale or hand-written plan without checking the complete
    // source/target mapping. Unsupported conversions keep the shared path.
    if (plan) {
      auto masks = plan.getAs<DenseI64ArrayAttr>("xor_masks");
      int64_t registers = plan.getAs<IntegerAttr>("registers").getInt();
      Value tid = findThreadIdxOp(op, rewriter);
      Value lane = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI32Type(), tid);
      Value zero = rewriter.create<arith::ConstantIntOp>(loc, 0, 32);
      Value width = rewriter.create<arith::ConstantIntOp>(loc,
          plan.getAs<IntegerAttr>("width").getInt(), 32);
      SmallVector<Value> offsets, bits;
      for (int64_t mask : masks.asArrayRef()) {
        Value offset = rewriter.create<arith::ConstantIntOp>(loc, mask, 32);
        offsets.push_back(offset);
        Value bit = rewriter.create<arith::AndIOp>(loc, lane, offset);
        bits.push_back(rewriter.create<arith::CmpIOp>(loc,
            arith::CmpIPredicate::ne, bit, zero));
      }
      Value result = mapFragments(rewriter, loc, toTy, {1, registers},
          [&](ArrayRef<Value> origins, VectorType fragmentType) -> Value {
        Value fragment = transferFragment(rewriter, loc, source, fragmentType, origins);
        SmallVector<Value> values;
        for (int64_t reg = 0; reg < registers; ++reg)
          values.push_back(rewriter.create<vector::ExtractOp>(loc, fragment,
              ArrayRef<int64_t>{0, reg}));
        for (auto [stage, offset] : llvm::enumerate(offsets)) {
          int64_t registerBit = int64_t(1) << stage;
          for (int64_t lo = 0; lo < registers; ++lo) {
            if (lo & registerBit)
              continue;
            int64_t hi = lo | registerBit;
            Value send = rewriter.create<arith::SelectOp>(loc, bits[stage],
                                                        values[lo], values[hi]);
            auto shuffle = rewriter.create<gpu::ShuffleOp>(loc, send, offset,
                                                           width, gpu::ShuffleMode::XOR);
            shuffle->setAttr("weft.layout_role", rewriter.getStringAttr("wmmaC"));
            Value received = shuffle.getResult(0);
            Value low = rewriter.create<arith::SelectOp>(loc, bits[stage],
                                                       received, values[lo]);
            Value high = rewriter.create<arith::SelectOp>(loc, bits[stage],
                                                        values[hi], received);
            values[lo] = low;
            values[hi] = high;
          }
        }
        for (int64_t reg = 0; reg < registers; ++reg)
          fragment = rewriter.create<vector::InsertOp>(loc, values[reg], fragment,
                                                       ArrayRef<int64_t>{0, reg});
        return fragment;
      });
      return result;
    }
    auto scratchTy = MemRefType::get(blockTy.getShape(), blockTy.getElementType(),
        AffineMap{}, rewriter.getI64IntegerAttr(int(weftMs::Shared)));
    auto scratch = rewriter.create<memref::AllocOp>(
        loc, scratchTy, rewriter.getI64IntegerAttr(16));
    markTiled(scratch, rewriter);
    // Plan a 1D packed + swizzled physical layout on the scratch buffer so
    // PackSharedMemory coalesces consecutive scalar LDS loads/stores into
    // vector ds_read/ds_write packets and avoids 32-way bank conflicts.
    if (scratchTy.getRank() == 2 && scratchTy.hasStaticShape() &&
        scratchTy.getDimSize(0) > 0 && scratchTy.getDimSize(1) > 0 &&
        scratchTy.getElementType().isIntOrFloat() &&
        scratchTy.getElementTypeBitWidth() % 8 == 0 &&
        scratchTy.getElementTypeBitWidth() <= 32) {
      auto toFrag = getFragmentShape(toTy.getShape(), toInfo);
      int64_t packAxis = (toFrag.size() == 2 && toFrag[0] > toFrag[1]) ? 1 : 0;
      scratch->setAttr("weft.shared_pack", rewriter.getI64IntegerAttr(1));
      scratch->setAttr("weft.shared_pack_axis", rewriter.getI64IntegerAttr(packAxis));
      scratch->setAttr("weft.shared_plan", rewriter.getUnitAttr());
      int64_t elemBytes = scratchTy.getElementTypeBitWidth() / 8;
      int64_t minorExtent = packAxis == 1 ? scratchTy.getDimSize(0) : scratchTy.getDimSize(1);
      int64_t majorExtent = packAxis == 1 ? scratchTy.getDimSize(1) : scratchTy.getDimSize(0);
      int64_t packetElems = std::min<int64_t>(
          16 / elemBytes, std::max<int64_t>(1, packAxis == 1 ? toFrag[0] : toFrag[1]));
      uint64_t rowBytes = static_cast<uint64_t>(minorExtent * elemBytes);
      uint64_t packetBytes = static_cast<uint64_t>(packetElems * elemBytes);
      if (rowBytes >= 128 && llvm::isPowerOf2_64(rowBytes) &&
          llvm::isPowerOf2_64(static_cast<uint64_t>(majorExtent)) &&
          llvm::isPowerOf2_64(packetBytes) && packetBytes >= 4 && packetBytes < 128) {
        unsigned srcBit = llvm::Log2_64(rowBytes);
        unsigned totalBits = llvm::Log2_64(rowBytes * static_cast<uint64_t>(majorExtent));
        unsigned dstBit = llvm::Log2_64(packetBytes);
        SmallVector<int64_t, 8> swizzles;
        for (; srcBit < totalBits && dstBit < 7; ++srcBit, ++dstBit) {
          swizzles.push_back(srcBit);
          swizzles.push_back(dstBit);
        }
        if (!swizzles.empty())
          scratch->setAttr("weft.shared_swizzles",
                           rewriter.getDenseI64ArrayAttr(swizzles));
      }
    }
    Value tid = findThreadIdxOp(op, rewriter);
    Value sourceBlock = fromThreadTile(source, blockTy, fromInfo, rewriter, loc);
    // Reuse the same leader selection and shared-memory barrier as other
    // writebacks; replicated source layouts must not race on scratch stores.
    writeBackBlockTile(sourceBlock, scratch, fromInfo, rewriter, loc);
    Value initial = rewriter.create<arith::ConstantOp>(loc, toTy,
        cast<TypedAttr>(rewriter.getZeroAttr(toTy)));
    LayoutReadBackElement element{rewriter, loc, toInfo, tid, scratch};
    Value result = FragmentTileLoopNest(rewriter, loc, toTy.getShape(), {"tiled", "layout_fragment"},
        getFragmentShape(toTy.getShape(), toInfo)).emit(initial, element);
    // No thread may reuse scratch until all threads have completed their reads.
    auto readSync = rewriter.create<weft::SyncThreadsInBlockOp>(loc);
    markTiled(readSync, rewriter);
    return result;
}

// 落实显式布局转换：已验证的 WMMA C 计划使用寄存器 shuffle；其余转换
// 按 fromInfo 取源寄存器 -> 按源坐标写 shared scratch ->
// 同步 -> 按 toInfo 坐标读成新寄存器 vector -> 再同步 -> FromThreadTile。
// 第一次同步由 writeBackBlockTile 生成，第二次保护 scratch 不被过早复用。
// 转换改变的是线程/lane 对元素的持有关系，矩阵的逻辑值和 block 类型保持不变。
class ConvertLayoutOpTiling : public OpConversionPattern<weft::ConvertLayoutOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(weft::ConvertLayoutOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (isTiled(op))
      return failure();
    auto it = convertLayoutInfo.find(op);
    if (it == convertLayoutInfo.end() || op->getNumResults() != 1)
      return rewriter.notifyMatchFailure(op, "missing source/destination layouts");
    auto [fromInfo, toInfo] = it->second;
    auto fromTy = getFullThreadTileType(op.getMemref(), fromInfo);
    auto toTy = getFullThreadTileType(op->getResult(0), toInfo);
    if (failed(fromTy) || failed(toTy))
      return failure();
    auto blockTy = cast<ShapedType>(op.getMemref().getType());
    auto loc = op.getLoc();
    if (auto splat = getStaticSplatValue(adaptor.getMemref());
        splat && splat->getType() == toTy->getElementType()) {
      Value constant = rewriter.create<arith::ConstantOp>(
          loc, *toTy, DenseElementsAttr::get(*toTy, *splat));
      rewriter.replaceOp(op, fromThreadTile(constant, op->getResult(0).getType(),
                                            toInfo, rewriter, loc));
      return success();
    }
    Value source;
    if (auto fromOp = adaptor.getMemref().getDefiningOp<weft::FromThreadTileOp>()) {
      if (auto actualTy = dyn_cast<VectorType>(fromOp.getThreadTile().getType())) {
        if (auto actualInfo = readTileLayout(fromOp.getResult(), fromOp->getAttrDictionary())) {
          auto kernel = op->getParentOfType<func::FuncOp>();
          auto threads = kernel ? kernel->getAttrOfType<IntegerAttr>("thread_num") : IntegerAttr{};
          bool matchesRecorded = threads && actualTy == *fromTy &&
              sameThreadTileCoordinates(
                  effectiveThreadTileMap(*actualInfo, blockTy, actualTy, op.getContext()),
                  effectiveThreadTileMap(fromInfo, blockTy, *fromTy, op.getContext()),
                  actualTy, threads.getInt());
          if (!matchesRecorded) {
            fromInfo = *actualInfo;
            fromTy = actualTy;
            source = fromOp.getThreadTile();
          }
        }
      }
    }
    if (!source)
      source = toThreadTile(adaptor.getMemref(), *fromTy, fromInfo, rewriter, loc);
    // Layout descriptors are not canonical: changing the order of a singleton
    // register axis, for example, changes no element's owner or register index.
    // Compare the composed logical-coordinate maps, not descriptor fields or
    // vector shapes alone. This also covers computed tiles typed as shared
    // memrefs: their FromThreadTile bridge is still a register SSA value.
    int64_t fromActiveWarps =
        flat_size(fromInfo.get_block_layout()) * fromInfo.warpIdDivisor;
    int64_t toActiveWarps =
        flat_size(toInfo.get_block_layout()) * toInfo.warpIdDivisor;
    bool crossesActiveWarpDomain = fromActiveWarps < toActiveWarps;
    if (!crossesActiveWarpDomain && *fromTy == *toTy && sameThreadTileCoordinates(
        effectiveThreadTileMap(fromInfo, blockTy, *fromTy, op.getContext()),
        effectiveThreadTileMap(toInfo, blockTy, *toTy, op.getContext()),
        *fromTy, op->getParentOfType<func::FuncOp>()
                     ->getAttrOfType<IntegerAttr>("thread_num").getInt())) {
      rewriter.replaceOp(op, fromThreadTile(source, op->getResult(0).getType(),
                                            toInfo, rewriter, loc));
      return success();
    }
    auto plan = op->getAttrOfType<DictionaryAttr>("weft.shuffle_plan");
    if (!plan || plan != getWmmaShufflePlan(op) || *fromTy != *toTy ||
        !validFragmentShufflePlan(op, *toTy, blockTy, fromInfo, toInfo, plan))
      plan = {};
    Value result;
    if (emitTypedFragments) {
      Value converted = rewriter.create<ConvertLayoutFragOp>(loc, localFragmentType(*toTy),
          packFragment(rewriter, loc, source, localFragmentType(*fromTy)),
          TypeAttr::get(blockTy), tileLayoutAttrs(fromInfo, rewriter),
          tileLayoutAttrs(toInfo, rewriter), plan);
      result = unpackFragment(rewriter, loc, converted);
    } else {
      result = lowerFragmentLayout(op, rewriter, source, blockTy, *toTy,
                                   fromInfo, toInfo, plan);
    }
    rewriter.replaceOp(op, fromThreadTile(result, op->getResult(0).getType(),
                                        toInfo, rewriter, loc));
    return success();
  }
};

/// Scalar block bodies use thread memrefs for memory accesses and block
/// coordinates for arithmetic on the original region IVs. IRMapping below is
/// local to cloning this region; it never records replacements across patterns.
// 把 weft.block 的标量 region 分配给线程执行。
// 先收集读写 buffer 的 LowerInfo，选择一个输出线程形状作为局部循环范围。
// 特别区分两套坐标：region 参数参与标量计算时用 block 坐标；
// 线程私有 memref 的 load/store 使用局部 iv（单例轴为 0）。
// 当前仅支持平直 region 和受限的投影访问；嵌套 region、未知副作用、
// 需要跨分布轴置换的访问会失败。所有写过的 buffer 最后显式写回。
class BlockOpTiling : public OpConversionPattern<weft::BlockOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(weft::BlockOp op, OpAdaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (isTiled(op))
      return failure();
    struct Buffer {
      Value original;
      LowerInfo info;
      VectorType type;
      Value tile;
      bool written;
    };
    SmallVector<Buffer, 4> buffers;
    Block *body = op.getBody();
    auto addBuffer = [&](Value value, bool written) -> LogicalResult {
      for (auto &buffer : buffers) {
        if (buffer.original == value) {
          buffer.written |= written;
          return success();
        }
      }
      auto info = findLowerInfoForValue(value, op);
      if (!info)
        return failure();
      auto type = getFullThreadTileType(value, *info);
      if (failed(type))
        return failure();
      buffers.push_back({value, *info, *type, {}, written});
      return success();
    };
    for (Operation &child : body->without_terminator()) {
      if (child.getNumRegions())
        return rewriter.notifyMatchFailure(op, "nested block regions are unsupported");
      AffineMap map;
      ValueRange operands;
      if (auto load = dyn_cast<affine::AffineLoadOp>(child)) {
        if (failed(addBuffer(load.getMemref(), false)))
          return rewriter.notifyMatchFailure(op, "missing block input layout");
        map = load.getAffineMap();
        operands = load.getMapOperands();
      } else if (auto store = dyn_cast<affine::AffineStoreOp>(child)) {
        if (failed(addBuffer(store.getMemref(), true)))
          return rewriter.notifyMatchFailure(op, "missing block output layout");
        map = store.getAffineMap();
        operands = store.getMapOperands();
      } else if (!isMemoryEffectFree(&child)) {
        return rewriter.notifyMatchFailure(op, "unsupported side effect in scalar block");
      }
      if (map) {
        if (!map.isProjectedPermutation(/*allowZeroInResults=*/true) ||
            llvm::any_of(operands, [&](Value v) {
              auto arg = dyn_cast<BlockArgument>(v);
              return !arg || arg.getOwner() != body;
            }))
          return rewriter.notifyMatchFailure(op, "block access requires projected region IVs");
        for (auto [dim, expr] : llvm::enumerate(map.getResults())) {
          if (auto axis = dyn_cast<AffineDimExpr>(expr)) {
            if (cast<BlockArgument>(operands[axis.getPosition()]).getArgNumber() != dim)
              return rewriter.notifyMatchFailure(
                  op, "permuted distributed block axes require an explicit layout conversion");
          }
        }
      }
    }
    auto output = llvm::find_if(buffers, [](const Buffer &b) { return b.written; });
    if (output == buffers.end())
      return rewriter.notifyMatchFailure(op, "block has no output");
    auto shape = output->type.getShape();
    if (shape.size() != body->getNumArguments())
      return failure();
    for (auto &buffer : buffers) {
      if (buffer.type.getRank() != static_cast<int64_t>(shape.size()))
        return rewriter.notifyMatchFailure(op, "incompatible block tile ranks");
      for (unsigned i = 0; i < shape.size(); ++i)
        if (buffer.type.getDimSize(i) != shape[i] && buffer.type.getDimSize(i) != 1)
          return rewriter.notifyMatchFailure(op, "incompatible block tile extents");
    }
    auto loc = op.getLoc();
    for (auto &buffer : buffers) {
      auto type = MemRefType::get(buffer.type.getShape(), buffer.type.getElementType());
      Value adapted = rewriter.getRemappedValue(buffer.original);
      if (!adapted)
        return failure();
      buffer.tile = toThreadTile(adapted, type, buffer.info, rewriter, loc);
    }
    Value tid = findThreadIdxOp(op, rewriter);
    auto emitBlock = [&](ArrayRef<Value> ivs, Value) -> Value {
    auto blockIndices = buildMappedAccessIndices(rewriter, loc, output->info, tid, ivs, ivs.size());
    IRMapping scalarMapping;
    for (auto [arg, index] : llvm::zip(body->getArguments(), blockIndices))
      scalarMapping.map(arg, index);
    auto getBuffer = [&](Value original) -> Buffer & {
      return *llvm::find_if(buffers, [&](const Buffer &b) { return b.original == original; });
    };
    auto access = [&](AffineMap map, ValueRange operands, Buffer &buffer) {
      SmallVector<Value, 2> mappedOperands, indices;
      for (Value value : operands)
        mappedOperands.push_back(ivs[cast<BlockArgument>(value).getArgNumber()]);
      for (unsigned i = 0; i < map.getNumResults(); ++i) {
        if (buffer.type.getDimSize(i) == 1) {
          indices.push_back(createIndexConstant(rewriter, loc, 0));
        } else {
          auto single = AffineMap::get(map.getNumDims(), map.getNumSymbols(),
              map.getResult(i), rewriter.getContext());
          indices.push_back(rewriter.create<affine::AffineApplyOp>(loc, single, mappedOperands));
        }
      }
      return indices;
    };
    for (Operation &child : body->without_terminator()) {
      if (auto load = dyn_cast<affine::AffineLoadOp>(child)) {
        auto &buffer = getBuffer(load.getMemref());
        auto indices = access(load.getAffineMap(), load.getMapOperands(), buffer);
        Value value = rewriter.create<affine::AffineLoadOp>(loc, buffer.tile, indices);
        scalarMapping.map(load.getResult(), value);
      } else if (auto store = dyn_cast<affine::AffineStoreOp>(child)) {
        auto &buffer = getBuffer(store.getMemref());
        auto indices = access(store.getAffineMap(), store.getMapOperands(), buffer);
        rewriter.create<affine::AffineStoreOp>(loc,
            scalarMapping.lookupOrDefault(store.getValueToStore()), buffer.tile, indices);
      } else {
        rewriter.clone(child, scalarMapping);
      }
    }
    return {};
    };
    struct BlockElement {
      decltype(emitBlock) &fn;
      Value emit(ArrayRef<Value> ivs, Value current) { return fn(ivs, current); }
    } blockElement{emitBlock};
    FragmentTileLoopNest(rewriter, loc, shape, {"tiled", "block_fragment"},
                      getFragmentShape(shape, output->info)).emit({}, blockElement);
    for (auto &buffer : buffers) {
      if (!buffer.written)
        continue;
      Value block = fromThreadTile(buffer.tile, buffer.original.getType(), buffer.info, rewriter, loc);
      writeBackBlockTile(block, rewriter.getRemappedValue(buffer.original), buffer.info, rewriter, loc);
    }
    rewriter.eraseOp(op);
    return success();
  }
};

class ReadMatrixFromShmOpTiling
    : public OpConversionPattern<weft::ReadMatrixFromShmOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult matchAndRewrite(weft::ReadMatrixFromShmOp op, OpAdaptor adaptor,
                                ConversionPatternRewriter &rewriter) const override {
    if (!op.isBlockForm() || !s_info || !s_hw) return failure();
    auto *info = s_info->getLowerInfo(op.getResult(), op);
    auto srcType = cast<MemRefType>(op.getSrc().getType());
    const auto *inst = info ? getMatrixLoadInstruction(op, *s_hw, srcType, info) : nullptr;
    if (!info || !inst || !matchesMatrixLoad(*inst, srcType, *info))
      return op.emitOpError("block matrix read no longer matches its WMMA B layout");
    auto type = getFullThreadTileType(op.getResult(), *info);
    if (failed(type)) return failure();
    auto loc = op.getLoc();
    Value tid = findThreadIdxOp(op, rewriter);
    auto d = rewriter.getAffineDimExpr(0);
    int64_t warpSize = s_hw->getWarpsize();
    int64_t activeLanes = flat_size(inst->inShmLayout.warp_layout);
    Value lane = composeAccessIndex(rewriter, loc, d % warpSize, tid);
    Value addrLane = activeLanes == warpSize
                         ? lane
                         : composeAccessIndex(rewriter, loc, d % activeLanes, lane);
    if (inst->inShmSwapBits34) {
      addrLane = composeAccessIndex(rewriter, loc,
          (d % 8) + d.floorDiv(16) * 8 + (d.floorDiv(8) % 2) * 16, addrLane);
    }
    Value waveBase = composeAccessIndex(rewriter, loc, d.floorDiv(warpSize) * warpSize, tid);
    auto fragment = info->get_thread_widths() * info->get_warp_repeat();
    // When one wave owns consecutive N tiles, consume the two MMA B
    // fragments produced by one read together. With N distributed over waves,
    // each wave reads the complete instruction tile and selects its own half.
    int64_t group = inst->shape[1] / info->get_warpInst_widths()[1];
    if (info->get_block_layout()[1] != 1 ||
        type->getDimSize(1) % (fragment[1] * group)) group = 1;
    fragment[1] *= group;
    auto fragmentType = VectorType::get(fragment, type->getElementType());
    int64_t elements = flat_size(inst->outRegLayout.thread_creg *
                                inst->outRegLayout.warp_repeat);
    auto rawType = VectorType::get({elements * op.getElementBitWidth() / 32},
                                   rewriter.getI32Type());
    auto flatType = VectorType::get({elements}, type->getElementType());
    Value initial = rewriter.create<arith::ConstantOp>(loc, *type,
                                                     rewriter.getZeroAttr(*type));
    // ISA lane/register coordinates precede the logical permutation. Apply
    // that permutation to each input packet address, not to its matrix-tile
    // origin: row packets may move independently across instruction tiles.
    LowerInfo physical = *info;
    physical.logicalTransform = {};
    AffineMap physicalTileMap = effectiveThreadTileMap(
        physical, cast<ShapedType>(op.getResult().getType()), *type,
        rewriter.getContext());
    bool colMajor = s_hw->getKind() == HW_KIND_NVIDIA && info->mmaInst &&
        info->base_layout.warp_layout == info->mmaInst->desc_b.warp_layout;
    Value result = FragmentTileLoopNest(rewriter, loc, type->getShape(),
        {"tiled", "matrix_load"}, fragment).emitFragments(initial,
        [&](ArrayRef<Value> origins, Value current) {
      Value loaded = [&]() {
        auto base = buildMappedAccessIndices(rewriter, loc, physical, waveBase, origins, 2);
        auto inputLane = UnflattenIndexToXY(d, inst->inShmLayout.warp_layout_order,
                                            inst->inShmLayout.warp_layout);
        SmallVector<Value> indices;
        for (unsigned dim = 0; dim < 2; ++dim) {
          auto map = AffineMap::get(2, 0,
              d.floorDiv(inst->shape[dim]) * inst->shape[dim] +
              inputLane[dim].replaceDimsAndSymbols({rewriter.getAffineDimExpr(1)}, {}) *
                  inst->inShmLayout.thread_creg[dim], rewriter.getContext());
          indices.push_back(composeAccessIndex(rewriter, loc, map, {base[dim], addrLane}));
        }
        if (info->logicalTransform) {
          SmallVector<Value> transformed;
          for (unsigned dim = 0; dim < 2; ++dim)
            transformed.push_back(composeAccessIndex(rewriter, loc,
                info->logicalTransform.getSubMap({dim}), indices));
          indices = std::move(transformed);
        }
        auto read = rewriter.create<weft::ReadMatrixFromShmOp>(loc, rawType,
            adaptor.getSrc(), indices, op.getM(), op.getN(), op.getElementBitWidth(),
            op.getTranspose(), op.getAlt(), 0);
        markTiled(read, rewriter);
        Value flat = rewriter.create<vector::BitCastOp>(loc, flatType, read.getResult());
        Value packed = rewriter.create<arith::ConstantOp>(loc, fragmentType,
                                                        rewriter.getZeroAttr(fragmentType));
        const auto &out = inst->outRegLayout;
        std::array<AffineExpr, 2> regs, repeats;
        for (unsigned dim = 0; dim < 2; ++dim) {
          auto coordinate = rewriter.getAffineDimExpr(dim) % inst->shape[dim];
          regs[dim] = coordinate % out.thread_creg[dim];
          repeats[dim] = coordinate.floorDiv(out.get_warp_widths()[dim]);
        }
        auto flatten = [](const std::array<AffineExpr, 2> &xy,
                          coordXY_t shape, coordXY_t order) {
          return xy[order[0]] + xy[order[1]] * shape[order[0]];
        };
        auto reg = flatten(regs, out.thread_creg, out.thread_creg_order) +
            flatten(repeats, out.warp_repeat, out.warp_repeat_order) *
                flat_size(out.thread_creg);
        AffineMap regFromTile = simplifyAffineMap(
            AffineMap::get(2, 0, reg, rewriter.getContext()).compose(physicalTileMap));
        int64_t threadDomain =
            physical.warp_threads * physical.warpIdDivisor * flat_size(physical.block_layout);
        if (auto fn = op->getParentOfType<func::FuncOp>())
          if (auto attr = fn->getAttrOfType<IntegerAttr>("thread_num"))
            threadDomain = std::max(threadDomain, attr.getInt());
        for (int64_t row = 0; row < fragment[0]; ++row)
          for (int64_t col = 0; col < fragment[1]; ++col) {
            SmallVector<int64_t, 4> distinctRegs;
            bool exactDomain = threadDomain > 0 &&
                threadDomain * (type->getDimSize(0) / fragment[0]) *
                    (type->getDimSize(1) / fragment[1]) <= 262144;
            for (int64_t o0 = 0; exactDomain && o0 < type->getDimSize(0); o0 += fragment[0])
              for (int64_t o1 = 0; exactDomain && o1 < type->getDimSize(1); o1 += fragment[1])
                for (int64_t t = 0; t < threadDomain; ++t) {
                  SmallVector<Attribute, 1> folded;
                  if (failed(regFromTile.constantFold(
                          {rewriter.getIndexAttr(t),
                           rewriter.getIndexAttr(o0 + row),
                           rewriter.getIndexAttr(o1 + col)},
                          folded)) ||
                      folded.size() != 1) {
                    exactDomain = false;
                    break;
                  }
                  int64_t r = cast<IntegerAttr>(folded[0]).getInt();
                  if (r < 0 || r >= elements) {
                    exactDomain = false;
                    break;
                  }
                  if (!llvm::is_contained(distinctRegs, r))
                    distinctRegs.push_back(r);
                }
            Value element;
            if (exactDomain && distinctRegs.size() == 1) {
              element = rewriter.create<vector::ExtractOp>(
                  loc, flat,
                  ArrayRef<OpFoldResult>{rewriter.getIndexAttr(distinctRegs[0])});
            } else {
              SmallVector<Value> tileIndices{
                  composeAccessIndex(rewriter, loc, d + row, origins[0]),
                  composeAccessIndex(rewriter, loc, d + col, origins[1])};
              auto logical = buildMappedAccessIndices(rewriter, loc, physical, tid, tileIndices, 2);
              Value index = composeAccessIndex(rewriter, loc,
                  AffineMap::get(2, 0, reg, rewriter.getContext()), logical);
              if (exactDomain && distinctRegs.size() > 1 && distinctRegs.size() <= 4) {
                element = rewriter.create<vector::ExtractOp>(
                    loc, flat,
                    ArrayRef<OpFoldResult>{rewriter.getIndexAttr(distinctRegs.back())});
                for (size_t i = distinctRegs.size() - 1; i-- > 0;) {
                  Value match = rewriter.create<arith::CmpIOp>(
                      loc, arith::CmpIPredicate::eq, index,
                      createIndexConstant(rewriter, loc, distinctRegs[i]));
                  Value candidate = rewriter.create<vector::ExtractOp>(
                      loc, flat,
                      ArrayRef<OpFoldResult>{rewriter.getIndexAttr(distinctRegs[i])});
                  element = rewriter.create<arith::SelectOp>(loc, match, candidate, element);
                }
              } else {
                element = rewriter.create<vector::ExtractOp>(loc, flat,
                    ArrayRef<OpFoldResult>{index});
              }
            }
            packed = rewriter.create<vector::InsertOp>(loc, element, packed,
                ArrayRef<OpFoldResult>{rewriter.getIndexAttr(row), rewriter.getIndexAttr(col)});
          }
        return packed;
      }();
      return transferFragment(rewriter, loc, current, fragmentType, origins, loaded);
    }, colMajor);
    rewriter.replaceOp(op, fromThreadTile(result, op.getResult().getType(), *info,
                                         rewriter, loc));
    return success();
  }
};

/// 只替换 block-tile SSA 值，thread-tile 的数据流完全由 IR 显式表达。
// 将一个 block GEMM 改写为每线程寄存器片段参与的 WarpMmaRROp。
// 要求 DCU、二维 memref A/B/C、三者 LowerInfo 绑定相同 MMA 指令。
// 每轴片段大小 = thread_widths * warp_repeat；
// 每轴片段数量 = block_repeat * warpInstUnroll；两者相乘才是完整线程 tile。
// A 是 [M,K]，B 是 [K,N]，C 是 [M,N]，所以需检查三者片段数量相容。
// M/N 片段网格展平成一个 IR 循环，内层 K 循环逐片段累加；C 片段从零开始，
// 结束后插入完整 C 线程 vector，再用 FromThreadTile 替换原 GEMM 结果。
// op.getC() 在这里是输出 SSA 值，不是 GEMM 的输入累加器。
static FragmentType mmaFragmentType(OpBuilder &b, VectorType registers,
                                    const LowerInfo &info, StringRef role,
                                    StringAttr instruction) {
  NamedAttrList layout;
  layout.set("role", b.getStringAttr(role));
  layout.set("instruction", instruction);
  layout.set("thread_widths", b.getDenseI64ArrayAttr(info.get_thread_widths()));
  layout.set("warp_repeat", b.getDenseI64ArrayAttr(info.get_warp_repeat()));
  layout.set("warp_layout", b.getDenseI64ArrayAttr(info.get_warp_layout()));
  layout.set("warp_layout_order", b.getDenseI64ArrayAttr(info.base_layout.warp_layout_order));
  layout.set("thread_creg_order", b.getDenseI64ArrayAttr(info.base_layout.thread_creg_order));
  layout.set("warp_repeat_order", b.getDenseI64ArrayAttr(info.base_layout.warp_repeat_order));
  layout.set("warp_threads", b.getI64IntegerAttr(info.warp_threads));
  return FragmentType::get(b.getContext(), registers, layout.getDictionary(b.getContext()));
}

class GemmOpTiling : public OpConversionPattern<weft::GemmOp> {
public:
  using OpConversionPattern::OpConversionPattern;
  LogicalResult
  matchAndRewrite(weft::GemmOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (op->hasAttr("tiled")) {
      return failure();
    }
    if (!s_info || !s_hw ||
        (s_hw->getKind() != HW_KIND_DCU && s_hw->getKind() != HW_KIND_NVIDIA)) {
      return rewriter.notifyMatchFailure(op, "requires supported GPU layout analysis");
    }
    auto *infoA = s_info->getLowerInfo(op.getA(), op);
    auto *infoB = s_info->getLowerInfo(op.getB(), op);
    auto *infoC = s_info->getLowerInfo(op.getC(), op);
    if (!infoA || !infoB || !infoC || !infoA->mmaInst || !infoB->mmaInst ||
        !infoC->mmaInst) {
      return rewriter.notifyMatchFailure(op, "missing GEMM operand layouts");
    }
    auto instName = op->getAttrOfType<StringAttr>("inst_name");
    auto constraints = op->getAttrOfType<StringAttr>("inst_constraints");
    if (!instName || !constraints ||
        infoA->mmaInst->asm_str != infoB->mmaInst->asm_str ||
        infoA->mmaInst->asm_str != infoC->mmaInst->asm_str) {
      return rewriter.notifyMatchFailure(op, "inconsistent MMA instruction");
    }
    auto aType = dyn_cast<MemRefType>(op.getA().getType());
    auto bType = dyn_cast<MemRefType>(op.getB().getType());
    auto cType = dyn_cast<MemRefType>(op.getC().getType());
    if (!aType || !bType || !cType || aType.getRank() != 2 ||
        bType.getRank() != 2 || cType.getRank() != 2) {
      return rewriter.notifyMatchFailure(op, "requires rank-two block tiles");
    }

    // 把“片段数量”和“单片段寄存器形状”分开计算。
    // 例如某轴 W=2、R=2、U=1、BR=3，则片段大小=4、片段数=3、完整长度=12。
    auto aCounts = infoA->get_block_repeat() * infoA->warpInstUnroll;
    auto bCounts = infoB->get_block_repeat() * infoB->warpInstUnroll;
    auto cCounts = infoC->get_block_repeat() * infoC->warpInstUnroll;
    auto aFragmentShape = infoA->get_thread_widths() * infoA->get_warp_repeat();
    auto bFragmentShape = infoB->get_thread_widths() * infoB->get_warp_repeat();
    auto cFragmentShape = infoC->get_thread_widths() * infoC->get_warp_repeat();
    for (unsigned dim = 0; dim < 2; ++dim) {
      if (aCounts[dim] <= 0 || bCounts[dim] <= 0 || cCounts[dim] <= 0 ||
          aFragmentShape[dim] <= 0 || bFragmentShape[dim] <= 0 ||
          cFragmentShape[dim] <= 0) {
        return rewriter.notifyMatchFailure(op, "invalid MMA tile dimensions");
      }
    }
    if (aCounts[1] != bCounts[0] || aCounts[0] != cCounts[0] ||
        bCounts[1] != cCounts[1] ||
        cCounts * cFragmentShape != infoC->get_thread_own_data_size()) {
      return rewriter.notifyMatchFailure(op, "incompatible MMA tile counts");
    }

    // A/B 的旧 thread_own_data_size 不含 block_repeat（复用寄存器的尺寸）。
    // Bridge 类型记录完整 MN/K 布局；Finalize 只在片段使用处物化实际读。
    auto threadTileA = VectorType::get(aCounts * aFragmentShape,
                                       aType.getElementType());
    auto threadTileB = VectorType::get(bCounts * bFragmentShape,
                                       bType.getElementType());
    auto threadTileC = VectorType::get(infoC->get_thread_own_data_size(),
                                       cType.getElementType());
    auto fragmentA = VectorType::get(aFragmentShape, aType.getElementType());
    auto fragmentB = VectorType::get(bFragmentShape, bType.getElementType());
    auto fragmentC = VectorType::get(cFragmentShape, cType.getElementType());
    auto typedA = mmaFragmentType(rewriter, fragmentA, *infoA, "A", instName);
    auto typedB = mmaFragmentType(rewriter, fragmentB, *infoB, "B", instName);
    auto typedC = mmaFragmentType(rewriter, fragmentC, *infoC, "C", instName);
    auto loc = op.getLoc();
    Value initial = toThreadTile(adaptor.getAcc(), threadTileC, *infoC,
                                 rewriter, loc);
    // 外层枚举 C 的 (m,n) 片段；cOrigin 是线程 vector 坐标，除以片段宽度
    // 才得到片段编号 m/n。MN 与 K 循环保留到后续融合、调度完成之后。
    Value result = FragmentTileLoopNest(rewriter, loc, threadTileC.getShape(),
        {"tiled", "gemm_mn"}, cFragmentShape).emitFragments(initial,
        [&](ArrayRef<Value> cOrigin, Value output) -> Value {
          Value m = floorDivBy(rewriter, loc, cOrigin[0], cFragmentShape[0]);
          Value n = floorDivBy(rewriter, loc, cOrigin[1], cFragmentShape[1]);
          // Seed each independent K reduction with the corresponding acc
          // fragment. The outer MN carrier preserves every other fragment.
          Value seed;
          if (emitTypedFragments)
            seed = rewriter.create<ExtractFragOp>(loc, typedC, initial,
                                                 ValueRange{m, n});
          else
            seed = transferFragment(rewriter, loc, initial, fragmentC, cOrigin);
          auto kFor = rewriter.create<affine::AffineForOp>(
              loc, 0, aCounts[1], 1, ValueRange{seed});
          kFor->setAttr("iterLabel", rewriter.getStringAttr("gemm_k"));
          kFor->setAttr("weft.fragment_loop", rewriter.getUnitAttr());
          kFor->setAttr("weft.loopUnrollFull", rewriter.getBoolAttr(true));
          rewriter.setInsertionPointToStart(kFor.getBody());
          Value k = kFor.getInductionVar();
          auto operand = [&](Value block, VectorType tileType, VectorType fragType,
                             LowerInfo &info, Value row, Value col) {
            if (emitTypedFragments) {
              auto type = &info == infoA ? typedA : typedB;
              return [&]() -> Value {
                auto memref = dyn_cast<MemRefType>(block.getType());
                if (memref && memref.getMemorySpaceAsInt() == int(weftMs::Shared)) {
                  auto load = rewriter.create<LoadFragOp>(loc, type, block,
                      ValueRange{row, col}, TypeAttr::get(tileType));
                  setTileLayout(load, info, rewriter);
                  SmallVector<int64_t> reuse, calc;
                  for (auto attr : info.reuseable) reuse.push_back(int64_t(attr));
                  for (auto attr : info.calculateAttr) calc.push_back(int64_t(attr));
                  load->setAttr("reuse_axes", rewriter.getDenseI64ArrayAttr(reuse));
                  load->setAttr("calc_axes", rewriter.getDenseI64ArrayAttr(calc));
                  return load;
                }
                Value tile = toThreadTile(block, tileType, info, rewriter, loc);
                tile.getDefiningOp()->setAttr("weft.fragment_source", rewriter.getUnitAttr());
                return rewriter.create<ExtractFragOp>(loc, type, tile, ValueRange{row, col});
              }();
            }
            return [&]() {
              // 在使用位置描述完整 A/B 布局，但只抽取当前 (m,k)/(k,n) 片段。
              // fragment_source 让 Finalize 把这些 extract 原地改为实际 load，
              // 从而无需先加载包含所有 K 片段的完整线程 vector。
              Value tile = toThreadTile(block, tileType, info, rewriter, loc);
              tile.getDefiningOp()->setAttr("weft.fragment_source", rewriter.getUnitAttr());
              SmallVector<Value> origin{
                  composeAccessIndex(rewriter, loc, rewriter.getAffineDimExpr(0) * fragType.getDimSize(0), row),
                  composeAccessIndex(rewriter, loc, rewriter.getAffineDimExpr(0) * fragType.getDimSize(1), col)};
              return transferFragment(rewriter, loc, tile, fragType, origin);
            }();
          };
          Value a = operand(adaptor.getA(), threadTileA, fragmentA, *infoA, m, k);
          Value b = operand(adaptor.getB(), threadTileB, fragmentB, *infoB, k, n);
          Value mma = [&]() -> Value {
            if (emitTypedFragments)
              return rewriter.create<GemmFragOp>(loc, typedC, a, b,
                  kFor.getRegionIterArgs()[0], instName, constraints);
            auto op = rewriter.create<weft::WarpMmaRROp>(
                loc, fragmentC, a, b, kFor.getRegionIterArgs()[0]);
            markTiled(op, rewriter);
            op->setAttr("inst_name", instName);
            op->setAttr("inst_constraints", constraints);
            return op;
          }();
          rewriter.create<affine::AffineYieldOp>(loc, mma);
          rewriter.setInsertionPointAfter(kFor);
          // K 累加结束后把 C fragment 插回当前完整线程结果；外层循环携带它。
          if (emitTypedFragments)
            return rewriter.create<InsertFragOp>(loc, output.getType(),
                kFor.getResult(0), output, ValueRange{m, n}).getResult();
          return transferFragment(rewriter, loc, output, fragmentC, cOrigin, kFor.getResult(0));
        });

    Value newBlockTile = fromThreadTile(result, op.getC().getType(), *infoC, rewriter, loc);
    rewriter.replaceOp(op, newBlockTile);
    return success();
  }
};


// 列举本阶段需要处理的 block 级 op，供预扫描和 ConversionTarget 共用。
// 普通控制流和已生成的线程计算不属于这份待转换列表。
static bool isBlockTileOperation(Operation *op) {
  if (auto branch = dyn_cast<scf::IfOp>(op))
    return hasBlockTileControlResults(branch);
  if (auto read = dyn_cast<weft::ReadMatrixFromShmOp>(op))
    return read.isBlockForm();
  return isa<weft::GemmOp, weft::MaskOp, weft::AddOp, weft::SubOp, weft::MaxOp,
      weft::MulOp, weft::DivOp, weft::Exp2Op, weft::Log2Op, weft::RsqrtOp, SoftmaxRebaseDeltaOp, weft::CastOp, weft::CopyOp,
      weft::CopyToRegOp, weft::FillOp, weft::ZeroOp, weft::ReduceOp,
      weft::BlockOp, weft::ConvertLayoutOp, weft::AllocBufferOp, SoftmaxRebaseRequiredOp>(op);
}

// Fold ToThreadTile(FromThreadTile(threadTile)) without changing block-level
// users of the same FromThreadTile. Equal types alone do not imply equal lane
// ownership, so only cancel bridges describing the same layout.
// 消除布局等价的 ToThreadTile(FromThreadTile(x))，反复处理直到稳定。
// 逐项比较布局属性，不能只比较 shape；同类型时直接复用 x。
// 若 x 是线程 memref 而 To 要 vector，必须在 To 原位置加载，
// 以看见 From 和 To 之间的写入。From 还有其他 block 用户时不能删除。
// 这里只消除成对桥接，不展开独立 To，也不强行消除所有 From。
static void foldThreadTilePairs(Operation *root) {
  static constexpr StringLiteral layoutAttrs[] = {
      "tile_layout", "thread_widths", "thread_creg_order", "warp_repeat",
      "warp_repeat_order", "warp_layout", "warp_layout_order",
      "warp_inst_unroll", "block_layout", "block_layout_order",
      "warp_threads", "ignore_dim", "logical_transform", "warp_id_divisor"};
  bool changed;
  do {
    changed = false;
    SmallVector<weft::ToThreadTileOp> candidates;
    root->walk([&](weft::ToThreadTileOp to) { candidates.push_back(to); });
    for (auto to : candidates) {
      auto from = to.getBlockTile().getDefiningOp<weft::FromThreadTileOp>();
      if (!from)
        continue;
      if (llvm::any_of(layoutAttrs, [&](StringRef name) {
            return from->getAttr(name) != to->getAttr(name);
          })) {
        auto tileType = dyn_cast<VectorType>(to.getResult().getType());
        auto blockType = dyn_cast<ShapedType>(to.getBlockTile().getType());
        auto kernel = to->getParentOfType<func::FuncOp>();
        auto threads =
            kernel ? kernel->getAttrOfType<IntegerAttr>("thread_num") : IntegerAttr{};
        if (!tileType || !blockType || !threads ||
            from.getThreadTile().getType() != tileType)
          continue;
        auto fromLayout = readTileLayout(to.getBlockTile(), from->getAttrDictionary());
        auto toLayout = readTileLayout(to.getBlockTile(), to->getAttrDictionary());
        if (!fromLayout || !toLayout ||
            !sameThreadTileCoordinates(
                effectiveThreadTileMap(*fromLayout, blockType, tileType, to.getContext()),
                effectiveThreadTileMap(*toLayout, blockType, tileType, to.getContext()),
                tileType, threads.getInt()))
          continue;
      }
      Value replacement = from.getThreadTile();
      if (replacement.getType() != to.getResult().getType()) {
        auto memrefType = dyn_cast<MemRefType>(replacement.getType());
        auto vectorType = dyn_cast<VectorType>(to.getResult().getType());
        if (!memrefType || !vectorType || vectorType.isScalable() ||
            memrefType.getShape() != vectorType.getShape() ||
            memrefType.getElementType() != vectorType.getElementType() ||
            !memrefType.isLastDimUnitStride())
          continue;
        if (to->hasAttr("weft.fragment_source"))
          continue;
        // A thread memref is storage, not an SSA vector. Read it at the To
        // operation so writes between From and To remain visible.
        OpBuilder builder(to);
        SmallVector<Value> zeros;
        for (int64_t dim = 0; dim < memrefType.getRank(); ++dim)
          zeros.push_back(createIndexConstant(builder, to.getLoc(), 0));
        auto load = builder.create<vector::LoadOp>(
            to.getLoc(), vectorType, replacement, zeros);
        markTiled(load, builder);
        replacement = load.getResult();
      }
      to.getResult().replaceAllUsesWith(replacement);
      to.erase();
      if (from.getResult().use_empty())
        from.erase();
      changed = true;
    }
    // Folding can expose another pair, including across blocks whose textual
    // order differs from their dominance order.
  } while (changed);
}

#define GEN_PASS_DEF_CONVERTWEFTBASETOTHREADLEVELIR
#include "Conversion/WeftToBase/Passes.h.inc"

// 第一阶段 pass：由 block 计算建立线程计算和显式表示边界。
// runOnOperation 的步骤：筛选 kernel -> 判断布局需求 -> LowerInfo 推断 ->
// 插入布局转换 -> partial conversion -> 折叠桥接/清理。
// 共享内存复用推迟到 fragment 调度完成后。
// 只有带 thread_num 的函数会处理；需要推断时必须存在 GEMM 布局锚点。
// 该阶段不会统一改写循环签名，也不保证桥接已经全部消失。
// Typed = true 是第 6 项 ConvertWeftBaseToFragmentIR，false 是旧路径。两者共用下面的流程，差别在 emitTypedFragments。
// runOnOperation 的实际步骤（比上面的说明多）：
//   1. 预扫描是否需要 tiling 和布局分析。
//   2. WMMA 布局方法选择，LowerInfoAnalysis 推断布局。
//   3. promoteGemmMatrixLoads，插入布局转换，sinkLoopLayoutConversions。
//   4. SharedMemoryPlan 收集全部访问，联合选择物理布局与 DMA，发布唯一方案。
//   6. sinkWaitBufferReady。
//   7. applyPartialConversion 执行各 Tiling pattern。
//   8. 折叠桥接并清理。
template <bool Typed>
class ConvertWeftBaseToThreadLevelIR
    : public impl::ConvertWeftBaseToThreadLevelIRBase<ConvertWeftBaseToThreadLevelIR<Typed>> {
  using Base = impl::ConvertWeftBaseToThreadLevelIRBase<ConvertWeftBaseToThreadLevelIR<Typed>>;
  using Base::packSharedOperands;
  using Base::sharedMemoryPlanning;
  using Base::sharedCopyConstraints;
  using Base::dmaExportWidths;
  using Base::matrixLoads;
  using Base::asyncDirectOnly;
  using Base::dmaPackMode;
  using Base::swizzleQ;
  using Base::swizzleQArg;
  using Base::swizzleK;
  using Base::swizzleKArg;
  using Base::swizzleV;
  using Base::swizzleVArg;
  using Base::uniformMasks;
  using Base::fuseMaskAdd;
  using Base::causalMask;
  using Base::ignoreMaskSignedZeros;
  using Base::wmmaShuffle;
  using Base::wmmaLayout;
  using Base::getOperation;
  using Base::getContext;
  using Base::signalPassFailure;
  LogicalResult runSharedPlanning(func::FuncOp kernel, LowerInfoMap &layouts,
                                  HWSpecification &hw) {
    if (sharedMemoryPlanning != "analyze" && sharedMemoryPlanning != "auto")
      return kernel.emitError("shared-memory-planning must be analyze or auto");
    SharedPlanningOptions options;
    if (dmaPackMode != "legacy" && dmaPackMode != "useKPack" && dmaPackMode != "noKPack")
      return kernel.emitError("dma-pack-mode must be legacy, useKPack, or noKPack");
    SmallVector<StringRef> widths;
    StringRef(dmaExportWidths).split(widths, ',');
    options.exportableDMABytes.clear();
    for (StringRef text : widths) {
      unsigned width;
      if (text.getAsInteger(10, width) || !hw.dataCopyInfo.getDMATransfer(width))
        return kernel.emitError("dma-export-widths must list supported hardware packet widths");
      options.exportableDMABytes.push_back(width);
    }
    options.searchLayouts = packSharedOperands;
    options.searchSwizzles = packSharedOperands;
    options.requireMaximumDMA = dmaPackMode != "legacy";
    options.reduceCopyWaves = dmaPackMode == "noKPack";
    options.allowSynchronousFallback = asyncDirectOnly;
    if (failed(bindSharedPlanningConstraints(kernel,
            {swizzleQ.getValue(), swizzleK.getValue(), swizzleV.getValue()},
            {swizzleQArg, swizzleKArg, swizzleVArg}, options))) return failure();
    if (failed(bindSharedCopyConstraints(kernel, sharedCopyConstraints, options))) return failure();
    auto plan = planSharedMemory(kernel, layouts, hw, options);
    if (sharedMemoryPlanning == "analyze") { plan.dump(llvm::errs()); return success(); }
    if (failed(plan.publish(layouts))) { plan.dump(llvm::errs()); return failure(); }
    // Materialize only synchronous choices made by the joint planner. An
    // adjacent wait can use vectorized CopyOp lowering; nonlocal readiness
    // remains explicit and is respected by async-copy lowering.
    for (const auto &group : plan.groups) {
      if (!group.selected) continue;
      for (const auto &copy : group.candidates[*group.selected].copies) {
        if (copy.bytesPerLane) continue;
        auto issue = dyn_cast<AsyncCopyGmToShmOp>(group.group.accesses[copy.access].op);
        if (!issue || issue->hasAttr(partialShapeAttr)) continue;
        auto ready = dyn_cast_or_null<WaitBufferReadyOp>(issue->getNextNode());
        if (!ready || ready.getToken() != issue.getToken()) continue;
        OpBuilder b(issue);
        b.create<CopyOp>(issue.getLoc(), issue.getSrc(), issue.getDst());
        ready.erase();
        Value done = b.create<AsyncTaskCompletedOp>(issue.getLoc(), weftAsyncTaskType::get(kernel.getContext()));
        issue.getToken().replaceAllUsesWith(done);
        issue.erase();
      }
    }
    for (const auto &group : plan.groups) {
      if (!group.selected) continue;
      const auto &chosen = group.candidates[*group.selected];
      llvm::errs() << "Shared memory plan: group=" << group.group.id
                   << " axis=" << chosen.layout.packAxis << " pack=" << chosen.layout.packElements
                   << " rows=" << chosen.layout.packetRows << " xor=";
      for (auto [src, dst] : chosen.layout.xorSwizzles) llvm::errs() << src << ':' << dst << ',';
      for (const auto &copy : chosen.copies)
        llvm::errs() << " copy=" << copy.bytesPerLane << "B/" << copy.copyThreads << "threads/" << copy.rounds << "rounds";
      llvm::errs() << '\n';
    }
    return success();
  }
// Return true if `root` (a kernel global BlockArgument) has no write or
// escaping uses anywhere in the kernel.
static bool isReadOnlyGlobalArgument(BlockArgument root) {
  SmallVector<Value, 8> worklist{root};
  DenseSet<Value> visited;
  visited.insert(root);
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    for (OpOperand &use : cur.getUses()) {
      Operation *user = use.getOwner();
      if (auto view = dyn_cast<weft::BufferViewOp>(user)) {
        if (use.getOperandNumber() != 0)
          return false;
        if (visited.insert(view.getView()).second)
          worklist.push_back(view.getView());
        continue;
      }
      if (auto sub = dyn_cast<memref::SubViewOp>(user)) {
        if (use.getOperandNumber() != 0)
          return false;
        if (visited.insert(sub.getResult()).second)
          worklist.push_back(sub.getResult());
        continue;
      }
      if (auto tr = dyn_cast<memref::TransposeOp>(user)) {
        if (visited.insert(tr.getResult()).second)
          worklist.push_back(tr.getResult());
        continue;
      }
      if (auto copy = dyn_cast<weft::CopyOp>(user)) {
        if (use.getOperandNumber() != 0)
          return false;
        continue;
      }
      if (auto dma = dyn_cast<weft::AsyncCopyGmToShmOp>(user)) {
        if (use.getOperandNumber() != 0)
          return false;
        continue;
      }
      if (auto scope = dyn_cast<weft::MaskedIOScopeOp>(user)) {
        if (use.getOperandNumber() == 0 && scope.getOther())
          continue;
        return false;
      }
      if (isa<memref::LoadOp, affine::AffineLoadOp, vector::LoadOp,
              weft::LoadFragOp, weft::ToThreadTileOp, weft::CopyToRegOp,
              weft::AddOp, weft::SubOp, weft::MulOp, weft::DivOp,
              weft::MaxOp, weft::Exp2Op, weft::Log2Op, weft::RsqrtOp,
              weft::CastOp>(user))
        continue;
      return false;
    }
  }
  return true;
}

// Bypass shared-memory staging for large (>= 4 KB), 32-bit+ row-major global
// loads that have no cross-thread reuse (exact reuse_factor == 1) and feed
// only pure elementwise/cast consumers with matching thread layouts.
// Unmasked loads read directly from the global BufferView; masked loads wrap
// their thread-level reads in MaskedIOScopeOp via a thread-private scratch
// alloca that ForwardThreadScratch folds away after lowerCheckedGlobalIO.
static void bypassSingleUseSharedLoads(func::FuncOp kernel,
                                       LowerInfoMap &infos) {
  auto threadsAttr = kernel->getAttrOfType<IntegerAttr>("thread_num");
  if (!threadsAttr || threadsAttr.getInt() <= 0)
    return;
  int64_t blockThreads = threadsAttr.getInt();

  SmallVector<weft::AllocBufferOp> allocs;
  kernel.walk([&](weft::AllocBufferOp alloc) { allocs.push_back(alloc); });

  unsigned bypassed = 0;
  int64_t bypassedBytes = 0;
  for (weft::AllocBufferOp alloc : allocs) {
    auto allocType = dyn_cast<MemRefType>(alloc.getType());
    if (!allocType || !allocType.hasStaticShape() || allocType.getRank() != 2 ||
        allocType.getMemorySpaceAsInt() != int(weftMs::Shared) ||
        !allocType.getLayout().isIdentity() ||
        !allocType.getElementType().isIntOrFloat())
      continue;
    int64_t elemBytes = allocType.getElementTypeBitWidth() / 8;
    int64_t allocBytes = allocType.getNumElements() * elemBytes;
    if (elemBytes < 4 || allocBytes < 4096)
      continue;
    if (alloc->hasAttr("weft.shared_plan") || alloc->hasAttr("weft.shared_pack") ||
        alloc->hasAttr("weft.dma_bytes") || alloc->hasAttr("cpsat.physical_offsets") ||
        alloc->hasAttr("weft.output_stage"))
      continue;
    bool inPipelinedLoop = false;
    for (Operation *parent = alloc->getParentOp(); parent;
         parent = parent->getParentOp()) {
      if (parent->hasAttr("pipeline.stage")) {
        inPipelinedLoop = true;
        break;
      }
    }
    if (inPipelinedLoop)
      continue;

    weft::AsyncCopyGmToShmOp asyncCopy;
    weft::CopyOp syncCopy;
    SmallVector<weft::WaitBufferReadyOp, 2> waits;
    SmallVector<Operation *, 4> readers;
    SmallPtrSet<Operation *, 4> readerSet;
    Block *allocBlock = alloc->getBlock();
    bool eligible = true;
    for (OpOperand &use : alloc.getResult().getUses()) {
      Operation *user = use.getOwner();
      if (user->getBlock() != allocBlock) {
        eligible = false;
        break;
      }
      if (auto dma = dyn_cast<weft::AsyncCopyGmToShmOp>(user)) {
        if (use.getOperandNumber() != 1 || asyncCopy || syncCopy ||
            dma->hasAttr("weft.static_pipeline") ||
            dma->hasAttr("weft.dma_bytes") ||
            dma->hasAttr(partialShapeAttr)) {
          eligible = false;
          break;
        }
        asyncCopy = dma;
        for (Operation *tokenUser : dma.getToken().getUsers()) {
          auto wait = dyn_cast<weft::WaitBufferReadyOp>(tokenUser);
          if (!wait || wait->getBlock() != allocBlock) {
            eligible = false;
            break;
          }
          waits.push_back(wait);
        }
        if (!eligible)
          break;
        continue;
      }
      if (auto copy = dyn_cast<weft::CopyOp>(user)) {
        if (use.getOperandNumber() != 1 || asyncCopy || syncCopy ||
            copy->hasAttr("weft.static_pipeline") ||
            copy->hasAttr("weft.tail_copy") ||
            copy.hasValueResult()) {
          eligible = false;
          break;
        }
        auto map = copy.getOffsetMap();
        bool sentinel = map.getNumInputs() == 0 && map.getNumResults() == 1 &&
            isa<AffineConstantExpr>(map.getResult(0)) &&
            cast<AffineConstantExpr>(map.getResult(0)).getValue() == allocType.getRank();
        bool zeroMap = llvm::all_of(map.getResults(), [](AffineExpr e) {
          auto c = dyn_cast<AffineConstantExpr>(e);
          return c && c.getValue() == 0;
        });
        if (!sentinel && !zeroMap) {
          eligible = false;
          break;
        }
        syncCopy = copy;
        continue;
      }
      if (isa<weft::AddOp, weft::SubOp, weft::MulOp, weft::DivOp,
              weft::MaxOp, weft::Exp2Op, weft::Log2Op, weft::RsqrtOp,
              weft::CastOp>(user)) {
        if (readerSet.insert(user).second)
          readers.push_back(user);
        continue;
      }
      eligible = false;
      break;
    }
    Operation *writer = asyncCopy ? asyncCopy.getOperation()
                                  : (syncCopy ? syncCopy.getOperation() : nullptr);
    if (!eligible || !writer || readers.empty())
      continue;
    for (Operation *reader : readers) {
      if (!writer->isBeforeInBlock(reader)) {
        eligible = false;
        break;
      }
      for (auto wait : waits) {
        if (!wait->isBeforeInBlock(reader)) {
          eligible = false;
          break;
        }
      }
      if (!eligible)
        break;
    }
    if (!eligible)
      continue;

    Value src = asyncCopy ? asyncCopy.getSrc() : syncCopy.getSrc();
    auto srcType = dyn_cast<MemRefType>(src.getType());
    if (!srcType || srcType.getRank() != 2 ||
        srcType.getMemorySpaceAsInt() != int(weftMs::Global) ||
        srcType.getShape() != allocType.getShape() ||
        srcType.getElementType() != allocType.getElementType())
      continue;
    auto copyStrides = getGlobalCopyStrides(src);
    if (!copyStrides || (*copyStrides)[1] != 1)
      continue;

    auto rootArg = dyn_cast<BlockArgument>(getViewBuffer(src));
    if (!rootArg || rootArg.getOwner() != &kernel.getBody().front() ||
        !isReadOnlyGlobalArgument(rootArg))
      continue;
    bool isMasked = syncCopy && syncCopy.getMask();
    if (isMasked) {
      auto rootTy = dyn_cast<MemRefType>(rootArg.getType());
      if (!rootTy || rootTy.getRank() < 2 ||
          !syncCopy.getMask().getDefiningOp<weft::MemMaskOp>() ||
          !syncCopy.getOther())
        continue;
    }

    // Verify exact reuse_factor == 1 and matching thread coordinates across
    // all consumers using the analyzed LowerInfo.
    std::optional<LowerInfo> firstInfo;
    VectorType firstThreadTile;
    AffineMap firstEffective;
    for (Operation *reader : readers) {
      auto resType = dyn_cast<ShapedType>(reader->getResult(0).getType());
      if (!resType || !resType.hasStaticShape() ||
          resType.getShape() != allocType.getShape()) {
        eligible = false;
        break;
      }
      LowerInfo *info = infos.getLowerInfo(reader->getResult(0), reader);
      if (!info && isa<weft::CastOp>(reader))
        info = infos.getLowerInfo(alloc.getResult(), reader);
      if (!info || info->ignoreDim >= 0 || info->warpIdDivisor != 1) {
        eligible = false;
        break;
      }
      auto tileTy = getFullThreadTileType(alloc.getResult(), *info);
      if (failed(tileTy) ||
          blockThreads * tileTy->getNumElements() != allocType.getNumElements()) {
        eligible = false;
        break;
      }
      AffineMap eff = effectiveThreadTileMap(*info, allocType, *tileTy,
                                             kernel.getContext());
      if (!firstInfo) {
        firstInfo = *info;
        firstThreadTile = *tileTy;
        firstEffective = eff;
      } else if (*tileTy != firstThreadTile ||
                 !sameThreadTileCoordinates(firstEffective, eff, *tileTy,
                                            blockThreads)) {
        eligible = false;
        break;
      }
    }
    if (!eligible || !firstInfo)
      continue;

    Value replacement;
    if (isMasked) {
      OpBuilder b(syncCopy);
      Location loc = syncCopy.getLoc();
      SmallVector<Value> origin(srcType.getRank(), createIndexConstant(b, loc, 0));
      Value root = src;
      resolveViewAccess(b, loc, root, origin);
      Value zero = createIndexConstant(b, loc, 0);
      auto scratchTy = MemRefType::get(firstThreadTile.getShape(),
                                       firstThreadTile.getElementType());
      auto scratch = b.create<memref::AllocaOp>(loc, scratchTy);
      markTiled(scratch, b);
      auto scope = b.create<MaskedIOScopeOp>(
          loc, root, syncCopy.getMask(),
          origin[origin.size() - 2], origin.back(), syncCopy.getOther());
      {
        OpBuilder::InsertionGuard guard(b);
        Block &body = scope.getBody().emplaceBlock();
        b.setInsertionPointToStart(&body);
        auto end = b.create<EndOp>(loc);
        b.setInsertionPoint(end);
        Value tile = toThreadTile(src, firstThreadTile, *firstInfo, b, loc);
        SmallVector<Value> zeros(firstThreadTile.getRank(), zero);
        auto st = b.create<vector::StoreOp>(loc, tile, scratch, zeros);
        markTiled(st, b);
      }
      SmallVector<Value> zeros(firstThreadTile.getRank(), zero);
      auto ld = b.create<vector::LoadOp>(loc, firstThreadTile, scratch, zeros);
      markTiled(ld, b);
      replacement = fromThreadTile(ld.getResult(), allocType, *firstInfo, b, loc);
    } else if (readers.size() == 1) {
      replacement = src;
    } else {
      OpBuilder b(writer);
      Location loc = writer->getLoc();
      Value tile = toThreadTile(src, firstThreadTile, *firstInfo, b, loc);
      replacement = fromThreadTile(tile, allocType, *firstInfo, b, loc);
    }

    for (Operation *reader : readers) {
      if (auto *existing = infos.getLowerInfo(alloc.getResult(), reader)) {
        LowerInfo copyInfo = *existing;
        copyInfo.buffer = replacement;
        if (auto *dstInfo = infos.getLowerInfo(replacement, reader))
          *dstInfo = copyInfo;
        else
          infos.addLowerInfo(reader, copyInfo);
      }
    }
    for (auto wait : waits)
      wait.erase();
    writer->erase();
    alloc.getResult().replaceAllUsesWith(replacement);
    alloc.erase();
    ++bypassed;
    bypassedBytes += allocBytes;
  }
  if (bypassed)
    llvm::errs() << "BypassSharedLoads: " << kernel.getName() << ": bypassed "
                 << bypassed << " loads (" << bypassedBytes << " bytes)\n";
}

public:
  StringRef getArgument() const override {
    return Typed ? "convert-weftbase-to-fragment" : "convert-weftbase-to-thread";
  }
  StringRef getName() const override {
    return Typed ? "ConvertWeftBaseToFragmentIR" : "ConvertWeftBaseToThreadLevelIR";
  }
  // 声明本 pass 会创建的 dialect，让 pass 管理器提前加载相应 IR 定义。
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<weft::WeftDialect, arith::ArithDialect, affine::AffineDialect,
        vector::VectorDialect, math::MathDialect, memref::MemRefDialect,
        gpu::GPUDialect, scf::SCFDialect>();
  }

  // 对当前 func.func 执行本阶段转换；具体处理顺序见下方分支和类说明。
  void runOnOperation() override {
    // 函数结束时自动恢复 emitTypedFragments。
    llvm::SaveAndRestore<bool> mode(emitTypedFragments, Typed);
    func::FuncOp kernel = getOperation();
    if (causalMask != "auto" && causalMask != "off" && causalMask != "i32" && causalMask != "finite") {
      kernel.emitError("causal-mask must be auto, off, i32, or finite");
      return signalPassFailure();
    }
    if (!kernel->hasAttr("thread_num"))
      return;
    eraseTriviallyDeadOps(kernel);
    // 预扫描区分“有操作要改写”和“需要 GEMM 推导布局”。
    // 显式线程 copy_to_reg、global->shared 搬运、shared/global 分配可不依赖布局分析。
    // needsTiling：存在还没 tiled 的 block 级 op。
    // needsLayoutAnalysis：其中有 op 需要 GEMM 推导布局。
    // hasLayoutAnchor：函数里有 GEMM，布局推断的起点。
    bool needsTiling = false;
    bool needsLayoutAnalysis = false;
    bool hasLayoutAnchor = false;
    kernel.walk([&](Operation *op) {
      hasLayoutAnchor |= isa<weft::GemmOp>(op);
      if (!isBlockTileOperation(op) || isTiled(op))
        return;
      needsTiling = true;
      if (auto cast = dyn_cast<weft::CastOp>(op);
          cast && !isa<MemRefType>(cast.getOperand().getType()) &&
          !isa<MemRefType>(cast.getResult().getType()))
        return;
      if (auto copy = dyn_cast<weft::CopyToRegOp>(op);
          copy && !isWholeTileCopyToReg(copy))
        return;
      if (auto copy = dyn_cast<weft::CopyOp>(op);
          copy && isGlobalToSharedCopy(copy))
        return;
      if (auto alloc = dyn_cast<weft::AllocBufferOp>(op)) {
        auto space = cast<MemRefType>(alloc.getResult().getType()).getMemorySpaceAsInt();
        if (space == int(weftMs::Shared) || space == int(weftMs::Global))
          return;
      }
      needsLayoutAnalysis = true;
    });
    // Running the pass again must not re-analyze or re-tile thread operations.
    if (!needsTiling) {
      // Explicit scalar/affine kernels already describe their computation
      // accesses. They need no GEMM anchor to use generic storage planning.
      {
        LowerInfoMap explicitLayouts;
        auto *hw = GetActiveHWSpecification(&getContext());
        if (failed(runSharedPlanning(kernel, explicitLayouts, *hw))) return signalPassFailure();
      }
      foldThreadTilePairs(kernel);
      // Shared storage planning is deferred until after fragment scheduling.
      return;
    }
    MLIRContext *context = &getContext();
    s_hw = GetActiveHWSpecification(context);
    convertLayoutInfo.clear();
    // Explicit CopyToReg slices need no GEMM-anchored layout analysis.
    if (needsLayoutAnalysis && !hasLayoutAnchor) {
      kernel.emitError("thread tiling requires a GEMM anchor for layout inference");
      signalPassFailure();
      return;
    }
    // 分析从 MMA 硬件描述确定 GEMM 布局，再向前/向后传播给其他操作，
    // 最后解决同一值不同使用点的布局冲突，必要时设置 convertFrom。
    LowerInfoMap emptyInfo;
    StringRef method = wmmaLayout;
    if (method != "auto" && method != "shared" && method != "shuffle" &&
        method != "b-permute" && method != "inner-inst-b-permute") {
      kernel.emitError("wmma-layout must be auto, shared, shuffle, b-permute, or inner-inst-b-permute");
      signalPassFailure();
      return;
    }
    // useShuffle：WMMA C 的布局转换用 wave shuffle。method 是 wmma-layout 选项（auto/shared/shuffle/b-permute）。
    bool useShuffle = method == "auto" ? bool(wmmaShuffle) : true;
    splitMultiUseZeroOps(kernel);
    // An explicit method overrides any earlier planner request. Legacy auto
    // preserves wmma-shuffle=false and separately planned contiguous outputs.
    if (method != "auto")
      selectGemmAInputLayoutMethod(kernel, method);
    if (useShuffle)
      planWmmaLayoutConversions(kernel, /*contiguousOutputs=*/true);
    s_info = needsLayoutAnalysis
                 ? LowerInfoAnalysis::run(kernel, s_hw->getKind(), s_hw->getVersion())
                 : &emptyInfo;
    if (!s_info) {
      signalPassFailure();
      return;
    }
    if (s_info->begin() != s_info->end()) {
      // Operand layouts can broadcast a wave axis (A: Mx1, B: 1xN).
      // A DenseMap's first entry is not the kernel's compute distribution and
      // varies across processes. Use the first GEMM output as the anchor.
      LowerInfo *anchor = nullptr;
      kernel.walk([&](weft::GemmOp gemm) {
        if (!anchor) anchor = s_info->getLowerInfo(gemm.getC(), gemm);
      });
      const auto &info = anchor ? *anchor : s_info->begin()->second;
      kernel->setAttr("warp_layout", DenseI64ArrayAttr::get(context, info.get_warp_layout()));
      kernel->setAttr("block_layout", DenseI64ArrayAttr::get(context, info.get_block_layout()));
      kernel->setAttr("block_layout_order", DenseI64ArrayAttr::get(context, info.get_block_layout_order()));
    }
    adaptGemmReductionLayouts(kernel, *s_info);
    if (matrixLoads)
      promoteGemmMatrixLoads(kernel, *s_info, *s_hw);
    insertConvertLayoutOps(*s_info);
    insertWmmaCLayoutOps(kernel, *s_info);
    foldInverseLayoutConversions(kernel, *s_info);
    sinkLoopLayoutConversions(kernel, *s_info);
    foldRebasedLoopResultLayouts(kernel, *s_info);
    if (useShuffle)
      planWmmaLayoutConversions(kernel, /*contiguousOutputs=*/false);
    else
      kernel.walk([](weft::ConvertLayoutOp op) {
        op->removeAttr("weft.shuffle_plan");
      });
    if (needsLayoutAnalysis && sharedMemoryPlanning != "analyze")
      bypassSingleUseSharedLoads(kernel, *s_info);
    if (failed(runSharedPlanning(kernel, *s_info, *s_hw))) return signalPassFailure();
    if (sharedMemoryPlanning == "analyze") { s_info = nullptr; return; }
    // Select synchronous copies first: hybrid selection needs adjacent pairs.
    // Then delay readiness while logical tile consumers are still explicit.
    sinkWaitBufferReady(kernel);

    // 未 tiled 的目标 Weft op 必须被转换；其他 op 动态合法。
    // 因此 pattern 返回 failure 不等于默默保留原计算：若没有其他合法改写，
    // applyPartialConversion 会失败并使 pass 报错。
    ConversionTarget target(*context);
    target.markUnknownOpDynamicallyLegal([](Operation *op) {
      return !isBlockTileOperation(op) || isTiled(op);
    });
    RewritePatternSet patterns(context);
    patterns.add<BlockTileIfTiling, SoftmaxRebaseRequiredTiling>(context);
    // Resolve per function before serializing fragments. Approximate arithmetic
    // alone cannot rule out NaN or +inf in a score hidden by the mask.
    StringRef maskMode = causalMask.getValue();
    if (maskMode == "auto") {
      bool finite = ignoreMaskSignedZeros && kernel->hasAttrOfType<UnitAttr>("weft.finite_scores") &&
                    !mask_add_bypass::isProtected(kernel);
      maskMode = finite ? "finite" : "i32";
    }
    patterns.add<MaskOpTiling>(context, uniformMasks, fuseMaskAdd, maskMode);
    patterns.add<ReadMatrixFromShmOpTiling, GemmOpTiling,
        UnaryMathTiling<weft::Exp2Op, math::Exp2Op>,
        UnaryMathTiling<weft::Log2Op, math::Log2Op>,
        UnaryMathTiling<weft::RsqrtOp, math::RsqrtOp>, CastOpTiling, FillOpTiling,
        ZeroOpTiling, AllocBufferOpTiling, CopyOpTiling, CopyToRegOpTiling,
        ReduceOpTiling, BlockOpTiling, ConvertLayoutOpTiling>(context);
    patterns.add<WeftBinaryOpTiling<weft::AddOp, arith::AddFOp>,
        WeftBinaryOpTiling<weft::SubOp, arith::SubFOp>,
        WeftBinaryOpTiling<weft::MaxOp, arith::MaxNumFOp>,
        WeftBinaryOpTiling<SoftmaxRebaseDeltaOp, arith::MaxNumFOp>,
        WeftBinaryOpTiling<weft::MulOp, arith::MulFOp>,
        WeftBinaryOpTiling<weft::DivOp, arith::DivFOp>>(context);
    if (failed(applyPartialConversion(kernel, target, std::move(patterns)))) {
      convertLayoutInfo.clear();
      s_info = nullptr;
      signalPassFailure();
      return;
    }
    convertLayoutInfo.clear();
    s_info = nullptr;

    // 用 FromThreadTile 的 threadTile 替换配对的 ToThreadTile 结果；
    // FromThreadTile 仍有 block-tile 使用者时必须保留。
    foldThreadTilePairs(kernel);

    foldIncompleteTileIO(kernel);
    eraseTriviallyDeadOps(kernel);
    promoteSingleIterationAffineFors(kernel);
    // Shared storage planning is deferred until after fragment scheduling.
  }
};

} // namespace

// 第一阶段的工厂入口，对应命令行 --convert-weftbase-to-thread。
std::unique_ptr<mlir::Pass> createConvertWeftBaseToThreadLevelIRPass() {
  return std::make_unique<ConvertWeftBaseToThreadLevelIR<false>>();
}

std::unique_ptr<mlir::Pass> createConvertWeftBaseToFragmentIRPass() {
  return std::make_unique<ConvertWeftBaseToThreadLevelIR<true>>();
}

namespace {
// Pass: PromoteGemmMatrixLoads（weft-promote-gemm-matrix-loads）   优化汇总.py 第 5 项，block 阶段
// 作用：把 promoteGemmMatrixLoads 提到 fragment lowering 之前单独运行，让后续 Pass 能看到显式的矩阵读。
// 它自己跑一遍布局分析（layouts），wmmaLayout 必须和后面的 ConvertWeftBaseToFragmentIR 保持一致。
class PromoteGemmMatrixLoadsPass
    : public PassWrapper<PromoteGemmMatrixLoadsPass, OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PromoteGemmMatrixLoadsPass)
  explicit PromoteGemmMatrixLoadsPass(std::string method = "auto") {
    wmmaLayout = method;
  }
  PromoteGemmMatrixLoadsPass(const PromoteGemmMatrixLoadsPass &other)
      : PassWrapper(other) {}
  Option<std::string> wmmaLayout{*this, "wmma-layout",
      llvm::cl::desc("Match the thread tiling WMMA layout method"),
      llvm::cl::init("auto")};
  StringRef getArgument() const final { return "weft-promote-gemm-matrix-loads"; }
  StringRef getDescription() const final {
    return "Select collective shared-to-register matrix reads for GEMM B";
  }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<weft::WeftDialect>();
  }
  void runOnOperation() override {
    auto kernel = getOperation();
    bool hasGemm = false;
    kernel.walk([&](weft::GemmOp op) { hasGemm |= !isTiled(op); });
    if (!kernel->hasAttr("thread_num") || !hasGemm) return;
    StringRef method = wmmaLayout;
    if (method != "auto" && method != "shared" && method != "shuffle" &&
        method != "b-permute" && method != "inner-inst-b-permute") {
      kernel.emitError("wmma-layout must be auto, shared, shuffle, b-permute, or inner-inst-b-permute");
      return signalPassFailure();
    }
    if (method != "auto") {
      selectGemmAInputLayoutMethod(kernel, method);
      planWmmaLayoutConversions(kernel, /*contiguousOutputs=*/true);
    }
    splitMultiUseZeroOps(kernel);
    auto *hw = GetActiveHWSpecification(&getContext());
    auto *layouts = LowerInfoAnalysis::run(kernel, hw->getKind(), hw->getVersion());
    if (!layouts) return signalPassFailure();
    adaptGemmReductionLayouts(kernel, *layouts);
    promoteGemmMatrixLoads(kernel, *layouts, *hw);
  }
};
} // namespace

std::unique_ptr<Pass> createPromoteGemmMatrixLoadsPass(std::string wmmaLayout) {
  return std::make_unique<PromoteGemmMatrixLoadsPass>(wmmaLayout);
}

namespace{

// Finalization uses the layout recorded on the bridge, never the expired
// LowerInfo analysis. Packed coordinates are [br, iu, wr, reg] per axis.
// 第二阶段的轻量布局解码器，完全从桥接属性获得地址计算信息。
// read 校验并读取 map/形状/分层参数；indices 把线程局部 iv 映射到 block 地址。
// 它复现 buildMappedAccessIndices 的分解公式，但不要求旧 LowerInfoMap 仍有效。
struct ThreadTileAccess {
  AffineMap map;
  coordXY_t widths, repeats, unroll, regOrder, repeatOrder;
  int64_t ignoreDim = -1;

  // 校验静态 rank 1/2、相同 rank 和元素类型；有 tile_layout 时还校验七输入
  // 二输出 map、ignore_dim 和正的分层尺寸/合法 order。
  // 没有布局属性只接受 block 与 thread 同 shape，表示已经是线程连续切片。
  LogicalResult read(Operation *op, ShapedType block, ShapedType thread) {
    if ((isa<VectorType>(block) && cast<VectorType>(block).isScalable()) ||
        (isa<VectorType>(thread) && cast<VectorType>(thread).isScalable()))
      return failure();
    if (!block.hasStaticShape() || !thread.hasStaticShape() ||
        block.getRank() != thread.getRank() || block.getRank() < 1 ||
        block.getRank() > 2 ||
        block.getElementType() != thread.getElementType())
      return failure();
    auto attr = op->getAttrOfType<AffineMapAttr>("tile_layout");
    if (!attr)
      return success(block.getShape() == thread.getShape());
    map = attr.getValue();
    auto ignored = op->getAttrOfType<IntegerAttr>("ignore_dim");
    if (!ignored || ignored.getInt() < -1 || ignored.getInt() > 1 ||
        map.getNumDims() != 7 || map.getNumSymbols() != 0 ||
        map.getNumResults() != 2)
      return failure();
    ignoreDim = ignored.getInt();
    auto pair = [&](StringRef name, coordXY_t &out, bool order = false) {
      auto a = op->getAttrOfType<DenseI64ArrayAttr>(name);
      if (!a || a.size() != 2)
        return false;
      out = {a[0], a[1]};
      return order ? ((a[0] == 0 && a[1] == 1) ||
                      (a[0] == 1 && a[1] == 0))
                   : a[0] > 0 && a[1] > 0;
    };
    return success(pair("thread_widths", widths) &&
                   pair("warp_repeat", repeats) &&
                   pair("warp_inst_unroll", unroll) &&
                   pair("thread_creg_order", regOrder, true) &&
                   pair("warp_repeat_order", repeatOrder, true));
  }

  // 由 packed iv 拆出 br/iu/wr/reg，按属性中的 order 展平，再调用保存的 map。
  // 无 map 则直接返回局部 iv；单例轴或二维 ignore_dim 轴固定为 0。
  // 此处仍返回 tile 内坐标，buffer_view 的物理偏移由另一个 pattern 合成。
  SmallVector<Value> indices(OpBuilder &b, Location loc, Value tid,
                             ArrayRef<Value> ivs, ShapedType block) const {
    if (!map)
      return SmallVector<Value>(ivs);
    Value zero = createIndexConstant(b, loc, 0);
    SmallVector<Value> br, iu, wr, reg;
    for (unsigned axis = 0; axis < 2; ++axis) {
      Value iv = axis < ivs.size() ? ivs[axis] : zero;
      if (ivs.size() == 1 && ignoreDim == 0)
        iv = axis == 1 ? ivs[0] : zero;
      int64_t repeatWidth = widths[axis] * repeats[axis];
      br.push_back(floorDivBy(b, loc, iv, repeatWidth * unroll[axis]));
      iu.push_back(modBy(b, loc, floorDivBy(b, loc, iv, repeatWidth),
                         unroll[axis]));
      wr.push_back(modBy(b, loc, floorDivBy(b, loc, iv, widths[axis]),
                         repeats[axis]));
      reg.push_back(modBy(b, loc, iv, widths[axis]));
    }
    SmallVector<Value> operands{
        tid, br[0], br[1], iu[0], iu[1],
        flattenXY(b, loc, wr, repeatOrder, repeats),
        flattenXY(b, loc, reg, regOrder, widths)};
    SmallVector<Value> result;
    for (unsigned dim = 0; dim < ivs.size(); ++dim) {
      unsigned axis = ivs.size() == 1 && ignoreDim == 0 ? 1 : dim;
      if (block.getDimSize(dim) == 1 ||
          (ivs.size() == 2 && ignoreDim == axis))
        result.push_back(zero);
      else
        result.push_back(b.create<affine::AffineApplyOp>(
            loc, map.getSubMap({axis}), operands));
    }
    return result;
  }
};

// Fold a view into each scalar memory access, preserving the original buffer's
// physical strides. In particular, a K slice keeps the full K row stride.
// Leave unsupported/escaping uses visible for the finalization diagnostic.
// 把 buffer_view 折叠到每个标量 memref/affine load/store 的访问地址中。
// 一次重写一个用户，贪心驱动重复执行；无用户时删除 view。
// 保留底层 buffer 的真实 stride；不支持或逃逸的用户留给最终诊断报告。
class BufferViewFinalization : public OpRewritePattern<weft::BufferViewOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(weft::BufferViewOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getView().use_empty()) {
      rewriter.eraseOp(op);
      return success();
    }
    SmallVector<Operation *> users(op.getView().getUsers().begin(),
                                   op.getView().getUsers().end());
    llvm::SmallPtrSet<Operation *, 16> visited;
    bool changed = false;
    for (Operation *user : users) {
      if (!visited.insert(user).second)
        continue;
      Value buffer = op.getView(), stored;
      SmallVector<Value> indices;
      AffineMap map;
      if (auto load = dyn_cast<memref::LoadOp>(user)) {
        if (load.getMemref() != buffer)
          continue;
        indices.assign(load.getIndices().begin(), load.getIndices().end());
      } else if (auto store = dyn_cast<memref::StoreOp>(user)) {
        if (store.getMemref() != buffer)
          continue;
        stored = store.getValueToStore();
        indices.assign(store.getIndices().begin(), store.getIndices().end());
      } else if (auto load = dyn_cast<affine::AffineLoadOp>(user)) {
        if (load.getMemRef() != buffer)
          continue;
        map = load.getAffineMap();
        indices.assign(load.getMapOperands().begin(), load.getMapOperands().end());
      } else if (auto store = dyn_cast<affine::AffineStoreOp>(user)) {
        if (store.getMemRef() != buffer)
          continue;
        stored = store.getValueToStore();
        map = store.getAffineMap();
        indices.assign(store.getMapOperands().begin(), store.getMapOperands().end());
      } else if (auto vload = dyn_cast<vector::LoadOp>(user)) {
        if (vload.getBase() != buffer)
          continue;
        indices.assign(vload.getIndices().begin(), vload.getIndices().end());
      } else if (auto vstore = dyn_cast<vector::StoreOp>(user)) {
        if (vstore.getBase() != buffer)
          continue;
        stored = vstore.getValueToStore();
        indices.assign(vstore.getIndices().begin(), vstore.getIndices().end());
      } else if (auto read = dyn_cast<weft::ReadMatrixFromShmOp>(user)) {
        if (read.isBlockForm() || read.getSrc() != buffer) continue;
        indices.assign(read.getIndices().begin(), read.getIndices().end());
      } else {
        continue;
      }
      rewriter.setInsertionPoint(user);
      if (map) {
        SmallVector<Value> coordinates;
        for (unsigned dim = 0; dim < map.getNumResults(); ++dim)
          coordinates.push_back(composeAccessIndex(
              rewriter, user->getLoc(), map.getSubMap({dim}), indices));
        indices = std::move(coordinates);
      }
      resolveViewAccess(rewriter, user->getLoc(), buffer, indices);
      if (auto read = dyn_cast<weft::ReadMatrixFromShmOp>(user)) {
        rewriter.replaceOpWithNewOp<weft::ReadMatrixFromShmOp>(read,
            read.getResult().getType(), buffer, indices, read.getM(), read.getN(),
            read.getElementBitWidth(), read.getTranspose(), read.getAlt(), read.getOffset());
      } else if (auto vstore = dyn_cast<vector::StoreOp>(user)) {
        auto align = vstore->getAttrOfType<IntegerAttr>("weft.alignment");
        auto replaced = rewriter.replaceOpWithNewOp<vector::StoreOp>(
            vstore, stored, buffer, indices);
        if (align) replaced->setAttr("weft.alignment", align);
      } else if (auto vload = dyn_cast<vector::LoadOp>(user)) {
        auto align = vload->getAttrOfType<IntegerAttr>("weft.alignment");
        auto replaced = rewriter.replaceOpWithNewOp<vector::LoadOp>(
            vload, vload.getVectorType(), buffer, indices);
        if (align) replaced->setAttr("weft.alignment", align);
      } else if (stored) {
        if (map)
          rewriter.replaceOpWithNewOp<affine::AffineStoreOp>(
              user, stored, buffer, indices);
        else
          rewriter.replaceOpWithNewOp<memref::StoreOp>(
              user, stored, buffer, indices);
      } else {
        if (map)
          rewriter.replaceOpWithNewOp<affine::AffineLoadOp>(user, buffer, indices);
        else
          rewriter.replaceOpWithNewOp<memref::LoadOp>(user, buffer, indices);
      }
      changed = true;
    }
    if (op.getView().use_empty()) {
      rewriter.eraseOp(op);
      changed = true;
    }
    return success(changed);
  }
};

// 消除 weft.cast。普通标量/vector 直接数值转换；memref 表示的 block 值
// 先从生产者 From 或消费者 To 获取线程布局，再构造 To -> 数值转换 -> From。
// 这样后续可折叠桥接，让只需寄存器转换的操作保留在线程内部。
class CastFinalization : public OpRewritePattern<weft::CastOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(weft::CastOp op,
                                PatternRewriter &rewriter) const override {
    Value input = op.getOperand();
    Type resultType = op.getResult().getType();
    if (!isa<MemRefType>(input.getType()) && !isa<MemRefType>(resultType)) {
      auto converted = finalizeNumericCast(rewriter, op.getLoc(), input, resultType);
      if (failed(converted))
        return rewriter.notifyMatchFailure(op, "unsupported numeric conversion");
      rewriter.replaceOp(op, *converted);
      return success();
    }
    // Cast the owned registers, then keep the block representation for users.
    // The following bridge fold removes it without allocating a block buffer.
    Operation *layout = nullptr;
    VectorType threadType;
    if (auto from = input.getDefiningOp<weft::FromThreadTileOp>()) {
      layout = from;
      auto type = cast<ShapedType>(from.getThreadTile().getType());
      threadType = VectorType::get(type.getShape(), type.getElementType());
    } else {
      for (auto user : op.getResult().getUsers()) {
        if (auto to = dyn_cast<weft::ToThreadTileOp>(user)) {
          layout = to;
          auto type = cast<ShapedType>(to.getResult().getType());
          threadType = VectorType::get(type.getShape(), getElementTypeOrSelf(input.getType()));
          break;
        }
      }
    }
    if (!layout || !isa<MemRefType>(resultType))
      return rewriter.notifyMatchFailure(op, "memref cast needs a thread layout");
    auto to = rewriter.create<weft::ToThreadTileOp>(op.getLoc(), threadType, input);
    to->setAttrs(layout->getAttrs());
    auto converted = finalizeNumericCast(rewriter, op.getLoc(), to,
        VectorType::get(threadType.getShape(), getElementTypeOrSelf(resultType)));
    if (failed(converted)) {
      rewriter.eraseOp(to);
      return rewriter.notifyMatchFailure(op, "unsupported numeric conversion");
    }
    auto from = rewriter.create<weft::FromThreadTileOp>(op.getLoc(), resultType, *converted);
    from->setAttrs(layout->getAttrs());
    rewriter.replaceOp(op, from.getResult());
    return success();
  }
};

// Move the explicit representation boundary across affine loop carriers. This
// keeps only owned registers live across iterations and also exposes layout
// changes at loop exits as To(From(...)), where they can be handled explicitly.
// 在满足条件时，把 affine.for 的 block vector 携带值缩为 thread vector。
// 要求 yield 来自 From，线程侧为 vector，且 iter_arg/循环结果仅被 To 使用。
// memref 形状的 SSA tile 还要求 init 来自 From(vector)，避免把可变物理内存
// 的读取移出循环。不是对任意 memref 携带值或 scf.for 的通用类型转换。
// 循环前对 init 加 To；新循环携带线程值；循环体入口暂加 From 兼容旧用户；
// yield 改交线程值；循环出口再 From 恢复外部接口，之后折叠冗余桥接。
// 这解释了第一阶段为何能先保留 block 签名，第二阶段再收缩活跃寄存器集合。
class ThreadTileLoopFinalization : public OpRewritePattern<affine::AffineForOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(affine::AffineForOp op,
                                PatternRewriter &rewriter) const override {
    auto yield = cast<affine::AffineYieldOp>(op.getBody()->getTerminator());
    SmallVector<weft::FromThreadTileOp> carriers(op.getNumResults());
    bool changed = false;
    auto onlyToUsers = [](Value value) {
      return llvm::all_of(value.getUsers(), [](Operation *user) {
        return isa<weft::ToThreadTileOp>(user);
      });
    };
    for (unsigned i = 0; i < op.getNumResults(); ++i) {
      auto from = yield.getOperand(i).getDefiningOp<weft::FromThreadTileOp>();
      auto init = op.getInits()[i].getDefiningOp<weft::FromThreadTileOp>();
      bool valueCarrier = isa<VectorType>(op.getResult(i).getType()) ||
          (isa<MemRefType>(op.getResult(i).getType()) && init &&
           isa<VectorType>(init.getThreadTile().getType()));
      if (from && valueCarrier &&
          isa<VectorType>(from.getThreadTile().getType()) &&
          from.getResult().getType() != from.getThreadTile().getType() &&
          onlyToUsers(op.getRegionIterArgs()[i]) && onlyToUsers(op.getResult(i))) {
        carriers[i] = from;
        changed = true;
      }
    }
    if (!changed)
      return failure();
    auto loc = op.getLoc();
    SmallVector<Value> initial(op.getInits());
    for (unsigned i = 0; i < carriers.size(); ++i) {
      if (!carriers[i])
        continue;
      auto to = rewriter.create<weft::ToThreadTileOp>(
          loc, carriers[i].getThreadTile().getType(), initial[i]);
      to->setAttrs(carriers[i]->getAttrs());
      initial[i] = to;
    }
    auto loop = rewriter.create<affine::AffineForOp>(
        loc, op.getLowerBoundOperands(), op.getLowerBoundMap(),
        op.getUpperBoundOperands(), op.getUpperBoundMap(), op.getStepAsInt(), initial);
    for (auto attr : op->getDiscardableAttrs())
      loop->setAttr(attr.getName(), attr.getValue());
    rewriter.setInsertionPointToStart(loop.getBody());
    SmallVector<Value> arguments{loop.getInductionVar()};
    for (unsigned i = 0; i < carriers.size(); ++i) {
      Value arg = loop.getRegionIterArgs()[i];
      if (carriers[i]) {
        auto from = rewriter.create<weft::FromThreadTileOp>(
            loc, op.getRegionIterArgs()[i].getType(), arg);
        from->setAttrs(carriers[i]->getAttrs());
        arg = from;
      }
      arguments.push_back(arg);
    }
    rewriter.modifyOpInPlace(yield, [&] {
      for (unsigned i = 0; i < carriers.size(); ++i)
        if (carriers[i])
          yield.setOperand(i, carriers[i].getThreadTile());
    });
    // The builder only inserts an implicit terminator for loops without inits.
    if (!loop.getBody()->empty() &&
        loop.getBody()->back().hasTrait<OpTrait::IsTerminator>())
      rewriter.eraseOp(&loop.getBody()->back());
    rewriter.mergeBlocks(op.getBody(), loop.getBody(), arguments);
    rewriter.setInsertionPointAfter(loop);
    SmallVector<Value> results(loop.getResults());
    for (unsigned i = 0; i < carriers.size(); ++i) {
      if (!carriers[i])
        continue;
      auto from = rewriter.create<weft::FromThreadTileOp>(
          loc, op.getResult(i).getType(), results[i]);
      from->setAttrs(carriers[i]->getAttrs());
      results[i] = from;
    }
    rewriter.replaceOp(op, results);
    return success();
  }
};

// Copy destinations already have an explicit block writeback. A dominating
// whole-tile store initializes their scratch storage, so do not read the
// (possibly still uninitialized) block allocation before that store.
// 判断 To 产生的线程 memref 是否先被一个全 tile、零起点 vector.store 覆盖，
// 且该 store 支配所有其他使用。若是，可只分配 scratch 而不读取旧 block 内容。
// 这是避免无意义/未初始化读取的保守判断，不证明任意标量循环都能完全覆盖。
static bool isFullyOverwritten(weft::ToThreadTileOp op, MemRefType type) {
  for (Operation *user : op.getResult().getUsers()) {
    auto store = dyn_cast<vector::StoreOp>(user);
    if (!store || store.getBase() != op.getResult() ||
        store.getVectorType().getShape() != type.getShape() ||
        !llvm::all_of(store.getIndices(), [](Value index) {
          auto c = index.getDefiningOp<arith::ConstantIndexOp>();
          return c && c.value() == 0;
        }))
      continue;
    DominanceInfo dominance(op->getParentOfType<func::FuncOp>());
    if (llvm::all_of(op.getResult().getUsers(), [&](Operation *other) {
          return other == user || dominance.properlyDominates(user, other);
        }))
      return true;
  }
  return false;
}

// 物化 To 时的逐元素读取器：先取得 block 坐标，再从 memref load 或
// block vector extract，最后插入线程 vector 的局部 iv 位置。
struct ReadThreadTileElement {
  OpBuilder &builder;
  Location loc;
  Value source, tid;
  ShapedType blockType;
  const ThreadTileAccess &access;
  // 读取当前线程负责的一个逻辑元素，并返回更新后的线程 vector。
  Value emit(ArrayRef<Value> ivs, Value tile) {
    auto indices = access.indices(builder, loc, tid, ivs, blockType);
    Value scalar;
    if (isa<MemRefType>(blockType))
      scalar = builder.create<memref::LoadOp>(loc, source, indices);
    else
      scalar = builder.create<vector::ExtractOp>(
          loc, source, SmallVector<OpFoldResult>(indices.begin(), indices.end()));
    return scalar;
  }
};

// 将逻辑 ToThreadTile 桥接落地：同布局桥接抵消；不同布局经 shared 交换；
// 普通来源按映射读入线程 tile；GEMM fragment 来源只在 extract 使用点加载。
class ToThreadTileFinalization : public OpRewritePattern<weft::ToThreadTileOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(weft::ToThreadTileOp op,
                                PatternRewriter &rewriter) const override {
    auto block = cast<ShapedType>(op.getBlockTile().getType());
    auto thread = cast<ShapedType>(op.getResult().getType());
    ThreadTileAccess access;
    if (failed(access.read(op, block, thread)))
      return rewriter.notifyMatchFailure(op, "invalid or missing tile layout");
    auto memref = dyn_cast<MemRefType>(thread);
    if (memref && (!memref.getLayout().isIdentity() ||
                   memref.getMemorySpaceAsInt() != 0))
      return rewriter.notifyMatchFailure(op, "expected private thread scratch");
    auto loc = op.getLoc();
    Value source = op.getBlockTile();
    // fragment_source 的所有用户必须是同一 block 中的标量 extract。
    // 先完整验证用户，再逐个把线程位置映射成物理地址并替换为 memref.load；
    // 动态的 m/n/k 起点仍留在 fragment 循环内，供后续预取调度使用。
    auto materializeFragment = [&](Value buffer, ShapedType physical,
                                   const ThreadTileAccess &mapping) -> LogicalResult {
      SmallVector<vector::ExtractOp> reads;
      for (Operation *user : op.getResult().getUsers()) {
        auto read = dyn_cast<vector::ExtractOp>(user);
        if (!read || read->getBlock() != op->getBlock() || isa<VectorType>(read.getType()))
          return failure();
        reads.push_back(read);
      }
      Value tid = mapping.map ? findThreadIdxOp(op, rewriter) : Value{};
      for (auto read : reads) {
        rewriter.setInsertionPoint(read);
        SmallVector<Value> positions;
        for (OpFoldResult index : read.getMixedPosition())
          positions.push_back(isa<Value>(index) ? cast<Value>(index)
              : createIndexConstant(rewriter, loc, cast<IntegerAttr>(cast<Attribute>(index)).getInt()));
        auto indices = mapping.indices(rewriter, loc, tid, positions, physical);
        rewriter.replaceOpWithNewOp<memref::LoadOp>(read, buffer, indices);
      }
      rewriter.eraseOp(op);
      return success();
    };
    bool exchanged = false;
    if (auto from = source.getDefiningOp<weft::FromThreadTileOp>()) {
      // This also handles the temporary pair emitted by writeBackBlockTile.
      auto fromAttrs = NamedAttrList(from->getAttrs());
      auto toAttrs = NamedAttrList(op->getAttrs());
      fromAttrs.erase("weft.fragment_source");
      toAttrs.erase("weft.fragment_source");
      // block_repeat budgets the full tile; it is absent from the per-element
      // address mapping. Actual thread shapes are checked below. In particular,
      // broadcasting a loop-carried rowsum changes this budget, not its values.
      fromAttrs.erase("block_repeat");
      toAttrs.erase("block_repeat");
      // A shared producer can feed several consumers without an explicit
      // ConvertLayoutOp at each use. Prove bridge equivalence from actual
      // coordinates too; comparing metadata alone would rematerialize the
      // entire block in LDS for every additional consumer.
      bool sameCoordinates = false;
      auto vectorType = dyn_cast<VectorType>(thread);
      ThreadTileAccess sourceAccess;
      auto kernel = op->getParentOfType<func::FuncOp>();
      auto threads = kernel ? kernel->getAttrOfType<IntegerAttr>("thread_num")
                            : IntegerAttr{};
      if (vectorType && from.getThreadTile().getType() == thread && threads &&
          access.map && succeeded(sourceAccess.read(from, block, thread)) &&
          sourceAccess.map) {
        auto effective = [&](const ThreadTileAccess &a) {
          return effectiveThreadTileMap(a.map, a.widths, a.repeats, a.unroll,
              a.regOrder, a.repeatOrder, a.ignoreDim, block, vectorType);
        };
        sameCoordinates = sameThreadTileCoordinates(effective(sourceAccess),
            effective(access), vectorType, threads.getInt());
      }
      if (fromAttrs == toAttrs || sameCoordinates) {
        Value replacement = from.getThreadTile();
        if (replacement.getType() == thread) {
          rewriter.replaceOp(op, replacement);
          return success();
        }
        auto storageType = dyn_cast<MemRefType>(replacement.getType());
        auto vectorType = dyn_cast<VectorType>(thread);
        if (storageType && vectorType &&
            storageType.getShape() == vectorType.getShape() &&
            storageType.getElementType() == vectorType.getElementType() &&
            storageType.isLastDimUnitStride()) {
          if (op->hasAttr("weft.fragment_source"))
            return materializeFragment(replacement, storageType, ThreadTileAccess{});
          SmallVector<Value> zeros(thread.getRank(), createIndexConstant(rewriter, loc, 0));
          rewriter.replaceOpWithNewOp<vector::LoadOp>(op, vectorType, replacement, zeros);
          return success();
        }
        return rewriter.notifyMatchFailure(op, "incompatible thread storage");
      }
      if (auto splat = getStaticSplatValue(from.getThreadTile());
          splat && splat->getType() == thread.getElementType()) {
        auto vectorType = VectorType::get(thread.getShape(), thread.getElementType());
        Value constant = rewriter.create<arith::ConstantOp>(
            loc, vectorType, DenseElementsAttr::get(vectorType, *splat));
        if (memref) {
          Value storage = rewriter.create<memref::AllocaOp>(loc, memref);
          if (!isFullyOverwritten(op, memref)) {
            SmallVector<Value> zeros(thread.getRank(), createIndexConstant(rewriter, loc, 0));
            rewriter.create<vector::StoreOp>(loc, constant, storage, zeros);
          }
          rewriter.replaceOp(op, storage);
        } else {
          rewriter.replaceOp(op, constant);
        }
        return success();
      }
      auto info = findLowerInfoForValue(source, op);
      if (!info || !isa<VectorType>(thread))
        return rewriter.notifyMatchFailure(op, "unsupported thread layout transition");
      auto scratchType = MemRefType::get(block.getShape(), block.getElementType(),
          AffineMap{}, rewriter.getI64IntegerAttr(int(weftMs::Shared)));
      source = rewriter.create<memref::AllocOp>(loc, scratchType);
      writeBackBlockTile(op.getBlockTile(), source, *info, rewriter, loc);
      block = scratchType;
      exchanged = true;
    }
    if (op->hasAttr("weft.fragment_source") && isa<MemRefType>(block) && !exchanged)
      return materializeFragment(source, block, access);
    Value storage;
    if (memref) {
      storage = rewriter.create<memref::AllocaOp>(loc, memref);
      if (isFullyOverwritten(op, memref)) {
        rewriter.replaceOp(op, storage);
        return success();
      }
    }
    auto vectorType = VectorType::get(thread.getShape(), thread.getElementType());
    Value initial = rewriter.create<arith::ConstantOp>(
        loc, vectorType, rewriter.getZeroAttr(vectorType));
    Value tid = access.map ? findThreadIdxOp(op, rewriter) : Value{};
    ReadThreadTileElement element{rewriter, loc, source, tid, block, access};
    auto unroll = op->getAttrOfType<BoolAttr>("weft.loopUnrollFull");
    SmallVector<int64_t> fragment(thread.getShape());
    if (access.map) {
      for (unsigned dim = 0; dim < fragment.size(); ++dim) {
        unsigned axis = fragment.size() == 1 && access.ignoreDim == 0 ? 1 : dim;
        fragment[dim] = thread.getDimSize(dim) == 1 ? 1
            : access.widths[axis] * access.repeats[axis];
      }
    }
    FragmentTileLoopNest loops(rewriter, loc, thread.getShape(),
                            {"tiled", "load_fragment", unroll && unroll.getValue()},
                            fragment);
    Value tile = loops.emit(initial, element);
    if (exchanged)
      rewriter.create<gpu::BarrierOp>(loc);
    if (storage) {
      SmallVector<Value> zeros(thread.getRank(), createIndexConstant(rewriter, loc, 0));
      rewriter.create<vector::StoreOp>(loc, tile, storage, zeros);
      tile = storage;
    }
    rewriter.replaceOp(op, tile);
    return success();
  }
};

// copy_to_reg already has a thread-shaped result and needs no redistribution.
// 带 tile_layout 的等类型 From 只有在单元素向量时才可直接消除。
// 它不负责把分散在多个线程的值聚合为真实 block 矩阵。
class FromThreadVectorFinalization : public OpRewritePattern<weft::FromThreadTileOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(weft::FromThreadTileOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getResult().getType() != op.getThreadTile().getType())
      return failure();
    // A fully reduced 1x1 tile is already replicated in each lane. Its
    // affine loop carrier has the same type before and after thread tiling.
    auto vec = dyn_cast<VectorType>(op.getResult().getType());
    if (op->hasAttr("tile_layout") && (!vec || vec.getNumElements() != 1))
      return failure();
    rewriter.replaceOp(op, op.getThreadTile());
    return success();
  }
};

// Thread scratch used only to store one vector and read it back is an SSA
// value in disguise. Reject aliases/escaping uses and additional writes, so
// forwarding never changes observable memory or crosses a possible clobber.
// 把只用于“一次 vector.store + 若干同位置 vector.load”的私有 alloca
// 转发为原 SSA vector，要求 store 支配所有 load、类型/索引匹配、没有其他用户。
// 拒绝别名、逃逸和额外写入，避免把可能变化的存储错误地当成不变 SSA 值。
class ForwardThreadScratch : public OpRewritePattern<memref::AllocaOp> {
public:
  using OpRewritePattern::OpRewritePattern;
  LogicalResult matchAndRewrite(memref::AllocaOp op,
                                PatternRewriter &rewriter) const override {
    if (op.getType().getMemorySpaceAsInt() != 0)
      return failure();
    vector::StoreOp store;
    SmallVector<vector::LoadOp> loads;
    for (Operation *user : op.getResult().getUsers()) {
      if (auto write = dyn_cast<vector::StoreOp>(user)) {
        if (store || write.getBase() != op.getResult())
          return failure();
        store = write;
      } else if (auto read = dyn_cast<vector::LoadOp>(user)) {
        if (read.getBase() != op.getResult())
          return failure();
        loads.push_back(read);
      } else {
        return failure();
      }
    }
    if (!store || loads.empty())
      return failure();
    DominanceInfo dominance(op->getParentOfType<func::FuncOp>());
    for (auto load : loads) {
      if (load.getType() != store.getValueToStore().getType() ||
          !llvm::equal(load.getIndices(), store.getIndices()) ||
          !dominance.properlyDominates(store.getOperation(), load.getOperation()))
        return failure();
    }
    for (auto load : loads)
      rewriter.replaceOp(load, store.getValueToStore());
    rewriter.eraseOp(store);
    rewriter.eraseOp(op);
    return success();
  }
};

#undef  GEN_PASS_DEF_CONVERTWEFTBASETOTHREADLEVELIR
#define GEN_PASS_DEF_FINALIZETHREADTILING
#include "Conversion/WeftToBase/Passes.h.inc"


// Pass: FinalizeThreadTiling（finalize-thread-tiling）   优化汇总.py 第 14 项，thread 阶段
// 注意：优化汇总.py 在这一项记录的“布局转换移出循环”不在这个 Pass 里，见 sinkLoopLayoutConversions。
// 这个 Pass 本身做的是 lowering：消除桥接，把逻辑访问变成实际访存。
// 第二阶段 pass，消除线程 tiling 的中间表示。
// 顺序有语义意义：先 cast/循环携带值重写和桥接抵消，再实际展开访存，
// 随后消除纯暂存、检查是否仍有 To/From/view/cast。
// fragment 循环在此保留；共享内存复用和标记循环展开由后续 pass 完成。
// 最终检查失败表示存在尚不支持的布局或使用方式，不会假装已经完成 lowering。
// WarpMmaRROp 等并不由这里全部降成机器指令；它仍需后续专门的转换 pass。
class FinalizeThreadTiling : public impl::FinalizeThreadTilingBase< FinalizeThreadTiling>{
public:
  // Async tile operations retain whole descriptors until target lowering.
  // Ordinary accesses fold buffer_view into indices instead. Materialize only
  // the async users, preserving physical strides and nested view origins.
  static Value materializeAsyncView(Value value, OpBuilder &b, Location loc) {
    auto view = value.getDefiningOp<weft::BufferViewOp>();
    if (!view) return value;
    Value source = materializeAsyncView(view.getSource(), b, loc);
    auto sourceType = cast<MemRefType>(source.getType());
    auto type = cast<MemRefType>(value.getType());
    SmallVector<OpFoldResult> offsets, sizes, strides;
    for (unsigned i = 0; i < sourceType.getRank(); ++i) {
      offsets.push_back(b.create<affine::AffineApplyOp>(loc,
          view.getIndexMap().getSubMap({i}), view.getIndices()).getResult());
      int64_t dim = int64_t(i) - (sourceType.getRank() - type.getRank());
      sizes.push_back(b.getIndexAttr(dim < 0 ? 1 : type.getDimSize(dim)));
      strides.push_back(b.getIndexAttr(1));
    }
    MemRefType resultType;
    SmallVector<int64_t> srcStrides;
    int64_t srcOffset = 0;
    if (succeeded(sourceType.getStridesAndOffset(srcStrides, srcOffset))) {
      int64_t leading = sourceType.getRank() - type.getRank();
      SmallVector<int64_t> viewStrides(srcStrides.begin() + leading,
                                       srcStrides.end());
      int64_t subviewOffset = sourceType.getRank() == 0
          ? srcOffset
          : ShapedType::kDynamic;
      auto layout = StridedLayoutAttr::get(b.getContext(), subviewOffset,
                                           viewStrides);
      resultType = MemRefType::get(type.getShape(), sourceType.getElementType(),
                                   layout, sourceType.getMemorySpace());
    } else {
      resultType = cast<MemRefType>(
          memref::SubViewOp::inferRankReducedResultType(
              type.getShape(), sourceType, offsets, sizes, strides));
    }
    return b.create<memref::SubViewOp>(loc, resultType, source, offsets, sizes,
                                       strides);
  }
  // 声明本 pass 会创建的 dialect，让 pass 管理器提前加载相应 IR 定义。
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<weft::WeftDialect, arith::ArithDialect, affine::AffineDialect,
        vector::VectorDialect, math::MathDialect, memref::MemRefDialect,
        gpu::GPUDialect, scf::SCFDialect>();
  }
  // 对当前 func.func 执行本阶段转换；具体处理顺序见下方分支和类说明。
  void runOnOperation() override {
    auto kernel = getOperation();
    if (!kernel->hasAttr("thread_num")){
      return;
    }
    kernel.walk([&](Operation *op) {
      if (!isa<weft::AsyncCopyGmToShmOp>(op)) return;
      OpBuilder b(op);
      for (OpOperand &operand : op->getOpOperands())
        operand.set(materializeAsyncView(operand.get(), b, op->getLoc()));
    });
    // Keep cast/bridge cancellation ahead of materialization, otherwise a
    // register-only conversion would accidentally become a shared-memory copy.
    // 先把类型转换和循环边界移动到线程值上，暴露更多可抵消的 To(From(...))。
    // 若提前物化 load/scratch，原本纯寄存器计算可能变成多余的共享内存搬运。
    RewritePatternSet casts(&getContext());
    casts.add<CastFinalization, ThreadTileLoopFinalization>(&getContext());
    if (failed(applyPatternsGreedily(kernel, std::move(casts)))) {
      signalPassFailure();
      return;
    }
    foldThreadTilePairs(kernel);
    RewritePatternSet patterns(&getContext());
    patterns.add<BufferViewFinalization, ToThreadTileFinalization,
                 FromThreadVectorFinalization>(&getContext());
    if (failed(applyPatternsGreedily(kernel, std::move(patterns)))) {
      signalPassFailure();
      return;
    }
    RewritePatternSet forwarding(&getContext());
    forwarding.add<ForwardThreadScratch>(&getContext());
    if (failed(applyPatternsGreedily(kernel, std::move(forwarding)))) {
      signalPassFailure();
      return;
    }
    eraseTriviallyDeadOps(kernel);
    // 完成中间桥接消除的强制检查：仍有任何桥接/view/cast 就报告具体 op 并失败。
    WalkResult result = kernel.walk([&](Operation *op) {
      if (isa<weft::ToThreadTileOp, weft::FromThreadTileOp,
              weft::BufferViewOp, weft::CastOp>(op)) {
        op->emitError("could not finalize thread tile; unsupported layout or use");
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (result.wasInterrupted()) {
      signalPassFailure();
      return;
    }
    if (failed(lowerCheckedGlobalIO(kernel))) return signalPassFailure();
    RewritePatternSet postCheckedForwarding(&getContext());
    postCheckedForwarding.add<ForwardThreadScratch>(&getContext());
    if (failed(applyPatternsGreedily(kernel, std::move(postCheckedForwarding)))) {
      signalPassFailure();
      return;
    }
    // Shared storage planning is deferred until after fragment scheduling.

    // Fragment regions and loops are deliberately preserved here. The late
    // lower-weft-fragments pass runs only after fusion/software pipelining.

  }
};

}


// 第二阶段的工厂入口，对应命令行 --finalize-thread-tiling。
std::unique_ptr<mlir::Pass> createFinalizeThreadTilingPass(){
  return std::make_unique<FinalizeThreadTiling>();
}

namespace {
// normalizeTypedFragmentIR 使用的规范化模式。fragment 级 Pass 开始前都会调用，让它们看到统一的形状。
//   extract(insert(v, i), i)  ->  v
//   pack(unpack(x))、unpack(pack(x))  抵消
//   load_frag / to_thread(from_thread(t))  坐标证明相同时，直接取 t，省掉内存访问
//   to_thread(物理存储)  展开成逐 fragment 的 load_frag
// Keep memory reads explicit at the fragment level. A whole-tile bridge is
// materialized at its original location, never sunk past an intervening write.
class NormalizeFragmentAccess : public RewritePattern {
public:
  explicit NormalizeFragmentAccess(MLIRContext *ctx)
      : RewritePattern(MatchAnyOpTypeTag(), 1, ctx) {}
  LogicalResult matchAndRewrite(Operation *op, PatternRewriter &b) const override {
    if (auto extract = dyn_cast<ExtractFragOp>(op)) {
      auto insert = extract.getSource().getDefiningOp<InsertFragOp>();
      if (!insert || !llvm::equal(insert.getIndices(), extract.getIndices())) return failure();
      Value value = insert.getValue();
      auto type = cast<FragmentType>(extract.getResult().getType());
      if (cast<FragmentType>(value.getType()).getRegisterType() != type.getRegisterType()) return failure();
      if (value.getType() != type) {
        value = b.create<UnpackFragOp>(op->getLoc(), type.getRegisterType(), value);
        value = b.create<PackFragOp>(op->getLoc(), type, value);
      }
      b.replaceOp(extract, value);
      return success();
    }
    if (auto pack = dyn_cast<PackFragOp>(op)) {
      auto unpack = pack.getSource().getDefiningOp<UnpackFragOp>();
      if (!unpack || unpack.getSource().getType() != pack.getResult().getType())
        return failure();
      b.replaceOp(pack, unpack.getSource());
      return success();
    }
    if (auto unpack = dyn_cast<UnpackFragOp>(op)) {
      auto pack = unpack.getSource().getDefiningOp<PackFragOp>();
      if (!pack) return failure();
      b.replaceOp(unpack, pack.getSource());
      return success();
    }
    auto load = dyn_cast<LoadFragOp>(op);
    auto to = dyn_cast<ToThreadTileOp>(op);
    if (!load && !to) return failure();
    if (to) {
      if (auto type = dyn_cast<VectorType>(to.getType()))
        if (auto splat = getStaticSplatValue(to.getBlockTile());
            splat && splat->getType() == type.getElementType()) {
          b.replaceOpWithNewOp<arith::ConstantOp>(
              to, type, DenseElementsAttr::get(type, *splat));
          return success();
        }
    }
    Value source = load ? load.getSource() : to.getBlockTile();
    auto tile = dyn_cast<VectorType>(load ? load.getTileType() : to.getResult().getType());
    auto block = dyn_cast<ShapedType>(source.getType());
    if (!tile || !block) return failure();
    ThreadTileAccess access;
    if (failed(access.read(op, block, tile))) return failure();
    if (auto from = source.getDefiningOp<FromThreadTileOp>()) {
      if (from.getThreadTile().getType() != tile) return failure();
      ThreadTileAccess producer;
      if (failed(producer.read(from, block, tile))) return failure();
      auto kernel = op->getParentOfType<func::FuncOp>();
      auto threads = kernel ? kernel->getAttrOfType<IntegerAttr>("thread_num") : IntegerAttr{};
      if (!threads || !access.map || !producer.map) return failure();
      auto effective = [&](const ThreadTileAccess &a) {
        return effectiveThreadTileMap(a.map, a.widths, a.repeats, a.unroll,
            a.regOrder, a.repeatOrder, a.ignoreDim, block, tile);
      };
      if (!sameThreadTileCoordinates(effective(producer), effective(access),
                                     tile, threads.getInt())) return failure();
      if (load)
        b.replaceOpWithNewOp<ExtractFragOp>(load, load.getResult().getType(),
                                          from.getThreadTile(), load.getIndices());
      else
        b.replaceOp(to, from.getThreadTile());
      return success();
    }
    if (!to || !isa<MemRefType>(source.getType())) return failure();
    // Only physical storage, not a computed memref-valued tile, is readable.
    Value root = source;
    while (auto view = root.getDefiningOp<BufferViewOp>()) root = view.getSource();
    if (root.getDefiningOp<FromThreadTileOp>()) return failure();
    SmallVector<int64_t> shape(tile.getShape());
    if (access.map)
      for (unsigned d = 0; d < shape.size(); ++d) {
        unsigned axis = shape.size() == 1 && access.ignoreDim == 0 ? 1 : d;
        shape[d] = tile.getDimSize(d) == 1 ? 1 : access.widths[axis] * access.repeats[axis];
        if (tile.getDimSize(d) % shape[d]) return failure();
      }
    auto fragment = VectorType::get(shape, tile.getElementType());
    Value initial = b.create<arith::ConstantOp>(op->getLoc(), tile, b.getZeroAttr(tile));
    auto result = FragmentTileLoopNest(b, op->getLoc(), tile.getShape(),
        {"tiled", "load_fragment"}, shape).emitFragments(initial,
        [&](ArrayRef<Value> origin, Value output) -> Value {
          auto indices = fragmentCoordinates(b, op->getLoc(), origin, fragment);
          auto read = b.create<LoadFragOp>(op->getLoc(), localFragmentType(fragment),
                                         source, indices, TypeAttr::get(tile));
          for (NamedAttribute attr : op->getAttrs()) read->setAttr(attr.getName(), attr.getValue());
          return b.create<InsertFragOp>(op->getLoc(), tile, read, output, indices);
        });
    b.replaceOp(to, result);
    return success();
  }
};
} // namespace

// fragment 阶段的公共规范化。FuseFragmentAccumulator、WeftFragIRReorder、RetainInvariantFragments 都调用。
// 函数里没有 fragment 类型时直接返回。
LogicalResult normalizeTypedFragmentIR(func::FuncOp kernel) {
  bool typed = false;
  kernel.walk([&](Operation *op) {
    typed |= llvm::any_of(op->getResultTypes(), [](Type t) { return isa<FragmentType>(t); });
  });
  if (!typed) return success();
  RewritePatternSet patterns(kernel.getContext());
  patterns.add<ThreadTileLoopFinalization, NormalizeFragmentAccess>(kernel.getContext());
  if (failed(applyPatternsGreedily(kernel, std::move(patterns)))) return failure();
  foldThreadTilePairs(kernel);
  eraseTriviallyDeadOps(kernel);
  bool safe = true;
  kernel.walk([&](scf::IfOp branch) {
    if (branch->hasAttr("weft.block_tile_if") && branch->hasAttr("weft.mask_add_bypass") &&
        getControlUniformity(branch.getCondition()) != ControlUniformity::Workgroup) {
      branch.emitError("block mask bypass requires proven workgroup-uniform control");
      safe = false;
    }
    if (!branch->hasAttr("weft.lazy_rebase")) return;
    auto uniformity = getControlUniformity(branch.getCondition());
    if (uniformity == ControlUniformity::Unknown) {
      branch.emitError("lazy rebase requires proven wave-uniform control"); safe = false;
    }
    OpBuilder b(branch);
    branch->setAttr("weft.block_uniform", b.getBoolAttr(uniformity == ControlUniformity::Workgroup));
    branch->setAttr("weft.wave_uniform", b.getBoolAttr(uniformity != ControlUniformity::Unknown));
    branch.walk([&](Operation *op) {
      if (isa<scf::IfOp, scf::YieldOp, affine::AffineForOp, affine::AffineYieldOp>(op)) return;
      if (!isOrdinaryRegisterComputation(op)) {
        op->emitError("lazy rebase conditional must contain only register computation: ") << op->getName(); safe = false;
      }
    });
  });
  if (!safe) return failure();
  // The small first-iteration choices are pure register computations now.
  // Flatten only proven workgroup-uniform choices nested in a lazy rebase;
  // preserve the outer wave vote so the common path still skips rescaling.
  SmallVector<scf::IfOp> choices;
  kernel.walk<WalkOrder::PostOrder>([&](scf::IfOp branch) {
    auto parent = branch->getParentOfType<scf::IfOp>();
    // Canonicalization may merge the delta/alpha ifs and drop their markers.
    if (!parent || !parent->hasAttr("weft.lazy_rebase") || !branch.getNumResults() ||
        getControlUniformity(branch.getCondition()) != ControlUniformity::Workgroup ||
        !llvm::all_of(branch.getResultTypes(), [](Type t) { return isa<VectorType>(t); }))
      return;
    bool pure = true;
    branch.walk([&](Operation *op) {
      if (op == branch || isa<scf::YieldOp, affine::AffineYieldOp>(op)) return;
      if (auto loop = dyn_cast<affine::AffineForOp>(op)) {
        if (!loop.hasConstantBounds()) pure = false;
        return;
      }
      if (!isOrdinaryRegisterComputation(op)) pure = false;
    });
    if (pure) choices.push_back(branch);
  });
  for (auto branch : choices) {
    auto thenYield = cast<scf::YieldOp>(branch.getThenRegion().front().getTerminator());
    auto elseYield = cast<scf::YieldOp>(branch.getElseRegion().front().getTerminator());
    for (Block *arm : {thenYield->getBlock(), elseYield->getBlock()})
      for (Operation &op : llvm::make_early_inc_range(arm->without_terminator()))
        op.moveBefore(branch);
    OpBuilder b(branch);
    for (auto [result, yes, no] : llvm::zip(branch.getResults(), thenYield.getOperands(), elseYield.getOperands()))
      result.replaceAllUsesWith(b.create<arith::SelectOp>(branch.getLoc(), branch.getCondition(), yes, no));
    branch.erase();
  }
  return success();
}

namespace {
// Keep optional score rescaling at the register-fragment granularity. A wide
// vector PHI otherwise forces LLVM to assemble the unmodified score tile in a
// separate fast block. AMDGPU structurization then adds a Flow branch even
// though that arm performs no arithmetic. Only change the SSA representation:
// all computations, memory operations and the wave predicate stay in place.
// Keep loop-carried O/L/base aggregates intact: splitting those would instead
// introduce state-extraction instructions on the fast edge.
static void splitLazyRebaseScores(func::FuncOp kernel) {
  SmallVector<scf::IfOp> branches;
  auto wide = [](Type type) {
    auto vector = dyn_cast<VectorType>(type);
    return vector && !vector.isScalable() && vector.getElementType().isF32() &&
           vector.getNumElements() > 4;
  };
  kernel.walk<WalkOrder::PostOrder>([&](scf::IfOp branch) {
    auto score = branch->getAttrOfType<IntegerAttr>("weft.lazy_rebase_score");
    if (branch->hasAttr("weft.lazy_rebase") && score && score.getInt() >= 0 &&
        uint64_t(score.getInt()) < branch.getNumResults() &&
        wide(branch.getResult(score.getInt()).getType())) branches.push_back(branch);
  });
  for (auto branch : branches) {
    OpBuilder b(branch);
    auto loc = branch.getLoc();
    unsigned scoreIndex = branch->getAttrOfType<IntegerAttr>("weft.lazy_rebase_score").getInt();
    SmallVector<Type> types;
    for (auto [i, type] : llvm::enumerate(branch.getResultTypes())) {
      if (i != scoreIndex) { types.push_back(type); continue; }
      auto vector = cast<VectorType>(type);
      for (int64_t i = 0; i < vector.getNumElements(); i += 4)
        types.push_back(VectorType::get({std::min<int64_t>(4, vector.getNumElements() - i)},
                                       vector.getElementType()));
    }
    auto next = b.create<scf::IfOp>(loc, types, branch.getCondition(), true);
    next->setAttrs(branch->getAttrs());
    next->removeAttr("weft.lazy_rebase_score");
    next.getThenRegion().takeBody(branch.getThenRegion());
    next.getElseRegion().takeBody(branch.getElseRegion());
    for (Region *region : {&next.getThenRegion(), &next.getElseRegion()}) {
      auto yield = cast<scf::YieldOp>(region->front().getTerminator());
      b.setInsertionPoint(yield);
      SmallVector<Value> values;
      for (auto [i, value] : llvm::enumerate(yield.getOperands())) {
        if (i != scoreIndex) { values.push_back(value); continue; }
        auto vector = cast<VectorType>(value.getType());
        int64_t count = vector.getNumElements();
        Value flat = b.create<vector::ShapeCastOp>(loc,
            VectorType::get({count}, vector.getElementType()), value);
        for (int64_t i = 0; i < count; i += 4)
          values.push_back(b.create<vector::ExtractStridedSliceOp>(loc, flat,
              ArrayRef<int64_t>{i}, ArrayRef<int64_t>{std::min<int64_t>(4, count - i)},
              ArrayRef<int64_t>{1}));
      }
      b.create<scf::YieldOp>(loc, values);
      yield.erase();
    }
    b.setInsertionPointAfter(next);
    unsigned index = 0;
    for (auto [i, result] : llvm::enumerate(branch.getResults())) {
      if (i != scoreIndex) {
        result.replaceAllUsesWith(next.getResult(index++)); continue;
      }
      auto vector = cast<VectorType>(result.getType());
      auto flatType = VectorType::get({vector.getNumElements()}, vector.getElementType());
      Value flat = b.create<arith::ConstantOp>(loc, flatType, b.getZeroAttr(flatType));
      for (int64_t i = 0; i < vector.getNumElements(); i += 4)
        flat = b.create<vector::InsertStridedSliceOp>(loc, next.getResult(index++), flat,
            ArrayRef<int64_t>{i}, ArrayRef<int64_t>{1});
      result.replaceAllUsesWith(b.create<vector::ShapeCastOp>(loc, vector, flat));
    }
    branch.erase();
  }
}

// Pass: ConvertFragmentToThreadIR（convert-fragment-to-thread）   优化汇总.py 第 13 项，thread 阶段
// 作用：把 typed fragment IR 落到线程级 IR。fragment 类型变成寄存器 vector，语义 op 变成实际运算：
//   load_frag        -> to_thread_tile + 切片
//   store_frag       -> 逐元素 affine.store
//   gemm_frag        -> WarpMmaRROp（MMA 指令）
//   reduce_frag      -> 跨 lane 的 shuffle 通信
//   convert_layout_frag -> shuffle 或 LDS 交换
//   elementwise_frag -> arith / math
// 分两步：先统一改所有 SSA 值的类型（包括循环 carrier），再逐个改写 op。
// 这个 Pass 不依赖布局分析，所需的布局都已序列化到 op 属性上。
class ConvertFragmentToThreadIR
    : public PassWrapper<ConvertFragmentToThreadIR, OperationPass<func::FuncOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertFragmentToThreadIR)
  StringRef getArgument() const final { return "convert-fragment-to-thread"; }
  StringRef getDescription() const final { return "Materialize typed fragment operations as thread register IR"; }
  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<WeftDialect, affine::AffineDialect, arith::ArithDialect,
        vector::VectorDialect, math::MathDialect, memref::MemRefDialect, gpu::GPUDialect,
        ROCDL::ROCDLDialect, NVVM::NVVMDialect>();
  }
  void runOnOperation() override {
    llvm::SaveAndRestore<bool> mode(emitTypedFragments, false);
    auto kernel = getOperation();
    // This function pass lowers internal kernel values, not interprocedural
    // ABIs. Do not silently change a callee signature without its callers.
    for (Type type : kernel.getFunctionType().getInputs())
      if (isa<FragmentType>(type)) {
        kernel.emitError("fragment function arguments require interprocedural type conversion");
        return signalPassFailure();
      }
    for (Type type : kernel.getFunctionType().getResults())
      if (isa<FragmentType>(type)) {
        kernel.emitError("fragment function results require interprocedural type conversion");
        return signalPassFailure();
      }
    // work：要改写的 fragment op 和它的 fragment 类型。类型要在改类型之前记下来。
    // unsupported：遇到不认识的 fragment 使用者时报错，不留下半改写的 IR。
    struct Work { Operation *op; FragmentType type; };
    SmallVector<Work> work;
    bool unsupported = false;
    kernel.walk([&](Operation *op) {
      if (isa<LoadFragOp, ExtractFragOp, PackFragOp, GemmFragOp, ElementwiseFragOp,
              BroadcastFragOp, ReduceFragOp, LaneReduceFragOp, ConvertLayoutFragOp, MaskFragOp>(op))
        work.push_back({op, cast<FragmentType>(op->getResult(0).getType())});
      else if (isa<StoreFragOp, InsertFragOp, UnpackFragOp>(op))
        work.push_back({op, cast<FragmentType>(op->getOperand(0).getType())});
      else if ((llvm::any_of(op->getOperandTypes(), [](Type t) { return isa<FragmentType>(t); }) ||
                llvm::any_of(op->getResultTypes(), [](Type t) { return isa<FragmentType>(t); })) &&
               !isa<affine::AffineForOp, affine::AffineYieldOp,
                    scf::ForOp, scf::IfOp, scf::WhileOp, scf::ConditionOp, scf::YieldOp>(op)) {
        op->emitError("unsupported consumer/producer of typed fragment SSA values");
        unsupported = true;
      }
    });
    if (unsupported) return signalPassFailure();
    SmallVector<WaveAnyOp> votes;
    kernel.walk([&](WaveAnyOp op) { votes.push_back(op); });
    auto *activeHW = GetActiveHWSpecification(kernel.getContext());
    for (auto vote : votes) {
      OpBuilder b(vote);
      Value any;
      if (activeHW->getKind() == HW_KIND_NVIDIA) {
        Value mask = b.create<arith::ConstantIntOp>(vote.getLoc(), -1, 32);
        any = b.create<NVVM::VoteSyncOp>(vote.getLoc(), b.getI1Type(), mask,
                                         vote.getPredicate(), NVVM::VoteSyncKind::any);
      } else {
        Value bits = b.create<ROCDL::BallotOp>(vote.getLoc(), b.getI64Type(), vote.getPredicate());
        Value zero = b.create<arith::ConstantIntOp>(vote.getLoc(), 0, 64);
        any = b.create<arith::CmpIOp>(vote.getLoc(), arith::CmpIPredicate::ne, bits, zero);
      }
      vote.replaceAllUsesWith(any);
      vote.erase();
    }
    if (work.empty()) return;
    // Fragments are internal SSA values, including affine/scf loop carriers.
    // Change their representation together, then materialize operations. No
    // analysis pointers or hardware selection are needed in this second pass.
    // convert：fragment 类型 -> 对应的寄存器 vector 类型，其它类型不变。
    auto convert = [](Type type) -> Type {
      if (auto fragment = dyn_cast<FragmentType>(type)) return fragment.getRegisterType();
      return type;
    };
    kernel.walk([&](Operation *op) {
      for (Value result : op->getResults()) result.setType(convert(result.getType()));
      for (Region &region : op->getRegions())
        for (Block &block : region)
          for (BlockArgument arg : block.getArguments()) arg.setType(convert(arg.getType()));
    });
    // 各类 op 的数量，只用于日志。
    unsigned loads = 0, stores = 0, extracts = 0, inserts = 0, gemms = 0, elementwise = 0;
    for (auto [op, type] : work) {
      OpBuilder b(op);
      Location loc = op->getLoc();
      VectorType registers = type.getRegisterType();
      // origins：fragment 网格坐标 * fragment 形状 = thread tile 内的起始坐标。
      auto origins = [&](ValueRange indices) {
        SmallVector<Value> result;
        for (auto [d, index] : llvm::enumerate(indices))
          result.push_back(composeAccessIndex(b, loc,
              b.getAffineDimExpr(0) * registers.getDimSize(d), index));
        return result;
      };
      Value result;
      if (isa<PackFragOp, UnpackFragOp>(op)) {
        result = op->getOperand(0);
      } else if (auto load = dyn_cast<LoadFragOp>(op)) {
        auto bridge = b.create<ToThreadTileOp>(loc, load.getTileType(), load.getSource());
        for (NamedAttribute attr : op->getAttrs())
          if (attr.getName() != "tile_type" && attr.getName() != "reuse_axes" && attr.getName() != "calc_axes")
            bridge->setAttr(attr.getName(), attr.getValue());
        bridge->setAttr("weft.fragment_source", b.getUnitAttr());
        result = transferFragment(b, loc, bridge, registers, origins(load.getIndices()));
        ++loads;
      } else if (auto extract = dyn_cast<ExtractFragOp>(op)) {
        result = transferFragment(b, loc, extract.getSource(), registers, origins(extract.getIndices()));
        ++extracts;
      } else if (auto insert = dyn_cast<InsertFragOp>(op)) {
        result = transferFragment(b, loc, insert.getDestination(), registers,
                                  origins(insert.getIndices()), op->getOperand(0));
        ++inserts;
      } else if (auto store = dyn_cast<StoreFragOp>(op)) {
        ThreadTileAccess access;
        auto memory = cast<MemRefType>(store.getDestination().getType());
        if (failed(access.read(op, memory, cast<VectorType>(store.getTileType())))) {
          op->emitError("invalid serialized fragment store layout");
          return signalPassFailure();
        }
        Value tid;
        if (access.map) tid = b.create<gpu::ThreadIdOp>(loc, gpu::Dimension::x);
        auto start = origins(store.getIndices());
        int64_t vecWidth = 1;
        int64_t provenAlign = 0;
        unsigned elemBits = memory.getElementTypeBitWidth();
        bool isOutputStageShared =
            memory.getMemorySpaceAsInt() == int(weftMs::Shared) &&
            store.getDestination().getDefiningOp() &&
            store.getDestination().getDefiningOp()->hasAttr("weft.output_stage");
        // A block view may look contiguous even when its underlying global
        // argument is transposed. Only pack physically adjacent elements.
        auto rootTy = cast<MemRefType>(getViewBuffer(store.getDestination()).getType());
        if ((memory.getMemorySpaceAsInt() == int(weftMs::Global) || isOutputStageShared) &&
            memory.isLastDimUnitStride() && rootTy.isLastDimUnitStride() &&
            memory.getElementType().isIntOrFloat() &&
            (elemBits == 8 || elemBits == 16 || elemBits == 32) &&
            registers.getRank() >= 1) {
          int64_t elemBytes = elemBits / 8;
          int64_t lastDim = registers.getShape().back();
          for (int64_t cand : {int64_t(8), int64_t(4), int64_t(2)}) {
            if (cand > lastDim || lastDim % cand != 0 || cand * elemBytes > 16)
              continue;
            bool contiguous = false;
            bool alignedCol = false;
            if (!access.map) {
              contiguous = true;
              alignedCol = true;
            } else if (registers.getRank() == 2 && access.ignoreDim == -1 &&
                       access.widths[1] % cand == 0 &&
                       access.widths[0] * access.widths[1] <= 32) {
              auto *ctx = b.getContext();
              SmallVector<AffineExpr, 7> dims6;
              for (unsigned i = 0; i < 6; ++i)
                dims6.push_back(getAffineDimExpr(i, ctx));
              dims6.push_back(getAffineConstantExpr(0, ctx));
              auto rowExpr = access.map.getResult(0);
              auto colExpr = access.map.getResult(1);
              auto makeFlatReg = [&](int64_t r0, int64_t r1) {
                return access.regOrder[0] == 0
                    ? r0 + r1 * access.widths[0]
                    : r1 + r0 * access.widths[1];
              };
              contiguous = true;
              alignedCol = true;
              for (int64_t r0 = 0; contiguous && r0 < access.widths[0]; ++r0) {
                for (int64_t r1Base = 0; contiguous && r1Base < access.widths[1];
                     r1Base += cand) {
                  auto baseDims = dims6;
                  baseDims[6] = getAffineConstantExpr(makeFlatReg(r0, r1Base), ctx);
                  auto row0 = rowExpr.replaceDimsAndSymbols(baseDims, {});
                  auto col0 = colExpr.replaceDimsAndSymbols(baseDims, {});
                  for (int64_t lane = 1; lane < cand; ++lane) {
                    auto laneDims = dims6;
                    laneDims[6] = getAffineConstantExpr(
                        makeFlatReg(r0, r1Base + lane), ctx);
                    auto rowL = rowExpr.replaceDimsAndSymbols(laneDims, {});
                    auto colL = colExpr.replaceDimsAndSymbols(laneDims, {});
                    auto cRow = dyn_cast<AffineConstantExpr>(
                        simplifyAffineExpr(rowL - row0, 6, 0));
                    auto cCol = dyn_cast<AffineConstantExpr>(
                        simplifyAffineExpr(colL - col0, 6, 0));
                    if (!cRow || cRow.getValue() != 0 ||
                        !cCol || cCol.getValue() != lane) {
                      contiguous = false;
                      break;
                    }
                  }
                  if (contiguous && alignedCol) {
                    auto cRem = dyn_cast<AffineConstantExpr>(
                        simplifyAffineExpr(col0 % cand, 6, 0));
                    if (!cRem || cRem.getValue() != 0)
                      alignedCol = false;
                  }
                }
              }
            }
            if (!contiguous) continue;
            vecWidth = cand;
            if (alignedCol) {
              int64_t originAlign = tileOriginAlignment(store.getDestination()).guaranteed;
              SmallVector<int64_t> rootStrides;
              int64_t rootOffset = 0;
              int64_t rowAlign = elemBytes;
              if (succeeded(rootTy.getStridesAndOffset(rootStrides, rootOffset)) &&
                  rootStrides.size() >= 2) {
                int64_t rowStride = rootStrides[rootStrides.size() - 2];
                if (!ShapedType::isDynamic(rowStride) && rowStride > 0)
                  rowAlign = std::gcd<int64_t>(16, rowStride * elemBytes);
              }
              provenAlign = std::gcd<int64_t>(
                  originAlign, std::gcd<int64_t>(rowAlign, vecWidth * elemBytes));
            }
            break;
          }
        }
        if (vecWidth > 1) {
          auto vecTy = VectorType::get({vecWidth}, registers.getElementType());
          for (int64_t reg = 0; reg < registers.getNumElements(); reg += vecWidth) {
            int64_t remaining = reg;
            SmallVector<Value> coords(registers.getRank());
            SmallVector<int64_t> baseOffsets(registers.getRank());
            for (int d = registers.getRank() - 1; d >= 0; --d) {
              int64_t offset = remaining % registers.getDimSize(d);
              remaining /= registers.getDimSize(d);
              baseOffsets[d] = offset;
              coords[d] = offset == 0 ? start[d]
                  : composeAccessIndex(b, loc, b.getAffineDimExpr(0) + offset, start[d]);
            }
            SmallVector<Value, 8> elems;
            for (int64_t lane = 0; lane < vecWidth; ++lane) {
              SmallVector<OpFoldResult> local(registers.getRank());
              for (int d = 0; d < registers.getRank(); ++d)
                local[d] = b.getIndexAttr(
                    baseOffsets[d] + (d + 1 == registers.getRank() ? lane : 0));
              elems.push_back(b.create<vector::ExtractOp>(loc, op->getOperand(0), local));
            }
            Value packet = b.create<vector::FromElementsOp>(loc, vecTy, elems);
            auto indices = access.indices(b, loc, tid, coords, memory);
            auto lowered = b.create<vector::StoreOp>(loc, packet, store.getDestination(), indices);
            if (provenAlign > static_cast<int64_t>(elemBits / 8))
              lowered->setAttr("weft.alignment", b.getI64IntegerAttr(provenAlign));
            markTiled(lowered, b);
          }
        } else {
          for (int64_t reg = 0; reg < registers.getNumElements(); ++reg) {
            int64_t remaining = reg;
            SmallVector<OpFoldResult> local(registers.getRank());
            SmallVector<Value> coords(registers.getRank());
            for (int d = registers.getRank() - 1; d >= 0; --d) {
              int64_t offset = remaining % registers.getDimSize(d);
              remaining /= registers.getDimSize(d);
              local[d] = b.getIndexAttr(offset);
              coords[d] = offset == 0 ? start[d] : composeAccessIndex(b, loc, b.getAffineDimExpr(0) + offset, start[d]);
            }
            Value scalar = b.create<vector::ExtractOp>(loc, op->getOperand(0), local);
            auto indices = access.indices(b, loc, tid, coords, memory);
            auto lowered = b.create<affine::AffineStoreOp>(loc, scalar, store.getDestination(), indices);
            markTiled(lowered, b);
          }
        }
        ++stores;
      } else if (auto gemm = dyn_cast<GemmFragOp>(op)) {
        auto mma = b.create<WarpMmaRROp>(loc, registers, op->getOperand(0), op->getOperand(1), op->getOperand(2));
        mma->setAttr("inst_name", gemm.getInstNameAttr());
        mma->setAttr("inst_constraints", gemm.getInstConstraintsAttr());
        if (auto anchor = gemm->getAttr(FragmentLDSAnchor))
          mma->setAttr(FragmentLDSAnchor, anchor);
        markTiled(mma, b);
        result = mma;
        ++gemms;
      } else if (auto mask = dyn_cast<MaskFragOp>(op)) {
        auto info = readTileLayout(op->getResult(0), mask.getLayout());
        if (!info || simplifyAffineMap(info->getAffineMap()) !=
            simplifyAffineMap(mask.getLayout().getAs<AffineMapAttr>("tile_layout").getValue())) {
          op->emitError("invalid serialized mask layout"); return signalPassFailure();
        }
        StringRef causalMode = "off";
        if (Attribute attr = mask->getAttr("weft.causal_mask_mode")) {
          auto value = dyn_cast<StringAttr>(attr);
          if (!value || (value.getValue() != "off" && value.getValue() != "i32" && value.getValue() != "finite")) {
            op->emitError("invalid causal mask mode"); return signalPassFailure();
          }
          causalMode = value.getValue();
        }
        result = lowerFragmentMask(b, loc, cast<MemRefType>(mask.getBlockType()),
            registers, *info, mask.getStarts(), &mask.getRegion().front(),
            op->getNumOperands() > mask.getStarts().size()
                ? op->getOperand(mask.getStarts().size()) : Value{},
            mask.getMaskOnLhs(), mask.getUniform(), mask.getFragmentShape(), causalMode);
      } else if (auto broadcast = dyn_cast<BroadcastFragOp>(op)) {
        Value source = op->getOperand(0);
        if (!isa<VectorType>(source.getType()))
          result = b.create<vector::BroadcastOp>(loc, registers, source);
        else {
          Value initial = b.create<arith::ConstantOp>(loc, registers, b.getZeroAttr(registers));
          BroadcastTileElement element{b, loc, cast<VectorType>(source.getType()), source};
          result = FragmentTileLoopNest(b, loc, registers.getShape()).emit(initial, element);
        }
      } else if (auto lane = dyn_cast<LaneReduceFragOp>(op)) {
        Value source = op->getOperand(0);
        result = source;
        for (int64_t flat = 0; flat < registers.getNumElements(); ++flat) {
          SmallVector<int64_t> position(registers.getRank());
          int64_t index = flat;
          for (int64_t d = registers.getRank() - 1; d >= 0; --d) {
            position[d] = index % registers.getDimSize(d);
            index /= registers.getDimSize(d);
          }
          Value sum = b.create<vector::ExtractOp>(loc, source, position);
          for (int64_t offset = 1; offset < lane.getLaneExtent(); offset <<= 1) {
            auto peer = b.create<gpu::ShuffleOp>(loc, sum,
                int32_t(offset * lane.getLaneStride()), int32_t(lane.getWarpThreads()),
                gpu::ShuffleMode::XOR);
            sum = b.create<arith::AddFOp>(loc, sum, peer.getShuffleResult());
          }
          result = b.create<vector::InsertOp>(loc, sum, result, position);
        }
      } else if (auto reduce = dyn_cast<ReduceFragOp>(op)) {
        auto reduced = lowerFragmentReduction(b, loc, op->getOperand(0), registers,
            reduce.getKind(), reduce.getDim(), reduce.getLaneExtent(), reduce.getLaneStride(),
            reduce.getWarpThreads(), reduce.getReductionWidth(), reduce.getOutputFragmentShape());
        if (failed(reduced)) { op->emitError("invalid fragment reduction"); return signalPassFailure(); }
        result = *reduced;
      } else if (auto layout = dyn_cast<ConvertLayoutFragOp>(op)) {
        auto from = readTileLayout(op->getOperand(0), layout.getSourceLayout());
        auto to = readTileLayout(op->getOperand(0), layout.getTargetLayout());
        if (!from || !to) { op->emitError("invalid serialized layout conversion"); return signalPassFailure(); }
        auto block = cast<ShapedType>(layout.getBlockType());
        auto plan = layout.getShufflePlan().value_or(DictionaryAttr{});
        auto consistent = [](LowerInfo &info, DictionaryAttr attrs) {
          return simplifyAffineMap(info.getAffineMap()) ==
              simplifyAffineMap(attrs.getAs<AffineMapAttr>("tile_layout").getValue());
        };
        if (!consistent(*from, layout.getSourceLayout()) ||
            !consistent(*to, layout.getTargetLayout()) ||
            !validFragmentShufflePlan(op, registers, block, *from, *to, plan)) {
          op->emitError("serialized layout/shuffle recipe does not match logical coordinates");
          return signalPassFailure();
        }
        result = lowerFragmentLayout(op, b, op->getOperand(0), block, registers, *from, *to, plan);
      } else if (auto compute = dyn_cast<ElementwiseFragOp>(op)) {
        auto values = compute.getInputs();
        StringRef kind = compute.getKind();
        if (kind == "add") result = b.create<arith::AddFOp>(loc, values[0], values[1]);
        else if (kind == "sub") result = b.create<arith::SubFOp>(loc, values[0], values[1]);
        else if (kind == "mul") result = b.create<arith::MulFOp>(loc, values[0], values[1]);
        else if (kind == "div") result = b.create<arith::DivFOp>(loc, values[0], values[1]);
        else if (kind == "max") result = b.create<arith::MaxNumFOp>(loc, values[0], values[1]);
        else if (kind == "maximum") result = b.create<arith::MaximumFOp>(loc, values[0], values[1]);
        else if (kind == "log2") result = b.create<math::Log2Op>(loc, values[0]);
        else if (kind == "rsqrt") result = b.create<math::RsqrtOp>(loc, values[0]);
        else if (kind == "exp2") result = b.create<math::Exp2Op>(loc, values[0]);
        else if (kind == "softmax_rebase_delta") result = softmaxRebaseDelta(b, loc, values[0], values[1]);
        else if (kind == "softmax_rebase_delta_seen") result = softmaxRebaseDelta(b, loc, values[0], values[1], true);
        else if (kind == "cast") {
          auto casted = finalizeNumericCast(b, loc, values[0], registers);
          if (failed(casted)) { op->emitError("unsupported fragment cast"); return signalPassFailure(); }
          result = *casted;
        }
        if (!result) { op->emitError("unsupported fragment computation"); return signalPassFailure(); }
        if (Operation *def = result.getDefiningOp(); def && def->getBlock() == op->getBlock()) {
          if (!isa<math::Exp2Op, math::Log2Op, math::RsqrtOp>(def) && kind != "cast") def->setAttr("origin", b.getStringAttr("weft." + kind));
          markTiled(def, b);
        }
        ++elementwise;
      }
      if (result) op->getResult(0).replaceAllUsesWith(result);
      op->erase();
    }
    splitLazyRebaseScores(kernel);
    foldThreadTilePairs(kernel);
    eraseTriviallyDeadOps(kernel);
    llvm::errs() << "Fragment -> thread: " << loads << " loads, " << stores
                 << " stores, " << extracts << " extracts, " << inserts
                 << " inserts, " << gemms << " GEMMs, " << elementwise << " elementwise ops\n";
  }
};
} // namespace

std::unique_ptr<mlir::Pass> createConvertFragmentToThreadIRPass() {
  return std::make_unique<ConvertFragmentToThreadIR>();
}

} // namespace mlir::weft
