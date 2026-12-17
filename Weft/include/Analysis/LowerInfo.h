#ifndef WEFT_ANALYSIS_INFERLOWERINFO_H
#define WEFT_ANALYSIS_INFERLOWERINFO_H

#include "Analysis/HardwareSpecification.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include <array>
#include <cstdint>
#include <utility>
#include <vector>
#include "Dialect/Weft/Utils/Utils.h"
#include "mlir/Support/LLVM.h"

struct HWSpecification;

namespace mlir::weft {

#define TID  "threadIdx"

static const char* WARP_LABELS[] = {"iv_warpX", "iv_warpY"};
static const char* THREAD_LABELS[] = {"iv_threadX", "iv_threadY"};
static const char* BLOCK_LABELS[] = {"iv_blockX", "iv_blockY"};

#define BUFFER_SEMANTIC_UNDEF -1
#define BUFFER_SEMANTIC_REDUCE 0
#define BUFFER_SEMANTIC_M 1
#define BUFFER_SEMANTIC_N 2
#define BUFFER_SEMANTIC_K 3

// 描述 buffer（memref、vector）各个轴的复用属性（是否需要全量分配 reg 保存数据）
enum class BufferAxisReuse : int32_t {
  Hold = 0,      // 表示该轴的数据必须完整持有，需要在for外提前分配好buffer
  CanReuse = 1   // 表示此轴数据可复用。for中可反复覆写
};

// 描述 buffer（memref、vector）各个轴的计算属性（是否涉及到规约）
/*
例如对于矩阵乘法问题 ： C=A@B,  E=C@D
block-level-IR里， 初次推断时，AB的 k轴就是 UnknownReduce CD矩阵的k轴同理
后续具体优化时，如果将C规划成了 block_layout=[2,2] 那么意味着 C矩阵被2x2 warp 划分。
又因为 C为第二个矩阵乘的左矩阵，k轴需reduce，所以 C的k轴就是 CrossWarpReduce
D 是否要跨warp，需要看后续的D怎么用。
threadlevel-IR 也能用
*/
// 按约束强度递增；同一传播链逐轴取最大值，不作为物理布局冲突。
enum class BufferAxisCalcuateAttr : int32_t {
  Normal = 0,      // 普通，只需要持有自己的数据就行。不涉及跨线程、跨block通信
  UnknownReduce = 1,      // 初次推断标记；布局协商后细化为线程内、warp 内或跨 warp 规约
  InnerThreadReduce,    // 表示此轴会用于Reduce，但在线程内部。可直接用寄存器
  InnerWarpReduce ,   // 表示此轴会用于Reduce, 但是跨thread。 在 warp 内部（可以用shuffle）
  CrossWarpReduce  ,   // 表示此轴会用于Reduce, 会跨warp通信（不能shuffle，必须要经过shm + 同步
};


class LowerInfoAnalysis ;

// A finite logical access domain, independent of its physical placement.
// Dimensions are tid, br0, br1, unroll0, unroll1, warpRepeat, registerElement.
// Bounds are exclusive; coordinates outside shape are masked by tile lowering.
struct LogicalAccess {
  AffineMap coordinates;
  std::array<int64_t, 7> upperBounds{};
  coordXY_t shape{0, 0};
  int64_t elementBytes = 0;
  bool boundsMasked = true;
};

// Packet legality shared by physical scheduling and final DMA lowering.
// A sourceMap override describes staging order; without it this checks direct
// transfer into the op's actual destination layout. Zero means unsupported.
// Before BufferView lowering the tile type hides its parent GM strides.
// The planner supplies those strides in view-axis order, including dynamic axes.
unsigned selectAsyncDMATransferBytes(AsyncCopyGmToShmOp op,
                                     unsigned requestedBytes = 0,
                                     AffineMap sourceMap = {},
                                     ArrayRef<int64_t> sourceViewStrides = {});

// 物理 LDS 组织独立于计算线程和搬运线程的分工。所有 map 均以元素为单位，
// 只有 bank 检查使用字节地址。由整个 allocation 的生产者/消费者协商后创建。
struct ShmDataIODesc {
  // Snapshot by value: copying LowerInfo must not leave a pointer to its old
  // base_layout. The full consumer map also includes repeats/logicalTransform.
  std::optional<LinearLayout2DDesc> baseLayout;
  coordXY_t shape = {0, 0};
  int64_t elementBytes = 0;
  int64_t packAxis = 0, packElements = 1;
  int64_t pairStride = 0, storeStride = 0, storePair = 0;
  int64_t packetRows = 0; // Row groups interleave intact column packets; 0 is legacy.
  // Byte-address bit permutation, relative to the allocation (never its base).
  // dst ^= src; -1 means identity. Low four bits stay intact for 128-bit DMA.
  int swizzleSourceBit = -1, swizzleTargetBit = -1;
  bool setXorSwizzle(int sourceBit, int targetBit);
  // Additional byte-bit XORs, applied in order, inverted in reverse order.
  // Unlike the legacy setter, this permits 8-byte subpacket permutations.
  SmallVector<std::pair<int, int>, 2> xorSwizzles;
  bool appendXorSwizzle(int sourceBit, int targetBit);
  void clearSwizzles();
  bool hasSwizzle() const;
  AffineExpr swizzleElementOffset(AffineExpr offset) const;
  AffineExpr unswizzleElementOffset(AffineExpr offset) const;
  int plannedVectorAccessBytes = 0; // LDS read/write width, NOT DMA width.
  bool isSupportChunkRead = false; // Reserved for target-specific matrix loads.

  // Reject unsupported/malformed layouts rather than inventing a mapping.
  static std::optional<ShmDataIODesc> getPacked(
      coordXY_t shape, int64_t elementBytes, int64_t axis, int64_t pack,
      int64_t pairStride = 0, int64_t storeStride = 0, int64_t storePair = 0,
      int64_t packetRows = 0);
  AffineMap getLogicalToPhysicalMap(MLIRContext *ctx) const;
  AffineMap getPhysicalToLogicalMap(MLIRContext *ctx) const;
  // Compose the whole consumer's (tid, repeats, registers) -> (row,col) map.
  // Simplify logical fragments before introducing the packing permutation.
  AffineMap mapLogicalToPhysical(AffineMap logical) const;
  // Physical LDS element -> source element offset, including real GM strides.
  AffineMap getGlobalSourceMap(MLIRContext *ctx, coordXY_t sourceStrides,
                               int64_t sourceOffset = 0) const;
  // Largest dense direct-DMA width legal for EVERY packet of this allocation.
  // sourceAlignmentBytes describes the source view origin, not its parent.
  // 0 means no direct plan. This plans hardware capability, not code emission.
  unsigned selectDMATransferBytes(const HWSpecification &hw, MLIRContext *ctx,
                                  coordXY_t sourceStrides,
                                  unsigned sourceAlignmentBytes) const;
  // Shared proof for layout planning and final lowering. The map takes a
  // physical LDS element index to a GM element offset relative to the view
  // origin. requestedBytes=0 selects the largest legal hardware packet.
  static unsigned selectDMATransferBytes(
      const HWSpecification &hw, AffineMap sourceOffsets, int64_t elements,
      int64_t elementBytes, unsigned sourceAlignmentBytes,
      unsigned requestedBytes = 0);
  // One wave's per-lane byte addresses; -1 denotes an inactive lane.
  // Read broadcasts count once. Writes to the same word are not broadcasts.
  // nullopt means unknown/invalid width, target or addresses; 0 = no accesses.
  std::optional<unsigned> getBankConflictWays(
      const HWSpecification &hw, ArrayRef<int64_t> laneByteAddresses,
      ShmAccessKind kind = ShmAccessKind::Read) const;
  std::optional<unsigned> getBankConflictWays(
      const HWSpecification &hw, ArrayRef<int64_t> laneByteAddresses,
      unsigned accessBytes, ShmAccessKind kind) const;
};

/**
 * @brief LowerInfo
 * 其表示了 在block层面的一块buffer，在降低到线程层面后，线程如何从 block-level的buffer里 根据自己的tid 去RW 该buffer里的数据（即索引[x,y]）
[x,y] 可通过不同级别的 loop_iv （block_repeat, warp_repeat, thread_width） 配合 wid laneid 算出来
 */
 // TODO : 是否还需要增加字段，描述该buffer的数据如何copy进来？
 // 如果buffer 在shm，如何从global 拷贝进来
 // 如果buffer在 reg，怎么从shm或global 拷贝得到
class LowerInfo {
  friend LowerInfoAnalysis;
public:
  enum class BufPos : int {
    In = 0b01,  // buffer作为op输入参数  0b01
    Out = 0b10  // buffer作为op输出参数  0b10
  };
  Value buffer = nullptr;
  mlir::Operation* op = nullptr;
  int warp_threads;
  BufPos pos = LowerInfo::BufPos::In;  // 作为输入buffer还是输出buffer，或二者兼有
  coordXY_t warpInstUnroll = {1,1};  // 若有for循环，单次迭代里执行几次warpInst
  // Optional bijection from instruction-space coordinates to logical tensor
  // coordinates. Keep the hardware fragment descriptor unchanged: consumers,
  // copies and layout conversions must all compose this map, not reinterpret
  // an equal-sized thread vector as the same distribution.
  mlir::AffineMap logicalTransform;
  // Project away a faster-varying wave axis when an operand is broadcast
  // over that axis (B is shared by all M waves, A by all N waves).
  int64_t warpIdDivisor = 1;
  std::array<BufferAxisReuse, 2> reuseable = {BufferAxisReuse::Hold, BufferAxisReuse::Hold};
  std::array<BufferAxisCalcuateAttr, 2> calculateAttr = {BufferAxisCalcuateAttr::Normal, BufferAxisCalcuateAttr::Normal};

  // 根据当前布局细化规约范围，保留链上已有的更严格约束。
  void resolveCalculateAttrs();

  int ignoreDim = -1;  // 需要忽略的维度（只看有效维度）
  LowerInfo* convertFrom = nullptr;  // 布局冲突：插入 ConvertLayoutOp，优先 wave shuffle，否则 reg->shm->reg。

public:
  explicit LowerInfo(int _warp_threads);
  MMAInstInfo*  mmaInst = nullptr;  // 是否绑定了mma指令

/**
  * 字段说明
//  $![截图](/data2/xsl/image_comments/LowerInfo.png)

上述布局示例中，warp_inst 对应单个warp级别指令（如wmma）构成的基础计算区域，称为 base_layout. 该部分的布局完全由硬件决定。一般手册中已经固定了访问模式
- base_layout中: thread_creg+order, warp_layout+order, warp_repeat+order 唯一确定一个base_Layout 布局
    其中： thread_creg = thread 计算的连续区域大小
          order = 行列优先顺序.[0,1] 表示先迭代0轴，再迭代1轴，即列优先，反之为行优先
          warp_layout = warp中线程排布形状。NVIDIA下，单个warp含32线程,如[4,8]; AMD/DCU 下=64. 如[16,4]
          warp_repeat = 单个warp中所有线程计算的连续区域。对应 【图1】中的 warp_inst
- singeIter表示单次循环计算的区域。其中，可能含有多个 warp_inst 指令。单个循环内 warp_inst 的排列称为 warpInstUnroll
-
*/

  LinearLayout2DDesc base_layout;  // fragment的Layout。除了基础frag，还包括了 warp内thread的排列要求
  // Filled after shared-layout negotiation, not propagated as an MMA layout.
  std::optional<ShmDataIODesc> shmIO;
  // Valid only in the current SharedMemoryPlan snapshot. IR changes require
  // recollection; serialized allocation/copy attributes survive lowering.
  std::optional<unsigned> sharedGroup;
  std::optional<LogicalAccess> getLogicalAccess(int64_t blockThreads) const;
  AffineMap getShmAccessMap() {
    return shmIO ? shmIO->mapLogicalToPhysical(getAffineMap()) : AffineMap{};
  }

  std::array<int64_t, 2> block_layout = {1, 1};  // block内的warp布局，plan1=[2,1], plan2=[1,2]。用户自行决定
  std::array<int64_t, 2> block_layout_order = {0, 1};  // block内warp布局的行列优先顺序 上例中为[1,0] 行优先（列优先也可）
  std::array<int64_t, 2> block_repeat = {1, 1};  // 为了覆盖buffer，warp_inst 需要迭代的次数。上例中为 i=0,1,2,3 布局为 [2,2] or [4,1]. 其中行列优先顺序无所谓，不影响结果。单次迭代还需要展开 warpInstUnroll 次

  std::array<int64_t, 2>  thread_own_data_size;  // thread级别IR表达上，每个线程应当持有的（最少）buffer元素量，才能完成op的计算

  // 将 creg 转为行优先，必要时转置整个布局（包括覆盖区域）。
  // 仅修改布局元数据：调用方负责匹配转置后的 buffer/view 和实际数据。
  // buffer/op/convertFrom 保留原关联，mmaInst 仍指向原硬件指令，不能
  // 将转置后的布局直接当作该指令的原生 fragment。返回是否交换了轴。
  bool convert_to_row_major() {
    if (!base_layout.convert_to_row_major())
      return false;

    // The stored plan describes a physical allocation in the old coordinates.
    // Re-plan it once the transposed buffer's complete access set is known.
    shmIO.reset();
    sharedGroup.reset();

    swap_xy(block_layout);
    swap_xy(block_layout_order);
    swap_xy(block_repeat);
    swap_xy(warpInstUnroll);
    swap_xy(thread_own_data_size);
    std::swap(reuseable[0], reuseable[1]);
    std::swap(calculateAttr[0], calculateAttr[1]);
    if (ignoreDim == 0 || ignoreDim == 1)
      ignoreDim = 1 - ignoreDim;

    if (logicalTransform) {
      // 旧映射为 L(F)，基础布局转置后为 T(F)，新逻辑映射须为 T*L*T。
      auto transpose = AffineMap::getPermutationMap(
          ArrayRef<unsigned>{1, 0}, logicalTransform.getContext());
      logicalTransform = transpose.compose(logicalTransform).compose(transpose);
    }

    // 线程编号及 warpIdDivisor 不变；旧循环标签和上界不能继续缓存。
    mapOperandsLabel.clear();
    iterVarLabels.clear();
    ivUpperBounds.clear();
    return true;
  }

  coordXY_t get_warp_layout() const {
    return base_layout.warp_layout;
  }
  coordXY_t get_block_layout() const {
    return block_layout;
  }
  coordXY_t get_block_layout_order() const {
    return block_layout_order;
  }
  coordXY_t get_warp_repeat() const {
    return base_layout.warp_repeat;
  }
  coordXY_t get_block_repeat() const {
    return block_repeat;
  }
  // 单个inst中，每个线程处理的【连续】元素数
  coordXY_t get_thread_widths() const {
    return base_layout.thread_creg;
  }
  // kernel中，每个线程持有多少buffer的数据
  coordXY_t get_thread_own_data_size() const {
    return thread_own_data_size;
  }
  // kernel中，buffer下 每个线程的总计算数据量
  std::array<int64_t, 2> get_thread_total_widths() const {
    std::array<int64_t, 2> ret;
    for(int i=0;i<2;++i){
      ret[i] = (base_layout.thread_creg[i] * base_layout.warp_repeat[i] * block_repeat[i]);
    }
    if (ignoreDim >= 0 && static_cast<size_t>(ignoreDim) < ret.size()) {
      ret[ignoreDim] = 1;
    }
    return ret;
  }
  // 单个warp计算的连续区域
  coordXY_t get_warp_widths() const {
    return base_layout.get_warp_widths();
  }
  // 单个warp级别指令计算的区域
  coordXY_t get_warpInst_widths() const {
    return get_warp_widths() * get_warp_repeat();
  }
  coordXY_t get_block_widths() const {
    return get_warpInst_widths() * get_block_layout() * warpInstUnroll;
  }

  const auto& getOperandLabels() const {
    return mapOperandsLabel;
  }
  const auto& getIterVarLabels() const {
    return iterVarLabels;
  }
  const auto& getItervarUbs() const {
    return ivUpperBounds;
  }

  void show(const char* label = nullptr) {
    auto printI64Vec = [&](const char *name, const std::array<int64_t, 2> &vec) {
      llvm::outs() << name << ": [";
      for (size_t i = 0; i < vec.size(); ++i) {
        llvm::outs() << vec[i];
        if (i + 1 < vec.size()) llvm::outs() << ", ";
      }
      llvm::outs() << "]\n";
    };
    auto printExprVec = [&](const char *name, const std::array<AffineExpr, 2> &vec) {
      llvm::outs() << name << ": [";
      for (size_t i = 0; i < vec.size(); ++i) {
        vec[i].print(llvm::outs());
        auto& raw = vec[i];
        // llvm::outs() << " simplified:[ " << mlir::simplifyAffineExpr(raw, dimCount, 0) << "] ";
        if (i + 1 < vec.size()) llvm::outs() << ", ";

      }
      llvm::outs() << "]\n";
    };
    const char* _label = " ";
    if(label != nullptr){
      _label = label;
    }
    llvm::outs() << "=== LowerInfo "<< _label <<" ===\n";
    llvm::outs() << "buffer: ";
    if (buffer) {
      buffer.print(llvm::outs());
    } else {
      llvm::outs() << "<null>";
    }
    llvm::outs() << "\n";
    llvm::outs() << "buffer_memory: ";
    if (!buffer || !isa<MemRefType>(buffer.getType())) {
      llvm::outs() << "<non-memref>\n";
    } else {
      int64_t memorySpace = cast<MemRefType>(buffer.getType()).getMemorySpaceAsInt();
      if (memorySpace == 3) {
        llvm::outs() << "shared(memory_space=3)\n";
      } else if (memorySpace == 0 || memorySpace == 5) {
        llvm::outs() << "register/local(memory_space=" << memorySpace << ")\n";
      } else {
        llvm::outs() << "unknown(memory_space=" << memorySpace << ")\n";
      }
      // auto affineMapIndices = getAffineMap();
      // printExprVec("getAffineMap()", affineMapIndices);
    }
    if(op != nullptr){
      llvm::outs() << "op: " << op->getName().getStringRef() << "\n";
    }
    else{
      llvm::outs() << "op: null\n";
    }
    llvm::outs() << "thread_bound: " << thread_bound << "\n";

    printI64Vec("creg", base_layout.thread_creg) ;  // consistent reg
    printI64Vec("creg_order", base_layout.thread_creg_order) ;
    printI64Vec("warp_layout", get_warp_layout());
    printI64Vec("warp_layout_order", base_layout.warp_layout_order);
    printI64Vec("block_layout", get_block_layout());
    printI64Vec("block_layout_order", block_layout_order);
    printI64Vec("warp_repeat", get_warp_repeat());
    printI64Vec("thread_widths", get_thread_widths());
    printI64Vec("warp_widths", get_warp_widths());
    printI64Vec("block_widths", get_block_widths());
    printI64Vec("block_repeat", get_block_repeat());
    printI64Vec("warpInstUnroll", warpInstUnroll);
    printI64Vec("thread_own_data", get_thread_own_data_size());
    llvm::outs() << "calculate_attr: [" << int(calculateAttr[0]) << ", "
                 << int(calculateAttr[1]) << "]\n";
    llvm::outs() << "warp_id_divisor = " << warpIdDivisor << "\n";
    if (logicalTransform)
      llvm::outs() << "logical_transform = " << logicalTransform << "\n";
    llvm::outs() << "ignoreDim = " << ignoreDim << "\n";
    llvm::outs() << "pos = " << int(pos) << "\n";
    auto cvf = convertFrom == nullptr? "NULL" : "notNull";
    llvm::outs() << "convertFrom =" << cvf << "\n";
    llvm::outs() << "=================\n";
  }

  mlir::AffineMap getAffineMap() {
    // 根据上述信息，生成不同层面的索引
    // 强制重新计算
    mapOperandsLabel.clear();
    iterVarLabels.clear();
    ivUpperBounds.clear();
    mapOperandsLabel.push_back(TID);
    OpBuilder b{buffer.getContext()};
    unsigned int pos = 0;
    // iterVar 顺序 ： tid br0 br1  instUnroll0 instUnroll1 warp_repeat_flat  creg_flat
    auto tid = b.getAffineDimExpr(pos++);
    auto i_br0 = b.getAffineDimExpr(pos++);  // block_repeat 无order限制
    auto i_br1 = b.getAffineDimExpr(pos++);

    auto i_iu0 = b.getAffineDimExpr(pos++);  // inst unroll 没order限制
    auto i_iu1 = b.getAffineDimExpr(pos++);

    auto i_wr_flatten = b.getAffineDimExpr(pos++);  // warp_repeat 有order限制。需传入flattenId，然后分解
    auto i_creg_flatten = b.getAffineDimExpr(pos++);  // thread_creg 有order限制。需传入flattenId，然后分解

    std::array<AffineExpr, 2> indices{0,0};

    // tid covers the whole block. Split it into the lane inside one warp and
    // the warp's coordinate inside the block before applying the warp layout.
    auto laneId = tid % warp_threads;
    auto warpId = tid.floorDiv(warp_threads * warpIdDivisor) % flat_size(block_layout);
    auto[t0,t1] = UnflattenIndexToXY(laneId, base_layout.warp_layout_order, base_layout.warp_layout);
    auto[bw0,bw1] = UnflattenIndexToXY(warpId, block_layout_order, block_layout);
    auto[i_wr0, i_wr1] = UnflattenIndexToXY(i_wr_flatten, base_layout.warp_repeat_order, base_layout.warp_repeat);
    auto[i_reg0, i_reg1] = UnflattenIndexToXY(i_creg_flatten, base_layout.thread_creg_order, base_layout.thread_creg);

    indices[0] = i_br0 * get_block_widths()[0] +
                 bw0 * get_warpInst_widths()[0] * warpInstUnroll[0] +
                 i_iu0 * get_warpInst_widths()[0] +
                 i_wr0 * get_warp_widths()[0] +
                 t0 * get_thread_widths()[0] + i_reg0;
    indices[1] = i_br1 * get_block_widths()[1] +
                 bw1 * get_warpInst_widths()[1] * warpInstUnroll[1] +
                 i_iu1 * get_warpInst_widths()[1] +
                 i_wr1 * get_warp_widths()[1] +
                 t1 * get_thread_widths()[1] + i_reg1;

    auto affine_map = mlir::AffineMap::get(pos, 0, indices, buffer.getContext());

    return logicalTransform ? logicalTransform.compose(affine_map) : affine_map;
  }

  std::vector<affine::AffineForOp> getForLoops(mlir::OpBuilder& b, mlir::Location loc, std::vector<mlir::Value>& iterVars){
    int ub_wr = flat_size(get_warp_repeat());
    int ub_reg = flat_size(get_thread_widths());
    auto br = get_block_repeat();

    std::vector<int> ubs = {(int)br[0], (int)br[1],
      (int)warpInstUnroll[0], (int)warpInstUnroll[1],
    ub_wr, ub_reg
    };
    return createNestedAffineFor(b, loc, ubs, iterVars);
  }

private:

  int64_t thread_bound;
  std::vector<const char*> mapOperandsLabel;  // mapOperands 的标签
  std::vector<const char*> iterVarLabels;  // for 循环的标签
  std::vector<int> ivUpperBounds;  // 迭代变量的上界

};

class LowerInfoMap {
public:
  // The instruction consumes/produces computation C. Ordinary inference
  // propagates result C, the distribution promised to downstream operations.
  // Keep both snapshots even when they coincide (e.g. B-permuted C).
  struct GemmLayouts {
    LowerInfo computation;
    LowerInfo result;
  };
  const GemmLayouts *getGemmLayouts(GemmOp op) const;
  void resolveGemmLayouts(Operation *root);
  using LowerInfoMapTy = DenseMap<std::pair<Value, Operation*> , LowerInfo>;  // key: Value+op 标记某op的某个Value的Layout  v: Layout信息
  // 进行op顺序分析
  const SmallVector<Operation*>& getOpsOrder(mlir::Operation* rootNode);
  // 查询 <buffer，op> 对应的LowerInfo
  LowerInfo* getLowerInfo(const mlir::Value& buffer, mlir::Operation* op);
  LowerInfo *getOperandLowerInfo(OpOperand &use);
  void setOperandLowerInfo(OpOperand &use, LowerInfo info);
  // 添加 lowerinfo（info中已经含有buffer）
  void addLowerInfo(mlir::Operation* op, LowerInfo info, bool isConflict=false);
  // 当添加 ConvertLayoutOp 进行layout转换时，将op 的arg 的lowerInfo链条断开，将其后的Layout作为 result ssa值的Layout信息
  void updateLowerInfoForLayoutConvertOp(weft::ConvertLayoutOp op, LowerInfo newInfo);

  void conflictResolve();
  // 记录保留逻辑轴的传播边；广播轴和规约消去的轴不参与传播。
  void addCalculateAttrPropagation(Value lhs, Value rhs, int ignoreDim = -1);
  // 根据buffer查找infoMap，找到其中距离currOp最近的之前/之后的Op的 LowerInfo
  LowerInfo* getNearestInferedInfo(const mlir::Value& buffer, mlir::Operation* currOp, bool isBefore = true);
  auto begin() { return infoMap.begin(); }
  auto end() { return infoMap.end(); }
  void print();
private:
  DenseMap<Operation *, GemmLayouts> gemmLayouts;
  DenseMap<std::pair<Operation *, unsigned>, LowerInfo> operandInfo;
  LowerInfoMapTy infoMap;  // 存放解决完冲突后的 LowerInfo 信息
  DenseMap<mlir::Value, SmallVector<LowerInfo, 4>> m_candidates;  // 先存放所有LowerInfo

  struct CalculateAttrEdge {
    Value lhs, rhs;
    unsigned dim;
  };
  SmallVector<CalculateAttrEdge> calculateAttrEdges;
  void resolveCalculateAttrs();

  DenseMap<Operation*, unsigned> opOrder;  // 存放 op 顺序
  SmallVector<Operation*> opOrderVec;
  Operation *opOrderRoot = nullptr;
};

class LowerInfoAnalysis {
public:
  static LowerInfoMap* run(mlir::Operation* kernelOp,
                          const std::string& hwKind = HW_KIND_DCU,
                          const std::string& version = HW_VERSION_DCU_BW1000,
                          bool isNaiveInfer = false  // 是否进行简单推定（即仅根据buffer尺寸和block线程数，简单计算）
                        );
  struct GemmProblem {
    Value A;
    Value B;
    Value C;
    mlir::Type aType;
    mlir::Type bType;
    mlir::Type cType;
    unsigned inElemBitWidth;
    int64_t bm;
    int64_t bn;
    int64_t bk;
  };

  static GemmProblem getGemmProblem(GemmOp gemmOp);
  static MMAInstInfo* selectGemmInst(GemmProblem problem, HWSpecification* hw);

private:
  static LowerInfoMap buf_info_maps;
  static int block_threads ;
  static int gemmCount ;  // 表示gemmOp的数目（Layout暂不考虑是否冲突）。用于计算 buffercalcSemantic
  static coordXY_t getNewBufferSenamtic(coordXY_t semantic);
  static llvm::SmallVector<Operation*, 5> collectNeedInferOps(mlir::Operation *kernelOp);
  static std::pair<int, int> squareFactor(int n);
  static uint64_t getRegionThreadNum(Operation *op);
  static bool checkGemmProblem(GemmProblem p, HWSpecification* hw);
  static bool getDirectGemmBlockLayout(uint64_t thread_num,
                                       std::array<int64_t, 2> &block_layout, HWSpecification* hw,
                                       Operation *anchor);
  static LowerInfo makeDirectGemmCInfo(OpBuilder b, const GemmProblem &problem,
                                       MMAInstInfo *mma, uint64_t thread_num,
                                       HWSpecification *hw,
                                       std::array<int64_t, 2> block_layout);
  static LowerInfo makeRelyGemmCInfo(OpBuilder b, const GemmProblem &problem,
                                     MMAInstInfo *mma, uint64_t thread_num,
                                     HWSpecification *hw, const LowerInfo &source_info,
                                     bool source_is_a);
  static void applyDirectGemmAInfo(LowerInfo &info, const GemmProblem &problem,
                                   MMAInstInfo *mma, AffineExpr zero, HWSpecification* hw);
  static void applyRelyGemmAInfo(LowerInfo &info, const GemmProblem &problem,
                                 MMAInstInfo *mma, AffineExpr zero );
  static void applyGemmBInfo(LowerInfo &info, const GemmProblem &problem,
                             MMAInstInfo *mma, AffineExpr zero, HWSpecification* hw);
  static bool inferDirectOp(Operation *op, LowerInfoMap& infoMap ,HWSpecification *hw);
  static bool inferRelyOp(Operation *op, LowerInfoMap& infoMap, HWSpecification *hw,
                          bool collectConflict = false, bool preferBefore = true);
  static bool inferCopyOp(Operation *op, LowerInfoMap &buf_info_maps,
                          bool preferBefore = true);
  static bool inferBlockOp(Operation *op, LowerInfoMap &buf_info_maps,
                           bool preferBefore = true);
  static bool inferGemmOp(Operation *op, LowerInfoMap &buf_info_maps,
                          HWSpecification *hw);
  static bool inferRelyGemmOp(Operation *op, LowerInfoMap &buf_info_maps,
                              HWSpecification *hw, bool preferBefore = true);
  static bool inferReduceOp(Operation *op, LowerInfoMap &buf_info_maps,
                            bool preferBefore = true);
  static bool inferArithmeticOp(Operation *op, LowerInfoMap &buf_info_maps,
                                bool preferBefore = true);
  static bool inferOtherSimpleOp(Operation *op,LowerInfoMap &buf_info_maps,bool preferBefore) ;

  // void getTest() {
  //   llvm::outs() << "[D]need_infer_ops size: " << need_infer_ops.size() << "\n";
  //   llvm::outs() << "[D]buf_info_maps size: " << buf_info_maps.size() << "\n";
  // }
  // void showAllInfo() {
  //   llvm::outs() << "[D]show all lower info, count: " << buf_info_maps.size() << "\n";
  //   for ( auto &it : buf_info_maps) {
  //     llvm::outs() << "[D]buffer key: ";
  //     it.first.print(llvm::outs());
  //     llvm::outs() << "\n";
  //     it.second.show();
  //   }
  // }

  // LowerInfo getInfo(const Value& buffer){
  //   // return buf_info_maps.at(buffer);
  // }

};

}

#endif
