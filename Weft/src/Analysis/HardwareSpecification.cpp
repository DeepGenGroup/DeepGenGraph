#include "Analysis/HardwareSpecification.h"
#include "Dialect/Weft/IR/WeftEnums.h"
#include "Dialect/Weft/Utils/Utils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include <cstdint>
#include <map>
#include <memory>
#include <sstream>
#include <vector>

namespace mlir::weft {

std::vector<mlir::affine::AffineForOp> createNestedAffineFor(
    mlir::OpBuilder &builder,
    mlir::Location loc,
    const std::vector<int> &upperBounds,
    std::vector<mlir::Value> &outIvs) {
  std::vector<mlir::affine::AffineForOp> loops;
  loops.reserve(upperBounds.size());

  // 确保标签数量与循环层数一致（可选的安全检查）
  size_t numLoops = upperBounds.size();
  
  for (size_t i = 0; i < numLoops; ++i) {
    // 1. 定义下界、上界和步长 (下界默认为 0，步长默认为 1)
    int64_t lowerBound = 0;
    int64_t step = 1;
    auto ub = upperBounds[i];
    // 2. 创建当前层的 AffineForOp
    auto forOp = builder.create<mlir::affine::AffineForOp>(loc, lowerBound, upperBounds[i], step);
    mlir::Value iv = forOp.getInductionVar();
    // 4. 收集当前循环的迭代变量 (Induction Variable) 和 Op 本身
    outIvs.push_back(iv);
    loops.push_back(forOp);
    // 5. 将 builder 的插入点移动到当前循环体的末尾（yield 之前），以便下一层循环嵌套在内部
    builder.setInsertionPointToStart(forOp.getBody());
  }

  return loops;
}

std::vector<mlir::affine::AffineForOp> createNestedAffineFor(
    mlir::OpBuilder &builder,
    mlir::Location loc,
    const std::vector<int> &upperBounds,
    std::vector<mlir::Value> &outIvs,
    const std::vector<const char*> &labels) {
  std::vector<mlir::affine::AffineForOp> loops;
  loops.reserve(upperBounds.size());
  outIvs.reserve(upperBounds.size());

  // 确保标签数量与循环层数一致（可选的安全检查）
  size_t numLoops = upperBounds.size();
  
  for (size_t i = 0; i < numLoops; ++i) {
    // 1. 定义下界、上界和步长 (下界默认为 0，步长默认为 1)
    int64_t lowerBound = 0;
    int64_t step = 1;
    auto ub = upperBounds[i];
    // 2. 创建当前层的 AffineForOp
    auto forOp = builder.create<mlir::affine::AffineForOp>(loc, lowerBound, upperBounds[i], step);
    // 3. 如果提供了对应的 label，则为其添加 StringAttr 属性
    if (i < labels.size() && labels[i] != nullptr) {
      forOp->setAttr("iterLabel", builder.getStringAttr(labels[i]));
    }
    mlir::Value iv = forOp.getInductionVar();
    // 4. 收集当前循环的迭代变量 (Induction Variable) 和 Op 本身
    outIvs.push_back(iv);
    loops.push_back(forOp);
    // 5. 将 builder 的插入点移动到当前循环体的末尾（yield 之前），以便下一层循环嵌套在内部
    builder.setInsertionPointToStart(forOp.getBody());
  }

  return loops;
}

std::vector<mlir::affine::AffineForOp> createNestedAffineFor(
    mlir::OpBuilder &builder,
    mlir::Location loc,
    mlir::DenseMap<const char*, std::pair<int, mlir::Value>> &loopInfoMap  // in out : 标签-{上界，迭代变量}
  ) {
  std::vector<mlir::affine::AffineForOp> loops;
  // 确保标签数量与循环层数一致（可选的安全检查）
  size_t numLoops = loopInfoMap.size();
  for(auto& entry : loopInfoMap){
    auto [label , _pair] = entry;
    auto& [ub, iterVar] = _pair;
    auto forOp = builder.create<mlir::affine::AffineForOp>(loc, 0, ub, 1);
    forOp->setAttr("iterLabel", builder.getStringAttr(label));
    iterVar = forOp.getInductionVar();
    loops.push_back(forOp);
    builder.setInsertionPointToStart(forOp.getBody());
  }
  return loops;
}

}

const DMATransferInfo *DataCopyInfo::getMaxDMATransfer() const {
    const DMATransferInfo *result = nullptr;
    if (!supportAsyncCopy) return result;
    for (const auto &transfer : dmaTransfers)
        if (transfer.ldsLaneStrideBytes == transfer.bytesPerLane &&
            (!result || transfer.bytesPerLane > result->bytesPerLane))
            result = &transfer;
    return result;
}

const DMATransferInfo *DataCopyInfo::getDMATransfer(unsigned bytesPerLane) const {
    for (const auto &transfer : dmaTransfers)
        if (transfer.bytesPerLane == bytesPerLane)
            return &transfer;
    return nullptr;
}

llvm::StringRef HWSpecification::getLLVMArch() const {
    if (hwKind == HW_KIND_DCU && hwVersion == HW_VERSION_DCU_BW1000)
        return "gfx936";
    if (hwKind == HW_KIND_NVIDIA && hwVersion == HW_VERSION_NV_A100)
        return "sm_80";
    if (hwKind == HW_KIND_NVIDIA && hwVersion == HW_VERSION_NV_H100)
        return "sm_90";
    return {};
}

bool HWSpecification::supportsVMovB64() const {
    return hwKind == HW_KIND_DCU && hwVersion == HW_VERSION_DCU_BW1000;
}

// The relative mask rewrite needs every i32 comparison offset in [0, 63]
// to be encodable without materializing a column vector.
bool HWSpecification::supportsInlineMaskOffsets() const {
    return hwKind == HW_KIND_DCU && hwVersion == HW_VERSION_DCU_BW1000;
}

bool HWSpecification::supportsMatrixLoad(int m, int n, mlir::weft::WeftDType elementType) const {
    for (const auto &inst : matrixLoadInsts)
        if (inst.m == m && inst.n == n && inst.elementType == elementType)
            return true;
    return false;
}

bool HWSpecification::supportsMMA(int m, int n, int k, mlir::weft::WeftDType inputType,
                                  mlir::weft::WeftDType accumulatorType) const {
    for (const auto &inst : gemmInfo.validInsts)
        if (inst.m == m && inst.n == n && inst.k == k &&
            inst.desc_a.elementType == inputType && inst.desc_b.elementType == inputType &&
            inst.desc_c.elementType == accumulatorType)
            return true;
    return false;
}

std::optional<BankConflictPhases> HWSpecification::getBankConflictPhases(
    unsigned bytesPerLane, ShmAccessKind kind) const {
    if (bytesPerLane != 4 && bytesPerLane != 8 && bytesPerLane != 16)
        return std::nullopt;
    if (hwKind == HW_KIND_NVIDIA &&
        (hwVersion == HW_VERSION_NV_A100 || hwVersion == HW_VERSION_NV_H100)) {
        // NVIDIA 32-lane warp, 32 x 4B shared memory banks (128B per transaction).
        BankConflictPhases phases;
        unsigned lanesPerPhase = 128 / bytesPerLane;
        for (unsigned start = 0; start < 32; start += lanesPerPhase) {
            std::vector<unsigned> lanes;
            for (unsigned i = 0; i < lanesPerPhase; ++i)
                lanes.push_back(start + i);
            phases.push_back(std::move(lanes));
        }
        return phases;
    }
    // BW1000's existing 32-bank wave64 address model. Do not extrapolate this
    // table to other targets, DMA, read2's combined width, or matrix loads.
    if (hwKind != HW_KIND_DCU || hwVersion != HW_VERSION_DCU_BW1000)
        return std::nullopt;
    BankConflictPhases phases;
    if (bytesPerLane == 16 && kind == ShmAccessKind::Read) {
        // DS_READ_B128 has nonconsecutive eight-lane phases.
        for (unsigned half : {0u, 32u})
            for (auto starts : {std::array<unsigned, 2>{0, 20}, {4, 16},
                                {8, 28}, {12, 24}}) {
                std::vector<unsigned> lanes;
                for (unsigned start : starts)
                    for (unsigned i = 0; i < 4; ++i)
                        lanes.push_back(half + start + i);
                phases.push_back(std::move(lanes));
            }
    } else {
        unsigned lanesPerPhase = 128 / bytesPerLane;
        for (unsigned start = 0; start < 64; start += lanesPerPhase) {
            std::vector<unsigned> lanes;
            for (unsigned i = 0; i < lanesPerPhase; ++i)
                lanes.push_back(start + i);
            phases.push_back(std::move(lanes));
        }
    }
    return phases;
}

namespace {
std::string &activeHWKindStorage() {
    static std::string kind = HW_KIND_DCU;
    return kind;
}
std::string &activeHWVersionStorage() {
    static std::string version = HW_VERSION_DCU_BW1000;
    return version;
}
} // namespace

void setActiveHWTarget(std::string hwKind, std::string version) {
    activeHWKindStorage() = std::move(hwKind);
    activeHWVersionStorage() = std::move(version);
}

const std::string &getActiveHWKind() {
    return activeHWKindStorage();
}

const std::string &getActiveHWVersion() {
    return activeHWVersionStorage();
}

HWSpecification* GetActiveHWSpecification(mlir::MLIRContext* ctx) {
    return GetHWSpecification(getActiveHWKind(), getActiveHWVersion(), ctx);
}

HWSpecification* GetHWSpecification(std::string hwKind, std::string version, mlir::MLIRContext* ctx){
    using mlir::weft::weftMs;
    // Capabilities are target-specific; the first queried target must not win
    // for every later query in the same process.
    static std::map<std::pair<std::string, std::string>,
                    std::unique_ptr<HWSpecification>> specifications;
    auto &entry = specifications[{hwKind, version}];
    if (entry) return entry.get();
    entry = std::make_unique<HWSpecification>(hwKind, version);
    auto *s = entry.get();
    if(hwKind == HW_KIND_NVIDIA){
        s->dataCopyInfo.bankcount = 32;
        s->dataCopyInfo.singleBankBytes = 4;
        if(version == HW_VERSION_NV_H100){
            s->syncGranularity.innerBlockLevelSync = true;
            s->syncGranularity.innerWarpgroupSync = true;
            s->syncGranularity.innerWarpLevelSync = true;
        }
        else if(version == HW_VERSION_NV_A100){
            s->syncGranularity.innerBlockLevelSync = true;
            s->syncGranularity.innerWarpgroupSync = false;
            s->syncGranularity.innerWarpLevelSync = true;

            // Ampere cp.async.shared.global supports 4, 8, and 16 byte per-thread transfers.
            s->dataCopyInfo.supportAsyncCopy = true;
            s->dataCopyInfo.dmaTransfers = {{4, 4, 4}, {8, 8, 8}, {16, 16, 16}};
            s->dataCopyInfo.asyncCopyAlignBytesNonSwizzle = 4;
            s->dataCopyInfo.asyncCopyAlignBytesWithSwizzle = 16;

            s->gemmInfo.isAsync = false;

            // Ampere mma.sync.aligned.m16n8k{16,8}.row.col.<cTy>.<abTy>.<abTy>.<cTy>
            // PTX ISA fragment layouts (groupID = laneId / 4, tidInGroup = laneId % 4):
            //   A (16xK, row-major): warp_layout={8,4} order={1,0}, creg={1,2} order={1,0},
            //                        warp_repeat={2, K/8} order={0,1}
            //   B (Kx8, col-major):  warp_layout={4,8} order={0,1}, creg={2,1} order={0,1},
            //                        warp_repeat={K/8, 1} order={0,1}
            //   C (16x8, row-major): warp_layout={8,4} order={1,0}, creg={1,2} order={1,0},
            //                        warp_repeat={2, 1} order={0,1}
            auto get_nv_mma_inst = [](int m, int n, int k,
                                      mlir::weft::WeftDType abTy,
                                      mlir::weft::WeftDType cTy) -> MMAInstInfo {
                MMAInstInfo info{};
                info.m = m;
                info.n = n;
                info.k = k;
                llvm::raw_string_ostream ss(info.asm_str);
                ss << "nvvm.mma.sync.m" << m << "n" << n << "k" << k
                   << ".row.col." << mlir::weft::WeftDTypeToString(cTy)
                   << "." << mlir::weft::WeftDTypeToString(abTy)
                   << "." << mlir::weft::WeftDTypeToString(abTy)
                   << "." << mlir::weft::WeftDTypeToString(cTy);
                info.constraints = "nvvm.mma.sync";

                LinearLayout2DDesc &_a = info.desc_a;
                LinearLayout2DDesc &_b = info.desc_b;
                LinearLayout2DDesc &_c = info.desc_c;
                for (auto *desc : {&_a, &_b, &_c}) {
                    desc->memspace = weftMs::Local;
                    desc->wg_layout = {1, 1};
                    desc->wg_layout_order = {0, 1};
                }
                _a.elementType = abTy;
                _b.elementType = abTy;
                _c.elementType = cTy;

                // A: [16, k]
                _a.warp_layout = {8, 4};
                _a.warp_layout_order = {1, 0};
                _a.thread_creg = {1, 2};
                _a.thread_creg_order = {1, 0};
                _a.warp_repeat = {m / 8, k / 8};
                _a.warp_repeat_order = {0, 1};

                // B: [k, 8]
                _b.warp_layout = {4, 8};
                _b.warp_layout_order = {0, 1};
                _b.thread_creg = {2, 1};
                _b.thread_creg_order = {0, 1};
                _b.warp_repeat = {k / 8, n / 8};
                _b.warp_repeat_order = {0, 1};

                // C/D: [16, 8]
                _c.warp_layout = {8, 4};
                _c.warp_layout_order = {1, 0};
                _c.thread_creg = {1, 2};
                _c.thread_creg_order = {1, 0};
                _c.warp_repeat = {m / 8, n / 8};
                _c.warp_repeat_order = {0, 1};
                return info;
            };

            // Prefer m16n8k16 over m16n8k8 when K >= 16.
            s->gemmInfo.validInsts.push_back(get_nv_mma_inst(
                16, 8, 16, mlir::weft::WeftDType::f16, mlir::weft::WeftDType::f32));
            s->gemmInfo.validInsts.push_back(get_nv_mma_inst(
                16, 8, 8, mlir::weft::WeftDType::f16, mlir::weft::WeftDType::f32));
            s->gemmInfo.validInsts.push_back(get_nv_mma_inst(
                16, 8, 16, mlir::weft::WeftDType::f16, mlir::weft::WeftDType::f16));

            // --------- NVIDIA ldmatrix.sync.aligned.m8n8.x{4,2}[.trans].shared.b16
            // 1. ldmatrix.m8n8.x4.trans.b16: row-major [K=16, N=16] in SMEM -> 2x m16n8k16 B fragments
            {
                WarpMatrtixCopyShmToRegInfo ldmatrix_x4_trans{mlir::weft::WeftDType::f16};
                ldmatrix_x4_trans.shape = {16, 16};
                ldmatrix_x4_trans.m = 8;
                ldmatrix_x4_trans.n = 8;
                ldmatrix_x4_trans.alt = 4; // num = 4
                ldmatrix_x4_trans.transpose = true;
                ldmatrix_x4_trans.inShmLayout.warp_layout = {16, 2};
                ldmatrix_x4_trans.inShmLayout.warp_layout_order = {0, 1};
                ldmatrix_x4_trans.inShmLayout.thread_creg = {1, 8};
                ldmatrix_x4_trans.inShmLayout.thread_creg_order = {1, 0};
                ldmatrix_x4_trans.inShmLayout.warp_repeat = {1, 1};
                ldmatrix_x4_trans.inShmLayout.warp_repeat_order = {0, 1};

                ldmatrix_x4_trans.outRegLayout.warp_layout = {4, 8};
                ldmatrix_x4_trans.outRegLayout.warp_layout_order = {0, 1};
                ldmatrix_x4_trans.outRegLayout.thread_creg = {2, 1};
                ldmatrix_x4_trans.outRegLayout.thread_creg_order = {0, 1};
                ldmatrix_x4_trans.outRegLayout.warp_repeat = {2, 2};
                ldmatrix_x4_trans.outRegLayout.warp_repeat_order = {0, 1};
                s->matrixLoadInsts.push_back(ldmatrix_x4_trans);
            }
            // 2. ldmatrix.m8n8.x2.trans.b16: row-major [K=16, N=8] in SMEM -> 1x m16n8k16 B fragment
            {
                WarpMatrtixCopyShmToRegInfo ldmatrix_x2_trans{mlir::weft::WeftDType::f16};
                ldmatrix_x2_trans.shape = {16, 8};
                ldmatrix_x2_trans.m = 8;
                ldmatrix_x2_trans.n = 8;
                ldmatrix_x2_trans.alt = 2; // num = 2
                ldmatrix_x2_trans.transpose = true;
                ldmatrix_x2_trans.inShmLayout.warp_layout = {16, 1};
                ldmatrix_x2_trans.inShmLayout.warp_layout_order = {0, 1};
                ldmatrix_x2_trans.inShmLayout.thread_creg = {1, 8};
                ldmatrix_x2_trans.inShmLayout.thread_creg_order = {1, 0};
                ldmatrix_x2_trans.inShmLayout.warp_repeat = {1, 1};
                ldmatrix_x2_trans.inShmLayout.warp_repeat_order = {0, 1};

                ldmatrix_x2_trans.outRegLayout.warp_layout = {4, 8};
                ldmatrix_x2_trans.outRegLayout.warp_layout_order = {0, 1};
                ldmatrix_x2_trans.outRegLayout.thread_creg = {2, 1};
                ldmatrix_x2_trans.outRegLayout.thread_creg_order = {0, 1};
                ldmatrix_x2_trans.outRegLayout.warp_repeat = {2, 1};
                ldmatrix_x2_trans.outRegLayout.warp_repeat_order = {0, 1};
                s->matrixLoadInsts.push_back(ldmatrix_x2_trans);
            }
            // 3. ldmatrix.m8n8.x4.b16: row-major [M=16, K=16] in SMEM -> 1x m16n8k16 A fragment
            {
                WarpMatrtixCopyShmToRegInfo ldmatrix_x4{mlir::weft::WeftDType::f16};
                ldmatrix_x4.shape = {16, 16};
                ldmatrix_x4.m = 8;
                ldmatrix_x4.n = 8;
                ldmatrix_x4.alt = 4; // num = 4
                ldmatrix_x4.transpose = false;
                ldmatrix_x4.inShmLayout.warp_layout = {16, 2};
                ldmatrix_x4.inShmLayout.warp_layout_order = {0, 1};
                ldmatrix_x4.inShmLayout.thread_creg = {1, 8};
                ldmatrix_x4.inShmLayout.thread_creg_order = {1, 0};
                ldmatrix_x4.inShmLayout.warp_repeat = {1, 1};
                ldmatrix_x4.inShmLayout.warp_repeat_order = {0, 1};

                ldmatrix_x4.outRegLayout.warp_layout = {8, 4};
                ldmatrix_x4.outRegLayout.warp_layout_order = {1, 0};
                ldmatrix_x4.outRegLayout.thread_creg = {1, 2};
                ldmatrix_x4.outRegLayout.thread_creg_order = {1, 0};
                ldmatrix_x4.outRegLayout.warp_repeat = {2, 2};
                ldmatrix_x4.outRegLayout.warp_repeat_order = {0, 1};
                s->matrixLoadInsts.push_back(ldmatrix_x4);
            }
            // 4. ldmatrix.m8n8.x4.b16: col-major [K=16, N=16] (dim0 contiguous) -> 2x m16n8k16 B fragments
            {
                WarpMatrtixCopyShmToRegInfo ldmatrix_x4_col{mlir::weft::WeftDType::f16};
                ldmatrix_x4_col.shape = {16, 16};
                ldmatrix_x4_col.m = 8;
                ldmatrix_x4_col.n = 8;
                ldmatrix_x4_col.alt = 4; // num = 4
                ldmatrix_x4_col.transpose = false;
                ldmatrix_x4_col.inShmSwapBits34 = true;
                ldmatrix_x4_col.inShmLayout.warp_layout = {2, 16};
                ldmatrix_x4_col.inShmLayout.warp_layout_order = {1, 0};
                ldmatrix_x4_col.inShmLayout.thread_creg = {8, 1};
                ldmatrix_x4_col.inShmLayout.thread_creg_order = {0, 1};
                ldmatrix_x4_col.inShmLayout.warp_repeat = {1, 1};
                ldmatrix_x4_col.inShmLayout.warp_repeat_order = {0, 1};

                ldmatrix_x4_col.outRegLayout.warp_layout = {4, 8};
                ldmatrix_x4_col.outRegLayout.warp_layout_order = {0, 1};
                ldmatrix_x4_col.outRegLayout.thread_creg = {2, 1};
                ldmatrix_x4_col.outRegLayout.thread_creg_order = {0, 1};
                ldmatrix_x4_col.outRegLayout.warp_repeat = {2, 2};
                ldmatrix_x4_col.outRegLayout.warp_repeat_order = {0, 1};
                s->matrixLoadInsts.push_back(ldmatrix_x4_col);
            }
            // 5. ldmatrix.m8n8.x2.b16: col-major [K=16, N=8] (dim0 contiguous) -> 1x m16n8k16 B fragment
            {
                WarpMatrtixCopyShmToRegInfo ldmatrix_x2_col{mlir::weft::WeftDType::f16};
                ldmatrix_x2_col.shape = {16, 8};
                ldmatrix_x2_col.m = 8;
                ldmatrix_x2_col.n = 8;
                ldmatrix_x2_col.alt = 2; // num = 2
                ldmatrix_x2_col.transpose = false;
                ldmatrix_x2_col.inShmLayout.warp_layout = {2, 8};
                ldmatrix_x2_col.inShmLayout.warp_layout_order = {1, 0};
                ldmatrix_x2_col.inShmLayout.thread_creg = {8, 1};
                ldmatrix_x2_col.inShmLayout.thread_creg_order = {0, 1};
                ldmatrix_x2_col.inShmLayout.warp_repeat = {1, 1};
                ldmatrix_x2_col.inShmLayout.warp_repeat_order = {0, 1};

                ldmatrix_x2_col.outRegLayout.warp_layout = {4, 8};
                ldmatrix_x2_col.outRegLayout.warp_layout_order = {0, 1};
                ldmatrix_x2_col.outRegLayout.thread_creg = {2, 1};
                ldmatrix_x2_col.outRegLayout.thread_creg_order = {0, 1};
                ldmatrix_x2_col.outRegLayout.warp_repeat = {2, 1};
                ldmatrix_x2_col.outRegLayout.warp_repeat_order = {0, 1};
                s->matrixLoadInsts.push_back(ldmatrix_x2_col);
            }
        }
    }
    else if(hwKind == HW_KIND_DCU){
        s->dataCopyInfo.bankcount = 32;
        s->dataCopyInfo.singleBankBytes = 4;
        if(version == HW_VERSION_DCU_BW1000){
            s->dataCopyInfo.supportAsyncCopy = true;
            // Layout candidates, not a guarantee of target compiler support.
            // The supplied gfx936 DTK selects 4B global DMA but rejects 16B;
            // wide transfers use buffer asm in the attention exporter;
            // split32/HCU exports remain explicit toolchain diagnostics.
            s->dataCopyInfo.dmaTransfers = {{4, 4, 4}, {8,8,8},{16, 16, 16}};
            s->dataCopyInfo.asyncCopyAlignBytesNonSwizzle = 4;
            s->syncGranularity.innerBlockLevelSync = true;
            s->syncGranularity.innerWarpgroupSync = false;
            s->syncGranularity.innerWarpLevelSync = false;
            
            auto warpId = mlir::getAffineDimExpr(0, ctx);
            auto laneId = mlir::getAffineDimExpr(1, ctx);
            auto regId = mlir::getAffineDimExpr(2, ctx);
            
            MMAInstInfo info;
            LinearLayout2DDesc& _a = info.desc_a;
            LinearLayout2DDesc& _b = info.desc_b;
            LinearLayout2DDesc& _c = info.desc_c;
            // BW 1000
            auto get_inst = [](int m, int n, int k, mlir::weft::WeftDType abTy, mlir::weft::WeftDType cTy)-> MMAInstInfo {
              MMAInstInfo info{};
              // info.name = "__builtin_amdgcn_mmac_f32_16x16x4f32"
              info.asm_str = "v_mmac_";
              info.constraints = "=v,v,v,0";  // 表示最后一个operand的寄存器 必须和输出D的寄存器分配相同
              // info.constraints = "=v,v,v,v";  // V4fV4hV4hV4f
              llvm::raw_string_ostream ss(info.asm_str);
              info.m = m;
              info.n = n;
              info.k = k;
              ss << mlir::weft::WeftDTypeToString(cTy) << "_" << m << "x" << n << "x" << k << "_"<< mlir::weft::WeftDTypeToString(abTy);
              // WarpMmaRROp supplies {A, B, C}; keep this order consistent
              // with desc_a/desc_b/desc_c. Swapping A/B scrambles nonuniform PV.
              ss << " $0, $1, $2, $3";
              /*
              <inline asm>:1:2: error: srcD is overlap with srcC
                      v_mmac_f32_16x16x16f16 v[2:5], v[0:1], v[2:3], v[4:7]
                      ^
              error: cannot compile inline asm
              */
              LinearLayout2DDesc& _a = info.desc_a;
              LinearLayout2DDesc& _b = info.desc_b;
              LinearLayout2DDesc& _c = info.desc_c;
              for (auto *desc : {&_a, &_b, &_c}) {
                desc->memspace = weftMs::Local;
                desc->wg_layout = {1, 1};
                desc->wg_layout_order = {0, 1};
              }
              _a.warp_layout = {16,4}; _a.warp_layout_order = {0,1}; _a.warp_repeat = {1,1}; _a.warp_repeat_order = {0,1};
              _b.warp_layout = {4,16}; _b.warp_layout_order = {1,0}; _b.warp_repeat = {1,1}; _b.warp_repeat_order = {0,1};
              _c.warp_layout = {16,4}; _c.warp_layout_order = {0,1}; _c.warp_repeat = {1, n / 4};_c.warp_repeat_order = {0,1};
              
              _a.elementType = abTy;
              _b.elementType = abTy;
              _c.elementType = cTy;

              _a.thread_creg = {1,k / _a.warp_layout[1]};
              _a.thread_creg_order = {1,0};
              _b.thread_creg = {k / _b.warp_layout[0],1};
              _b.thread_creg_order = {0,1};
              _c.thread_creg = {1,1};
              _c.thread_creg_order = {0,1};
              return info;
            };
            // v_mmac_16x16x8_f32
            s->gemmInfo.validInsts.push_back(get_inst(16, 16, 8, mlir::weft::WeftDType::f32, mlir::weft::WeftDType::f32));
            // v_mmac_f32_16x16x16_f16
            s->gemmInfo.validInsts.push_back(get_inst(16, 16, 16, mlir::weft::WeftDType::f16, mlir::weft::WeftDType::f32));
            // v_mmac_i32_16x16x32_i8
            // v_mmac_16x16x4_f32
            s->gemmInfo.validInsts.push_back(get_inst(16, 16, 4, mlir::weft::WeftDType::f32, mlir::weft::WeftDType::f32));
            // v_mmac_16x16x4_f32
            // v_mfma_f32_16x16x4f32

            // --------- ldMatrix 相关指令
            // DS_READ_M32x8_B32
            {
                WarpMatrtixCopyShmToRegInfo DS_READ_M32x8_B32{mlir::weft::WeftDType::f32};
                DS_READ_M32x8_B32.shape = {8,32};
                DS_READ_M32x8_B32.m = 32;
                DS_READ_M32x8_B32.n = 8;
                DS_READ_M32x8_B32.inShmLayout.warp_layout = {8,8};
                DS_READ_M32x8_B32.inShmLayout.warp_layout_order = {1,0};
                DS_READ_M32x8_B32.inShmLayout.thread_creg = {1,4};
                DS_READ_M32x8_B32.inShmLayout.thread_creg_order = {1,0};
                DS_READ_M32x8_B32.inShmLayout.warp_repeat = {1,1};
                DS_READ_M32x8_B32.inShmLayout.warp_repeat_order = {1,0};
                
                DS_READ_M32x8_B32.outRegLayout.warp_layout = {4,16};
                DS_READ_M32x8_B32.outRegLayout.warp_layout_order = {1,0};
                DS_READ_M32x8_B32.outRegLayout.thread_creg = {2,1};
                DS_READ_M32x8_B32.outRegLayout.thread_creg_order = {0,1};
                DS_READ_M32x8_B32.outRegLayout.warp_repeat = {1,2};
                DS_READ_M32x8_B32.outRegLayout.warp_repeat_order = {1,0};
                s->matrixLoadInsts.push_back(DS_READ_M32x8_B32);
            }
            //  DS_READ_M32x16_B16
            {
                WarpMatrtixCopyShmToRegInfo DS_READ_M32x16_B16{mlir::weft::WeftDType::f16};
                DS_READ_M32x16_B16.shape = {16,32};
                DS_READ_M32x16_B16.m = 32;
                DS_READ_M32x16_B16.n = 16;
                DS_READ_M32x16_B16.inShmLayout.warp_layout = {16,4};
                DS_READ_M32x16_B16.inShmLayout.warp_layout_order = {1,0};
                DS_READ_M32x16_B16.inShmLayout.thread_creg = {1,8};
                DS_READ_M32x16_B16.inShmLayout.thread_creg_order = {1,0};
                DS_READ_M32x16_B16.inShmLayout.warp_repeat = {1,1};
                DS_READ_M32x16_B16.inShmLayout.warp_repeat_order = {1,0};

                DS_READ_M32x16_B16.outRegLayout.warp_layout = {4,16};
                DS_READ_M32x16_B16.outRegLayout.warp_layout_order = {1,0};
                DS_READ_M32x16_B16.outRegLayout.thread_creg = {4,1};
                DS_READ_M32x16_B16.outRegLayout.thread_creg_order = {0,1};
                DS_READ_M32x16_B16.outRegLayout.warp_repeat = {1,2};
                DS_READ_M32x16_B16.outRegLayout.warp_repeat_order = {1,0};
                s->matrixLoadInsts.push_back(DS_READ_M32x16_B16);
            }
            //  DS_READ_M32x16_B16_ALT
            {
                WarpMatrtixCopyShmToRegInfo DS_READ_M32x16_B16_ALT{mlir::weft::WeftDType::f16};
                DS_READ_M32x16_B16_ALT.shape = {16,32};
                DS_READ_M32x16_B16_ALT.m = 32;
                DS_READ_M32x16_B16_ALT.n = 16;
                DS_READ_M32x16_B16_ALT.alt = 1;
                DS_READ_M32x16_B16_ALT.inShmLayout.warp_layout = {16,4};
                DS_READ_M32x16_B16_ALT.inShmLayout.warp_layout_order = {1,0};
                DS_READ_M32x16_B16_ALT.inShmLayout.thread_creg = {1,8};
                DS_READ_M32x16_B16_ALT.inShmLayout.thread_creg_order = {1,0};
                DS_READ_M32x16_B16_ALT.inShmLayout.warp_repeat = {1,1};
                DS_READ_M32x16_B16_ALT.inShmLayout.warp_repeat_order = {1,0};

                DS_READ_M32x16_B16_ALT.outRegLayout.warp_layout = {4,16};
                DS_READ_M32x16_B16_ALT.outRegLayout.warp_layout_order = {1,0};
                DS_READ_M32x16_B16_ALT.outRegLayout.thread_creg = {4,2};
                DS_READ_M32x16_B16_ALT.outRegLayout.thread_creg_order = {0,1};
                DS_READ_M32x16_B16_ALT.outRegLayout.warp_repeat = {1,1};
                DS_READ_M32x16_B16_ALT.outRegLayout.warp_repeat_order = {1,0};

                s->matrixLoadInsts.push_back(DS_READ_M32x16_B16_ALT);
            }
        }
    }
    return s;
}
