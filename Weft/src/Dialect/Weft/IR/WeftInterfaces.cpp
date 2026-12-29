#include "Dialect/Weft/IR/WeftDialect.h"
#include "Dialect/Weft/IR/WeftInterfaces.cpp.inc"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Matchers.h"

namespace mlir::weft {
namespace {
bool registerValues(Operation *op) {
  auto reg = [](Type type) {
    return isa<VectorType, FragmentType>(type) || type.isIntOrIndexOrFloat();
  };
  return llvm::all_of(op->getOperandTypes(), reg) &&
         llvm::all_of(op->getResultTypes(), reg);
}
} // namespace

ControlUniformity getControlUniformity(Value value, unsigned depth) {
  using U = ControlUniformity;
  if (depth > 64) return U::Unknown;
  if (matchPattern(value, m_Constant())) return U::Workgroup;
  auto meet = [](U a, U b) { return static_cast<U>(std::min(int(a), int(b))); };
  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (auto f = dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
        f && f->hasAttr("thread_num") && value.getType().isIntOrIndexOrFloat())
      return U::Workgroup;
    auto loop = dyn_cast<affine::AffineForOp>(arg.getOwner()->getParentOp());
    if (!loop || arg != loop.getInductionVar()) return U::Unknown;
    U result = U::Workgroup;
    for (Value input : loop.getControlOperands()) result = meet(result, getControlUniformity(input, depth + 1));
    return result;
  }
  Operation *op = value.getDefiningOp();
  if (!op) return U::Unknown;
  if (auto dim = dyn_cast<memref::DimOp>(op)) {
    auto root = dyn_cast<BlockArgument>(dim.getSource());
    auto f = root ? dyn_cast<func::FuncOp>(root.getOwner()->getParentOp()) : func::FuncOp{};
    if (f && f->hasAttr("thread_num") && getControlUniformity(dim.getIndex(), depth + 1) == U::Workgroup)
      return U::Workgroup;
  }
  if (isa<WaveAnyOp, SoftmaxRebaseRequiredOp>(op)) return U::Wave;
  if (isa<gpu::BlockIdOp, gpu::BlockDimOp, gpu::GridDimOp>(op)) return U::Workgroup;
  if (!value.getType().isIntOrIndex() ||
      (!isa<affine::AffineApplyOp, affine::AffineMinOp, affine::AffineMaxOp>(op) &&
       op->getName().getDialectNamespace() != "arith")) return U::Unknown;
  U result = U::Workgroup;
  for (Value input : op->getOperands()) result = meet(result, getControlUniformity(input, depth + 1));
  return result;
}

ExecutionSemantics inferExecutionSemantics(Operation *op) {
  using S = ExecutionScope;
  using K = ScheduleKind;
  if (isa<SchedBarrierOp>(op))
    return {S::Thread, K::SchedBarrier, false, false, true};
  if (isa<WarpMmaRROp, GemmFragOp>(op))
    return {S::Warp, K::MMA, true, true, true};
  if (isa<WaveAnyOp>(op))
    return {S::Warp, K::Compute, true, true, true};
  if (isa<SoftmaxRebaseRequiredOp>(op))
    return {S::Warp, K::Compute, registerValues(op), true, true};
  if (isa<GemmOp>(op))
    return {S::Workgroup, K::MMA, registerValues(op), true, true};
  if (auto reduce = dyn_cast<ReduceFragOp>(op)) {
    bool lanes = reduce.getLaneExtent() > 1;
    return {lanes ? S::Warp : S::Thread, K::Compute, true, lanes, lanes};
  }
  if (isa<ReduceOp>(op))
    return {S::Workgroup, K::Compute, registerValues(op), true, true};
  if (isa<ConvertLayoutFragOp, ConvertLayoutOp>(op))
    // Even a shuffle plan is collective. Scratch and barriers remain explicit
    // effects until lowering has proved and emitted the selected implementation.
    return {S::Workgroup, K::Layout, false, true, true};
  if (isa<AsyncCopyGmToShmOp>(op))
    return {S::Workgroup, K::AsyncIssue, false, true, true};
  if (isa<WaitBufferReadyOp, GemmWaitOp>(op))
    return {S::Workgroup, K::Wait, false, true, true};
  if (isa<SyncThreadsInBlockOp>(op))
    return {S::Workgroup, K::Barrier, false, true, true};
  if (auto read = dyn_cast<ReadMatrixFromShmOp>(op))
    return {read.isBlockForm() ? S::Workgroup : S::Warp,
            K::Load, false, true, true};
  if (isa<LoadFragOp, LDSLoadOp>(op))
    return {S::Thread, K::Load, false, false, true};
  if (isa<StoreFragOp>(op))
    return {S::Thread, K::Store, false, false, true};
  if (isa<CopyOp, CopyToRegOp>(op))
    return {S::Workgroup, K::Copy, false, false, true};
  if (isa<FillOp>(op))
    return {S::Workgroup, K::Store, false, false, true};
  if (isa<AddOp, SubOp, MulOp, DivOp, MaxOp, Exp2Op, Log2Op, RsqrtOp, SoftmaxRebaseDeltaOp, CastOp, ZeroOp>(op)) {
    bool registers = registerValues(op);
    return {S::Workgroup, K::Compute, registers, false, !registers};
  }
  if (isa<ExtractFragOp, InsertFragOp, PackFragOp, UnpackFragOp,
          ElementwiseFragOp, BroadcastFragOp, ConvertPackOp,
          PhiloxRand4xOp>(op))
    return {S::Thread, K::Compute, true, false, false};
  if (isa<AsyncTaskCompletedOp, BufferViewOp>(op))
    return {S::Workgroup, K::Compute, false, false, false};
  if (op->getNumRegions())
    return {S::Unknown, K::Region, false, false, true};
  return {};
}

ExecutionSemantics getExecutionSemantics(Operation *op) {
  if (!op) return {};
  if (auto interface = dyn_cast<ExecutionOpInterface>(op))
    return interface.getExecutionSemantics();
  return {};
}

bool isOrdinaryRegisterComputation(Operation *op) {
  if (!op || op->getNumRegions() || op->hasTrait<OpTrait::IsTerminator>())
    return false;
  if (auto interface = dyn_cast<ExecutionOpInterface>(op)) {
    auto semantics = interface.getExecutionSemantics();
    if (semantics.collective || semantics.schedulingBoundary) return false;
  }
  return isMemoryEffectFree(op) && isSpeculatable(op);
}

void getComputedTileReadEffects(Operation *op,
    SmallVectorImpl<MemoryEffects::EffectInstance> &effects) {
  for (OpOperand &operand : op->getOpOperands())
    if (isa<BaseMemRefType>(operand.get().getType()))
      effects.emplace_back(MemoryEffects::Read::get(), &operand,
                           SideEffects::DefaultResource::get());
}

#define COMPUTED_READ_EFFECTS(OP) \
  void OP::getEffects(SmallVectorImpl<MemoryEffects::EffectInstance> &effects) { \
    getComputedTileReadEffects(getOperation(), effects); \
  }
COMPUTED_READ_EFFECTS(AddOp)
COMPUTED_READ_EFFECTS(SubOp)
COMPUTED_READ_EFFECTS(MulOp)
COMPUTED_READ_EFFECTS(DivOp)
COMPUTED_READ_EFFECTS(MaxOp)
COMPUTED_READ_EFFECTS(SoftmaxRebaseDeltaOp)
COMPUTED_READ_EFFECTS(Exp2Op)
COMPUTED_READ_EFFECTS(Log2Op)
COMPUTED_READ_EFFECTS(RsqrtOp)
COMPUTED_READ_EFFECTS(CastOp)
#undef COMPUTED_READ_EFFECTS
} // namespace mlir::weft
