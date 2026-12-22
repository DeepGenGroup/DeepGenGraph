// Shared legality and lowering contracts for late ThreadIR scheduling.
#ifndef DEEPGENGRAPH_THREAD_SCHEDULE_UTILS_H
#define DEEPGENGRAPH_THREAD_SCHEDULE_UTILS_H
#include "Conversion/ConvertToLLVM/RegisterMMAUtils.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include <cassert>
#include <cstdint>

namespace mlir::weft::thread_schedule {
using Ops = SmallVector<Operation *, 64>;
constexpr StringLiteral Barrier = "llvm.amdgcn.sched.barrier";

namespace barrier_mask {
// Use leaf classes only. Setting an aggregate ALU/VMEM/DS bit would also
// permit its protected children (including MATRIX, TRANS or LDS_DMA).
inline constexpr uint32_t VALU = 0x002, SALU = 0x004, MATRIX = 0x008;
inline constexpr uint32_t VMEM_READ = 0x020, VMEM_WRITE = 0x040;
inline constexpr uint32_t DS_READ = 0x100, DS_WRITE = 0x200;
inline constexpr uint32_t TRANS = 0x400, LDS_DMA = 0x800;
inline constexpr uint32_t MEMORY = VMEM_READ | VMEM_WRITE | DS_READ |
                                   DS_WRITE | LDS_DMA;
inline constexpr uint32_t ALL = VALU | SALU | MATRIX | MEMORY | TRANS;
constexpr uint32_t allowExcept(uint32_t protectedClasses) {
  return ALL & ~protectedClasses;
}
} // namespace barrier_mask

inline bool mma(Operation *op, bool allowShapeAliases = false) {
  if (!op || op->getNumOperands() != 3 || op->getNumResults() != 1) return false;
  auto *ctx = op->getContext();
  auto ab = VectorType::get({4}, Float16Type::get(ctx));
  auto cd = VectorType::get({4}, Float32Type::get(ctx));
  auto matches = [&](Type type, VectorType expected) {
    if (type == expected) return true;
    auto vector = dyn_cast<VectorType>(type);
    return allowShapeAliases && vector && !vector.isScalable() &&
           vector.getNumElements() == expected.getNumElements() &&
           vector.getElementType() == expected.getElementType();
  };
  if (!matches(op->getOperand(0).getType(), ab) ||
      !matches(op->getOperand(1).getType(), ab) ||
      !matches(op->getOperand(2).getType(), cd) ||
      op->getResult(0).getType() != op->getOperand(2).getType()) return false;
  auto semantics = getExecutionSemantics(op);
  if (semantics.kind == ScheduleKind::MMA && semantics.registerOnly &&
      semantics.scope == ExecutionScope::Warp) {
    auto name = op->getAttrOfType<StringAttr>("inst_name");
    auto constraints = op->getAttrOfType<StringAttr>("inst_constraints");
    return name && constraints && isRegisterMMA(name, constraints);
  }
  auto assembly = dyn_cast<LLVM::InlineAsmOp>(op);
  return assembly && !assembly.getIsAlignStack() && !assembly.getOperandAttrs() &&
         isRegisterMMA(assembly.getAsmString(), assembly.getConstraints());
}

inline bool protectedFunction(func::FuncOp f) {
  for (StringRef name : {"strictfp", "llvm.strictfp", "optnone", "llvm.optnone",
                         "optimize_none", "llvm.optimize_none"})
    if (f->hasAttr(name)) return true;
  for (StringRef key : {"passthrough", "llvm.passthrough"})
    if (auto attrs = f->getAttrOfType<ArrayAttr>(key))
      for (Attribute attr : attrs) {
        if (auto pair = dyn_cast<ArrayAttr>(attr)) if (!pair.empty()) attr = pair[0];
        if (auto name = dyn_cast<StringAttr>(attr))
          if (name.getValue() == "strictfp" || name.getValue() == "optnone") return true;
      }
  return false;
}

inline bool pure(Operation *op) {
  return isOrdinaryRegisterComputation(op);
}
// A planned next-iteration launch stays fixed while register-only softmax
// computations are scheduled around it. Check the region, not just its marker.
inline bool crossIterationIssue(Operation *op) {
  if (!isa<scf::IfOp>(op) || !op->hasAttr("weft.cross_bn_k0")) return false;
  return !op->walk([&](Operation *nested) {
    // The last iteration may select a guarded successor in the else arm.
    // Keep both guards fixed and inspect all operations in both regions.
    if ((isa<scf::IfOp>(nested) && nested->hasAttr("weft.cross_bn_k0")) ||
        isa<scf::YieldOp, AsyncCopyGmToShmOp>(nested) || pure(nested))
      return WalkResult::advance();
    return WalkResult::interrupt();
  }).wasInterrupted();
}
inline bool wrapper(Operation *op) {
  return isa<vector::ExtractOp, vector::FromElementsOp, vector::InsertOp,
             vector::ShapeCastOp, vector::BitCastOp, vector::BroadcastOp,
             vector::ShuffleOp>(op) && pure(op);
}
inline bool address(Operation *op) {
  if (!pure(op)) return false;
  if (isa<affine::AffineApplyOp>(op)) return true;
  return op->getName().getDialectNamespace() == "arith" &&
         llvm::all_of(op->getResultTypes(), [](Type t) {
           return t.isIndex() || isa<IntegerType>(t);
         });
}

// Fold only an exact vector extract/reassemble identity, including all lanes.
// This exposes real MMAC operands without relying on LLVM InstCombine.
inline void foldVectorViews(func::FuncOp f) {
  SmallVector<vector::FromElementsOp> packs;
  f.walk([&](vector::FromElementsOp op) { packs.push_back(op); });
  for (auto pack : packs) {
    auto type = dyn_cast<VectorType>(pack.getType());
    if (!type || type.getRank() != 1 || type.isScalable()) continue;
    Value source;
    SmallVector<Operation *> extracts;
    bool valid = true;
    for (auto [n, value] : llvm::enumerate(pack->getOperands())) {
      auto extract = value.getDefiningOp<vector::ExtractOp>();
      if (!extract || extract.getSource().getType() != type ||
          extract.getStaticPosition().size() != 1 ||
          extract.getStaticPosition()[0] != int64_t(n) ||
          (source && source != extract.getSource())) { valid = false; break; }
      source = extract.getSource();
      extracts.push_back(extract);
    }
    if (!valid || !source) continue;
    pack.getResult().replaceAllUsesWith(source);
    pack.erase();
    for (Operation *extract : extracts) if (extract->use_empty()) extract->erase();
  }
}

inline LLVM::MemoryEffectsAttr guardEffects(MLIRContext *ctx) {
  using E = LLVM::ModRefInfo;
  return LLVM::MemoryEffectsAttr::get(ctx, {E::NoModRef, E::NoModRef,
      E::ModRef, E::NoModRef, E::NoModRef, E::NoModRef});
}
inline LogicalResult checkGuard(ModuleOp module) {
  if (Operation *symbol = module.lookupSymbol(Barrier)) {
    auto f = dyn_cast<LLVM::LLVMFuncOp>(symbol);
    auto type = LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(module.getContext()),
        {IntegerType::get(module.getContext(), 32)}, false);
    if (!f || !f.isExternal() || f.getFunctionType() != type)
      return module.emitError("conflicting declaration for ") << Barrier;
  }
  return success();
}
// Require the owning scheduler to choose its allow mask explicitly.
inline SchedBarrierOp guard(Operation *before, StringRef marker, uint32_t mask) {
  OpBuilder b(before);
  auto barrier = b.create<SchedBarrierOp>(before->getLoc(), b.getI32IntegerAttr(mask));
  barrier->setAttr(marker, b.getUnitAttr());
  return barrier;
}

// These planner-owned boundaries fix the memory/MMA schedule. A later register
// scheduler may refine it only if it proves that every other operation,
// including these guards, remains in the same order. Explicit guards and the
// final softmax guards do not grant this permission. Software refinement and
// the backend instruction allow mask are separate contracts.
inline constexpr StringLiteral MemoryMMAGuard = "weft.memory_mma_guard";
inline void guardMemoryAndMMA(Operation *before, StringRef marker, uint32_t mask) {
  assert((mask & ~(barrier_mask::VALU | barrier_mask::SALU |
                   barrier_mask::TRANS)) == 0 && "must protect memory and MMA");
  auto barrier = guard(before, marker, mask);
  barrier->setAttr(MemoryMMAGuard, UnitAttr::get(before->getContext()));
}

inline bool isRefinableMemoryMMAGuard(Operation *op) {
  auto barrier = dyn_cast<SchedBarrierOp>(op);
  return barrier && op->hasAttrOfType<UnitAttr>(MemoryMMAGuard) &&
         (barrier.getMask() & ~(barrier_mask::VALU | barrier_mask::SALU |
                               barrier_mask::TRANS)) == 0;
}

inline bool isScheduleBarrier(Operation *op) {
  if (isa<SchedBarrierOp>(op)) return true;
  auto call = dyn_cast<LLVM::CallOp>(op);
  return call && call.getCallee() && *call.getCallee() == Barrier;
}

// A class mask describes machine instructions, not arbitrary Weft operations.
// Until selection, conservatively reject movement across either representation.
inline bool preservesScheduleBarriers(ArrayRef<Operation *> original,
                                      ArrayRef<Operation *> order) {
  DenseMap<Operation *, unsigned> regions;
  unsigned region = 0;
  for (Operation *op : original) {
    if (isScheduleBarrier(op)) ++region;
    regions[op] = region;
    if (isScheduleBarrier(op)) ++region;
  }
  region = 0;
  for (Operation *op : order) {
    if (isScheduleBarrier(op)) ++region;
    if (regions.lookup(op) != region) return false;
    if (isScheduleBarrier(op)) ++region;
  }
  return true;
}

// A passthrough attribute survives Func-to-LLVM and LLVM IR translation. Late
// optimizations use it to respect the schedule, never to reconstruct it.
inline void markFunction(func::FuncOp f, StringRef marker, StringRef value) {
  OpBuilder b(f.getContext());
  f->setAttr(marker, b.getStringAttr(value));
  SmallVector<Attribute> attrs;
  if (auto old = f->getAttrOfType<ArrayAttr>("llvm.passthrough"))
    attrs.append(old.begin(), old.end());
  attrs.push_back(b.getArrayAttr({b.getStringAttr(marker), b.getStringAttr(value)}));
  f->setAttr("llvm.passthrough", b.getArrayAttr(attrs));
}
} // namespace mlir::weft::thread_schedule
#endif
