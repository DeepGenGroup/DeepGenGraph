#include "Pipeline/SharedMemoryBudget.h"
#include "Pipeline/LoopBufferPlan.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include <limits>

using namespace mlir;
namespace mlir::pipeline {
namespace {
LogicalResult validateBudgets(ModuleOp module, bool &hasBudget) {
  for (auto f : module.getOps<func::FuncOp>()) {
    Attribute attr = f->getAttr("weft.shm_max_budget");
    if (!attr) continue;
    hasBudget = true;
    auto n = dyn_cast<IntegerAttr>(attr);
    if (!n || n.getType().isInteger(1) || n.getValue().getBitWidth() > 64 ||
        n.getValue().isNegative() || n.getInt() < 0)
      return f.emitError("weft.shm_max_budget must be a nonnegative signed i64 integer (bytes)");
  }
  return success();
}
bool fitsPhysicalBudget(ModuleOp module) {
  bool fits = true;
  for (auto f : module.getOps<func::FuncOp>()) {
    auto budget = f->getAttrOfType<IntegerAttr>("weft.shm_max_budget");
    if (!budget) continue;
    uint64_t bytes = 0;
    bool known = true;
    // Count actual remaining allocations, including buffers excluded from
    // pooling. Views own no storage. Do not infer reuse a second time.
    f.walk([&](Operation *op) {
      if (!isa<memref::AllocOp, memref::AllocaOp, weft::AllocBufferOp,
               memref::GetGlobalOp>(op)) return;
      auto type = dyn_cast<MemRefType>(op->getResult(0).getType());
      if (!type || type.getMemorySpaceAsInt() != 3) return;
      if (isa<weft::AllocBufferOp, memref::GetGlobalOp>(op) ||
          !type.hasStaticShape() || !type.getLayout().isIdentity() ||
          !isa<IntegerType, FloatType>(type.getElementType())) {
        known = false; return;
      }
      uint64_t size = (type.getElementTypeBitWidth() + 7) / 8;
      constexpr uint64_t limit = std::numeric_limits<uint64_t>::max();
      for (int64_t dim : type.getShape()) {
        if (size && uint64_t(dim) > limit / size) { known = false; return; }
        size *= dim;
      }
      uint64_t alignment = 1;
      if (auto a = op->getAttrOfType<IntegerAttr>("alignment")) {
        if (a.getInt() <= 0) { known = false; return; }
        alignment = a.getInt();
      }
      uint64_t pad = (alignment - bytes % alignment) % alignment;
      if (pad > limit - bytes || size > limit - bytes - pad) { known = false; return; }
      bytes += pad + size;
    });
    bool accepted = known && bytes <= uint64_t(budget.getInt());
    fits &= accepted;
    llvm::errs() << "Physical shared budget: function=" << f.getSymName()
                 << ", LDS=" << (known ? std::to_string(bytes) : "unknown")
                 << ", budget=" << budget.getInt()
                 << (accepted ? ", accepted\n" : ", rejected\n");
  }
  return fits;
}
} // namespace
LogicalResult runWithSharedMemoryBudget(OwningOpRef<ModuleOp> &module,
    llvm::function_ref<LogicalResult(bool)> lower) {
  bool hasBudget = false;
  if (failed(validateBudgets(*module, hasBudget))) return failure();
  if (!hasBudget) return lower(true);
  OwningOpRef<ModuleOp> backup(cast<ModuleOp>(module->clone()));
  for (unsigned attempt = 0; attempt != 3; ++attempt) {
    if (attempt) {
      module = OwningOpRef<ModuleOp>(cast<ModuleOp>(backup->clone()));
      module->walk([](func::FuncOp f) {
        if (!f->hasAttr("weft.shm_max_budget")) return;
        f.walk([](Operation *op) {
          op->removeAttr(loopPipelineHintAttr);
          op->removeAttr(loopBufferSlotsAttr);
        });
      });
      llvm::errs() << "Shared budget rollback: restored module; retry="
                   << (attempt == 1 ? "stream scheduling" : "serial storage") << '\n';
    }
    (*module)->setAttr(deferredSharedBudgetAttr, UnitAttr::get(module->getContext()));
    if (failed(lower(attempt != 2))) {
      module = std::move(backup);
      return failure();
    }
    (*module)->removeAttr(deferredSharedBudgetAttr);
    if (fitsPhysicalBudget(*module)) return success();
  }
  module = std::move(backup);
  return module->emitError("physical shared storage exceeds weft.shm_max_budget even after rollback to serial storage");
}
} // namespace mlir::pipeline
