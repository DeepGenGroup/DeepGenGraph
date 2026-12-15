#include "Pipeline/SharedMemoryBudget.h"
#include "Analysis/LivelinessAnalyze.h"
#include "Dialect/Weft/IR/WeftDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include <cstdlib>
using namespace mlir;
static void check(bool v, const char *why) {
  if (!v) { llvm::errs() << "FAIL: " << why << '\n'; std::exit(1); }
}
static std::string text(Operation *op) {
  std::string s; llvm::raw_string_ostream out(s); op->print(out); return s;
}
int main() {
  DialectRegistry registry;
  registry.insert<func::FuncDialect, arith::ArithDialect, memref::MemRefDialect,
                  gpu::GPUDialect, weft::WeftDialect>();
  MLIRContext ctx(registry);
  const char *source = R"mlir(module {
    func.func @kernel() attributes {thread_num = 64 : i32, weft.shm_max_budget = 32 : i64} {
      %z = arith.constant 0 : index
      %one = arith.constant 1.0 : f32
      %a = memref.alloc() alignment = 16 : memref<8xf32, 3>
      memref.store %one, %a[%z] : memref<8xf32, 3>
      gpu.barrier
      %b = memref.alloc() alignment = 16 : memref<8xf32, 3>
      memref.store %one, %b[%z] : memref<8xf32, 3>
      return
    }
  })mlir";
  auto parse = [&] {
    auto m = parseSourceString<ModuleOp>(source, &ctx);
    check(bool(m), "parse budget fixture");
    return m;
  };
  // Logical sum 64, physical reuse 32: the first attempt must be accepted.
  auto module = parse(); unsigned calls = 0;
  check(succeeded(pipeline::runWithSharedMemoryBudget(module, [&](bool enabled) {
    ++calls; check(enabled, "first attempt enabled");
    auto f = *module->getOps<func::FuncOp>().begin();
    check(weft::reuseSharedMemory(f), "physical liveness reuses sequential storage");
    return verify(*module);
  })), "reuse fits exact budget");
  check(calls == 1 && !(*module)->hasAttr(pipeline::deferredSharedBudgetAttr), "accept discards backup/marker");
  // A failed candidate mutates both IR and attributes. Retry must recover the
  // pristine module, not merely remove versioning markers from mutated IR.
  module = parse(); calls = 0;
  check(succeeded(pipeline::runWithSharedMemoryBudget(module, [&](bool enabled) {
    ++calls; check(enabled, "stream retry enabled");
    auto f = *module->getOps<func::FuncOp>().begin();
    check(!f->hasAttr("test.partial"), "deep rollback restores attrs");
    check(std::distance(f.getOps<memref::AllocOp>().begin(), f.getOps<memref::AllocOp>().end()) == 2,
          "deep rollback restores original storage");
    if (calls == 1) f->setAttr("test.partial", UnitAttr::get(&ctx));
    else weft::reuseSharedMemory(f);
    return success();
  })), "over-budget candidate retries");
  check(calls == 2, "second attempt accepted");
  module = parse(); calls = 0;
  check(succeeded(pipeline::runWithSharedMemoryBudget(module, [&](bool enabled) {
    ++calls;
    if (!enabled) weft::reuseSharedMemory(*module->getOps<func::FuncOp>().begin());
    return success();
  })), "serial retry accepted");
  check(calls == 3, "bounded serial fallback");
  module = parse(); auto original = text(*module); calls = 0;
  check(failed(pipeline::runWithSharedMemoryBudget(module, [&](bool) { ++calls; return success(); })),
        "unavoidable budget violation fails");
  check(calls == 3 && text(*module) == original, "failure restores entire original module");
  module = parse(); original = text(*module);
  check(failed(pipeline::runWithSharedMemoryBudget(module, [&](bool) {
    (*module)->setAttr("test.partial", UnitAttr::get(&ctx)); return failure();
  })) && text(*module) == original, "lowering failure restores module");
  llvm::outs() << "PASS physical budget: reuse, exact boundary, deep rollback, serial fallback, failure restoration\n";
}
