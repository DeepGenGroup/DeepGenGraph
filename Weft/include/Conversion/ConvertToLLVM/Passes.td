#ifndef THREADIR_TO_LLVM_CONVERSION_PASSES
#define THREADIR_TO_LLVM_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"


def ThreadLevelIRLegalize: Pass<"thread-ir-legalize", "::mlir::ModuleOp"> {
  let summary = "对threadLevelIR进行合法化变换 准备将其lower to LLVM";
  let description = [{}];

  let constructor = "mlir::weft::createThreadLevelIRLegalizePass()";

  let dependentDialects = [
    "mlir::weft::WeftDialect",
    "mlir::NVVM::NVVMDialect"
  ];
}

def IRDeepOptimize: Pass<"ir-deep-optimize", "func::FuncOp"> {
  let summary = "Staticize vector indices, then interleave independent memory and compute ops";
  let options = [Option<"reorderAfterUnroll", "reorder-after-unroll", "bool", "true",
                       "Schedule straight-line memory/compute operations after unrolling">];
  let description = [{}];

  let constructor = "mlir::weft::createIRDeepOptimizePass()";

  let dependentDialects = [
    "mlir::affine::AffineDialect", "mlir::arith::ArithDialect",
    "mlir::vector::VectorDialect"
  ];
}

def BarrierOptimize: Pass<"barrier-optimize", "func::FuncOp"> {
  let summary = "Remove workgroup barriers without cross-thread memory dependencies";
  let constructor = "mlir::weft::createBarrierOptimizePass()";
}

def LowerWeftAsyncCopy: Pass<"weft-lower-async-copy", "::mlir::ModuleOp"> {
  let summary = "Lower block tile copies and buffer readiness for gfx936";
  let constructor = "mlir::weft::createLowerWeftAsyncCopyPass()";
}

def LowerWeftSchedBarrier: Pass<"weft-lower-sched-barrier", "::mlir::ModuleOp"> {
  let summary = "Lower Weft scheduling boundaries to AMDGPU scheduler intrinsics";
  let constructor = "mlir::weft::createLowerWeftSchedBarrierPass()";
  let dependentDialects = ["mlir::weft::WeftDialect", "mlir::LLVM::LLVMDialect"];
}

def LowerWeftPhiloxRand4x: Pass<"weft-lower-philox-rand4x", "::mlir::ModuleOp"> {
  let summary = "Lower weft.philox_rand4x to calls to a single noinline Philox4x32-10 helper";
  let constructor = "mlir::weft::createLowerWeftPhiloxRand4xPass()";
  let dependentDialects = ["mlir::weft::WeftDialect", "mlir::LLVM::LLVMDialect"];
}

def FuseFragmentAccumulator: Pass<"fuse-fragment-accumulator", "func::FuncOp"> {
  let summary = "Fuse a full-tile add into independent MMA fragment updates";
  let constructor = "mlir::weft::createFuseFragmentAccumulatorPass()";
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::vector::VectorDialect"];
}

def ThreadMaskAddBypass: Pass<"weft-bypass-mask-adds", "func::FuncOp"> {
  let summary = "Bypass zero-mask additions in thread SSA before LLVM lowering";
  let constructor = "mlir::weft::createThreadMaskAddBypassPass()";
  let options = [Option<"mode", "mode", "std::string", "\"approx\"",
      "off or approx; approx explicitly permits signed-zero differences in matched mask additions">];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::vector::VectorDialect", "mlir::scf::SCFDialect"];
}

def ApproximateThreadMath: Pass<"weft-approximate-thread-math", "func::FuncOp"> {
  let summary = "Share FP32 reciprocals in thread IR (explicit approximate mode only)";
  let constructor = "mlir::weft::createApproximateThreadMathPass()";
  let dependentDialects = ["mlir::arith::ArithDialect"];
}

def CanonicalizeThreadLDSAddresses : Pass<"weft-canonicalize-lds-addresses", "func::FuncOp"> {
  let summary = "Prove shared load alignment and constant address differences in ThreadIR";
  let constructor = "mlir::weft::createCanonicalizeThreadLDSAddressesPass()";
}

#endif // THREADIR_TO_LLVM_CONVERSION_PASSES
