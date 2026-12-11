#ifndef WEFT_PASSES
#define WEFT_PASSES

include "mlir/Pass/PassBase.td"

def DeepgengraphSimplify: Pass<"deepgengraph-simplify", "::mlir::deepgengraph::KernelOp"> {
  let summary = "简化 Deepgengraph IR表示";
  let description = [{
  inline device_kenrel_op
  将 return arg 放进参数列表，并修改函数签名
  之后修改相关 empty_ptr_op为 ptrOp
  }];

  let constructor = "mlir::weft::createDeepgenGraphSimplifyPass()";

  let dependentDialects = [
    "mlir::deepgengraph::DeepgengraphDialect",
    "mlir::deepgengraph::triton::DeepgengraphTritonDialect",
    "::mlir::gpu::GPUDialect"
  ];
}

def KernelOpToWeft: Pass<"kernelop-convert-to-weft", "::mlir::ModuleOp"> {
  let summary = "Deepgengraph kernelop convert to Weft";
  let description = [{
  }];

  let constructor = "mlir::weft::createConvertKernelOpToWeftPass()";

  let dependentDialects = [
    "mlir::deepgengraph::DeepgengraphDialect",
    "mlir::deepgengraph::triton::DeepgengraphTritonDialect",
    "mlir::weft::WeftDialect",
    "gpu::GPUDialect"
  ];
}

def MemAndCalcOpToWeft: Pass<"dg-convert-to-weft", "weft::KernelOp"> {
  let summary = "Deepgengraph memop and calcop convert to Weft";
  let description = [{
  }];

  let constructor = "mlir::weft::createConvertMemAndCalcOpPass()";

  let dependentDialects = [
    "mlir::deepgengraph::DeepgengraphDialect",
    "mlir::deepgengraph::triton::DeepgengraphTritonDialect",
    "mlir::weft::WeftDialect",
    "gpu::GPUDialect"
  ];
}


def WeftCanonicalize: Pass<"weft-canonicalize", "weft::KernelOp"> {
  let summary = "对firsk 中的某些结构进行化简";
  let description = [{
  }];

  let constructor = "mlir::weft::createWeftCanonicalizePass()";

  let dependentDialects = [
    "mlir::deepgengraph::DeepgengraphDialect",
    "mlir::deepgengraph::triton::DeepgengraphTritonDialect",
    "mlir::weft::WeftDialect",
    "gpu::GPUDialect"
  ];
}

// def WeftLayoutInfer: Pass<"weft-layout-infer", "func::FuncOp"> {
//   let summary = "对firsk 内的memref类型添加 gpulayout 属性";
//   let description = [{
//   }];

//   let constructor = "mlir::weft::createWeftLayoutInferPass()";

//   let dependentDialects = [
//     "mlir::deepgengraph::DeepgengraphDialect",
//     "mlir::deepgengraph::triton::DeepgengraphTritonDialect",
//     "mlir::weft::WeftDialect",
//     "gpu::GPUDialect"
//   ];
// }

def weftOverlap: Pass<"weft-overlap", "::mlir::weft::KernelOp"> {
  let summary = "weft overlap ";
  let description = [{
    overlap
  }];

  let constructor = "mlir::weft::createOverlapPass()";

  let dependentDialects = [
    "mlir::weft::WeftDialect",
  ];
}

def WeftOpFuse: Pass<"weft-op-fuse", "::mlir::func::FuncOp"> {
  let summary = "Fuse compatible operations in Weft block IR";
  let description = [{
    Fuse a single-use zero-seeded GEMM followed by a same-shaped add into
    GEMM(A, B, acc). Run after conversion to Weft block IR, before layout
    inference, scheduling and fragment tiling. Both add operand orders and
    same-element vector/memref tile representations are supported.
    Floating-point reassociation requires explicit permission. Broadcasts,
    nonzero GEMM seeds, multiple users, writes/synchronization between the
    GEMM and add, and already scheduled or tiled operations are left intact.
  }];
  let constructor = "mlir::weft::createWeftOpFusePass()";
  let dependentDialects = ["mlir::weft::WeftDialect"];
  let options = [Option<"allowReassociation", "allow-reassociation", "bool", "false",
      "Allow changing GEMM/add floating-point accumulation order">];
}

#endif // WEFT_PASSES
