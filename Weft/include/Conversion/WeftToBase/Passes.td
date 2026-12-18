#ifndef WEFTTOBASE_CONVERSION_PASSES
#define WEFTTOBASE_CONVERSION_PASSES

include "mlir/Pass/PassBase.td"

def ConvertWeftToBase: Pass<"convert-weft-to-base", "::mlir::ModuleOp"> {
  let summary = "convert weft to base";
  let description = [{}];

  let constructor = "mlir::weft::createConvertWeftToBasePass()";

  let dependentDialects = [
    "mlir::weft::WeftDialect"
  ];
}

def ReorderWorkgroups: Pass<"weft-reorder-workgroups", "::mlir::func::FuncOp"> {
  let summary = "Bijective grouped workgroup order with optional query reversal and tail groups";
  let constructor = "mlir::weft::createReorderWorkgroupsPass()";
  let options = [Option<"groupSize", "group-size", "int64_t", "0", "Query tiles per head group; 0 disables">,
    Option<"reverse", "reverse", "bool", "false", "Reverse logical query order">,
    Option<"flattenBatch", "flatten-batch", "bool", "false", "Group all batch-heads for an x/y/z query/head/batch grid">,
    Option<"queryAxis", "query-axis", "std::string", "\"auto\"", "Override inferred query block axis (x/y/z, legacy default y)">,
    Option<"headAxis", "head-axis", "std::string", "\"auto\"", "Override inferred head block axis (x/y/z, legacy default x)">];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::gpu::GPUDialect"];
}

def NormalizeAttentionKLayout: Pass<"normalize-attention-k-layout", "::mlir::ModuleOp"> {
  let summary = "Use a contiguous BHSD K input for the Attn_p2 example";
  let description = [{
    Changes the external ABI from BHDS to BHSD, keeping a zero-copy transpose
    view for the internal QK tile. Run immediately after convert-weft-to-base.
    This is deliberately specific to four-argument Attn_p2 self-attention:
    Q is argument 0, O is argument 3, and K is the unique argument among 1/2
    whose trailing shape is reversed relative to Q. For S == D, key-arg must
    explicitly identify the BHDS argument. Callers must supply BHSD storage.
  }];
  let constructor = "mlir::weft::createNormalizeAttentionKLayoutPass()";
  let options = [Option<"keyArg", "key-arg", "int", "-1",
      "BHDS K argument index (1 or 2); -1 detects the example's reversed shape">];
  let dependentDialects = ["mlir::memref::MemRefDialect"];
}

def PlanWmmaLayoutConversions: Pass<"plan-wmma-layout-conversions", "::mlir::func::FuncOp"> {
  let summary = "Plan wave-local WMMA C layout conversions with XOR shuffles";
  let description = [{
    Request contiguous GEMM C fragments before layout inference, and classify
    convert_layout operations carrying weft.source_layout, weft.target_layout,
    weft.layout_role = "wmmaC", and weft.wmma_instruction. A proven square
    lane/register transpose receives a serializable weft.shuffle_plan.
    Thread tiling invokes this planner automatically at both boundaries.
  }];
  let constructor = "mlir::weft::createPlanWmmaLayoutConversionsPass()";
  let options = [Option<"contiguousOutputs", "contiguous-outputs", "bool", "true",
      "Request contiguous C fragments for supported GEMM instructions">];
  let dependentDialects = ["mlir::weft::WeftDialect"];
}

def ConvertWeftBaseToThreadLevelIR: Pass<"convert-weftbase-to-thread", "::mlir::func::FuncOp"> {
  let summary = "weft base 转换到thread级别的实现";
  let description = [{}];

  let constructor = "mlir::weft::createConvertWeftBaseToThreadLevelIRPass()";
  let options = [Option<"packSharedOperands", "pack-shared-operands", "bool", "true",
      "Plan source-order LDS rows and automatic DMA-preserving XOR swizzles">,
    Option<"sharedMemoryPlanning", "shared-memory-planning", "std::string", "\"auto\"",
      "analyze (dump the joint plan before tiling), or auto (publish and materialize the plan)">,
    Option<"sharedCopyConstraints", "shared-copy-constraints", "std::string", "\"\"",
      "Comma-separated source-argument:bytes[:xor-source:xor-target] constraints, applied before joint planning">,
    Option<"dmaExportWidths", "dma-export-widths", "std::string", "\"4,16\"",
      "DMA bytes per lane supported by the selected exporter; buffer asm supports 4,8,16">,
    Option<"matrixLoads", "matrix-loads", "bool", "true",
      "Prefer compatible warp matrix reads for shared GEMM B operands">,
    Option<"asyncDirectOnly", "async-direct-only", "bool", "false",
      "Use vectorized synchronous copies when packed halfword packets require LDS staging">,
    Option<"dmaPackMode", "dma-pack-mode", "std::string", "\"legacy\"",
      "legacy, useKPack (caller coarsens tiles), or noKPack (reduce copy waves); require maximum hardware DMA width">,
    Option<"swizzleQ", "swizzle-q", "std::string", "\"auto\"",
      "LDS XOR byte bits: auto, off, on (8:6), or source:target; preserves 16-byte packets">,
    Option<"swizzleQArg", "swizzle-q-arg", "int", "-1",
      "Function argument identifying Q; explicit ABI binding; -1 uses weft.shared_role argument annotation">,
    Option<"swizzleK", "swizzle-k", "std::string", "\"auto\"",
      "LDS XOR byte bits: auto, off, on (8:6), or source:target; preserves 16-byte packets">,
    Option<"swizzleKArg", "swizzle-k-arg", "int", "-1",
      "Function argument identifying K; explicit ABI binding; -1 uses weft.shared_role argument annotation">,
    Option<"swizzleV", "swizzle-v", "std::string", "\"off\"",
      "LDS XOR byte bits: auto, off, on (8:6), or source:target; preserves 16-byte packets">,
    Option<"swizzleVArg", "swizzle-v-arg", "int", "-1",
      "Function argument identifying V; explicit ABI binding; -1 uses weft.shared_role argument annotation">,
    Option<"uniformMasks", "uniform-masks", "bool", "true",
      "Skip elementwise upper-triangular masks for provably complete tiles">,
    Option<"fuseMaskAdd", "fuse-mask-add", "bool", "true",
      "Generate single-use masks with their adjacent addition inside each fragment">,
    Option<"causalMask", "causal-mask", "std::string", "\"auto\"",
      "auto (use proven coordinates and the kernel score contract), off, i32, or finite">,
    Option<"ignoreMaskSignedZeros", "ignore-mask-signed-zeros", "bool", "false",
      "Allow auto to select finite score fusion on kernels declaring weft.finite_scores">,
    Option<"wmmaShuffle", "wmma-shuffle", "bool", "true",
      "Legacy auto-mode switch for contiguous WMMA C and shuffle conversions">,
    Option<"wmmaLayout", "wmma-layout", "std::string", "\"auto\"",
      "GEMM A-input producer layout (attention P): shared (3.1), shuffle (3.2), b-permute (3.3; unsupported shapes use shuffle), inner-inst-b-permute (3.4; B columns permuted inside each instruction, unsupported shapes use shuffle), auto (legacy switch). Terminal C outputs retain shuffle.">];

  let dependentDialects = [
    "mlir::weft::WeftDialect"
  ];
}

def PackSharedMemory: Pass<"pack-shared-memory", "::mlir::func::FuncOp"> {
  let summary = "Pack owned shared buffers and coalesce proven contiguous accesses";
  let constructor = "mlir::weft::createPackSharedMemoryPass()";
  let dependentDialects = ["mlir::affine::AffineDialect", "mlir::arith::ArithDialect", "mlir::memref::MemRefDialect", "mlir::vector::VectorDialect"];
}

def ConvertWeftBaseToFragmentIR: Pass<"convert-weftbase-to-fragment", "::mlir::func::FuncOp"> {
  let summary = "Lower block tiles to typed fragments using the thread tiling layout options";
  let constructor = "mlir::weft::createConvertWeftBaseToFragmentIRPass()";
}
def ConvertFragmentToThreadIR: Pass<"convert-fragment-to-thread", "::mlir::func::FuncOp"> {
  let summary = "Lower typed fragments to register vectors and deferred tile accesses";
  let constructor = "mlir::weft::createConvertFragmentToThreadIRPass()";
}

def PromoteGlobalToSharedAsync: Pass<"weft-promote-gm-to-shm-async", "::mlir::func::FuncOp"> {
  let summary = "Represent global/shared copies with explicit buffer readiness";
  let constructor = "mlir::weft::createPromoteGlobalToSharedAsyncPass()";
}

def PromoteGemmMatrixLoads: Pass<"weft-promote-gemm-matrix-loads", "::mlir::func::FuncOp"> {
  let summary = "Select collective shared-to-register matrix reads for GEMM B";
  let constructor = "mlir::weft::createPromoteGemmMatrixLoadsPass()";
}

def LowerWeftAsyncToSync: Pass<"weft-lower-async-to-sync", "::mlir::func::FuncOp"> {
  let summary = "Select ordinary copies and block synchronization before thread tiling";
  let constructor = "mlir::weft::createLowerWeftAsyncToSyncPass()";
}

def SinkWaitBufferReady: Pass<"weft-sink-wait-buffer-ready", "::mlir::func::FuncOp"> {
  let summary = "Sink buffer readiness to the first dependent access or synchronization boundary";
  let description = [{
    Move same-block waits past independent work, tracking logical Weft views
    and physical memref aliases. Preserve source lifetime, destination accesses,
    explicit synchronization, DMA ordering and existing pipeline schedules.
    Thread tiling invokes this after layout planning and async/sync selection.
  }];
  let constructor = "mlir::weft::createSinkWaitBufferReadyPass()";
}

def FinalizeThreadTiling: Pass<"finalize-thread-tiling", "::mlir::func::FuncOp"> {
  let summary = "基于thread级别的实现 将其转为 mlir built-in IR 表达的形式。完全去除 to_threadtile 和 from_threadtile";
  let description = [{}];

  let constructor = "mlir::weft::createFinalizeThreadTilingPass()";

  let dependentDialects = [
    "mlir::weft::WeftDialect"
  ];
}



def WeftFragIRReorder: Pass<"weft-frag-ir-reorder", "::mlir::func::FuncOp"> {
  let summary = "Fuse fragment loops and pipeline read-only fragment loads";
  let constructor = "mlir::weft::createWeftFragIRReorderPass()";
  let dependentDialects = ["mlir::affine::AffineDialect", "mlir::arith::ArithDialect", "mlir::weft::WeftDialect"];
}

def RetainInvariantFragments: Pass<"weft-retain-invariant-fragments", "::mlir::func::FuncOp"> {
  let summary = "Retain immutable operand fragments across collective loops before shared storage planning";
  let constructor = "mlir::weft::createRetainInvariantFragmentsPass()";
  let options = [Option<"maxWords", "max-words", "unsigned", "8",
      "Maximum retained 32-bit payload words per thread; 0 disables (not a physical VGPR limit)">];
}

def LowerWeftFragments: Pass<"lower-weft-fragments", "::mlir::func::FuncOp"> {
  let summary = "Plan storage and unroll scheduled fragment loops";
  let constructor = "mlir::weft::createLowerWeftFragmentsPass()";
  let options = [Option<"doubleBuffer", "double-buffer", "bool", "false",
    "Jointly plan matrix-copy issue times, alternating slots and LDS storage">,
    Option<"crossIteration", "cross-iteration", "bool", "false",
    "Prime and overlap the next iteration's first DMA with the final matrix stage">,
    Option<"rescheduleAsyncCopies", "reschedule-async-copies", "bool", "true",
    "Move independent async issue and wait operations after physical packing">];
  let dependentDialects = ["mlir::affine::AffineDialect", "mlir::arith::ArithDialect", "mlir::memref::MemRefDialect", "mlir::vector::VectorDialect", "mlir::gpu::GPUDialect", "mlir::scf::SCFDialect", "mlir::weft::WeftDialect"];
}

#endif // WEFTTOBASE_CONVERSION_PASSES
