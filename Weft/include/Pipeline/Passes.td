#ifndef DEEPGENGRAPH_PIPELINE_PASSES
#define DEEPGENGRAPH_PIPELINE_PASSES

include "mlir/Pass/PassBase.td"

def SimplifyLoopControl : Pass<"weft-simplify-loop-control", "::mlir::func::FuncOp"> {
  let summary = "Specialize bounded static loops and fold their control/address expressions";
  let constructor = "mlir::pipeline::createSimplifyLoopControlPass()";
  let description = [{
    Fully unroll small affine/scf loops with proven constant signed bounds,
    then canonicalize guards, selectors and index calculations. By default
    only pipeline.scheduled or weft.simplify_loop loops are considered.
    This has no attention-specific dimensions or buffer names. Dynamic,
    unsigned, wrapping and over-budget loops are left rolled.
    Run after thread mapping and before physical packing/shared-storage reuse
    in the Weft pipeline, so layout inference still sees the rolled carriers.
  }];
  let options = [
    Option<"maxTripCount", "max-trip-count", "uint64_t", "8",
           "Maximum static trip count to fully unroll">,
    Option<"maxExpandedOps", "max-expanded-ops", "uint64_t", "2048",
           "Per-function budget for expanded operations">,
    Option<"onlyMarked", "only-marked", "bool", "true",
           "Only specialize explicitly marked or scheduled loops">
  ];
  let dependentDialects = [
    "::mlir::affine::AffineDialect", "::mlir::arith::ArithDialect",
    "::mlir::scf::SCFDialect", "::mlir::memref::MemRefDialect"
  ];
}

def PreparePipeline : Pass<"weft-prepare-pipeline", "::mlir::func::FuncOp"> {
  let summary = "Expose bounded marked inner loops before storage and scheduling";
  let constructor = "mlir::pipeline::createPreparePipelinePass()";
  let dependentDialects = [
    "::mlir::weft::WeftDialect", "::mlir::affine::AffineDialect",
    "::mlir::arith::ArithDialect", "::mlir::scf::SCFDialect"
  ];
}

def MultiVersionBuffer : Pass<"weft-multiversion-buffer", "::mlir::func::FuncOp"> {
  let summary = "Rotate shared buffer versions while retaining the original loop schedule";
  let constructor = "mlir::pipeline::createMultiVersionBufferPass()";
  let description = [{
    Process loops carrying weft.pipeline_hint = N or weft.buffer_slots = N.
    A unit pipeline hint means 2 stages;
    a stage count of 1 leaves automatic pipelining disabled.
    Respect the function weft.shm_max_budget byte limit on total shared storage
    after versioning; over-budget candidates retain their original loop.
    Establish owned buffer families, version accesses and reader release.
    AutoPipeline may subsequently consume these storage contracts.
    Only allocate/select buffer versions: copies and waits stay in their original
    iteration and order, with no prologue, future address or loop-carried tasks.
    Retain collective reader release; versioning alone does not remove barriers.
  }];
  let options = [
    Option<"slots", "slots", "int64_t", "0",
           "Buffer versions per transfer; 0 uses the loop annotation">,
    Option<"doubleBuffer", "double-buffer", "bool", "false",
           "Declare two-slot storage for straight-line matrix-copy streams">,
    Option<"crossIteration", "cross-iteration", "bool", "false",
           "Declare reusable opening-DMA storage across iterations">
  ];
  let dependentDialects = [
    "::mlir::weft::WeftDialect", "::mlir::affine::AffineDialect",
    "::mlir::arith::ArithDialect", "::mlir::scf::SCFDialect",
    "::mlir::memref::MemRefDialect"
  ];
}

def AutoPipeline : Pass<"weft-auto-pipeline", "::mlir::func::FuncOp"> {
  let summary = "Prefetch global tiles into rotating shared buffers on hinted loops";
  let description = [{
    Consume MultiVersionBuffer's storage contracts and schedule marked loops.
    Never allocate buffer versions or choose slots. A positive prefetch distance
    creates guarded prologue copies, a task FIFO, future issues and exit drains.
    Zero distance leaves storage IR unchanged. Missing/insufficient storage or
    unproven dependencies retain the serial storage result with a remark.
    double-buffer and cross-iteration consume independent storage declarations
    and record only issue/dependency relations for late physical validation.
    Run weft-prepare-pipeline explicitly before storage to expose marked loops.
  }];
  let constructor = "mlir::pipeline::createAutoPipelinePass()";
  let options = [
    Option<"prefetchDistance", "prefetch-distance", "int64_t", "-1",
           "Iterations to advance copies; -1 uses hint minus one, 0 preserves the input schedule">,
    Option<"doubleBuffer", "double-buffer", "bool", "false",
           "Schedule overlap for declared matrix-copy storage">,
    Option<"crossIteration", "cross-iteration", "bool", "false",
           "Plan next-iteration opening DMA at the final matrix stream">
  ];
  let dependentDialects = [
    "::mlir::weft::WeftDialect", "::mlir::affine::AffineDialect",
    "::mlir::arith::ArithDialect", "::mlir::scf::SCFDialect",
    "::mlir::memref::MemRefDialect"
  ];
}

def PipelineSchedule : Pass<"weft-pipeline-schedule", "::mlir::func::FuncOp"> {
  let summary = "把带 pipeline.stage/pipeline.order 标注的 weft 循环排成软件流水线";
  let description = [{
    参考 tilelang 的 T.Pipelined(stage = [...], order = [...]) 思路，按 FA3 的
    prologue / steady / epilogue 结构，对 func 中唯一一个被标注的 affine.for
    做软件流水变换：

      * pipeline.stage  : 语句所属流水级（0 最超前，数字越大越靠近当前迭代）
      * pipeline.order  : 稳态循环体内的发射顺序（数值小的先发射）

    两个属性都是 array<i64: ...>，每个顶层 op 一项（同一条语句的 op 重复
    同一个 (stage, order) 对）。

    变换后：跨流水级的 buffer 被拆成多槽、prologue 被显式展开、
    稳态循环用 scf.if 按 tile 奇偶选择槽位、最后一块被剥到 epilogue。
  }];

  let constructor = "mlir::pipeline::createPipelineSchedulePass()";

  let dependentDialects = [
    "::mlir::weft::WeftDialect",
    "::mlir::affine::AffineDialect",
    "::mlir::arith::ArithDialect",
    "::mlir::scf::SCFDialect",
    "::mlir::memref::MemRefDialect",
    "::mlir::func::FuncDialect"
  ];
}

#endif // DEEPGENGRAPH_PIPELINE_PASSES
