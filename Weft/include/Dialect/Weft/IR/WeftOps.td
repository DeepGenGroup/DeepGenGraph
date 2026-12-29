#ifndef WEFT_OPS
#define WEFT_OPS

include "Dialect/Weft/IR/WeftDialect.td"
include "Dialect/Weft/IR/WeftEnums.td"
include "Dialect/Weft/IR/WeftAttributes.td"
include "Dialect/Weft/IR/WeftTypes.td"
include "Dialect/Weft/IR/WeftInterfaces.td"

include "mlir/IR/OpBase.td"
// include "mlir/IR/AttrTypeBase.td"
// include "mlir/IR/EnumAttr.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/SymbolInterfaces.td" // SymbolUserOpInterface
include "mlir/Interfaces/CallInterfaces.td" // CallOpInterface
include "mlir/IR/OpAsmInterface.td" // OpAsmOpInterface
include "mlir/Interfaces/FunctionInterfaces.td" // FunctionOpInterface
include "mlir/Interfaces/SideEffectInterfaces.td" // Pure
include "mlir/Interfaces/ControlFlowInterfaces.td" // ReturnLike

include "mlir/Interfaces/InferTypeOpInterface.td" // SameOperandsAndResultRank


// Op Base
class Weft_Op<string mnemonic, list<Trait> traits = []> :
  Op<Weft_Dialect, mnemonic, !listconcat(traits, [Weft_ExecutionOpInterface])>;

def ImplicitWeftTerminator : SingleBlockImplicitTerminator<"EndOp">;

def Weft_ScheduleResource : Resource<"::mlir::weft::ScheduleResource">;

def Weft_SchedBarrierOp : Weft_Op<"sched_barrier", [
    MemoryEffects<[MemRead<Weft_ScheduleResource>,
                   MemWrite<Weft_ScheduleResource>]>]> {
  let summary = "Compiler scheduling boundary with an instruction allow mask";
  let description = [{
    Lowers to llvm.amdgcn.sched.barrier(mask). Set bits ALLOW instruction
    classes to cross the boundary during backend scheduling; zero allows none.
    This is not a thread barrier, memory fence, or asynchronous completion wait.

    Mask bits (combinable, valid range 0x0000..0x0fff):
      0x001 ALU (all non-memory, non-side-effecting instructions)
      0x002 VALU, 0x004 SALU, 0x008 MFMA/WMMA
      0x010 VMEM, 0x020 VMEM read, 0x040 VMEM write
      0x080 DS, 0x100 DS read, 0x200 DS write
      0x400 transcendental (e.g. exp2), 0x800 LDSDMA.
    Thus 0x006 allows VALU/SALU and 0x402 allows TRANS/VALU. SSA register
    references have no separate mask; reductions and layout conversions may
    lower to several instruction classes, depending on the implementation.

    Weft schedulers conservatively treat this as a boundary for every mask:
    high-level operations and inline assembly need not map to one instruction
    class. The mask is interpreted by the target backend after lowering.
    Planner-generated boundaries may carry the unit attribute
    weft.memory_mma_guard: a register-only scheduler may refine that plan if
    all other operations (including guards, memory, MMA and synchronization)
    keep their exact relative order and explicit boundaries remain respected.
    This permission applies only to Weft ops whose allow masks are subsets of
    VALU|SALU|TRANS (memory and MATRIX remain protected), before lowering. It
    does not relax the final backend mask or LLVM call representation.
    The private scheduling effect retains this op through CSE/DCE but does not
    by itself prevent motion of arbitrary pure computations. Scheduling passes
    must respect the boundary and preserve required LLVM anchor contracts.
  }];
  let arguments = (ins DefaultValuedAttr<I32Attr, "0">:$mask);
  let assemblyFormat = "attr-dict";
  let hasVerifier = 1;
}

// Fresh logical values; see WeftTraits.h for the storage/aliasing contract.
def Weft_ComputedTile : NativeOpTrait<"ComputedTile"> {
  let cppNamespace = "::mlir::weft";
}

// KernelOp
def Weft_KernelOp : Weft_Op<"kernel", [
  ImplicitWeftTerminator, CallableOpInterface, SymbolName, SymbolVisibility, FunctionOpInterface,
  IsolatedFromAbove
]> {
    let summary = "Kernel operation";
  let description = [{
    A simple kernel operation that represents a compute kernel.
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    TypeAttrOf<FunctionType>:$function_type,
    OptionalAttr<StrAttr>:$sym_visibility,
    OptionalAttr<DictArrayAttr>:$arg_attrs,
    OptionalAttr<DictArrayAttr>:$res_attrs
  );

  let regions = (region SizedRegion<1>:$region);

  let builders = [
    OpBuilder<(ins "StringRef":$name, "FunctionType":$type)>
  ];

  let extraClassDeclaration = [{
    ::mlir::Region *getCallableRegion() { return &getRegion(); }

    ::mlir::ArrayAttr getCallableArgAttrs() {
      return getArgAttrs().value_or(nullptr);
    }

    ::mlir::ArrayAttr getCallableResAttrs() {
      return getResAttrs().value_or(nullptr);
    }

    ArrayRef<Type> getArgumentTypes() { return getFunctionType().getInputs(); }

    ArrayRef<Type> getResultTypes() { return getFunctionType().getResults(); }

    bool isDeclaration() { return false; }

    unsigned getNumArguments() {
      return getBody(0)->getNumArguments();
    }

    BlockArgument getArgument(unsigned idx) {
      return getBody(0)->getArgument(idx);
    }

    Block* addEntryBlock() {
      auto& region = getRegion();
      if (!region.empty()) {
        llvm_unreachable("entry block already exists");
      }
      auto* entry = new Block;
      region.push_back(entry);
      // block add args
      mlir::Type funcType = getFunctionType();
      if (auto funcTy = mlir::dyn_cast<FunctionType>(funcType)) {
        for (auto type : funcTy.getInputs()) {
          entry->addArgument(type, getLoc());
        }
      }
      mlir::OpBuilder builder(entry, entry->begin());
      builder.create<EndOp>(getLoc());
      return entry;
    }
  }];

  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;
}

// parallelOp
def Weft_ParallelOp : Weft_Op<"parallel", [
  HasParent<"KernelOp">,
  ImplicitWeftTerminator, AffineScope,
  DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmBlockArgumentNames"]>
]> {
  let summary = "parallel opeartion";
  let description = [{
    parallel
  }];

  let arguments = (ins
    I64Attr:$threads,
    DenseI64ArrayAttr:$ranges
  );

  let regions = (region SizedRegion<1>:$region);

  let builders = [
    OpBuilder<(ins "ArrayRef<int64_t>":$ranges, "int64_t":$thread_num)>
  ];

  let extraClassDeclaration = [{
    std::vector<int64_t> getGrid() {
      std::vector<int64_t> ranges;
      for (auto range : getRangesAttr().asArrayRef()) {
        ranges.push_back(range);
      }
      return ranges;
    }

    unsigned getGridDims() {
      return getRangesAttr().size();
    }

    int64_t getThreadNum() {
      return getThreads();
    }

    MutableArrayRef<BlockArgument> getIVs() {
      return getBody()->getArguments();
    }

    Block* addEntryBlock() {
      auto& region = getRegion();
      if (!region.empty()) {
        llvm_unreachable("entry block already exists");
      }
      auto* entry = new Block;
      region.push_back(entry);
      for (unsigned i=0; i<getGridDims(); i++) {
        entry->addArgument(IndexType::get(getContext()), getLoc());
      }
      mlir::OpBuilder builder(entry, entry->begin());
      builder.create<EndOp>(getLoc());
      return entry;
    }

    ::mlir::LogicalResult inferLayout(::mlir::OpBuilder &builder,
                                      llvm::DenseMap<::mlir::Value, ::mlir::Attribute> &layoutMap);
  }];

  let hasVerifier = 0;
  let hasCustomAssemblyFormat = 1;
}

// blockOp
def Weft_BlockOp : Weft_Op<"block", [RecursiveMemoryEffects, ImplicitWeftTerminator, AffineScope]> {
  let summary = "block opeartion";
  let description = [{
    block
  }];

  let arguments = (ins
    DenseI64ArrayAttr:$ranges
  );

  let regions = (region SizedRegion<1>:$region);

  let skipDefaultBuilders = 1;
  let builders = [
    OpBuilder<(ins "ArrayRef<int64_t>":$ranges,
               CArg<"function_ref<void(ValueRange)>", "nullptr">:$bodyBuilder)>
  ];

  let extraClassDeclaration = [{
    using BodyBuilderFn = function_ref<void(ValueRange)>;

    std::vector<int64_t> getBlockRanges() {
      std::vector<int64_t> ranges;
      for (auto range : getRangesAttr().asArrayRef()) {
        ranges.push_back(range);
      }
      return ranges;
    }

    int64_t getIterationNum() {
      int64_t iter_num = 1;
      for (int64_t range : getBlockRanges()) {
        iter_num *= range;
      }
      return iter_num;
    }

    int64_t getBlockDim() {
      return getRangesAttr().size();
    }

    MutableArrayRef<BlockArgument> getIVs() {
      return getBody()->getArguments();
    }
  }];

  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;
}

// forOp
def Weft_ForOp : Weft_Op<"for", [RecursiveMemoryEffects, ImplicitWeftTerminator]> {
  let summary = "for opeartion";
  let description = [{
    for
  }];

  let arguments = (ins I64Attr:$lower, I64Attr:$upper, I64Attr:$step);

  let regions = (region SizedRegion<1>:$region);

  let builders = [OpBuilder<(ins "int64_t":$lowerBound,
                  "int64_t":$upperBound,
              CArg<"int64_t", "1">:$step,
              CArg<"function_ref<void(Value)>", "nullptr">:$bodyBuilder)>];

  let extraClassDeclaration = [{
    using BodyBuilderFn = function_ref<void(Value)>;

    BlockArgument getInductionVar() { return getBody()->getArgument(0); }
    Block::BlockArgListType getRegionIterArgs() {
      return getBody()->getArguments().drop_front();
    }

    // /// Returns information about the lower bound as a single object.
    // int64_t getLowerBound() { return getProperties().lower; }

    // /// Returns information about the upper bound as a single object.
    // int64_t getUpperBound() { return getProperties().upper; }

    // /// Returns loop step.
    // int64_t getStep() { return getProperties().step; }
  }];

  let hasVerifier = 0;
  let hasCustomAssemblyFormat = 1;
}

// EndOp
def Weft_EndOp : Weft_Op<"end", [Terminator, ReturnLike]> {
  let summary = "Invisible kernel termination operation";
  let description = [{
    An invisible terminator operation for weft kernels that dose not appear in printed IR.
  }];

  let arguments = (ins);

  let builders = [
    OpBuilder<(ins), [{ build($_builder, $_state, {}); }]>
  ];

  let hasVerifier = 0;
  let assemblyFormat = "attr-dict";
}

// gemmOp
def Weft_GemmOp: Weft_Op<"gemm", [Weft_ComputedTile, MemoryEffects<[MemWrite]>, MemoryEffects<[MemRead]>]> {
  let summary = "Matrix multiply-accumulate: C = A @ B + acc";
  let description = [{
    Computes C = op(A) @ op(B) + acc, with transA/transB selecting transpose.
    The accumulator seeds the matrix reduction directly and is not mutated.
    Its type must match C exactly. Use weft.zero for a standalone product.
  }];
  let arguments = (ins
    Weft_ScalarOrMemRefOrVector:$A,  // shm
    Weft_ScalarOrMemRefOrVector:$B,
    Weft_ScalarOrMemRefOrVector:$acc,

    BoolAttr:$transA,
    BoolAttr:$transB
  );

  let results = (outs
    Weft_ScalarOrMemRefOrVector:$C
  );

  let extraClassDeclaration = [{
    Value getMatrixA() { return getA(); }
    Value getMatrixB() { return getB(); }
    Value getMatrixC() { return getC(); }
    ValueRange getAllMatrix() {
      return ValueRange(getOperation()->getOperands());
    }
    ::mlir::LogicalResult inferLayout(::mlir::OpBuilder &builder,
                                      llvm::DenseMap<::mlir::Value, ::mlir::Attribute> &layoutMap);
  }];

  let hasVerifier = 1;
  let assemblyFormat = " `(` $A `,` $B `,` $acc `)` attr-dict `:` type($A) `,` type($B) `,` type($acc) `->` type($C)";
}

// ifOp
def Weft_IfOp : Weft_Op<"if", [RecursiveMemoryEffects, ImplicitWeftTerminator]> {
  let summary = "if branch operation";
  let description = [{
    if-else branch operation with IntegerSet condition.
  }];

  let arguments = (ins IntegerSetAttr:$condition, Variadic<Index>:$operands);
  let regions = (region SizedRegion<1>:$thenRegion, AnyRegion:$elseRegion);

  let extraClassDeclaration = [{
    bool hasElse() { return !getElseRegion().empty(); }
  }];

  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;
}

// WarpGroupOp
def Weft_WarpGroupOp : Weft_Op<"warp_group", [RecursiveMemoryEffects, ImplicitWeftTerminator]> {
  let summary = "warpgroup operation";
  let description = [{
    warp group operation.
  }];

  let arguments = (ins I64Attr:$warpGroupNum);
  let regions = (region SizedRegion<1>:$region);

  let builders = [
    OpBuilder<(ins "uint64_t":$warpGroupNum)>
  ];

  let extraClassDeclaration = [{

  }];

  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;
}

// gemmwaitOp
def Weft_GemmWaitOp : Weft_Op<"gemm_wait", [MemoryEffects<[MemRead]>]> {
  let summary = "wait for gemm write completion";
  let description = [{
    Wait until the specified memref buffer is written back after gemm commit.
  }];

  let arguments = (ins Arg<AnyMemRef, "", [MemRead]>:$buffer);

  let extraClassDeclaration = [{
    Value getWaitBuffer() { return getBuffer(); }
  }];

  let assemblyFormat = "$buffer attr-dict `:` type($buffer)";
}

// bufferViewOp
def Weft_BufferViewOp : Weft_Op<"buffer_view", [Pure]> {
  let summary = "describe a logical buffer slice with an affine origin";
  let description = [{
    Describe a logical slice without reading memory or constructing a physical
    memref descriptor. The affine map computes the origin in the source buffer;
    slice coordinates are added to its trailing dimensions. Leading dimensions
    select a single element. Nested views compose these index mappings.
    The result keeps the source element type and memory space, with ranges as
    its logical shape. Lowering folds the mapping into accesses to the original
    buffer, whose layout determines the physical strides.
  }];

  let arguments = (ins
    AnyMemRef:$source,
    Variadic<Index>:$indices,
    AffineMapAttr:$indexMap,
    DenseI64ArrayAttr:$ranges
  );

  let results = (outs
    Res<AnyMemRef>:$view
  );

  let builders = [
    OpBuilder<(ins "Value":$source, "ValueRange":$indices, "AffineMap":$indexMap, "ArrayRef<int64_t>":$ranges)>,
    OpBuilder<(ins "Value":$source, "ValueRange":$indices, "AffineMapAttr":$indexMap, "DenseI64ArrayAttr":$ranges)>
  ];

  let extraClassDeclaration = [{
    MemRefType getSourceType() { return cast<MemRefType>(getSource().getType()); }
    MemRefType getViewType() { return cast<MemRefType>(getView().getType()); }
  }];

  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;
}
// alloc buffer
def Weft_AllocBufferOp: Weft_Op<"alloc_buffer", [MemoryEffects<[MemAlloc]>]> {
  let summary = "allocate buffer operation";
  let description = [{
    Allocates a buffer with the specified shape, element type and optional attributes.
  }];

  let arguments = (ins
    DenseI64ArrayAttr:$shape,
    TypeAttr:$elementType,
    DefaultValuedAttr<I64Attr, "0">:$alignment,
    DefaultValuedAttr<I64Attr, "0">:$memorySpace
  );

  let results = (outs
    Res<AnyMemRef>:$result
  );

  let builders = [
    OpBuilder<(ins "ArrayRef<int64_t>":$shape, "Type":$elementType)>,
    OpBuilder<(ins "ArrayRef<int64_t>":$shape, "Type":$elementType, "int64_t":$alignment)>,
    OpBuilder<(ins "ArrayRef<int64_t>":$shape, "Type":$elementType, "int64_t":$alignment, "int64_t":$memorySpace)>
  ];

  let extraClassDeclaration = [{
    MemRefType getMemRefType() {
      return cast<MemRefType>(getResult().getType());
    }

    // 根据 memorySpace 获取 scope
    StringRef getScope() {
      switch (getMemorySpace()) {
        case 0: return "local";
        case 1: return "global";
        case 3: return "shared";
        case 5: return "local";
        default: return "unknown";
      }
    }
  }];

  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;
}

def Weft_MemMaskOp : Weft_Op<"mem_mask", [Pure]> {
  let summary = "Build a rectangular memory-validity mask without accessing memory";
  let description = [{
    mask[i,j] = (0 <= row_origin+i < row_limit &&
                 0 <= col_origin+j < col_limit).
    The result is a static rank-two tensor of i1. Origins and limits can be
    runtime index values; limits describe valid data, not allocation capacity.
    A masked copy reads only true lanes, returning other for false lanes, or
    writes only true lanes. The mask has no memory effects. Lowering evaluates
    it at each thread's logical coordinates without allocating a boolean tile.
  }];
  let arguments = (ins Index:$row_origin, Index:$col_origin,
                       Index:$row_limit, Index:$col_limit);
  let results = (outs RankedTensorOf<[I1]>:$result);
  let assemblyFormat = "`(` $row_origin `,` $col_origin `,` $row_limit `,` $col_limit `)` attr-dict `:` type($result)";
  let hasVerifier = 1;
}

// Internal lowering boundary: retain a copy's mask and root-relative tile
// origin until all fragment accesses and buffer views have been resolved.
def Weft_MaskedIOScopeOp : Weft_Op<"masked_io", [
    RecursiveMemoryEffects, SingleBlockImplicitTerminator<"EndOp">]> {
  let arguments = (ins AnyMemRef:$buffer, RankedTensorOf<[I1]>:$mask,
                       Index:$row_base, Index:$col_base, Optional<AnyType>:$other);
  let regions = (region AnyRegion:$body);
  let assemblyFormat = "`(` $buffer `,` $mask `,` $row_base `,` $col_base (`other` $other^)? `)` attr-dict `:` functional-type(operands, results) $body";
}

// copy
def Weft_CopyOp : Weft_Op<"copy", [
    AttrSizedOperandSegments,
    MemoryEffects<[MemRead, MemWrite]>,
    DeclareOpInterfaceMethods<OpAsmOpInterface>
]> {
  let summary = "copy data with affine-based destination offset";
  let description = [{
    The `copy` operation performs a memory copy from a source memref to a destination memref.
    The destination address is calculated using an affine map applied to the provided
    map_operands.

    Optional `mask %m : tensor<MxNxi1>` applies to this copy only. A global
    read also requires `other %value`; false lanes fill the shared tile with
    this scalar. A global write skips false lanes and has no other operand.
    The mask shape matches the logical 2D copy tile. Currently masked copies
    support global-to-shared reads and shared/register-to-global writes and
    require a direct weft.mem_mask producer. Allocation bounds are checked
    in addition to data-validity bounds, before issuing any memory access.

    For a memref destination, an optional result aliases the complete destination
    buffer, including when only a slice is copied. It is not a snapshot of the
    source registers. Physical shared-memory stores may use the source tile's
    distribution; subsequent readers choose their own distribution.

    Example:
      weft.copy %src to %dst at (%i, %j) [affine_map<(d0, d1) -> (0, 0, d0, d1)>]
        : memref<64x32xf32>, memref<1x32x1024x128xf32>
  }];

  let arguments = (ins
    Arg<Weft_MemRefOrVector>:$src,
    Arg<Weft_MemRefOrVector>:$dst,
    Variadic<Index>:$map_operands,
    AffineMapAttr:$offset_map,
    Optional<RankedTensorOf<[I1]>>:$mask,
    Optional<AnyType>:$other
  );

  let results = (outs
    Variadic<Weft_MemRefOrVector>:$result
  );

  let builders = [
    // 构造器 1: 默认构造器，自动生成全零偏移映射
    OpBuilder<(ins "Value":$src, "Value":$dst), [{
      auto dstType = cast<ShapedType>(dst.getType());
      auto offsetMap = AffineMap::getConstantMap(dstType.getRank(), $_builder.getContext());
      $_state.addOperands({src, dst});
      $_state.addAttribute("operandSegmentSizes", $_builder.getDenseI32ArrayAttr({1, 1, 0, 0, 0}));
      $_state.addAttribute("offset_map", AffineMapAttr::get(offsetMap));
    }]>,
    // 构造器 2: 旧代码路径默认不产生 SSA result
    OpBuilder<(ins "Value":$src, "Value":$dst, "ValueRange":$map_operands, "AffineMap":$offset_map), [{
      $_state.addOperands({src, dst});
      $_state.addOperands(map_operands);
      $_state.addAttribute("operandSegmentSizes", $_builder.getDenseI32ArrayAttr({1, 1, static_cast<int32_t>(map_operands.size()), 0, 0}));
      $_state.addAttribute("offset_map", AffineMapAttr::get(offset_map));
    }]>
  ];

  let hasCustomAssemblyFormat = 1;

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    Value getSrcMemRef() { return getOperand(0); }
    Value getDstMemRef() { return getOperand(1); }
    bool hasValueResult() { return getNumResults() != 0; }
    Value getValueResult() { return getOperation()->getResult(0); }
  }];
}

// copy
def Weft_AsyncCopyGmToShmOp : Weft_Op<"async_copy_gm_to_shm", [
    MemoryEffects<[MemRead, MemWrite]>
]> {
  let summary = "Issue a block-cooperative global-to-shared tile copy";
  let description = [{
    Copies equal-shaped, equal-element-type memref tiles from global (1) to
    shared (3) memory. Views express source and destination slices. All threads
    of the block execute this op with the same descriptors. Issuing the copy
    does NOT make the destination ready. A wait_buffer_ready on the returned task
    must precede consumers, reuse, or release of either buffer. The source must
    remain unchanged until completion. There is no implicit type conversion.

    This is a semantic operation: lowering may use asynchronous DMA or a
    synchronous copy when disabled by the user or unsupported by the layout.
    A 4-byte-aligned source and destination permit the gfx936 dword DMA path;
    alignment describes both tile origins. With weft.guard_source_alignment
    the GM guarantee is conditional on a runtime tile-address check, with
    ordinary loads and stores on the misaligned path.
    Full-width plans carry weft.dma_bytes selected from HWSpecification and
    optionally weft.copy_threads (whole waves). All block threads still
    execute completion and publication. Unsupported explicit widths fail
    instead of silently selecting a synchronous or narrower copy.

    After physical packing, the destination may be a flat tile of equal element
    count. In that form, weft.source_map is an affine map from one physical
    destination element index to logical source coordinates. The verifier
    requires a bounded bijection; synchronous fallback uses the same map.
    Target lowering may stage a copy when source and destination packet orders
    differ, preserving the named destination's physical layout and readiness.
  }];
  let arguments = (ins AnyMemRef:$src, AnyMemRef:$dst,
      DefaultValuedAttr<I64Attr, "4">:$alignment);
  let results = (outs Weft_AsyncTaskType:$token);
  let builders = [OpBuilder<(ins "Value":$src, "Value":$dst,
      CArg<"int64_t", "4">:$alignment), [{
    build($_builder, $_state, weftAsyncTaskType::get($_builder.getContext()),
          src, dst, alignment);
  }]>];
  let assemblyFormat = "$src `to` $dst attr-dict `:` type($src) `,` type($dst) `->` type($token)";
  let hasVerifier = 1;
}

def Weft_WaitBufferReadyOp : Weft_Op<"wait_buffer_ready", [
    MemoryEffects<[MemRead, MemWrite]>
]> {
  let summary = "Make a shared tile ready for block-wide consumption";
  let description = [{
    All threads in the block participate with the same task token.
    On return, that task's writes are complete and visible to the
    block. Backends may wait for additional buffers. Async gfx936 lowering uses
    wait.asyncmark 0 followed by a block barrier. Synchronous lowering only
    needs a block barrier, which subsequent dependency analysis may remove.
    This does not prove that consumers have finished: buffer reuse after reads
    may still need sync_threads_in_block. Software pipelines carry the task
    token in SSA alongside the corresponding iteration/rotated buffer slot.
  }];
  let arguments = (ins Weft_AsyncTaskType:$token);
  let assemblyFormat = "$token attr-dict `:` type($token)";
}

def Weft_AsyncTaskCompletedOp : Weft_Op<"async_task_completed", [Pure]> {
  let summary = "An already-complete task for an inactive pipeline slot";
  let results = (outs Weft_AsyncTaskType:$token);
  let assemblyFormat = "attr-dict `:` type($token)";
}

def Weft_ReadMatrixFromShmOp : Weft_Op<"read_matrix_from_shm", [
    Weft_ComputedTile
]> {
  let summary = "Collective HCU matrix read from shared memory into registers";
  let description = [{
    Wraps the fixed-shape HCUDsReadMatrixIntrinsic instructions listed in
    IntrinsicsHCU.log. (m, n, element_bit_width, transpose, alt) selects an
    exact instruction; alt=1 denotes the _alt suffix, not _alt1. The dimensions
    and element bit width describe the instruction, not the per-lane result.

    src[indices] supplies the calling lane's LDS pointer using the memref's
    actual offset and strides. offset is the intrinsic's i32 immediate byte
    offset. The source must be byte-addressable shared storage (space 3);
    packed b4 data may use an i8 backing memref. The returned fixed 1-D vector
    is explicitly typed, matching the intrinsic's overloaded anyvector ABI.
    No implicit cast, scalar-load expansion or lane permutation is performed.
    The source storage type need not match the instruction or result type.

    This is a convergent collective read, not speculatable. Callers must supply
    the instruction's required active lanes, address layout and ready LDS data.
    It neither waits for pending DMA nor inserts a block barrier. The intrinsic
    list alone does not specify lane ownership or a bank-conflict-free layout.

    The block form returns a register-space memref with the source's logical
    shape and element type, and has no indices. This is an immutable distributed
    tile (not an allocation or an alias of src). Each complete instruction tile
    is read collectively; thread tiling derives lane addresses from the selected
    HWSpecification entry and produces register fragments in the consumer's
    proven WMMA B layout. The block form has offset=0. Layout inference preserves
    the logical distribution between src and result; inShmLayout describes the
    instruction's lane pointers, not a second logical value layout.

    Supported variants:
      m32x64_b4; m32x32_b8; m32x16_b16; m32x16_b16_alt;
      m32x8_b32; m32x32_b8_alt2; m64x16_b8_alt4; m16x16_b32;
      mt16x16_b32; mt16x32_b16_alt2.
    The separate matrix_format/trans_format/padbyte intrinsics have different
    control operands and are not represented by this fixed-shape operation.

    Example:
      %r = weft.read_matrix_from_shm %sm[%i] {
        m = 32 : i64, n = 16 : i64, element_bit_width = 16 : i64
      } : memref<4096xi8, 3> -> vector<4xi32>
  }];
  let arguments = (ins Arg<AnyMemRef, "shared storage read by the wave", [MemRead]>:$src,
      Variadic<Index>:$indices,
      I64Attr:$m, I64Attr:$n, I64Attr:$element_bit_width,
      DefaultValuedAttr<BoolAttr, "false">:$transpose,
      DefaultValuedAttr<I64Attr, "0">:$alt,
      DefaultValuedAttr<I32Attr, "0">:$offset);
  let results = (outs Weft_MemRefOrVector:$result);
  let assemblyFormat = [{
    $src `[` $indices `]` attr-dict `:` type($src) `->` type($result)
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    // Base LLVM intrinsic name, without overloaded result/pointer suffixes.
    // Empty for an unsupported combination (also rejected by verify()).
    ::llvm::StringRef getIntrinsicName();
    bool isBlockForm() { return ::mlir::isa<::mlir::MemRefType>(getResult().getType()); }
  }];
}

def Weft_CopyToRegOp : Weft_Op<"copy_to_reg", [
    MemoryEffects<[MemRead, MemWrite]>,
    DeclareOpInterfaceMethods<OpAsmOpInterface>
]> {
  let summary = "copy data with affine-based destination offset";
  let description = [{
    The `copy` operation performs a memory copy from a source memref to a destination memref.
    The destination address is calculated using an affine map applied to the provided
    map_operands.

    Example:
      weft.copy %src to %dst at (%i, %j) [affine_map<(d0, d1) -> (0, 0, d0, d1)>]
        : memref<64x32xf32>, memref<1x32x1024x128xf32>
  }];

  let arguments = (ins
    Arg<AnyMemRef>:$src,
    Variadic<Index>:$map_operands,
    AffineMapAttr:$offset_map
  );

  let results = (outs
    AnyVectorOfNonZeroRank:$result
  );

  let builders = [
    // 构造器: 传入返回类型 (vector) 与输入 memref
    OpBuilder<(ins "Type":$resultType, "Value":$src), [{
      auto srcType = cast<MemRefType>(src.getType());
      auto offsetMap = AffineMap::getConstantMap(srcType.getRank(), $_builder.getContext());
      build($_builder, $_state, resultType, src, ValueRange{}, offsetMap);
    }]>
  ];


  let assemblyFormat = [{
    $src (`at` `(` $map_operands^ `)`)? `[` $offset_map `]` attr-dict
    `:` type($src) `->` type($result)
  }];

  // let hasVerifier = 1;

  let extraClassDeclaration = [{
    Value getSrcMemRef() { return getOperand(0); }
  }];
}



// 2. 定义通用的二元算子基类模板
class Weft_ArithmeticOp<string mnemonic, list<Trait> traits = []> :
    Weft_Op<mnemonic, !listconcat(traits, [Weft_ComputedTile,
      DeclareOpInterfaceMethods<MemoryEffectsOpInterface>])> {

  let summary = "Element-wise " # mnemonic # " operation on memrefs or scalars";
  let description = "Performs element-wise " # mnemonic # " operation on memrefs or scalar values (f16/f32).";

  let arguments = (ins
    Weft_ScalarOrMemRefOrVector:$lhs,
    Weft_ScalarOrMemRefOrVector:$rhs
  );

  let results = (outs
    Weft_MemRefOrVector:$result
  );

  let extraClassDeclaration = [{
    ::mlir::Type getLhsType() { return getLhs().getType(); }
    ::mlir::Type getRhsType() { return getRhs().getType(); }
    ::mlir::Type getResultType() { return getResult().getType(); }

    bool isLhsScalar() { return ::llvm::isa<::mlir::FloatType>(getLhsType()); }
    bool isRhsScalar() { return ::llvm::isa<::mlir::FloatType>(getRhsType()); }
  }];

  // let hasVerifier = 1;
  let assemblyFormat = "$lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)";
}

class Weft_UnaryArithmeticOp<string mnemonic, list<Trait> traits = []> :
    Weft_Op<mnemonic, !listconcat(traits, [Weft_ComputedTile,
      DeclareOpInterfaceMethods<MemoryEffectsOpInterface>])> {

  let summary = "Element-wise " # mnemonic # " operation on memrefs or scalars";
  let description = "Performs element-wise " # mnemonic # " operation on memrefs or scalar values (f16/f32).";

  let arguments = (ins
    Weft_ScalarOrMemRefOrVector:$operand
  );

  let results = (outs
    Weft_MemRefOrVector:$result
  );

  let extraClassDeclaration = [{
    ::mlir::Type getOperandType() { return getOperand().getType(); }
    ::mlir::Type getResultType() { return getResult().getType(); }

    bool isOperandScalar() { return ::llvm::isa<::mlir::FloatType>(getOperandType()); }
  }];

  // let hasVerifier = 1;
  let assemblyFormat = "$operand attr-dict `:` type($operand) `->` type($result)";
}

// 3. 实例化具体的算子
def Weft_AddOp : Weft_ArithmeticOp<"add", [Commutative]>; // 加法支持交换律 Trait
def Weft_SubOp : Weft_ArithmeticOp<"sub">;
// Floating-point maxNum, also used to combine reduce(max) with its init.
// The unit attribute weft.nan_propagate selects arith.maximumf instead,
// preserving the IEEE NaN/signed-zero contract of WeftGraph.
def Weft_MaxOp : Weft_ArithmeticOp<"max", [Commutative]>;
def Weft_MulOp : Weft_ArithmeticOp<"mul", [Commutative]>; // 乘法支持交换律 Trait
def Weft_DivOp : Weft_ArithmeticOp<"div">;
def Weft_Log2Op : Weft_UnaryArithmeticOp<"log2">;
def Weft_RsqrtOp : Weft_UnaryArithmeticOp<"rsqrt">;
def Weft_Exp2Op : Weft_UnaryArithmeticOp<"exp2">;

// Lazy-softmax shift for a row with peak lhs and accumulated mass rhs.
// Before its first visible key, use the peak (or zero for an all-masked tile).
// Once populated, only positive shifts may rescale the accumulated state.
// With unit attribute weft.empty_row_peak, rhs is instead a running max of
// previous tile peaks, initialized to -inf; -inf denotes an empty row. This
// auxiliary recurrence lets normalization sums remain lane-local in a loop.
def Weft_SoftmaxRebaseDeltaOp : Weft_ArithmeticOp<"softmax_rebase_delta">;

// Element-wise data type conversion.
def Weft_CastOp : Weft_Op<"cast", [
    Weft_ComputedTile, DeclareOpInterfaceMethods<MemoryEffectsOpInterface>, SameOperandsAndResultShape
]> {
  let summary = "Convert the data type of a scalar, memref or vector";
  let description = [{
    Converts each input element to the element type of the result, preserving
    the shape. Scalar inputs produce scalar results. This is a numeric
    conversion, not a reinterpretation of the input bits.
  }];

  let arguments = (ins
    AnyTypeOf<[AnyMemRef, AnyVectorOfNonZeroRank, AnyFloat, AnyInteger, Index]>:$operand
  );
  let results = (outs
    AnyTypeOf<[AnyMemRef, AnyVectorOfNonZeroRank, AnyFloat, AnyInteger, Index]>:$result
  );

  let assemblyFormat = "$operand attr-dict `:` type($operand) `->` type($result)";
}


// Register conversion with an explicit rounding contract. Keep a typed half
// vector at the MMA boundary; the target lowering chooses the packed registers.
def Weft_ConvertPackOp : Weft_Op<"convert_pack", [Pure]> {
  let summary = "Convert four f32 register elements to packed f16 with RTZ rounding";
  let description = [{
    Numerically converts vector<4xf32> to vector<4xf16>, rounding toward zero.
    Lane order is preserved: lanes 0/1 and 2/3 form the two packed words, with
    the earlier lane in the low half of each word. Unlike a bitcast, this changes
    the floating-point representation. Only rounding = "rtz" is supported.

    This target-specific ThreadIR operation lowers on ROCm to two
    v_cvt_pkrtz_f16_f32 instructions. Lowering materializes the input and output
    register boundaries to preserve the established softmax/PV schedule.
    Inserting this operation instead of arith.truncf requires explicit consent
    to the rounding change. Other targets must reject it rather than silently
    fall back to a conversion with different rounding.
  }];
  let arguments = (ins AnyVectorOfNonZeroRank:$input, StrAttr:$rounding);
  let results = (outs AnyVectorOfNonZeroRank:$result);
  let assemblyFormat = "$input attr-dict `:` type($input) `->` type($result)";
  let hasVerifier = 1;
}

// convert layout op
def Weft_ConvertLayoutOp: Weft_Op<"convert_layout", [MemoryEffects<[MemWrite, MemRead]>]> {
  let summary = "layout conversion";
  let description = [{
    layout convert
  }];

  let arguments = (ins
    Arg<Weft_MemRefOrVector, "", [MemWrite, MemRead]>:$memref,
    AnyAttr:$value
  );

  let results = (outs
    Variadic<Weft_MemRefOrVector>:$result
  );

  let extraClassDeclaration = [{
    ShapedType getMemType() { return cast<ShapedType>(getMemref().getType()); }
  }];

  let assemblyFormat = [{
    $memref  attr-dict `:` type($memref) `->` type($result)
  }];
}

//
def Weft_FillOp: Weft_Op<"fill", [MemoryEffects<[MemWrite]>]> {
  let summary = "fill";
  let description = [{
    fill
  }];

  let arguments = (ins
    Arg<AnyMemRef, "", [MemWrite]>:$memref,
    AnyAttr:$value
  );

  let results = (outs
    Variadic<Weft_MemRefOrVector>:$result
  );

  let extraClassDeclaration = [{
    MemRefType getMemType() { return cast<MemRefType>(getMemref().getType()); }
    bool hasValueResult() { return getNumResults() != 0; }
    Value getValueResult() { return getOperation()->getResult(0); }
  }];

  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;
}

//
def Weft_ZeroOp: Weft_Op<"zero", [Weft_ComputedTile, Pure]> {
  let summary = "zero";
  let description = [{
    zero
  }];

  let arguments = (ins
  );
  let results = (outs
    AnyMemRef:$result
  );
  // let hasCustomAssemblyFormat = 1;
  let assemblyFormat = " attr-dict `:`  type($result)";
}


def MaskYieldOp: Weft_Op<"mask_yield", [Pure, ReturnLike, Terminator, HasParent<"weft::MaskOp, weft::MaskFragOp">]> {
  let summary = "";
  let description = [{}];
  let arguments = (ins Variadic<AnyType> :$srcs);

  let builders = [OpBuilder<(ins), [{
    build($_builder, $_state, ValueRange{});
  }]>];

  let assemblyFormat = "attr-dict $srcs `:` type($srcs)";
}

def MaskOp: Weft_Op<"mask", [Weft_ComputedTile, Pure, SingleBlockImplicitTerminator<"weft::MaskYieldOp">, InferTypeOpAdaptor]> {
  let summary = "";
  let description = [{}];

  let arguments = (ins
    Variadic<Index>:$starts,
    DenseI64ArrayAttr:$sizes,
    TypeAttr:$element_type
  );

  let results = (outs AnyMemRef:$result);

  let regions = (region SizedRegion<1>:$region);

  // let builders = [
  // ];

  let extraClassDeclaration = [{
    Value getStart(int i) {
      return getOperation()->getOperand(i);
    }
    Value getIterArgInEntry(int i) {
      auto entry = &getRegion().front();
      return entry->getArgument(i);
    }
  }];

  let assemblyFormat = "`starts` `=` `[` $starts `]` `,` `sizes` `=` $sizes `,` `type` `=` $element_type $region attr-dict `:` functional-type(operands, results)";

  // let hasVerifier = 1;
}


// reduceOp: kind="max" with weft.nan_propagate uses maximumf at every
// tree combine; an absent marker retains the legacy maxnumf behavior.
def Weft_ReduceOp: Weft_Op<"reduce", [MemoryEffects<[MemWrite]>, MemoryEffects<[MemRead]>]> {
  let summary = "reduce";
  let description = [{
    reduce
  }];

  let arguments = (ins
    Arg<AnyMemRef, "", [MemRead]>:$src,  // read
    Arg<AnyMemRef, "", [MemWrite]>:$dst,  // write
    StrAttr:$kind,
    I64Attr:$dim
  );

  let extraClassDeclaration = [{
    MemRefType getSrcType() { return cast<MemRefType>(getSrc().getType()); }
    MemRefType getDstType() { return cast<MemRefType>(getDst().getType()); }
    // Value getSrcValue() { return getSrc(); }
    // Value getDstValue() { return getDst(); }

    ::mlir::LogicalResult inferLayout(::mlir::OpBuilder &builder,
                                      llvm::DenseMap<::mlir::Value, ::mlir::Attribute> &layoutMap);
  }];

  let hasVerifier = 1;
  // let hasCustomAssemblyFormat = 1;
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `,` type($dst)";
}

// init_barrier
def Weft_InitBarrierOp: Weft_Op<"init_barrier", [Pure]> {
  let summary = "Initialize barriers";
  let description = [{
    Create a list of barrier handles.
    The `num` attribute specifies how many barriers to create.
    The op returns `num` results, each of which is a `weft.barrier` handle.
  }];

  let arguments = (ins
    I64Attr:$num
  );

  let results = (outs
    Variadic<Weft_BarrierType>:$barriers
  );

  let builders = [
    OpBuilder<(ins "int64_t":$num)>
  ];

  let hasVerifier = 1;

  let assemblyFormat = "attr-dict `:` type($barriers)";
}

// barrier_arrive
def Weft_BarrierArrive: Weft_Op<"barrier_arrive", []> {
  let summary = "Arrive at a barrier";
  let description = [{
    Signal arrival at a synchronization barrier.
  }];

  let arguments = (ins
    Weft_BarrierType:$barrier
  );

  let assemblyFormat = "$barrier attr-dict `:` type($barrier)";
}

// barrier_wait
def Weft_BarrierWait: Weft_Op<"barrier_wait", []> {
  let summary = "Wait on a barrier";
  let description = [{
    Wait on a synchronization barrier with an index-typed phase value.
  }];

  let arguments = (ins
    Weft_BarrierType:$barrier,
    Index:$phase
  );

  let assemblyFormat = "$barrier `,` $phase attr-dict `:` type($barrier) `,` type($phase)";
}

// barrier_arrive_expect_tx
def Weft_BarrierArriveExpectTx: Weft_Op<"barrier_arrive_expect_tx", []> {
  let summary = "Arrive at a barrier with expected transfer size";
  let description = [{
    Signal arrival at a synchronization barrier and provide expected transfer
    size in bytes.
  }];

  let arguments = (ins
    Weft_BarrierType:$barrier,
    I64Attr:$expected_tx_bytes
  );

  let assemblyFormat = "$barrier attr-dict `:` type($barrier)";
}

// async copy
def Weft_AsyncCopy : Weft_Op<"async_copy", []> {
  let summary = "Async copy buffer using TMA with affine coordinates";
  let description = [{
    使用 TMA (Tensor Memory Accelerator) 异步拷贝数据。
    该操作通过 AffineMap 及其操作数（MapOperands）计算出在全局内存中的坐标，
    并将数据异步搬运到共享内存（dst_smem）中。传输完成后触发指定的 Barrier。

    示例:
    ```mlir
    // 对应伪代码中的 coords=[0, %by*128]
    #map = affine_map<(d0) -> (0, d0 * 128)>

    weft.async_copy %smem, %tma_desc [%by]
      map: #map, barrier: %barrier
      : memref<1x128xf32, 3>, type(%tma_desc), type(%barrier)
    ```
  }];

  let arguments = (ins
    Arg<AnyMemRef, "Destination shared memory buffer", [MemWrite]>:$dst_smem,
    Weft_TmaDescType:$tma_desc,
    Variadic<Index>:$map_operands,     // 计算坐标所需的输入变量（如伪代码中的 %by）
    AffineMapAttr:$coordinate_map,    // 用于映射出多维坐标的 AffineMap 属性
    Weft_BarrierType:$barrier
  );

  // 语法格式化，使其接近标准的 Affine 风格
  let assemblyFormat = [{
    $dst_smem `,` $tma_desc `[` $map_operands `]`
    `map` `:` $coordinate_map `,` `barrier` `:` $barrier
    attr-dict `:` type($dst_smem) `,` type($tma_desc) `,` type($barrier)
  }];

  // 可以在此处添加验证器（Verifier）来确保 map 的输出维度符合 TMA 的要求
  let hasVerifier = 1;
}

// get global tma descriptor
def Weft_GetGlobalDescOp : Weft_Op<"get_global_desc", [Pure]> {
  let summary = "Create a TMA descriptor from a global memref";
  let description = [{
    该操作通过绑定一个全局内存的 `memref` 来创建并初始化一个 TMA 描述符。
    输入的 `memref` 代表全局内存的完整张量结构，`box_size` 指定了未来通过该描述符
    进行 TMA 异步搬运时的基本块（Tile）大小。

    示例:
    ```mlir
    // 将一个 2048x2048 的全局内存绑定为 TMA 描述符，指定每次搬运 128x128 的块
    %tma_desc = weft.get_global_desc %global_mem
      box_size = [128, 128]
      : (memref<2048x2048xf16>) -> !weft.tma_desc<memref<2048x2048xf16>>
    ```
  }];

  let arguments = (ins
    Arg<AnyMemRef, "Global memory buffer to be mapped">:$global_mem,
    DenseI64ArrayAttr:$box_size // 硬件 TMA 需要知道高维切片每个维度的基本大小 (Tile Size)
  );

  let results = (outs
    Weft_TmaDescType:$tma_desc
  );

  // 语法格式化
  let assemblyFormat = [{
    $global_mem `box_size` `=` $box_size attr-dict `:` `(` type($global_mem) `)` `->` type($tma_desc)
  }];

  // 验证器：确保输出的 TmaDescType 内部携带的类型与输入的 global_mem 类型完全一致
  let hasVerifier = 1;
}

// wgMMA (Warpgroup Matrix Multiply Accumulate)
def Weft_WgMmaAsyncSSOp : Weft_Op<"wgmma_ss_async", [AttrSizedOperandSegments]> {
  let summary = "Warpgroup-level asynchronous matrix multiply-accumulate";
  let description = [{
    执行 Warpgroup 级别的异步矩阵乘法累加操作 (D = A * B + C)。
    该操作由整个 Warpgroup (128 threads) 协同完成。
    AB 必须位于 shared , Acc 必须位于 local

    smAMap / smBMap 是 AffineMap，描述如何从 smAMapOperands / smBMapOperands
    （动态 SSA 值，如 tile 索引、warpgroup id 等）计算出 smA / smB 在
    shared memory 中的线性 byte offset，供 wgmma.fence / wgmma.async 使用。

    典型用法：
      smAMap = affine_map<(d0, d1)[s0] -> (d0 * s0 + d1)>
      smAMapOperands = [%row, %col, %stride]
  }];

  let arguments = (ins
    // ── Matrix buffers ──────────────────────────────────────────────
    Arg<AnyMemRef, "Matrix A in shared memory", [MemRead]>:$smA,
    Arg<AnyMemRef, "Matrix B in shared memory", [MemRead]>:$smB,
    Arg<AnyMemRef, "Accumulator C in local (register) memory", [MemRead, MemWrite]>:$localAcc,

    // ── Offset affine maps for smA ───────────────────────────────────
    // AffineMapAttr 描述 smA 的 offset 计算公式
    AffineMapAttr:$smAMap,
    // 对应 smAMap 中 dim / symbol 的动态 SSA 操作数
    Variadic<Index>:$smAMapOperands,

    // ── Offset affine maps for smB ───────────────────────────────────
    AffineMapAttr:$smBMap,
    Variadic<Index>:$smBMapOperands,

    // ── Shape descriptor ─────────────────────────────────────────────
    DenseI64ArrayAttr:$mnk   // [M, N, K]
  );

  let results = (outs
  );

  let assemblyFormat = [{
    $smA `[` $smAMap
      ( `(` $smAMapOperands^ `)` )?
    `]`
    $smB `[` $smBMap
      ( `(` $smBMapOperands^ `)` )?
    `]`
    $localAcc
    `mnk` `=` $mnk
    attr-dict
    `:` type($smA) `,` type($smB) `,` type($localAcc)
  }];
  // let hasVerifier = 1;
}

// wgMMA (Warpgroup Matrix Multiply Accumulate)
def Weft_WgMmaAsyncLSOp : Weft_Op<"wgmma_ls_async", []> {
  let summary = "Warpgroup-level asynchronous matrix multiply-accumulate";
  let description = [{
    执行 Warpgroup 级别的异步矩阵乘法累加操作 (D = A * B + C)。
    该操作由整个 Warpgroup (128 threads) 协同完成。
    B 必须位于 shared , A & Acc 必须位于 local

    smBMap 是 AffineMap，描述如何从 smBMapOperands
    （动态 SSA 值，如 tile 索引、warpgroup id 等）计算出  smB 在
    shared memory 中的线性 byte offset，供 wgmma.fence / wgmma.async 使用。

    典型用法：
      smBMap = affine_map<(d0, d1)[s0] -> (d0 * s0 + d1)>
      smBMapOperands = [%row, %col, %stride]
  }];

  let arguments = (ins
    // ── Matrix buffers ──────────────────────────────────────────────
    Arg<AnyMemRef, "matrix A data in lcoal memory", [MemRead]>:$localA,
    Arg<AnyMemRef, "Matrix B in shared memory", [MemRead]>:$smB,
    Arg<AnyMemRef, "Accumulator C in local (register) memory", [MemRead, MemWrite]>:$localAcc,

    // ── Offset affine maps for smB ───────────────────────────────────
    AffineMapAttr:$smBMap,
    Variadic<Index>:$smBMapOperands,

    // ── Shape descriptor ─────────────────────────────────────────────
    DenseI64ArrayAttr:$mnk   // [M, N, K]
  );

  let results = (outs);

  let assemblyFormat = [{
    $localA
    $smB `[` $smBMap
      ( `(` $smBMapOperands^ `)` )?
    `]`
    $localAcc
    `mnk` `=` $mnk
    attr-dict
    `:` type($localA) `,` type($smB) `,` type($localAcc)
  }];
  // let hasVerifier = 1;
}

// 在instSelect阶段，我们以确保参数正确性。因此这里不需要特意强调acc和operator的type以及尺寸。一切由lowerinfo记录
def Weft_WarpMmaRROp : Weft_Op<"warp_mma_rr", [
    // Register MMA has no memory effects; do not mark it speculatable (collective).
    MemoryEffects<[]>
]> {
  let summary = "Register-fragment matrix multiply-accumulate";
  let description = [{
    Computes a new SSA register fragment C = A * B + C. A, B, and C are
    vectors; the instruction shape and layout are selected by lowerinfo.
    This collective instruction has no memory effects and is not speculatable.

    The enclosing module may set `weft.use_hcu_mmac = true` to lower the
    supported, unmodified DCU MMAC templates to the DTK HCU intrinsic ABI.
    Other instructions retain inline assembly. The default remains the
    hardware-tested inline assembly path until the intrinsic path is validated
    with the deployment DTK and GPU. Setting the attribute to false explicitly
    selects that fallback, including its MMAC hazard padding.
  }];

  let arguments = (ins
    AnyVectorOfNonZeroRank:$a,
    AnyVectorOfNonZeroRank:$b,
    AnyVectorOfNonZeroRank:$c
  );

  let results = (outs
    AnyVectorOfNonZeroRank:$result
  );

  // 指定自定义汇编格式
  let assemblyFormat = "$a `,` $b `,` $c attr-dict `:` type($a) `,` type($b) `,` type($c) `->` type($result)";
}

def Weft_SyncThreadsInBlockOp : Weft_Op<"sync_threads_in_block", [
    MemoryEffects<[MemRead, MemWrite]>
]> {
  let summary = "Synchronize all threads in a block";
  let description = [{
    Synchronize all threads within the current block.
  }];

  let arguments = (ins);
  let results = (outs);

  let assemblyFormat = "attr-dict";
}

def Weft_ToThreadTileOp: Weft_Op<"to_threadTile", [Pure]> {
  let summary = "to_threadTile";
  let description = [{
    临时转换op。表达从 block-tile -> thread-tile 后期会和 Weft_FromThreadTileOp 配对消除
  }];

  let arguments = (ins
    Weft_MemRefOrVector : $blockTile
  );
  let results = (outs
    Weft_MemRefOrVector:$threadTile
  );
  // let hasCustomAssemblyFormat = 1;
  let assemblyFormat = [{
    $blockTile attr-dict `:` type($blockTile) `->` type($threadTile)
  }];
}

def Weft_FromThreadTileOp: Weft_Op<"from_threadTile", [Pure]> {
  let summary = "from_threadTile";
  let description = [{
    临时转换op。表达从 thread-tile -> block-tile. 后期会和 Weft_ToThreadTileOp 配对消除
  }];

  let arguments = (ins
    Weft_MemRefOrVector : $threadTile
  );
  let results = (outs
    Weft_MemRefOrVector : $blockTile
  );
  // let hasCustomAssemblyFormat = 1;
  let assemblyFormat = [{
    $threadTile attr-dict `:` type($threadTile) `->` type($blockTile)
  }];
}


// Late ThreadIR load: the indices name a shared address anchor, and the signed
// byte offset is relative to that address. Lowering must keep the two separate.
// This is an ordinary, non-speculatable memory read, not a paired instruction.
def Weft_LDSLoadOp : Weft_Op<"lds_load", []> {
  let arguments = (ins Arg<AnyMemRef, "shared storage", [MemRead]>:$source,
      Variadic<Index>:$indices, I64Attr:$byte_offset,
      ConfinedAttr<I64Attr, [IntPositive]>:$alignment,
      DefaultValuedOptionalAttr<BoolAttr, "false">:$nontemporal);
  let results = (outs AnyType:$result);
  let assemblyFormat = "$source `[` $indices `]` attr-dict `:` type($source) `->` type($result)";
  let hasVerifier = 1;
}

// Explicit block -> fragment -> thread IR. Coordinates count fragments, not
// elements. Memory operations carry the same layout recipe as tile bridges.
def Weft_LoadFragOp : Weft_Op<"load_frag", []> {
  let arguments = (ins Arg<AnyMemRef, "storage read into registers", [MemRead]>:$source, Variadic<Index>:$indices,
                       TypeAttrOf<AnyVectorOfNonZeroRank>:$tile_type);
  let results = (outs Weft_FragmentType:$result);
  let assemblyFormat = "$source `[` $indices `]` attr-dict `:` type($source) `->` type($result)";
  let hasVerifier = 1;
}
def Weft_StoreFragOp : Weft_Op<"store_frag", []> {
  let arguments = (ins Weft_FragmentType:$value,
                       Arg<AnyMemRef, "storage written from registers", [MemWrite]>:$destination,
                       Variadic<Index>:$indices, TypeAttrOf<AnyVectorOfNonZeroRank>:$tile_type);
  let assemblyFormat = "$value `,` $destination `[` $indices `]` attr-dict `:` type($value) `,` type($destination)";
  let hasVerifier = 1;
}
def Weft_ExtractFragOp : Weft_Op<"extract_frag", [Pure]> {
  let arguments = (ins AnyVectorOfNonZeroRank:$source, Variadic<Index>:$indices);
  let results = (outs Weft_FragmentType:$result);
  let assemblyFormat = "$source `[` $indices `]` attr-dict `:` type($source) `->` type($result)";
  let hasVerifier = 1;
}
def Weft_InsertFragOp : Weft_Op<"insert_frag", [Pure,
    AllTypesMatch<["destination", "result"]>]> {
  let arguments = (ins Weft_FragmentType:$value, AnyVectorOfNonZeroRank:$destination,
                       Variadic<Index>:$indices);
  let results = (outs AnyVectorOfNonZeroRank:$result);
  let assemblyFormat = "$value `,` $destination `[` $indices `]` attr-dict `:` type($value) `into` type($destination)";
  let hasVerifier = 1;
}
def Weft_PackFragOp : Weft_Op<"pack_frag", [Pure]> {
  let arguments = (ins AnyVectorOfNonZeroRank:$source);
  let results = (outs Weft_FragmentType:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
  let hasVerifier = 1;
}
def Weft_UnpackFragOp : Weft_Op<"unpack_frag", [Pure]> {
  let arguments = (ins Weft_FragmentType:$source);
  let results = (outs AnyVectorOfNonZeroRank:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
  let hasVerifier = 1;
}
def Weft_GemmFragOp : Weft_Op<"gemm_frag", [MemoryEffects<[]>,
    AllTypesMatch<["acc", "result"]>]> {
  let arguments = (ins Weft_FragmentType:$a, Weft_FragmentType:$b,
                       Weft_FragmentType:$acc, StrAttr:$inst_name,
                       StrAttr:$inst_constraints);
  let results = (outs Weft_FragmentType:$result);
  let assemblyFormat = "$a `,` $b `,` `acc` `=` $acc attr-dict `:` type($a) `,` type($b) `,` type($acc) `->` type($result)";
  let hasVerifier = 1;
}
def Weft_ElementwiseFragOp : Weft_Op<"elementwise_frag", [Pure]> {
  let arguments = (ins StrAttr:$kind, Variadic<Weft_FragmentType>:$inputs);
  let results = (outs Weft_FragmentType:$result);
  let assemblyFormat = "$kind $inputs attr-dict `:` functional-type($inputs, $result)";
  let hasVerifier = 1;
}

// Semantic register computations. Collective operations are deliberately not
// speculatable: their participating lanes must execute together. Their lowering
// recipes are serialized so that the thread pass needs no block layout analysis.
def Weft_BroadcastFragOp : Weft_Op<"broadcast_frag", [Pure]> {
  let arguments = (ins AnyType:$source);
  let results = (outs Weft_FragmentType:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
  let hasVerifier = 1;
}
def Weft_ReduceFragOp : Weft_Op<"reduce_frag", [MemoryEffects<[]>]> {
  let arguments = (ins Weft_FragmentType:$source, StrAttr:$kind,
      I64Attr:$dim, I64Attr:$lane_extent, I64Attr:$lane_stride,
      I64Attr:$warp_threads, I64Attr:$reduction_width,
      DenseI64ArrayAttr:$output_fragment_shape);
  let results = (outs Weft_FragmentType:$result);
  let assemblyFormat = "$kind $source attr-dict `:` type($source) `->` type($result)";
  let hasVerifier = 1;
}
// Block-level predicate for lazy rebasing. The layout partitions logical rows
// into wave-owned groups; each group may rebase independently. This is NOT a
// workgroup-uniform predicate. The collective is materialized in FragmentIR.
def Weft_SoftmaxRebaseRequiredOp : Weft_Op<"softmax_rebase_required", [
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let arguments = (ins Weft_ScalarOrMemRefOrVector:$peak, I1:$first,
                        F32Attr:$threshold, Optional<Weft_MemRefOrVector>:$mass);
  let results = (outs I1:$result);
  let assemblyFormat = "$peak `,` $first (`,` $mass^ `:` type($mass))? attr-dict `:` type($peak)";
  let hasVerifier = 1;
}

// A wave-uniform vote stays explicit before scheduling. Materialize the target
// ballot only when lowering fragments; this collective is not speculatable.
def Weft_WaveAnyOp : Weft_Op<"wave_any", [MemoryEffects<[]>]> {
  let arguments = (ins I1:$predicate, I64Attr:$wave_size);
  let results = (outs I1:$result);
  let assemblyFormat = "$predicate attr-dict";
  let hasVerifier = 1;
}

// Elementwise XOR all-reduce of already accumulated lane-local values. Unlike
// reduce_frag, this performs no register-axis reduction or identity addition.
def Weft_LaneReduceFragOp : Weft_Op<"lane_reduce_frag", [MemoryEffects<[]>,
    AllTypesMatch<["source", "result"]>]> {
  let arguments = (ins Weft_FragmentType:$source, I64Attr:$lane_extent,
      I64Attr:$lane_stride, I64Attr:$warp_threads);
  let results = (outs Weft_FragmentType:$result);
  let assemblyFormat = "$source attr-dict `:` type($source)";
  let hasVerifier = 1;
}
// A layout conversion may require workgroup-wide scratch and barriers. Keep
// conservative effects even when the selected implementation uses shuffles.
def Weft_ConvertLayoutFragOp : Weft_Op<"convert_layout_frag",
    [MemoryEffects<[MemRead, MemWrite]>]> {
  let arguments = (ins Weft_FragmentType:$source, TypeAttr:$block_type,
      DictionaryAttr:$source_layout, DictionaryAttr:$target_layout,
      OptionalAttr<DictionaryAttr>:$shuffle_plan);
  let results = (outs Weft_FragmentType:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
  let hasVerifier = 1;
}
// Keep the original logical-coordinate predicate once, rather than cloning it
// into every register. Thread lowering applies the serialized ownership map.
def Weft_MaskFragOp : Weft_Op<"mask_frag", [RecursiveMemoryEffects,
    AttrSizedOperandSegments, SingleBlockImplicitTerminator<"weft::MaskYieldOp">]> {
  let arguments = (ins Variadic<Index>:$starts, Optional<Weft_FragmentType>:$addend,
      TypeAttrOf<AnyMemRef>:$block_type, DictionaryAttr:$layout,
      DenseI64ArrayAttr:$fragment_shape, BoolAttr:$mask_on_lhs, BoolAttr:$uniform);
  let results = (outs Weft_FragmentType:$result);
  let regions = (region SizedRegion<1>:$region);
  let hasVerifier = 1;
}

def Weft_PhiloxRand4xOp : Weft_Op<"philox_rand4x", [Pure]> {
  let summary = "Generate four uniform f32 values in [0, 1) via Philox4x32-10";
  let description = [{
    Evaluates 10 rounds of Philox4x32 with key (seed, 0) and counter
    (counter, 0, 0, 0), converting all four 32-bit output words (x, y, u, v)
    to uniform f32 values in [0, 1). Lowers to a call to a single internal
    noinline device helper function so unrolled fragment IR and machine code
    do not duplicate the 10-round loop.
  }];
  let arguments = (ins I32:$seed, I32:$counter);
  let results = (outs AnyVectorOfNonZeroRank:$result);
  let assemblyFormat = "$seed `,` $counter attr-dict `:` type($result)";
  let hasVerifier = 1;
}

#endif // WEFT_OPS
