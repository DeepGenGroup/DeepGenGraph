#ifndef WEFT_GRAPH_OPS
#define WEFT_GRAPH_OPS

include "Dialect/WeftGraph/IR/WeftGraphDialect.td"
include "Dialect/WeftGraph/IR/WeftGraphTypes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

class WeftGraph_Op<string mnemonic, list<Trait> traits = []> :
  Op<WeftGraph_Dialect, mnemonic, traits>;

// Reuse arith for scalar constants/arithmetic/comparisons, func.func,
// gpu.block_id/thread_id, affine.for/yield and scf.if/yield. The frontend binds
// shape symbols to index arguments and records launch/ABI attributes.
// No vector or default-space memref is a computational graph value.

def WeftGraph_FullOp : WeftGraph_Op<"full", [Pure]> {
  let summary = "Splat a scalar into an immutable tile";
  let description = [{
    The scalar and result element types must match; there is no implicit cast.
    fr.zeros lowers to a zero scalar plus full. This is a value constructor,
    not a memory allocation or an in-place fill.
  }];
  let arguments = (ins AnyFloat:$value);
  let results = (outs WeftGraph_FloatTile:$result);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def WeftGraph_CastOp : WeftGraph_Op<"cast", [Pure]> {
  let summary = "Convert scalar or tile floating-point element type";
  let description = [{
    Preserves scalar versus tile category and exact tile shape. Narrowing uses
    round-to-nearest, ties-to-even; widening preserves values. Identical types
    are a no-op. This never changes placement, allocates a buffer or converts
    a buffer to a tile. Storage conversion is a separate lowering concern.
  }];
  let arguments = (ins WeftGraph_FloatValue:$input);
  let results = (outs WeftGraph_FloatValue:$result);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def WeftGraph_ToRegisterOp : WeftGraph_Op<"to_register", [Pure, SameOperandsAndResultType]> {
  let summary = "Materialize an immutable tile in registers before later uses";
  let description = [{
    Preserves shape and element type. Lowering creates an SSA vector at this
    program point, allowing transient shared staging to end before a loop.
    Consumers may stage their own shared operand if required by matrix layout.
  }];
  let arguments = (ins WeftGraph_FloatTile:$input);
  let results = (outs WeftGraph_FloatTile:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

class WeftGraph_BinaryOp<string mnemonic> : WeftGraph_Op<mnemonic, [Pure]> {
  let summary = "Elementwise floating-point " # mnemonic # " with tile broadcasting";
  let description = [{
    At least one operand is a tile. A scalar broadcasts over both dimensions;
    a tile dimension of one broadcasts to the corresponding other dimension.
    Non-unit dimensions must agree; result shape is exactly the broadcast shape.
    All element types match; promotion requires an explicit cast. The result
    is a fresh logical value, with no mutation of either operand.
    max has arith.maximumf semantics (NaNs propagate, +0 is greater than -0).
  }];
  let arguments = (ins WeftGraph_FloatValue:$lhs, WeftGraph_FloatValue:$rhs);
  let results = (outs WeftGraph_FloatTile:$result);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}
def WeftGraph_AddOp : WeftGraph_BinaryOp<"add">;
def WeftGraph_SubOp : WeftGraph_BinaryOp<"sub">;
def WeftGraph_MulOp : WeftGraph_BinaryOp<"mul">;
def WeftGraph_DivOp : WeftGraph_BinaryOp<"div">;
def WeftGraph_MaxOp : WeftGraph_BinaryOp<"max">;

class WeftGraph_UnaryMathOp<string mnemonic> :
    WeftGraph_Op<mnemonic, [Pure, SameOperandsAndResultType]> {
  let summary = "Compute elementwise " # mnemonic # " of a tile";
  let arguments = (ins WeftGraph_FloatTile:$input);
  let results = (outs WeftGraph_FloatTile:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

def WeftGraph_Exp2Op : WeftGraph_UnaryMathOp<"exp2">;
def WeftGraph_Log2Op : WeftGraph_UnaryMathOp<"log2">;
def WeftGraph_RsqrtOp : WeftGraph_UnaryMathOp<"rsqrt">;

def WeftGraph_ReduceOp : WeftGraph_Op<"reduce", [Pure]> {
  let summary = "Reduce a tile axis while retaining the dimension";
  let description = [{
    axis is 0 or 1 and kind is "max" or "add". The result has the same element
    type, with the reduced extent replaced by one. max propagates NaNs as
    arith.maximumf does. Lowering selects a reduction tree; addition is not
    promised to follow sequential floating-point element order.
  }];
  let arguments = (ins WeftGraph_FloatTile:$input, I64Attr:$axis, StrAttr:$kind);
  let results = (outs WeftGraph_FloatTile:$result);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def WeftGraph_GemmOp : WeftGraph_Op<"gemm", [Pure]> {
  let summary = "Multiply two tiles and add an explicit accumulator tile";
  let description = [{
    result = op(lhs) @ op(rhs) + accumulator. After optional transposes, lhs
    is [M,K], rhs is [K,N], and accumulator/result are [M,N]. lhs/rhs have
    identical floating-point element types; accumulator and result types are
    identical. Accumulation may widen (for example f16 -> f32), but cannot
    narrow the input element type. Transposes are logical, without mutation.
    Physical storage and matrix instructions are lowering decisions. No
    particular reduction tree or FMA contraction is promised. An already
    transposed K buffer view needs transB=false.
  }];
  let arguments = (ins WeftGraph_FloatTile:$lhs, WeftGraph_FloatTile:$rhs,
      WeftGraph_FloatTile:$accumulator,
      DefaultValuedAttr<BoolAttr, "false">:$transA,
      DefaultValuedAttr<BoolAttr, "false">:$transB);
  let results = (outs WeftGraph_FloatTile:$result);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

// Retain zero-accumulator shorthand for existing graph producers.
def WeftGraph_MatmulOp : WeftGraph_Op<"matmul", [Pure]> {
  let summary = "Zero-accumulator matrix multiplication of two tiles";
  let description = [{
    Equivalent to gemm(lhs, rhs, full(0), transA=false, transB=false), with
    result-typed accumulation. Shape and precision rules match gemm. New DSL
    code uses gemm to make the accumulator explicit.
  }];
  let arguments = (ins WeftGraph_FloatTile:$lhs, WeftGraph_FloatTile:$rhs);
  let results = (outs WeftGraph_FloatTile:$result);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def WeftGraph_OnlineSoftmaxOp : WeftGraph_Op<"online_softmax", [Pure]> {
  let summary = "Update online softmax and rescale the previous output tile";
  let description = [{
    Matches DSL inputs (scores, prev_sum, prev_max, prev_acc) and results
    (weights, next_sum, next_max, scaled_acc). All values are f32 tiles:
    scores/weights [BM,BN], sums/maxima [BM,1], accumulators [BM,D].
    axis must be 1; exp_mode must be "exp2-v1". Scores already contain the
    log2(e) scale and additive causal/KV-tail mask. No scaling or masking is
    added. Reductions retain dimensions and row values broadcast:

      next_max   = max(reduce_max(scores, axis=1), prev_max)
      shifted    = scores - next_max
      delta      = prev_max - next_max
      alpha      = exp2(delta)
      scaled_sum = prev_sum * alpha
      weights    = exp2(shifted)
      next_sum   = reduce_sum(weights, axis=1) + scaled_sum
      scaled_acc = prev_acc * alpha

    Initialize prev_max=-inf and prev_sum/prev_acc=0. There is no special
    all-masked-row rule: -inf - -inf can produce NaN, as in the source BlockIR.
    Weights remain unnormalized f32; the caller casts for PV GEMM, adds PV to
    scaled_acc, and divides by next_sum only after the final iteration.
    No input is mutated. Lowering expands the computations and preserves
    weft.online_softmax="exp2-v1" and the seven weft.softmax_role values:
    running_max, score_shift, rescale_exponent, rescale, scale_sum, weights,
    scale_output. Shared reduction buffers and vector loop state are hidden.
  }];
  let arguments = (ins WeftGraph_F32Tile:$scores,
      WeftGraph_F32Tile:$prev_sum, WeftGraph_F32Tile:$prev_max,
      WeftGraph_F32Tile:$prev_acc,
      DefaultValuedAttr<I64Attr, "1">:$axis,
      DefaultValuedAttr<StrAttr, "\"exp2-v1\"">:$exp_mode);
  let results = (outs WeftGraph_F32Tile:$weights, WeftGraph_F32Tile:$next_sum,
      WeftGraph_F32Tile:$next_max, WeftGraph_F32Tile:$scaled_acc);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def WeftGraph_MemMaskOp : WeftGraph_Op<"mem_mask", [Pure]> {
  let summary = "Construct a rectangular memory-validity mask";
  let description = [{
    result[i,j] = (0 <= row_origin+i < row_limit &&
                   0 <= col_origin+j < col_limit).
    Origins and limits are runtime index values; the boolean tile shape is
    static. Limits describe valid data, not physical allocation capacity.
    No memory is read or allocated. A D x S K view uses transposed mask axes
    relative to S x D V. Each load/store explicitly consumes its mask.
  }];
  let arguments = (ins Index:$row_origin, Index:$col_origin,
      Index:$row_limit, Index:$col_limit);
  let results = (outs WeftGraph_MaskTile:$result);
  let assemblyFormat = "`(` $row_origin `,` $col_origin `,` $row_limit `,` $col_limit `)` attr-dict `:` type($result)";
}

def WeftGraph_MaskYieldOp : WeftGraph_Op<"mask_yield", [
    Pure, Terminator, HasParent<"MaskOp">]> {
  let summary = "Yield one scalar additive score-mask element";
  let arguments = (ins AnyFloat:$value);
  let assemblyFormat = "$value attr-dict `:` type($value)";
}

def WeftGraph_MaskOp : WeftGraph_Op<"mask", [
    RecursiveMemoryEffects, SingleBlock]> {
  let summary = "Generate an additive score tile from global logical coordinates";
  let description = [{
    For result [i,j], evaluate body(row_start+i, col_start+j). The region has
    two index arguments and terminates with mask_yield of one scalar matching
    the result element type. All nested operations must be memory-effect-free.
    Scalar arith and scf.if express causal/KV-tail predicates and choose -inf
    or zero. Unlike mem_mask, this generates numeric score values and does
    not make global memory access safe.
  }];
  let arguments = (ins Index:$row_start, Index:$col_start);
  let results = (outs WeftGraph_FloatTile:$result);
  let regions = (region SizedRegion<1>:$body);
  let hasRegionVerifier = 1;
  let assemblyFormat = "`(` $row_start `,` $col_start `)` $body attr-dict `:` type($result)";
}

def WeftGraph_LoadOp : WeftGraph_Op<"load", [AttrSizedOperandSegments]> {
  let summary = "Load a possibly masked tile from a strided buffer";
  let description = [{
    starts has one index per source dimension. Leading dimensions select one
    element; tile [i,j] adds i/j to the last two starts. Source layout controls
    physical addressing, including a logical BHDS view of BHSD K. Result type
    supplies the static shape and matches the source element type. There is
    no implicit transpose, broadcast or dtype conversion.

    An optional mask must be a same-shaped mem_mask result. A masked load
    requires scalar other of the element type. False lanes do not read memory
    and return other. Lowering also checks allocation bounds for masked
    accesses and fills other for out-of-allocation lanes. An unmasked load
    requires every addressed element in bounds and has no other operand.
    All actually read elements must be initialized.

    The result is an immutable snapshot: later writes to source/aliases cannot
    change it. This is a read, not a pure op or an aliasing tensor view.
    Global-to-shared staging is a lowering decision, not a tile type property.
  }];
  let arguments = (ins Arg<WeftGraph_Buffer, "storage to read", [MemRead]>:$source,
      Variadic<Index>:$starts, Optional<WeftGraph_MaskTile>:$mask,
      Optional<AnyFloat>:$other);
  let results = (outs WeftGraph_FloatTile:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$source `[` $starts `]` (`mask` $mask^ `:` type($mask))? (`other` $other^ `:` type($other))? attr-dict `:` type($source) `->` type($result)";
}

def WeftGraph_StoreOp : WeftGraph_Op<"store", [AttrSizedOperandSegments]> {
  let summary = "Store a tile to a possibly masked region of a strided buffer";
  let description = [{
    Addressing follows load: one start per dimension, with tile coordinates
    added to the trailing two. Element types match. An optional same-shaped
    mem_mask suppresses false lanes; masked stores also skip out-of-allocation
    lanes. There is no other operand. Unmasked stores require the entire tile
    in bounds. Addressed logical elements must not overlap each other, and
    destination must be writable.

    Aliases observe writes, but previously loaded tiles remain unchanged. This
    op does not cast, broadcast or allocate. DSL store(buffer, tile) uses the
    conventional MLIR value,destination operand order here.
  }];
  let arguments = (ins WeftGraph_FloatTile:$value,
      Arg<WeftGraph_Buffer, "storage to write", [MemWrite]>:$destination,
      Variadic<Index>:$starts, Optional<WeftGraph_MaskTile>:$mask);
  let hasVerifier = 1;
  let assemblyFormat = "$value `,` $destination `[` $starts `]` (`mask` $mask^ `:` type($mask))? attr-dict `:` type($value) `,` type($destination)";
}

def WeftGraph_AllocShmOp : WeftGraph_Op<"alloc_shm"> {
  let summary = "Advanced explicit allocation of block-local shared storage";
  let description = [{
    Returns fresh uninitialized static identity-layout storage in memory space
    3, with positive extents. alignment is a positive power of two in bytes.
    The result is a buffer, never a computation tile: use store/load to access
    it, initializing before reading. There are no dynamic-size operands,
    implicit transfers or synchronization in this op.

    Storage lives within the enclosing logical block invocation and must not
    escape or be explicitly freed. Each execution creates a distinct logical
    allocation; put it outside a loop to reuse it across iterations. Physical
    reuse must preserve lifetimes, aliases and load snapshot semantics.
  }];
  let arguments = (ins DefaultValuedAttr<I64Attr, "16">:$alignment);
  let results = (outs Res<WeftGraph_SharedMemRef,
      "new block-local shared storage", [MemAlloc]>:$result);
  let hasVerifier = 1;
  let assemblyFormat = "attr-dict `:` type($result)";
}

#endif // WEFT_GRAPH_OPS
