#ifndef FRISK_GRAPH_OPS
#define FRISK_GRAPH_OPS

include "Dialect/FriskGraph/IR/FriskGraphDialect.td"
include "Dialect/FriskGraph/IR/FriskGraphTypes.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

class FriskGraph_Op<string mnemonic, list<Trait> traits = []> :
  Op<FriskGraph_Dialect, mnemonic, traits>;

// Reuse arith for scalar constants/arithmetic/comparisons, func.func,
// gpu.block_id/thread_id, affine.for/yield and scf.if/yield. The frontend binds
// shape symbols to index arguments and records launch/ABI attributes.
// No vector or default-space memref is a computational graph value.

def FriskGraph_FullOp : FriskGraph_Op<"full", [Pure]> {
  let summary = "Splat a scalar into an immutable tile";
  let description = [{
    The scalar and result element types must match; there is no implicit cast.
    fr.zeros lowers to a zero scalar plus full. This is a value constructor,
    not a memory allocation or an in-place fill.
  }];
  let arguments = (ins AnyFloat:$value);
  let results = (outs FriskGraph_FloatTile:$result);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def FriskGraph_CastOp : FriskGraph_Op<"cast", [Pure]> {
  let summary = "Convert scalar or tile floating-point element type";
  let description = [{
    Preserves scalar versus tile category and exact tile shape. Narrowing uses
    round-to-nearest, ties-to-even; widening preserves values. Identical types
    are a no-op. This never changes placement, allocates a buffer or converts
    a buffer to a tile. Storage conversion is a separate lowering concern.
  }];
  let arguments = (ins FriskGraph_FloatValue:$input);
  let results = (outs FriskGraph_FloatValue:$result);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

class FriskGraph_BinaryOp<string mnemonic> : FriskGraph_Op<mnemonic, [Pure]> {
  let summary = "Elementwise floating-point " # mnemonic # " with tile broadcasting";
  let description = [{
    At least one operand is a tile. A scalar broadcasts over both dimensions;
    a tile dimension of one broadcasts to the corresponding other dimension.
    Non-unit dimensions must agree; result shape is exactly the broadcast shape.
    All element types match; promotion requires an explicit cast. The result
    is a fresh logical value, with no mutation of either operand.
    max has arith.maximumf semantics (NaNs propagate, +0 is greater than -0).
  }];
  let arguments = (ins FriskGraph_FloatValue:$lhs, FriskGraph_FloatValue:$rhs);
  let results = (outs FriskGraph_FloatTile:$result);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}
def FriskGraph_AddOp : FriskGraph_BinaryOp<"add">;
def FriskGraph_SubOp : FriskGraph_BinaryOp<"sub">;
def FriskGraph_MulOp : FriskGraph_BinaryOp<"mul">;
def FriskGraph_DivOp : FriskGraph_BinaryOp<"div">;
def FriskGraph_MaxOp : FriskGraph_BinaryOp<"max">;

def FriskGraph_Exp2Op : FriskGraph_Op<"exp2", [Pure, SameOperandsAndResultType]> {
  let summary = "Compute elementwise base-two exponential of a tile";
  let arguments = (ins FriskGraph_FloatTile:$input);
  let results = (outs FriskGraph_FloatTile:$result);
  let assemblyFormat = "$input attr-dict `:` type($result)";
}

def FriskGraph_ReduceOp : FriskGraph_Op<"reduce", [Pure]> {
  let summary = "Reduce a tile axis while retaining the dimension";
  let description = [{
    axis is 0 or 1 and kind is "max" or "add". The result has the same element
    type, with the reduced extent replaced by one. max propagates NaNs as
    arith.maximumf does. Lowering selects a reduction tree; addition is not
    promised to follow sequential floating-point element order.
  }];
  let arguments = (ins FriskGraph_FloatTile:$input, I64Attr:$axis, StrAttr:$kind);
  let results = (outs FriskGraph_FloatTile:$result);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def FriskGraph_GemmOp : FriskGraph_Op<"gemm", [Pure]> {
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
  let arguments = (ins FriskGraph_FloatTile:$lhs, FriskGraph_FloatTile:$rhs,
      FriskGraph_FloatTile:$accumulator,
      DefaultValuedAttr<BoolAttr, "false">:$transA,
      DefaultValuedAttr<BoolAttr, "false">:$transB);
  let results = (outs FriskGraph_FloatTile:$result);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

// Retain zero-accumulator shorthand for existing graph producers.
def FriskGraph_MatmulOp : FriskGraph_Op<"matmul", [Pure]> {
  let summary = "Zero-accumulator matrix multiplication of two tiles";
  let description = [{
    Equivalent to gemm(lhs, rhs, full(0), transA=false, transB=false), with
    result-typed accumulation. Shape and precision rules match gemm. New DSL
    code uses gemm to make the accumulator explicit.
  }];
  let arguments = (ins FriskGraph_FloatTile:$lhs, FriskGraph_FloatTile:$rhs);
  let results = (outs FriskGraph_FloatTile:$result);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def FriskGraph_OnlineSoftmaxOp : FriskGraph_Op<"online_softmax", [Pure]> {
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
    frisk.online_softmax="exp2-v1" and the seven frisk.softmax_role values:
    running_max, score_shift, rescale_exponent, rescale, scale_sum, weights,
    scale_output. Shared reduction buffers and vector loop state are hidden.
  }];
  let arguments = (ins FriskGraph_F32Tile:$scores,
      FriskGraph_F32Tile:$prev_sum, FriskGraph_F32Tile:$prev_max,
      FriskGraph_F32Tile:$prev_acc,
      DefaultValuedAttr<I64Attr, "1">:$axis,
      DefaultValuedAttr<StrAttr, "\"exp2-v1\"">:$exp_mode);
  let results = (outs FriskGraph_F32Tile:$weights, FriskGraph_F32Tile:$next_sum,
      FriskGraph_F32Tile:$next_max, FriskGraph_F32Tile:$scaled_acc);
  let hasVerifier = 1;
  let assemblyFormat = "operands attr-dict `:` functional-type(operands, results)";
}

def FriskGraph_MemMaskOp : FriskGraph_Op<"mem_mask", [Pure]> {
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
  let results = (outs FriskGraph_MaskTile:$result);
  let assemblyFormat = "`(` $row_origin `,` $col_origin `,` $row_limit `,` $col_limit `)` attr-dict `:` type($result)";
}

def FriskGraph_MaskYieldOp : FriskGraph_Op<"mask_yield", [
    Pure, Terminator, HasParent<"MaskOp">]> {
  let summary = "Yield one scalar additive score-mask element";
  let arguments = (ins AnyFloat:$value);
  let assemblyFormat = "$value attr-dict `:` type($value)";
}

def FriskGraph_MaskOp : FriskGraph_Op<"mask", [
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
  let results = (outs FriskGraph_FloatTile:$result);
  let regions = (region SizedRegion<1>:$body);
  let hasRegionVerifier = 1;
  let assemblyFormat = "`(` $row_start `,` $col_start `)` $body attr-dict `:` type($result)";
}

def FriskGraph_LoadOp : FriskGraph_Op<"load", [AttrSizedOperandSegments]> {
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
  let arguments = (ins Arg<FriskGraph_Buffer, "storage to read", [MemRead]>:$source,
      Variadic<Index>:$starts, Optional<FriskGraph_MaskTile>:$mask,
      Optional<AnyFloat>:$other);
  let results = (outs FriskGraph_FloatTile:$result);
  let hasVerifier = 1;
  let assemblyFormat = "$source `[` $starts `]` (`mask` $mask^ `:` type($mask))? (`other` $other^ `:` type($other))? attr-dict `:` type($source) `->` type($result)";
}

def FriskGraph_StoreOp : FriskGraph_Op<"store", [AttrSizedOperandSegments]> {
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
  let arguments = (ins FriskGraph_FloatTile:$value,
      Arg<FriskGraph_Buffer, "storage to write", [MemWrite]>:$destination,
      Variadic<Index>:$starts, Optional<FriskGraph_MaskTile>:$mask);
  let hasVerifier = 1;
  let assemblyFormat = "$value `,` $destination `[` $starts `]` (`mask` $mask^ `:` type($mask))? attr-dict `:` type($value) `,` type($destination)";
}

def FriskGraph_AllocShmOp : FriskGraph_Op<"alloc_shm"> {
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
  let results = (outs Res<FriskGraph_SharedMemRef,
      "new block-local shared storage", [MemAlloc]>:$result);
  let hasVerifier = 1;
  let assemblyFormat = "attr-dict `:` type($result)";
}

#endif // FRISK_GRAPH_OPS
