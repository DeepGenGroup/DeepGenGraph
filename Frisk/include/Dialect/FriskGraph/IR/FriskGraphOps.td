#ifndef FRISK_GRAPH_OPS
#define FRISK_GRAPH_OPS

include "Dialect/FriskGraph/IR/FriskGraphDialect.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

// Op Base
class FriskGraph_Op<string mnemonic, list<Trait> traits = []> :
  Op<FriskGraph_Dialect, mnemonic, traits>;

def FriskGraph_MatmulOp : FriskGraph_Op<"matmul", [Pure]> {
  let summary = "Matrix multiplication with result-typed accumulation";

  let description = [{
    Computes lhs [M, K] @ rhs [K, N] -> result [M, N], starting
    from a zero accumulator. The operands have the same floating-point
    element type; accumulation uses the result element type. In particular,
    f16 inputs and an f32 result describe the mixed-precision QK and PV
    products in FlashAttention. Transpose is explicit in the input graph.
  }];

  let arguments = (ins
    AnyRankedTensor:$lhs,
    AnyRankedTensor:$rhs
  );

  let results = (outs
    AnyRankedTensor:$result
  );

  let hasVerifier = 1;

  let assemblyFormat =
      "operands attr-dict `:` "
      "functional-type(operands, results)";
}

def FriskGraph_OnlineSoftmaxOp
    : FriskGraph_Op<"online_softmax", [Pure]> {

  let summary =
      "Incrementally update row-wise online softmax state";

  let description = [{
    Computes an online softmax update over a score tile.

    Inputs:
      scores   : [BM, BN]
      prev_max : [BM]
      prev_sum : [BM]

    Outputs:
      next_max : [BM]
      next_sum : [BM]
      weights  : [BM, BN]
      rescale  : [BM]

    The weights are unnormalized exponential weights.
    The rescale factor updates a separate attention
    accumulator.

    All inputs and outputs have the same floating-point element type.
    exp_base is "e" for exp or "2" for exp2. Scores must already include
    scaling and masking; exp2 scores include the log2(e) scale factor.
    For each row, with E(x) = exp(x) or exp2(x):

      next_max = max(prev_max, reduce_max(scores))
      rescale  = E(prev_max - next_max)
      weights  = E(scores - next_max)
      next_sum = prev_sum * rescale + reduce_sum(weights)

    Initialize prev_max to -inf and prev_sum to zero. Each row must have
    a finite next_max (at least one finite current or preceding score).
    The separate output accumulator is updated as
      next_acc = prev_acc * rescale[:, None] + weights @ value_tile
    and normalized by next_sum[:, None] after the final key tile.
  }];

  let arguments = (ins
    AnyRankedTensor:$scores,
    AnyRankedTensor:$prev_max,
    AnyRankedTensor:$prev_sum,
    StrAttr:$exp_base
  );

  let results = (outs
    AnyRankedTensor:$next_max,
    AnyRankedTensor:$next_sum,
    AnyRankedTensor:$weights,
    AnyRankedTensor:$rescale
  );

  let hasVerifier = 1;

  let assemblyFormat =
      "operands attr-dict `:` "
      "functional-type(operands, results)";
}

def FriskGraph_LoadOp : FriskGraph_Op<"load", [
    AllShapesMatch<["source", "result"]>,
    AllElementTypesMatch<["source", "result"]>]> {
  let summary = "Read a memref view into an immutable tensor value";
  let description = [{
    Reads every logical element of source, respecting its offset and strides.
    Use memref.subview to select a tile (and drop unit dimensions) before load;
    load itself does not slice, transpose, broadcast or convert element types.
    Source and result must have identical ranked shapes and element types.
    Dynamic dimensions in the result take their extents from source.

    The result is a snapshot at this point in program order: subsequent stores
    to source or an alias do not change it. Its physical storage is unspecified;
    lowering may eliminate materialization only if snapshot semantics survive.
    This is a memory read, not a pure operation or a bufferization.to_tensor
    alias. All source elements must be in bounds and initialized. There is no
    implicit masking, padding or out-of-bounds handling.
  }];
  let arguments = (ins Arg<AnyMemRef, "storage to read", [MemRead]>:$source);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

def FriskGraph_StoreOp : FriskGraph_Op<"store", [
    AllShapesMatch<["value", "destination"]>,
    AllElementTypesMatch<["value", "destination"]>]> {
  let summary = "Write a tensor value to a memref view";
  let description = [{
    Writes every logical element of value to destination, respecting the
    destination offset and strides. Other elements of the underlying allocation
    are untouched. Destination must be writable and in bounds; its logical
    elements must not overlap each other. Aliases observe the write, but
    previously loaded tensor values remain unchanged.

    Value and destination must have identical ranked shapes and element types;
    corresponding dynamic extents must also be equal at runtime. No implicit
    cast, broadcast, masking or allocation occurs. Use memref.subview to select
    the destination tile. The operation returns no value: memory effects carry
    the mutation, while tensor SSA values continue to describe computation.
  }];
  let arguments = (ins AnyRankedTensor:$value,
      Arg<AnyMemRef, "storage to write", [MemWrite]>:$destination);
  let assemblyFormat =
      "$value `,` $destination attr-dict `:` type($value) `,` type($destination)";
}

// Start with static, contiguous allocations. Views may have arbitrary strides;
// dynamic shared-memory sizing and custom allocation layouts are not modeled.
def FriskGraph_SharedMemRef : ConfinedType<AnyStaticShapeMemRef, [
    CPred<"::llvm::cast<::mlir::MemRefType>($_self).getLayout().isIdentity()">,
    CPred<"::llvm::isa_and_nonnull<::mlir::IntegerAttr>("
          "::llvm::cast<::mlir::MemRefType>($_self).getMemorySpace()) && "
          "::llvm::cast<::mlir::IntegerAttr>("
          "::llvm::cast<::mlir::MemRefType>($_self).getMemorySpace()).getInt() == 3">
  ], "static identity-layout memref in shared memory space 3">;

def FriskGraph_AllocShmOp : FriskGraph_Op<"alloc_shm"> {
  let summary = "Allocate uninitialized storage private to one GPU block";
  let description = [{
    Allocates fresh shared storage with the shape and element type specified by
    the result memref. The initial contents are undefined: each element must be
    written before being loaded. The result has a static shape, identity layout
    and integer memory space 3. Use memref.subview for slices of the allocation.

    The allocation belongs to the enclosing logical GPU block invocation and
    is implicitly reclaimed when that invocation ends. It must not escape that
    invocation or be explicitly freed with memref.dealloc. Each execution of
    alloc_shm produces a distinct allocation; place it outside a loop to reuse
    one buffer across iterations. Lowering may reuse physical storage only
    when doing so preserves lifetimes, aliasing and snapshot semantics.

    This is an allocation effect on the result, not a pure tensor constructor.
    It does not initialize memory, synchronize threads or transfer data.
  }];
  let results = (outs Res<FriskGraph_SharedMemRef,
      "new block-local shared storage", [MemAlloc]>:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

#endif // FRISK_GRAPH_OPS
