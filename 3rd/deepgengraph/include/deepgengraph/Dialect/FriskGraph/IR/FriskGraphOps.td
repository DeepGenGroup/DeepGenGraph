#ifndef FRISK_GRAPH_OPS
#define FRISK_GRAPH_OPS

include "deepgengraph/Dialect/Frisk/IR/FriskDialect.td"
include "deepgengraph/Dialect/Frisk/IR/FriskEnums.td"
include "deepgengraph/Dialect/Frisk/IR/FriskAttributes.td"
include "deepgengraph/Dialect/Frisk/IR/FriskTypes.td"
include "deepgengraph/Dialect/Frisk/IR/FriskInterfaces.td"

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
class FriskGraph_Op<string mnemonic, list<Trait> traits = []> :
  Op<Frisk_Dialect, mnemonic, !listconcat(traits, [Frisk_ExecutionOpInterface])>;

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

#endif // FRISK_GRAPH_OPS
