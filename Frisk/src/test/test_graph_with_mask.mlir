// Causal FlashAttention with boundary-masked global memory accesses.
// B=1, H=32, S=4200, D=128; BM=BN=128; Q/K/V/O are f16.
// BHSD storage [1,32,4200,128]; launch grid (x,y,z) MUST be (33,32,1).
// 4200 = 32*128 + 104: the final tile starts at 4096 and has 24 padded rows.
// Each invocation describes one logical GPU block. O must not alias Q/K/V.
// Assume finite inputs and finite score products, as required by online_softmax.
//
// PROPOSED MASKED-IO CONTRACT (not implemented in FriskGraphOps.td yet):
//   mem_mask(row_origin, col_origin, row_limit, col_limit)
//     -> tensor<MxNxi1>
//   is a pure predicate constructor, with no memory access. Its result shape
//   specifies the logical tile; mask[i,j] is true exactly when
//     0 <= row_origin+i < row_limit && 0 <= col_origin+j < col_limit.
//   This example uses nonnegative origins, unit steps and a valid batch/head.
//
//   load(view, mask, other) -> tensor<MxN x element_type>
//   reads view[i,j] ONLY when mask[i,j] is true; otherwise returns scalar other.
//   store(value, view, mask) writes view[i,j] ONLY when mask[i,j] is true.
//   False lanes must not perform a memory access (an unconditional read followed
//   by select is NOT equivalent). Every true lane must be within view bounds.
//   Mask and value/result shapes match; view has the same rank and element type
//   but may have smaller extents. Mask coordinates are local to the view.
//   Masked load retains snapshot semantics and a read effect; masked store has
//   a write effect. These are proposed extensions of the existing load/store.
//
// All memref.subviews below are themselves in bounds: tail views have 104 rows,
// not 128. Masked loads expand them to fixed 128-row tensors with zero padding;
// the masked output store writes only 104 rows. No padded allocation is assumed.
// Shared buffers are full-sized and fully initialized, so their IO is unmasked.
// Memory masks protect IO; a separate score mask excludes padded keys from
// softmax and enforces causality. Invalid query rows are dummy computations:
// do not mask their entire score row to -inf, which would violate online_softmax's
// finite-next_max precondition. They have finite state and are never stored.
// Lowering must supply thread distribution, visibility and buffer-reuse barriers.
//
// FriskGraph is unregistered; this is an IR interface example, not an executable
// masked-IO implementation. Standard-op/syntax verification only:
//   mlir-opt --allow-unregistered-dialect test_graph_with_mask.mlir -o /dev/null

module {
  func.func @Attn_p2_with_mask(
      %Q: memref<1x32x4200x128xf16, 1>,
      %K: memref<1x32x4200x128xf16, 1>,
      %V: memref<1x32x4200x128xf16, 1>,
      %O: memref<1x32x4200x128xf16, 1>) {
    %c0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
    %seq_len = arith.constant 4200 : index
    %zero_f16 = arith.constant 0.0 : f16
    %neg_inf = arith.constant 0xFF800000 : f32
    %zero = arith.constant 0.0 : f32

    // Reference scale: log2(e) / 11.3125, where 11.3125 approximates sqrt(128).
    // Round to f16 before scaling Q, as in the reference's device kernel;
    // softmax therefore uses exp2. The untiled @Attn divides QK by 11.3125
    // in f32, so its rounding path differs and bitwise equivalence is not assumed.
    %scale_f32 = arith.constant 0.127531052 : f32
    %scale_f16 = arith.truncf %scale_f32 : f32 to f16
    %scale = tensor.splat %scale_f16 : tensor<128x128xf16>
    %bx = gpu.block_id x upper_bound 33
    %by = gpu.block_id y upper_bound 32
    %bz = gpu.block_id z upper_bound 1

    %q_start = arith.muli %bx, %c128 : index
    %q_block_end = arith.addi %q_start, %c128 : index
    %key_end = arith.minui %q_block_end, %seq_len : index
    %q_remaining = arith.subi %seq_len, %q_start : index
    %q_valid = arith.minui %q_remaining, %c128 : index
    // Query/output mask: local rows [0,104) are true in the final block.
    %q_mem_mask = "friskgraph.mem_mask"(%q_start, %c0, %seq_len, %c128)
        : (index, index, index, index) -> tensor<128x128xi1>
    %q_view = memref.subview %Q[%bz, %by, %q_start, 0]
        [1, 1, %q_valid, 128] [1, 1, 1, 1]
        : memref<1x32x4200x128xf16, 1>
          to memref<?x128xf16, strided<[128, 1], offset: ?>, 1>
    %q_tile = "friskgraph.load"(%q_view, %q_mem_mask, %zero_f16)
        : (memref<?x128xf16, strided<[128, 1], offset: ?>, 1>,
           tensor<128x128xi1>, f16)
          -> tensor<128x128xf16>
    %q_scaled = arith.mulf %q_tile, %scale : tensor<128x128xf16>

    // Two independent 32 KiB shared buffers, allocated once per block.
    // Allocation does not initialize memory; every iteration stores before load.
    %k_shm = "friskgraph.alloc_shm"() : () -> memref<128x128xf16, 3>
    %v_shm = "friskgraph.alloc_shm"() : () -> memref<128x128xf16, 3>

    // FriskGraph online_softmax uses rank-one row state [BM].
    %init_max = tensor.splat %neg_inf : tensor<128xf32>
    %init_sum = tensor.splat %zero : tensor<128xf32>
    %init_acc = tensor.splat %zero : tensor<128x128xf32>

    // Visit keys [0, min(q_start+BM,4200)). In the final query block,
    // n=4096 is the last iteration: 104 real keys and 24 zero-padded keys.
    // The diagonal block still needs an elementwise causal mask.
    %attention:3 = scf.for %n = %c0 to %key_end step %c128
        iter_args(%acc = %init_acc, %row_max = %init_max, %row_sum = %init_sum)
        -> (tensor<128x128xf32>, tensor<128xf32>, tensor<128xf32>) {
      %kv_remaining = arith.subi %seq_len, %n : index
      %kv_valid = arith.minui %kv_remaining, %c128 : index
      %kv_mem_mask = "friskgraph.mem_mask"(%n, %c0, %seq_len, %c128)
          : (index, index, index, index) -> tensor<128x128xi1>
      %k_view = memref.subview %K[%bz, %by, %n, 0]
          [1, 1, %kv_valid, 128] [1, 1, 1, 1]
          : memref<1x32x4200x128xf16, 1>
            to memref<?x128xf16, strided<[128, 1], offset: ?>, 1>
      %v_view = memref.subview %V[%bz, %by, %n, 0]
          [1, 1, %kv_valid, 128] [1, 1, 1, 1]
          : memref<1x32x4200x128xf16, 1>
            to memref<?x128xf16, strided<[128, 1], offset: ?>, 1>

      // Global -> tensor value -> shared storage. A lowering may fuse each
      // load/store pair into a copy while preserving the graph's ordering.
      %k_global = "friskgraph.load"(%k_view, %kv_mem_mask, %zero_f16)
          : (memref<?x128xf16, strided<[128, 1], offset: ?>, 1>,
             tensor<128x128xi1>, f16)
            -> tensor<128x128xf16>
      %v_global = "friskgraph.load"(%v_view, %kv_mem_mask, %zero_f16)
          : (memref<?x128xf16, strided<[128, 1], offset: ?>, 1>,
             tensor<128x128xi1>, f16)
            -> tensor<128x128xf16>
      "friskgraph.store"(%k_global, %k_shm)
          : (tensor<128x128xf16>, memref<128x128xf16, 3>) -> ()
      "friskgraph.store"(%v_global, %v_shm)
          : (tensor<128x128xf16>, memref<128x128xf16, 3>) -> ()
      %k_tile = "friskgraph.load"(%k_shm)
          : (memref<128x128xf16, 3>) -> tensor<128x128xf16>
      %v_tile = "friskgraph.load"(%v_shm)
          : (memref<128x128xf16, 3>) -> tensor<128x128xf16>

      %k_t_empty = tensor.empty() : tensor<128x128xf16>
      %k_tile_t = linalg.transpose ins(%k_tile : tensor<128x128xf16>)
          outs(%k_t_empty : tensor<128x128xf16>) permutation = [1, 0]

      // S = (Q * scale) @ K^T, with f32 accumulation.
      %scores = "friskgraph.matmul"(%q_scaled, %k_tile_t)
          : (tensor<128x128xf16>, tensor<128x128xf16>) -> tensor<128x128xf32>

      // Zero-padded K would otherwise produce a finite score and contribute to
      // the denominator. Exclude keys >=4200 independently of the memory mask.
      // Padded query rows (qi>=4200) may attend to real keys as dummy rows;
      // every row sees key 0 in the first iteration, avoiding all-masked state.
      %score_mask = tensor.generate {
      ^bb0(%i: index, %j: index):
        %qi = arith.addi %q_start, %i : index
        %kj = arith.addi %n, %j : index
        %future = arith.cmpi ugt, %kj, %qi : index
        %key_oob = arith.cmpi uge, %kj, %seq_len : index
        %excluded = arith.ori %future, %key_oob : i1
        %mask_value = arith.select %excluded, %neg_inf, %zero : f32
        tensor.yield %mask_value : f32
      } : tensor<128x128xf32>
      %masked_scores = arith.addf %scores, %score_mask : tensor<128x128xf32>

      // m' = max(m, rowmax(S)); alpha = exp2(m-m'); P = exp2(S-m').
      // l' = alpha*l + rowsum(P). P is unnormalized.
      %next_max, %next_sum, %weights, %rescale =
          "friskgraph.online_softmax"(%masked_scores, %row_max, %row_sum)
          {exp_base = "2"}
          : (tensor<128x128xf32>, tensor<128xf32>, tensor<128xf32>)
            -> (tensor<128xf32>, tensor<128xf32>, tensor<128x128xf32>, tensor<128xf32>)

      // A' = alpha[:,None]*A + f16(P) @ V, accumulating in f32.
      %rescale_empty = tensor.empty() : tensor<128x128xf32>
      %rescale_2d = linalg.broadcast ins(%rescale : tensor<128xf32>)
          outs(%rescale_empty : tensor<128x128xf32>) dimensions = [1]
      %scaled_acc = arith.mulf %acc, %rescale_2d : tensor<128x128xf32>
      %p = arith.truncf %weights : tensor<128x128xf32> to tensor<128x128xf16>
      %pv = "friskgraph.matmul"(%p, %v_tile)
          : (tensor<128x128xf16>, tensor<128x128xf16>) -> tensor<128x128xf32>
      %next_acc = arith.addf %scaled_acc, %pv : tensor<128x128xf32>
      scf.yield %next_acc, %next_max, %next_sum
          : tensor<128x128xf32>, tensor<128xf32>, tensor<128xf32>
    }

    // Normalize only once, after all visible K/V tiles have been processed.
    %sum_empty = tensor.empty() : tensor<128x128xf32>
    %sum_2d = linalg.broadcast ins(%attention#2 : tensor<128xf32>)
        outs(%sum_empty : tensor<128x128xf32>) dimensions = [1]
    %normalized = arith.divf %attention#0, %sum_2d : tensor<128x128xf32>
    %o_tile = arith.truncf %normalized : tensor<128x128xf32> to tensor<128x128xf16>
    // Reuse the query mask for O. Final block: write rows 4096..4199 only;
    // local rows 104..127 are discarded without computing a memory access.
    %o_view = memref.subview %O[%bz, %by, %q_start, 0]
        [1, 1, %q_valid, 128] [1, 1, 1, 1]
        : memref<1x32x4200x128xf16, 1>
          to memref<?x128xf16, strided<[128, 1], offset: ?>, 1>
    "friskgraph.store"(%o_tile, %o_view, %q_mem_mask)
        : (tensor<128x128xf16>,
           memref<?x128xf16, strided<[128, 1], offset: ?>, 1>,
           tensor<128x128xi1>) -> ()
    return
  }
}
