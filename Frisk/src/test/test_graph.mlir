// Causal FlashAttention graph, matching causal.input.mlir's tiled kernel.
// B=1, H=32, S=4096, D=128; BM=128, BN=128; Q/K/V/O are f16.
// Global storage order is BHSD [1,32,4096,128].
// Each (batch, head, query-block) owns an independent [BM,D] output tile.
// Grid (x,y,z) = (32,32,1): query-block, head, batch.
// This function describes one logical GPU block, which writes only its O tile.
// The caller provides Q/K/V/O in global memory (space 1); O must not alias inputs.
// memref.subview selects storage without copying; friskgraph.load/store transfer
// whole views between storage and tensor values. Tensors have no fixed physical
// placement and loaded tensors are snapshots, not aliases of their source.
// alloc_shm creates block-local storage (space 3), reused across loop iterations.
// Lowering supplies thread distribution and any required shared-memory barriers
// to preserve these synchronous, block-level operations and buffer reuse.
//
// FriskGraphOps.td is not yet registered by the project's Frisk build.
// Generic syntax preserves its op names, operands, attributes and result types.
// Syntax/standard-op verification (FriskGraph custom verifiers are not run):
//   mlir-opt --allow-unregistered-dialect test_graph.mlir -o /dev/null

module {
  func.func @Attn_p2(
      %Q: memref<1x32x4096x128xf16, 1>,
      %K: memref<1x32x4096x128xf16, 1>,
      %V: memref<1x32x4096x128xf16, 1>,
      %O: memref<1x32x4096x128xf16, 1>) {
    %c0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
    %neg_inf = arith.constant 0xFF800000 : f32
    %zero = arith.constant 0.0 : f32

    // Reference scale: log2(e) / 11.3125, where 11.3125 approximates sqrt(128).
    // Round to f16 before scaling Q, as in the reference's device kernel;
    // softmax therefore uses exp2. The untiled @Attn divides QK by 11.3125
    // in f32, so its rounding path differs and bitwise equivalence is not assumed.
    %scale_f32 = arith.constant 0.127531052 : f32
    %scale_f16 = arith.truncf %scale_f32 : f32 to f16
    %scale = tensor.splat %scale_f16 : tensor<128x128xf16>
    %bx = gpu.block_id x {range = 32 : index}
    %by = gpu.block_id y {range = 32 : index}
    %bz = gpu.block_id z {range = 1 : index}

    %q_start = arith.muli %bx, %c128 : index
    %key_end = arith.addi %q_start, %c128 : index
    %q_view = memref.subview %Q[%bz, %by, %q_start, 0]
        [1, 1, 128, 128] [1, 1, 1, 1]
        : memref<1x32x4096x128xf16, 1>
          to memref<128x128xf16, strided<[128, 1], offset: ?>, 1>
    %q_tile = "friskgraph.load"(%q_view)
        : (memref<128x128xf16, strided<[128, 1], offset: ?>, 1>)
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

    // Visit keys [0, q_start+BM), skipping wholly future K/V blocks.
    // The diagonal block still needs an elementwise causal mask.
    %attention:3 = scf.for %n = %c0 to %key_end step %c128
        iter_args(%acc = %init_acc, %row_max = %init_max, %row_sum = %init_sum)
        -> (tensor<128x128xf32>, tensor<128xf32>, tensor<128xf32>) {
      %k_view = memref.subview %K[%bz, %by, %n, 0]
          [1, 1, 128, 128] [1, 1, 1, 1]
          : memref<1x32x4096x128xf16, 1>
            to memref<128x128xf16, strided<[128, 1], offset: ?>, 1>
      %v_view = memref.subview %V[%bz, %by, %n, 0]
          [1, 1, 128, 128] [1, 1, 1, 1]
          : memref<1x32x4096x128xf16, 1>
            to memref<128x128xf16, strided<[128, 1], offset: ?>, 1>

      // Global -> tensor value -> shared storage. A lowering may fuse each
      // load/store pair into a copy while preserving the graph's ordering.
      %k_global = "friskgraph.load"(%k_view)
          : (memref<128x128xf16, strided<[128, 1], offset: ?>, 1>)
            -> tensor<128x128xf16>
      %v_global = "friskgraph.load"(%v_view)
          : (memref<128x128xf16, strided<[128, 1], offset: ?>, 1>)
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

      // mask[i,j] = -inf if global_key > global_query, otherwise zero.
      %mask = tensor.generate {
      ^bb0(%i: index, %j: index):
        %qi = arith.addi %q_start, %i : index
        %kj = arith.addi %n, %j : index
        %future = arith.cmpi ugt, %kj, %qi : index
        %mask_value = arith.select %future, %neg_inf, %zero : f32
        tensor.yield %mask_value : f32
      } : tensor<128x128xf32>
      %masked_scores = arith.addf %scores, %mask : tensor<128x128xf32>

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
    // Write only this block's tile; all other O elements are untouched.
    %o_view = memref.subview %O[%bz, %by, %q_start, 0]
        [1, 1, 128, 128] [1, 1, 1, 1]
        : memref<1x32x4096x128xf16, 1>
          to memref<128x128xf16, strided<[128, 1], offset: ?>, 1>
    "friskgraph.store"(%o_tile, %o_view)
        : (tensor<128x128xf16>,
           memref<128x128xf16, strided<[128, 1], offset: ?>, 1>) -> ()
    return
  }
}
