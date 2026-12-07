// Graph-level counterpart of blockIR_causal_dynshape.dsl.py.
// Buffer ABI/layout stays explicit; computation and loop state use tile values.
// Launch: grid=(ceildiv(qLen,128),32,1), block=(256,1,1); lengths > 0.
// This fixture verifies graph semantics/types, not Graph-to-BlockIR lowering.
module {
  func.func @Attn_p2(
      %Q: memref<1x32x?x128xf16, strided<[?, ?, 128, 1]>, 1> {frisk.shared_role = "q"},
      %K: memref<1x32x128x?xf16, strided<[?, ?, 1, 128]>, 1> {frisk.shared_role = "k"},
      %V: memref<1x32x?x128xf16, strided<[?, ?, 128, 1]>, 1> {frisk.shared_role = "v"},
      %O: memref<1x32x?x128xf16, strided<[?, ?, 128, 1]>, 1>,
      %qLen: index, %kvLen: index)
      attributes {frisk.query_tile = 128 : i64,
                  frisk.seq_len_args = array<i64: 4, 5, 5, 4>,
                  frisk.attention_tiles = array<i64: 32, 32>,
                  frisk.block_warps = array<i64: 4, 1>, thread_num = 256 : i32} {
    %bz = gpu.block_id z
    %by = gpu.block_id y
    %bx = gpu.block_id x
    %tx = gpu.thread_id x
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c128 = arith.constant 128 : index
    %zero = arith.constant 0.0 : f32
    %zero_half = arith.constant 0.0 : f16
    %neg_inf = arith.constant 0xFF800000 : f32
    %scale32 = arith.constant 0.127531052 : f32
    %scale = friskgraph.cast %scale32 : (f32) -> f16
    %q0 = arith.muli %bx, %c128 : index
    %q_mask = friskgraph.mem_mask(%q0, %c0, %qLen, %c128) : tensor<128x128xi1>
    %acc_init = friskgraph.full %zero : (f32) -> tensor<128x128xf32>
    %l_init = friskgraph.full %zero : (f32) -> tensor<128x1xf32>
    %m_init = friskgraph.full %neg_inf : (f32) -> tensor<128x1xf32>
    %state:3 = affine.for %kv0 = 0 to min affine_map<()[s0, s1, s2] -> (s0 * 128 + 128, s1, s2)>()[%bx, %qLen, %kvLen] step 128
        iter_args(%acc = %acc_init, %l = %l_init, %m = %m_init)
        -> (tensor<128x128xf32>, tensor<128x1xf32>, tensor<128x1xf32>) {
      %k_mask = friskgraph.mem_mask(%c0, %kv0, %c128, %kvLen) : tensor<128x128xi1>
      %v_mask = friskgraph.mem_mask(%kv0, %c0, %kvLen, %c128) : tensor<128x128xi1>
      %q = friskgraph.load %Q[%bz, %by, %q0, %c0] mask %q_mask : tensor<128x128xi1> other %zero_half : f16
          : memref<1x32x?x128xf16, strided<[?, ?, 128, 1]>, 1> -> tensor<128x128xf16>
      %k = friskgraph.load %K[%bz, %by, %c0, %kv0] mask %k_mask : tensor<128x128xi1> other %zero_half : f16
          : memref<1x32x128x?xf16, strided<[?, ?, 1, 128]>, 1> -> tensor<128x128xf16>
      %q_scaled = friskgraph.mul %q, %scale : (tensor<128x128xf16>, f16) -> tensor<128x128xf16>
      %score_zero = friskgraph.full %zero : (f32) -> tensor<128x128xf32>
      %qk = friskgraph.gemm %q_scaled, %k, %score_zero
          : (tensor<128x128xf16>, tensor<128x128xf16>, tensor<128x128xf32>) -> tensor<128x128xf32>
      %bias = friskgraph.mask(%q0, %kv0) {
      ^bb0(%qi: index, %kj: index):
        %next_q = arith.addi %qi, %c1 : index
        %future = arith.cmpi ule, %next_q, %kj : index
        %tail = arith.cmpi uge, %kj, %kvLen : index
        %masked = arith.ori %future, %tail : i1
        %value = scf.if %masked -> (f32) {
          scf.yield %neg_inf : f32
        } else {
          scf.yield %zero : f32
        }
        friskgraph.mask_yield %value : f32
      } : tensor<128x128xf32>
      %scores = friskgraph.add %qk, %bias : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
      %softmax:4 = friskgraph.online_softmax %scores, %l, %m, %acc
          : (tensor<128x128xf32>, tensor<128x1xf32>, tensor<128x1xf32>, tensor<128x128xf32>)
          -> (tensor<128x128xf32>, tensor<128x1xf32>, tensor<128x1xf32>, tensor<128x128xf32>)
      %p_half = friskgraph.cast %softmax#0 : (tensor<128x128xf32>) -> tensor<128x128xf16>
      %v = friskgraph.load %V[%bz, %by, %kv0, %c0] mask %v_mask : tensor<128x128xi1> other %zero_half : f16
          : memref<1x32x?x128xf16, strided<[?, ?, 128, 1]>, 1> -> tensor<128x128xf16>
      %pv = friskgraph.gemm %p_half, %v, %score_zero
          : (tensor<128x128xf16>, tensor<128x128xf16>, tensor<128x128xf32>) -> tensor<128x128xf32>
      %acc_new = friskgraph.add %softmax#3, %pv : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>
      affine.yield %acc_new, %softmax#1, %softmax#2 : tensor<128x128xf32>, tensor<128x1xf32>, tensor<128x1xf32>
    }
    %result = friskgraph.div %state#0, %state#1 : (tensor<128x128xf32>, tensor<128x1xf32>) -> tensor<128x128xf32>
    %result_half = friskgraph.cast %result : (tensor<128x128xf32>) -> tensor<128x128xf16>
    friskgraph.store %result_half, %O[%bz, %by, %q0, %c0] mask %q_mask : tensor<128x128xi1>
        : tensor<128x128xf16>, memref<1x32x?x128xf16, strided<[?, ?, 128, 1]>, 1>
    return
  }
}
