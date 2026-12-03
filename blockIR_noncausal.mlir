// ---------- after createConvertFriskToBasePass ---------
module {
  func.func @Attn_p2(%arg0: memref<1x32x4096x128xf16, strided<[16777216, 524288, 128, 1]>, 1> {frisk.shared_role = "q"}, %arg1: memref<1x32x128x4096xf16, strided<[16777216, 524288, 1, 128]>, 1> {frisk.shared_role = "k"}, %arg2: memref<1x32x4096x128xf16, strided<[16777216, 524288, 128, 1]>, 1> {frisk.shared_role = "v"}, %arg3: memref<1x32x4096x128xf16, strided<[16777216, 524288, 128, 1]>, 1>) attributes {frisk.block_warps = array<i64: 4, 1>, thread_num = 256 : i32} {
    %block_id_z = gpu.block_id z {range = 1 : index}
    %block_id_y = gpu.block_id y {range = 32 : index}
    %block_id_x = gpu.block_id x {range = 32 : index}
    %thread_id_x = gpu.thread_id x {range = 256 : index}
    %mem_c0 = arith.constant 0 : index
    %mem_c128 = arith.constant 128 : index
    %mem_seq_len = arith.constant 4096 : index
    %mem_zero = arith.constant 0.0 : f16
    %score_zero = arith.constant 0.0 : f32
    %q_start = arith.muli %block_id_x, %mem_c128 : index
    // Q/O share a validity tensor; each IO explicitly consumes its mask.
    %q_mem_mask = frisk.mem_mask(%q_start, %mem_c0, %mem_seq_len, %mem_c128) : tensor<128x128xi1>
    %cst = arith.constant 0.127531052 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %0 = frisk.cast %cst : f32 -> f16
    %1 = frisk.zero {initIdx = 0 : index} : memref<128x128xf32>
    %2 = frisk.zero {initIdx = 1 : index} : memref<128x1xf32>
    %3 = frisk.add %2, %cst_0 : memref<128x1xf32>, f32 -> memref<128x1xf32>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<128x128xf32>
    %cst_2 = arith.constant dense<0.000000e+00> : vector<128x1xf32>
    %4 = frisk.cast %3 : memref<128x1xf32> -> vector<128x1xf32>
    %5:3 = affine.for %arg4 = 0 to 4096 step 128 iter_args(%arg5 = %cst_1, %arg6 = %cst_2, %arg7 = %4) -> (vector<128x128xf32>, vector<128x1xf32>, vector<128x1xf32>) {
      // K is logically D x S here, so its mask axes are transposed relative to V.
      %k_mem_mask = frisk.mem_mask(%mem_c0, %arg4, %mem_c128, %mem_seq_len) : tensor<128x128xi1>
      %v_mem_mask = frisk.mem_mask(%arg4, %mem_c0, %mem_seq_len, %mem_c128) : tensor<128x128xi1>
      %8 = frisk.alloc_buffer {scope = "shared", alignment = 16} -> memref<128x128xf16, 3>
      %9 = frisk.alloc_buffer {scope = "shared", alignment = 16} -> memref<128x128xf16, 3>
      %10 = frisk.buffer_view %arg0[0, (%block_id_z * 32 + %block_id_y + (%block_id_x * 16384) floordiv 524288) mod 32, (%block_id_x * 128) mod 4096, 0], ranges = [128, 128] : memref<1x32x4096x128xf16, strided<[16777216, 524288, 128, 1]>, 1> -> memref<128x128xf16, 1>
      frisk.copy %10 to %8 [affine_map<() -> (2)>] mask %q_mem_mask : tensor<128x128xi1> other %mem_zero : memref<128x128xf16, 1>, memref<128x128xf16, 3>
      %11 = frisk.buffer_view %arg1[0, (%block_id_z * 32 + %block_id_y + %arg4 floordiv 524288) mod 32, (%arg4 floordiv 4096) mod 128, %arg4 mod 4096], ranges = [128, 128] : memref<1x32x128x4096xf16, strided<[16777216, 524288, 1, 128]>, 1> -> memref<128x128xf16, 1>
      frisk.copy %11 to %9 [affine_map<() -> (2)>] mask %k_mem_mask : tensor<128x128xi1> other %mem_zero : memref<128x128xf16, 1>, memref<128x128xf16, 3>
      %12 = frisk.mul %8, %0 : memref<128x128xf16, 3>, f16 -> memref<128x128xf16, 3>
      %13 = frisk.zero : memref<128x128xf32>
      %14 = frisk.gemm(%12, %9, %13) {transA = false, transB = false} : memref<128x128xf16, 3>, memref<128x128xf16, 3>, memref<128x128xf32> -> memref<128x128xf32>
      // Memory padding is zero; exclude padded keys from BOTH softmax
      // numerator and denominator with -inf scores before max/exp2.
      // Do not mask whole padded query rows: their output stores are skipped.
      %score_mask = frisk.mask starts = [%q_start, %arg4], sizes = [128, 128], type = f32 {
      ^bb0(%qi: index, %ki: index):
        %key_oob = arith.cmpi uge, %ki, %mem_seq_len : index
        %score_bias = arith.select %key_oob, %cst_0, %score_zero : f32
        frisk.mask_yield %score_bias : f32
      } : (index, index) -> memref<128x128xf32>
      %masked_scores = frisk.add %14, %score_mask : memref<128x128xf32>, memref<128x128xf32> -> memref<128x128xf32, 3>
      %15 = frisk.alloc_buffer {scope = "shared", alignment = 16} -> memref<128x1xf32, 3>
      %16 = frisk.cast %masked_scores : memref<128x128xf32, 3> -> memref<128x128xf32, 3>
      frisk.reduce %16, %15 {dim = 1 : i64, kind = "max"} : memref<128x128xf32, 3>, memref<128x1xf32, 3>
      %17 = frisk.max %15, %arg7 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "running_max"} : memref<128x1xf32, 3>, vector<128x1xf32> -> memref<128x1xf32, 3>
      %18 = frisk.sub %masked_scores, %17 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "score_shift"} : memref<128x128xf32, 3>, memref<128x1xf32, 3> -> memref<128x128xf32>
      %19 = frisk.sub %arg7, %17 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "rescale_exponent"} : vector<128x1xf32>, memref<128x1xf32, 3> -> memref<128x1xf32>
      %20 = frisk.exp2 %19 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "rescale"} : memref<128x1xf32> -> memref<128x1xf32>
      %21 = frisk.mul %arg6, %20 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "scale_sum"} : vector<128x1xf32>, memref<128x1xf32> -> memref<128x1xf32>
      %22 = frisk.exp2 %18 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "weights"} : memref<128x128xf32> -> memref<128x128xf32>
      %23 = frisk.alloc_buffer {scope = "shared", alignment = 16} -> memref<128x1xf32, 3>
      %24 = frisk.cast %22 : memref<128x128xf32> -> memref<128x128xf32, 3>
      frisk.reduce %24, %23 {dim = 1 : i64, kind = "add"} : memref<128x128xf32, 3>, memref<128x1xf32, 3>
      %25 = frisk.add %23, %21 : memref<128x1xf32, 3>, memref<128x1xf32> -> memref<128x1xf32, 3>
      %26 = frisk.cast %22 : memref<128x128xf32> -> memref<128x128xf16, 3>
      %27 = frisk.alloc_buffer {scope = "shared", alignment = 16} -> memref<128x128xf16, 3>
      %28 = frisk.buffer_view %arg2[0, (%block_id_z * 32 + %block_id_y + (%arg4 * 128) floordiv 524288) mod 32, %arg4 mod 4096, 0], ranges = [128, 128] : memref<1x32x4096x128xf16, strided<[16777216, 524288, 128, 1]>, 1> -> memref<128x128xf16, 1>
      frisk.copy %28 to %27 [affine_map<() -> (2)>] mask %v_mem_mask : tensor<128x128xi1> other %mem_zero : memref<128x128xf16, 1>, memref<128x128xf16, 3>
      %29 = frisk.zero : memref<128x128xf32>
      %30 = frisk.gemm(%26, %27, %29) {transA = false, transB = false} : memref<128x128xf16, 3>, memref<128x128xf16, 3>, memref<128x128xf32> -> memref<128x128xf32>
      %31 = frisk.mul %arg5, %20 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "scale_output"} : vector<128x128xf32>, memref<128x1xf32> -> memref<128x128xf32>
      %32 = frisk.add %31, %30 : memref<128x128xf32>, memref<128x128xf32> -> memref<128x128xf32>
      frisk.copy %32 to %arg5 [affine_map<() -> (2)>] : memref<128x128xf32>, vector<128x128xf32>
      frisk.copy %25 to %arg6 [affine_map<() -> (2)>] : memref<128x1xf32, 3>, vector<128x1xf32>
      frisk.copy %17 to %arg7 [affine_map<() -> (2)>] : memref<128x1xf32, 3>, vector<128x1xf32>
      affine.yield %arg5, %arg6, %arg7 : vector<128x128xf32>, vector<128x1xf32>, vector<128x1xf32>
    } {local_yield_transformed = true}
    %6 = frisk.div %5#0, %5#1 : vector<128x128xf32>, vector<128x1xf32> -> memref<128x128xf32>
    %7 = frisk.cast %6 : memref<128x128xf32> -> memref<128x128xf16, 3>
    frisk.copy %7 to %arg3 at (%block_id_x, %block_id_y, %block_id_z) [affine_map<(d0, d1, d2) -> (0, (d2 * 32 + d1 + (d0 * 16384) floordiv 524288) mod 32, (d0 * 128) mod 4096, 0)>] mask %q_mem_mask : tensor<128x128xi1> : memref<128x128xf16, 3>, memref<1x32x4096x128xf16, strided<[16777216, 524288, 128, 1]>, 1>
    return
  }
}
