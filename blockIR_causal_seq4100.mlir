// ---------- after createConvertFriskToBasePass ---------
module {
  func.func @Attn_p2(%arg0: memref<1x32x4100x128xf16, strided<[16793600, 524800, 128, 1]>, 1> {frisk.shared_role = "q"}, %arg1: memref<1x32x128x4100xf16, strided<[16793600, 524800, 1, 128]>, 1> {frisk.shared_role = "k"}, %arg2: memref<1x32x4100x128xf16, strided<[16793600, 524800, 128, 1]>, 1> {frisk.shared_role = "v"}, %arg3: memref<1x32x4100x128xf16, strided<[16793600, 524800, 128, 1]>, 1>) attributes {frisk.attention_tiles = array<i64: 32, 32>, frisk.block_warps = array<i64: 4, 1>, thread_num = 256 : i32} {
    %block_id_z = gpu.block_id z {range = 1 : index}
    %block_id_y = gpu.block_id y {range = 32 : index}
    %block_id_x = gpu.block_id x {range = 33 : index}
    %thread_id_x = gpu.thread_id x {range = 256 : index}
    %cst = arith.constant 0.127531052 : f32
    %cst_0 = arith.constant 0xFF800000 : f32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c1 = arith.constant 1 : index
    %c128 = arith.constant 128 : index
    %mem_c0 = arith.constant 0 : index
    %mem_seq_len = arith.constant 4100 : index
    %mem_zero = arith.constant 0.0 : f16
    %cst_2 = arith.constant 0xFF800000 : f32
    %0 = frisk.cast %cst : f32 -> f16
    %1 = arith.muli %block_id_x, %c128 : index
    // Q/O share a validity tensor; each IO explicitly consumes its mask.
    %q_mem_mask = frisk.mem_mask(%1, %mem_c0, %mem_seq_len, %c128) : tensor<128x128xi1>
    %2 = frisk.zero {initIdx = 0 : index} : memref<128x128xf32>
    %3 = frisk.zero {initIdx = 1 : index} : memref<128x1xf32>
    %4 = frisk.add %3, %cst_2 : memref<128x1xf32>, f32 -> memref<128x1xf32>
    %cst_3 = arith.constant dense<0.000000e+00> : vector<128x128xf32>
    %cst_4 = arith.constant dense<0.000000e+00> : vector<128x1xf32>
    %5 = frisk.cast %4 : memref<128x1xf32> -> vector<128x1xf32>
    %6:3 = affine.for %arg4 = 0 to affine_map<()[s0] -> (s0 * 128 + 128)>()[%block_id_x] step 128 iter_args(%arg5 = %cst_3, %arg6 = %cst_4, %arg7 = %5) -> (vector<128x128xf32>, vector<128x1xf32>, vector<128x1xf32>) {
      // K is logically D x S here, so its mask axes are transposed relative to V.
      %k_mem_mask = frisk.mem_mask(%mem_c0, %arg4, %c128, %mem_seq_len) : tensor<128x128xi1>
      %v_mem_mask = frisk.mem_mask(%arg4, %mem_c0, %mem_seq_len, %c128) : tensor<128x128xi1>
      %9 = frisk.alloc_buffer {scope = "shared", alignment = 16} -> memref<128x128xf16, 3>
      %10 = frisk.alloc_buffer {scope = "shared", alignment = 16} -> memref<128x128xf16, 3>
      %11 = frisk.buffer_view %arg0[0, (%block_id_z * 32 + %block_id_y + (%block_id_x * 16384) floordiv 524800) mod 32, (%block_id_x * 128) mod 4100, 0], ranges = [128, 128] : memref<1x32x4100x128xf16, strided<[16793600, 524800, 128, 1]>, 1> -> memref<128x128xf16, 1>
      frisk.copy %11 to %9 [affine_map<() -> (2)>] mask %q_mem_mask : tensor<128x128xi1> other %mem_zero : memref<128x128xf16, 1>, memref<128x128xf16, 3>
      %12 = frisk.buffer_view %arg1[0, (%block_id_z * 32 + %block_id_y + %arg4 floordiv 524800) mod 32, (%arg4 floordiv 4100) mod 128, %arg4 mod 4100], ranges = [128, 128] : memref<1x32x128x4100xf16, strided<[16793600, 524800, 1, 128]>, 1> -> memref<128x128xf16, 1>
      frisk.copy %12 to %10 [affine_map<() -> (2)>] mask %k_mem_mask : tensor<128x128xi1> other %mem_zero : memref<128x128xf16, 1>, memref<128x128xf16, 3>
      %13 = frisk.mul %9, %0 : memref<128x128xf16, 3>, f16 -> memref<128x128xf16, 3>
      %14 = frisk.zero : memref<128x128xf32>
      %15 = frisk.gemm(%13, %10, %14) {transA = false, transB = false} : memref<128x128xf16, 3>, memref<128x128xf16, 3>, memref<128x128xf32> -> memref<128x128xf32>
      %16 = frisk.mask starts = [%1, %arg4], sizes = [128, 128], type = f32 {
      ^bb0(%arg8: index, %arg9: index):
        %36 = arith.addi %arg8, %c1 : index
        %37 = arith.cmpi ule, %36, %arg9 : index
        %38 = scf.if %37 -> (f32) {
          scf.yield %cst_0 : f32
        } else {
          scf.yield %cst_1 : f32
        }
        frisk.mask_yield %38 : f32
      } : (index, index) -> memref<128x128xf32>
      %17 = frisk.add %15, %16 : memref<128x128xf32>, memref<128x128xf32> -> memref<128x128xf32, 3>
      %18 = frisk.alloc_buffer {scope = "shared", alignment = 16} -> memref<128x1xf32, 3>
      %19 = frisk.cast %17 : memref<128x128xf32, 3> -> memref<128x128xf32, 3>
      frisk.reduce %19, %18 {dim = 1 : i64, kind = "max"} : memref<128x128xf32, 3>, memref<128x1xf32, 3>
      %20 = frisk.max %18, %arg7 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "running_max"} : memref<128x1xf32, 3>, vector<128x1xf32> -> memref<128x1xf32, 3>
      %21 = frisk.sub %17, %20 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "score_shift"} : memref<128x128xf32, 3>, memref<128x1xf32, 3> -> memref<128x128xf32>
      %22 = frisk.sub %arg7, %20 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "rescale_exponent"} : vector<128x1xf32>, memref<128x1xf32, 3> -> memref<128x1xf32>
      %23 = frisk.exp2 %22 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "rescale"} : memref<128x1xf32> -> memref<128x1xf32>
      %24 = frisk.mul %arg6, %23 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "scale_sum"} : vector<128x1xf32>, memref<128x1xf32> -> memref<128x1xf32>
      %25 = frisk.exp2 %21 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "weights"} : memref<128x128xf32> -> memref<128x128xf32>
      %26 = frisk.alloc_buffer {scope = "shared", alignment = 16} -> memref<128x1xf32, 3>
      %27 = frisk.cast %25 : memref<128x128xf32> -> memref<128x128xf32, 3>
      frisk.reduce %27, %26 {dim = 1 : i64, kind = "add"} : memref<128x128xf32, 3>, memref<128x1xf32, 3>
      %28 = frisk.add %26, %24 : memref<128x1xf32, 3>, memref<128x1xf32> -> memref<128x1xf32, 3>
      %29 = frisk.cast %25 : memref<128x128xf32> -> memref<128x128xf16, 3>
      %30 = frisk.alloc_buffer {scope = "shared", alignment = 16} -> memref<128x128xf16, 3>
      %31 = frisk.buffer_view %arg2[0, (%block_id_z * 32 + %block_id_y + (%arg4 * 128) floordiv 524800) mod 32, %arg4 mod 4100, 0], ranges = [128, 128] : memref<1x32x4100x128xf16, strided<[16793600, 524800, 128, 1]>, 1> -> memref<128x128xf16, 1>
      frisk.copy %31 to %30 [affine_map<() -> (2)>] mask %v_mem_mask : tensor<128x128xi1> other %mem_zero : memref<128x128xf16, 1>, memref<128x128xf16, 3>
      %32 = frisk.zero : memref<128x128xf32>
      %33 = frisk.gemm(%29, %30, %32) {transA = false, transB = false} : memref<128x128xf16, 3>, memref<128x128xf16, 3>, memref<128x128xf32> -> memref<128x128xf32>
      %34 = frisk.mul %arg5, %23 {frisk.online_softmax = "exp2-v1", frisk.softmax_role = "scale_output"} : vector<128x128xf32>, memref<128x1xf32> -> memref<128x128xf32>
      %35 = frisk.add %34, %33 : memref<128x128xf32>, memref<128x128xf32> -> memref<128x128xf32>
      frisk.copy %35 to %arg5 [affine_map<() -> (2)>] : memref<128x128xf32>, vector<128x128xf32>
      frisk.copy %28 to %arg6 [affine_map<() -> (2)>] : memref<128x1xf32, 3>, vector<128x1xf32>
      frisk.copy %20 to %arg7 [affine_map<() -> (2)>] : memref<128x1xf32, 3>, vector<128x1xf32>
      affine.yield %arg5, %arg6, %arg7 : vector<128x128xf32>, vector<128x1xf32>, vector<128x1xf32>
    } {local_yield_transformed = true}
    %7 = frisk.div %6#0, %6#1 : vector<128x128xf32>, vector<128x1xf32> -> memref<128x128xf32>
    %8 = frisk.cast %7 : memref<128x128xf32> -> memref<128x128xf16, 3>
    frisk.copy %8 to %arg3 at (%block_id_x, %block_id_y, %block_id_z) [affine_map<(d0, d1, d2) -> (0, (d2 * 32 + d1 + (d0 * 16384) floordiv 524800) mod 32, (d0 * 128) mod 4100, 0)>] mask %q_mem_mask : tensor<128x128xi1> : memref<128x128xf16, 3>, memref<1x32x4100x128xf16, strided<[16793600, 524800, 128, 1]>, 1>
    return
  }
}
