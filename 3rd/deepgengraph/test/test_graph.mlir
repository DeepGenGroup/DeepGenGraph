#map_tile_128 = affine_map<(d0) -> (d0 * 128)>

module {
  func.func @Attn_p2(
      %Q: tensor<1x32x4096x128xf32>,
      %K: tensor<1x32x4096x128xf32>,
      %V: tensor<1x32x4096x128xf32>,
      %O: tensor<1x32x4096x128xf32>) -> tensor<1x32x4096x128xf32> {
    %neg_inf = arith.constant 0xFF800000 : f32
    %zero_f32 = arith.constant 0.0 : f32

    // Grid (x, y, z) = (seq_len / BM, num_head, batch) = (32, 32, 1).
    // 每个 block 处理一个 batch/head 下的 BM=128 行 Q。
    %bz = gpu.block_id z {range = 1 : index}
    %by = gpu.block_id y {range = 32 : index}
    %bx = gpu.block_id x {range = 32 : index}
    %m_off = affine.apply #map_tile_128(%bx)

    %q_tile = tensor.extract_slice %Q[%bz, %by, %m_off, 0] [1, 1, 128, 128] [1, 1, 1, 1]
        : tensor<1x32x4096x128xf32> to tensor<128x128xf32>

    %init_max = tensor.splat %neg_inf : tensor<128xf32>
    %init_sum = tensor.splat %zero_f32 : tensor<128xf32>
    %init_acc = tensor.splat %zero_f32 : tensor<128x128xf32>

    // K/V 序列分块: 4096 / 128 = 32 块
    %final_acc, %final_max, %final_sum =
        affine.for %n = 0 to 32
        iter_args(
            %acc_iter = %init_acc,
            %max_iter = %init_max,
            %sum_iter = %init_sum)
        -> (tensor<128x128xf32>, tensor<128xf32>, tensor<128xf32>) {
      %n_off = affine.apply #map_tile_128(%n)

      %k_tile = tensor.extract_slice %K[%bz, %by, %n_off, 0] [1, 1, 128, 128] [1, 1, 1, 1]
          : tensor<1x32x4096x128xf32> to tensor<128x128xf32>
      %k_t_init = tensor.empty() : tensor<128x128xf32>
      %k_tile_t = linalg.transpose ins(%k_tile : tensor<128x128xf32>)
                                   outs(%k_t_init : tensor<128x128xf32>)
                                   permutation = [1, 0]

      %v_tile = tensor.extract_slice %V[%bz, %by, %n_off, 0] [1, 1, 128, 128] [1, 1, 1, 1]
          : tensor<1x32x4096x128xf32> to tensor<128x128xf32>

      // S = Q_tile @ K_tile^T : [128, 128]
      %scores = frisk.matmul %q_tile, %k_tile_t
          : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>

      // 在线 softmax 更新
      %next_max, %next_sum, %weights, %rescale =
          frisk.online_softmax %scores, %max_iter, %sum_iter {exp_base = "e"}
          : (tensor<128x128xf32>, tensor<128xf32>, tensor<128xf32>)
            -> (tensor<128xf32>, tensor<128xf32>, tensor<128x128xf32>, tensor<128xf32>)

      // 广播 rescale [128] -> [128, 128] 并缩放历史累加器
      %rescale_bcast_init = tensor.empty() : tensor<128x128xf32>
      %rescale_2d = linalg.broadcast ins(%rescale : tensor<128xf32>)
                                     outs(%rescale_bcast_init : tensor<128x128xf32>)
                                     dimensions = [1]

      %scaled_acc_init = tensor.empty() : tensor<128x128xf32>
      %scaled_acc = linalg.elemwise_binary
          {fun = #linalg.binary_fn<mul>}
          ins(%acc_iter, %rescale_2d : tensor<128x128xf32>, tensor<128x128xf32>)
          outs(%scaled_acc_init : tensor<128x128xf32>) -> tensor<128x128xf32>

      // P_tile @ V_tile : [128, 128]
      %pv_tile = frisk.matmul %weights, %v_tile
          : (tensor<128x128xf32>, tensor<128x128xf32>) -> tensor<128x128xf32>

      %next_acc_init = tensor.empty() : tensor<128x128xf32>
      %next_acc = linalg.elemwise_binary
          {fun = #linalg.binary_fn<add>}
          ins(%scaled_acc, %pv_tile : tensor<128x128xf32>, tensor<128x128xf32>)
          outs(%next_acc_init : tensor<128x128xf32>) -> tensor<128x128xf32>

      affine.yield %next_acc, %next_max, %next_sum
          : tensor<128x128xf32>, tensor<128xf32>, tensor<128xf32>
    }

    // 归一化: acc / sum
    %sum_bcast_init = tensor.empty() : tensor<128x128xf32>
    %final_sum_2d = linalg.broadcast ins(%final_sum : tensor<128xf32>)
                                       outs(%sum_bcast_init : tensor<128x128xf32>)
                                       dimensions = [1]

    %norm_init = tensor.empty() : tensor<128x128xf32>
    %o_tile = linalg.elemwise_binary
        {fun = #linalg.binary_fn<div>}
        ins(%final_acc, %final_sum_2d : tensor<128x128xf32>, tensor<128x128xf32>)
        outs(%norm_init : tensor<128x128xf32>) -> tensor<128x128xf32>

    %out = tensor.insert_slice %o_tile into %O[%bz, %by, %m_off, 0] [1, 1, 128, 128] [1, 1, 1, 1]
        : tensor<128x128xf32> into tensor<1x32x4096x128xf32>

    return %out : tensor<1x32x4096x128xf32>
  }
}
