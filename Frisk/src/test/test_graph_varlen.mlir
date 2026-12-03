// VarLen causal FlashAttention + contiguous KV-cache READ 示例。
// 沿用 test_graph_with_mask.mlir 的图接口；BM=BN=D=128，H=32，f16 IO。
//
// 1. 动态 memref shape 与每条序列的有效长度是两个概念：
//    Q/O     : [B,32,Q_capacity,128]
//    K/V     : [B,32,KV_capacity,128]，本例为连续 BHSD cache
//    q_lens  : [B]，本次每条序列的有效 query 数
//    kv_lens : [B]，每条序列在 cache 中已初始化、可读取的总 token 数
//    memref<?x32x?x128xf16,1> 中两个 ? 分别是运行时 B 和容量。
//    memref.dim %Q, 2 得到 Q_capacity，不是 q_lens[b]；一个矩形 memref
//    不会自动表达 batch 内各不相同的有效长度，必须另外传长度/偏移元数据。
//    Q 与 K/V 即使类型相同，其运行时 capacity 也可以不同。
//    若一次 kernel 仅处理一条序列，也可直接传 %q_len: index、%kv_len: index。
//    默认 ranked-memref ABI 的 descriptor 携带 pointer/offset/sizes/strides；
//    若后端使用裸指针 ABI，需显式传容量/stride 并在 lowering 中重建地址信息。
//
// 2. 调用约定（由调用方保证，本例不做运行时参数校验）：
//    各 buffer 的 B 一致，Q/O shape 相同，K_cache/V_cache shape 相同；
//    q_lens/kv_lens 长度为 B，0 <= q_len <= Q_capacity，
//    q_len <= kv_len <= KV_capacity；长度为非负 i32，索引运算不溢出。
//    当前 Q 对应完整 KV 序列的最后 q_len 个 token，past_len=kv_len-q_len。
//    K/V 必须成对，使用相同有效 seqLen；本例不支持 q_len>kv_len 的对齐方式。
//    输入与 score products 有限；O 不与输入或长度数组别名。
//    每次调用可更新长度数组；cache 容量不必随着 kv_len 每步改变。
//
// 3. Cache 更新顺序：先将本次新 K/V 写入 [past_len,kv_len)，更新 kv_lens，
//    再以 stream 顺序或 event 保证这些写入对本 kernel 可见。
//    此函数只读取 cache，不负责 append、分配、扩容或更新长度数组。
//    causal 条件为 key_position <= past_len + query_local_position。
//    Prefill:       q_len=4200, kv_len=4200 => past_len=0。
//    Chunk prefill: q_len=104,  kv_len=4200 => past_len=4096。
//    Decode:        q_len=1,    kv_len=4201 => query 0 可以看到 key 0..4200。
//    不同 batch 项可使用不同长度；q_len=0（含 kv_len=0）时直接跳过。
//
// 4. Launch grid (x,y,z) = (ceildiv(max_b(q_lens[b]),128),32,B)。
//    也可用 ceildiv(Q_capacity,128) 启动 x，短序列的多余 block 会跳过。
//    全部 q_len=0 或 B=0 时 host 跳过 launch。每个函数实例表示一个逻辑 block。
//    全局 memref/view 为动态形状，但计算 tensor 和 shared buffer 保持固定形状。
//    每个 subview 的大小都先截到合法范围；mask 不能修复越界的 subview。
//
// 5. MASKED-IO 是接口提案，当前 FriskGraphOps.td 尚未实现：
//    mem_mask(row_origin,col_origin,row_limit,col_limit) -> tensor<MxNxi1>
//      mask[i,j] = (0 <= row_origin+i < row_limit &&
//                   0 <= col_origin+j < col_limit)，本身不访问内存。
//    load(view,mask,other) 只读取 true lane；false lane 返回 other。
//    store(value,view,mask) 只写 true lane；所有 true lane 必须在 view 内。
//    view 可小于固定 tile，false lane 不能先读再 select。load 保留 snapshot
//    和 read effect，store 保留 write effect；shared IO 是完整 tile、无需 mask。
//    Lowering 仍需实现线程分配、可见性和 shared buffer 复用同步。
//
// 6. 其他 varLen/cache 布局也能用 memref，但需要额外寻址：
//    Packed varLen: Q/O 用 memref<?x32x128xf16,1>，配 cu_seqlens_q[B+1]；
//      q_len=cu_seqlens_q[b+1]-cu_seqlens_q[b]，token 地址加 cu_seqlens_q[b]。
//      K/V 使用自己的 cu_seqlens_k；这种 THD 布局的二维 tile 行 stride=32*128，
//      不能直接沿用本例 BHSD 的 stride=128。
//    Paged cache: pool[num_pages,32,page_size,128] + block_table[B,max_pages]；
//      先通过表把逻辑 key position 映射到物理 page，再做 page 内访存。
//      跨越不连续物理 page 的 tile 需要分段/gather，不能用一个普通 subview 表示。
//
// FriskGraph 以未注册方言解析；此文件是接口与算法示意，不是可执行 kernel。
// 仅验证标准操作、类型和语法（不会验证自定义操作的实现）：
//   mlir-opt --allow-unregistered-dialect test_graph_varlen.mlir -o /dev/null

module {
  func.func @Attn_p2_varlen_kvcache(
      %Q: memref<?x32x?x128xf16, 1>,
      %K_cache: memref<?x32x?x128xf16, 1>,
      %V_cache: memref<?x32x?x128xf16, 1>,
      %O: memref<?x32x?x128xf16, 1>,
      %q_lens: memref<?xi32, 1>,
      %kv_lens: memref<?xi32, 1>) {
    %c0 = arith.constant 0 : index
    %c128 = arith.constant 128 : index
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
    %bx = gpu.block_id x
    %by = gpu.block_id y upper_bound 32
    %bz = gpu.block_id z

    // 每条序列共享一组长度，所有 head 使用相同的 q_len / kv_len。
    %q_len_i32 = memref.load %q_lens[%bz] : memref<?xi32, 1>
    %kv_len_i32 = memref.load %kv_lens[%bz] : memref<?xi32, 1>
    %q_len = arith.index_cast %q_len_i32 : i32 to index
    %kv_len = arith.index_cast %kv_len_i32 : i32 to index
    %q_start = arith.muli %bx, %c128 : index

    // 整个 block 一致的分支：短序列的多余 block / q_len=0 不构造 subview。
    // 先判断再相减，避免 q_len-q_start 下溢和越界 subview。
    %active = arith.cmpi ult, %q_start, %q_len : index
    scf.if %active {
      // Cache 已含本次 Q 对应的新 K/V；Q 是完整 KV 序列的最后 q_len 个 token。
      %past_len = arith.subi %kv_len, %q_len : index
      %q_remaining = arith.subi %q_len, %q_start : index
      %q_valid = arith.minui %q_remaining, %c128 : index
      %q_end = arith.addi %q_start, %q_valid : index
      %key_end = arith.addi %past_len, %q_end : index
      // key_end <= kv_len；最后一个有效 query 的位置为 key_end-1。
      // 访存 mask 使用局部 Q 坐标；causal mask 使用完整序列的绝对坐标。
      %q_mem_mask = "friskgraph.mem_mask"(%q_start, %c0, %q_len, %c128)
          : (index, index, index, index) -> tensor<128x128xi1>
      %q_view = memref.subview %Q[%bz, %by, %q_start, 0]
          [1, 1, %q_valid, 128] [1, 1, 1, 1]
          : memref<?x32x?x128xf16, 1>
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

      // 动态循环上界；只访问至少一个有效 query 可见的 key 前缀。
      // 每个 tile 的实际 view 大小也由 key_end 截断，保持 subview 合法。
      // tile 内仍需要逐元素 causal mask。
      %attention:3 = scf.for %n = %c0 to %key_end step %c128
          iter_args(%acc = %init_acc, %row_max = %init_max, %row_sum = %init_sum)
          -> (tensor<128x128xf32>, tensor<128xf32>, tensor<128xf32>) {
        %kv_remaining = arith.subi %key_end, %n : index
        %kv_valid = arith.minui %kv_remaining, %c128 : index
        %kv_mem_mask = "friskgraph.mem_mask"(%n, %c0, %key_end, %c128)
            : (index, index, index, index) -> tensor<128x128xi1>
        %k_view = memref.subview %K_cache[%bz, %by, %n, 0]
            [1, 1, %kv_valid, 128] [1, 1, 1, 1]
            : memref<?x32x?x128xf16, 1>
              to memref<?x128xf16, strided<[128, 1], offset: ?>, 1>
        %v_view = memref.subview %V_cache[%bz, %by, %n, 0]
            [1, 1, %kv_valid, 128] [1, 1, 1, 1]
            : memref<?x32x?x128xf16, 1>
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

        // Padding key 必须从 softmax 中排除，只有访存补零是不够的。
        // Padding query 仍计算 dummy 行，但不写回；不要把整行置为 -inf。
        // active => q_len>0 且 kv_len>=q_len，第一轮每行都能看到 key 0。
        %score_mask = tensor.generate {
        ^bb0(%i: index, %j: index):
          %qi = arith.addi %q_start, %i : index
          %kj = arith.addi %n, %j : index
          %q_absolute = arith.addi %past_len, %qi : index
          %future = arith.cmpi ugt, %kj, %q_absolute : index
          %key_oob = arith.cmpi uge, %kj, %key_end : index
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
      // O 使用 Q 的局部位置和相同 mask，只写回 q_len 内的有效行。
      %o_view = memref.subview %O[%bz, %by, %q_start, 0]
          [1, 1, %q_valid, 128] [1, 1, 1, 1]
          : memref<?x32x?x128xf16, 1>
            to memref<?x128xf16, strided<[128, 1], offset: ?>, 1>
      "friskgraph.store"(%o_tile, %o_view, %q_mem_mask)
          : (tensor<128x128xf16>,
             memref<?x128xf16, strided<[128, 1], offset: ?>, 1>,
             tensor<128x128xi1>) -> ()
    }
    return
  }
}
