"""BlockIR Python DSL 设计稿：表达 blockIR_causal_dynshape.mlir 的 module。

这是待实现的前端 API 示例，不是目前可运行的编译器；weft.language 尚未实现。
目标为语义、算子和类型对应，不保证 SSA 名称、常量复用或打印顺序完全相同。

约定：
* kernel_global 解析 Python AST；函数体中的表达式构造 IR，不执行 GPU 计算。
* dim("qLen") 绑定同名 index 参数；表达式 stride 在 MLIR 类型中打印为 ?，
  但在前端/启动器中保留其公式。Q/K/V/O 物理存储必须为连续 BHSD。
* 从形状绑定生成 weft.seq_len_args = [4, 5, 5, 4]；role 生成参数属性。
* global_mem / shm / memref / vector 分别表示空间 1 / 空间 3 / 默认空间
  的 memref 和 vector。默认空间 memref 不承诺具体寄存器分配。
* out_type 是算子的结果类型，不是额外插入的 cast；未指定时按 op 规则推导。
* softmax_role 自动附加 weft.online_softmax="exp2-v1" 和对应 role 属性。
* affine_for 的 minimum 上界折叠为 affine.for 的多结果上界 map。
* copy 未提供 at 时沿用现有 CopyOp builder 的默认 offset_map。
* affine_for / mask / if_value 的区域都在编译期构建，不能当普通 Python 控制流执行。
* 源 IR 中未使用的 weft.zero(initIdx=0) 也保留，方便逐项核对。

动态 shm 类型可以设计为 fr.shm[(SQ, D), fr.f16]，但当前 alloc_buffer
没有动态尺寸 SSA operands；本例仅分配静态 tile，动态分配需要扩展后端。
"""

import weft.language as fr                 # 拟议模块，尚待实现
from weft import kernel_global            # 拟议 AST 前端装饰器
from weft.language import _BlockIdx, _ThreadIdx


B, H, D = 1, 32, 128
BM, BN = 128, 128
SQ, SK = fr.dim("qLen"), fr.dim("kvLen")  # 运行期维度，不是 constexpr

QType = fr.global_mem(
    (B, H, SQ, D), fr.f16, strides=(H * SQ * D, SQ * D, D, 1), role="q"
)
KType = fr.global_mem(
    (B, H, D, SK), fr.f16, strides=(H * SK * D, SK * D, 1, D), role="k"
)
VType = fr.global_mem(
    (B, H, SK, D), fr.f16, strides=(H * SK * D, SK * D, D, 1), role="v"
)
OType = fr.global_mem(
    (B, H, SQ, D), fr.f16, strides=(H * SQ * D, SQ * D, D, 1)
)

Score = fr.memref[(BM, BN), fr.f32]
Row = fr.memref[(BM, 1), fr.f32]
Output = fr.memref[(BM, D), fr.f32]
SharedScore = fr.shm[(BM, BN), fr.f32]
SharedRow = fr.shm[(BM, 1), fr.f32]
AccVector = fr.vector[(BM, D), fr.f32]
RowVector = fr.vector[(BM, 1), fr.f32]


@kernel_global(
    grid=(fr.cdiv(SQ, BM), H, B),
    block=(256, 1, 1),
    query_tile=BM,
    attention_tiles=(32, 32),
    block_warps=(4, 1),
)
def Attn_p2(Q: QType, K: KType, V: VType, O: OType,
            qLen: fr.index, kvLen: fr.index):
    # 属性访问按需生成 gpu.block_id / gpu.thread_id，均为 index 类型。
    # 若需要全部六个索引：bx, by, bz = _BlockIdx(); tx, ty, tz = _ThreadIdx()
    bz = _BlockId().z
    by = _BlockId().y
    bx = _BlockId().x
    tx = _ThreadId().x

    scale = fr.cast(fr.constant(0.127531052, fr.f32), fr.f16)
    neg_inf = fr.constant(float("-inf"), fr.f32)
    zero = fr.constant(0.0, fr.f32)
    zero_half = fr.constant(0.0, fr.f16)
    q0 = bx * BM

    q_mask = fr.mem_mask(starts=(q0, 0), limits=(qLen, D), shape=(BM, D))
    unused_init = fr.zero(Output, initIdx=0)
    m_init = fr.add(fr.zero(Row, initIdx=1), neg_inf, out_type=Row)
    acc_init = fr.constant(0.0, AccVector)  # dense vector 常量
    l_init = fr.constant(0.0, RowVector)
    m_init = fr.cast(m_init, RowVector)

    # 显式暴露 iter_args/results，准确对应原 IR 的三个 vector 循环状态。
    with fr.affine_for(
        0, fr.minimum(bx * BM + BM, qLen, kvLen), step=BN,
        iter_args=(acc_init, l_init, m_init),
        attrs={"local_yield_transformed": True},
    ) as loop:
        kv0 = loop.iv
        acc, l, m = loop.iter_args
        k_mask = fr.mem_mask(starts=(0, kv0), limits=(D, kvLen), shape=(D, BN))
        v_mask = fr.mem_mask(starts=(kv0, 0), limits=(kvLen, D), shape=(BN, D))

        qs = fr.alloc_buffer(fr.shm[(BM, D), fr.f16], alignment=16)
        ks = fr.alloc_buffer(fr.shm[(D, BN), fr.f16], alignment=16)
        qv = fr.buffer_view(Q, starts=(bz, by, bx * BM, 0), ranges=(BM, D))
        fr.copy(qv, qs, mask=q_mask, other=zero_half)
        kv = fr.buffer_view(K, starts=(bz, by, 0, kv0), ranges=(D, BN))
        fr.copy(kv, ks, mask=k_mask, other=zero_half)

        q_scaled = fr.mul(qs, scale, out_type=fr.shm[(BM, D), fr.f16])
        scores = fr.gemm(q_scaled, ks, fr.zero(Score), transA=False, transB=False)

        # qi/kj 是全局逻辑坐标；if_value -> scf.if + scf.yield。
        # mask 的 body 返回值 -> weft.mask_yield。
        bias = fr.mask(
            starts=(q0, kv0), sizes=(BM, BN), dtype=fr.f32,
            body=lambda qi, kj: fr.if_value(
                fr.ule(qi + 1, kj) | fr.uge(kj, kvLen), neg_inf, zero
            ),
        )
        scores = fr.add(scores, bias, out_type=SharedScore)
        tile_max = fr.alloc_buffer(SharedRow, alignment=16)
        fr.reduce(fr.cast(scores, SharedScore), tile_max, dim=1, kind="max")

        m_new = fr.max(tile_max, m, out_type=SharedRow, softmax_role="running_max")
        shifted = fr.sub(scores, m_new, out_type=Score, softmax_role="score_shift")
        delta = fr.sub(m, m_new, out_type=Row, softmax_role="rescale_exponent")
        alpha = fr.exp2(delta, softmax_role="rescale")
        l_scaled = fr.mul(l, alpha, out_type=Row, softmax_role="scale_sum")
        p = fr.exp2(shifted, softmax_role="weights")

        tile_sum = fr.alloc_buffer(SharedRow, alignment=16)
        fr.reduce(fr.cast(p, SharedScore), tile_sum, dim=1, kind="add")
        l_new = fr.add(tile_sum, l_scaled, out_type=SharedRow)
        p_half = fr.cast(p, fr.shm[(BM, BN), fr.f16])

        vs = fr.alloc_buffer(fr.shm[(BN, D), fr.f16], alignment=16)
        vv = fr.buffer_view(V, starts=(bz, by, kv0, 0), ranges=(BN, D))
        fr.copy(vv, vs, mask=v_mask, other=zero_half)
        pv = fr.gemm(p_half, vs, fr.zero(Output), transA=False, transB=False)
        acc_scaled = fr.mul(acc, alpha, out_type=Output, softmax_role="scale_output")
        acc_new = fr.add(acc_scaled, pv, out_type=Output)

        # 保留当前 BlockIR 的 copy-to-vector + yield 表示。
        fr.copy(acc_new, acc)
        fr.copy(l_new, l)
        fr.copy(m_new, m)
        fr.yield_(acc, l, m)

    acc_final, l_final, _ = loop.results
    result = fr.div(acc_final, l_final, out_type=Output)
    result_half = fr.cast(result, fr.shm[(BM, D), fr.f16])
    fr.copy(
        result_half, O, at=(bx, by, bz),
        index_map=lambda x, y, z: (z, y, x * BM, 0), mask=q_mask,
    )


# 前端实现后拟议的生成入口（不是已验证可用的 API）：
# module = fr.compile(Attn_p2, stage="block_ir")
# module.write("blockIR_causal_dynshape.generated.mlir")
# 参数 ABI: Q, K, V, O, qLen, kvLen；BlockIR 长度为 index，导出 ABI 为 i64。
# 启动器检查 qLen > 0、kvLen > 0，并核验物理布局及缓冲区长度。
