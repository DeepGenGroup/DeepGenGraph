"""BlockIR Python DSL 设计稿：表达 blockIR_causal_dynshape.mlir 的 module。

Python AST -> GraphIR 前端已实现；GraphIR -> BlockIR lowering 尚待实现。
运行：PYTHONPATH=Frisk/python python3 -m frisk.language 本文件 -o output.graph.mlir
目标为计算语义对应；物理类型、临时存储和循环状态表示由 lowering 决定。

约定：
* kernel_global 解析 Python AST；函数体中的表达式构造 IR，不执行 GPU 计算。
* dim("qLen") 绑定同名 index 参数；表达式 stride 在 MLIR 类型中打印为 ?，
  但在前端/启动器中保留其公式。Q/K/V/O 物理存储必须为连续 BHSD。
* 从形状绑定生成 frisk.seq_len_args = [4, 5, 5, 4]；role 生成参数属性。
* 用户侧区分 buffer 和 tile：global_mem 是有地址/布局的可变缓冲区；
  tile 是只有 shape/dtype 的不可变块值，不承诺寄存器或 shared 存储。
* global_mem 的 shape 可含运行期符号；本版计算 tile 的 shape 必须静态，
  尾块通过 mask 处理。index/f32 等标量继续保留，不属于缓冲区类型。
* load(buffer) -> tile；算术/gemm/online_softmax 消费并返回 tile；
  store(buffer, tile) 显式产生写入。算术不能隐式读取 buffer。
* 局部 tile 类型通常推导；可用 x: fr.tile[(M, N), fr.f32] 检查预期类型，
  注解不改变存储位置，不隐式转换。cast(x, dtype) 只表达数值类型转换。
* tile 遵循值语义：重新绑定 Python 变量不修改旧值；复用物理缓冲区必须
  通过活跃性/别名分析保证正确。load/store 的内存效应必须保留。
* online_softmax 是 DSL 复合 op；生成现有 BlockIR 时展开为 reduce/max/sub/
  exp2/mul/add，并在对应内部 op 上保留原来的 online_softmax/softmax_role 属性。
* affine_for 的 minimum 上界折叠为 affine.for 的多结果上界 map。
* affine_for / mask / if_value 的区域都在编译期构建，不能当普通 Python 控制流执行。

面向当前 BlockIR 的拟议 lowering 策略（尚待实现）：
* load -> buffer_view + alloc_buffer(shared, alignment=16) + masked copy；
  store -> 按目标坐标的 masked copy，按需准备源 tile 的存储表示。
* gemm/归约等按现有 op 的要求选择 shared/default-space memref，并插入必要
  的 cast/copy；默认空间 memref 本身不能被解释为保证放在寄存器中的值。
* 循环携带的三个 tile -> vector iter_args；yield 新 tile 时插入原 IR 的
  copy-to-vector + affine.yield，并生成 local_yield_transformed 属性。
* zeros/full 在循环入口与计算体中可有不同表示：vector 常量或 zero/add。
* 不能仅删除类型注解：前端须先进行 tile 形状/类型检查，再执行确定的
  op lowering 和存储转换；同步、存储复用继续接入现有后端处理。

高级显式存储接口可另行提供 fr.shm 类型、alloc_buffer、copy 和 barrier；
shm 仍是 buffer，需 load 才得到 tile，不作为通用算术值。它不进入本例。
动态 shm 分配仍需扩展 alloc_buffer 的动态尺寸 operands，不因统一 tile 而获得支持。

拟议复合 op 契约：
    p, l_new, m_new, acc_scaled = fr.online_softmax(
        scores, l, m, acc, axis=1, exp_mode="exp2-v1"
    )

scores 已经过缩放并加上 score mask；op 不重复缩放或构造因果 mask。
输入均为 f32 tile：scores (BM, BN)、l/m (BM, 1)、acc (BM, D)。
所有归约保留维度，行向量形状为 (BM, 1)，乘减操作按行广播：
    tile_max  = reduce_max(scores, axis=1, keepdims=True)
    m_new     = max(tile_max, m)                  # running_max
    shifted   = scores - m_new                   # score_shift
    delta     = m - m_new                        # rescale_exponent
    alpha     = exp2(delta)                      # rescale
    l_scaled  = l * alpha                        # scale_sum
    p         = exp2(shifted)                    # weights
    l_new     = reduce_sum(p, axis=1, keepdims=True) + l_scaled
    acc_scaled = acc * alpha                     # scale_output
返回均为 f32 tile，形状依次为 (BM, BN)、(BM, 1)、(BM, 1)、(BM, D)。
不原地修改输入，调用端无需知道这些值以哪种 memref/vector 表示。
p 是未归一化的 f32 权重，PV GEMM 前的 f16 转换保留在调用端。
展开到当前 BlockIR 时内部归约缓冲区使用 shared memref、alignment=16，
并保留原 IR 所需的 cast；这些是 lowering 细节。
上述七个标记分别生成 frisk.softmax_role，同时附加
frisk.online_softmax="exp2-v1"；归约和 l_new 的 add 沿用原 IR，不附加标记。
scale_output 可在复合 op 中先计算，随后由调用端加上 PV；它无副作用，
与 PV 的计算独立。最终除以 l_final 仍在全部 KV tile 遍历完成后执行。
"exp2-v1" 沿用源 IR 的浮点行为，不额外定义全 -inf 行的处理规则。
"""

import frisk.language as fr
from frisk import kernel_global
from frisk.language import _BlockIdx, _ThreadIdx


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
    bz = _BlockIdx().z
    by = _BlockIdx().y
    bx = _BlockIdx().x
    tx = _ThreadIdx().x

    scale = fr.cast(fr.constant(0.127531052, fr.f32), fr.f16)
    neg_inf = fr.constant(float("-inf"), fr.f32)
    zero = fr.constant(0.0, fr.f32)
    zero_half = fr.constant(0.0, fr.f16)
    q0 = bx * BM

    q_mask = fr.mem_mask(starts=(q0, 0), limits=(qLen, D), shape=(BM, D))
    acc_init = fr.zeros((BM, D), fr.f32)
    l_init = fr.zeros((BM, 1), fr.f32)
    m_init = fr.full((BM, 1), neg_inf, fr.f32)

    # 用户只携带 tile 状态；转换为 vector 和状态写回由 lowering 处理。
    with fr.affine_for(
        0, fr.minimum(bx * BM + BM, qLen, kvLen), step=BN,
        iter_args=(acc_init, l_init, m_init),
    ) as loop:
        kv0 = loop.iv
        acc, l, m = loop.iter_args
        k_mask = fr.mem_mask(starts=(0, kv0), limits=(D, kvLen), shape=(D, BN))
        v_mask = fr.mem_mask(starts=(kv0, 0), limits=(kvLen, D), shape=(BN, D))

        q = fr.load(
            Q, starts=(bz, by, bx * BM, 0), shape=(BM, D),
            mask=q_mask, other=zero_half,
        )
        k = fr.load(
            K, starts=(bz, by, 0, kv0), shape=(D, BN),
            mask=k_mask, other=zero_half,
        )

        q_scaled = fr.mul(q, scale)
        # 注解可省略；这里只表达逻辑 shape/dtype，不指定 shared/register。
        scores: fr.tile[(BM, BN), fr.f32] = fr.gemm(
            q_scaled, k, fr.zeros((BM, BN), fr.f32), transA=False, transB=False
        )

        # qi/kj 是全局逻辑坐标；if_value -> scf.if + scf.yield。
        # mask 的 body 返回值 -> frisk.mask_yield。
        bias = fr.mask(
            starts=(q0, kv0), sizes=(BM, BN), dtype=fr.f32,
            body=lambda qi, kj: fr.if_value(
                fr.ule(qi + 1, kj) | fr.uge(kj, kvLen), neg_inf, zero
            ),
        )
        scores = fr.add(scores, bias)

        # 整合全部七种 softmax_role，包括输出累加器的 rescale。
        # 四个结果都是 tile，形状和 dtype 按 op 契约推导。
        p, l_new, m_new, acc_scaled = fr.online_softmax(
            scores, l, m, acc, axis=1, exp_mode="exp2-v1"
        )
        p_half = fr.cast(p, fr.f16)

        v = fr.load(
            V, starts=(bz, by, kv0, 0), shape=(BN, D),
            mask=v_mask, other=zero_half,
        )
        pv = fr.gemm(
            p_half, v, fr.zeros((BM, D), fr.f32), transA=False, transB=False
        )
        acc_new = fr.add(acc_scaled, pv)

        fr.yield_(acc_new, l_new, m_new)

    acc_final, l_final, _ = loop.results
    result = fr.div(acc_final, l_final)
    fr.store(
        O, fr.cast(result, fr.f16),
        starts=(bz, by, bx * BM, 0), mask=q_mask,
    )


# 已实现的生成入口（默认调用 FriskGraphOpt 验证）：
# module = fr.compile(Attn_p2, stage="graph_ir")
# module.write("blockIR_causal_dynshape.graph.mlir")
# python_ast = Attn_p2.ast
# 参数 ABI: Q, K, V, O, qLen, kvLen；BlockIR 长度为 index，导出 ABI 为 i64。
# 启动器检查 qLen > 0、kvLen > 0，并核验物理布局及缓冲区长度。

'''

可以。**建议把“用户表达的计算类型”和“BlockIR 使用的存储类型”分开。** 当前 DSL 暴露了过多 lowering 细节，导致用户需要理解为何同一个计算结果有时是 shared memref，有时又变成 vector。

我已按下面的模型修改 [DSL 示例](/data2/xsl/DeepGenGraph/blockIR_causal_dynshape.dsl.py)。

**用户侧保留两类主要对象：buffer 和 tile。** 标量类型仍然保留。

| 对象 | 用户需要知道的信息 | 用途 |
|---|---|---|
| `fr.global_mem` | shape、dtype、strides，支持动态维度 | 表达可读写的全局缓冲区 |
| `fr.tile` | shape、dtype | 表达加载得到的块值和计算结果 |
| `fr.index`、`fr.f32` 等 | 标量类型 | 索引、长度、缩放系数 |

`tile` 不指定 shared memory 或寄存器。通常类型可以推导，用户无需写注解。

新的计算方式如下：

```python
# global buffer -> tile
q = fr.load(
    Q, starts=(bz, by, q0, 0), shape=(BM, D),
    mask=q_mask, other=zero_half,
)
k = fr.load(
    K, starts=(bz, by, 0, kv0), shape=(D, BN),
    mask=k_mask, other=zero_half,
)

# 算术只操作 tile；类型注解是可选的。
q_scaled = fr.mul(q, scale)

scores: fr.tile[(BM, BN), fr.f32] = fr.gemm(
    q_scaled, k, fr.zeros((BM, BN), fr.f32),
    transA=False, transB=False,
)

scores = fr.add(scores, bias)

p, l_new, m_new, acc_scaled = fr.online_softmax(
    scores, l, m, acc,
    axis=1, exp_mode="exp2-v1",
)

v = fr.load(
    V, starts=(bz, by, kv0, 0), shape=(BN, D),
    mask=v_mask, other=zero_half,
)

pv = fr.gemm(
    fr.cast(p, fr.f16), v,
    fr.zeros((BM, D), fr.f32),
    transA=False, transB=False,
)
acc_new = fr.add(acc_scaled, pv)

# 用户直接提交新状态，无需 copy 到 vector。
fr.yield_(acc_new, l_new, m_new)
```

循环结束后：

```python
acc_final, l_final, _ = loop.results
result = fr.div(acc_final, l_final)

fr.store(
    O, fr.cast(result, fr.f16),
    starts=(bz, by, q0, 0),
    mask=q_mask,
)
```

这套模型有几个需要明确的规则。

**① buffer 表达存储，tile 表达值。**

```python
q = fr.load(Q, ...)       # 显式读取
q_scaled = fr.mul(q, s)   # 产生新值，不修改 Q，也不修改 q
fr.store(O, q_scaled, ...)  # 显式写入
```

不建议让 buffer 和 tile 都直接参与算术，否则 `fr.add(Q, x)` 是否隐式加载、是否原地修改，会再次变得含糊。

**② 类型转换与存储转换分开。**

用户只写：

```python
p_half = fr.cast(p, fr.f16)
```

表示数值类型转换。至于结果是否需要放入 shared memory，交给 lowering 根据 GEMM 的输入要求处理。

**③ 保留现有 BlockIR 类型，但放在编译器内部。**

| 用户 DSL | 面向当前 BlockIR 的展开策略 |
|---|---|
| `fr.load` | `buffer_view + alloc_buffer + masked copy` |
| tile 算术、GEMM | 对应 `frisk.*`，选择所需的 memref 表示 |
| `fr.online_softmax` | 展开归约和算术，保留原有属性 |
| tile 循环状态 | `vector iter_args` |
| `fr.yield_(新状态)` | 插入状态 copy 和 `affine.yield` |
| `fr.store` | 必要的存储转换与 masked copy |

**这需要增加明确的 lowering 规则，不能仅删除类型注解。** 尤其是缓冲区复用、别名和同步，必须保证 tile 的值语义。

**④ `fr.shm` 留给高级显式存储接口。**

普通 attention kernel 无需出现 `fr.shm`。需要手动控制共享缓存、异步拷贝或流水线时，再使用显式 shared buffer 接口；它仍属于 buffer，通过加载得到计算用的 tile。

另外，本版仍采用**动态 global shape + 静态 tile shape + 尾块 mask**。统一类型不意味着后端已经支持动态大小的 shared 分配。

修改后的示例已通过 Python 语法检查；它仍是前端设计稿，尚未实现上述 lowering。
'''
