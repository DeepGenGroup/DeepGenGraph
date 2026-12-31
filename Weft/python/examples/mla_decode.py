"""DeepSeek Multi-Head Latent Attention (MLA) Decode 的 Weft DSL 实现。

参考同目录 TileLang 脚本 tl_mla_decode.py，实现：
  1. mla_decode：单阶段版本（对应 TileLang 的 main_no_split，num_split == 1）
  2. mla_decode_split + mla_decode_combine：沿 KV 维切分并归并的两阶段版本
     （对应 TileLang 的 main_split + combine，num_split > 1）

模型维度与 tl_mla_decode.py 保持一致：
  - HEADS = 128, KV_HEADS = 1 (kv_group_num = 128)
  - D = 512 (latent / nope 维度), PE_DIM = 64 (RoPE 维度)
  - softmax_scale = (D + PE_DIM) ** -0.5

运行示例（在仓库根目录设置 PYTHONPATH=Weft/python）：
  - 仅编译生成 LLVM IR（默认 num_split=1）：
      PYTHONPATH=Weft/python python3 Weft/python/examples/mla_decode.py --stage compile
  - 编译 split-KV 版本（num_split > 1）的 LLVM IR：
      PYTHONPATH=Weft/python python3 Weft/python/examples/mla_decode.py --stage compile --num-split 4
  - 编译并在 GPU 上对比正确性与性能（默认在设置 FA_SO_PATH 时使用 DCU FlashAttention MLA，
    否则使用 PyTorch 参考实现；可用 --baseline auto|fa|fa-fwd|pytorch 显式指定）：
      PYTHONPATH=Weft/python python3 Weft/python/examples/mla_decode.py --stage compile-run --batch 1 --kv-len 8192
  - DCU 上使用 FA_SO_PATH 运行已有 HSACO：
      FA_SO_PATH=/path/to/flash_attn_2_cuda*.so PYTHONPATH=Weft/python \
        python3 Weft/python/examples/mla_decode.py --stage run --hsaco kernel.hsaco --batch 1 --kv-len 8192

关于 DCU flash_attn (2.6.1+das.opt1.dtk2604) 的 MLA 调用说明：
  - 库中不提供独立的 mla Python 入口；当 q/k 与 v 的最后一维不同（dim_qk != dim_v）时，
    flash_attn_2_cuda.fwd_kvcache（21 参）与 flash_attn_2_cuda.fwd（16 参）会自动分发到
    C++ 的 run_mha_fwd_mla / run_mha_fwd_splitkv_mla_dispatch。
  - 注意：2.6.1+das.opt1.dtk2604 预编译的 run_mha_fwd_mla 仅实例化了 (dim_qk=192, dim_v=128)
    （即未吸收 MLA：d_nope=128, d_rope=64），且 fwd_kvcache 限制 head_dim <= 256；
    对于吸收态 MLA (dim_qk=576, dim_v=512)，若所用 FA_SO_PATH 不支持该维度，请使用 --baseline pytorch。
"""

import math
from pathlib import Path

import weft.language as wl
from weft import PipelineConfig, compile_kernel, kernel_global, load_kernel
from weft.language import _BlockIdx


HEADS = 128
KV_HEADS = 1
assert KV_HEADS == 1, "kv_head_num must be 1"
KV_GROUP_NUM = HEADS // KV_HEADS

D = 512
PE_DIM = 64
BM = 64          # block_H: 沿 Q head 维分块，128 heads 分为 2 个 block
BN = 64          # block_N: 沿 KV 序列维分块
SPLIT_D = 4      # 沿 D=512 显式切分 4 片（每片 BD=128），控制 shared memory 并支持双缓冲
BD = D // SPLIT_D
BP = 16          # combine 阶段每轮合并的 split 块数
BM_COMB = 16     # combine 阶段单 warp MMA 行数（仅第 0 行有效）

SOFTMAX_SCALE = (D + PE_DIM) ** -0.5
SCALE_LOG2 = math.log2(math.e) * SOFTMAX_SCALE

B = wl.dim("batch")
SK = wl.dim("kvLen")
NS = wl.dim("numSplit")

# 物理布局与 tl_mla_decode.py 一致：
#   Q      : [batch, heads, dim]
#   Q_pe   : [batch, heads, pe_dim]
#   KV     : [batch, seqlen_kv, kv_head_num, dim]
#   K_pe   : [batch, seqlen_kv, kv_head_num, pe_dim]
#   Output : [batch, heads, dim]
# KV 同时承担 K（转置）和 V（非转置），通过零拷贝的 strided 视图传入，无需额外转置拷贝。
QType = wl.global_mem(
    (B, HEADS, D), wl.f16, strides=(HEADS * D, D, 1), alignment=16
)
QPeType = wl.global_mem(
    (B, HEADS, PE_DIM), wl.f16, strides=(HEADS * PE_DIM, PE_DIM, 1), alignment=16
)
KType = wl.global_mem(
    (B, KV_HEADS, D, SK),
    wl.f16,
    strides=(SK * KV_HEADS * D, D, 1, KV_HEADS * D),
    alignment=16,
)
KPeType = wl.global_mem(
    (B, KV_HEADS, PE_DIM, SK),
    wl.f16,
    strides=(SK * KV_HEADS * PE_DIM, PE_DIM, 1, KV_HEADS * PE_DIM),
    alignment=16,
)
VType = wl.global_mem(
    (B, KV_HEADS, SK, D),
    wl.f16,
    strides=(SK * KV_HEADS * D, D, KV_HEADS * D, 1),
    alignment=16,
)
OType = wl.global_mem(
    (B, HEADS, D), wl.f16, strides=(HEADS * D, D, 1), alignment=16
)

# Split-KV 中间缓冲（物理布局与 tl_mla_decode.py 一致）：
#   Output_partial : [batch, heads, num_split, dim]
#   glse           : [batch, heads, num_split] (FP32 保持合并精度)
PartialOutType = wl.global_mem(
    (B, NS, HEADS, D),
    wl.f16,
    strides=(HEADS * NS * D, D, NS * D, 1),
    alignment=16,
)
PartialInType = wl.global_mem(
    (B, HEADS, NS, D),
    wl.f16,
    strides=(HEADS * NS * D, NS * D, D, 1),
    alignment=16,
)
LseOutType = wl.global_mem(
    (B, NS, HEADS, 1),
    wl.f32,
    strides=(HEADS * NS, 1, NS, 1),
)
LseInType = wl.global_mem(
    (B, HEADS, 1, NS),
    wl.f32,
    strides=(HEADS * NS, NS, NS, 1),
)

# 关闭面向标准 BHSD MHA 的 workgroup 重排，保持自定义 grid 映射。
MLA_PIPELINE = PipelineConfig.load(Path(__file__).with_name("attention.noncausal.pipeline.json"))
MLA_PIPELINE.options.update({
    "workgroup-group-size": 0,
    "workgroup-reverse": False,
    "workgroup-flatten-batch": False,
    "defer-lane-sum": "off",
})

COMBINE_PIPELINE = PipelineConfig(
    {
        "wmma-layout": "3.4",
        "math": "approx",
        "rounding": "rtz",
        "mask-add-bypass": "off",
        "local-reduce": "approx",
        "defer-lane-sum": "off",
    },
    {"WEFT_GM_TO_SHM_MODE": "async"},
)


@kernel_global(
    grid=(HEADS // BM, B, 1),
    block=(128, 1, 1),
    block_warps=(4, 1),
    query_tile=BM,
    finite_scores=True,
    attention_tiles=False,
    pipeline=MLA_PIPELINE,
    outputs=("Output",),
    shm_max_budget=96 * 1024,
)
def mla_decode(
    Q: QType,
    Q_pe: QPeType,
    KV_K: KType,
    K_pe: KPeType,
    KV_V: VType,
    Output: OType,
    kvLen: wl.index,
    batch: wl.index,
):
    """单阶段 MLA Decode（对应 TileLang main_no_split）。"""
    hid = _BlockIdx().x
    bid = _BlockIdx().y
    h0 = hid * BM
    cur_kv_head = wl.udiv(hid, KV_GROUP_NUM // BM)

    scale = wl.constant(SCALE_LOG2, wl.f32)
    neg_inf = wl.constant(float("-inf"), wl.f32)
    zero = wl.constant(0.0, wl.f32)
    zero_half = wl.constant(0.0, wl.f16)
    max_init = wl.constant(-3.4028234663852886e38, wl.f32)

    # 在 KV 循环外加载 Q（按 D 分片）与 Q_pe；保持未缩放并在 scores 上做 FP32 缩放，
    # 与 tl_mla_decode.py 的数值路径一致。
    q_parts = ()
    for part in wl.PipelinedFor(SPLIT_D):
        d0 = part * BD
        q_mask = wl.mem_mask(starts=(h0, d0), limits=(HEADS, D), shape=(BM, BD))
        partial_q = wl.load(
            Q, starts=(bid, h0, d0), shape=(BM, BD), mask=q_mask, other=zero_half
        )
        q_parts = q_parts + (wl.to_register(partial_q),)

    q_pe_mask = wl.mem_mask(starts=(h0, 0), limits=(HEADS, PE_DIM), shape=(BM, PE_DIM))
    q_pe = wl.to_register(
        wl.load(Q_pe, starts=(bid, h0, 0), shape=(BM, PE_DIM), mask=q_pe_mask, other=zero_half)
    )

    acc_init = wl.zeros((BM, BD), wl.f32)
    acc = (acc_init, acc_init, acc_init, acc_init)
    logsum = wl.zeros((BM, 1), wl.f32)
    scores_max = wl.full((BM, 1), max_init, wl.f32)

    for kv0 in wl.PipelinedFor(0, kvLen, step=BN):
        scores = wl.zeros((BM, BN), wl.f32)
        for part in wl.PipelinedFor(SPLIT_D, num_stages=2):
            d0 = part * BD
            k_mask = wl.mem_mask(starts=(d0, kv0), limits=(D, kvLen), shape=(BD, BN))
            partial_k = wl.load(
                KV_K, starts=(bid, cur_kv_head, d0, kv0), shape=(BD, BN),
                mask=k_mask, other=zero_half,
            )
            scores = wl.gemm(q_parts[part], partial_k, scores)

        k_pe_mask = wl.mem_mask(starts=(0, kv0), limits=(PE_DIM, kvLen), shape=(PE_DIM, BN))
        k_pe = wl.load(
            K_pe, starts=(bid, cur_kv_head, 0, kv0), shape=(PE_DIM, BN),
            mask=k_pe_mask, other=zero_half,
        )
        scores = wl.gemm(q_pe, k_pe, scores)

        # FP32 缩放到 log2 域，并屏蔽 KV 尾部越界位置。
        scores = wl.mul(scores, scale)
        bias = wl.mask(
            starts=(h0, kv0), sizes=(BM, BN), dtype=wl.f32,
            body=lambda qi, kj: wl.if_value(wl.uge(kj, kvLen), neg_inf, zero),
        )
        scores = wl.add(scores, bias)

        p, logsum_new, scores_max_new, acc0_scaled = wl.online_softmax(
            scores, logsum, scores_max, acc[0], axis=1, exp_mode="exp2-v1"
        )
        alpha = wl.exp2(wl.sub(scores_max, scores_max_new))
        acc_scaled = (
            acc0_scaled,
            wl.mul(acc[1], alpha),
            wl.mul(acc[2], alpha),
            wl.mul(acc[3], alpha),
        )
        p_half = wl.cast(p, wl.f16)

        acc_new = ()
        for part in wl.PipelinedFor(SPLIT_D, num_stages=2):
            d0 = part * BD
            v_mask = wl.mem_mask(starts=(kv0, d0), limits=(kvLen, D), shape=(BN, BD))
            partial_v = wl.load(
                KV_V, starts=(bid, cur_kv_head, kv0, d0), shape=(BN, BD),
                mask=v_mask, other=zero_half,
            )
            pv = wl.gemm(p_half, partial_v, wl.zeros((BM, BD), wl.f32))
            acc_new = acc_new + (wl.add(acc_scaled[part], pv),)
        acc, logsum, scores_max = acc_new, logsum_new, scores_max_new

    denom = wl.max(logsum, wl.constant(1.0, wl.f32))
    outputs = ()
    for part in wl.PipelinedFor(SPLIT_D):
        outputs = outputs + (wl.cast(wl.div(acc[part], denom), wl.f16),)
    for part in wl.PipelinedFor(SPLIT_D):
        d0 = part * BD
        o_mask = wl.mem_mask(starts=(h0, d0), limits=(HEADS, D), shape=(BM, BD))
        wl.store(Output, outputs[part], starts=(bid, h0, d0), mask=o_mask)


@kernel_global(
    grid=(B, HEADS // BM, NS),
    block=(128, 1, 1),
    block_warps=(4, 1),
    query_tile=BM,
    finite_scores=True,
    attention_tiles=False,
    pipeline=MLA_PIPELINE,
    outputs=("Output_partial", "glse"),
    shm_max_budget=96 * 1024,
)
def mla_decode_split(
    Q: QType,
    Q_pe: QPeType,
    KV_K: KType,
    K_pe: KPeType,
    KV_V: VType,
    Output_partial: PartialOutType,
    glse: LseOutType,
    kvLen: wl.index,
    numSplit: wl.index,
    batch: wl.index,
):
    """Split-KV 阶段 1（对应 TileLang main_split）：计算每个 KV 分片的局部输出与 LSE。"""
    bid = _BlockIdx().x
    hid = _BlockIdx().y
    bz = _BlockIdx().z
    h0 = hid * BM
    cur_kv_head = wl.udiv(hid, KV_GROUP_NUM // BM)

    chunk = wl.cdiv(kvLen, numSplit)
    kv_start = bz * chunk
    kv_end = wl.umin(kv_start + chunk, kvLen)

    scale = wl.constant(SCALE_LOG2, wl.f32)
    neg_inf = wl.constant(float("-inf"), wl.f32)
    zero = wl.constant(0.0, wl.f32)
    zero_half = wl.constant(0.0, wl.f16)
    max_init = wl.constant(-3.4028234663852886e38, wl.f32)

    q_parts = ()
    for part in wl.PipelinedFor(SPLIT_D):
        d0 = part * BD
        q_mask = wl.mem_mask(starts=(h0, d0), limits=(HEADS, D), shape=(BM, BD))
        partial_q = wl.load(
            Q, starts=(bid, h0, d0), shape=(BM, BD), mask=q_mask, other=zero_half
        )
        q_parts = q_parts + (wl.to_register(partial_q),)

    q_pe_mask = wl.mem_mask(starts=(h0, 0), limits=(HEADS, PE_DIM), shape=(BM, PE_DIM))
    q_pe = wl.to_register(
        wl.load(Q_pe, starts=(bid, h0, 0), shape=(BM, PE_DIM), mask=q_pe_mask, other=zero_half)
    )

    acc_init = wl.zeros((BM, BD), wl.f32)
    acc = (acc_init, acc_init, acc_init, acc_init)
    logsum = wl.zeros((BM, 1), wl.f32)
    scores_max = wl.full((BM, 1), max_init, wl.f32)

    for kv0 in wl.PipelinedFor(kv_start, wl.minimum(kv_start + chunk, kvLen), step=BN):
        scores = wl.zeros((BM, BN), wl.f32)
        for part in wl.PipelinedFor(SPLIT_D, num_stages=2):
            d0 = part * BD
            k_mask = wl.mem_mask(starts=(d0, kv0), limits=(D, kv_end), shape=(BD, BN))
            partial_k = wl.load(
                KV_K, starts=(bid, cur_kv_head, d0, kv0), shape=(BD, BN),
                mask=k_mask, other=zero_half,
            )
            scores = wl.gemm(q_parts[part], partial_k, scores)

        k_pe_mask = wl.mem_mask(starts=(0, kv0), limits=(PE_DIM, kv_end), shape=(PE_DIM, BN))
        k_pe = wl.load(
            K_pe, starts=(bid, cur_kv_head, 0, kv0), shape=(PE_DIM, BN),
            mask=k_pe_mask, other=zero_half,
        )
        scores = wl.gemm(q_pe, k_pe, scores)

        scores = wl.mul(scores, scale)
        bias = wl.mask(
            starts=(h0, kv0), sizes=(BM, BN), dtype=wl.f32,
            body=lambda qi, kj: wl.if_value(wl.uge(kj, kv_end), neg_inf, zero),
        )
        scores = wl.add(scores, bias)

        p, logsum_new, scores_max_new, acc0_scaled = wl.online_softmax(
            scores, logsum, scores_max, acc[0], axis=1, exp_mode="exp2-v1"
        )
        alpha = wl.exp2(wl.sub(scores_max, scores_max_new))
        acc_scaled = (
            acc0_scaled,
            wl.mul(acc[1], alpha),
            wl.mul(acc[2], alpha),
            wl.mul(acc[3], alpha),
        )
        p_half = wl.cast(p, wl.f16)

        acc_new = ()
        for part in wl.PipelinedFor(SPLIT_D, num_stages=2):
            d0 = part * BD
            v_mask = wl.mem_mask(starts=(kv0, d0), limits=(kv_end, D), shape=(BN, BD))
            partial_v = wl.load(
                KV_V, starts=(bid, cur_kv_head, kv0, d0), shape=(BN, BD),
                mask=v_mask, other=zero_half,
            )
            pv = wl.gemm(p_half, partial_v, wl.zeros((BM, BD), wl.f32))
            acc_new = acc_new + (wl.add(acc_scaled[part], pv),)
        acc, logsum, scores_max = acc_new, logsum_new, scores_max_new

    denom = wl.max(logsum, wl.constant(1.0, wl.f32))
    # 空分片时 logsum==0，scores_max==max_init，保持极小 lse 供 combine 阶段自然忽略。
    lse = wl.add(wl.log2(denom), scores_max)
    outputs = ()
    for part in wl.PipelinedFor(SPLIT_D):
        outputs = outputs + (wl.cast(wl.div(acc[part], denom), wl.f16),)
    for part in wl.PipelinedFor(SPLIT_D):
        d0 = part * BD
        o_mask = wl.mem_mask(starts=(h0, d0), limits=(HEADS, D), shape=(BM, BD))
        wl.store(Output_partial, outputs[part], starts=(bid, bz, h0, d0), mask=o_mask)
    lse_mask = wl.mem_mask(starts=(h0, 0), limits=(HEADS, 1), shape=(BM, 1))
    wl.store(glse, lse, starts=(bid, bz, h0, 0), mask=lse_mask)


@kernel_global(
    grid=(HEADS, B, 1),
    block=(32, 1, 1),
    block_warps=(1, 1),
    pipeline=COMBINE_PIPELINE,
    outputs=("Output",),
)
def mla_decode_combine(
    Output_partial: PartialInType,
    glse: LseInType,
    Output: OType,
    numSplit: wl.index,
    batch: wl.index,
):
    """Split-KV 阶段 2（对应 TileLang combine）：按 LSE 合并各分片局部输出。"""
    hid = _BlockIdx().x
    bid = _BlockIdx().y
    zero_half = wl.constant(0.0, wl.f16)
    neg_inf = wl.constant(float("-inf"), wl.f32)
    max_init = wl.constant(-3.4028234663852886e38, wl.f32)

    acc_init = wl.zeros((BM_COMB, BD), wl.f32)
    acc = (acc_init, acc_init, acc_init, acc_init)
    total = wl.zeros((BM_COMB, 1), wl.f32)
    peak = wl.full((BM_COMB, 1), max_init, wl.f32)

    for p in wl.PipelinedFor(0, numSplit, step=BP):
        lse_mask = wl.mem_mask(starts=(0, p), limits=(1, numSplit), shape=(BM_COMB, BP))
        lse_tile = wl.load(
            glse, starts=(bid, hid, 0, p), shape=(BM_COMB, BP),
            mask=lse_mask, other=neg_inf,
        )
        new_peak = wl.max(wl.reduce(lse_tile, axis=1, kind="max"), peak)
        alpha = wl.exp2(wl.sub(peak, new_peak))
        weights = wl.exp2(wl.sub(lse_tile, new_peak))
        weights_half = wl.cast(weights, wl.f16)

        acc_new = ()
        for part in wl.PipelinedFor(SPLIT_D):
            d0 = part * BD
            part_mask = wl.mem_mask(starts=(p, d0), limits=(numSplit, D), shape=(BP, BD))
            partial = wl.load(
                Output_partial, starts=(bid, hid, p, d0), shape=(BP, BD),
                mask=part_mask, other=zero_half,
            )
            weighted = wl.gemm(weights_half, partial, wl.zeros((BM_COMB, BD), wl.f32))
            acc_new = acc_new + (wl.add(wl.mul(acc[part], alpha), weighted),)

        acc = acc_new
        total = wl.add(wl.mul(total, alpha), wl.reduce(weights, axis=1, kind="add"))
        peak = new_peak

    denom = wl.max(total, wl.constant(1.0, wl.f32))
    for part in wl.PipelinedFor(SPLIT_D):
        d0 = part * BD
        out_tile = wl.cast(wl.div(acc[part], denom), wl.f16)
        out_mask = wl.mem_mask(starts=(0, d0), limits=(1, D), shape=(BM_COMB, BD))
        wl.store(Output, out_tile, starts=(bid, hid, d0), mask=out_mask)


def ref_program(q, q_pe, kv, k_pe):
    """PyTorch 参考实现（与 tl_mla_decode.py 的 ref_program 数学等价）。

    Inputs:
      - q    : [batch, heads, dim]
      - q_pe : [batch, heads, pe_dim]
      - kv   : [batch, seqlen_kv, kv_head_num, dim]
      - k_pe : [batch, seqlen_kv, kv_head_num, pe_dim]
    Output:
      - out  : [batch, heads, dim]
    """
    import torch
    import torch.nn.functional as F

    batch, heads, dim = q.shape
    pe_dim = q_pe.shape[-1]
    kv_head_num = kv.shape[2]
    num_head_groups = heads // kv_head_num
    scale = (dim + pe_dim) ** 0.5

    q_f = q.float().view(batch, kv_head_num, num_head_groups, dim)
    q_pe_f = q_pe.float().view(batch, kv_head_num, num_head_groups, pe_dim)
    kv_f = kv.float().permute(0, 2, 1, 3)      # [batch, kv_head_num, seqlen_kv, dim]
    k_pe_f = k_pe.float().permute(0, 2, 1, 3)  # [batch, kv_head_num, seqlen_kv, pe_dim]

    query = torch.cat([q_f, q_pe_f], dim=-1)
    key = torch.cat([kv_f, k_pe_f], dim=-1)
    scores = torch.matmul(query, key.transpose(-1, -2)) / scale
    attn = F.softmax(scores, dim=-1)
    out = torch.matmul(attn, kv_f)             # [batch, kv_head_num, num_head_groups, dim]
    return out.reshape(batch, heads, dim).to(q.dtype)


def _kv_views(kv, k_pe):
    """为 [B, SK, KV_HEADS, D/PE_DIM] 构造零拷贝转置视图供 Weft kernel 使用。"""
    kv_k = kv.permute(0, 2, 3, 1)      # [B, KV_HEADS, D, SK], strides=(SK*Hkv*D, D, 1, Hkv*D)
    k_pe_k = k_pe.permute(0, 2, 3, 1)  # [B, KV_HEADS, PE_DIM, SK]
    kv_v = kv.permute(0, 2, 1, 3)      # [B, KV_HEADS, SK, D], strides=(SK*Hkv*D, D, Hkv*D, 1)
    return kv_k, k_pe_k, kv_v


def _load_flash_attn_extension(fa_so_path):
    """参考 mha_causal_dynshape_tileD.py，从 FA_SO_PATH 加载并校验 flash_attn_2_cuda。"""
    import sys

    extension_path = Path(fa_so_path).expanduser().resolve(strict=True)
    sys.path.insert(0, str(extension_path.parent))
    try:
        import flash_attn_2_cuda
    finally:
        sys.path.pop(0)
    if not extension_path.samefile(flash_attn_2_cuda.__file__):
        raise ValueError(f"FlashAttention extension mismatch: {flash_attn_2_cuda.__file__}")
    return flash_attn_2_cuda


def _build_baseline(mode, fa_so_path, q, q_pe, kv, k_pe, kv_len, fa_num_splits):
    """构造 DCU FlashAttention MLA 或 PyTorch 参考实现 baseline（计时外准备输入视图）。

    DCU flash_attn-2.6.1+das.opt1.dtk2604 的 MLA 分发机制：
      - 输入 Q/K 拼接为 dim_qk = D + PE_DIM，V 保持 dim_v = D（BSHD 布局）；
      - 当 dim_qk != dim_v 时，flash_attn_2_cuda.fwd_kvcache 与 flash_attn_2_cuda.fwd
        自动进入 run_mha_fwd_mla（及 split-KV 路径 run_mha_fwd_splitkv_mla_dispatch）。
    """
    import torch

    use_fa = (mode in ("fa", "fa-fwd")) or (mode == "auto" and fa_so_path is not None)
    if not use_fa:
        def baseline():
            return ref_program(q, q_pe, kv, k_pe)

        return "PyTorch MLA ref", baseline

    if not fa_so_path:
        raise ValueError(f"--baseline {mode} requires FA_SO_PATH")
    flash_attn_2_cuda = _load_flash_attn_extension(fa_so_path)

    # 计时外拼接 BSHD 输入：q_fa [B, 1, H, D+PE_DIM], k_fa [B, SK, H_kv, D+PE_DIM], v_fa [B, SK, H_kv, D]。
    batch = q.shape[0]
    q_fa = torch.cat([q, q_pe], dim=-1).unsqueeze(1).contiguous()
    k_fa = torch.cat([kv, k_pe], dim=-1).contiguous()
    v_fa = kv.contiguous()

    if mode == "fa-fwd":
        def baseline():
            return flash_attn_2_cuda.fwd(
                q_fa, k_fa, v_fa,
                None, None, 0.0, SOFTMAX_SCALE, False, -1, -1,
                0.0, False, None, False, None, 0.0,
            )[0].squeeze(1)

        return f"FlashAttention MLA (fwd, dim_qk={D + PE_DIM}, dim_v={D})", baseline

    cache_seqlens = torch.full((batch,), kv_len, dtype=torch.int32, device=q.device)

    def baseline():
        return flash_attn_2_cuda.fwd_kvcache(
            q_fa, k_fa, v_fa,
            None, None, cache_seqlens,
            None, None, None, None, None, None, None,
            SOFTMAX_SCALE, False, -1, -1, 0.0, True,
            fa_num_splits, None,
        )[0].squeeze(1)

    return (
        f"FlashAttention MLA (fwd_kvcache, num_splits={fa_num_splits}, "
        f"dim_qk={D + PE_DIM}, dim_v={D})",
        baseline,
    )


def run(argv=None):
    import argparse
    import os

    parser = argparse.ArgumentParser(description="Weft DeepSeek MLA Decode")
    parser.add_argument("--stage", choices=("compile", "compile-run", "run"), default="compile-run")
    binary = parser.add_mutually_exclusive_group()
    binary.add_argument("--hsacopath", "--hsaco", nargs="+", dest="hsacopath")
    binary.add_argument("--cubin", "--cubinpath", nargs="+", dest="cubin", help="CUDA binary from GenCubin.sh")
    parser.add_argument(
        "--baseline",
        choices=("auto", "fa", "fa-fwd", "pytorch"),
        default="auto",
        help="auto: FA_SO_PATH (flash_attn_2_cuda.fwd_kvcache) if set, else PyTorch ref_program; "
             "fa: flash_attn_2_cuda.fwd_kvcache; fa-fwd: flash_attn_2_cuda.fwd; pytorch: ref_program",
    )
    parser.add_argument(
        "--fa-num-splits",
        type=int,
        default=0,
        help="num_splits for flash_attn_2_cuda.fwd_kvcache (0=heuristic auto-split)",
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--kv-len", "--kv-ctx", dest="kv_len", type=int, default=8192)
    parser.add_argument("--num-split", type=int, default=1, help="1: single kernel; >1: split + combine")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir")
    parser.add_argument("--pipeline")
    parser.add_argument("--compiler", help="weftc path; overrides WEFT_EXE_PATH")
    parser.add_argument("--codegen", help="HSACO/CUBIN script; overrides WEFT_CODEGEN_PATH")
    parser.add_argument("--llvm-dir")
    parser.add_argument("--rocm-bc")
    parser.add_argument("--gpu-arch")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--opt-level", type=int, choices=range(4), default=3)
    args = parser.parse_args(argv)

    batch, kv_len, num_split = args.batch, args.kv_len, args.num_split
    if any(not 0 < n < 2**63 for n in (batch, kv_len, num_split)):
        raise ValueError("batch, kv_len and num_split must be positive signed i64 integers")
    if args.device < 0 or args.warmup < 0 or args.repeat <= 0 or args.fa_num_splits < 0:
        raise ValueError("device/warmup/fa_num_splits must be nonnegative; repeat must be positive")

    binaries = args.cubin or args.hsacopath
    expected_bins = 1 if num_split == 1 else 2
    if args.stage == "run":
        if binaries is None or len(binaries) != expected_bins:
            parser.error(f"--stage run with --num-split {num_split} requires {expected_bins} binary path(s)")
    elif binaries is not None:
        parser.error("--hsacopath/--cubin require --stage run")

    compile_opts = dict(
        compiler=args.compiler,
        codegen=args.codegen,
        output_dir=args.output_dir,
        timeout=args.timeout,
        opt_level=args.opt_level,
        llvm_dir=args.llvm_dir,
        rocm_bc=args.rocm_bc,
        gpu_arch=args.gpu_arch,
    )

    params = (
        f"op=MLA-Decode, B={batch}, H={HEADS}, H_kv={KV_HEADS}, S_kv={kv_len}, "
        f"D={D}, PE_DIM={PE_DIM}, dtype=fp16, BM={BM}, BN={BN}, "
        f"split_d={SPLIT_D}, BD={BD}, num_split={num_split}"
    )

    if args.stage == "compile":
        if num_split == 1:
            compiled = compile_kernel(mla_decode, stage="llvm", pipeline=args.pipeline, **compile_opts)
            print(params)
            print(f"LLVM IR 路径 = {compiled.llvm_ir}")
            return compiled.llvm_ir
        split = compile_kernel(mla_decode_split, stage="llvm", pipeline=args.pipeline, **compile_opts)
        combine = compile_kernel(mla_decode_combine, stage="llvm", **compile_opts)
        print(params)
        print(f"split LLVM IR 路径 = {split.llvm_ir}")
        print(f"combine LLVM IR 路径 = {combine.llvm_ir}")
        return split.llvm_ir, combine.llvm_ir

    import torch
    from weft._attention_runner import timing_summary
    from weft.runtime import Launcher, benchmark_attention

    if args.device >= torch.cuda.device_count():
        raise ValueError(f"GPU device {args.device} is unavailable")

    if args.stage == "run":
        if num_split == 1:
            compiled = load_kernel(binaries[0], metadata=mla_decode.metadata)
        else:
            split = load_kernel(binaries[0], metadata=mla_decode_split.metadata)
            combine = load_kernel(binaries[1], metadata=mla_decode_combine.metadata)
    else:
        if num_split == 1:
            compiled = compile_kernel(mla_decode, stage="hsaco", pipeline=args.pipeline, **compile_opts)
            print(f"binary={compiled.hsaco}")
        else:
            split = compile_kernel(mla_decode_split, stage="hsaco", pipeline=args.pipeline, **compile_opts)
            combine = compile_kernel(mla_decode_combine, stage="hsaco", **compile_opts)
            print(f"split binary={split.hsaco}\ncombine binary={combine.hsaco}")

    with Launcher.reuse_modules(args.device), torch.cuda.device(args.device), torch.inference_mode():
        torch.manual_seed(args.seed)
        q = torch.randn((batch, HEADS, D), device="cuda", dtype=torch.float16)
        q_pe = torch.randn((batch, HEADS, PE_DIM), device="cuda", dtype=torch.float16)
        kv = torch.randn((batch, kv_len, KV_HEADS, D), device="cuda", dtype=torch.float16)
        k_pe = torch.randn((batch, kv_len, KV_HEADS, PE_DIM), device="cuda", dtype=torch.float16)
        out = torch.full((batch, HEADS, D), float("nan"), device="cuda", dtype=torch.float16)
        kv_k, k_pe_k, kv_v = _kv_views(kv, k_pe)

        fa_so_path = os.environ.get("FA_SO_PATH")
        baseline_name, baseline = _build_baseline(
            args.baseline, fa_so_path, q, q_pe, kv, k_pe, kv_len, args.fa_num_splits
        )
        print(f"baseline={baseline_name}, causal=False", flush=True)

        def run_baseline_once():
            try:
                return baseline()
            except RuntimeError as exc:
                if fa_so_path and args.baseline != "pytorch":
                    raise RuntimeError(
                        f"{baseline_name} failed ({exc}). "
                        "Note: flash_attn-2.6.1+das.opt1.dtk2604's run_mha_fwd_mla only instantiates "
                        "(dim_qk=192, dim_v=128) and fwd_kvcache caps dim_qk <= 256; "
                        "use --baseline pytorch for absorbed MLA (dim_qk=576, dim_v=512)."
                    ) from exc
                raise

        if num_split == 1:
            with compiled.launch(q, q_pe, kv_k, k_pe_k, kv_v, out, kv_len, batch) as launch_mla:
                launch_mla()
                first_passed = torch.allclose(out, run_baseline_once(), atol=1e-2, rtol=1e-2)
                oref, baseline_ms, ours_ms = benchmark_attention(
                    baseline, launch_mla, warmup=args.warmup, repeat=args.repeat
                )
        else:
            output_partial = torch.empty((batch, HEADS, num_split, D), device="cuda", dtype=torch.float16)
            glse = torch.empty((batch, HEADS, num_split), device="cuda", dtype=torch.float32)
            partial_out_view = output_partial.permute(0, 2, 1, 3)  # [B, NS, HEADS, D]
            glse_out_view = glse.permute(0, 2, 1).unsqueeze(-1)    # [B, NS, HEADS, 1]
            glse_in_view = glse.unsqueeze(2)                       # [B, HEADS, 1, NS]
            with split.launch(q, q_pe, kv_k, k_pe_k, kv_v, partial_out_view, glse_out_view,
                              kv_len, num_split, batch) as launch_split, \
                 combine.launch(output_partial, glse_in_view, out,
                                num_split, batch) as launch_combine:
                def decode():
                    launch_split()
                    launch_combine()

                decode()
                first_passed = torch.allclose(out, run_baseline_once(), atol=1e-2, rtol=1e-2)
                oref, baseline_ms, ours_ms = benchmark_attention(
                    baseline, decode, warmup=args.warmup, repeat=args.repeat
                )

        passed = first_passed and torch.allclose(out, oref, atol=1e-2, rtol=1e-2)
        maxerror = (out.float() - oref.float()).abs().max().item()
        ours_stats = timing_summary(ours_ms)
        base_stats = timing_summary(baseline_ms)
        ours_med, base_med = ours_stats["median"], base_stats["median"]
        acc = base_med / ours_med if ours_med > 0 else None
        qk_flops = 2 * batch * HEADS * kv_len * (D + PE_DIM)
        pv_flops = 2 * batch * HEADS * kv_len * D
        tflops = (qk_flops + pv_flops) / (ours_med * 1e9) if ours_med > 0 else 0.0
        print("==== Pass =====" if passed else "==== Fail =====")
        print(f"maxerror={maxerror:.8g} (max absolute error)")
        print(f"ours (ms): min={ours_stats['min']:.6f}, median={ours_med:.6f}, "
              f"p90={ours_stats['p90']:.6f}, max={ours_stats['max']:.6f}, TFlops={tflops:.2f}")
        print(f"baseline (ms): min={base_stats['min']:.6f}, median={base_med:.6f}, "
              f"p90={base_stats['p90']:.6f}, max={base_stats['max']:.6f}")
        print(f"ours_ms={ours_med:.6f}, baseline_ms={base_med:.6f}, acc={acc}, {params}, "
              f"baseline={baseline_name}")
        if not passed:
            raise RuntimeError(f"MLA Decode result differs from {baseline_name}")
    return out


if __name__ == "__main__":
    run()
