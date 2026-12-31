"""演天 Swin V2 余弦窗口注意力，N=72，D=64。

PYTHONPATH=Weft/python python Weft/python/examples/swinv2_attn.py --stage compile
PYTHONPATH=Weft/python python Weft/python/examples/swinv2_attn.py --stage check
PYTHONPATH=Weft/python python Weft/python/examples/swinv2_attn.py --stage compile-run
PYTHONPATH=Weft/python python Weft/python/examples/swinv2_attn.py --stage run --hsaco fwd.hsaco bwd.hsaco

默认前向、反向各发射一次 Weft kernel，覆盖全部窗口。
编译前向和反向默认使用同目录下的 mha.causal.pipeline.json。
run 按顺序加载 swinv2_fused_fwd_v3 和 swinv2_fused_bwd_v3 两个 HSACO，均需按 256 线程编译。
默认验证小规模输入，加 --full 验证 High/Core 完整窗口数，--device 指定卡号。
run 和 compile-run 默认预热 10 轮、测量 50 轮。--repeat 0 只验证正确性。
正确性相对 PyTorch FP32 参考校验；GPU 计时默认以同目录 triton_swinv2_attn.py 为基线
（可用 --baseline pytorch 切回 PyTorch FP32），输出前向、反向、整轮中位耗时（ms）及加速比。
使用 torch.Event 分开测量整个算子和绑定参数后的 kernel。当前 runtime 在计时期间常驻模块。
check 默认不计时，可显式指定 --repeat 测量 CPU 解释执行时间。

v3 在 gfx936 上使用 64+16 的 Q/KV 分块、联合 softmax 和 LSE。
前后向按同一 Philox 计数器在核内生成 dropout。反向按 head 分组，最多 768 组左右，
对 dQ、dK 共用分块缩放后的 dZ，PyTorch 只需归并共享参数的局部梯度。
"""

from contextlib import ExitStack
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from types import FunctionType, SimpleNamespace

import torch

import weft.language as wl
from weft import (compile_kernel, compile_kernel_variants, kernel_global,
                  load_kernel, load_kernel_variants)
from weft.language import _BlockIdx


DEFAULT_PIPELINE = Path(__file__).with_name("mha.causal.pipeline.json")
N, D = 72, 64
LOG2E = 1.4426950408889634
B, H, W = wl.dim("batch"), wl.dim("heads"), wl.dim("windows")
# 传入的 Q/K/V 和 dQ/dK/dV 均为原始 (B_, N, 3, H, D) 的视图。
QKV = wl.global_mem((B, H, N, D), wl.f16, strides=(N*3*H*D, D, 3*H*D, 1), alignment=16)
QKVT = wl.global_mem((B, H, D, N), wl.f16, strides=(N*3*H*D, D, 1, 3*H*D), alignment=16)
Output = wl.global_mem((B, H, N, D), wl.f16, strides=(N*H*D, D, H*D, 1), alignment=16)
Scale = wl.global_mem((H, 1, 1), wl.f32, alignment=16)
Bias = wl.global_mem((H, N, N), wl.f32, alignment=16)
Mask = wl.global_mem((W, N, N), wl.f32, alignment=16)
Row = wl.global_mem((B, H, N, 1), wl.f32, alignment=16)
Col = wl.global_mem((B, H, 1, N), wl.f32, alignment=16)
OutputT = wl.global_mem((B, H, D, N), wl.f16, strides=(N*H*D, D, 1, H*D), alignment=16)

# 每个 block 的四个 wave64 沿 M 维分工。主块每个 wave 负责 16 行，
# 16 行尾块采用复制布局，仅第一个 wave 写回有效行。
Seed = wl.global_mem((1, 1), wl.i32)
Chunks = wl.dim("chunks")
DSPart = wl.global_mem((Chunks, H, 1, 1), wl.f32, alignment=16)
DRPart = wl.global_mem((Chunks, H, N, N), wl.f32, alignment=16)


@kernel_global(grid=(1, H, B), block=(256, 1, 1), block_warps=(4, 1),
               pipeline=DEFAULT_PIPELINE, attention_tiles=False,
               outputs=("O", "LSE", "RQ", "RK"),
               shm_max_budget= 32*1024 )
def swinv2_fused_fwd_v3(Q: QKV, KT: QKVT, V: QKV, S: Scale, RB: Bias, A: Mask,
                        RQ: Row, RK: Col, O: Output, LSE: Row,
                        batch: wl.index, heads: wl.index, windows: wl.index,
                        SeedPtr: Seed, drop_p: wl.f32, inv_keep: wl.f32,
                        HAS_MASK: wl.constexpr = True, USE_DROPOUT: wl.constexpr = True):
    b = _BlockIdx().z
    h = _BlockIdx().y
    if HAS_MASK:
        w = b % windows
    if USE_DROPOUT:
        seed = wl.load_u32(SeedPtr)
    scale = wl.load(S, starts=(h, 0, 0), shape=(1, 1))
    ks = ()
    vs = ()
    for j in wl.static_range(2):
        n = (64, 16)[j]
        col = j * 64
        km = wl.mem_mask(starts=(0, col), limits=(D, N), shape=(D, n))
        cm = wl.mem_mask(starts=(0, col), limits=(1, N), shape=(1, n))
        vm = wl.mem_mask(starts=(col, 0), limits=(N, D), shape=(n, D))
        k = wl.cast(wl.load(KT, starts=(b, h, 0, col), shape=(D, n), mask=km, other=0.), wl.f32)
        rk = wl.rsqrt(wl.max(wl.reduce(k * k, axis=0, kind="add"), 1e-24))
        wl.store(RK, rk, starts=(b, h, 0, col), mask=cm)
        ks = ks + (wl.cast(k * rk, wl.f16),)
        vs = vs + (wl.load(V, starts=(b, h, col, 0), shape=(n, D), mask=vm, other=0.),)

    for tile in wl.static_range(2):
        m = (64, 16)[tile]
        i = tile * 64
        qm = wl.mem_mask(starts=(i, 0), limits=(N, D), shape=(m, D))
        rm = wl.mem_mask(starts=(i, 0), limits=(N, 1), shape=(m, 1))
        q = wl.cast(wl.load(Q, starts=(b, h, i, 0), shape=(m, D), mask=qm, other=0.), wl.f32)
        rq = wl.rsqrt(wl.max(wl.reduce(q * q, axis=1, kind="add"), 1e-24))
        wl.store(RQ, rq, starts=(b, h, i, 0), mask=rm)
        qs = wl.cast(q * (rq * (scale * LOG2E)), wl.f16)
        scores = ()
        for j in wl.static_range(2):
            n = (64, 16)[j]
            col = j * 64
            sm = wl.mem_mask(starts=(i, col), limits=(N, N), shape=(m, n))
            dot = wl.gemm(qs, ks[j], wl.zeros((m, n), wl.f32))
            # 左块的列全部有效，越界只会发生在补齐的 Q 行。填 0 避免整行 -inf。
            fill = (0., float("-inf"))[j]
            bias = wl.load(RB, starts=(h, i, col), shape=(m, n), mask=sm, other=fill)
            score = dot + bias * LOG2E
            if HAS_MASK:
                mask = wl.load(A, starts=(w, i, col), shape=(m, n), mask=sm, other=0.)
                score = score + mask * LOG2E
            scores = scores + (score,)

        # 两个 KV 块共享一份最大值和分母，先归一化再做 PV。
        peak = wl.max(wl.reduce(scores[0], axis=1, kind="max"), wl.reduce(scores[1], axis=1, kind="max"))
        e0 = wl.exp2(scores[0] - peak)
        e1 = wl.exp2(scores[1] - peak)
        total = wl.reduce(e0, axis=1, kind="add") + wl.reduce(e1, axis=1, kind="add")
        wl.store(LSE, peak + wl.log2(total), starts=(b, h, i, 0), mask=rm)
        inv = 1. / total
        parts = ()
        for j in wl.static_range(2):
            n = (64, 16)[j]
            col = j * 64
            prob = (e0, e1)[j] * inv
            if USE_DROPOUT:
                keep = wl.mask(starts=((b * heads + h) * N + i, col), sizes=(m, n), dtype=wl.f32,
                               body=lambda r, c: wl.dropout_scale(seed, r * N + c,
                                                                  drop_p, inv_keep))
                prob = prob * keep
            p = wl.cast(prob, wl.f16)
            parts = parts + (wl.gemm(p, vs[j], wl.zeros((m, D), wl.f32)),)
        wl.store(O, wl.cast(parts[0] + parts[1], wl.f16), starts=(b, h, i, 0), mask=qm)


@kernel_global(grid=(1, H, Chunks), block=(256, 1, 1), block_warps=(4, 1),
               pipeline=DEFAULT_PIPELINE, attention_tiles=False,
               outputs=("DQ", "DK", "DV", "DS", "DR"))
def swinv2_fused_bwd_v3(
        Q: QKV, Key: QKV, QT: QKVT, KT: QKVT, VT: QKVT, S: Scale, RB: Bias, A: Mask,
        RQ: Row, RK: Row, RQT: Col, RKT: Col, LSE: Row, DO: Output, DOT: OutputT,
        DQ: QKV, DK: QKVT, DV: QKVT, DS: DSPart, DR: DRPart,
        batch: wl.index, heads: wl.index, windows: wl.index,
        SeedPtr: Seed, drop_p: wl.f32, inv_keep: wl.f32, chunks: wl.index,
        HAS_MASK: wl.constexpr = True, USE_DROPOUT: wl.constexpr = True):
    h = _BlockIdx().y
    if USE_DROPOUT:
        seed = wl.load_u32(SeedPtr)
    chunk = _BlockIdx().z
    scale = wl.load(S, starts=(h, 0, 0), shape=(1, 1))
    size = wl.udiv(batch + chunks - 1, chunks)
    first = chunk * size
    last = wl.minimum(first + size, batch)
    dr00 = wl.zeros((64, 64), wl.f32)
    dr01 = wl.zeros((64, 16), wl.f32)
    dr10 = wl.zeros((16, 64), wl.f32)
    dr11 = wl.zeros((16, 16), wl.f32)
    ds = wl.zeros((1, 1), wl.f32)
    for b in wl.PipelinedFor(first, last):
        if HAS_MASK:
            w = b % windows
        ks = ()
        kns = ()
        rks = ()
        vts = ()
        for j in wl.static_range(2):
            n = (64, 16)[j]
            col = j * 64
            km = wl.mem_mask(starts=(0, col), limits=(D, N), shape=(D, n))
            cm = wl.mem_mask(starts=(0, col), limits=(1, N), shape=(1, n))
            vm = wl.mem_mask(starts=(col, 0), limits=(N, D), shape=(n, D))
            nm = wl.mem_mask(starts=(col, 0), limits=(N, 1), shape=(n, 1))
            k = wl.load(KT, starts=(b, h, 0, col), shape=(D, n), mask=km, other=0.)
            rk = wl.load(RKT, starts=(b, h, 0, col), shape=(1, n), mask=cm, other=0.)
            key = wl.load(Key, starts=(b, h, col, 0), shape=(n, D), mask=vm, other=0.)
            rkey = wl.load(RK, starts=(b, h, col, 0), shape=(n, 1), mask=nm, other=0.)
            ks = ks + (wl.cast(wl.cast(k, wl.f32) * rk, wl.f16),)
            kns = kns + (wl.cast(wl.cast(key, wl.f32) * rkey, wl.f16),)
            rks = rks + (rk,)
            vts = vts + (wl.load(VT, starts=(b, h, 0, col), shape=(D, n), mask=km, other=0.),)

        for tile in wl.static_range(2):
            m = (64, 16)[tile]
            i = tile * 64
            qm = wl.mem_mask(starts=(i, 0), limits=(N, D), shape=(m, D))
            rm = wl.mem_mask(starts=(i, 0), limits=(N, 1), shape=(m, 1))
            q = wl.load(Q, starts=(b, h, i, 0), shape=(m, D), mask=qm, other=0.)
            rq = wl.load(RQ, starts=(b, h, i, 0), shape=(m, 1), mask=rm, other=0.)
            qh = wl.cast(q, wl.f32) * rq
            lse = wl.load(LSE, starts=(b, h, i, 0), shape=(m, 1), mask=rm, other=0.)
            do = wl.load(DO, starts=(b, h, i, 0), shape=(m, D), mask=qm, other=0.)
            cosines = ()
            probs = ()
            dps = ()
            pds = ()
            for j in wl.static_range(2):
                n = (64, 16)[j]
                col = j * 64
                sm = wl.mem_mask(starts=(i, col), limits=(N, N), shape=(m, n))
                cosine = wl.gemm(wl.cast(qh, wl.f16), ks[j], wl.zeros((m, n), wl.f32))
                bias = wl.load(RB, starts=(h, i, col), shape=(m, n), mask=sm, other=float("-inf"))
                scores = cosine * (scale * LOG2E) + bias * LOG2E
                if HAS_MASK:
                    mask = wl.load(A, starts=(w, i, col), shape=(m, n), mask=sm, other=0.)
                    scores = scores + mask * LOG2E
                p = wl.exp2(scores - lse)
                dp = wl.gemm(do, vts[j], wl.zeros((m, n), wl.f32))
                if USE_DROPOUT:
                    keep = wl.mask(starts=((b * heads + h) * N + i, col), sizes=(m, n), dtype=wl.f32,
                                   body=lambda r, c: wl.dropout_scale(seed, r * N + c,
                                                                      drop_p, inv_keep))
                    dp = dp * keep
                    pd = wl.cast(p * keep, wl.f16)
                else:
                    pd = wl.cast(p, wl.f16)
                cosines = cosines + (cosine,)
                probs = probs + (p,)
                dps = dps + (dp,)
                pds = pds + (pd,)

            delta = (wl.reduce(probs[0] * dps[0], axis=1, kind="add") +
                     wl.reduce(probs[1] * dps[1], axis=1, kind="add"))
            z0 = probs[0] * (dps[0] - delta)
            z1 = probs[1] * (dps[1] - delta)
            if tile == 0:
                dr00 = dr00 + z0
                dr01 = dr01 + z1
            else:
                dr10 = dr10 + z0
                dr11 = dr11 + z1
            ds_row = (wl.reduce(z0 * cosines[0], axis=1, kind="add") +
                      wl.reduce(z1 * cosines[1], axis=1, kind="add"))
            ds = ds + wl.reduce(ds_row, axis=0, kind="add")

            # 主块的 4 个 wave 合并行峰值，确保 dQ 和 dK 使用相同的 FP16 缩放。
            row_peak = wl.max(wl.reduce(wl.max(z0, z0 * -1.), axis=1, kind="max"),
                              wl.reduce(wl.max(z1, z1 * -1.), axis=1, kind="max"))
            peak = wl.max(wl.reduce(row_peak, axis=0, kind="max"), 1e-12)
            inv_peak = 1. / peak
            zs = (wl.cast(z0 * inv_peak, wl.f16), wl.cast(z1 * inv_peak, wl.f16))
            dq0 = wl.gemm(zs[0], kns[0], wl.zeros((m, D), wl.f32))
            dq1 = wl.gemm(zs[1], kns[1], wl.zeros((m, D), wl.f32))
            dq = (dq0 + dq1) * (peak * scale)
            dq = (dq - qh * wl.reduce(qh * dq, axis=1, kind="add")) * rq
            wl.store(DQ, wl.cast(dq, wl.f16), starts=(b, h, i, 0), mask=qm)

            qtm = wl.mem_mask(starts=(0, i), limits=(D, N), shape=(D, m))
            rtm = wl.mem_mask(starts=(0, i), limits=(1, wl.if_value(b < batch, N, 0)), shape=(1, m))
            qt = wl.load(QT, starts=(b, h, 0, i), shape=(D, m), mask=qtm, other=0.)
            rqt = wl.load(RQT, starts=(b, h, 0, i), shape=(1, m), mask=rtm, other=0.)
            qtn = wl.cast(wl.cast(qt, wl.f32) * rqt, wl.f16)
            dot = wl.load(DOT, starts=(b, h, 0, i), shape=(D, m), mask=qtm, other=0.)
            for j in wl.static_range(2):
                n = (64, 16)[j]
                col = j * 64
                dkt = wl.gemm(qtn, zs[j], wl.zeros((D, n), wl.f32)) * peak
                dvt = wl.gemm(dot, pds[j], wl.zeros((D, n), wl.f32))
                if tile == 0:
                    if j == 0:
                        dk0, dv0 = dkt, dvt
                    else:
                        dk1, dv1 = dkt, dvt
                else:
                    dk = ((dk0, dk1)[j] + dkt) * scale
                    dv = (dv0, dv1)[j] + dvt
                    kf = wl.cast(ks[j], wl.f32)
                    dk = (dk - kf * wl.reduce(kf * dk, axis=0, kind="add")) * rks[j]
                    km = wl.mem_mask(starts=(0, col), limits=(D, N), shape=(D, n))
                    wl.store(DK, wl.cast(dk, wl.f16), starts=(b, h, 0, col), mask=km)
                    wl.store(DV, wl.cast(dv, wl.f16), starts=(b, h, 0, col), mask=km)

    for tile in wl.static_range(2):
        for j in wl.static_range(2):
            i = tile * 64
            col = j * 64
            m = (64, 16)[tile]
            n = (64, 16)[j]
            sm = wl.mem_mask(starts=(i, col), limits=(N, N), shape=(m, n))
            wl.store(DR, ((dr00, dr01), (dr10, dr11))[tile][j], starts=(chunk, h, i, col), mask=sm)
    wl.store(DS, ds, starts=(chunk, h, 0, 0))


KERNELS = (swinv2_fused_fwd_v3, swinv2_fused_bwd_v3)
SPECIALIZATIONS = ((False, False), (True, False), (False, True), (True, True))


@lru_cache(maxsize=16)
def _specialize(kernel, has_mask, use_dropout):
    return kernel.specialize(HAS_MASK=bool(has_mask), USE_DROPOUT=bool(use_dropout))


def _forward_buffers(qkv):
    batch, _, _, heads, _ = qkv.shape
    out = qkv.new_empty((batch, N, heads * D))
    lse = qkv.new_empty((batch, heads, N, 1), dtype=torch.float32)
    return out, lse, torch.empty_like(lse), torch.empty_like(lse)


def _mask_args(mask, seed, p):
    # mask 为空时传入 bias[:1] 占位，并通过 HAS_MASK=False 编译期裁剪访存。
    return len(mask) or 1, seed.view(1, 1), p, 1. / (1. - p)


def _num_chunks(batch, heads):
    return min(batch, (768 + heads - 1) // heads)


def _qkv_views(qkv):
    return qkv.permute(2, 0, 3, 1, 4).unbind()


# 整个 batch 共用一次发射。窗口索引由前向 grid.z 和反向核内循环生成。
@torch.library.custom_op("weft::swinv2_attn", mutates_args=())
def _forward(qkv: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor,
             p: float, seed: torch.Tensor, fwd_hsaco: str, bwd_hsaco: str
             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, _, _, heads, _ = qkv.shape
    out, lse, rq, rk = _forward_buffers(qkv)
    o = out.view(batch, N, heads, D).transpose(1, 2)
    q, k, v = _qkv_views(qkv)
    has_mask = bool(len(mask))
    use_dropout = bool(p > 0.0)
    _launch(swinv2_fused_fwd_v3, q, k.mT, v, scale, bias, mask if has_mask else bias[:1],
            rq, rk.mT, o, lse, batch, heads, *_mask_args(mask, seed, p),
            hsaco=fwd_hsaco, has_mask=has_mask, use_dropout=use_dropout)
    return out, lse, rq, rk


@_forward.register_fake
def _forward_fake(qkv, scale, bias, mask, p, seed, fwd_hsaco, bwd_hsaco):
    return _forward_buffers(qkv)


@torch.library.custom_op("weft::swinv2_attn_bwd", mutates_args=())
def _backward(grad: torch.Tensor, qkv: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
              mask: torch.Tensor, seed: torch.Tensor, lse: torch.Tensor, rq: torch.Tensor,
              rk: torch.Tensor, p: float, bwd_hsaco: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, _, _, heads, _ = qkv.shape
    if not grad.is_contiguous():
        grad = grad.contiguous()
    do = grad.view(batch, N, heads, D).transpose(1, 2)
    dqkv = torch.empty_like(qkv)
    q, k, v = _qkv_views(qkv)
    dq, dk, dv = _qkv_views(dqkv)
    chunks = _num_chunks(batch, heads)
    ds = scale.new_empty((chunks, heads, 1, 1))
    dr = bias.new_empty((chunks, heads, N, N))
    has_mask = bool(len(mask))
    use_dropout = bool(p > 0.0)
    _launch(swinv2_fused_bwd_v3, q, k, q.mT, k.mT, v.mT, scale, bias, mask if has_mask else bias[:1],
            rq, rk, rq.mT, rk.mT, lse, do, do.mT, dq, dk.mT, dv.mT, ds, dr,
            batch, heads, *_mask_args(mask, seed, p), chunks,
            hsaco=bwd_hsaco, has_mask=has_mask, use_dropout=use_dropout)
    return dqkv, ds.sum(0), dr.sum(0)


@_backward.register_fake
def _backward_fake(grad, qkv, scale, bias, mask, seed, lse, rq, rk, p, bwd_hsaco):
    return torch.empty_like(qkv), torch.empty_like(scale), torch.empty_like(bias)


def _setup_context(ctx, inputs, output):
    qkv, scale, bias, mask, ctx.p, seed, _, ctx.bwd_hsaco = inputs
    _, lse, rq, rk = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(lse, rq, rk)
    ctx.save_for_backward(qkv, scale, bias, mask, seed, lse, rq, rk)


def _grad(ctx, grad, _dlse, _drq, _drk):
    grads = _backward(grad, *ctx.saved_tensors, ctx.p, ctx.bwd_hsaco)
    return (*grads, None, None, None, None, None)


_forward.register_autograd(_grad, setup_context=_setup_context)


def _philox_keep(seed, offset, p, inv_keep):
    """按 weft.philox_rand4x 的 4-way 偏移约定生成参考值，int64 保留每次 32 位乘法的高低位。"""
    word = 0xffffffff
    offset = offset.to(torch.int64) if torch.is_tensor(offset) else torch.tensor(offset, dtype=torch.int64)
    counter = (offset & word) >> 2
    lane = offset & 3
    x, y, u, v = counter, 0, 0, 0
    a, b = seed & word, 0
    for _ in range(10):
        ax, bu = x * 0xd2511f53, u * 0xcd9e8d57
        x, y = ((bu >> 32) & word) ^ y ^ a, bu & word
        u, v = ((ax >> 32) & word) ^ v ^ b, ax & word
        a, b = (a + 0x9e3779b9) & word, (b + 0xbb67ae85) & word
    words = torch.stack((x, y, u, v), dim=0)
    chosen = words.gather(0, lane.unsqueeze(0)).squeeze(0)
    random = torch.minimum(chosen, word - chosen).float() * 4.6566127342e-10
    return (random > p).float() * inv_keep


class _CpuTiles:
    """解释上述 kernel 使用的 Weft 操作，批量执行各个 head。"""

    f16, f32 = torch.float16, torch.float32
    exp2 = staticmethod(torch.exp2)
    log2 = staticmethod(torch.log2)
    rsqrt = staticmethod(torch.rsqrt)
    udiv = staticmethod(lambda x, y: x // y)
    load_u32 = staticmethod(lambda source: source.item() & 0xffffffff)

    @staticmethod
    def mask(*, starts, sizes, dtype, body):
        row, col = starts
        return body(row[..., None, None] + torch.arange(sizes[0])[:, None], col + torch.arange(sizes[1]))

    @staticmethod
    def dropout_scale(seed, offset, p, inv_keep):
        return _philox_keep(seed, offset, p, inv_keep) if p else 1.

    static_range = PipelinedFor = staticmethod(range)
    minimum = staticmethod(min)

    @staticmethod
    def if_value(condition, then, otherwise):
        return then if condition else otherwise

    @staticmethod
    def zeros(shape, dtype):
        return torch.zeros(shape, dtype=dtype)

    @staticmethod
    def cast(x, dtype):
        return x.to(dtype)

    @staticmethod
    def max(x, y):
        return torch.maximum(x, y) if torch.is_tensor(y) else x.clamp_min(y)

    @staticmethod
    def reduce(x, *, axis, kind):
        return {"max": torch.amax, "add": torch.sum}[kind](x, dim=axis - 2, keepdim=True)

    @staticmethod
    def gemm(a, b, acc):
        return a.float() @ b.float() + acc

    @staticmethod
    def mem_mask(*, starts, limits, shape):
        return tuple(max(0, min(n, end - start)) for start, end, n in zip(starts, limits, shape))

    @staticmethod
    def _region(starts, shape):
        i, j = starts[-2:]
        m, n = shape
        return (starts[:-2] or (Ellipsis,)) + (slice(i, i + m), slice(j, j + n))

    @classmethod
    def load(cls, source, *, starts, shape, mask=None, other=None):
        valid = mask or shape
        x = source[cls._region(starts, valid)]
        if valid == shape:
            return x
        m, n = valid
        return torch.nn.functional.pad(x, (0, shape[1] - n, 0, shape[0] - m), value=other)

    @classmethod
    def store(cls, destination, value, *, starts, mask=None):
        m, n = mask or value.shape[-2:]
        destination[cls._region(starts, (m, n))] = value[..., :m, :n]


@lru_cache(maxsize=32)
def _compiled(kernel, hsaco):
    if hsaco:
        return load_kernel(hsaco, metadata=kernel.metadata)
    return compile_kernel(kernel, stage="hsaco", gpu_arch="gfx936")


_CAPTURE = ContextVar("swinv2_benchmark_calls", default=None)


def _launch(kernel, *args, hsaco="", has_mask=None, use_dropout=None):
    target = (_specialize(kernel, has_mask, use_dropout)
              if has_mask is not None or use_dropout is not None else kernel)
    if hsaco or args[0].is_cuda:
        compiled = _compiled(target, hsaco)
        calls = _CAPTURE.get()
        if calls is not None:
            calls.append((compiled, args))
        compiled(*args)
        return
    # 复用装饰器捕获的原函数，局部替换 intrinsic，不改变全局 wl。
    from weft.metadata import evaluate

    meta = target.metadata
    dims = {a.name: v for a, v in zip(meta.arguments, args, strict=True) if a.name in meta.symbols}
    nx, ny, nz = meta.launch_config(**dims)["gridDims"]
    for arg, buf in zip(meta.arguments, args):
        if torch.is_tensor(buf):
            shape = tuple(evaluate(x, dims) for x in arg.type.shape)
            strides = tuple(evaluate(x, dims) for x in arg.type.physical_strides)
            if buf.shape != shape or any(n > 1 and a != s for n, a, s in zip(shape, buf.stride(), strides)):
                raise ValueError(f"{target.__name__}: invalid layout for {arg.name}")
    idx = SimpleNamespace(y=torch.arange(ny))
    scope = dict(target.globals(), wl=_CpuTiles, _BlockIdx=lambda: idx)
    body = FunctionType(target.function.__code__, scope)
    constexpr_kwargs = meta.constexpr_map
    # 仅 CPU 解释器分批执行，避免为完整 High 形状展开整个 grid。
    for idx.x in range(nx):
        if target.__name__ == swinv2_fused_bwd_v3.__name__:
            for idx.z in range(nz):
                body(*args, **constexpr_kwargs)
        else:
            for start in range(0, nz, 32):
                idx.z = torch.arange(start, min(start + 32, nz))[:, None]
                body(*args, **constexpr_kwargs)


@lru_cache(maxsize=16)
def _validated_hsaco_paths(fwd_path, bwd_path):
    result = []
    for kernel, path in zip(KERNELS, (fwd_path, bwd_path)):
        binary = Path(path).expanduser().resolve()
        if not binary.is_file() or not binary.stat().st_size:
            raise ValueError(f"{kernel.__name__}: missing or empty HSACO file: {binary}")
        result.append(str(binary))
    return tuple(result)


def _hsaco_paths(paths):
    if not isinstance(paths, (tuple, list)) or len(paths) != 2:
        raise ValueError("hsaco_paths requires FWD BWD")
    return _validated_hsaco_paths(str(paths[0]), str(paths[1]))


@lru_cache(maxsize=8)
def _discover_hsaco_variants(directory):
    """按 metadata.json 中的 constexpr 取值发现前/反向各特化版本的 HSACO。"""
    discovered = load_kernel_variants(directory)
    fwd_by_spec = {}
    bwd_by_spec = {}
    for (name, _), compiled in discovered.items():
        if name not in (swinv2_fused_fwd_v3.__name__, swinv2_fused_bwd_v3.__name__):
            continue
        cmap = compiled.metadata.constexpr_map
        if "HAS_MASK" not in cmap or "USE_DROPOUT" not in cmap:
            continue
        spec = (bool(cmap["HAS_MASK"]), bool(cmap["USE_DROPOUT"]))
        bucket = fwd_by_spec if name == swinv2_fused_fwd_v3.__name__ else bwd_by_spec
        bucket[spec] = str(compiled.hsaco)
    variants = {}
    for spec in sorted(set(fwd_by_spec) & set(bwd_by_spec)):
        variants[spec] = (fwd_by_spec[spec], bwd_by_spec[spec])
    if not variants:
        raise ValueError(
            f"no paired swinv2_fused_fwd_v3 / swinv2_fused_bwd_v3 HSACO variants "
            f"with metadata.json found in: {directory}")
    return variants


def _resolve_hsaco_pair(hsaco_paths, has_mask, use_dropout):
    if hsaco_paths is None:
        return ("", "")
    spec = (bool(has_mask), bool(use_dropout))
    if isinstance(hsaco_paths, (str, Path)):
        variants = _discover_hsaco_variants(str(Path(hsaco_paths).expanduser().resolve()))
        if spec not in variants:
            raise ValueError(
                f"missing compiled HSACO variant for HAS_MASK={spec[0]}, USE_DROPOUT={spec[1]}; "
                f"available={sorted(variants)}")
        return variants[spec]
    if isinstance(hsaco_paths, dict):
        if spec not in hsaco_paths:
            raise ValueError(
                f"missing HSACO variant for HAS_MASK={spec[0]}, USE_DROPOUT={spec[1]}; "
                f"available={sorted(hsaco_paths)}")
        return _hsaco_paths(hsaco_paths[spec])
    return _hsaco_paths(hsaco_paths)


@lru_cache(maxsize=16)
def _empty_mask(device):
    return torch.empty((0, N, N), dtype=torch.float32, device=device)


@lru_cache(maxsize=16)
def _zero_seed(device):
    return torch.zeros((1,), dtype=torch.int32, device=device)


def _is_compiling():
    compiler = getattr(torch, "compiler", None)
    return bool(compiler is not None and compiler.is_compiling())


def swinv2_fused_qkv_attention(qkv, scale, rel_bias, attn_mask=None, drop_p=0.0, training=True,
                               *, hsaco_paths=None):
    """(B_,72,3,H,64) -> (B_,72,H*64)。

    hsaco_paths 可选：
    - None：按 (HAS_MASK, USE_DROPOUT) 动态编译对应特化版本；
    - 目录路径（str/Path）：扫描 metadata.json 自动按 constexpr 分发对应 HSACO；
    - dict：{(has_mask, use_dropout): (fwd_hsaco, bwd_hsaco)}；
    - (fwd_hsaco, bwd_hsaco)：固定使用指定的一对二进制文件。
    """
    if qkv.ndim != 5 or qkv.shape[1:3] != (N, 3) or qkv.shape[-1] != D:
        raise ValueError(f"expected (B_,72,3,H,64), got {tuple(qkv.shape)}")
    batch, _, _, heads, _ = qkv.shape
    if not batch or not heads or scale.numel() != heads or rel_bias.shape != (heads, N, N):
        raise ValueError("expected positive B_, H, one scale per head and rel_bias[H,72,72]")
    if not 0 <= drop_p < 1:
        raise ValueError("drop_p must be in [0, 1)")
    if qkv.device.type != "cpu" and not (qkv.is_cuda and torch.version.hip):
        raise RuntimeError("SwinV2 requires HIP PyTorch or CPU DSL interpretation")
    compiling = _is_compiling()
    has_mask = attn_mask is not None
    if attn_mask is None:
        attn_mask = rel_bias.new_empty((0, N, N), dtype=torch.float32) if compiling else _empty_mask(qkv.device)
    else:
        if attn_mask.ndim != 3 or not len(attn_mask) or attn_mask.shape[1:] != (N, N):
            raise ValueError("expected attn_mask[nW,72,72] with nW > 0")
        if attn_mask.dtype != torch.float32:
            attn_mask = attn_mask.float()
        if not attn_mask.is_contiguous():
            attn_mask = attn_mask.contiguous()
    if any(x.device != qkv.device for x in (scale, rel_bias, attn_mask)):
        raise ValueError("all inputs must be on the same device")
    p = float(drop_p) if training else 0.
    use_dropout = p > 0.0
    binaries = _resolve_hsaco_pair(hsaco_paths, has_mask, use_dropout)
    if use_dropout:
        seed = torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32, device=qkv.device)
    else:
        seed = qkv.new_zeros((1,), dtype=torch.int32) if compiling else _zero_seed(qkv.device)
    if qkv.dtype != torch.float16:
        qkv = qkv.half()
    if not qkv.is_contiguous():
        qkv = qkv.contiguous()
    if scale.dtype != torch.float32:
        scale = scale.float()
    if scale.shape != (heads, 1, 1):
        scale = scale.reshape(heads, 1, 1)
    if not scale.is_contiguous():
        scale = scale.contiguous()
    if rel_bias.dtype != torch.float32:
        rel_bias = rel_bias.float()
    if not rel_bias.is_contiguous():
        rel_bias = rel_bias.contiguous()
    return _forward(qkv, scale, rel_bias, attn_mask, p, seed, *binaries)[0]


def _baseline(qkv, scale, bias, mask, p):
    """独立 FP32 PyTorch 参考，输出精度与 Weft 一致。"""
    import torch.nn.functional as F

    q, k, v = qkv.float().permute(2, 0, 3, 1, 4).unbind()
    scores = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).mT) * scale + bias
    if mask is not None:
        scores = scores + mask[torch.arange(len(qkv), device=qkv.device) % len(mask), None]
    prob = scores.softmax(-1)
    if p:
        seed = torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32, device=qkv.device).item()
        offsets = torch.arange(prob.numel(), device=qkv.device).view_as(prob)
        prob = prob * _philox_keep(seed, offsets, p, 1. / (1. - p))
    return (prob @ v).transpose(1, 2).flatten(2).half()


@lru_cache(maxsize=1)
def _triton_module():
    """延迟加载同目录 triton_swinv2_attn.py 模块，避免 CPU 校验强依赖 Triton。"""
    if __package__:
        try:
            from . import triton_swinv2_attn
            return triton_swinv2_attn
        except ImportError:
            pass
    try:
        import triton_swinv2_attn
        return triton_swinv2_attn
    except ImportError:
        import importlib.util
        import sys

        path = Path(__file__).with_name("triton_swinv2_attn.py")
        spec = importlib.util.spec_from_file_location("triton_swinv2_attn", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load Triton baseline from {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["triton_swinv2_attn"] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop("triton_swinv2_attn", None)
            raise
        return module


def _triton_attention():
    return _triton_module().swinv2_fused_qkv_attention


def _triton_baseline(qkv, scale, bias, mask, drop_p, training):
    """Triton 融合 Swin V2 注意力基线（来自 triton_swinv2_attn.py）。"""
    return _triton_attention()(qkv, scale, bias, mask, drop_p, training)


def _validate(weft_fn, baseline_fn, inputs, grad):
    # 先对齐 dropout 种子并检查首次结果，计时循环不包含重置 RNG 或误差统计。
    torch.manual_seed(123)
    actual = weft_fn()
    grads = torch.autograd.grad(actual, inputs, grad)
    torch.manual_seed(123)
    expected = baseline_fn()
    refs = torch.autograd.grad(expected, inputs, grad)
    errors = []
    for name, got, ref in zip(("out", "dqkv", "d_scale", "d_rel_bias"), (actual, *grads), (expected, *refs)):
        diff = got.float() - ref.float()
        rel = (diff.norm() / ref.float().norm().clamp_min(1e-12)).item()
        errors.append(f"{name}={rel:.3g}")
        if got.shape != ref.shape or got.dtype != ref.dtype or not rel < 0.002:
            raise AssertionError(f"{name}: relative L2={rel}, max abs={diff.abs().max().item()}")
    return ", ".join(errors)


def _benchmark(weft_fn, baseline_fn, inputs, grad, warmup, repeat):
    """交替测量两种实现。每轮重建计算图，整轮中位数直接从首尾时间差统计。"""
    from statistics import median
    from time import perf_counter_ns

    stream = torch.cuda.current_stream(grad.device) if grad.is_cuda else None
    if stream is not None:
        start, middle, end = (torch.Event(device=grad.device, enable_timing=True) for _ in range(3))
        for event in (start, middle, end):
            event.record(stream)

    def measure(fn):
        if stream is not None:
            start.record(stream)
        else:
            t0 = perf_counter_ns()
        out = fn()
        if stream is not None:
            middle.record(stream)
        else:
            t1 = perf_counter_ns()
        # 保留梯度引用到本轮计时结束，避免把回收输出的开销算入反向。
        _grads = torch.autograd.grad(out, inputs, grad)
        if stream is not None:
            end.record(stream)
            end.synchronize()
            return start.elapsed_time(middle), middle.elapsed_time(end), start.elapsed_time(end)
        t2 = perf_counter_ns()
        return (t1 - t0) / 1e6, (t2 - t1) / 1e6, (t2 - t0) / 1e6

    methods = (("weft", weft_fn), ("baseline", baseline_fn))
    samples = {name: [] for name, _ in methods}
    for _ in range(warmup):
        for _, fn in methods:
            torch.autograd.grad(fn(), inputs, grad)
    if stream is not None:
        stream.synchronize()
    for i in range(repeat):
        for name, fn in (methods if i % 2 == 0 else methods[::-1]):
            samples[name].append(measure(fn))
    return {name: tuple(median(column) for column in zip(*rows)) for name, rows in samples.items()}


def _time_single_kernel(fn, device, warmup, repeat):
    """参数和流固定，仅重放单个 GPU kernel。预热后将所有事件连续入队再统一同步。"""
    from statistics import median

    stream = torch.cuda.current_stream(device)
    events = [(torch.Event(device=device, enable_timing=True),
               torch.Event(device=device, enable_timing=True))
              for _ in range(repeat)]
    for start, end in events:
        start.record(stream)
        end.record(stream)
    for _ in range(warmup):
        fn()
    for start, end in events:
        start.record(stream)
        fn()
        end.record(stream)
    events[-1][1].synchronize()
    return median(start.elapsed_time(end) for start, end in events)


def _triton_kernel_launchers(qkv, scale, bias, mask, grad, drop_p, training):
    """为 Triton 前/反向纯 kernel 预分配 buffer 并返回 (fwd_fn, bwd_fn) 闭包。"""
    triton_mod = _triton_module()
    with torch.no_grad():
        qkv16 = qkv.detach().to(torch.float16)
        if qkv16.stride(-1) != 1:
            qkv16 = qkv16.contiguous()
        scale_1d = scale.detach().reshape(-1).contiguous()
        rel_bias = bias.detach().contiguous()

        b_total, n_len, _, heads, d_len = qkv16.shape
        out_4d = torch.empty((b_total, n_len, heads, d_len), dtype=qkv16.dtype, device=qkv16.device)
        lse = torch.empty((b_total * heads, n_len), dtype=torch.float32, device=qkv16.device)
        rq = torch.empty((b_total * heads, n_len), dtype=torch.float32, device=qkv16.device)
        rk = torch.empty((b_total * heads, n_len), dtype=torch.float32, device=qkv16.device)

        use_drop = bool(training and drop_p > 0.0)
        if use_drop:
            seed_t = torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32, device=qkv16.device)
        else:
            seed_t = torch.zeros((1,), dtype=torch.int32, device=qkv16.device)

        has_mask = mask is not None
        if has_mask:
            mk = mask.detach().contiguous()
            nw = mk.shape[0]
            mk_strides = (mk.stride(0), mk.stride(1), mk.stride(2))
        else:
            mk = rel_bias
            nw = 1
            mk_strides = (0, 0, 0)

        inv_keep = 1.0 / (1.0 - drop_p) if use_drop else 1.0
        fwd_runner = triton_mod._swinv2_fwd_64_16_kernel[(b_total * heads,)]
        fwd_args = (
            qkv16, scale_1d, rel_bias, mk, seed_t, out_4d, lse, rq, rk,
            qkv16.stride(0), qkv16.stride(1), qkv16.stride(2), qkv16.stride(3), qkv16.stride(4),
            out_4d.stride(0), out_4d.stride(1), out_4d.stride(2), out_4d.stride(3),
            rel_bias.stride(0), rel_bias.stride(1), rel_bias.stride(2),
            mk_strides[0], mk_strides[1], mk_strides[2],
            heads, nw,
        )
        fwd_kwargs = dict(
            HAS_MASK=has_mask,
            USE_DROPOUT=use_drop,
            drop_p=float(drop_p),
            inv_keep_p=float(inv_keep),
            N=N,
            D=D,
            num_warps=4,
        )

        do_4d = grad.detach().contiguous().view(b_total, n_len, heads, d_len)
        dqkv = torch.empty((b_total, n_len, 3, heads, d_len), dtype=qkv16.dtype, device=qkv16.device)
        num_chunks = min(b_total, max(1, (768 + heads - 1) // heads))
        d_scale_part = torch.empty((num_chunks, heads), dtype=torch.float32, device=qkv16.device)
        d_rb_part = torch.empty((num_chunks, heads, n_len, n_len), dtype=torch.float32, device=qkv16.device)

        bwd_runner = triton_mod._swinv2_bwd_64_16_unified_kernel[(heads, num_chunks)]
        bwd_args = (
            qkv16, scale_1d, rel_bias, mk, seed_t, lse, rq, rk,
            do_4d, dqkv, d_scale_part, d_rb_part,
            qkv16.stride(0), qkv16.stride(1), qkv16.stride(2), qkv16.stride(3), qkv16.stride(4),
            do_4d.stride(0), do_4d.stride(1), do_4d.stride(2), do_4d.stride(3),
            dqkv.stride(0), dqkv.stride(1), dqkv.stride(2), dqkv.stride(3), dqkv.stride(4),
            rel_bias.stride(0), rel_bias.stride(1), rel_bias.stride(2),
            mk_strides[0], mk_strides[1], mk_strides[2],
            b_total, heads, nw, num_chunks,
        )
        bwd_kwargs = dict(
            HAS_MASK=has_mask,
            USE_DROPOUT=use_drop,
            drop_p=float(drop_p),
            inv_keep_p=float(inv_keep),
            N=N,
            D=D,
            num_warps=4,
        )

    def fwd_fn():
        fwd_runner(*fwd_args, **fwd_kwargs)

    def bwd_fn():
        bwd_runner(*bwd_args, **bwd_kwargs)

    return fwd_fn, bwd_fn


def _pure_kernel_benchmark(calls, triton_launchers, device, warmup, repeat):
    """分别测量 Weft 与 Triton 前向、反向纯 GPU kernel 的中位耗时（ms）。"""
    stream = torch.cuda.current_stream(device)
    with ExitStack() as stack:
        weft_fwd, weft_bwd = (stack.enter_context(binary.launch(*args)) for binary, args in calls)
        if triton_launchers is not None:
            triton_fwd, triton_bwd = triton_launchers
            # 先执行一轮确保 Triton JIT 完成编译，且 lse/rq/rk 已写入有效数值。
            triton_fwd()
            triton_bwd()
            stream.synchronize()
            weft_fwd_ms = _time_single_kernel(weft_fwd, device, warmup, repeat)
            triton_fwd_ms = _time_single_kernel(triton_fwd, device, warmup, repeat)
            weft_bwd_ms = _time_single_kernel(weft_bwd, device, warmup, repeat)
            triton_bwd_ms = _time_single_kernel(triton_bwd, device, warmup, repeat)
            return {
                "weft": (weft_fwd_ms, weft_bwd_ms),
                "triton": (triton_fwd_ms, triton_bwd_ms),
            }
        weft_fwd_ms = _time_single_kernel(weft_fwd, device, warmup, repeat)
        weft_bwd_ms = _time_single_kernel(weft_bwd, device, warmup, repeat)
        return {"weft": (weft_fwd_ms, weft_bwd_ms), "triton": None}


def _check(batch, heads, windows, device, drop_p=0., training=True, *, hsaco_paths=None,
           warmup=0, repeat=0, baseline=None):
    from weft.runtime import Launcher

    torch.manual_seed(42)
    qkv = torch.randn(batch, N, 3, heads, D, dtype=torch.float16, device=device, requires_grad=True)
    scale = torch.linspace(1., 10., heads, device=device).view(heads, 1, 1).requires_grad_()
    bias = torch.randn(heads, N, N, device=device, requires_grad=True)
    mask = None
    if windows:
        region = torch.randint(0, 3, (windows, N), device=device)
        mask = (region[:, :, None] != region[:, None, :]).float() * -100.
    grad = torch.randn(batch, N, heads * D, device=device, dtype=torch.float16)
    inputs = (qkv, scale, bias)

    def weft_fn():
        return swinv2_fused_qkv_attention(*inputs, mask, drop_p, training, hsaco_paths=hsaco_paths)

    def reference_fn():
        return _baseline(*inputs, mask, drop_p if training else 0.)

    use_triton = (baseline == "triton") if baseline is not None else bool(qkv.is_cuda)
    if use_triton:
        def bench_baseline_fn():
            return _triton_baseline(*inputs, mask, drop_p, training)
    else:
        bench_baseline_fn = reference_fn

    case = f"B_={batch} H={heads} nW={windows} drop_p={drop_p} training={training}"
    # 首次校验完成编译。直接在所选设备的当前流上计时，兼容旧版 Weft runtime。
    with ExitStack() as stack:
        calls = []
        if qkv.is_cuda:
            stack.enter_context(torch.cuda.device(qkv.device))
            if repeat:
                # GPU 反向默认可在工作线程执行，无法继承调用线程中记录
                # kernel 参数和常驻模块的 ContextVar。仅在计时期间限制线程。
                stack.enter_context(torch.autograd.set_multithreading_enabled(False))
                if hasattr(Launcher, "reuse_modules"):
                    stack.enter_context(Launcher.reuse_modules(qkv.device))
        token = _CAPTURE.set(calls if qkv.is_cuda and repeat else None)
        try:
            errors = _validate(weft_fn, reference_fn, inputs, grad)
        finally:
            _CAPTURE.reset(token)
        print(f"PASS {case} | relative L2: {errors}", flush=True)
        if not repeat:
            return
        if qkv.is_cuda:
            print("\n  --- PureKernel ---", flush=True)
            if len(calls) == 2:
                triton_launchers = (
                    _triton_kernel_launchers(qkv, scale, bias, mask, grad, drop_p, training)
                    if use_triton else None
                )
                pk = _pure_kernel_benchmark(calls, triton_launchers, qkv.device, warmup, repeat)
                if pk["triton"] is not None:
                    for phase, ours, ref in zip(("fwd", "bwd"), pk["weft"], pk["triton"]):
                        speedup = f"{ref / ours:.3f}x" if ours > 0 else "n/a"
                        print(f"  {phase:<5} median | weft_ms={ours:9.6f}  triton_ms={ref:9.6f}  "
                              f"speedup={speedup}", flush=True)
                else:
                    for phase, ours in zip(("fwd", "bwd"), pk["weft"]):
                        print(f"  {phase:<5} median | weft_ms={ours:9.6f}", flush=True)
            else:
                print(f"  skipped | expected 2 launches, captured {len(calls)}", flush=True)
            calls.clear()
        result = _benchmark(weft_fn, bench_baseline_fn, inputs, grad, warmup, repeat)
    base_col = "triton_ms" if use_triton else "pytorch_ms"
    print("\n  --- E2E ---", flush=True)
    for phase, ours, ref in zip(("fwd", "bwd", "total"), result["weft"], result["baseline"]):
        speedup = f"{ref / ours:.3f}x" if ours > 0 else "n/a"
        print(f"  {phase:<5} median | weft_ms={ours:9.6f}  {base_col}={ref:9.6f}  speedup={speedup}",
              flush=True)
    print(flush=True)
    return result


def run(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Weft Swin V2 cosine window attention")
    parser.add_argument("--stage", choices=("compile", "check", "compile-run", "run"), default="check",
                        help="compile to LLVM, check DSL on CPU, build and check on HIP, or check existing HSACOs")
    parser.add_argument("--hsaco", "--hsacopath", nargs=2, metavar=("FWD", "BWD"),
                        help="forward and backward v3 binaries for --stage run")
    parser.add_argument("--hsaco-dir",
                        help="directory of specialized build outputs (with metadata.json) for --stage run")
    parser.add_argument("--fwd-hsaco", "--hsaco-fwd", help="forward binary")
    parser.add_argument("--bwd-hsaco", "--hsaco-bwd", help="fused backward binary")
    parser.add_argument("--device", type=int, default=0, help="HIP device index")
    parser.add_argument("--warmup", type=int, default=10, help="warmup pairs before timing (default: 10)")
    parser.add_argument("--repeat", type=int, help="timed pairs (HIP default: 50, CPU default: 0, 0 disables timing)")
    parser.add_argument("--baseline", choices=("triton", "pytorch"),
                        help="timing baseline (HIP default: triton, CPU default: pytorch)")
    parser.add_argument("--output-dir", help="LLVM build directory for --stage compile")
    parser.add_argument("--full", action="store_true", help="test 900 High and 225 Core windows")
    args = parser.parse_args(argv)
    if args.repeat is None:
        args.repeat = 50 if args.stage in ("run", "compile-run") else 0
    if args.warmup < 0 or args.repeat < 0:
        parser.error("--warmup and --repeat must be nonnegative")
    named = (args.fwd_hsaco, args.bwd_hsaco)
    paths = None
    if args.stage == "run":
        modes = sum(bool(x) for x in (args.hsaco, args.hsaco_dir, any(named)))
        if modes > 1:
            parser.error("use either --hsaco, --hsaco-dir, or named HSACO options")
        if modes == 0 or (any(named) and not all(named)):
            parser.error("--stage run requires --hsaco FWD BWD, --hsaco-dir DIR, or matching named options")
        try:
            if args.hsaco_dir:
                paths = _discover_hsaco_variants(str(Path(args.hsaco_dir).expanduser().resolve()))
            else:
                paths = _hsaco_paths(args.hsaco or named)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    elif args.hsaco or args.hsaco_dir or any(named):
        parser.error("HSACO paths require --stage run")
    if args.stage == "compile":
        specs = [{"HAS_MASK": has_mask, "USE_DROPOUT": use_dropout}
                 for has_mask, use_dropout in SPECIALIZATIONS]
        for kernel in KERNELS:
            bundle = compile_kernel_variants(
                kernel, specs, stage="llvm", output_dir=args.output_dir, gpu_arch="gfx936")
            symbols = ", ".join(item.metadata.symbol for item in bundle.variants)
            print(f"{kernel.__name__} -> {bundle.llvm_ir} (variants: {symbols})", flush=True)
        return
    if args.stage in ("compile-run", "run"):
        from weft.runtime import require_hip
        require_hip()
        if not 0 <= args.device < torch.cuda.device_count():
            parser.error(f"HIP device {args.device} is unavailable")
        device = f"cuda:{args.device}"
        if isinstance(paths, dict):
            for (has_mask, use_dropout), (fwd_path, bwd_path) in sorted(paths.items()):
                print(f"[HAS_MASK={has_mask}, USE_DROPOUT={use_dropout}] "
                      f"{swinv2_fused_fwd_v3.__name__} = {fwd_path}", flush=True)
                print(f"[HAS_MASK={has_mask}, USE_DROPOUT={use_dropout}] "
                      f"{swinv2_fused_bwd_v3.__name__} = {bwd_path}", flush=True)
        elif paths:
            for kernel, path in zip(KERNELS, paths):
                print(f"{kernel.__name__} = {path}", flush=True)
    else:
        device = "cpu"
        torch.set_num_threads(min(torch.get_num_threads(), 8))
        for kernel in KERNELS:
            for has_mask, use_dropout in SPECIALIZATIONS:
                wl.compile(_specialize(kernel, has_mask, use_dropout))
    print(f"Checking {args.stage} on {device} against PyTorch FP32 (relative L2 < 0.002)", flush=True)
    if args.repeat:
        timer = "CPU DSL interpreter (wall clock)"
        if device != "cpu":
            from weft.runtime import Launcher
            mode = "resident modules" if hasattr(Launcher, "reuse_modules") else "per-call module load"
            timer = f"torch.Event (kernel-only + full operator with {mode})"
        baseline_name = args.baseline or ("triton" if device != "cpu" else "pytorch")
        baseline_label = "Triton (triton_swinv2_attn)" if baseline_name == "triton" else "PyTorch FP32"
        print(f"Timing: {timer}, warmup={args.warmup}, repeat={args.repeat}, "
              f"baseline={baseline_label}, speedup=baseline_ms/weft_ms", flush=True)
    options = dict(hsaco_paths=paths, warmup=args.warmup, repeat=args.repeat)
    if args.baseline is not None:
        options["baseline"] = args.baseline
    for heads, windows in ((12, 900), (24, 225)):
        for masked in (False, True):
            _check(windows if args.full else 4, heads,
                   (windows if args.full else 2) if masked else 0, device, **options)
    _check(4, 12, 2, device, drop_p=0.25, **options)
    _check(4, 24, 2, device, drop_p=0.25, training=False, **options)
    print("PASS: all six forward and backward checks passed.", flush=True)


if __name__ == "__main__":
    run()
