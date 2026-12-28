"""演天 Swin V2 余弦窗口注意力，N=72，D=64。

PYTHONPATH=Weft/python python Weft/python/examples/swinv2_attn.py --stage compile
PYTHONPATH=Weft/python python Weft/python/examples/swinv2_attn.py --stage check
PYTHONPATH=Weft/python python Weft/python/examples/swinv2_attn.py --stage compile-run
PYTHONPATH=Weft/python python Weft/python/examples/swinv2_attn.py --stage run --hsaco fwd.hsaco bwd.hsaco

默认前向、反向各发射一次 Weft kernel，覆盖全部窗口。
编译前向和反向默认使用同目录下的 mha.causal.pipeline.json。
run 也接受旧版三个二进制文件，按 fwd、bwd_q、bwd_kv 排列，各发射一次。
新二进制的入口名分别为 swinv2_fused_fwd_v3 和 swinv2_fused_bwd_v3。
默认验证小规模输入，加 --full 验证 High/Core 完整窗口数，--device 指定卡号。
run 和 compile-run 默认预热 10 轮、测量 50 轮。--repeat 0 只验证正确性。
输出 Weft 与 PyTorch FP32 的前向、反向、整轮中位耗时（ms）及加速比。
使用 torch.Event 分开测量整个算子和绑定参数后的 kernel。当前 runtime 在计时期间常驻模块。
run 自动识别旧版双文件入口，可直接测原 HSACO。使用新分块时需重新生成两个 HSACO。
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
from weft import compile_kernel, kernel_global, load_kernel
from weft.language import _BlockIdx
from weft.metadata import KernelArgument, KernelMetadata


DEFAULT_PIPELINE = Path(__file__).with_name("mha.causal.pipeline.json")
N, D = 72, 64
LOG2E = 1.4426950408889634
B, H, W = wl.dim("batch"), wl.dim("heads"), wl.dim("windows")
R = wl.dim("drop_rows")
# 传入的 Q/K/V 和 dQ/dK/dV 均为原始 (B_, N, 3, H, D) 的视图。
QKV = wl.global_mem((B, H, N, D), wl.f16, strides=(N*3*H*D, D, 3*H*D, 1))
QKVT = wl.global_mem((B, H, D, N), wl.f16, strides=(N*3*H*D, D, 1, 3*H*D))
Output = wl.global_mem((B, H, N, D), wl.f16, strides=(N*H*D, D, H*D, 1))
Scale = wl.global_mem((H, 1, 1), wl.f32)
Bias = wl.global_mem((H, N, N), wl.f32)
Mask = wl.global_mem((W, N, N), wl.f32)
Drop = wl.global_mem((R, N, N), wl.f32)
Row = wl.global_mem((B, H, N, 1), wl.f32)
Col = wl.global_mem((B, H, 1, N), wl.f32)
OutputT = wl.global_mem((B, H, D, N), wl.f16, strides=(N*H*D, D, 1, H*D))
BiasT = wl.global_mem((H, N, N), wl.f32, strides=(N*N, 1, N))
CHUNK = 8
C = wl.cdiv(B, CHUNK)
ScalePart = wl.global_mem((C, H, N, 1), wl.f32)
BiasPart = wl.global_mem((C, H, N, N), wl.f32)
# mode=1 时零步长占位，屏蔽全部访存，直接填充 0 或 1。mode=2 时读取实际输入。
MS = (wl.dim("mask_mode") - 1) * N * N
TS = (wl.dim("drop_mode") - 1) * N * N
BatchMask = wl.global_mem((B, N, N), wl.f32, strides=(MS, N, 1))
BatchMaskT = wl.global_mem((B, N, N), wl.f32, strides=(MS, 1, N))
Keep = wl.global_mem((B, H, N, N), wl.f32, strides=(H*TS, TS, N, 1))
KeepT = wl.global_mem((B, H, N, N), wl.f32, strides=(H*TS, TS, 1, N))


# v3 使用与 Triton 一致的四个子块。16×16 的最小子块只需一个 wave64。
Seed = wl.global_mem((1, 1), wl.i32)
Chunks = wl.dim("chunks")
DSPart = wl.global_mem((Chunks, H, 1, 1), wl.f32)
DRPart = wl.global_mem((Chunks, H, N, N), wl.f32)


@kernel_global(grid=(1, H, B), block=(64, 1, 1), block_warps=(1, 1),
               pipeline=DEFAULT_PIPELINE, attention_tiles=False,
               outputs=("O", "LSE", "RQ", "RK"))
def swinv2_fused_fwd_v3(Q: QKV, KT: QKVT, V: QKV, S: Scale, RB: Bias, A: Mask,
                        RQ: Row, RK: Col, O: Output, LSE: Row,
                        batch: wl.index, heads: wl.index, windows: wl.index, has_mask: wl.index,
                        SeedPtr: Seed, drop_p: wl.f32, inv_keep: wl.f32):
    b = _BlockIdx().z
    h = _BlockIdx().y
    w = b % windows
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
            am = wl.mem_mask(starts=(i, col), limits=(N, has_mask * N), shape=(m, n))
            dot = wl.gemm(qs, ks[j], wl.zeros((m, n), wl.f32))
            # 左块的列全部有效，越界只会发生在补齐的 Q 行。填 0 避免整行 -inf。
            fill = (0., float("-inf"))[j]
            bias = wl.load(RB, starts=(h, i, col), shape=(m, n), mask=sm, other=fill)
            mask = wl.load(A, starts=(w, i, col), shape=(m, n), mask=am, other=0.)
            scores = scores + (dot + bias * LOG2E + mask * LOG2E,)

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
            keep = wl.mask(starts=((b * heads + h) * N + i, col), sizes=(m, n), dtype=wl.f32,
                           body=lambda r, c: wl.dropout_scale(seed, r * N + c,
                                                              drop_p, inv_keep))
            p = wl.cast((e0, e1)[j] * inv * keep, wl.f16)
            parts = parts + (wl.gemm(p, vs[j], wl.zeros((m, D), wl.f32)),)
        wl.store(O, wl.cast(parts[0] + parts[1], wl.f16), starts=(b, h, i, 0), mask=qm)


@kernel_global(grid=(1, H, Chunks), block=(64, 1, 1), block_warps=(1, 1),
               pipeline=DEFAULT_PIPELINE, attention_tiles=False,
               outputs=("DQ", "DK", "DV", "DS", "DR"))
def swinv2_fused_bwd_v3(
        Q: QKV, Key: QKV, QT: QKVT, KT: QKVT, VT: QKVT, S: Scale, RB: Bias, A: Mask,
        RQ: Row, RK: Row, RQT: Col, RKT: Col, LSE: Row, DO: Output, DOT: OutputT,
        DQ: QKV, DK: QKVT, DV: QKVT, DS: DSPart, DR: DRPart,
        batch: wl.index, heads: wl.index, windows: wl.index, has_mask: wl.index,
        SeedPtr: Seed, drop_p: wl.f32, inv_keep: wl.f32, chunks: wl.index):
    h = _BlockIdx().y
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
                am = wl.mem_mask(starts=(i, col), limits=(N, has_mask * N), shape=(m, n))
                cosine = wl.gemm(wl.cast(qh, wl.f16), ks[j], wl.zeros((m, n), wl.f32))
                bias = wl.load(RB, starts=(h, i, col), shape=(m, n), mask=sm, other=float("-inf"))
                mask = wl.load(A, starts=(w, i, col), shape=(m, n), mask=am, other=0.)
                scores = cosine * (scale * LOG2E) + bias * LOG2E + mask * LOG2E
                p = wl.exp2(scores - lse)
                keep = wl.mask(starts=((b * heads + h) * N + i, col), sizes=(m, n), dtype=wl.f32,
                               body=lambda r, c: wl.dropout_scale(seed, r * N + c,
                                                                  drop_p, inv_keep))
                dp = wl.gemm(do, vts[j], wl.zeros((m, n), wl.f32)) * keep
                cosines = cosines + (cosine,)
                probs = probs + (p,)
                dps = dps + (dp,)
                pds = pds + (wl.cast(p * keep, wl.f16),)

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

            # 整个 Q 块共享一个峰值，dQ 和 dK 都在转 FP16 前缩放。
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
swinv2_fused_fwd, swinv2_fused_bwd = KERNELS


def _forward_buffers(qkv, old=False):
    batch, _, _, heads, _ = qkv.shape
    out = qkv.new_empty((batch, N, heads * D))
    stats = qkv.new_empty((batch, heads, N, 1), dtype=torch.float32)
    total = torch.empty_like(stats) if old else stats.new_empty((0,))
    return out, stats, total, torch.empty_like(stats), torch.empty_like(stats)


def _v3_args(mask, seed, p):
    # 未启用 mask 时借用 bias 的第一块作为占位，所有 mask 访存都被屏蔽。
    return (len(mask) or 1, int(bool(len(mask))), seed.view(1, 1), p, 1. / (1. - p))


def _num_chunks(batch, heads):
    return min(batch, (768 + heads - 1) // heads)


def _mask_inputs(qkv, mask, p, seed):
    # 空 mask 表示不加偏置。此时借用占位视图，避免发射清零或填 1 的 kernel。
    batch, _, _, heads, _ = qkv.shape
    mask_mode = 2 if len(mask) else 1
    if not len(mask):
        mask = qkv.new_empty((N, N), dtype=torch.float32).expand(batch, N, N)
    if not p:
        keep = mask[0].expand(batch, heads, N, N)
        return mask, keep, mask_mode, 1
    return mask, _dropout(qkv, p, seed), mask_mode, 2


def _dropout(qkv, p, seed):
    batch, _, _, heads, _ = qkv.shape
    rng = torch.Generator(device=qkv.device).manual_seed(seed.item())
    keep = torch.rand((batch, heads, N, N), device=qkv.device, dtype=torch.float32, generator=rng)
    return keep.gt_(p).div_(1. - p)


def _qkv_views(qkv):
    return qkv.permute(2, 0, 3, 1, 4).unbind()


# 整个 batch 共用一次发射。窗口索引由前向 grid.z 和反向核内循环生成。
@torch.library.custom_op("weft::swinv2_attn", mutates_args=())
def _forward(qkv: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor,
             p: float, seed: torch.Tensor, fwd_hsaco: str, bwd_hsaco: str
             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, _, _, heads, _ = qkv.shape
    version = _abi(fwd_hsaco, "fwd")
    if version != _abi(bwd_hsaco, "bwd"):
        raise ValueError("forward and backward HSACO versions must match")
    out, maximum, total, rq, rk = _forward_buffers(qkv, version < 3)
    o = out.view(batch, N, heads, D).transpose(1, 2)
    q, k, v = _qkv_views(qkv)
    if version == 3:
        _launch(swinv2_fused_fwd_v3, q, k.mT, v, scale, bias, mask if len(mask) else bias[:1],
                rq, rk.mT, o, maximum, batch, heads, *_v3_args(mask, seed, p), hsaco=fwd_hsaco)
    else:
        mask, keep, mask_mode, drop_mode = _mask_inputs(qkv, mask, p, seed)
        _launch(V1_FWD if version == 1 else V2_FWD, q, k.mT, v, scale, bias, mask, keep,
                rq, rk.mT, o, maximum, total, batch, heads, mask_mode, drop_mode, hsaco=fwd_hsaco)
    return out, maximum, total, rq, rk


@_forward.register_fake
def _forward_fake(qkv, scale, bias, mask, p, seed, fwd_hsaco, bwd_hsaco):
    return _forward_buffers(qkv, _abi(fwd_hsaco, "fwd") < 3)


@torch.library.custom_op("weft::swinv2_attn_bwd", mutates_args=())
def _backward(grad: torch.Tensor, qkv: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
              mask: torch.Tensor, seed: torch.Tensor, out: torch.Tensor,
              maximum: torch.Tensor, total: torch.Tensor, rq: torch.Tensor,
              rk: torch.Tensor, p: float, bwd_hsaco: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, _, _, heads, _ = qkv.shape
    do = grad.contiguous().view(batch, N, heads, D).transpose(1, 2)
    dqkv = torch.empty_like(qkv)
    q, k, v = _qkv_views(qkv)
    dq, dk, dv = _qkv_views(dqkv)
    version = _abi(bwd_hsaco, "bwd")
    if version == 3:
        chunks = _num_chunks(batch, heads)
        ds = scale.new_empty((chunks, heads, 1, 1))
        dr = bias.new_empty((chunks, heads, N, N))
        _launch(swinv2_fused_bwd_v3, q, k, q.mT, k.mT, v.mT, scale, bias, mask if len(mask) else bias[:1],
                rq, rk, rq.mT, rk.mT, maximum, do, do.mT, dq, dk.mT, dv.mT, ds, dr,
                batch, heads, *_v3_args(mask, seed, p), chunks, hsaco=bwd_hsaco)
        return dqkv, ds.sum(0), dr.sum(0)
    mask, keep, mask_mode, drop_mode = _mask_inputs(qkv, mask, p, seed)
    v1 = version == 1
    chunk = 16 if v1 else CHUNK
    chunks = (batch + chunk - 1) // chunk
    ds = scale.new_empty((chunks, heads, N, 1))
    dr = bias.new_empty((chunks, heads, N, N))
    if v1:
        o = out.view(batch, N, heads, D).transpose(1, 2)
        _launch(V1_BWD, q, k, v, q.mT, k.mT, v.mT, scale, bias, bias.mT,
                mask, mask.mT, keep, keep.mT, rq, rk, rq.mT, rk.mT, maximum, total,
                maximum.mT, total.mT, o.mT, do, do.mT, dq, dk, dv, ds, dr,
                batch, heads, mask_mode, drop_mode, hsaco=bwd_hsaco)
    else:
        _launch(V2_BWD, q, k, q.mT, k.mT, v.mT, scale, bias, mask, keep,
                rq, rk, rq.mT, rk.mT, maximum, total, do, do.mT, dq, dk.mT, dv.mT, ds, dr,
                batch, heads, mask_mode, drop_mode, hsaco=bwd_hsaco)
    # 与 Triton 一样，归并各 block 独立写出的共享参数梯度。
    return dqkv, ds.sum((0, 2)).view_as(scale), dr.sum(0)


@_backward.register_fake
def _backward_fake(grad, qkv, scale, bias, mask, seed, out, maximum, total, rq, rk, p, bwd_hsaco):
    return torch.empty_like(qkv), torch.empty_like(scale), torch.empty_like(bias)


def _setup_context(ctx, inputs, output):
    qkv, scale, bias, mask, ctx.p, seed, _, ctx.bwd_hsaco = inputs
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(*output[1:])
    # 只有 v1 需要前向结果计算 delta。
    out = output[0] if _abi(ctx.bwd_hsaco, "bwd") == 1 else qkv.new_empty((0,))
    ctx.save_for_backward(qkv, scale, bias, mask, seed, out, *output[1:])


def _grad(ctx, grad, _dmax, _dtotal, _drq, _drk):
    grads = _backward(grad, *ctx.saved_tensors, ctx.p, ctx.bwd_hsaco)
    return (*grads, None, None, None, None, None)


_forward.register_autograd(_grad, setup_context=_setup_context)


# 旧双文件入口只做 ABI 绑定。不同的入口名防止误用 v2 的网格或参数。
@lru_cache(maxsize=12)
def _abi(path, phase):
    if path:
        data = Path(path).read_bytes()
        name = f"swinv2_fused_{phase}".encode()
        for version, suffix in ((3, b"_v3"), (2, b"_v2"), (1, b"")):
            if any(name + suffix + end in data for end in (b"\0", b".kd\0")):
                return version
    return 3


# v1/v2 的二进制入口仍按原参数顺序、网格和统计量加载。
_OLD_FWD_ARGS = dict(Q=QKV, KT=QKVT, V=QKV, S=Scale, RB=Bias, A=BatchMask, T=Keep,
                     RQ=Row, RK=Col, O=Output, Max=Row, Sum=Row,
                     batch=wl.index, heads=wl.index, mask_mode=wl.index, drop_mode=wl.index)
_OLD_FWD_SIGNATURE = tuple(KernelArgument(k, v) for k, v in _OLD_FWD_ARGS.items())
V2_FWD = KernelMetadata("swinv2_fused_fwd_v2", _OLD_FWD_SIGNATURE, (1, H, B),
                        (256, 1, 1), ("O", "Max", "Sum", "RQ", "RK"))
V2_BWD_ARGS = dict(Q=QKV, Key=QKV, QT=QKVT, KT=QKVT, VT=QKVT, S=Scale, RB=Bias,
                   A=BatchMask, T=Keep, RQ=Row, RK=Row, RQT=Col, RKT=Col,
                   Max=Row, Sum=Row, DO=Output, DOT=OutputT, DQ=QKV, DK=QKVT,
                   DV=QKVT, DS=ScalePart, DR=BiasPart, batch=wl.index, heads=wl.index,
                   mask_mode=wl.index, drop_mode=wl.index)
V2_BWD = KernelMetadata("swinv2_fused_bwd_v2", tuple(KernelArgument(k, v) for k, v in V2_BWD_ARGS.items()),
                        (1, H, C), (256, 1, 1), ("DQ", "DK", "DV", "DS", "DR"))

V1_FWD = KernelMetadata("swinv2_fused_fwd", _OLD_FWD_SIGNATURE, (2, H, B),
                        (256, 1, 1), ("O", "Max", "Sum", "RQ", "RK"))
V1_C = wl.cdiv(B, 16)
V1_BWD_ARGS = dict(
    Q=QKV, Key=QKV, V=QKV, QT=QKVT, KT=QKVT, VT=QKVT, S=Scale,
    RB=Bias, RBT=BiasT, A=BatchMask, AT=BatchMaskT, T=Keep, TT=KeepT,
    RQ=Row, RK=Row, RQT=Col, RKT=Col, Max=Row, Sum=Row, MaxT=Col, SumT=Col,
    OT=OutputT, DO=Output, DOT=OutputT, DQ=QKV, DK=QKV, DV=QKV,
    DS=wl.global_mem((V1_C, H, N, 1), wl.f32), DR=wl.global_mem((V1_C, H, N, N), wl.f32),
    batch=wl.index, heads=wl.index, mask_mode=wl.index, drop_mode=wl.index)
V1_BWD = KernelMetadata("swinv2_fused_bwd", tuple(KernelArgument(k, v) for k, v in V1_BWD_ARGS.items()),
                        (2, H, V1_C), (256, 1, 1), ("DQ", "DK", "DV", "DS", "DR"))


# 仅供旧版三个 HSACO 使用，保留原有符号、参数顺序、grid 和 64 线程 ABI。
LEGACY_M, K = 16, 80
LEGACY_GRID = (wl.cdiv(N, LEGACY_M), H, B)
Scores = wl.global_mem((B, H, N, N), wl.f32)
Prob = wl.global_mem((B, H, N, N), wl.f16)
ScoresT = wl.global_mem((B, H, N, N), wl.f32, strides=(H*N*N, N*N, 1, N))
ProbT = wl.global_mem((B, H, N, N), wl.f16, strides=(H*N*N, N*N, 1, N))


@kernel_global(grid=LEGACY_GRID, block=(64, 1, 1), block_warps=(1, 1),
               attention_tiles=False, outputs=("O", "Max", "Sum"))
def swinv2_fwd(Q: QKV, KT: QKVT, V: QKV, S: Scale, RB: Bias, A: Mask, T: Drop,
               RQ: Row, RK: Col, O: Output, Max: Row, Sum: Row,
               batch: wl.index, heads: wl.index, windows: wl.index,
               drop_rows: wl.index, offset: wl.index):
    b = _BlockIdx().z
    h = _BlockIdx().y
    i = _BlockIdx().x * LEGACY_M
    w = offset + b - (offset + b) // windows * windows
    bh = b * heads + h
    t = bh - bh // drop_rows * drop_rows

    qm = wl.mem_mask(starts=(i, 0), limits=(N, D), shape=(LEGACY_M, D))
    km = wl.mem_mask(starts=(0, 0), limits=(D, N), shape=(D, K))
    vm = wl.mem_mask(starts=(0, 0), limits=(N, D), shape=(K, D))
    sm = wl.mem_mask(starts=(i, 0), limits=(N, N), shape=(LEGACY_M, K))
    rm = wl.mem_mask(starts=(i, 0), limits=(N, 1), shape=(LEGACY_M, 1))
    cm = wl.mem_mask(starts=(0, 0), limits=(1, N), shape=(1, K))

    q = wl.load(Q, starts=(b, h, i, 0), shape=(LEGACY_M, D), mask=qm, other=0.)
    k = wl.load(KT, starts=(b, h, 0, 0), shape=(D, K), mask=km, other=0.)
    rq = wl.load(RQ, starts=(b, h, i, 0), shape=(LEGACY_M, 1), mask=rm, other=0.)
    rk = wl.load(RK, starts=(b, h, 0, 0), shape=(1, K), mask=cm, other=0.)
    scale = wl.load(S, starts=(h, 0, 0), shape=(1, 1))
    qs = wl.cast(wl.cast(q, wl.f32) * (rq * (scale * LOG2E)), wl.f16)
    kh = wl.cast(wl.cast(k, wl.f32) * rk, wl.f16)
    scores = wl.gemm(qs, kh, wl.zeros((LEGACY_M, K), wl.f32))
    bias = wl.load(RB, starts=(h, i, 0), shape=(LEGACY_M, K), mask=sm, other=float("-inf"))
    mask = wl.load(A, starts=(w, i, 0), shape=(LEGACY_M, K), mask=sm, other=0.)
    scores = scores + bias * LOG2E + mask * LOG2E

    e, total, maximum, acc = wl.online_softmax(
        scores, wl.zeros((LEGACY_M, 1), wl.f32), wl.full((LEGACY_M, 1), float("-inf"), wl.f32),
        wl.zeros((LEGACY_M, D), wl.f32), axis=1, exp_mode="exp2-v1")
    wl.store(Max, maximum, starts=(b, h, i, 0), mask=rm)
    wl.store(Sum, total, starts=(b, h, i, 0), mask=rm)
    keep = wl.load(T, starts=(t, i, 0), shape=(LEGACY_M, K), mask=sm, other=0.)
    p = wl.cast(e / total * keep, wl.f16)
    v = wl.load(V, starts=(b, h, 0, 0), shape=(K, D), mask=vm, other=0.)
    o = wl.gemm(p, v, acc)
    wl.store(O, wl.cast(o, wl.f16), starts=(b, h, i, 0), mask=qm)


@kernel_global(grid=LEGACY_GRID, block=(64, 1, 1), block_warps=(1, 1),
               attention_tiles=False, outputs=("DQ", "DZ", "PD", "DS"))
def swinv2_bwd_q(Q: QKV, KT: QKVT, VT: QKVT, S: Scale, RB: Bias, A: Mask, T: Drop,
                 RQ: Row, RK: Col, DO: Output, LSE: Row, Key: QKV, RKey: Row, DQ: QKV, DZ: Scores,
                 PD: Prob, DS: Row, batch: wl.index, heads: wl.index,
                 windows: wl.index, drop_rows: wl.index, offset: wl.index):
    b = _BlockIdx().z
    h = _BlockIdx().y
    i = _BlockIdx().x * LEGACY_M
    w = offset + b - (offset + b) // windows * windows
    bh = b * heads + h
    t = bh - bh // drop_rows * drop_rows
    qm = wl.mem_mask(starts=(i, 0), limits=(N, D), shape=(LEGACY_M, D))
    km = wl.mem_mask(starts=(0, 0), limits=(D, N), shape=(D, K))
    sm = wl.mem_mask(starts=(i, 0), limits=(N, N), shape=(LEGACY_M, K))
    rm = wl.mem_mask(starts=(i, 0), limits=(N, 1), shape=(LEGACY_M, 1))
    cm = wl.mem_mask(starts=(0, 0), limits=(1, N), shape=(1, K))
    q = wl.load(Q, starts=(b, h, i, 0), shape=(LEGACY_M, D), mask=qm, other=0.)
    k = wl.load(KT, starts=(b, h, 0, 0), shape=(D, K), mask=km, other=0.)
    rq = wl.load(RQ, starts=(b, h, i, 0), shape=(LEGACY_M, 1), mask=rm, other=0.)
    rk = wl.load(RK, starts=(b, h, 0, 0), shape=(1, K), mask=cm, other=0.)
    scale = wl.load(S, starts=(h, 0, 0), shape=(1, 1))
    qh = wl.cast(q, wl.f32) * rq
    kh = wl.cast(wl.cast(k, wl.f32) * rk, wl.f16)
    cosine = wl.gemm(wl.cast(qh, wl.f16), kh, wl.zeros((LEGACY_M, K), wl.f32))
    bias = wl.load(RB, starts=(h, i, 0), shape=(LEGACY_M, K), mask=sm, other=float("-inf"))
    mask = wl.load(A, starts=(w, i, 0), shape=(LEGACY_M, K), mask=sm, other=0.)
    lse = wl.load(LSE, starts=(b, h, i, 0), shape=(LEGACY_M, 1), mask=rm, other=0.)
    scores = cosine * (scale * LOG2E) + bias * LOG2E + mask * LOG2E
    p = wl.exp2(scores - lse)

    do = wl.load(DO, starts=(b, h, i, 0), shape=(LEGACY_M, D), mask=qm, other=0.)
    vt = wl.load(VT, starts=(b, h, 0, 0), shape=(D, K), mask=km, other=0.)
    keep = wl.load(T, starts=(t, i, 0), shape=(LEGACY_M, K), mask=sm, other=0.)
    dp = wl.gemm(do, vt, wl.zeros((LEGACY_M, K), wl.f32)) * keep
    dz = p * (dp - wl.reduce(p * dp, axis=1, kind="add"))
    ds = wl.reduce(dz * cosine, axis=1, kind="add")
    wl.store(DS, ds, starts=(b, h, i, 0), mask=rm)
    wl.store(DZ, dz, starts=(b, h, i, 0), mask=sm)
    wl.store(PD, wl.cast(p * keep, wl.f16), starts=(b, h, i, 0), mask=sm)

    # 按行缩放后再转 FP16，避免大梯度溢出或小梯度下溢。
    peak = wl.max(wl.reduce(wl.max(dz, dz * -1.), axis=1, kind="max"), 1e-12)
    # 后端不支持计算所得 tile 的 transB，改用同一 K 缓冲区的行主序视图。
    vm = wl.mem_mask(starts=(0, 0), limits=(N, D), shape=(K, D))
    nm = wl.mem_mask(starts=(0, 0), limits=(N, 1), shape=(K, 1))
    key = wl.load(Key, starts=(b, h, 0, 0), shape=(K, D), mask=vm, other=0.)
    rkey = wl.load(RKey, starts=(b, h, 0, 0), shape=(K, 1), mask=nm, other=0.)
    kn = wl.cast(wl.cast(key, wl.f32) * rkey, wl.f16)
    dq = wl.gemm(wl.cast(dz / peak, wl.f16), kn, wl.zeros((LEGACY_M, D), wl.f32))
    dq = dq * (peak * scale)
    dq = (dq - qh * wl.reduce(qh * dq, axis=1, kind="add")) * rq
    wl.store(DQ, wl.cast(dq, wl.f16), starts=(b, h, i, 0), mask=qm)


@kernel_global(grid=LEGACY_GRID, block=(64, 1, 1), block_warps=(1, 1),
               attention_tiles=False, outputs=("DK", "DV"))
def swinv2_bwd_kv(Q: QKV, Key: QKV, S: Scale, RQ: Row, RK: Row, DO: Output,
                  DZT: ScoresT, PDT: ProbT, DK: QKV, DV: QKV, batch: wl.index, heads: wl.index):
    b = _BlockIdx().z
    h = _BlockIdx().y
    i = _BlockIdx().x * LEGACY_M
    qm = wl.mem_mask(starts=(0, 0), limits=(N, D), shape=(K, D))
    km = wl.mem_mask(starts=(i, 0), limits=(N, D), shape=(LEGACY_M, D))
    sm = wl.mem_mask(starts=(i, 0), limits=(N, N), shape=(LEGACY_M, K))
    rm = wl.mem_mask(starts=(i, 0), limits=(N, 1), shape=(LEGACY_M, 1))
    cm = wl.mem_mask(starts=(0, 0), limits=(N, 1), shape=(K, 1))
    dz = wl.load(DZT, starts=(b, h, i, 0), shape=(LEGACY_M, K), mask=sm, other=0.)
    peak = wl.max(wl.reduce(wl.max(dz, dz * -1.), axis=1, kind="max"), 1e-12)
    q = wl.load(Q, starts=(b, h, 0, 0), shape=(K, D), mask=qm, other=0.)
    rq = wl.load(RQ, starts=(b, h, 0, 0), shape=(K, 1), mask=cm, other=0.)
    qh = wl.cast(wl.cast(q, wl.f32) * rq, wl.f16)
    dk = wl.gemm(wl.cast(dz / peak, wl.f16), qh, wl.zeros((LEGACY_M, D), wl.f32))
    scale = wl.load(S, starts=(h, 0, 0), shape=(1, 1))
    dk = dk * (peak * scale)
    k = wl.load(Key, starts=(b, h, i, 0), shape=(LEGACY_M, D), mask=km, other=0.)
    rk = wl.load(RK, starts=(b, h, i, 0), shape=(LEGACY_M, 1), mask=rm, other=0.)
    kh = wl.cast(wl.cast(wl.cast(k, wl.f32) * rk, wl.f16), wl.f32)
    dk = (dk - kh * wl.reduce(kh * dk, axis=1, kind="add")) * rk
    wl.store(DK, wl.cast(dk, wl.f16), starts=(b, h, i, 0), mask=km)
    pd = wl.load(PDT, starts=(b, h, i, 0), shape=(LEGACY_M, K), mask=sm, other=0.)
    do = wl.load(DO, starts=(b, h, 0, 0), shape=(K, D), mask=qm, other=0.)
    dv = wl.gemm(pd, do, wl.zeros((LEGACY_M, D), wl.f32))
    wl.store(DV, wl.cast(dv, wl.f16), starts=(b, h, i, 0), mask=km)


LEGACY_KERNELS = (swinv2_fwd, swinv2_bwd_q, swinv2_bwd_kv)


def _legacy_keep(qkv, p, seed):
    if not p:
        return qkv.new_ones((1, N, N), dtype=torch.float32)
    return _dropout(qkv, p, seed).flatten(0, 1)


def _inv_norm(x):
    return x.float().square().sum(-1, keepdim=True).clamp_min_(1e-24).rsqrt_()


@torch.library.custom_op("weft::swinv2_legacy_attn", mutates_args=())
def _legacy_forward(qkv: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor,
                    p: float, seed: torch.Tensor, fwd_hsaco: str, bwd_q_hsaco: str,
                    bwd_kv_hsaco: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, _, _, heads, _ = qkv.shape
    q, k, v = _qkv_views(qkv)
    rq, rk = _inv_norm(q), _inv_norm(k)
    keep = _legacy_keep(qkv, p, seed)
    out = qkv.new_empty((batch, N, heads * D))
    o = out.view(batch, N, heads, D).transpose(1, 2)
    lse, total = torch.empty_like(rq), torch.empty_like(rq)
    _launch(swinv2_fwd, q, k.mT, v, scale, bias, mask, keep, rq, rk.mT, o, lse, total,
            batch, heads, len(mask), len(keep), 0, hsaco=fwd_hsaco)
    lse.add_(total.log2_())
    return out, lse, rq, rk


@_legacy_forward.register_fake
def _legacy_forward_fake(qkv, scale, bias, mask, p, seed, fwd_hsaco, bwd_q_hsaco, bwd_kv_hsaco):
    out, lse, _, rq, rk = _forward_buffers(qkv)
    return out, lse, rq, rk


@torch.library.custom_op("weft::swinv2_legacy_attn_bwd", mutates_args=())
def _legacy_backward(grad: torch.Tensor, qkv: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
                     mask: torch.Tensor, seed: torch.Tensor, lse: torch.Tensor, rq: torch.Tensor,
                     rk: torch.Tensor, p: float, bwd_q_hsaco: str,
                     bwd_kv_hsaco: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, _, _, heads, _ = qkv.shape
    do = grad.contiguous().view(batch, N, heads, D).transpose(1, 2)
    dqkv = torch.empty_like(qkv)
    q, k, v = _qkv_views(qkv)
    dq, dk, dv = _qkv_views(dqkv)
    keep = _legacy_keep(qkv, p, seed)
    # 旧版 ABI 需要两个反向 kernel 通过全批次 dZ 和 P_drop 交换数据。
    dz = bias.new_empty((batch, heads, N, N))
    pd = torch.empty_like(dz, dtype=torch.float16)
    ds = torch.empty_like(lse)
    _launch(swinv2_bwd_q, q, k.mT, v.mT, scale, bias, mask, keep, rq, rk.mT, do, lse, k, rk,
            dq, dz, pd, ds, batch, heads, len(mask), len(keep), 0, hsaco=bwd_q_hsaco)
    _launch(swinv2_bwd_kv, q, k, scale, rq, rk, do, dz.mT, pd.mT, dk, dv,
            batch, heads, hsaco=bwd_kv_hsaco)
    return dqkv, ds.sum((0, 2)).view_as(scale), dz.sum(0)


@_legacy_backward.register_fake
def _legacy_backward_fake(grad, qkv, scale, bias, mask, seed, lse, rq, rk, p, bwd_q_hsaco, bwd_kv_hsaco):
    return torch.empty_like(qkv), torch.empty_like(scale), torch.empty_like(bias)


def _legacy_setup_context(ctx, inputs, output):
    qkv, scale, bias, mask, ctx.p, seed, _, ctx.bwd_q_hsaco, ctx.bwd_kv_hsaco = inputs
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(*output[1:])
    ctx.save_for_backward(qkv, scale, bias, mask, seed, *output[1:])


def _legacy_grad(ctx, grad, _dlse, _drq, _drk):
    grads = _legacy_backward(grad, *ctx.saved_tensors, ctx.p, ctx.bwd_q_hsaco, ctx.bwd_kv_hsaco)
    return (*grads, None, None, None, None, None, None)


_legacy_forward.register_autograd(_legacy_grad, setup_context=_legacy_setup_context)


def _philox_keep(seed, offset, p, inv_keep):
    """按 tl.rand 的偏移生成参考值，int64 保留每次 32 位乘法的高低位。"""
    word = 0xffffffff
    x, y, u, v = offset & word, 0, 0, 0
    a, b = seed, 0
    for _ in range(10):
        ax, bu = x * 0xd2511f53, u * 0xcd9e8d57
        x, y = ((bu >> 32) & word) ^ y ^ a, bu & word
        u, v = ((ax >> 32) & word) ^ v ^ b, ax & word
        a, b = (a + 0x9e3779b9) & word, (b + 0xbb67ae85) & word
    random = torch.minimum(x, word - x).float() * 4.6566127342e-10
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
    to_register = staticmethod(lambda tile: tile)
    minimum = staticmethod(min)

    @staticmethod
    def alloc_buffer(typ):
        return torch.empty(typ.shape, dtype=getattr(torch, {"f16": "float16", "f32": "float32"}[typ.dtype.name]))

    @staticmethod
    def if_value(condition, then, otherwise):
        return then if condition else otherwise

    @staticmethod
    def full(shape, value, dtype):
        return torch.full(shape, value, dtype=dtype)

    @staticmethod
    def online_softmax(scores, total, maximum, acc, *, axis, exp_mode):
        assert axis == 1 and exp_mode == "exp2-v1"
        m = torch.maximum(maximum, scores.amax(dim=-1, keepdim=True))
        factor = torch.exp2(maximum - m)
        e = torch.exp2(scores - m)
        return e, total * factor + e.sum(dim=-1, keepdim=True), m, acc * factor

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
        if len(starts) == 2:
            # 每个 head 对应的 block 使用独立的共享内存。
            destination.resize_(value.shape).copy_(value)
            return
        m, n = mask or value.shape[-2:]
        destination[cls._region(starts, (m, n))] = value[..., :m, :n]


@lru_cache(maxsize=12)
def _compiled(kernel, hsaco):
    if hsaco:
        metadata = kernel if isinstance(kernel, KernelMetadata) else kernel.metadata
        return load_kernel(hsaco, metadata=metadata)
    return compile_kernel(kernel, stage="hsaco", gpu_arch="gfx936")


_CAPTURE = ContextVar("swinv2_benchmark_calls", default=None)


def _launch(kernel, *args, hsaco=""):
    if hsaco or args[0].is_cuda:
        compiled = _compiled(kernel, hsaco)
        calls = _CAPTURE.get()
        if calls is not None:
            calls.append((compiled, args))
        compiled(*args)
        return
    # 复用装饰器捕获的原函数，局部替换 intrinsic，不改变全局 wl。
    from weft.metadata import evaluate

    meta = kernel.metadata
    dims = {a.name: v for a, v in zip(meta.arguments, args, strict=True) if a.name in meta.symbols}
    nx, ny, nz = meta.launch_config(**dims)["gridDims"]
    for arg, buf in zip(meta.arguments, args):
        if torch.is_tensor(buf):
            shape = tuple(evaluate(x, dims) for x in arg.type.shape)
            strides = tuple(evaluate(x, dims) for x in arg.type.physical_strides)
            if buf.shape != shape or any(n > 1 and a != s for n, a, s in zip(shape, buf.stride(), strides)):
                raise ValueError(f"{kernel.__name__}: invalid layout for {arg.name}")
    idx = SimpleNamespace(y=torch.arange(ny))
    scope = dict(kernel.globals(), wl=_CpuTiles, _BlockIdx=lambda: idx)
    body = FunctionType(kernel.function.__code__, scope)
    # 仅 CPU 解释器分批执行，避免为完整 High 形状展开整个 grid。
    for idx.x in range(nx):
        if kernel is swinv2_fused_bwd_v3:
            for idx.z in range(nz):
                body(*args)
        else:
            for start in range(0, nz, 32):
                idx.z = torch.arange(start, min(start + 32, nz))[:, None]
                body(*args)


def _hsaco_paths(paths):
    if not isinstance(paths, (tuple, list)) or len(paths) not in (2, 3):
        raise ValueError("hsaco_paths requires FWD BWD or FWD BWD_Q BWD_KV")
    result = []
    for kernel, path in zip(KERNELS if len(paths) == 2 else LEGACY_KERNELS, paths):
        binary = Path(path).expanduser().resolve()
        if not binary.is_file() or not binary.stat().st_size:
            raise ValueError(f"{kernel.__name__}: missing or empty HSACO file: {binary}")
        result.append(str(binary))
    return tuple(result)


def swinv2_fused_qkv_attention(qkv, scale, rel_bias, attn_mask=None, drop_p=0.0, training=True,
                               *, hsaco_paths=None):
    """(B_,72,3,H,64) -> (B_,72,H*64)。hsaco_paths 支持 (fwd, bwd) 或旧版 (fwd, bwd_q, bwd_kv)。"""
    if qkv.ndim != 5 or qkv.shape[1:3] != (N, 3) or qkv.shape[-1] != D:
        raise ValueError(f"expected (B_,72,3,H,64), got {tuple(qkv.shape)}")
    batch, _, _, heads, _ = qkv.shape
    if not batch or not heads or scale.numel() != heads or rel_bias.shape != (heads, N, N):
        raise ValueError("expected positive B_, H, one scale per head and rel_bias[H,72,72]")
    if not 0 <= drop_p < 1:
        raise ValueError("drop_p must be in [0, 1)")
    if qkv.device.type != "cpu" and not (qkv.is_cuda and torch.version.hip):
        raise RuntimeError("SwinV2 requires HIP PyTorch or CPU DSL interpretation")
    binaries = ("", "") if hsaco_paths is None else _hsaco_paths(hsaco_paths)
    legacy = len(binaries) == 3
    if attn_mask is None:
        attn_mask = (rel_bias.new_zeros((1, N, N), dtype=torch.float32) if legacy else
                     rel_bias.new_empty((0, N, N), dtype=torch.float32))
    else:
        if attn_mask.ndim != 3 or not len(attn_mask) or attn_mask.shape[1:] != (N, N):
            raise ValueError("expected attn_mask[nW,72,72] with nW > 0")
        attn_mask = attn_mask.float().contiguous()
        if not legacy and _abi(binaries[0], "fwd") < 3:
            # 反向循环按窗口顺序寻址。TQ.md 的 B=1 输入可直接复用原 mask。
            if len(attn_mask) < batch:
                copies = (batch + len(attn_mask) - 1) // len(attn_mask)
                attn_mask = attn_mask.repeat(copies, 1, 1)
            attn_mask = attn_mask[:batch]
    if any(x.device != qkv.device for x in (scale, rel_bias, attn_mask)):
        raise ValueError("all inputs must be on the same device")
    p = float(drop_p) if training else 0.
    seed = (torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32, device=qkv.device)
            if p else qkv.new_zeros((1,), dtype=torch.int32))
    forward = _legacy_forward if legacy else _forward
    return forward(qkv.half().contiguous(), scale.float().reshape(heads, 1, 1).contiguous(),
                   rel_bias.float().contiguous(), attn_mask, p, seed, *binaries)[0]


def _baseline(qkv, scale, bias, mask, p, *, philox=True):
    """独立 FP32 PyTorch 参考，输出精度与 Weft 一致。"""
    import torch.nn.functional as F

    q, k, v = qkv.float().permute(2, 0, 3, 1, 4).unbind()
    scores = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).mT) * scale + bias
    if mask is not None:
        scores = scores + mask[torch.arange(len(qkv), device=qkv.device) % len(mask), None]
    prob = scores.softmax(-1)
    if p:
        seed = torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32, device=qkv.device).item()
        if philox:
            offsets = torch.arange(prob.numel(), device=qkv.device).view_as(prob)
            prob = prob * _philox_keep(seed, offsets, p, 1. / (1. - p))
        else:
            rng = torch.Generator(device=qkv.device).manual_seed(seed)
            keep = torch.rand(prob.shape, generator=rng, device=qkv.device) > p
            prob = prob * keep / (1. - p)
    return (prob @ v).transpose(1, 2).flatten(2).half()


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


def _kernel_medians(calls, device, warmup, repeat):
    """参数和流固定，仅重放 Weft 调用。将所有事件入队后再同步。"""
    from statistics import median

    stream = torch.cuda.current_stream(device)
    with ExitStack() as stack:
        launches = [stack.enter_context(binary.launch(*args)) for binary, args in calls]
        events = [[torch.Event(device=device, enable_timing=True) for _ in range(3)]
                  for _ in range(repeat)]
        for row in events:
            for event in row:
                event.record(stream)
        for _ in range(warmup):
            for launch in launches:
                launch()
        for start, middle, end in events:
            start.record(stream)
            launches[0]()
            middle.record(stream)
            for launch in launches[1:]:
                launch()
            end.record(stream)
        events[-1][-1].synchronize()
        return tuple(median(row[a].elapsed_time(row[b]) for row in events)
                     for a, b in ((0, 1), (1, 2), (0, 2)))


def _check(batch, heads, windows, device, drop_p=0., training=True, *, hsaco_paths=None,
           warmup=0, repeat=0):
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

    def baseline_fn():
        philox = not hsaco_paths or (len(hsaco_paths) == 2 and _abi(hsaco_paths[0], "fwd") == 3)
        return _baseline(*inputs, mask, drop_p if training else 0., philox=philox)

    case = f"B_={batch} H={heads} nW={windows} drop_p={drop_p} training={training}"
    # 首次校验完成编译。直接在所选设备的当前流上计时，兼容旧版 Weft runtime。
    with ExitStack() as stack:
        calls = []
        if qkv.is_cuda:
            stack.enter_context(torch.cuda.device(qkv.device))
            if repeat and hasattr(Launcher, "reuse_modules"):
                stack.enter_context(Launcher.reuse_modules(qkv.device))
        token = _CAPTURE.set(calls if qkv.is_cuda and repeat else None)
        try:
            errors = _validate(weft_fn, baseline_fn, inputs, grad)
        finally:
            _CAPTURE.reset(token)
        print(f"PASS {case} | relative L2: {errors}", flush=True)
        if not repeat:
            return
        if calls:
            times = _kernel_medians(calls, qkv.device, warmup, repeat)
            calls.clear()
            print(f"  kernel-only median | fwd_ms={times[0]:.6f} bwd_ms={times[1]:.6f} "
                  f"total_ms={times[2]:.6f}", flush=True)
        result = _benchmark(weft_fn, baseline_fn, inputs, grad, warmup, repeat)
    for phase, ours, baseline in zip(("fwd", "bwd", "total"), result["weft"], result["baseline"]):
        speedup = f"{baseline / ours:.3f}x" if ours > 0 else "n/a"
        print(f"  {phase:<5} median | weft_ms={ours:.6f} baseline_ms={baseline:.6f} speedup={speedup}",
              flush=True)
    return result


def run(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Weft Swin V2 cosine window attention")
    parser.add_argument("--stage", choices=("compile", "check", "compile-run", "run"), default="check",
                        help="compile to LLVM, check DSL on CPU, build and check on HIP, or check existing HSACOs")
    parser.add_argument("--hsaco", "--hsacopath", nargs="+", metavar="HSACO",
                        help="FWD BWD or legacy FWD BWD_Q BWD_KV for --stage run")
    parser.add_argument("--fwd-hsaco", "--hsaco-fwd", help="forward binary")
    parser.add_argument("--bwd-hsaco", "--hsaco-bwd", help="fused backward binary")
    parser.add_argument("--bwd-q-hsaco", "--hsaco-bwd-q", help="swinv2_bwd_q binary")
    parser.add_argument("--bwd-kv-hsaco", "--hsaco-bwd-kv", help="swinv2_bwd_kv binary")
    parser.add_argument("--device", type=int, default=0, help="HIP device index")
    parser.add_argument("--warmup", type=int, default=10, help="warmup pairs before timing (default: 10)")
    parser.add_argument("--repeat", type=int, help="timed pairs (HIP default: 50, CPU default: 0, 0 disables timing)")
    parser.add_argument("--output-dir", help="LLVM build directory for --stage compile")
    parser.add_argument("--full", action="store_true", help="test 900 High and 225 Core windows")
    args = parser.parse_args(argv)
    if args.repeat is None:
        args.repeat = 50 if args.stage in ("run", "compile-run") else 0
    if args.warmup < 0 or args.repeat < 0:
        parser.error("--warmup and --repeat must be nonnegative")
    if args.bwd_hsaco and (args.bwd_q_hsaco or args.bwd_kv_hsaco):
        parser.error("use either --bwd-hsaco or --bwd-q-hsaco and --bwd-kv-hsaco")
    named = ((args.fwd_hsaco, args.bwd_hsaco) if args.bwd_hsaco else
             (args.fwd_hsaco, args.bwd_q_hsaco, args.bwd_kv_hsaco))
    paths = None
    if args.stage == "run":
        if args.hsaco and any(named):
            parser.error("use either --hsaco or named HSACO options")
        if not args.hsaco and not all(named):
            parser.error("--stage run requires --hsaco FWD BWD, --hsaco FWD BWD_Q BWD_KV or matching named options")
        try:
            paths = _hsaco_paths(args.hsaco or named)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    elif args.hsaco or any(named):
        parser.error("HSACO paths require --stage run")
    if args.stage == "compile":
        for kernel in KERNELS:
            print(kernel(stage="compile", output_dir=args.output_dir, gpu_arch="gfx936"), flush=True)
        return
    if args.stage in ("compile-run", "run"):
        from weft.runtime import require_hip
        require_hip()
        if not 0 <= args.device < torch.cuda.device_count():
            parser.error(f"HIP device {args.device} is unavailable")
        device = f"cuda:{args.device}"
        if paths:
            for kernel, path in zip(KERNELS if len(paths) == 2 else LEGACY_KERNELS, paths):
                name = kernel.__name__
                if len(paths) == 2:
                    phase = "fwd" if kernel is swinv2_fused_fwd_v3 else "bwd"
                    version = _abi(path, phase)
                    if version < 3:
                        name = f"swinv2_fused_{phase}" + ("_v2" if version == 2 else "")
                print(f"{name} = {path}", flush=True)
    else:
        device = "cpu"
        torch.set_num_threads(min(torch.get_num_threads(), 8))
        for kernel in KERNELS:
            wl.compile(kernel)
    print(f"Checking {args.stage} on {device} against PyTorch FP32 (relative L2 < 0.002)", flush=True)
    if args.repeat:
        timer = "CPU DSL interpreter (wall clock)"
        if device != "cpu":
            from weft.runtime import Launcher
            mode = "resident modules" if hasattr(Launcher, "reuse_modules") else "per-call module load"
            timer = f"torch.Event (kernel-only + full operator with {mode})"
        print(f"Timing: {timer}, warmup={args.warmup}, repeat={args.repeat}, "
              "baseline=PyTorch FP32, speedup=baseline_ms/weft_ms", flush=True)
    options = dict(hsaco_paths=paths, warmup=args.warmup, repeat=args.repeat)
    for heads, windows in ((12, 900), (24, 225)):
        for masked in (False, True):
            _check(windows if args.full else 4, heads,
                   (windows if args.full else 2) if masked else 0, device, **options)
    _check(4, 12, 2, device, drop_p=0.25, **options)
    _check(4, 24, 2, device, drop_p=0.25, training=False, **options)
    print("PASS: all six forward and backward checks passed.", flush=True)


if __name__ == "__main__":
    run()
