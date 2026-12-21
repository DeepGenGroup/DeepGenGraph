"""演天 Swin V2 余弦窗口注意力，N=72，D=64。

PYTHONPATH=Weft/python python Weft/python/examples/swinv2_attn.py --stage compile
PYTHONPATH=Weft/python python Weft/python/examples/swinv2_attn.py --stage check
PYTHONPATH=Weft/python python Weft/python/examples/swinv2_attn.py --stage compile-run
PYTHONPATH=Weft/python python Weft/python/examples/swinv2_attn.py --stage run --hsaco fwd.hsaco bwd_q.hsaco bwd_kv.hsaco

run 只加载指定的三个二进制文件，签名和 grid 来自本文件的 DSL 声明。
默认验证小规模输入，加 --full 验证 High/Core 完整窗口数，--device 指定卡号。

一个 wave 处理 16 行和完整的 64+16 列，最后 8 列不参与 softmax。
Weft 暂无 rsqrt/log2/RNG，宿主用 PyTorch 计算倒范数、合并 LSE 和生成
dropout 乘数。反向分两步，按窗口分批复用 dZ 和 P_drop 暂存空间。
"""

from functools import lru_cache
from pathlib import Path
from types import FunctionType, SimpleNamespace

import torch

import weft.language as wl
from weft import compile_kernel, kernel_global, load_kernel
from weft.language import _BlockIdx


N, D = 72, 64
M, K = 16, 80
LOG2E = 1.4426950408889634
B, H, W = wl.dim("batch"), wl.dim("heads"), wl.dim("windows")
R = wl.dim("drop_rows")
GRID = (wl.cdiv(N, M), H, B)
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
Scores = wl.global_mem((B, H, N, N), wl.f32)
Prob = wl.global_mem((B, H, N, N), wl.f16)
ScoresT = wl.global_mem((B, H, N, N), wl.f32, strides=(H*N*N, N*N, 1, N))
ProbT = wl.global_mem((B, H, N, N), wl.f16, strides=(H*N*N, N*N, 1, N))


@kernel_global(grid=GRID, block=(64, 1, 1), block_warps=(1, 1),
               attention_tiles=False, outputs=("O", "Max", "Sum"))
def swinv2_fwd(Q: QKV, KT: QKVT, V: QKV, S: Scale, RB: Bias, A: Mask, T: Drop,
               RQ: Row, RK: Col, O: Output, Max: Row, Sum: Row,
               batch: wl.index, heads: wl.index, windows: wl.index,
               drop_rows: wl.index, offset: wl.index):
    b = _BlockIdx().z
    h = _BlockIdx().y
    i = _BlockIdx().x * M
    w = offset + b - (offset + b) // windows * windows
    bh = b * heads + h
    t = bh - bh // drop_rows * drop_rows

    qm = wl.mem_mask(starts=(i, 0), limits=(N, D), shape=(M, D))
    km = wl.mem_mask(starts=(0, 0), limits=(D, N), shape=(D, K))
    vm = wl.mem_mask(starts=(0, 0), limits=(N, D), shape=(K, D))
    sm = wl.mem_mask(starts=(i, 0), limits=(N, N), shape=(M, K))
    rm = wl.mem_mask(starts=(i, 0), limits=(N, 1), shape=(M, 1))
    cm = wl.mem_mask(starts=(0, 0), limits=(1, N), shape=(1, K))

    q = wl.load(Q, starts=(b, h, i, 0), shape=(M, D), mask=qm, other=0.)
    k = wl.load(KT, starts=(b, h, 0, 0), shape=(D, K), mask=km, other=0.)
    rq = wl.load(RQ, starts=(b, h, i, 0), shape=(M, 1), mask=rm, other=0.)
    rk = wl.load(RK, starts=(b, h, 0, 0), shape=(1, K), mask=cm, other=0.)
    scale = wl.load(S, starts=(h, 0, 0), shape=(1, 1))
    qs = wl.cast(wl.cast(q, wl.f32) * (rq * (scale * LOG2E)), wl.f16)
    kh = wl.cast(wl.cast(k, wl.f32) * rk, wl.f16)
    scores = wl.gemm(qs, kh, wl.zeros((M, K), wl.f32))
    bias = wl.load(RB, starts=(h, i, 0), shape=(M, K), mask=sm, other=float("-inf"))
    mask = wl.load(A, starts=(w, i, 0), shape=(M, K), mask=sm, other=0.)
    scores = scores + bias * LOG2E + mask * LOG2E

    maximum = wl.reduce(scores, axis=1, kind="max")
    e = wl.exp2(scores - maximum)
    total = wl.reduce(e, axis=1, kind="add")
    wl.store(Max, maximum, starts=(b, h, i, 0), mask=rm)
    wl.store(Sum, total, starts=(b, h, i, 0), mask=rm)
    keep = wl.load(T, starts=(t, i, 0), shape=(M, K), mask=sm, other=0.)
    p = wl.cast(e / total * keep, wl.f16)
    v = wl.load(V, starts=(b, h, 0, 0), shape=(K, D), mask=vm, other=0.)
    o = wl.gemm(p, v, wl.zeros((M, D), wl.f32))
    wl.store(O, wl.cast(o, wl.f16), starts=(b, h, i, 0), mask=qm)


@kernel_global(grid=GRID, block=(64, 1, 1), block_warps=(1, 1),
               attention_tiles=False, outputs=("DQ", "DZ", "PD", "DS"))
def swinv2_bwd_q(Q: QKV, KT: QKVT, VT: QKVT, S: Scale, RB: Bias, A: Mask, T: Drop,
                 RQ: Row, RK: Col, DO: Output, LSE: Row, Key: QKV, RKey: Row, DQ: QKV, DZ: Scores,
                 PD: Prob, DS: Row, batch: wl.index, heads: wl.index,
                 windows: wl.index, drop_rows: wl.index, offset: wl.index):
    b = _BlockIdx().z
    h = _BlockIdx().y
    i = _BlockIdx().x * M
    w = offset + b - (offset + b) // windows * windows
    bh = b * heads + h
    t = bh - bh // drop_rows * drop_rows
    qm = wl.mem_mask(starts=(i, 0), limits=(N, D), shape=(M, D))
    km = wl.mem_mask(starts=(0, 0), limits=(D, N), shape=(D, K))
    sm = wl.mem_mask(starts=(i, 0), limits=(N, N), shape=(M, K))
    rm = wl.mem_mask(starts=(i, 0), limits=(N, 1), shape=(M, 1))
    cm = wl.mem_mask(starts=(0, 0), limits=(1, N), shape=(1, K))
    q = wl.load(Q, starts=(b, h, i, 0), shape=(M, D), mask=qm, other=0.)
    k = wl.load(KT, starts=(b, h, 0, 0), shape=(D, K), mask=km, other=0.)
    rq = wl.load(RQ, starts=(b, h, i, 0), shape=(M, 1), mask=rm, other=0.)
    rk = wl.load(RK, starts=(b, h, 0, 0), shape=(1, K), mask=cm, other=0.)
    scale = wl.load(S, starts=(h, 0, 0), shape=(1, 1))
    qh = wl.cast(q, wl.f32) * rq
    kh = wl.cast(wl.cast(k, wl.f32) * rk, wl.f16)
    cosine = wl.gemm(wl.cast(qh, wl.f16), kh, wl.zeros((M, K), wl.f32))
    bias = wl.load(RB, starts=(h, i, 0), shape=(M, K), mask=sm, other=float("-inf"))
    mask = wl.load(A, starts=(w, i, 0), shape=(M, K), mask=sm, other=0.)
    lse = wl.load(LSE, starts=(b, h, i, 0), shape=(M, 1), mask=rm, other=0.)
    scores = cosine * (scale * LOG2E) + bias * LOG2E + mask * LOG2E
    p = wl.exp2(scores - lse)

    do = wl.load(DO, starts=(b, h, i, 0), shape=(M, D), mask=qm, other=0.)
    vt = wl.load(VT, starts=(b, h, 0, 0), shape=(D, K), mask=km, other=0.)
    keep = wl.load(T, starts=(t, i, 0), shape=(M, K), mask=sm, other=0.)
    dp = wl.gemm(do, vt, wl.zeros((M, K), wl.f32)) * keep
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
    dq = wl.gemm(wl.cast(dz / peak, wl.f16), kn, wl.zeros((M, D), wl.f32))
    dq = dq * (peak * scale)
    dq = (dq - qh * wl.reduce(qh * dq, axis=1, kind="add")) * rq
    wl.store(DQ, wl.cast(dq, wl.f16), starts=(b, h, i, 0), mask=qm)


@kernel_global(grid=GRID, block=(64, 1, 1), block_warps=(1, 1),
               attention_tiles=False, outputs=("DK", "DV"))
def swinv2_bwd_kv(Q: QKV, Key: QKV, S: Scale, RQ: Row, RK: Row, DO: Output,
                  DZT: ScoresT, PDT: ProbT, DK: QKV, DV: QKV, batch: wl.index, heads: wl.index):
    b = _BlockIdx().z
    h = _BlockIdx().y
    i = _BlockIdx().x * M
    qm = wl.mem_mask(starts=(0, 0), limits=(N, D), shape=(K, D))
    km = wl.mem_mask(starts=(i, 0), limits=(N, D), shape=(M, D))
    sm = wl.mem_mask(starts=(i, 0), limits=(N, N), shape=(M, K))
    rm = wl.mem_mask(starts=(i, 0), limits=(N, 1), shape=(M, 1))
    cm = wl.mem_mask(starts=(0, 0), limits=(N, 1), shape=(K, 1))
    dz = wl.load(DZT, starts=(b, h, i, 0), shape=(M, K), mask=sm, other=0.)
    peak = wl.max(wl.reduce(wl.max(dz, dz * -1.), axis=1, kind="max"), 1e-12)
    q = wl.load(Q, starts=(b, h, 0, 0), shape=(K, D), mask=qm, other=0.)
    rq = wl.load(RQ, starts=(b, h, 0, 0), shape=(K, 1), mask=cm, other=0.)
    qh = wl.cast(wl.cast(q, wl.f32) * rq, wl.f16)
    dk = wl.gemm(wl.cast(dz / peak, wl.f16), qh, wl.zeros((M, D), wl.f32))
    scale = wl.load(S, starts=(h, 0, 0), shape=(1, 1))
    dk = dk * (peak * scale)
    k = wl.load(Key, starts=(b, h, i, 0), shape=(M, D), mask=km, other=0.)
    rk = wl.load(RK, starts=(b, h, i, 0), shape=(M, 1), mask=rm, other=0.)
    kh = wl.cast(wl.cast(wl.cast(k, wl.f32) * rk, wl.f16), wl.f32)
    dk = (dk - kh * wl.reduce(kh * dk, axis=1, kind="add")) * rk
    wl.store(DK, wl.cast(dk, wl.f16), starts=(b, h, i, 0), mask=km)
    pd = wl.load(PDT, starts=(b, h, i, 0), shape=(M, K), mask=sm, other=0.)
    do = wl.load(DO, starts=(b, h, 0, 0), shape=(K, D), mask=qm, other=0.)
    dv = wl.gemm(pd, do, wl.zeros((M, D), wl.f32))
    wl.store(DV, wl.cast(dv, wl.f16), starts=(b, h, i, 0), mask=km)


KERNELS = (swinv2_fwd, swinv2_bwd_q, swinv2_bwd_kv)


class _CpuTiles:
    """只解释上面三个 kernel 使用的 Weft 操作，批量执行 grid 的 y/z 维。"""

    f16, f32 = torch.float16, torch.float32
    exp2 = staticmethod(torch.exp2)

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
        return starts[:-2] + (slice(i, i + m), slice(j, j + n))

    @classmethod
    def load(cls, source, *, starts, shape, mask=None, other=None):
        valid = mask or shape
        x = source[cls._region(starts, valid)]
        if valid == shape:
            return x
        m, n = valid
        return torch.nn.functional.pad(x, (0, shape[1] - n, 0, shape[0] - m), value=other)

    @classmethod
    def store(cls, destination, value, *, starts, mask):
        m, n = mask
        destination[cls._region(starts, mask)] = value[..., :m, :n]


@lru_cache(maxsize=12)
def _compiled(kernel, hsaco):
    if hsaco:
        return load_kernel(hsaco, metadata=kernel.metadata)
    return compile_kernel(kernel, stage="hsaco")


def _launch(kernel, *args, hsaco=""):
    if hsaco or args[0].is_cuda:
        _compiled(kernel, hsaco)(*args)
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
    idx = SimpleNamespace(y=torch.arange(ny)[None, :], z=torch.arange(nz)[:, None])
    scope = dict(kernel.globals(), wl=_CpuTiles, _BlockIdx=lambda: idx)
    body = FunctionType(kernel.function.__code__, scope)
    for idx.x in range(nx):
        body(*args)


def _chunks(qkv, p, seed):
    # 限制临时矩阵的大小，按同一顺序重放 dropout，不影响反向时的全局 RNG。
    batch, _, _, heads, _ = qkv.shape
    if p:
        generator = torch.Generator(device=qkv.device).manual_seed(seed.item())
    else:
        keep = torch.ones((1, N, N), device=qkv.device, dtype=torch.float32)
    for start in range(0, batch, 32):
        part = slice(start, min(start + 32, batch))
        size = part.stop - start
        if p:
            u = torch.rand((size * heads, N, N), generator=generator, device=qkv.device)
            keep = (u > p).float().div_(1. - p)
        q, k, v = qkv[part].permute(2, 0, 3, 1, 4).unbind()
        yield part, q, k, v, keep


def _inv_norm(x):
    return x.float().square().sum(-1, keepdim=True).clamp_min_(1e-24).rsqrt_()


def _forward_buffers(qkv):
    batch, _, _, heads, _ = qkv.shape
    out = qkv.new_empty((batch, N, heads * D))
    lse = qkv.new_empty((batch, heads, N, 1), dtype=torch.float32)
    return out, lse, torch.empty_like(lse), torch.empty_like(lse)


# 保留原始接口的 torch.compile 边界，使用独立命名空间以便和 Triton 对照。
@torch.library.custom_op("weft::swinv2_attn", mutates_args=())
def _forward(qkv: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor, mask: torch.Tensor,
             p: float, seed: torch.Tensor, fwd_hsaco: str, bwd_q_hsaco: str,
             bwd_kv_hsaco: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, _, _, heads, _ = qkv.shape
    out, lse, rq, rk = _forward_buffers(qkv)
    o = out.view(batch, N, heads, D).transpose(1, 2)
    for part, q, k, v, keep in _chunks(qkv, p, seed):
        rq[part], rk[part] = _inv_norm(q), _inv_norm(k)
        total = torch.empty_like(lse[part])
        _launch(swinv2_fwd, q, k.mT, v, scale, bias, mask, keep,
                rq[part], rk[part].mT, o[part], lse[part], total,
                len(q), heads, len(mask), len(keep), part.start, hsaco=fwd_hsaco)
        lse[part].add_(total.log2_())
    return out, lse, rq, rk


@_forward.register_fake
def _forward_fake(qkv, scale, bias, mask, p, seed, fwd_hsaco, bwd_q_hsaco, bwd_kv_hsaco):
    return _forward_buffers(qkv)


@torch.library.custom_op("weft::swinv2_attn_bwd", mutates_args=())
def _backward(grad: torch.Tensor, qkv: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
              mask: torch.Tensor, seed: torch.Tensor, lse: torch.Tensor, rq: torch.Tensor,
              rk: torch.Tensor, p: float, bwd_q_hsaco: str,
              bwd_kv_hsaco: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, _, _, heads, _ = qkv.shape
    do = grad.contiguous().view(batch, N, heads, D).transpose(1, 2)
    dqkv = torch.empty_like(qkv)
    dscale, dbias = torch.zeros_like(scale), torch.zeros_like(bias)
    for part, q, k, v, keep in _chunks(qkv, p, seed):
        dq, dk, dv = dqkv[part].permute(2, 0, 3, 1, 4).unbind()
        dz = bias.new_empty((len(q), heads, N, N))
        pd = torch.empty_like(dz, dtype=torch.float16)
        ds = torch.empty_like(lse[part])
        _launch(swinv2_bwd_q, q, k.mT, v.mT, scale, bias, mask, keep,
                rq[part], rk[part].mT, do[part], lse[part], k, rk[part],
                dq, dz, pd, ds, len(q), heads, len(mask), len(keep), part.start, hsaco=bwd_q_hsaco)
        _launch(swinv2_bwd_kv, q, k, scale, rq[part], rk[part], do[part],
                dz.mT, pd.mT, dk, dv, len(q), heads, hsaco=bwd_kv_hsaco)
        dscale.add_(ds.sum((0, 2)).view_as(scale))
        dbias.add_(dz.sum(0))
    return dqkv, dscale, dbias


@_backward.register_fake
def _backward_fake(grad, qkv, scale, bias, mask, seed, lse, rq, rk, p, bwd_q_hsaco, bwd_kv_hsaco):
    return torch.empty_like(qkv), torch.empty_like(scale), torch.empty_like(bias)


def _setup_context(ctx, inputs, output):
    # 每次前向保存自己的反向二进制路径，避免多个模型或延迟反向时串用。
    qkv, scale, bias, mask, ctx.p, seed, _, ctx.bwd_q_hsaco, ctx.bwd_kv_hsaco = inputs
    ctx.mark_non_differentiable(*output[1:])
    ctx.save_for_backward(qkv, scale, bias, mask, seed, *output[1:])


def _grad(ctx, grad, _dlse, _drq, _drk):
    grads = _backward(grad, *ctx.saved_tensors, ctx.p, ctx.bwd_q_hsaco, ctx.bwd_kv_hsaco)
    return (*grads, None, None, None, None, None, None)


_forward.register_autograd(_grad, setup_context=_setup_context)


def _hsaco_paths(paths):
    if not isinstance(paths, (tuple, list)) or len(paths) != len(KERNELS):
        raise ValueError("hsaco_paths requires three files in order: FWD BWD_Q BWD_KV")
    result = []
    for kernel, path in zip(KERNELS, paths):
        binary = Path(path).expanduser().resolve()
        if not binary.is_file() or not binary.stat().st_size:
            raise ValueError(f"{kernel.__name__}: missing or empty HSACO file: {binary}")
        result.append(str(binary))
    return tuple(result)


def swinv2_fused_qkv_attention(qkv, scale, rel_bias, attn_mask=None, drop_p=0.0, training=True,
                               *, hsaco_paths=None):
    """(B_,72,3,H,64) -> (B_,72,H*64)。传入 hsaco_paths=(fwd, bwd_q, bwd_kv) 跳过编译。"""
    if qkv.ndim != 5 or qkv.shape[1:3] != (N, 3) or qkv.shape[-1] != D:
        raise ValueError(f"expected (B_,72,3,H,64), got {tuple(qkv.shape)}")
    batch, _, _, heads, _ = qkv.shape
    if not batch or not heads or scale.numel() != heads or rel_bias.shape != (heads, N, N):
        raise ValueError("expected positive B_, H, one scale per head and rel_bias[H,72,72]")
    if not 0 <= drop_p < 1:
        raise ValueError("drop_p must be in [0, 1)")
    if attn_mask is None:
        attn_mask = rel_bias.new_zeros((1, N, N))
    if attn_mask.ndim != 3 or not len(attn_mask) or attn_mask.shape[1:] != (N, N):
        raise ValueError("expected attn_mask[nW,72,72] with nW > 0")
    if any(x.device != qkv.device for x in (scale, rel_bias, attn_mask)):
        raise ValueError("all inputs must be on the same device")
    if qkv.device.type != "cpu" and not (qkv.is_cuda and torch.version.hip):
        raise RuntimeError("SwinV2 requires HIP PyTorch or CPU DSL interpretation")
    binaries = ("", "", "") if hsaco_paths is None else _hsaco_paths(hsaco_paths)
    p = float(drop_p) if training else 0.
    seed = (torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32, device=qkv.device)
            if p else qkv.new_zeros((1,), dtype=torch.int32))
    return _forward(qkv.half().contiguous(), scale.float().reshape(heads, 1, 1).contiguous(),
                    rel_bias.float().contiguous(), attn_mask.float().contiguous(), p, seed, *binaries)[0]


def _check(batch, heads, windows, device, drop_p=0., training=True, *, hsaco_paths=None):
    """独立 FP32 PyTorch 参考，比较输出和三个可导输入的梯度。"""
    import torch.nn.functional as F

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
    torch.manual_seed(123)
    actual = swinv2_fused_qkv_attention(*inputs, mask, drop_p, training, hsaco_paths=hsaco_paths)
    grads = torch.autograd.grad(actual, inputs, grad)

    q, k, v = qkv.float().permute(2, 0, 3, 1, 4).unbind()
    scores = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).mT) * scale + bias
    if windows:
        scores = scores + mask[torch.arange(batch, device=device) % windows, None]
    prob = scores.softmax(-1)
    if training and drop_p:
        torch.manual_seed(123)
        seed = torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32, device=device).item()
        rng = torch.Generator(device=device).manual_seed(seed)
        keep = torch.rand(prob.shape, generator=rng, device=device) > drop_p
        prob = prob * keep / (1. - drop_p)
    expected = (prob @ v).transpose(1, 2).flatten(2).half()
    refs = torch.autograd.grad(expected, inputs, grad)

    errors = []
    for name, got, ref in zip(("out", "dqkv", "d_scale", "d_rel_bias"), (actual, *grads), (expected, *refs)):
        diff = got.float() - ref.float()
        rel = (diff.norm() / ref.float().norm().clamp_min(1e-12)).item()
        errors.append(f"{name}={rel:.3g}")
        if got.shape != ref.shape or got.dtype != ref.dtype or not rel < 0.002:
            raise AssertionError(f"{name}: relative L2={rel}, max abs={diff.abs().max().item()}")
    print(f"PASS B_={batch} H={heads} nW={windows} drop_p={drop_p} training={training}"
          f" | relative L2: {', '.join(errors)}", flush=True)


def run(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Weft Swin V2 cosine window attention")
    parser.add_argument("--stage", choices=("compile", "check", "compile-run", "run"), default="check",
                        help="compile to LLVM, check DSL on CPU, build and check on HIP, or check existing HSACOs")
    parser.add_argument("--hsaco", "--hsacopath", nargs=3, metavar=("FWD", "BWD_Q", "BWD_KV"),
                        help="three precompiled binaries for --stage run, in launch order")
    parser.add_argument("--fwd-hsaco", "--hsaco-fwd", help="swinv2_fwd binary")
    parser.add_argument("--bwd-q-hsaco", "--hsaco-bwd-q", help="swinv2_bwd_q binary")
    parser.add_argument("--bwd-kv-hsaco", "--hsaco-bwd-kv", help="swinv2_bwd_kv binary")
    parser.add_argument("--device", type=int, default=0, help="HIP device index")
    parser.add_argument("--output-dir", help="LLVM build directory for --stage compile")
    parser.add_argument("--full", action="store_true", help="test 900 High and 225 Core windows")
    args = parser.parse_args(argv)
    named = (args.fwd_hsaco, args.bwd_q_hsaco, args.bwd_kv_hsaco)
    paths = None
    if args.stage == "run":
        if args.hsaco and any(named):
            parser.error("use either --hsaco FWD BWD_Q BWD_KV or the three named HSACO options")
        if not args.hsaco and not all(named):
            parser.error("--stage run requires --hsaco FWD BWD_Q BWD_KV or all three named HSACO options")
        try:
            paths = _hsaco_paths(args.hsaco or named)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    elif args.hsaco or any(named):
        parser.error("HSACO paths require --stage run")
    if args.stage == "compile":
        for kernel in KERNELS:
            print(kernel(stage="compile", output_dir=args.output_dir), flush=True)
        return
    if args.stage in ("compile-run", "run"):
        from weft.runtime import require_hip
        require_hip()
        if not 0 <= args.device < torch.cuda.device_count():
            parser.error(f"HIP device {args.device} is unavailable")
        device = f"cuda:{args.device}"
        if paths:
            for kernel, path in zip(KERNELS, paths):
                print(f"{kernel.__name__} = {path}", flush=True)
    else:
        device = "cpu"
        torch.set_num_threads(min(torch.get_num_threads(), 8))
        for kernel in KERNELS:
            wl.compile(kernel)
    print(f"Checking {args.stage} on {device} against PyTorch FP32 (relative L2 < 0.002)", flush=True)
    for heads, windows in ((12, 900), (24, 225)):
        for masked in (False, True):
            _check(windows if args.full else 4, heads,
                   (windows if args.full else 2) if masked else 0, device, hsaco_paths=paths)
    _check(4, 12, 2, device, drop_p=0.25, hsaco_paths=paths)
    _check(4, 24, 2, device, drop_p=0.25, training=False, hsaco_paths=paths)
    print("PASS: all six forward and backward checks passed.", flush=True)


if __name__ == "__main__":
    run()
