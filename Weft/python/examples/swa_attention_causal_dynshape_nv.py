"""动态因果 SWA：用户在 run 中选择模式、准备输入并校验。

CPU 编译：PYTHONPATH=Weft/python python3 本文件 --stage compile
完整执行：--stage compile-run --kernel tileD --batch 4；仅执行：--stage run --hsacopath kernel.hsaco
调用形式：swa_dynshape[dict(stage=stage)](q, k, v, o, qlen, kvlen, batch)
compile 返回 LLVM IR 路径；执行模式返回 O；metadata 均自动从 DSL 解析生成。
离线 CUDA：--stage run --cubin Weft/ktest.cubin（自动识别 tileD 入口）。
CUDA 默认对比 PyTorch SDPA（含显式窗口 mask）；设置 FA_SO_PATH 时同时对比 flash_attn_2_cuda.fwd。
causal 使用右下对齐：kj <= qi + kvLen - qLen；全遮蔽行输出零。
全局缓冲区使用连续 BHSD 物理布局，尾块用 mask 处理。
窗口语义为 0 <= qi + kvLen - qLen - kj < 512；FA 窗口为 511/0。
"""

from pathlib import Path

import weft.language as wl
from weft import PipelineConfig, kernel_global
from weft.language import _BlockIdx


H, D = 32, 128
BM, BN, WINDOW = 128, 64, 512
B, SQ, SK = wl.dim("batch"), wl.dim("qLen"), wl.dim("kvLen")  # 运行期维度，不是 constexpr

# 1D grid 映射已直接在 DSL 内手写表达，关闭后端自动 workgroup 重排避免重复干预。
PIPELINE = PipelineConfig.load(Path(__file__).with_name("attention.swa.pipeline.json"))
PIPELINE.options.update({
    "workgroup-group-size": 0,
    "workgroup-reverse": False,
    "workgroup-flatten-batch": False,
})

QType = wl.global_mem(
    (B, H, SQ, D), wl.f16, strides=(H * SQ * D, SQ * D, D, 1), role="q", alignment=16
)
KType = wl.global_mem(
    (B, H, D, SK), wl.f16, strides=(H * SK * D, SK * D, 1, D), role="k", alignment=16
)
VType = wl.global_mem(
    (B, H, SK, D), wl.f16, strides=(H * SK * D, SK * D, D, 1), role="v", alignment=16
)
OType = wl.global_mem(
    (B, H, SQ, D), wl.f16, strides=(H * SQ * D, SQ * D, D, 1), alignment=16
)


@kernel_global(
    grid=(wl.cdiv(SQ, BM) * H * B, 1, 1),
    block=(256, 1, 1),
    query_tile=BM,
    finite_scores=True,
    attention_tiles=False,
    block_warps=(8, 1),
    pipeline=PIPELINE,
    outputs=("O",),
    shm_max_budget=D * BN * 4 * 2,  # bytes：K/V 双缓冲共 64 KB，Q 预加载后与 K/V 复用物理 shared 空间。
)
def swa_dynshape(Q: QType, K: KType, V: VType, O: OType,
            qLen: wl.index, kvLen: wl.index, batch: wl.index):
    # 仅使用一维 bx，在 DSL 中由用户自由定义 bx -> (q_bid, by, bz) 的映射：
    # 按 seqlen (num_q) 自适应选择分组宽度，同 head 连续滑动窗口重叠提升 K/V L2 命中，并反转 causal query 顺序。
    bx = _BlockIdx().x
    num_q = wl.cdiv(qLen, BM)
    # 按 BM=128 下的 num_q 分档选择 group_size = 1 << group_shift（无分支 arith.select）：
    #   num_q <= 2  (qLen <= 256)  -> shift=0 (group_size=1)  ：短序列不分组，优先铺满各 head/batch
    #   num_q <= 8  (qLen <= 1024) -> shift=2 (group_size=4)  ：中短序列兼顾 SM 铺满与 L2 复用
    #   num_q < 32  (qLen < 4096)  -> shift=3 (group_size=8)  ：中长序列兼顾 L2 命中与 causal 均衡
    #   num_q >= 32 (qLen >= 4096) -> shift=4 (group_size=16) ：长序列大分组，连续窗口重叠提升 K/V L2 命中
    # 用无符号 udiv + 减法替代 sdiv+urem 组合，避免 prologue 展开多套 64 位软件除法。
    group_shift = wl.select(
        num_q <= 2, 0,
        wl.select(
            num_q <= 8, 2,
            wl.select(num_q < 32, 3, 4),
        ),
    )
    group_size = wl.constant(1, wl.index) << group_shift
    group_span = (H * batch) << group_shift
    group_id = wl.udiv(bx >> (group_shift + 5), batch)
    group_start = group_id << group_shift
    within_group = bx - group_id * group_span
    group_width = wl.umin(group_size, num_q - group_start)
    hb = wl.udiv(within_group, group_width)
    q_in_group = within_group - hb * group_width
    q_bid = wl.in_bounds((num_q - 1) - (group_start + q_in_group), num_q)
    by = hb % H
    bz = wl.in_bounds(wl.udiv(hb, H), batch)

    scale = wl.cast(wl.constant(0.127531052, wl.f32), wl.f16)
    neg_inf = wl.constant(float("-inf"), wl.f32)
    zero = wl.constant(0.0, wl.f32)
    zero_half = wl.constant(0.0, wl.f16)
    q0 = q_bid * BM
    causal_offset = kvLen - qLen

    q_mask = wl.mem_mask(starts=(q0, 0), limits=(qLen, D), shape=(BM, D))
    acc = wl.zeros((BM, D), wl.f32)
    l = wl.zeros((BM, 1), wl.f32)
    # 首个 KV tile 可能整行过期；有限初值避免 -inf - (-inf) 产生 NaN。
    max_init = wl.constant(-3.4028234663852886e38, wl.f32)
    m = wl.full((BM, 1), max_init, wl.f32)

    # Q 在主循环外一次性加载并在寄存器内完成预缩放，物理 shared 空间随即释放供 K/V 双缓冲复用。
    q = wl.load(
        Q, starts=(bz, by, q0, 0), shape=(BM, D),
        mask=q_mask, other=zero_half,
    )
    q_scaled = wl.mul(q, scale)

    # 只遍历与本 Q 块窗口相交的 KV tiles，避免计算整个因果前缀。
    # 首行最早的 key 是 q0+causal_offset-WINDOW+1；向下对齐 BN，
    # 再用 affine 多结果下界截到零，保留访存坐标的 affine 性质。
    # BM=128, BN=64, WINDOW=512 时，对齐的 causal_offset 最多 9 个 tile，非对齐时最多 10 个。
    first_kv = wl.maximum(0, ((q0 + causal_offset - WINDOW + 1) // BN) * BN)
    # 右下对齐后的块末端；上界 <= 0 的块不读 KV，直接写零。
    for kv0 in wl.PipelinedFor(first_kv, wl.minimum(q0 + BM + causal_offset, kvLen), step=BN, num_stages=2):
        k_mask = wl.mem_mask(starts=(0, kv0), limits=(D, kvLen), shape=(D, BN))
        v_mask = wl.mem_mask(starts=(kv0, 0), limits=(kvLen, D), shape=(BN, D))
        k = wl.load(
            K, starts=(bz, by, 0, kv0), shape=(D, BN),
            mask=k_mask, other=zero_half,
        )

        # 注解可省略；这里只表达逻辑 shape/dtype，不指定 shared/register。
        scores: wl.tile[(BM, BN), wl.f32] = wl.gemm(
            q_scaled, k, wl.zeros((BM, BN), wl.f32), transA=False, transB=False
        )

        # 右下对齐窗口：0 <= qi + causal_offset - kj < WINDOW。
        # 执行中的 KV tile 满足 -BM < q0+causal_offset-kv0 <= WINDOW+BN-2，
        # 所以逐元素差值在 [2-BM-BN, WINDOW+BN+BM-3]，本配置为 [-190, 701]。
        # 仅截取这个相对差值的低 32 位：负数仍被 uge 屏蔽，避免逐元素 i64
        # 加减/比较；qLen/kvLen、循环上下界和全局地址继续使用 64 位。
        # 改 BM/BN/WINDOW 时须保持上述范围处于 [WINDOW-2**32, 2**32-1]。
        bias = wl.mask(
            starts=(q0, kv0), sizes=(BM, BN), dtype=wl.f32,
            body=lambda qi, kj: wl.if_value(
                wl.uge((qi + causal_offset - kj) & 0xFFFFFFFF, WINDOW)
                | wl.uge(kj, kvLen), neg_inf, zero
            ),
        )
        scores = wl.add(scores, bias)

        # 整合全部七种 softmax_role，包括输出累加器的 rescale。
        # 四个结果都是 tile，形状和 dtype 按 op 契约推导。
        p, l, m, acc_scaled = wl.online_softmax(
            scores, l, m, acc, axis=1, exp_mode="exp2-v1"
        )
        p_half = wl.cast(p, wl.f16)

        v = wl.load(
            V, starts=(bz, by, kv0, 0), shape=(BN, D),
            mask=v_mask, other=zero_half,
        )
        pv = wl.gemm(
            p_half, v, wl.zeros((BM, D), wl.f32), transA=False, transB=False
        )
        acc = wl.add(acc_scaled, pv)

    # qLen > kvLen 时前 qLen-kvLen 行全遮蔽；其输出为零。
    # 非空行至少有一个 exp2(0)=1，因此此处不会改变正常归一化。
    denominator = wl.max(l, wl.constant(1.0, wl.f32))
    result = wl.div(acc, denominator)
    wl.store(
        O, wl.cast(result, wl.f16),
        starts=(bz, by, q0, 0), mask=q_mask,
    )


def _select_kernel(variant, cubin):
    """GenCubin.sh 保存 ELF 的 .text.<entry>，用对应的 DSL 解析入口和 block。"""
    import runpy

    if variant == "auto" and cubin:
        binary = Path(cubin).expanduser().read_bytes()
        if (b".text.swa_dynshape_tileD\0" in binary
                and b".text.swa_dynshape\0" not in binary):
            variant = "tileD"
    if variant == "tileD":
        source = Path(__file__).with_name("swa_attention_causal_dynshape_tileD.py")
        return runpy.run_path(str(source))["swa_dynshape_tileD"]
    return swa_dynshape


def _flash_baseline(path, q, k, v):
    import sys

    extension_path = Path(path).expanduser().resolve(strict=True)
    sys.path.insert(0, str(extension_path.parent))
    try:
        import flash_attn_2_cuda
    finally:
        sys.path.pop(0)
    if not extension_path.samefile(flash_attn_2_cuda.__file__):
        raise ValueError(f"FlashAttention extension mismatch: {flash_attn_2_cuda.__file__}")

    def baseline():
        return flash_attn_2_cuda.fwd(
            q, k, v, None, None, 0.0, D ** -0.5, True, WINDOW - 1, 0,
            0.0, False, None, True, None, 0.0)[0]

    return baseline


def _sdpa_baseline(q, k, v):
    import torch
    from weft._attention_runner import attention_mask

    # SDPA 需显式构造右下对齐的滑动窗口因果 mask。
    qlen, kvlen = q.shape[-2], k.shape[-2]
    mask = attention_mask(qlen, kvlen, causal=True, window=WINDOW, device=q.device)

    def baseline():
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False, scale=D ** -0.5)

    return baseline


def _compare(name, baseline, invoke, first, out, args, params):
    import torch
    from weft._attention_runner import timing_summary

    print(f"baseline={name}, causal_alignment=bottom-right, window={WINDOW}", flush=True)
    first_passed = torch.allclose(first, baseline(), atol=1e-2, rtol=1e-2)
    oref, baseline_ms, ours_ms = invoke.benchmark(
        baseline, warmup=args.warmup, repeat=args.repeat)
    passed = first_passed and torch.allclose(out, oref, atol=1e-2, rtol=1e-2)
    print("==== Pass =====" if passed else "==== Fail =====")
    maxerror = (out.float() - oref.float()).abs().max().item()
    print(f"maxerror={maxerror:.8g} (max absolute error)")
    ours_stats, baseline_stats = timing_summary(ours_ms), timing_summary(baseline_ms)
    for label, stats in (("ours", ours_stats), ("baseline", baseline_stats)):
        print(f"{label} (ms): min={stats['min']:.6f}, median={stats['median']:.6f}, "
              f"p90={stats['p90']:.6f}, max={stats['max']:.6f}")
    ours, reference = ours_stats["median"], baseline_stats["median"]
    acc = reference / ours if ours > 0 else None
    print(f"ours_ms={ours:.6f}, baseline_ms={reference:.6f}, acc={acc}, {params}, baseline={name}")
    return passed


def run(argv=None):
    """用户控制输入、模式、baseline 和校验；装饰器负责编译和启动。"""
    import argparse
    import os
    from contextlib import nullcontext

    parser = argparse.ArgumentParser(description="Dynamic causal Weft SWA")
    parser.add_argument("--stage", choices=("compile", "compile-run", "run"), default="compile-run")
    binary = parser.add_mutually_exclusive_group()
    binary.add_argument("--hsacopath", "--hsaco", dest="hsacopath")
    binary.add_argument("--cubin", "--cubinpath", help="CUDA binary from GenCubin.sh")
    parser.add_argument("--kernel", choices=("auto", "main", "tileD"), default="auto",
                        help="auto: detect tileD in --cubin, otherwise use the main kernel")
    parser.add_argument(
        "--baseline",
        choices=("auto", "cudnn", "flash", "efficient", "fa", "both", "sdpa"),
        default="auto",
        help="auto: PyTorch SDPA (plus FA if FA_SO_PATH is set); "
             "cudnn/flash/efficient: force specific PyTorch SM80 SDPA backend",
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--q-len", type=int, default=4100)
    parser.add_argument("--kv-len", type=int, default=2048)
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
    stage = args.stage  # 用户在这里选择模式，或直接改为 "compile" / "run"。
    batch, qlen, kvlen = args.batch, args.q_len, args.kv_len
    if any(not 0 < n < 2**63 for n in (batch, qlen, kvlen)):
        raise ValueError("batch, q_len and kv_len must be positive signed i64 integers")
    if args.device < 0 or args.warmup < 0 or args.repeat <= 0:
        raise ValueError("device/warmup must be nonnegative; repeat must be positive")
    if stage == "run" and args.hsacopath is None and args.cubin is None:
        parser.error("--stage run requires --hsacopath or --cubin")
    if stage != "run" and (args.hsacopath is not None or args.cubin is not None):
        parser.error("--hsacopath and --cubin require --stage run")

    kernel = _select_kernel(args.kernel, args.cubin)

    q = k = v = o = None  # compile 只依赖 DSL 声明，不需要 torch 或 GPU。
    if stage in ("compile-run", "run"):
        import torch
        from weft.runtime import _is_cuda_runtime

        cuda = _is_cuda_runtime(torch)
        fa_path = os.environ.get("FA_SO_PATH")
        if args.baseline == "auto":
            baselines = ["sdpa"] + (["fa"] if fa_path else [])
        else:
            baselines = ["sdpa", "fa"] if args.baseline == "both" else [args.baseline]
        if "fa" in baselines and not fa_path:
            parser.error("FlashAttention requires FA_SO_PATH")
        if (args.cubin or any(b in baselines for b in ("cudnn", "flash", "efficient"))) and not cuda:
            parser.error("--cubin and CUDA SDPA backends require CUDA PyTorch")
        if args.device >= torch.cuda.device_count():
            raise ValueError(f"GPU device {args.device} is unavailable")
        with torch.cuda.device(args.device):
            torch.manual_seed(args.seed)
            q = torch.rand((batch, H, qlen, D), device="cuda", dtype=torch.float16)
            k = torch.rand((batch, H, kvlen, D), device="cuda", dtype=torch.float16)
            v = torch.rand_like(k)
            o = torch.full_like(q, float("nan"))

    # [] 选择模式与编译参数，() 只传 kernel 参数；grid 从 metadata 自动计算。
    # Python 下标不支持 [stage=...]，因此使用 [dict(stage=...)]。
    invoke = kernel[dict(
        stage=stage, hsacopath=args.hsacopath, cubin=args.cubin,
        compiler=args.compiler, codegen=args.codegen,
        output_dir=args.output_dir, pipeline=args.pipeline, timeout=args.timeout,
        opt_level=args.opt_level, llvm_dir=args.llvm_dir, rocm_bc=args.rocm_bc,
        gpu_arch=args.gpu_arch,
    )]
    result = invoke(q, k, v, o, qlen, kvlen, batch)
    op = "SWA" if kernel is swa_dynshape else "SWA-tileD"
    params = (f"op={op}, B={batch}, H={H}, S_q={qlen}, S_kv={kvlen}, D={D}, "
              f"dtype=fp16, causal=True, BM={BM}, BN={BN}, window={WINDOW}")
    if stage == "compile":
        print(params)
        print(f"LLVM IR 路径 = {result}")
        return result
    failed = []
    with torch.cuda.device(args.device), torch.inference_mode():
        # 计时会覆盖输出；两个参考实现都要检查首次执行有无漏写。
        first = result.clone() if len(baselines) > 1 else result
        for backend in baselines:
            context = nullcontext()
            if backend == "fa":
                name = "FlashAttention"
                baseline = _flash_baseline(fa_path, q, k, v)
            else:
                name = "PyTorch SDPA"
                baseline = _sdpa_baseline(q, k, v)
                if backend in ("cudnn", "flash", "efficient"):
                    from torch.nn.attention import SDPBackend, sdpa_kernel
                    backend_map = {
                        "cudnn": ("NVIDIA cuDNN", SDPBackend.CUDNN_ATTENTION),
                        "flash": ("PyTorch FA2 (SM80)", SDPBackend.FLASH_ATTENTION),
                        "efficient": ("PyTorch CUTLASS (SM80)", SDPBackend.EFFICIENT_ATTENTION),
                    }
                    name, sdp_backend = backend_map[backend]
                    # 强制使用指定的 SDPA 后端，避免静默回退到其他实现。
                    context = sdpa_kernel(sdp_backend)
            with context:
                if not _compare(name, baseline, invoke, first, result, args, params):
                    failed.append(name)
    if failed:
        raise RuntimeError(f"Attention result differs from {', '.join(failed)}")
    return result


if __name__ == "__main__":
    run()
