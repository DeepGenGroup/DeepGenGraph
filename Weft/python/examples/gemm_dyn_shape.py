"""动态 M/N/K GEMM：FP16 输入/输出，FP32 累加，连续行主序布局。

在仓库根目录运行：
  PYTHONPATH=Weft/python python3 Weft/python/examples/gemm_dyn_shape.py --stage compile
  PYTHONPATH=Weft/python python3 Weft/python/examples/gemm_dyn_shape.py --stage compile-run
  PYTHONPATH=Weft/python python3 Weft/python/examples/gemm_dyn_shape.py --stage run --hsacopath kernel.hsaco
调用形式：Gemm[dict(stage=stage)](a, b, c, m, n, k)
compile 返回 LLVM IR 路径；执行模式返回 C；metadata 自动从 DSL 解析生成。

默认加载同目录 gemm.pipeline.json，使用 buffer DMA。
配置中关闭依赖 attention 角色的 tile/swizzle 和 workgroup 重排选项，
不预设动态步长对齐，由 Pass 生成运行时检查。
MODE=async 独立开启 copy 到 async_copy 的转换；循环属性只控制流水线调度。
--pipeline 可指定其他配置，直接使用其内容；实际配置保存在 build.json 中。
M/N/K 是运行期参数，不参与编译特化；静态 tile 为 64x64x32，尾块使用 mask。
Pass 自动剥离 K 尾块；M/N 完整且地址对齐时主循环使用 A/B 双缓冲预取。
GPU 上与 torch.mm 对比，输出正确性、计时及 TFLOPS。
"""

from pathlib import Path

import weft.language as wl
from weft import kernel_global
from weft.language import _BlockIdx


M, N, K = wl.dim("m"), wl.dim("n"), wl.dim("k")
BM, BN, BK = 64, 64, 32
# 可为 A、B 分别传 alignment=16，保证 data_ptr() 按 16 字节对齐。
# 示例省略该参数，保留对任意合法 FP16 指针的支持。动态 K/N 行跨度仍单独检查。
AType = wl.global_mem((M, K), wl.f16, strides=(K, 1))
BType = wl.global_mem((K, N), wl.f16, strides=(N, 1))
CType = wl.global_mem((M, N), wl.f16, strides=(N, 1))

# A 和 B 各占 4 KiB，双缓冲共 16 KiB。


@kernel_global(
    grid=(wl.cdiv(M, BM), wl.cdiv(N, BN), 1),
    block=(256, 1, 1),
    block_warps=(4, 1),
    pipeline=Path(__file__).with_name("gemm.pipeline.json"),
    outputs=("C",),
    shm_max_budget=2*1024*(BM*BK+BK*BN)
)
def Gemm(A: AType, B: BType, C: CType, m: wl.index, n: wl.index, k: wl.index):
    m0 = _BlockIdx().x * BM
    n0 = _BlockIdx().y * BN
    zero_half = wl.constant(0.0, wl.f16)
    acc = wl.zeros((BM, BN), wl.f32)
    # Passes peel K's tail and guard the full-tile, aligned A/B pipeline.
    for k0 in wl.PipelinedFor(0, k, step=BK, num_stages=2):
        a_mask = wl.mem_mask(starts=(m0, k0), limits=(m, k), shape=(BM, BK))
        b_mask = wl.mem_mask(starts=(k0, n0), limits=(k, n), shape=(BK, BN))
        a = wl.load(A, starts=(m0, k0), shape=(BM, BK), mask=a_mask, other=zero_half)
        b = wl.load(B, starts=(k0, n0), shape=(BK, BN), mask=b_mask, other=zero_half)
        acc = wl.gemm(a, b, acc, transA=False, transB=False)
    c_mask = wl.mem_mask(starts=(m0, n0), limits=(m, n), shape=(BM, BN))
    wl.store(C, wl.cast(acc, wl.f16), starts=(m0, n0), mask=c_mask)


def run(argv=None):
    """用户控制输入、模式、baseline 和校验；装饰器负责编译和启动。"""
    import argparse
    import math

    parser = argparse.ArgumentParser(description="Compile and benchmark dynamic-shape Weft GEMM")
    parser.add_argument("--stage", choices=("compile", "compile-run", "run"), default="compile-run")
    parser.add_argument("--hsacopath", "--hsaco", dest="hsacopath")
    parser.add_argument("--m", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--output-dir", help="Parent of isolated per-build artifact directories")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--opt-level", type=int, choices=range(4), default=3)
    parser.add_argument("--compiler", help="weftc path; overrides WEFT_EXE_PATH")
    parser.add_argument("--codegen", help="HSACO script; overrides WEFT_CODEGEN_PATH")
    parser.add_argument("--llvm-dir", help="DTK/ROCm LLVM bin directory; otherwise inherits LLVM_DIR")
    parser.add_argument("--rocm-bc", help="Device bitcode directory; otherwise inherits ROCM_BC")
    parser.add_argument("--gpu-arch", help="LLVM GPU target, e.g. gfx936; inherits GPU_ARCH")
    parser.add_argument("--pipeline", help="Pipeline JSON used as supplied; defaults to gemm.pipeline.json")
    args = parser.parse_args(argv)
    stage = args.stage
    m, n, k = args.m, args.n, args.k
    if any(not 0 < x < 2**63 for x in (m, n, k)):
        raise ValueError("m, n and k must be positive signed i64 dimensions")
    if any(x * y >= 2**63 for x, y in ((m, n), (m, k), (k, n))):
        raise ValueError("matrix element counts must fit signed i64 indexing")
    if args.device < 0 or args.warmup < 0 or args.repeat <= 0:
        raise ValueError("device/warmup must be nonnegative; repeat must be positive")
    if any(not math.isfinite(x) or x < 0 for x in (args.atol, args.rtol)):
        raise ValueError("atol and rtol must be finite and nonnegative")
    if stage == "run" and args.hsacopath is None:
        parser.error("--stage run requires --hsacopath")
    if stage != "run" and args.hsacopath is not None:
        parser.error("--hsacopath requires --stage run")

    # [] 选择模式与编译参数，() 只传 kernel 参数；grid 从 metadata 自动计算。
    invoke = Gemm[dict(
        stage=stage, hsacopath=args.hsacopath,
        compiler=args.compiler, codegen=args.codegen,
        output_dir=args.output_dir,
        pipeline=args.pipeline,
        timeout=args.timeout, opt_level=args.opt_level,
        llvm_dir=args.llvm_dir, rocm_bc=args.rocm_bc, gpu_arch=args.gpu_arch,
    )]
    params = f"op=GEMM, M={m}, N={n}, K={k}, dtype=fp16, BM={BM}, BN={BN}, BK={BK}"
    if stage == "compile":
        # compile 只依赖 DSL 声明，不需要 torch 或 GPU。
        result = invoke()
        print(params)
        print(f"LLVM IR 路径 = {result}")
        return result

    import torch
    from weft._attention_runner import timing_summary

    if args.device >= torch.cuda.device_count():
        raise ValueError(f"GPU device {args.device} is unavailable")
    with torch.cuda.device(args.device), torch.inference_mode():
        generator = torch.Generator(device=f"cuda:{args.device}").manual_seed(args.seed)
        a = torch.randn((m, k), device="cuda", dtype=torch.float16, generator=generator)
        b = torch.randn((k, n), device="cuda", dtype=torch.float16, generator=generator)
        c = torch.full((m, n), float("nan"), device="cuda", dtype=torch.float16)
        reference = torch.empty_like(c)
        c = invoke(a, b, c, m, n, k)
        # c = Gemm[dict(stage="run", hsacopath="kernel.hsaco")](a, b, c, m, n, k)

        def baseline():
            return torch.mm(a, b, out=reference)

        # 先校验首次执行，防止重复执行掩盖未写入的输出。
        first_passed = torch.allclose(c, baseline(), atol=args.atol, rtol=args.rtol)
        # 复用已编译模块和输出缓冲区，计时区间只包含 kernel 执行。
        cref, baseline_ms, kernel_ms = invoke.benchmark(
            baseline, warmup=args.warmup, repeat=args.repeat)
        actual, expected = c.float(), cref.float()
        difference = (actual - expected).abs()
        finite = torch.isfinite(actual) & torch.isfinite(expected)
        mismatch = ~finite | ~torch.isclose(actual, expected, atol=args.atol, rtol=args.rtol)
        mismatch_count = mismatch.sum().item()
        passed = first_passed and mismatch_count == 0
        print(f"GPU: {torch.cuda.get_device_name(args.device)}")
        print(f"Correctness: {'PASS' if passed else 'FAIL'}; "
              f"max_abs_error={difference.max().item()}; mismatches={mismatch_count}")
        kernel_stats, baseline_stats = timing_summary(kernel_ms), timing_summary(baseline_ms)
        for name, stats in (("GEMM", kernel_stats), ("torch.mm", baseline_stats)):
            print(f"{name} (ms): min={stats['min']:.6f}, median={stats['median']:.6f}, "
                  f"p90={stats['p90']:.6f}, max={stats['max']:.6f}")
        ours, reference_ms = kernel_stats["median"], baseline_stats["median"]
        flops = 2 * m * n * k
        kernel_tflops = flops / (ours * 1e9) if ours > 0 else None
        torch_tflops = flops / (reference_ms * 1e9) if reference_ms > 0 else None
        speedup = reference_ms / ours if ours > 0 else None
        print(f"GEMM TFLOPS: {kernel_tflops}; torch.mm TFLOPS: {torch_tflops}; speedup: {speedup}, {params}")
        if not passed:
            raise RuntimeError("GEMM result differs from torch.mm")
    return c


if __name__ == "__main__":
    run()
