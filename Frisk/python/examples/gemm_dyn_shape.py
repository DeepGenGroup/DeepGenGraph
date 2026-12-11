"""动态 M/N/K GEMM：FP16 输入/输出，FP32 累加，连续行主序布局。

在仓库根目录运行：
  PYTHONPATH=Frisk/python python3 Frisk/python/examples/gemm_dyn_shape.py --stage compile
  PYTHONPATH=Frisk/python python3 Frisk/python/examples/gemm_dyn_shape.py --stage compile-run
  PYTHONPATH=Frisk/python python3 Frisk/python/examples/gemm_dyn_shape.py --stage run --hsacopath kernel.hsaco
调用形式：Gemm[dict(stage=stage)](a, b, c, m, n, k)
compile 返回 LLVM IR 路径；执行模式返回 C；metadata 自动从 DSL 解析生成。

默认以同目录 attention.noncausal.pipeline.json 为基础，使用 buffer DMA，
关闭依赖 attention 角色的 tile/swizzle 和 workgroup 重排选项，原文件不变。
--pipeline 可指定其他基础配置；实际配置由编译接口保存在 build.json 中。
M/N/K 是运行期参数，不参与编译特化；静态 tile 为 128x128x32，尾块使用 mask。
Pass 自动剥离 K 尾块；M/N 完整且地址对齐时主循环使用 A/B 双缓冲预取。
GPU 上与 torch.mm 对比，输出正确性、计时及 TFLOPS。
"""

from pathlib import Path

import frisk.language as fr
from frisk import kernel_global
from frisk.language import _BlockIdx


M, N, K = fr.dim("m"), fr.dim("n"), fr.dim("k")
BM, BN, BK = 128, 128, 32
AType = fr.global_mem((M, K), fr.f16, strides=(K, 1))
BType = fr.global_mem((K, N), fr.f16, strides=(N, 1))
CType = fr.global_mem((M, N), fr.f16, strides=(N, 1))


def _gemm_pipeline(base):
    """Adapt the attention preset without changing its file or the backend."""
    from frisk import PipelineConfig

    config = PipelineConfig.load(base).to_dict()
    config["options"].update({
        # Guarded byte-addressed descriptors support the dynamic GEMM ABI.
        # gfx936 global_load_dword ... lds (split32) corrupts this kernel.
        "dma-export": "asm128",
        "dma-pack": "legacy",
        # These hints require paired QK/PV GEMMs and attention argument roles.
        "qk-tile": 0,
        "vo-tile": 0,
        "swizzle-k": "off",
        "k-dma": "128",
        # Dynamic group remapping currently expects seq_len_args/query_tile.
        "workgroup-group-size": 0,
    })
    config["environment"].update({
        "FRISK_GM_TO_SHM_MODE": "legacy",
        # Arbitrary runtime K/N strides do not guarantee 16-byte row alignment.
        "FRISK_GM_TO_SHM_ALIGNMENT": "0",
    })
    return PipelineConfig.load(config)


@kernel_global(
    grid=(fr.cdiv(M, BM), fr.cdiv(N, BN), 1),
    block=(256, 1, 1),
    block_warps=(4, 1),
    pipeline=_gemm_pipeline(Path(__file__).with_name("attention.noncausal.pipeline.json")),
    outputs=("C",),
)
def Gemm(A: AType, B: BType, C: CType, m: fr.index, n: fr.index, k: fr.index):
    m0 = _BlockIdx().x * BM
    n0 = _BlockIdx().y * BN
    zero_half = fr.constant(0.0, fr.f16)
    acc_init = fr.zeros((BM, BN), fr.f32)
    # Passes peel K's tail and guard the full-tile, aligned A/B pipeline.
    # full_k = k // BK * BK
    # tail_k = k - full_k
    with fr.affine_for(0, k, step=BK, iter_args=(acc_init,),
                       attrs={"frisk.pipeline_opt": 2}) as loop:
        k0 = loop.iv
        acc, = loop.iter_args
        a_mask = fr.mem_mask(starts=(m0, k0), limits=(m, k), shape=(BM, BK))
        b_mask = fr.mem_mask(starts=(k0, n0), limits=(k, n), shape=(BK, BN))
        a = fr.load(A, starts=(m0, k0), shape=(BM, BK), mask=a_mask, other=zero_half)
        b = fr.load(B, starts=(k0, n0), shape=(BK, BN), mask=b_mask, other=zero_half)
        product = fr.gemm(a, b, acc, transA=False, transB=False)
        fr.yield_(product)
    result, = loop.results
    c_mask = fr.mem_mask(starts=(m0, n0), limits=(m, n), shape=(BM, BN))
    fr.store(C, fr.cast(result, fr.f16), starts=(m0, n0), mask=c_mask)


def run(argv=None):
    """用户控制输入、模式、baseline 和校验；装饰器负责编译和启动。"""
    import argparse
    import math

    parser = argparse.ArgumentParser(description="Compile and benchmark dynamic-shape Frisk GEMM")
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
    parser.add_argument("--compiler", help="FriskExe path; overrides FRISK_EXE_PATH")
    parser.add_argument("--codegen", help="HSACO script; overrides FRISK_CODEGEN_PATH")
    parser.add_argument("--llvm-dir", help="DTK/ROCm LLVM bin directory; otherwise inherits LLVM_DIR")
    parser.add_argument("--rocm-bc", help="Device bitcode directory; otherwise inherits ROCM_BC")
    parser.add_argument("--gpu-arch", help="LLVM GPU target, e.g. gfx936; inherits GPU_ARCH")
    parser.add_argument("--pipeline", help="Base pipeline JSON (GEMM compatibility overrides are applied); "
                        "defaults to attention.noncausal.pipeline.json")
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
        pipeline=_gemm_pipeline(args.pipeline) if args.pipeline is not None else None,
        timeout=args.timeout, opt_level=args.opt_level,
        llvm_dir=args.llvm_dir, rocm_bc=args.rocm_bc, gpu_arch=args.gpu_arch,
    )]
    if stage == "compile":
        # compile 只依赖 DSL 声明，不需要 torch 或 GPU。
        result = invoke()
        print(f"LLVM IR 路径={result}")
        return result

    import torch
    from frisk._attention_runner import timing_summary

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
        print(f"GPU: {torch.cuda.get_device_name(args.device)}; M={m}, N={n}, K={k}")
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
        print(f"GEMM TFLOPS: {kernel_tflops}; torch.mm TFLOPS: {torch_tflops}; speedup: {speedup}")
        if not passed:
            raise RuntimeError("GEMM result differs from torch.mm")
    return c


if __name__ == "__main__":
    run()
