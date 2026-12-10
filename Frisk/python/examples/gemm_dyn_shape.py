"""动态 M/N/K GEMM：FP16 输入/输出，FP32 累加，连续行主序布局。

在仓库根目录运行：
  PYTHONPATH=Frisk/python python3 Frisk/python/examples/gemm_dyn_shape.py \
      --m 4096 --n 4096 --k 4096
  PYTHONPATH=Frisk/python python3 Frisk/python/examples/gemm_dyn_shape.py --stage llvm

默认以同目录 attention.noncausal.pipeline.json 为基础，覆盖当前后端不支持
通用 GEMM 的 DMA、attention tile/swizzle 和 workgroup 重排选项，原文件不变。
--pipeline 可指定其他基础配置；实际配置保存到 effective.pipeline.json。
M/N/K 是运行期参数，
不参与编译特化；静态 tile 为 128x128x32，三个维度的尾块均使用 mask。
支持 graph_ir/block_ir/llvm/hsaco/launch 阶段；缺少工具链或 HIP 时记录
跳过原因。GPU 上与 torch.mm 对比，保存原始计时、正确性及 TFLOPS。
"""

import frisk.language as fr
from frisk import kernel_global
from frisk.language import _BlockIdx


M, N, K = fr.dim("m"), fr.dim("n"), fr.dim("k")
BM, BN, BK = 128, 128, 32
AType = fr.global_mem((M, K), fr.f16, strides=(K, 1))
BType = fr.global_mem((K, N), fr.f16, strides=(N, 1))
CType = fr.global_mem((M, N), fr.f16, strides=(N, 1))


@kernel_global(
    grid=(fr.cdiv(M, BM), fr.cdiv(N, BN), 1),
    block=(256, 1, 1),
    block_warps=(4, 1),
)
def Gemm(A: AType, B: BType, C: CType, m: fr.index, n: fr.index, k: fr.index):
    m0 = _BlockIdx().x * BM
    n0 = _BlockIdx().y * BN
    zero_half = fr.constant(0.0, fr.f16)
    acc_init = fr.zeros((BM, BN), fr.f32)
    with fr.affine_for(0, k, step=BK, iter_args=(acc_init,)) as loop:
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


def _gemm_pipeline(base):
    """Adapt the attention preset without changing its file or the backend."""
    from frisk import PipelineConfig

    config = PipelineConfig.load(base).to_dict()
    config["options"].update({
        # asm128's dynamic descriptors currently require the attention ABI.
        "dma-export": "split32",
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


def run(*, m=4096, n=4096, k=4096, stage="launch", output_dir=None,
        device=0, warmup=10, repeat=50, seed=0, timeout=600, opt_level=3,
        llvm_dir=None, rocm_bc=None, gpu_arch=None, pipeline=None,
        atol=1e-2, rtol=1e-2):
    """Compile once, then check and benchmark C = A @ B on the selected GPU."""
    import hashlib
    import json
    import math
    from pathlib import Path
    from statistics import median

    from frisk import build_launcher, compile_kernel
    from frisk.runtime import benchmark_attention, hip_available, require_hip

    if any(type(x) is not int or not 0 < x < 2**63 for x in (m, n, k)):
        raise ValueError("m, n and k must be positive signed i64 dimensions")
    if any(x * y >= 2**63 for x, y in ((m, n), (m, k), (k, n))):
        raise ValueError("matrix element counts must fit signed i64 indexing")
    if stage not in ("graph_ir", "block_ir", "llvm", "hsaco", "launch"):
        raise ValueError("stage must be graph_ir, block_ir, llvm, hsaco or launch")
    if (type(device) is not int or device < 0 or type(warmup) is not int or warmup < 0
            or type(repeat) is not int or repeat <= 0):
        raise ValueError("device/warmup must be nonnegative; repeat must be positive")
    if any(not math.isfinite(x) or x < 0 for x in (atol, rtol)):
        raise ValueError("atol and rtol must be finite and nonnegative")
    pipeline = pipeline if pipeline is not None else Path(__file__).with_name(
        "attention.noncausal.pipeline.json")
    config_pipeline = _gemm_pipeline(pipeline)
    print(f"Compiling Gemm through {stage}; M={m}, N={n}, K={k} ...", flush=True)
    print("Applying GEMM compatibility overrides to the base pipeline", flush=True)
    compiled = compile_kernel(
        Gemm, stage="hsaco" if stage == "launch" else stage,
        output_dir=output_dir, timeout=timeout, opt_level=opt_level, pipeline=config_pipeline,
        llvm_dir=llvm_dir, rocm_bc=rocm_bc, gpu_arch=gpu_arch)
    pipeline_file = compiled.directory / "effective.pipeline.json"
    pipeline_file.write_text(json.dumps(config_pipeline.to_dict(), indent=2) + "\n")
    config = compiled.launch_config(m=m, n=n, k=k)
    report = {
        "kernel": compiled.metadata.name, "stage": stage,
        "directory": str(compiled.directory), "completed_stage": compiled.completed_stage,
        "skip_reasons": list(compiled.skip_reasons),
        "metadata": str(compiled.directory / "metadata.json"),
        "pipeline": str(pipeline_file),
        "m": m, "n": n, "k": k, "tile": [BM, BN, BK],
        "a_shape": [m, k], "b_shape": [k, n], "c_shape": [m, n],
        "dtype": "float16", "accumulator_dtype": "float32", "layout": "row-major",
        "grid": config["gridDims"], "block": config["blockDims"],
        "flops": 2 * m * n * k,
        "abi": [{"name": arg.name, "type": arg.abi} for arg in compiled.metadata.arguments],
        "artifacts": {name: str(path) for name in ("graph_ir", "block_ir", "llvm_ir", "hsaco")
                      if (path := getattr(compiled, name)) is not None},
    }
    torch = None
    if stage == "launch":
        if compiled.hsaco is None:
            report["skip_reasons"].append("launch skipped: no binary was generated")
        else:
            available, reason = hip_available()
            if available:
                torch = require_hip()
                if device >= torch.cuda.device_count():
                    raise ValueError(f"GPU device {device} is unavailable")
            else:
                report["skip_reasons"].append(f"launch skipped: {reason}")
    (compiled.directory / "launch.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Artifacts: {compiled.directory}", flush=True)
    for reason in report["skip_reasons"]:
        print(reason, flush=True)
    if torch is None:
        return report

    launcher = build_launcher(compiled.metadata)
    with torch.cuda.device(device), torch.inference_mode():
        generator = torch.Generator(device=f"cuda:{device}").manual_seed(seed)
        a = torch.randn((m, k), device="cuda", dtype=torch.float16, generator=generator)
        b = torch.randn((k, n), device="cuda", dtype=torch.float16, generator=generator)
        out = torch.full((m, n), float("nan"), device="cuda", dtype=torch.float16)
        baseline = torch.empty_like(out)
        print(f"GPU: {torch.cuda.get_device_name(device)}; "
              f"grid={report['grid']}, block={report['block']}", flush=True)
        with launcher.launch_binary(compiled.hsaco, A=a, B=b, C=out, m=m, n=n, k=k) as launch:
            # This helper is generic: paired GPU events on the current stream.
            # Both implementations reuse an output buffer; allocation is not timed.
            _, baseline_ms, kernel_ms = benchmark_attention(
                lambda: torch.mm(a, b, out=baseline), launch, warmup=warmup, repeat=repeat)
        actual, reference = out.float(), baseline.float()
        difference = (actual - reference).abs()
        finite = torch.isfinite(actual) & torch.isfinite(reference)
        mismatch = ~finite | ~torch.isclose(actual, reference, atol=atol, rtol=rtol)
        mismatch_count = mismatch.sum().item()
        passed = mismatch_count == 0
        kernel_median, baseline_median = median(kernel_ms), median(baseline_ms)
        report.update(
            completed_stage="launch", passed=passed,
            max_abs_error=difference.max().item(), mean_abs_error=difference.mean().item(),
            mismatch_count=mismatch_count, atol=atol, rtol=rtol,
            seed=seed, warmup=warmup, repeat=repeat,
            device=torch.cuda.get_device_name(device), pytorch=str(torch.__version__),
            hip=torch.version.hip, hsaco_sha256=hashlib.sha256(compiled.hsaco.read_bytes()).hexdigest(),
            kernel_samples_ms=kernel_ms, torch_samples_ms=baseline_ms,
            kernel_median_ms=kernel_median, torch_median_ms=baseline_median,
            kernel_tflops=report["flops"] / (kernel_median * 1e9) if kernel_median > 0 else None,
            torch_tflops=report["flops"] / (baseline_median * 1e9) if baseline_median > 0 else None,
            speedup=baseline_median / kernel_median if kernel_median > 0 else None)
    for key in ("max_abs_error", "mean_abs_error"):
        if not math.isfinite(report[key]):
            report[key] = None
    result_file = compiled.directory / "result.json"
    result_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"GEMM median: {kernel_median:.6f} ms; torch.mm: {baseline_median:.6f} ms")
    print(f"GEMM TFLOPS: {report['kernel_tflops']}; "
          f"torch.mm TFLOPS: {report['torch_tflops']}; speedup: {report['speedup']}")
    print(f"Correctness: {'PASS' if passed else 'FAIL'}; "
          f"max_abs_error={report['max_abs_error']}; mismatches={mismatch_count}; "
          f"report: {result_file}")
    if not passed:
        raise RuntimeError(f"GEMM result differs from torch.mm; see {result_file}")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compile and benchmark dynamic-shape Frisk GEMM")
    parser.add_argument("--m", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--stage", choices=("graph_ir", "block_ir", "llvm", "hsaco", "launch"),
                        default="launch")
    parser.add_argument("--output-dir", help="Parent of isolated per-build artifact directories")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-2)
    parser.add_argument("--rtol", type=float, default=1e-2)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--opt-level", type=int, choices=range(4), default=3)
    parser.add_argument("--llvm-dir", help="DTK/ROCm LLVM bin directory; otherwise inherits LLVM_DIR")
    parser.add_argument("--rocm-bc", help="Device bitcode directory; otherwise inherits ROCM_BC")
    parser.add_argument("--gpu-arch", help="LLVM GPU target, e.g. gfx936; inherits GPU_ARCH")
    parser.add_argument("--pipeline", help="Base pipeline JSON (GEMM compatibility overrides are applied); "
                        "defaults to attention.noncausal.pipeline.json")
    run(**vars(parser.parse_args()))
