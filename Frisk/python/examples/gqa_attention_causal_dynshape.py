"""动态因果 GQA prefill：DSL 计算、分阶段编译与运行校验。

编译阶段由 frisk 提供：parse_and_get_ast -> ast_to_graphir ->
graphir_to_llvmir -> llvmir_to_binary。metadata.json 保存参数 ABI、动态
shape/stride 和 grid/block，build_launcher 可据此启动已有二进制。

产物含独立 run_attention.py 与 GenHsaco.sh，可随 kernel.ll 复制到测试机。
CPU 开发机：PYTHONPATH=Frisk/python python3 本文件 --stage llvm
后端参数：--pipeline attention.causal.pipeline.json；调优空间：--tune-space space.json。
默认启用 causal 优化配置；attention.prefill.pipeline.json 可用于保守配置对照。
缺少工具链时保留 LLVM，缺少 HIP/GPU 时跳过启动并记录原因。
全局缓冲区使用连续 BHSD 物理布局；tile 是静态形状的不可变块值，
尾块用 mask 处理。共享存储、vector 循环状态及 softmax 展开由 lowering 决定。

对应 Frisk/generate_prefill_variants.py 的 gqa 变体。
qLen/kvLen 通过 fr.dim 绑定动态 shape、stride 和 grid，同一份 IR 支持不同长度。
例如：--stage llvm --q-len 4100 --kv-len 4097。

Kernel.signature 驱动参数 ABI：Q/O 与 K/V 分别按 32/8 个 head 重建
动态缓冲区描述符，支持生成 LLVM IR。默认执行 launch；无 GPU 时可使用
--stage llvm 只编译，metadata.json 可直接用于构造 launcher。
"""

import frisk.language as fr
from frisk import kernel_global
from frisk.language import _BlockIdx


B, H, KV_HEADS, D = 1, 32, 8, 128
HEADS_PER_GROUP = H // KV_HEADS
# 动态长度共用 BM=128；生成器对静态 S=1024 的 BM=64 特化不在此切换。
BM, BN = 128, 128
SQ, SK = fr.dim("qLen"), fr.dim("kvLen")  # 运行期维度，不是 constexpr

QType = fr.global_mem(
    (B, H, SQ, D), fr.f16, strides=(H * SQ * D, SQ * D, D, 1), role="q"
)
KType = fr.global_mem(
    (B, KV_HEADS, D, SK), fr.f16, strides=(KV_HEADS * SK * D, SK * D, 1, D), role="k"
)
VType = fr.global_mem(
    (B, KV_HEADS, SK, D), fr.f16, strides=(KV_HEADS * SK * D, SK * D, D, 1), role="v"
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
    bz = _BlockIdx().z
    by = _BlockIdx().y
    bx = _BlockIdx().x
    # 每四个连续 Q head 共享一个物理 KV head。
    kv_head = by // HEADS_PER_GROUP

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
            K, starts=(bz, kv_head, 0, kv0), shape=(D, BN),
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
            V, starts=(bz, kv_head, kv0, 0), shape=(BN, D),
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

def run(*, q_len=4100, kv_len=None, stage="launch", output_dir=None,
        device=0, warmup=10, repeat=50, seed=0, timeout=600, opt_level=3,
        llvm_dir=None, rocm_bc=None, gpu_arch=None, pipeline=None, tune_space=None):
    """Compile to the requested stage and optionally validate/benchmark attention.

    A tuning space executes every pipeline candidate with identical inputs;
    only numerically passing GPU runs participate in best-candidate selection.
    """
    if tune_space is not None:
        return _tune(dict(locals()))
    import hashlib
    import json
    from pathlib import Path
    from statistics import median

    from frisk import build_launcher, compile_kernel
    from frisk.runtime import benchmark_attention, hip_available, require_hip

    kv_len = q_len if kv_len is None else kv_len
    if any(type(x) is not int or not 0 < x < 2**63 for x in (q_len, kv_len)):
        raise ValueError("q_len and kv_len must be positive signed i64 lengths")
    if stage not in ("graph_ir", "block_ir", "llvm", "hsaco", "launch"):
        raise ValueError("stage must be graph_ir, block_ir, llvm, hsaco or launch")
    if (type(device) is not int or device < 0 or type(warmup) is not int or warmup < 0 or
            type(repeat) is not int or repeat <= 0):
        raise ValueError("device/warmup must be nonnegative; repeat must be positive")
    pipeline = pipeline if pipeline is not None else Path(__file__).with_name("attention.causal.pipeline.json")
    print(f"Compiling Attn_p2 through {stage} ...", flush=True)
    compiled = compile_kernel(
        Attn_p2, stage="hsaco" if stage == "launch" else stage,
        output_dir=output_dir, timeout=timeout, opt_level=opt_level, pipeline=pipeline,
        llvm_dir=llvm_dir, rocm_bc=rocm_bc, gpu_arch=gpu_arch)
    from frisk.export import export_attention_runner
    runner = export_attention_runner(
        compiled.metadata, compiled.directory / "run_attention.py",
        causal=True, window=None, q_len=q_len, kv_len=kv_len)
    launch_config = compiled.launch_config(qLen=q_len, kvLen=kv_len)
    report = {
        "kernel": compiled.metadata.name, "stage": stage, "directory": str(compiled.directory),
        "completed_stage": compiled.completed_stage, "skip_reasons": list(compiled.skip_reasons),
        "metadata": str(compiled.directory / "metadata.json"), "runner": str(runner),
        "q_len": q_len, "kv_len": kv_len, "shape": [B, H, q_len, D],
        "variant": "gqa", "kv_shape": [B, KV_HEADS, kv_len, D], "grid": launch_config["gridDims"],
        "block": launch_config["blockDims"], "k_layout": "bhsd", "causal": True,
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
    print(f"Standalone HSACO test: {runner}", flush=True)
    for reason in report["skip_reasons"]:
        print(reason, flush=True)
    if torch is None:
        return report

    launcher = build_launcher(compiled.metadata)
    with torch.cuda.device(device), torch.inference_mode():
        torch.manual_seed(seed)
        q = torch.randn((B, H, q_len, D), device="cuda", dtype=torch.float16)
        # K remains physical BHSD: the DSL's KType supplies logical BHDS strides.
        k = torch.randn((B, KV_HEADS, kv_len, D), device="cuda", dtype=torch.float16)
        v = torch.randn_like(k)
        out = torch.full_like(q, float("nan"))
        # 仅参考实现展开 head；实际 kernel 使用原始 8-head K/V 缓冲区。
        # Launcher 根据 metadata 校验动态缓冲区大小和 ABI。
        k_reference = k.repeat_interleave(HEADS_PER_GROUP, dim=1)
        v_reference = v.repeat_interleave(HEADS_PER_GROUP, dim=1)
        print(f"GPU: {torch.cuda.get_device_name(device)}; "
              f"grid={report['grid']}, block={report['block']}", flush=True)
        with launcher.launch_binary(compiled.hsaco, Q=q, K=k, V=v, O=out,
                                    qLen=q_len, kvLen=kv_len) as launch:
            baseline, baseline_ms, kernel_ms = benchmark_attention(
                lambda: torch.nn.functional.scaled_dot_product_attention(
                    q, k_reference, v_reference, dropout_p=0.0, is_causal=True),
                launch, warmup=warmup, repeat=repeat)
        actual, reference = out.float(), baseline.float()
        difference = (actual - reference).abs()
        mismatch = ~torch.isclose(actual, reference, atol=1e-2, rtol=1e-2)
        passed = bool(torch.allclose(actual, reference, atol=1e-2, rtol=1e-2))
        kernel_median, baseline_median = median(kernel_ms), median(baseline_ms)
        report.update(
            completed_stage="launch", passed=passed, max_abs_error=difference.max().item(),
            mean_abs_error=difference.mean().item(), mismatch_count=mismatch.sum().item(),
            atol=1e-2, rtol=1e-2, seed=seed, warmup=warmup, repeat=repeat,
            device=torch.cuda.get_device_name(device), pytorch=str(torch.__version__),
            hip=torch.version.hip, hsaco_sha256=hashlib.sha256(compiled.hsaco.read_bytes()).hexdigest(),
            kernel_samples_ms=kernel_ms, sdpa_samples_ms=baseline_ms,
            kernel_median_ms=kernel_median, sdpa_median_ms=baseline_median,
            speedup=baseline_median / kernel_median if kernel_median > 0 else None)
    # JSON does not have NaN/Infinity; preserve a failing result as null + passed=false.
    import math
    for key in ("max_abs_error", "mean_abs_error"):
        if not math.isfinite(report[key]):
            report[key] = None
    result_file = compiled.directory / "result.json"
    result_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"HSACO median: {kernel_median:.6f} ms; SDPA median: {baseline_median:.6f} ms")
    print(f"Correctness: {'PASS' if passed else 'FAIL'}; "
          f"max_abs_error={report['max_abs_error']}; report: {result_file}")
    if not passed:
        raise RuntimeError(f"Attention result differs from SDPA; see {result_file}")
    return report


def _tune(options):
    """Execute @autotune configs and retain failures as well as valid timings."""
    from copy import copy
    import json
    from pathlib import Path
    import tempfile
    from frisk import autotune
    from frisk.compiler import REPO_ROOT

    space = options.pop("tune_space")
    pipeline = options.pop("pipeline")
    if pipeline is None:
        pipeline = Path(__file__).with_name("attention.causal.pipeline.json")
    kernel = autotune(space)(copy(Attn_p2))
    parent = Path(options.get("output_dir") or REPO_ROOT / "Frisk/build/python-kernels").resolve()
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="autotune-", dir=parent))
    options["output_dir"] = directory
    candidates = []
    for config in kernel.autotune.configs(pipeline):
        candidate = {"pipeline": config.to_dict()}
        try:
            candidate["result"] = run(pipeline=config, **options)
        except (RuntimeError, ValueError) as exc:
            candidate["error"] = str(exc)
        candidates.append(candidate)
    passing = [candidate["result"] for candidate in candidates
               if candidate.get("result", {}).get("passed") is True]
    best = min(passing, key=lambda result: result["kernel_median_ms"]) if passing else None
    report = {"candidates": candidates, "best_directory": best["directory"] if best else None}
    report_path = directory / "autotune.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Autotune report: {report_path}", flush=True)
    if not any("result" in candidate for candidate in candidates):
        raise RuntimeError(f"All autotune candidates failed; see {report_path}")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compile and run dynamic causal Frisk GQA prefill")
    parser.add_argument("--q-len", type=int, default=4100)
    parser.add_argument("--kv-len", type=int)
    parser.add_argument("--stage", choices=("graph_ir", "block_ir", "llvm", "hsaco", "launch"),
                        default="launch")
    parser.add_argument("--output-dir", help="Parent of isolated per-build artifact directories")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--opt-level", type=int, choices=range(4), default=3)
    parser.add_argument("--llvm-dir", help="DTK/ROCm LLVM bin directory; otherwise inherits LLVM_DIR")
    parser.add_argument("--rocm-bc", help="Device bitcode directory; otherwise inherits ROCM_BC")
    parser.add_argument("--gpu-arch", help="LLVM GPU target, e.g. gfx936; inherits GPU_ARCH")
    parser.add_argument("--pipeline", help="Pass pipeline JSON; defaults to attention.causal.pipeline.json")
    parser.add_argument("--tune-space", help="JSON search space; compile/run every candidate")
    run(**vars(parser.parse_args()))
