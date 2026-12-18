"""动态因果 attention：用户在 run 中选择模式、准备输入并校验。

CPU 编译：PYTHONPATH=Weft/python python3 本文件 --stage compile
完整执行：--stage compile-run --batch 4；仅执行：--stage run --hsacopath kernel.hsaco
调用形式：mha_causal_dynshape[dict(stage=stage)](q, k, v, o, qlen, kvlen, batch)
compile 返回 LLVM IR 路径；执行模式返回 O；metadata 均自动从 DSL 解析生成。
GPU baseline 使用 FA_SO_PATH 指定的 flash_attn_2_cuda.fwd。
causal 使用右下对齐：kj <= qi + kvLen - qLen；全遮蔽行输出零。
全局缓冲区使用连续 BHSD 物理布局，尾块用 mask 处理。
"""

from pathlib import Path

import weft.language as wl
from weft import kernel_global
from weft.language import _BlockIdx, _ThreadIdx


H, D = 32, 128
BM, BN = 128, 128
B, SQ, SK = wl.dim("batch"), wl.dim("qLen"), wl.dim("kvLen")  # 运行期维度，不是 constexpr

QType = wl.global_mem(
    (B, H, SQ, D), wl.f16, strides=(H * SQ * D, SQ * D, D, 1), role="q",alignment=16
)
KType = wl.global_mem(
    (B, H, D, SK), wl.f16, strides=(H * SK * D, SK * D, 1, D), role="k",alignment=16
)
VType = wl.global_mem(
    (B, H, SK, D), wl.f16, strides=(H * SK * D, SK * D, D, 1), role="v",alignment=16
)
OType = wl.global_mem(
    (B, H, SQ, D), wl.f16, strides=(H * SQ * D, SQ * D, D, 1)
)

@kernel_global(
    grid=(wl.cdiv(SQ, BM), H, B),
    block=(256, 1, 1),
    query_tile=BM,
    finite_scores=True,
    attention_tiles=(32, 32),
    block_warps=(4, 1),
    pipeline=Path(__file__).with_name("attention.causal.pipeline.json"),
    outputs=("O",),
    shm_max_budget=16384,  # bytes：pipeline 化后的 shared buffer 总预算。
)
def mha_causal_dynshape(Q: QType, K: KType, V: VType, O: OType,
            qLen: wl.index, kvLen: wl.index, batch: wl.index):
    # 属性访问按需生成 gpu.block_id / gpu.thread_id，均为 index 类型。
    # 若需要全部六个索引：bx, by, bz = _BlockIdx(); tx, ty, tz = _ThreadIdx()
    bz = _BlockIdx().z
    by = _BlockIdx().y
    bx = _BlockIdx().x
    scale = wl.cast(wl.constant(0.127531052, wl.f32), wl.f16)
    neg_inf = wl.constant(float("-inf"), wl.f32)
    zero = wl.constant(0.0, wl.f32)
    zero_half = wl.constant(0.0, wl.f16)
    q0 = bx * BM
    causal_offset = kvLen - qLen

    q_mask = wl.mem_mask(starts=(q0, 0), limits=(qLen, D), shape=(BM, D))
    acc = wl.zeros((BM, D), wl.f32)
    l = wl.zeros((BM, 1), wl.f32)
    # 右下对齐可能产生全遮蔽行；有限初值避免 -inf - (-inf)。
    max_init = wl.constant(-3.4028234663852886e38, wl.f32)
    m = wl.full((BM, 1), max_init, wl.f32)

    # 用户只携带 tile 状态；转换为 vector 和状态写回由 lowering 处理。
    q = wl.load(
        Q, starts=(bz, by, bx * BM, 0), shape=(BM, D),
        mask=q_mask, other=zero_half,
    )
    # 右下对齐后的块末端；上界 <= 0 的块不读 KV，直接写零。
    for kv0 in wl.PipelinedFor(0, wl.minimum(q0 + BM + causal_offset, kvLen), step=BN):
        k_mask = wl.mem_mask(starts=(0, kv0), limits=(D, kvLen), shape=(D, BN))
        v_mask = wl.mem_mask(starts=(kv0, 0), limits=(kvLen, D), shape=(BN, D))
        k = wl.load(
            K, starts=(bz, by, 0, kv0), shape=(D, BN),
            mask=k_mask, other=zero_half,
        )

        q_scaled = wl.mul(q, scale)
        # 注解可省略；这里只表达逻辑 shape/dtype，不指定 shared/register。
        scores: wl.tile[(BM, BN), wl.f32] = wl.gemm(
            q_scaled, k, wl.zeros((BM, BN), wl.f32), transA=False, transB=False
        )

        # qi/kj 是全局逻辑坐标；if_value -> scf.if + scf.yield。
        # 使用有符号比较：qi + causal_offset 可能为负（全遮蔽行）。
        bias = wl.mask(
            starts=(q0, kv0), sizes=(BM, BN), dtype=wl.f32,
            body=lambda qi, kj: wl.if_value(
                (kj > qi + causal_offset) | wl.uge(kj, kvLen), neg_inf, zero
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
        ) # partial_load_hint=(BN, D/4)
        pv = wl.gemm(
            p_half, v, wl.zeros((BM, D), wl.f32), transA=False, transB=False
        )
        acc = wl.add(acc_scaled, pv)

    # 空行/零次循环的 acc 和 l 都为零；非空行至少有一个 exp2(0)=1。
    denominator = wl.max(l, wl.constant(1.0, wl.f32))
    result = wl.div(acc, denominator)
    wl.store(
        O, wl.cast(result, wl.f16),
        starts=(bz, by, bx * BM, 0), mask=q_mask,
    )

def run(argv=None):
    """用户控制输入、模式、baseline 和校验；装饰器负责编译和启动。"""
    import argparse

    parser = argparse.ArgumentParser(description="Dynamic causal Weft attention")
    parser.add_argument("--stage", choices=("compile", "compile-run", "run"), default="compile-run")
    parser.add_argument("--hsacopath", "--hsaco", dest="hsacopath")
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
    parser.add_argument("--codegen", help="HSACO script; overrides WEFT_CODEGEN_PATH")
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
    if stage == "run" and args.hsacopath is None:
        parser.error("--stage run requires --hsacopath")
    if stage != "run" and args.hsacopath is not None:
        parser.error("--hsacopath requires --stage run")

    q = k = v = o = None  # compile 只依赖 DSL 声明，不需要 torch 或 GPU。
    if stage in ("compile-run", "run"):
        import torch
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
    invoke = mha_causal_dynshape[dict(
        stage=stage, hsacopath=args.hsacopath,
        compiler=args.compiler, codegen=args.codegen,
        output_dir=args.output_dir, pipeline=args.pipeline, timeout=args.timeout,
        opt_level=args.opt_level, llvm_dir=args.llvm_dir, rocm_bc=args.rocm_bc,
        gpu_arch=args.gpu_arch,
    )]
    result = invoke(q, k, v, o, qlen, kvlen, batch)
    # llvm_path = mha_causal_dynshape[dict(stage="compile")]()
    # o = mha_causal_dynshape[dict(stage="run", hsacopath="kernel.hsaco")](q, k, v, o, qlen, kvlen, batch)
    params = (f"op=MHA, B={batch}, H={H}, S_q={qlen}, S_kv={kvlen}, D={D}, "
              f"dtype=fp16, causal=True, BM={BM}, BN={BN}")
    if stage == "compile":
        print(params)
        print(f"LLVM IR 路径 = {result}")
        return result
    o = result

    # baseline、正确性策略和计时由用户定义，不封装进 kernel_global。
    import os
    import sys
    from weft._attention_runner import timing_summary

    extension_path = Path(os.environ["FA_SO_PATH"])
    sys.path.insert(0, str(extension_path.parent))
    import flash_attn_2_cuda
    if not extension_path.samefile(flash_attn_2_cuda.__file__):
        raise ValueError(f"FlashAttention extension mismatch: {flash_attn_2_cuda.__file__}")

    def baseline():
        return flash_attn_2_cuda.fwd(
            q, k, v, None, None, 0.0, D ** -0.5, True, -1, -1,
            0.0, False, None, True, None, 0.0)[0]

    print("baseline=FlashAttention, causal_alignment=bottom-right")

    with torch.cuda.device(args.device), torch.inference_mode():
        # 先校验首次执行，防止重复执行掩盖未写入的输出。
        first_passed = torch.allclose(o, baseline(), atol=1e-2, rtol=1e-2)
        # 复用已编译的模块，计时区间只包含 kernel 执行。
        oref, baseline_ms, ours_ms = invoke.benchmark(
            baseline, warmup=args.warmup, repeat=args.repeat)
        passed = first_passed and torch.allclose(o, oref, atol=1e-2, rtol=1e-2)
        print("==== Pass =====" if passed else "==== Fail =====")
        # 转为 FP32 后计算最大绝对误差，避免 FP16 减法损失精度。
        maxerror = (o.float() - oref.float()).abs().max().item()
        print(f"maxerror={maxerror:.8g} (max absolute error)")
        ours_stats, baseline_stats = timing_summary(ours_ms), timing_summary(baseline_ms)
        for name, stats in (("ours", ours_stats), ("baseline", baseline_stats)):
            print(f"{name} (ms): min={stats['min']:.6f}, median={stats['median']:.6f}, "
                  f"p90={stats['p90']:.6f}, max={stats['max']:.6f}")
        ours, reference = ours_stats["median"], baseline_stats["median"]
        acc = reference / ours if ours > 0 else None
        print(f"ours_ms={ours:.6f}, baseline_ms={reference:.6f}, acc={acc}, {params}")
        if not passed:
            raise RuntimeError("Attention result differs from FlashAttention")
    return result


if __name__ == "__main__":
    run()
