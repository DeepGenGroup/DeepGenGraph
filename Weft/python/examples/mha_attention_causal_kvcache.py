"""带预分配 KV cache 的动态因果 MHA（连续 BHSD 布局）。

CPU 编译：PYTHONPATH=Weft/python python3 本文件 --stage compile
增量解码：--kv-len 2048 --q-len 1 --decode-steps 4
空缓存 prefill / 分块 prefill：--kv-len 0 --q-len 129 --decode-steps 2
--kv-len 是初始历史长度；每一步追加 q-len 个新 K/V，并复用同一份缓存。
--cache-capacity 是分配容量，默认恰好容纳全部步骤；batch 内共享有效长度。
缓存追加使用 PyTorch copy_，随后启动 Weft attention，二者在同一 GPU stream。
调用形式：Attn_kvcache[dict(stage="run", hsacopath=...)](
    q, k_cache, v_cache, o, qlen, kvlen, capacity, batch)
其中 kvlen 是追加后的有效长度，capacity 决定物理 stride；只读取有效前缀。
causal 使用右下对齐：kj <= qi + kvLen - qLen。
GPU baseline 使用 FA_SO_PATH 指定的 flash_attn_2_cuda.fwd，对有效前缀校验。
计时仅包含 attention，不含缓存追加和 baseline 前缀整理。
新 ABI 含 cacheCapacity/batch；--stage run 必须使用本示例生成的 HSACO。
"""

from pathlib import Path

import weft.language as wl
from weft import PipelineConfig, compile_kernel, kernel_global, load_kernel
from weft.language import _BlockIdx


H, D = 32, 128
# 四个 wave 各算一个 16 行 MMAC 分片，保留 256 线程并行搬运 K/V。
BM, BN = 64, 128
SQ, SC = wl.dim("qLen"), wl.dim("cacheCapacity")
B = wl.dim("batch")

QType = wl.global_mem(
    (B, H, SQ, D), wl.f16, strides=(H * SQ * D, SQ * D, D, 1), role="q"
)
KType = wl.global_mem(
    (B, H, D, SC), wl.f16, strides=(H * SC * D, SC * D, 1, D), role="k"
)
VType = wl.global_mem(
    (B, H, SC, D), wl.f16, strides=(H * SC * D, SC * D, D, 1), role="v"
)
OType = wl.global_mem(
    (B, H, SQ, D), wl.f16, strides=(H * SQ * D, SQ * D, D, 1)
)

# 原 pipeline 的 useKPack 和动态 workgroup reorder 依赖旧 attention ABI。
# 保留显式 QK/VO tile 配置，使用适用于 cacheCapacity/batch 的通用路径。
CACHE_PIPELINE = PipelineConfig.load(Path(__file__).with_name("attention.causal.pipeline.json"))
CACHE_PIPELINE.options.update({"dma-pack": "legacy", "workgroup-group-size": 0})


@kernel_global(
    grid=(wl.cdiv(SQ, BM), H, B),
    block=(256, 1, 1),
    query_tile=BM,
    attention_tiles=(32, 32),
    block_warps=(4, 1),
    pipeline=CACHE_PIPELINE,
    outputs=("O",),
    shm_max_budget=16384,  # bytes：pipeline 化后的 shared buffer 总预算。
)
def Attn_kvcache(Q: QType, K: KType, V: VType, O: OType,
                 qLen: wl.index, kvLen: wl.index, cacheCapacity: wl.index, batch: wl.index):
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
    # 显式给出逻辑和物理上界，便于证明完整 KV 块的读取都在分配范围内。
    # 由自动调度在切分尾块、外提 Q 后安排预取。
    for kv0 in wl.PipelinedFor(0, wl.minimum(q0 + BM + causal_offset, kvLen, cacheCapacity), step=BN):
        k_mask = wl.mem_mask(starts=(0, kv0), limits=(D, kvLen), shape=(D, BN))
        v_mask = wl.mem_mask(starts=(kv0, 0), limits=(kvLen, D), shape=(BN, D))

        q = wl.load(
            Q, starts=(bz, by, bx * BM, 0), shape=(BM, D),
            mask=q_mask, other=zero_half,
        )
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
        )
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


def append_kv_cache(k_cache, v_cache, k_new, v_new, cache_len):
    """原地追加 BHSD K/V，返回新的有效长度；调用方保留长度供下一步复用。"""
    if (k_cache.ndim != 4 or k_cache.shape != v_cache.shape or
            k_new.ndim != 4 or k_new.shape != v_new.shape or
            k_new.shape[:2] != k_cache.shape[:2] or
            k_new.shape[3] != k_cache.shape[3]):
        raise ValueError("cache and new K/V must have matching BHSD shapes")
    if any(t.dtype != k_cache.dtype or t.device != k_cache.device
           for t in (v_cache, k_new, v_new)):
        raise ValueError("cache and new K/V must have the same dtype and device")
    end = cache_len + k_new.shape[2]
    if cache_len < 0 or end > k_cache.shape[2]:
        raise ValueError("KV cache capacity exceeded or cache_len is negative")
    k_cache[:, :, cache_len:end, :].copy_(k_new)
    v_cache[:, :, cache_len:end, :].copy_(v_new)
    return end


def run(argv=None):
    """编译一次，逐步追加 KV cache，并校验每一步的 attention 输出。"""
    import argparse

    parser = argparse.ArgumentParser(description="Dynamic causal Weft attention with KV cache")
    parser.add_argument("--stage", choices=("compile", "compile-run", "run"), default="compile-run")
    parser.add_argument("--hsacopath", "--hsaco", dest="hsacopath")
    parser.add_argument("--q-len", type=int, default=1, help="new tokens per step")
    parser.add_argument("--kv-len", type=int, default=2048, help="initial cached history length (0 for prefill)")
    parser.add_argument("--cache-capacity", type=int, help="allocated KV slots per batch/head")
    parser.add_argument("--decode-steps", type=int, default=4)
    parser.add_argument("--batch", type=int, default=1)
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
    qlen, cache_len = args.q_len, args.kv_len
    if any(not 0 < n < 2**63 for n in (qlen, args.batch, args.decode_steps)):
        raise ValueError("q_len, batch and decode_steps must be positive signed i64 values")
    if not 0 <= cache_len < 2**63:
        raise ValueError("kv_len must be a nonnegative signed i64 length")
    required_capacity = cache_len + qlen * args.decode_steps
    capacity = required_capacity if args.cache_capacity is None else args.cache_capacity
    if not required_capacity <= capacity < 2**63:
        raise ValueError("cache_capacity must fit all steps and be a positive signed i64 length")
    if args.device < 0 or args.warmup < 0 or args.repeat <= 0:
        raise ValueError("device/warmup must be nonnegative; repeat must be positive")
    if args.stage == "run" and args.hsacopath is None:
        parser.error("--stage run requires --hsacopath")
    if args.stage != "run" and args.hsacopath is not None:
        parser.error("--hsacopath requires --stage run")

    build_options = dict(
        compiler=args.compiler, codegen=args.codegen,
        output_dir=args.output_dir, pipeline=args.pipeline, timeout=args.timeout,
        opt_level=args.opt_level, llvm_dir=args.llvm_dir, rocm_bc=args.rocm_bc,
        gpu_arch=args.gpu_arch,
    )
    params = (f"op=MHA-KVCache, B={args.batch}, H={H}, S_q={qlen}, D={D}, dtype=fp16, "
              f"causal=True, BM={BM}, BN={BN}, cache_capacity={capacity}")
    if args.stage == "compile":
        # 编译只依赖 DSL，无需导入 torch 或加载 FlashAttention。
        result = Attn_kvcache[dict(stage="compile", **build_options)]()
        print(f"{params}, initial_kv_len={cache_len}, decode_steps={args.decode_steps}")
        print(f"LLVM IR 路径={result}")
        return result

    import os
    import sys
    import torch
    from weft._attention_runner import timing_summary
    from weft.runtime import benchmark_attention

    if args.device >= torch.cuda.device_count():
        raise ValueError(f"GPU device {args.device} is unavailable")
    extension_path = Path(os.environ["FA_SO_PATH"])
    sys.path.insert(0, str(extension_path.parent))
    import flash_attn_2_cuda
    if not extension_path.samefile(flash_attn_2_cuda.__file__):
        raise ValueError(f"FlashAttention extension mismatch: {flash_attn_2_cuda.__file__}")

    if args.stage == "run":
        compiled = load_kernel(args.hsacopath, metadata=Attn_kvcache.metadata)
    else:
        compiled = compile_kernel(Attn_kvcache, stage="hsaco", **build_options)

    print("baseline=FlashAttention, causal_alignment=bottom-right, timing=attention-only")
    with torch.cuda.device(args.device), torch.inference_mode():
        torch.manual_seed(args.seed)
        # 只分配一次；NaN 尾部可帮助暴露错误读取尚未写入的 cache 槽位。
        k_cache = torch.full((args.batch, H, capacity, D), float("nan"),
                             device="cuda", dtype=torch.float16)
        v_cache = torch.full_like(k_cache, float("nan"))
        # 用随机历史 K/V 模拟已完成 prefill 的缓存；--kv-len 0 从空缓存开始。
        if cache_len:
            k_history = torch.rand((args.batch, H, cache_len, D), device="cuda", dtype=torch.float16)
            v_history = torch.rand_like(k_history)
            append_kv_cache(k_cache, v_cache, k_history, v_history, 0)
            del k_history, v_history

        for step in range(args.decode_steps):
            q = torch.rand((args.batch, H, qlen, D), device="cuda", dtype=torch.float16)
            k_new, v_new = torch.rand_like(q), torch.rand_like(q)
            o = torch.full_like(q, float("nan"))
            cache_len = append_kv_cache(k_cache, v_cache, k_new, v_new, cache_len)
            # baseline 使用紧凑的有效前缀，避免将容量当成有效序列长度。
            # 拷贝位于计时区间外，Weft 则直接读取预分配的完整缓存。
            k_ref = k_cache[:, :, :cache_len, :].contiguous()
            v_ref = v_cache[:, :, :cache_len, :].contiguous()

            def baseline():
                return flash_attn_2_cuda.fwd(
                    q, k_ref, v_ref, None, None, 0.0, D ** -0.5, True, -1, -1,
                    0.0, False, None, True, None, 0.0)[0]

            # 同一步的重复计时只重跑 attention，不再次追加或推进 cache_len。
            with compiled.launch(q, k_cache, v_cache, o, qlen, cache_len, capacity, args.batch) as launch:
                launch()
                first_passed = torch.allclose(o, baseline(), atol=1e-2, rtol=1e-2)
                oref, baseline_ms, ours_ms = benchmark_attention(
                    baseline, launch, warmup=args.warmup, repeat=args.repeat)
            passed = first_passed and torch.allclose(o, oref, atol=1e-2, rtol=1e-2)
            print(f"step={step + 1}, q_len={qlen}, kv_len={cache_len}, cache_capacity={capacity}")
            print("==== Pass =====" if passed else "==== Fail =====")
            maxerror = (o.float() - oref.float()).abs().max().item()
            print(f"maxerror={maxerror:.8g} (max absolute error)")
            ours_stats, baseline_stats = timing_summary(ours_ms), timing_summary(baseline_ms)
            for name, stats in (("ours", ours_stats), ("baseline", baseline_stats)):
                print(f"{name} (ms): min={stats['min']:.6f}, median={stats['median']:.6f}, "
                      f"p90={stats['p90']:.6f}, max={stats['max']:.6f}")
            ours, reference = ours_stats["median"], baseline_stats["median"]
            acc = reference / ours if ours > 0 else None
            print(f"ours_ms={ours:.6f}, baseline_ms={reference:.6f}, acc={acc}, "
                  f"step={step + 1}, S_kv={cache_len}, {params}")
            if not passed:
                raise RuntimeError(f"Attention result differs from FlashAttention at step {step + 1}")
    return o


if __name__ == "__main__":
    run()
