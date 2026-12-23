"""单 token 因果 MHA Flash-Decoding，连续 BHSD KV cache。

在仓库根目录设置 PYTHONPATH=Weft/python，运行本文件：
  --stage compile
  --stage compile-run --batch 1 --kv-len 4096 --decode-steps 4
  --stage run --hsaco split.hsaco merge.hsaco --kv-len 0 --decode-steps 8

--kv-len 是初始历史长度，batch 内共享。每步原地追加一个 K/V，再计算最新
位置的 Q。两个 Weft kernel 分别沿 KV 分块并行计算、合并分块 softmax。
计时包含两个 kernel，不含缓存追加和 baseline 的 BSHD 视图准备。
baseline 使用 flash_attn_2_cuda.fwd_kvcache（Flash-Decoding，默认 num_splits=0 自动分片）。
"""

import math
from pathlib import Path

import weft.language as wl
from weft import PipelineConfig, compile_kernel, kernel_global, load_kernel
from weft.language import _BlockIdx


H, D = 32, 128
BM, BN = 16, 64  # 一个 wave 的 MMAC tile，只有第 0 行对应当前 token。
SPLIT_D = 4
BD = D // SPLIT_D
SPLIT, BP = 256, 16  # 每块 KV 长度、每轮合并的分块数（256 兼顾短序列并行度与长序列合并开销）
SCALE_LOG2 = math.log2(math.e) / math.sqrt(D)
B, S, C = wl.dim("batch"), wl.dim("kvLen"), wl.dim("cacheCapacity")
P = wl.cdiv(C, SPLIT)  # workspace 按容量分配，两个阶段都只处理 ceil(S/SPLIT) 块。

# Q/K/V/O/Partial 均按 16 字节对齐声明，使完整块与尾块均可走 128-bit 向量化 DMA。
QType = wl.global_mem(
    (B, H, 1, D), wl.f16, strides=(H * D, D, D, 1), role="q", alignment=16
)
KType = wl.global_mem(
    (B, H, D, C), wl.f16, strides=(H * C * D, C * D, 1, D), role="k", alignment=16
)
VType = wl.global_mem(
    (B, H, C, D), wl.f16, strides=(H * C * D, C * D, D, 1), role="v", alignment=16
)
OType = wl.global_mem(
    (B, H, 1, D), wl.f16, strides=(H * D, D, D, 1), alignment=16
)
PartialType = wl.global_mem(
    (B, H, P, D), wl.f16, strides=(H * P * D, P * D, D, 1), alignment=16
)
StatType = wl.global_mem((B, H, 1, P), wl.f32)

# grid.x 表示 KV 分块，关闭按 Q 块重排。这里只需要 KV 尾部掩码。
# 每个分块都要写出完整的行最大值和指数和，供下一阶段重新缩放。
SPLIT_PIPELINE = PipelineConfig.load(Path(__file__).with_name("attention.causal.pipeline.json"))
SPLIT_PIPELINE.options.update({
    "workgroup-group-size": 0,
    "workgroup-reverse": False,
    "workgroup-flatten-batch": False,
    "defer-lane-sum": "off",
})

MERGE_PIPELINE = PipelineConfig(
    {
        "wmma-layout": "3.4",
        "math": "approx",
        "rounding": "rtz",
        "mask-add-bypass": "off",
        "local-reduce": "approx",
        "defer-lane-sum": "off",
    },
    {"WEFT_GM_TO_SHM_MODE": "async"},
)


@kernel_global(
    grid=(wl.cdiv(S, SPLIT), H, B), block=(64, 1, 1), block_warps=(1, 1),
    query_tile=BM, finite_scores=True, attention_tiles=False,
    shm_max_budget=16384, pipeline=SPLIT_PIPELINE,
    outputs=("Partial", "Sum", "Max"),
)
def FlashDecodeSplit(Q: QType, K: KType, V: VType,
                     Partial: PartialType, Sum: StatType, Max: StatType,
                     kvLen: wl.index, cacheCapacity: wl.index, batch: wl.index):
    b, h, part = _BlockIdx().z, _BlockIdx().y, _BlockIdx().x
    start = part * SPLIT
    zero = wl.constant(0.0, wl.f32)
    zero_half = wl.constant(0.0, wl.f16)
    neg_inf = wl.constant(float("-inf"), wl.f32)
    scale = wl.cast(wl.constant(SCALE_LOG2, wl.f32), wl.f16)

    # Q 在 KV 主循环外按 D 分片加载一次并常驻寄存器，避免每轮 k0 重载和同步。
    q_parts = ()
    for d_part in wl.PipelinedFor(SPLIT_D):
        d0 = d_part * BD
        q_mask = wl.mem_mask(starts=(0, d0), limits=(1, D), shape=(BM, BD))
        partial_q = wl.load(
            Q, starts=(b, h, 0, d0), shape=(BM, BD),
            mask=q_mask, other=zero_half,
        )
        q_parts = q_parts + (wl.to_register(wl.mul(partial_q, scale)),)

    acc_init = wl.zeros((BM, BD), wl.f32)
    acc = (acc_init, acc_init, acc_init, acc_init)
    total = wl.zeros((BM, 1), wl.f32)
    peak = wl.full((BM, 1), wl.constant(-3.4028234663852886e38, wl.f32), wl.f32)

    for k0 in wl.PipelinedFor(start, wl.minimum(start + SPLIT, kvLen, cacheCapacity), step=BN):
        scores = wl.zeros((BM, BN), wl.f32)
        for d_part in wl.PipelinedFor(SPLIT_D, num_stages=2):
            d0 = d_part * BD
            k_mask = wl.mem_mask(starts=(d0, k0), limits=(D, kvLen), shape=(BD, BN))
            partial_k = wl.load(
                K, starts=(b, h, d0, k0), shape=(BD, BN),
                mask=k_mask, other=zero_half,
            )
            scores = wl.gemm(q_parts[d_part], partial_k, scores)

        # 右下对齐且 qLen=1，当前 token 可以看到 0..kvLen-1，包括自身。
        bias = wl.mask(
            starts=(0, k0), sizes=(BM, BN), dtype=wl.f32,
            body=lambda qi, kj: wl.if_value(wl.uge(kj, kvLen), neg_inf, zero),
        )
        weights, total_new, peak_new, acc0_scaled = wl.online_softmax(
            wl.add(scores, bias), total, peak, acc[0], axis=1, exp_mode="exp2-v1"
        )
        alpha = wl.exp2(wl.sub(peak, peak_new))
        acc_scaled = (
            acc0_scaled,
            wl.mul(acc[1], alpha),
            wl.mul(acc[2], alpha),
            wl.mul(acc[3], alpha),
        )
        weights_half = wl.cast(weights, wl.f16)

        acc_new = ()
        for d_part in wl.PipelinedFor(SPLIT_D, num_stages=2):
            d0 = d_part * BD
            v_mask = wl.mem_mask(starts=(k0, d0), limits=(kvLen, D), shape=(BN, BD))
            partial_v = wl.load(
                V, starts=(b, h, k0, d0), shape=(BN, BD),
                mask=v_mask, other=zero_half,
            )
            pv = wl.gemm(weights_half, partial_v, wl.zeros((BM, BD), wl.f32))
            acc_new = acc_new + (wl.add(acc_scaled[d_part], pv),)
        acc, total, peak = acc_new, total_new, peak_new

    # 每个启动的块至少有一个有效 token。先归一化，再把局部输出存为 FP16。
    denominator = wl.max(total, wl.constant(1.0, wl.f32))
    outputs = ()
    for d_part in wl.PipelinedFor(SPLIT_D):
        outputs = outputs + (wl.cast(wl.div(acc[d_part], denominator), wl.f16),)
    for d_part in wl.PipelinedFor(SPLIT_D):
        d0 = d_part * BD
        o_mask = wl.mem_mask(starts=(0, d0), limits=(1, D), shape=(BM, BD))
        wl.store(Partial, outputs[d_part], starts=(b, h, part, d0), mask=o_mask)
    stat_mask = wl.mem_mask(starts=(0, 0), limits=(1, 1), shape=(BM, 1))
    wl.store(Sum, total, starts=(b, h, 0, part), mask=stat_mask)
    wl.store(Max, peak, starts=(b, h, 0, part), mask=stat_mask)


@kernel_global(
    grid=(1, H, B), block=(64, 1, 1), block_warps=(1, 1),
    pipeline=MERGE_PIPELINE, outputs=("O",),
)
def FlashDecodeMerge(Partial: PartialType, Sum: StatType, Max: StatType, O: OType,
                     kvLen: wl.index, cacheCapacity: wl.index, batch: wl.index):
    b, h = _BlockIdx().z, _BlockIdx().y
    parts = wl.cdiv(kvLen, SPLIT)
    zero = wl.constant(0.0, wl.f32)
    zero_half = wl.constant(0.0, wl.f16)
    neg_inf = wl.constant(float("-inf"), wl.f32)
    acc = wl.zeros((BM, D), wl.f32)
    total = wl.zeros((BM, 1), wl.f32)
    peak = wl.full((BM, 1), wl.constant(-3.4028234663852886e38, wl.f32), wl.f32)

    for p in wl.PipelinedFor(0, parts, step=BP):
        stat_mask = wl.mem_mask(starts=(0, p), limits=(1, parts), shape=(BM, BP))
        part_mask = wl.mem_mask(starts=(p, 0), limits=(parts, D), shape=(BP, D))
        partial = wl.load(Partial, starts=(b, h, p, 0), shape=(BP, D),
                          mask=part_mask, other=zero_half)
        sums = wl.load(Sum, starts=(b, h, 0, p), shape=(BM, BP), mask=stat_mask, other=zero)
        maxima = wl.load(Max, starts=(b, h, 0, p), shape=(BM, BP), mask=stat_mask, other=neg_inf)

        # 统一到新的最大值 m。第 i 块的权重是 sum_i * 2**(max_i - m)。
        new_max = wl.max(wl.reduce(maxima, axis=1, kind="max"), peak)
        alpha = wl.exp2(wl.sub(peak, new_max))
        weights = wl.mul(sums, wl.exp2(wl.sub(maxima, new_max)))
        weighted = wl.gemm(wl.cast(weights, wl.f16), partial, wl.zeros((BM, D), wl.f32))
        acc = wl.add(wl.mul(acc, alpha), weighted)
        total = wl.add(wl.mul(total, alpha), wl.reduce(weights, axis=1, kind="add"))
        peak = new_max

    result = wl.div(acc, wl.max(total, wl.constant(1.0, wl.f32)))
    out_mask = wl.mem_mask(starts=(0, 0), limits=(1, D), shape=(BM, D))
    wl.store(O, wl.cast(result, wl.f16), starts=(b, h, 0, 0), mask=out_mask)


def run(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Weft causal MHA Flash-Decoding with KV cache")
    parser.add_argument("--stage", choices=("compile", "compile-run", "run"), default="compile-run")
    parser.add_argument("--hsacopath", "--hsaco", nargs=2, metavar=("SPLIT", "MERGE"))
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--kv-len", "--seq-len", type=int, default=4096, help="initial history length")
    parser.add_argument("--decode-steps", type=int, default=4, help="one new token per step")
    parser.add_argument("--cache-capacity", type=int, help="default: kv-len + decode-steps")
    parser.add_argument("--fa-num-splits", type=int, default=0,
                        help="num_splits for flash_attn_2_cuda.fwd_kvcache (0=heuristic auto-split)")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir")
    parser.add_argument("--pipeline", help="pipeline JSON for the split kernel")
    parser.add_argument("--compiler")
    parser.add_argument("--codegen")
    parser.add_argument("--llvm-dir")
    parser.add_argument("--rocm-bc")
    parser.add_argument("--gpu-arch")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--opt-level", type=int, choices=range(4), default=3)
    args = parser.parse_args(argv)

    batch, cache_len = args.batch, args.kv_len
    if batch <= 0 or args.decode_steps <= 0 or cache_len < 0:
        raise ValueError("batch and decode_steps must be positive, kv_len must be nonnegative")
    required = cache_len + args.decode_steps
    capacity = required if args.cache_capacity is None else args.cache_capacity
    if capacity < required or batch * H * capacity * D >= 2**63:
        raise ValueError("cache_capacity must fit all steps and allow signed i64 indexing")
    if args.device < 0 or args.warmup < 0 or args.repeat <= 0 or args.fa_num_splits < 0:
        raise ValueError("device/warmup/fa_num_splits must be nonnegative and repeat must be positive")
    if (args.stage == "run") != (args.hsacopath is not None):
        parser.error("use --hsaco SPLIT MERGE exactly with --stage run")

    def build(stage):
        options = dict(
            stage=stage, compiler=args.compiler, codegen=args.codegen,
            output_dir=args.output_dir, timeout=args.timeout, opt_level=args.opt_level,
            llvm_dir=args.llvm_dir, rocm_bc=args.rocm_bc, gpu_arch=args.gpu_arch,
        )
        split = compile_kernel(FlashDecodeSplit, pipeline=args.pipeline, **options)
        merge = compile_kernel(FlashDecodeMerge, **options)
        return split, merge

    params = (f"op=Flash-Decoding, B={batch}, H={H}, S_q=1, D={D}, dtype=fp16, causal=True, "
              f"BM={BM}, BN={BN}, split_size={SPLIT}, BP={BP}, cache_capacity={capacity}")
    if args.stage == "compile":
        split, merge = build("llvm")
        print(f"{params}, initial_kv_len={cache_len}, decode_steps={args.decode_steps}")
        print(f"split LLVM IR= {split.llvm_ir}\nmerge LLVM IR= {merge.llvm_ir}")
        return split.llvm_ir, merge.llvm_ir

    import os
    import sys
    import torch
    from weft._attention_runner import timing_summary
    from weft.runtime import Launcher, benchmark_attention

    if args.device >= torch.cuda.device_count():
        raise ValueError(f"GPU device {args.device} is unavailable")
    extension_path = Path(os.environ["FA_SO_PATH"])
    sys.path.insert(0, str(extension_path.parent))
    import flash_attn_2_cuda
    if not extension_path.samefile(flash_attn_2_cuda.__file__):
        raise ValueError(f"FlashAttention extension mismatch: {flash_attn_2_cuda.__file__}")

    if args.stage == "run":
        split = load_kernel(args.hsacopath[0], metadata=FlashDecodeSplit.metadata)
        merge = load_kernel(args.hsacopath[1], metadata=FlashDecodeMerge.metadata)
    else:
        split, merge = build("hsaco")
        print(f"split HSACO={split.hsaco}\nmerge HSACO={merge.hsaco}")

    print(f"baseline=FlashDecoding(fwd_kvcache, num_splits={args.fa_num_splits}), "
          f"causal_alignment=bottom-right, timing=split+merge")
    with Launcher.reuse_modules(args.device), torch.inference_mode():
        torch.manual_seed(args.seed)
        # 模拟 prefill 历史，空闲槽位留 NaN，便于发现越界读取。
        # Weft 使用 BHSD KV cache；flash_attn_2_cuda.fwd_kvcache 使用 BSHD KV cache。
        k_cache = torch.full((batch, H, capacity, D), float("nan"), device="cuda", dtype=torch.float16)
        v_cache = torch.full_like(k_cache, float("nan"))
        k_cache[:, :, :cache_len].normal_()
        v_cache[:, :, :cache_len].normal_()
        k_cache_ref = k_cache.transpose(1, 2).contiguous()
        v_cache_ref = v_cache.transpose(1, 2).contiguous()
        max_parts = wl.cdiv(capacity, SPLIT)
        partial = torch.empty((batch, H, max_parts, D), device="cuda", dtype=torch.float16)
        sums = torch.empty((batch, H, 1, max_parts), device="cuda", dtype=torch.float32)
        maxima = torch.empty_like(sums)

        for step in range(args.decode_steps):
            q = torch.randn((batch, H, 1, D), device="cuda", dtype=torch.float16)
            o = torch.full_like(q, float("nan"))
            k_new = torch.randn_like(q)
            v_new = torch.randn_like(q)
            k_cache[:, :, cache_len:cache_len + 1].copy_(k_new)
            v_cache[:, :, cache_len:cache_len + 1].copy_(v_new)
            k_cache_ref[:, cache_len:cache_len + 1].copy_(k_new.transpose(1, 2))
            v_cache_ref[:, cache_len:cache_len + 1].copy_(v_new.transpose(1, 2))
            cache_len += 1

            # 计时外准备 BSHD 输入和 cache_seqlens，baseline 直接调用 fwd_kvcache（Flash-Decoding）。
            q_ref = q.transpose(1, 2).contiguous()
            cache_seqlens = torch.full((batch,), cache_len, dtype=torch.int32, device="cuda")

            def baseline():
                return flash_attn_2_cuda.fwd_kvcache(
                    q_ref, k_cache_ref, v_cache_ref,
                    None, None, cache_seqlens,
                    None, None, None, None, None, None, None,
                    D ** -0.5, True, -1, -1, 0.0, True,
                    args.fa_num_splits, None,
                )[0]

            with split.launch(q, k_cache, v_cache, partial, sums, maxima,
                              cache_len, capacity, batch) as launch_split, \
                 merge.launch(partial, sums, maxima, o,
                              cache_len, capacity, batch) as launch_merge:
                def decode():
                    launch_split()
                    launch_merge()

                decode()
                first_passed = torch.allclose(o, baseline().transpose(1, 2), atol=1e-2, rtol=1e-2)
                ref, baseline_ms, ours_ms = benchmark_attention(
                    baseline, decode, warmup=args.warmup, repeat=args.repeat)

            ref_bhsd = ref.transpose(1, 2)
            passed = first_passed and torch.allclose(o, ref_bhsd, atol=1e-2, rtol=1e-2)
            maxerror = (o.float() - ref_bhsd.float()).abs().max().item()
            ours = timing_summary(ours_ms)["median"]
            reference = timing_summary(baseline_ms)["median"]
            print(f"step={step + 1}, batch={batch}, kv_len={cache_len}, cache_capacity={capacity}, "
                  f"splits={wl.cdiv(cache_len, SPLIT)}, maxerror={maxerror:.8g}")
            print(f"ours_ms={ours:.6f}, baseline_ms={reference:.6f} (median),  speedup={reference / ours}, "
                  f"step={step + 1}, S_kv={cache_len}, {params}")
            print("==== Pass =====" if passed else "==== Fail =====")
            if not passed:
                raise RuntimeError(f"Flash-Decoding differs from FlashDecoding baseline at step {step + 1}")
    return o


if __name__ == "__main__":
    run()
