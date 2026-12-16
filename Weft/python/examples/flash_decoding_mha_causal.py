"""单 token 因果 MHA Flash-Decoding，连续 BHSD KV cache。

在仓库根目录设置 PYTHONPATH=Weft/python，运行本文件：
  --stage compile
  --stage compile-run --batch 1 --kv-len 4096 --decode-steps 4
  --stage run --hsaco split.hsaco merge.hsaco --kv-len 0 --decode-steps 8

--kv-len 是初始历史长度，batch 内共享。每步原地追加一个 K/V，再计算最新
位置的 Q。两个 Weft kernel 分别沿 KV 分块并行计算、合并分块 softmax。
计时包含两个 kernel，不含缓存追加和 FlashAttention 输入的连续化。
"""

import math
from pathlib import Path

import weft.language as wl
from weft import PipelineConfig, compile_kernel, kernel_global, load_kernel
from weft.language import _BlockIdx


H, D = 32, 128
BM, BN = 16, 64  # 一个 wave 的 MMAC tile，只有第 0 行对应当前 token。
SPLIT, BP = 512, 16  # 每块 KV 长度、每轮合并的分块数
SCALE_LOG2 = math.log2(math.e) / math.sqrt(D)
B, S, C = wl.dim("batch"), wl.dim("kvLen"), wl.dim("cacheCapacity")
P = wl.cdiv(C, SPLIT)  # workspace 按容量分配，两个阶段都只处理 ceil(S/SPLIT) 块。

QType = wl.global_mem((B, H, 1, D), wl.f16, role="q")
KType = wl.global_mem(
    (B, H, D, C), wl.f16, strides=(H * C * D, C * D, 1, D), role="k"
)
VType = wl.global_mem((B, H, C, D), wl.f16, role="v")
OType = wl.global_mem((B, H, 1, D), wl.f16)
PartialType = wl.global_mem((B, H, P, D), wl.f16)
StatType = wl.global_mem((B, H, 1, P), wl.f32)

# grid.x 表示 KV 分块，关闭按 Q 块重排及 prefill 掩码优化。
# 每个分块都要写出完整的行最大值和指数和，供下一阶段重新缩放。
SPLIT_PIPELINE = PipelineConfig.load(Path(__file__).with_name("attention.causal.pipeline.json"))
SPLIT_PIPELINE.options.update({
    "dma-pack": "legacy", "workgroup-group-size": 0, "causal-mask": "off",
    "lazy-softmax-base": "off", "defer-lane-sum": "off",
})


@kernel_global(
    grid=(wl.cdiv(S, SPLIT), H, B), block=(64, 1, 1), block_warps=(1, 1),
    query_tile=BM, attention_tiles=(32, 32), shm_max_budget=16384,
    pipeline=SPLIT_PIPELINE, outputs=("Partial", "Sum", "Max"),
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
    q_mask = wl.mem_mask(starts=(0, 0), limits=(1, D), shape=(BM, D))
    q = wl.load(Q, starts=(b, h, 0, 0), shape=(BM, D), mask=q_mask, other=zero_half)
    acc_init = wl.zeros((BM, D), wl.f32)
    sum_init = wl.zeros((BM, 1), wl.f32)
    max_init = wl.full((BM, 1), wl.constant(-3.4028234663852886e38, wl.f32), wl.f32)

    with wl.affine_for(
        start, wl.minimum(start + SPLIT, kvLen, cacheCapacity), step=BN,
        iter_args=(acc_init, sum_init, max_init),
    ) as loop:
        k0 = loop.iv
        acc, total, peak = loop.iter_args
        k_mask = wl.mem_mask(starts=(0, k0), limits=(D, kvLen), shape=(D, BN))
        v_mask = wl.mem_mask(starts=(k0, 0), limits=(kvLen, D), shape=(BN, D))
        k = wl.load(K, starts=(b, h, 0, k0), shape=(D, BN), mask=k_mask, other=zero_half)
        scores = wl.gemm(wl.mul(q, scale), k, wl.zeros((BM, BN), wl.f32))
        # 右下对齐且 qLen=1，当前 token 可以看到 0..kvLen-1，包括自身。
        bias = wl.mask(
            starts=(0, k0), sizes=(BM, BN), dtype=wl.f32,
            body=lambda qi, kj: wl.if_value(wl.uge(kj, kvLen), neg_inf, zero),
        )
        weights, new_sum, new_max, scaled = wl.online_softmax(
            wl.add(scores, bias), total, peak, acc, axis=1, exp_mode="exp2-v1"
        )
        v = wl.load(V, starts=(b, h, k0, 0), shape=(BN, D), mask=v_mask, other=zero_half)
        pv = wl.gemm(wl.cast(weights, wl.f16), v, wl.zeros((BM, D), wl.f32))
        wl.yield_(wl.add(scaled, pv), new_sum, new_max)

    # 每个启动的块至少有一个有效 token。先归一化，再把局部输出存为 FP16。
    numerator, denominator, maximum = loop.results
    stat_mask = wl.mem_mask(starts=(0, 0), limits=(1, 1), shape=(BM, 1))
    partial = wl.cast(wl.div(numerator, denominator), wl.f16)
    wl.store(Partial, partial, starts=(b, h, part, 0), mask=q_mask)
    wl.store(Sum, denominator, starts=(b, h, 0, part), mask=stat_mask)
    wl.store(Max, maximum, starts=(b, h, 0, part), mask=stat_mask)


@kernel_global(
    grid=(1, H, B), block=(64, 1, 1), block_warps=(1, 1),
    pipeline=PipelineConfig({"math": "approx"}), outputs=("O",),
)
def FlashDecodeMerge(Partial: PartialType, Sum: StatType, Max: StatType, O: OType,
                     kvLen: wl.index, cacheCapacity: wl.index, batch: wl.index):
    b, h = _BlockIdx().z, _BlockIdx().y
    parts = wl.cdiv(kvLen, SPLIT)
    zero = wl.constant(0.0, wl.f32)
    zero_half = wl.constant(0.0, wl.f16)
    neg_inf = wl.constant(float("-inf"), wl.f32)
    acc_init = wl.zeros((BM, D), wl.f32)
    sum_init = wl.zeros((BM, 1), wl.f32)
    max_init = wl.full((BM, 1), wl.constant(-3.4028234663852886e38, wl.f32), wl.f32)

    with wl.affine_for(0, parts, step=BP, iter_args=(acc_init, sum_init, max_init)) as loop:
        p = loop.iv
        acc, total, peak = loop.iter_args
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
        new_acc = wl.add(wl.mul(acc, alpha), weighted)
        new_sum = wl.add(wl.mul(total, alpha), wl.reduce(weights, axis=1, kind="add"))
        wl.yield_(new_acc, new_sum, new_max)

    numerator, denominator, _ = loop.results
    result = wl.div(numerator, wl.max(denominator, wl.constant(1.0, wl.f32)))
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
    if args.device < 0 or args.warmup < 0 or args.repeat <= 0:
        raise ValueError("device/warmup must be nonnegative and repeat must be positive")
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

    if args.stage == "compile":
        split, merge = build("llvm")
        print(f"split LLVM IR={split.llvm_ir}\nmerge LLVM IR={merge.llvm_ir}")
        return split.llvm_ir, merge.llvm_ir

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
        split = load_kernel(args.hsacopath[0], metadata=FlashDecodeSplit.metadata)
        merge = load_kernel(args.hsacopath[1], metadata=FlashDecodeMerge.metadata)
    else:
        split, merge = build("hsaco")
        print(f"split HSACO={split.hsaco}\nmerge HSACO={merge.hsaco}")

    print("baseline=FlashAttention, causal_alignment=bottom-right, timing=split+merge")
    with torch.cuda.device(args.device), torch.inference_mode():
        torch.manual_seed(args.seed)
        # 模拟 prefill 历史，空闲槽位留 NaN，便于发现越界读取。
        k_cache = torch.full((batch, H, capacity, D), float("nan"), device="cuda", dtype=torch.float16)
        v_cache = torch.full_like(k_cache, float("nan"))
        k_cache[:, :, :cache_len].normal_()
        v_cache[:, :, :cache_len].normal_()
        max_parts = wl.cdiv(capacity, SPLIT)
        partial = torch.empty((batch, H, max_parts, D), device="cuda", dtype=torch.float16)
        sums = torch.empty((batch, H, 1, max_parts), device="cuda", dtype=torch.float32)
        maxima = torch.empty_like(sums)

        for step in range(args.decode_steps):
            q = torch.randn((batch, H, 1, D), device="cuda", dtype=torch.float16)
            o = torch.full_like(q, float("nan"))
            k_cache[:, :, cache_len:cache_len + 1].copy_(torch.randn_like(q))
            v_cache[:, :, cache_len:cache_len + 1].copy_(torch.randn_like(q))
            cache_len += 1

            # FlashAttention 使用紧凑的有效前缀，Weft 直接按容量寻址。
            k_ref = k_cache[:, :, :cache_len].contiguous()
            v_ref = v_cache[:, :, :cache_len].contiguous()

            def baseline():
                return flash_attn_2_cuda.fwd(
                    q, k_ref, v_ref, None, None, 0.0, D ** -0.5, True, -1, -1,
                    0.0, False, None, True, None, 0.0)[0]

            with split.launch(q, k_cache, v_cache, partial, sums, maxima,
                              cache_len, capacity, batch) as launch_split, \
                 merge.launch(partial, sums, maxima, o,
                              cache_len, capacity, batch) as launch_merge:
                def decode():
                    launch_split()
                    launch_merge()

                decode()
                first_passed = torch.allclose(o, baseline(), atol=1e-2, rtol=1e-2)
                ref, baseline_ms, ours_ms = benchmark_attention(
                    baseline, decode, warmup=args.warmup, repeat=args.repeat)

            passed = first_passed and torch.allclose(o, ref, atol=1e-2, rtol=1e-2)
            maxerror = (o.float() - ref.float()).abs().max().item()
            ours = timing_summary(ours_ms)["median"]
            reference = timing_summary(baseline_ms)["median"]
            print(f"step={step + 1}, batch={batch}, kv_len={cache_len}, cache_capacity={capacity}, "
                  f"splits={wl.cdiv(cache_len, SPLIT)}, maxerror={maxerror:.8g}")
            print(f"ours_ms={ours:.6f}, baseline_ms={reference:.6f} (median)")
            print("==== Pass =====" if passed else "==== Fail =====")
            if not passed:
                raise RuntimeError(f"Flash-Decoding differs from FlashAttention at step {step + 1}")
    return o


if __name__ == "__main__":
    run()
