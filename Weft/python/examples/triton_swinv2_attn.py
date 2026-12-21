from __future__ import annotations

import torch
import triton
import triton.language as tl


# =============================================================================
# Triton Fused Swin-V2 Cosine Window-Attention v2.1 (64+16 Exact-Fit, Single-Pass)
# Specialized for Yantian's window size N=72, head_dim D=64 on Hygon BW DCUs.
#
# Key optimizations:
#   1. Exact-fit 64+16 tiling for N=72 (2.56x less dot area than 128x128 padding).
#   2. Single-pass unified backward computing dQ, dK, dV, dScale, dRelBias in ONE
#      kernel with on-demand L2-cached rel_bias loads to avoid VGPR spilling.
#   3. Hardware fast-path exp2/log2/rsqrt + dynamic per-tile FP16 scaling on dZ
#      (zero overflow under GradScaler=65536 and zero underflow when unscaled).
#   4. Zero-copy QKV-in (B_, N, 3, H, D) and zero-copy Out (B_, N, H, D) -> (B_, N, C):
#      eliminates all transpose/contiguous/dqkv-scatter aten::copy_ traffic.
#   5. Registered via torch.library.custom_op + register_fake + register_autograd
#      so torch.compile traces straight through with zero graph breaks.
# =============================================================================


@triton.jit
def _swinv2_fwd_64_16_kernel(
    QKV_ptr,
    Scale_ptr,
    RelBias_ptr,
    Mask_ptr,
    Seed_ptr,
    Out_ptr,
    LSE_ptr,
    RQ_ptr,
    RK_ptr,
    sqkv_b, sqkv_n, sqkv_3, sqkv_h, sqkv_d,
    so_b, so_n, so_h, so_d,
    srb_h, srb_m, srb_n,
    smk_w, smk_m, smk_n,
    H, nW,
    HAS_MASK: tl.constexpr,
    USE_DROPOUT: tl.constexpr,
    drop_p,
    inv_keep_p,
    N: tl.constexpr,
    D: tl.constexpr,
):
    bh = tl.program_id(0)
    b = bh // H
    h = bh % H
    w = b % nW

    scale = tl.load(Scale_ptr + h).to(tl.float32)
    scale_log2 = scale * 1.4426950408889634

    offs_64 = tl.arange(0, 64)
    offs_16 = 64 + tl.arange(0, 16)
    mask_16 = offs_16 < N
    offs_d = tl.arange(0, D)

    base_q = QKV_ptr + b * sqkv_b + h * sqkv_h
    base_k = base_q + sqkv_3
    base_v = base_k + sqkv_3
    base_o = Out_ptr + b * so_b + h * so_h
    base_rb = RelBias_ptr + h * srb_h
    base_mk = Mask_ptr + w * smk_w

    # Load K0 [64, D], K1 [16, D] and L2-normalize in FP32
    k0 = tl.load(base_k + offs_64[:, None] * sqkv_n + offs_d[None, :] * sqkv_d).to(tl.float32)
    rk0 = tl.rsqrt(tl.maximum(tl.sum(k0 * k0, axis=1), 1e-24))
    k0_16 = (k0 * rk0[:, None]).to(tl.float16)
    tl.store(RK_ptr + bh * N + offs_64, rk0)

    k1 = tl.load(
        base_k + offs_16[:, None] * sqkv_n + offs_d[None, :] * sqkv_d,
        mask=mask_16[:, None],
        other=0.0,
    ).to(tl.float32)
    rk1 = tl.rsqrt(tl.maximum(tl.sum(k1 * k1, axis=1), 1e-24))
    k1_16 = (k1 * rk1[:, None]).to(tl.float16)
    tl.store(RK_ptr + bh * N + offs_16, rk1, mask=mask_16)

    # Load V0 [64, D], V1 [16, D]
    v0 = tl.load(base_v + offs_64[:, None] * sqkv_n + offs_d[None, :] * sqkv_d).to(tl.float16)
    v1 = tl.load(
        base_v + offs_16[:, None] * sqkv_n + offs_d[None, :] * sqkv_d,
        mask=mask_16[:, None],
        other=0.0,
    ).to(tl.float16)

    # --- Row block 0: Q0 [64, D] ---
    q0 = tl.load(base_q + offs_64[:, None] * sqkv_n + offs_d[None, :] * sqkv_d).to(tl.float32)
    rq0 = tl.rsqrt(tl.maximum(tl.sum(q0 * q0, axis=1), 1e-24))
    q0_s = (q0 * (rq0[:, None] * scale_log2)).to(tl.float16)
    tl.store(RQ_ptr + bh * N + offs_64, rq0)

    rb00 = tl.load(base_rb + offs_64[:, None] * srb_m + offs_64[None, :] * srb_n).to(tl.float32)
    rb01 = tl.load(
        base_rb + offs_64[:, None] * srb_m + offs_16[None, :] * srb_n,
        mask=mask_16[None, :],
        other=0.0,
    ).to(tl.float32)
    s00 = tl.dot(q0_s, tl.trans(k0_16), out_dtype=tl.float32) + rb00 * 1.4426950408889634
    s01 = tl.dot(q0_s, tl.trans(k1_16), out_dtype=tl.float32) + rb01 * 1.4426950408889634
    if HAS_MASK:
        m00 = tl.load(base_mk + offs_64[:, None] * smk_m + offs_64[None, :] * smk_n).to(tl.float32)
        m01 = tl.load(
            base_mk + offs_64[:, None] * smk_m + offs_16[None, :] * smk_n,
            mask=mask_16[None, :],
            other=0.0,
        ).to(tl.float32)
        s00 = s00 + m00 * 1.4426950408889634
        s01 = s01 + m01 * 1.4426950408889634
    s01 = tl.where(mask_16[None, :], s01, float("-inf"))
    rm0 = tl.maximum(tl.max(s00, axis=1), tl.max(s01, axis=1))
    e00 = tl.math.exp2(s00 - rm0[:, None])
    e01 = tl.where(mask_16[None, :], tl.math.exp2(s01 - rm0[:, None]), 0.0)
    rs0 = tl.sum(e00, axis=1) + tl.sum(e01, axis=1)
    lse0 = rm0 + tl.math.log2(rs0)
    tl.store(LSE_ptr + bh * N + offs_64, lse0)
    inv_rs0 = 1.0 / rs0
    p00 = e00 * inv_rs0[:, None]
    p01 = e01 * inv_rs0[:, None]
    if USE_DROPOUT:
        seed = tl.load(Seed_ptr)
        k_00 = tl.rand(seed, bh * (N * N) + offs_64[:, None] * N + offs_64[None, :]) > drop_p
        k_01 = tl.rand(seed, bh * (N * N) + offs_64[:, None] * N + offs_16[None, :]) > drop_p
        p00 = tl.where(k_00, p00 * inv_keep_p, 0.0)
        p01 = tl.where(k_01, p01 * inv_keep_p, 0.0)
    o0 = tl.dot(p00.to(tl.float16), v0, out_dtype=tl.float32) + tl.dot(p01.to(tl.float16), v1, out_dtype=tl.float32)
    tl.store(base_o + offs_64[:, None] * so_n + offs_d[None, :] * so_d, o0.to(tl.float16))

    # --- Row block 1: Q1 [16, D] ---
    q1 = tl.load(
        base_q + offs_16[:, None] * sqkv_n + offs_d[None, :] * sqkv_d,
        mask=mask_16[:, None],
        other=0.0,
    ).to(tl.float32)
    rq1 = tl.rsqrt(tl.maximum(tl.sum(q1 * q1, axis=1), 1e-24))
    q1_s = (q1 * (rq1[:, None] * scale_log2)).to(tl.float16)
    tl.store(RQ_ptr + bh * N + offs_16, rq1, mask=mask_16)

    rb10 = tl.load(
        base_rb + offs_16[:, None] * srb_m + offs_64[None, :] * srb_n,
        mask=mask_16[:, None],
        other=0.0,
    ).to(tl.float32)
    rb11 = tl.load(
        base_rb + offs_16[:, None] * srb_m + offs_16[None, :] * srb_n,
        mask=mask_16[:, None] & mask_16[None, :],
        other=0.0,
    ).to(tl.float32)
    s10 = tl.dot(q1_s, tl.trans(k0_16), out_dtype=tl.float32) + rb10 * 1.4426950408889634
    s11 = tl.dot(q1_s, tl.trans(k1_16), out_dtype=tl.float32) + rb11 * 1.4426950408889634
    if HAS_MASK:
        m10 = tl.load(
            base_mk + offs_16[:, None] * smk_m + offs_64[None, :] * smk_n,
            mask=mask_16[:, None],
            other=0.0,
        ).to(tl.float32)
        m11 = tl.load(
            base_mk + offs_16[:, None] * smk_m + offs_16[None, :] * smk_n,
            mask=mask_16[:, None] & mask_16[None, :],
            other=0.0,
        ).to(tl.float32)
        s10 = s10 + m10 * 1.4426950408889634
        s11 = s11 + m11 * 1.4426950408889634
    s11 = tl.where(mask_16[None, :], s11, float("-inf"))
    rm1 = tl.maximum(tl.max(s10, axis=1), tl.max(s11, axis=1))
    e10 = tl.math.exp2(s10 - rm1[:, None])
    e11 = tl.where(mask_16[None, :], tl.math.exp2(s11 - rm1[:, None]), 0.0)
    rs1 = tl.sum(e10, axis=1) + tl.sum(e11, axis=1)
    lse1 = rm1 + tl.math.log2(rs1)
    tl.store(LSE_ptr + bh * N + offs_16, lse1, mask=mask_16)
    inv_rs1 = 1.0 / rs1
    p10 = e10 * inv_rs1[:, None]
    p11 = e11 * inv_rs1[:, None]
    if USE_DROPOUT:
        seed = tl.load(Seed_ptr)
        k_10 = tl.rand(seed, bh * (N * N) + offs_16[:, None] * N + offs_64[None, :]) > drop_p
        k_11 = tl.rand(seed, bh * (N * N) + offs_16[:, None] * N + offs_16[None, :]) > drop_p
        p10 = tl.where(k_10, p10 * inv_keep_p, 0.0)
        p11 = tl.where(k_11, p11 * inv_keep_p, 0.0)
    o1 = tl.dot(p10.to(tl.float16), v0, out_dtype=tl.float32) + tl.dot(p11.to(tl.float16), v1, out_dtype=tl.float32)
    tl.store(
        base_o + offs_16[:, None] * so_n + offs_d[None, :] * so_d,
        o1.to(tl.float16),
        mask=mask_16[:, None],
    )


@triton.jit
def _swinv2_bwd_64_16_unified_kernel(
    QKV_ptr,
    Scale_ptr,
    RelBias_ptr,
    Mask_ptr,
    Seed_ptr,
    LSE_ptr,
    RQ_ptr,
    RK_ptr,
    dO_ptr,
    dQKV_ptr,
    dScale_part_ptr,
    dRelBias_part_ptr,
    sqkv_b, sqkv_n, sqkv_3, sqkv_h, sqkv_d,
    sdo_b, sdo_n, sdo_h, sdo_d,
    sdqkv_b, sdqkv_n, sdqkv_3, sdqkv_h, sdqkv_d,
    srb_h, srb_m, srb_n,
    smk_w, smk_m, smk_n,
    B_total, H, nW, NUM_CHUNKS,
    HAS_MASK: tl.constexpr,
    USE_DROPOUT: tl.constexpr,
    drop_p,
    inv_keep_p,
    N: tl.constexpr,
    D: tl.constexpr,
):
    h = tl.program_id(0)
    chunk_id = tl.program_id(1)
    chunk_size = (B_total + NUM_CHUNKS - 1) // NUM_CHUNKS
    b_start = chunk_id * chunk_size
    b_end = tl.minimum(b_start + chunk_size, B_total)

    offs_64 = tl.arange(0, 64)
    offs_16 = 64 + tl.arange(0, 16)
    mask_16 = offs_16 < N
    offs_d = tl.arange(0, D)

    scale = tl.load(Scale_ptr + h).to(tl.float32)
    scale_log2 = scale * 1.4426950408889634
    base_rb = RelBias_ptr + h * srb_h

    drb00 = tl.zeros((64, 64), dtype=tl.float32)
    drb01 = tl.zeros((64, 16), dtype=tl.float32)
    drb10 = tl.zeros((16, 64), dtype=tl.float32)
    drb11 = tl.zeros((16, 16), dtype=tl.float32)
    d_scale_acc = 0.0

    for b in range(b_start, b_end):
        bh = b * H + h
        w = b % nW

        base_q = QKV_ptr + b * sqkv_b + h * sqkv_h
        base_k = base_q + sqkv_3
        base_v = base_k + sqkv_3
        base_do = dO_ptr + b * sdo_b + h * sdo_h
        base_dq = dQKV_ptr + b * sdqkv_b + h * sdqkv_h
        base_dk = base_dq + sdqkv_3
        base_dv = base_dk + sdqkv_3
        base_mk = Mask_ptr + w * smk_w

        # Load K0, K1, V0, V1 (kept across row block 0 and row block 1 as FP16)
        rk0 = tl.load(RK_ptr + bh * N + offs_64).to(tl.float32)
        rk1 = tl.load(RK_ptr + bh * N + offs_16, mask=mask_16, other=0.0).to(tl.float32)
        k0_16 = (
            tl.load(base_k + offs_64[:, None] * sqkv_n + offs_d[None, :] * sqkv_d).to(tl.float32)
            * rk0[:, None]
        ).to(tl.float16)
        k1_16 = (
            tl.load(
                base_k + offs_16[:, None] * sqkv_n + offs_d[None, :] * sqkv_d,
                mask=mask_16[:, None],
                other=0.0,
            ).to(tl.float32)
            * rk1[:, None]
        ).to(tl.float16)
        v0 = tl.load(base_v + offs_64[:, None] * sqkv_n + offs_d[None, :] * sqkv_d).to(tl.float16)
        v1 = tl.load(
            base_v + offs_16[:, None] * sqkv_n + offs_d[None, :] * sqkv_d,
            mask=mask_16[:, None],
            other=0.0,
        ).to(tl.float16)

        # --- Row block 0 (64 rows): on-demand Q0, dO0, RB00/01 (low register footprint!) ---
        rq0 = tl.load(RQ_ptr + bh * N + offs_64).to(tl.float32)
        lse0 = tl.load(LSE_ptr + bh * N + offs_64).to(tl.float32)
        q0_h = (
            tl.load(base_q + offs_64[:, None] * sqkv_n + offs_d[None, :] * sqkv_d).to(tl.float32)
            * rq0[:, None]
        )
        q0_16 = q0_h.to(tl.float16)
        do0 = tl.load(base_do + offs_64[:, None] * sdo_n + offs_d[None, :] * sdo_d).to(tl.float16)

        rb00 = tl.load(base_rb + offs_64[:, None] * srb_m + offs_64[None, :] * srb_n).to(tl.float32) * 1.4426950408889634
        rb01 = tl.load(
            base_rb + offs_64[:, None] * srb_m + offs_16[None, :] * srb_n,
            mask=mask_16[None, :],
            other=0.0,
        ).to(tl.float32) * 1.4426950408889634

        c00 = tl.dot(q0_16, tl.trans(k0_16), out_dtype=tl.float32)
        c01 = tl.dot(q0_16, tl.trans(k1_16), out_dtype=tl.float32)
        s00 = c00 * scale_log2 + rb00
        s01 = c01 * scale_log2 + rb01
        if HAS_MASK:
            s00 = s00 + tl.load(base_mk + offs_64[:, None] * smk_m + offs_64[None, :] * smk_n).to(tl.float32) * 1.4426950408889634
            s01 = s01 + tl.load(
                base_mk + offs_64[:, None] * smk_m + offs_16[None, :] * smk_n,
                mask=mask_16[None, :],
                other=0.0,
            ).to(tl.float32) * 1.4426950408889634
        p00 = tl.math.exp2(s00 - lse0[:, None])
        p01 = tl.where(mask_16[None, :], tl.math.exp2(s01 - lse0[:, None]), 0.0)

        dp00 = tl.dot(do0, tl.trans(v0), out_dtype=tl.float32)
        dp01 = tl.dot(do0, tl.trans(v1), out_dtype=tl.float32)
        if USE_DROPOUT:
            seed = tl.load(Seed_ptr)
            k_00 = tl.rand(seed, bh * (N * N) + offs_64[:, None] * N + offs_64[None, :]) > drop_p
            k_01 = tl.rand(seed, bh * (N * N) + offs_64[:, None] * N + offs_16[None, :]) > drop_p
            pd00 = tl.where(k_00, p00 * inv_keep_p, 0.0)
            pd01 = tl.where(k_01, p01 * inv_keep_p, 0.0)
            dp00 = tl.where(k_00, dp00 * inv_keep_p, 0.0)
            dp01 = tl.where(k_01, dp01 * inv_keep_p, 0.0)
        else:
            pd00 = p00
            pd01 = p01

        delta0 = tl.sum(p00 * dp00, axis=1) + tl.sum(p01 * dp01, axis=1)
        dz00 = p00 * (dp00 - delta0[:, None])
        dz01 = tl.where(mask_16[None, :], p01 * (dp01 - delta0[:, None]), 0.0)

        drb00 += dz00
        drb01 += dz01
        d_scale_acc += tl.sum(dz00 * c00) + tl.sum(dz01 * c01)

        # Dynamic per-tile FP16 rescaling for dZ0 (immune to GradScaler overflow & unscaled underflow)
        dz_max0 = tl.maximum(tl.maximum(tl.max(tl.abs(dz00)), tl.max(tl.abs(dz01))), 1e-12)
        inv_dz0 = 1.0 / dz_max0
        dz00_16 = (dz00 * inv_dz0).to(tl.float16)
        dz01_16 = (dz01 * inv_dz0).to(tl.float16)

        dq0_h = (
            tl.dot(dz00_16, k0_16, out_dtype=tl.float32)
            + tl.dot(dz01_16, k1_16, out_dtype=tl.float32)
        ) * (dz_max0 * scale)
        dq0 = rq0[:, None] * (dq0_h - q0_h * tl.sum(q0_h * dq0_h, axis=1)[:, None])
        tl.store(base_dq + offs_64[:, None] * sdqkv_n + offs_d[None, :] * sdqkv_d, dq0.to(tl.float16))

        dv0 = tl.dot(tl.trans(pd00.to(tl.float16)), do0, out_dtype=tl.float32)
        dv1 = tl.dot(tl.trans(pd01.to(tl.float16)), do0, out_dtype=tl.float32)
        dk0_h = tl.dot(tl.trans(dz00_16), q0_16, out_dtype=tl.float32) * dz_max0
        dk1_h = tl.dot(tl.trans(dz01_16), q0_16, out_dtype=tl.float32) * dz_max0

        # --- Row block 1 (16 rows): on-demand Q1, dO1, RB10/11 ---
        rq1 = tl.load(RQ_ptr + bh * N + offs_16, mask=mask_16, other=0.0).to(tl.float32)
        lse1 = tl.load(LSE_ptr + bh * N + offs_16, mask=mask_16, other=0.0).to(tl.float32)
        q1_h = (
            tl.load(
                base_q + offs_16[:, None] * sqkv_n + offs_d[None, :] * sqkv_d,
                mask=mask_16[:, None],
                other=0.0,
            ).to(tl.float32)
            * rq1[:, None]
        )
        q1_16 = q1_h.to(tl.float16)
        do1 = tl.load(
            base_do + offs_16[:, None] * sdo_n + offs_d[None, :] * sdo_d,
            mask=mask_16[:, None],
            other=0.0,
        ).to(tl.float16)

        rb10 = tl.load(
            base_rb + offs_16[:, None] * srb_m + offs_64[None, :] * srb_n,
            mask=mask_16[:, None],
            other=0.0,
        ).to(tl.float32) * 1.4426950408889634
        rb11 = tl.load(
            base_rb + offs_16[:, None] * srb_m + offs_16[None, :] * srb_n,
            mask=mask_16[:, None] & mask_16[None, :],
            other=0.0,
        ).to(tl.float32) * 1.4426950408889634

        c10 = tl.dot(q1_16, tl.trans(k0_16), out_dtype=tl.float32)
        c11 = tl.dot(q1_16, tl.trans(k1_16), out_dtype=tl.float32)
        s10 = c10 * scale_log2 + rb10
        s11 = c11 * scale_log2 + rb11
        if HAS_MASK:
            s10 = s10 + tl.load(
                base_mk + offs_16[:, None] * smk_m + offs_64[None, :] * smk_n,
                mask=mask_16[:, None],
                other=0.0,
            ).to(tl.float32) * 1.4426950408889634
            s11 = s11 + tl.load(
                base_mk + offs_16[:, None] * smk_m + offs_16[None, :] * smk_n,
                mask=mask_16[:, None] & mask_16[None, :],
                other=0.0,
            ).to(tl.float32) * 1.4426950408889634
        p10 = tl.where(mask_16[:, None], tl.math.exp2(s10 - lse1[:, None]), 0.0)
        p11 = tl.where(mask_16[:, None] & mask_16[None, :], tl.math.exp2(s11 - lse1[:, None]), 0.0)

        dp10 = tl.dot(do1, tl.trans(v0), out_dtype=tl.float32)
        dp11 = tl.dot(do1, tl.trans(v1), out_dtype=tl.float32)
        if USE_DROPOUT:
            seed = tl.load(Seed_ptr)
            k_10 = tl.rand(seed, bh * (N * N) + offs_16[:, None] * N + offs_64[None, :]) > drop_p
            k_11 = tl.rand(seed, bh * (N * N) + offs_16[:, None] * N + offs_16[None, :]) > drop_p
            pd10 = tl.where(k_10, p10 * inv_keep_p, 0.0)
            pd11 = tl.where(k_11, p11 * inv_keep_p, 0.0)
            dp10 = tl.where(k_10, dp10 * inv_keep_p, 0.0)
            dp11 = tl.where(k_11, dp11 * inv_keep_p, 0.0)
        else:
            pd10 = p10
            pd11 = p11

        delta1 = tl.sum(p10 * dp10, axis=1) + tl.sum(p11 * dp11, axis=1)
        dz10 = tl.where(mask_16[:, None], p10 * (dp10 - delta1[:, None]), 0.0)
        dz11 = tl.where(mask_16[:, None] & mask_16[None, :], p11 * (dp11 - delta1[:, None]), 0.0)

        drb10 += dz10
        drb11 += dz11
        d_scale_acc += tl.sum(dz10 * c10) + tl.sum(dz11 * c11)

        dz_max1 = tl.maximum(tl.maximum(tl.max(tl.abs(dz10)), tl.max(tl.abs(dz11))), 1e-12)
        inv_dz1 = 1.0 / dz_max1
        dz10_16 = (dz10 * inv_dz1).to(tl.float16)
        dz11_16 = (dz11 * inv_dz1).to(tl.float16)

        dq1_h = (
            tl.dot(dz10_16, k0_16, out_dtype=tl.float32)
            + tl.dot(dz11_16, k1_16, out_dtype=tl.float32)
        ) * (dz_max1 * scale)
        dq1 = rq1[:, None] * (dq1_h - q1_h * tl.sum(q1_h * dq1_h, axis=1)[:, None])
        tl.store(
            base_dq + offs_16[:, None] * sdqkv_n + offs_d[None, :] * sdqkv_d,
            dq1.to(tl.float16),
            mask=mask_16[:, None],
        )

        dv0 += tl.dot(tl.trans(pd10.to(tl.float16)), do1, out_dtype=tl.float32)
        dv1 += tl.dot(tl.trans(pd11.to(tl.float16)), do1, out_dtype=tl.float32)
        dk0_h = (dk0_h + tl.dot(tl.trans(dz10_16), q1_16, out_dtype=tl.float32) * dz_max1) * scale
        dk1_h = (dk1_h + tl.dot(tl.trans(dz11_16), q1_16, out_dtype=tl.float32) * dz_max1) * scale

        k0_hf = k0_16.to(tl.float32)
        k1_hf = k1_16.to(tl.float32)
        dk0 = rk0[:, None] * (dk0_h - k0_hf * tl.sum(k0_hf * dk0_h, axis=1)[:, None])
        dk1 = rk1[:, None] * (dk1_h - k1_hf * tl.sum(k1_hf * dk1_h, axis=1)[:, None])
        tl.store(base_dk + offs_64[:, None] * sdqkv_n + offs_d[None, :] * sdqkv_d, dk0.to(tl.float16))
        tl.store(
            base_dk + offs_16[:, None] * sdqkv_n + offs_d[None, :] * sdqkv_d,
            dk1.to(tl.float16),
            mask=mask_16[:, None],
        )
        tl.store(base_dv + offs_64[:, None] * sdqkv_n + offs_d[None, :] * sdqkv_d, dv0.to(tl.float16))
        tl.store(
            base_dv + offs_16[:, None] * sdqkv_n + offs_d[None, :] * sdqkv_d,
            dv1.to(tl.float16),
            mask=mask_16[:, None],
        )

    # Store partial dRelBias and dScale ONCE per chunk
    base_drb = dRelBias_part_ptr + (chunk_id * H + h) * (N * N)
    tl.store(base_drb + offs_64[:, None] * N + offs_64[None, :], drb00)
    tl.store(base_drb + offs_64[:, None] * N + offs_16[None, :], drb01, mask=mask_16[None, :])
    tl.store(base_drb + offs_16[:, None] * N + offs_64[None, :], drb10, mask=mask_16[:, None])
    tl.store(base_drb + offs_16[:, None] * N + offs_16[None, :], drb11, mask=mask_16[:, None] & mask_16[None, :])
    tl.store(dScale_part_ptr + chunk_id * H + h, d_scale_acc)


@torch.library.custom_op("yantian::swinv2_fused_qkv_attn", mutates_args=())
def _swinv2_fused_qkv_attn_op(
    qkv: torch.Tensor,
    scale: torch.Tensor,
    rel_bias: torch.Tensor,
    attn_mask: torch.Tensor | None,
    drop_p: float,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Zero-copy QKV-in / (B_, N, C)-out Triton Swin-V2 cosine window attention.
    qkv: (B_, N, 3, H, D) FP16
    returns: out (B_, N, H*D) FP16 + saved lse/rq/rk/seed_t
    """
    if qkv.stride(-1) != 1:
        qkv = qkv.contiguous()
    scale_1d = scale.reshape(-1).contiguous()
    rel_bias = rel_bias.contiguous()

    B_total, N, three, H, D = qkv.shape
    assert three == 3 and N == 72 and D == 64, f"Expected (B_,72,3,H,64); got {tuple(qkv.shape)}"

    # Allocate output directly in (B_, N, H, D) layout so reshape(B_, N, H*D) is zero-copy!
    out_4d = torch.empty((B_total, N, H, D), dtype=qkv.dtype, device=qkv.device)
    lse = torch.empty((B_total * H, N), dtype=torch.float32, device=qkv.device)
    rq = torch.empty((B_total * H, N), dtype=torch.float32, device=qkv.device)
    rk = torch.empty((B_total * H, N), dtype=torch.float32, device=qkv.device)

    use_drop = bool(training and drop_p > 0.0)
    if use_drop:
        seed_t = torch.randint(0, 2**31 - 1, (1,), dtype=torch.int32, device=qkv.device)
    else:
        seed_t = torch.zeros((1,), dtype=torch.int32, device=qkv.device)

    has_mask = attn_mask is not None
    if has_mask:
        mk = attn_mask.contiguous()
        nW = mk.shape[0]
        mk_strides = (mk.stride(0), mk.stride(1), mk.stride(2))
    else:
        mk = rel_bias
        nW = 1
        mk_strides = (0, 0, 0)

    inv_keep = 1.0 / (1.0 - drop_p) if use_drop else 1.0
    _swinv2_fwd_64_16_kernel[(B_total * H,)](
        qkv,
        scale_1d,
        rel_bias,
        mk,
        seed_t,
        out_4d,
        lse,
        rq,
        rk,
        qkv.stride(0), qkv.stride(1), qkv.stride(2), qkv.stride(3), qkv.stride(4),
        out_4d.stride(0), out_4d.stride(1), out_4d.stride(2), out_4d.stride(3),
        rel_bias.stride(0), rel_bias.stride(1), rel_bias.stride(2),
        mk_strides[0], mk_strides[1], mk_strides[2],
        H, nW,
        HAS_MASK=has_mask,
        USE_DROPOUT=use_drop,
        drop_p=float(drop_p),
        inv_keep_p=float(inv_keep),
        N=72,
        D=64,
        num_warps=4,
    )
    return out_4d.view(B_total, N, H * D), lse, rq, rk, seed_t


@_swinv2_fused_qkv_attn_op.register_fake
def _swinv2_fused_qkv_attn_fake(
    qkv: torch.Tensor,
    scale: torch.Tensor,
    rel_bias: torch.Tensor,
    attn_mask: torch.Tensor | None,
    drop_p: float,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B_total, N, _, H, D = qkv.shape
    return (
        torch.empty((B_total, N, H * D), dtype=qkv.dtype, device=qkv.device),
        torch.empty((B_total * H, N), dtype=torch.float32, device=qkv.device),
        torch.empty((B_total * H, N), dtype=torch.float32, device=qkv.device),
        torch.empty((B_total * H, N), dtype=torch.float32, device=qkv.device),
        torch.empty((1,), dtype=torch.int32, device=qkv.device),
    )


@torch.library.custom_op("yantian::swinv2_fused_qkv_attn_bwd", mutates_args=())
def _swinv2_fused_qkv_attn_bwd_op(
    do: torch.Tensor,
    qkv: torch.Tensor,
    scale: torch.Tensor,
    rel_bias: torch.Tensor,
    attn_mask: torch.Tensor | None,
    lse: torch.Tensor,
    rq: torch.Tensor,
    rk: torch.Tensor,
    seed_t: torch.Tensor,
    drop_p: float,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if qkv.stride(-1) != 1:
        qkv = qkv.contiguous()
    B_total, N, _, H, D = qkv.shape
    do_4d = do.contiguous().view(B_total, N, H, D)
    scale_1d = scale.reshape(-1).contiguous()
    rel_bias = rel_bias.contiguous()

    # Write dQ, dK, dV directly into contiguous dQKV (B_, N, 3, H, D) -> zero scatter copies!
    dqkv = torch.empty((B_total, N, 3, H, D), dtype=qkv.dtype, device=qkv.device)

    has_mask = attn_mask is not None
    if has_mask:
        mk = attn_mask.contiguous()
        nW = mk.shape[0]
        mk_strides = (mk.stride(0), mk.stride(1), mk.stride(2))
    else:
        mk = rel_bias
        nW = 1
        mk_strides = (0, 0, 0)

    use_drop = bool(training and drop_p > 0.0)
    inv_keep = 1.0 / (1.0 - drop_p) if use_drop else 1.0

    # Target ~768 programs (9.6 waves across 80 CUs on Hygon BW DCU)
    num_chunks = min(B_total, max(1, (768 + H - 1) // H))
    d_scale_part = torch.empty((num_chunks, H), dtype=torch.float32, device=qkv.device)
    d_rb_part = torch.empty((num_chunks, H, N, N), dtype=torch.float32, device=qkv.device)

    _swinv2_bwd_64_16_unified_kernel[(H, num_chunks)](
        qkv,
        scale_1d,
        rel_bias,
        mk,
        seed_t,
        lse,
        rq,
        rk,
        do_4d,
        dqkv,
        d_scale_part,
        d_rb_part,
        qkv.stride(0), qkv.stride(1), qkv.stride(2), qkv.stride(3), qkv.stride(4),
        do_4d.stride(0), do_4d.stride(1), do_4d.stride(2), do_4d.stride(3),
        dqkv.stride(0), dqkv.stride(1), dqkv.stride(2), dqkv.stride(3), dqkv.stride(4),
        rel_bias.stride(0), rel_bias.stride(1), rel_bias.stride(2),
        mk_strides[0], mk_strides[1], mk_strides[2],
        B_total, H, nW, num_chunks,
        HAS_MASK=has_mask,
        USE_DROPOUT=use_drop,
        drop_p=float(drop_p),
        inv_keep_p=float(inv_keep),
        N=72,
        D=64,
        num_warps=4,
    )

    d_scale = d_scale_part.sum(dim=0).reshape_as(scale).to(scale.dtype)
    d_rel_bias = d_rb_part.sum(dim=0).to(rel_bias.dtype)
    return dqkv, d_scale, d_rel_bias


@_swinv2_fused_qkv_attn_bwd_op.register_fake
def _swinv2_fused_qkv_attn_bwd_fake(
    do: torch.Tensor,
    qkv: torch.Tensor,
    scale: torch.Tensor,
    rel_bias: torch.Tensor,
    attn_mask: torch.Tensor | None,
    lse: torch.Tensor,
    rq: torch.Tensor,
    rk: torch.Tensor,
    seed_t: torch.Tensor,
    drop_p: float,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(qkv),
        torch.empty_like(scale),
        torch.empty_like(rel_bias),
    )


def _setup_context(ctx, inputs, output):
    qkv, scale, rel_bias, attn_mask, drop_p, training = inputs
    _, lse, rq, rk, seed_t = output
    ctx.save_for_backward(qkv, scale, rel_bias, attn_mask, lse, rq, rk, seed_t)
    ctx.drop_p = drop_p
    ctx.training = training


def _backward(ctx, grad_out, _grad_lse, _grad_rq, _grad_rk, _grad_seed):
    qkv, scale, rel_bias, attn_mask, lse, rq, rk, seed_t = ctx.saved_tensors
    dqkv, d_scale, d_rel_bias = _swinv2_fused_qkv_attn_bwd_op(
        grad_out, qkv, scale, rel_bias, attn_mask, lse, rq, rk, seed_t,
        ctx.drop_p, ctx.training,
    )
    return dqkv, d_scale, d_rel_bias, None, None, None


torch.library.register_autograd(
    "yantian::swinv2_fused_qkv_attn", _backward, setup_context=_setup_context
)


def swinv2_fused_qkv_attention(
    qkv: torch.Tensor,
    scale: torch.Tensor,
    rel_bias: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
    drop_p: float = 0.0,
    training: bool = True,
) -> torch.Tensor:
    """Drop-in zero-copy QKV-in (B_, N, 3, H, D) -> Out (B_, N, H*D) Swin-V2 cosine attention."""
    qkv16 = qkv.to(torch.float16)
    out, _, _, _, _ = _swinv2_fused_qkv_attn_op(
        qkv16, scale, rel_bias, attn_mask, float(drop_p), bool(training)
    )
    return out
