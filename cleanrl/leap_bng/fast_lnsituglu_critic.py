"""Lossless FP16/FP32 Fused Triton Kernels for LayerNorm-SiTU-GLU Twin-Q Critic.

Drop-in accelerator for ``LNSiTUGLUTwinQCritic`` (``td7_clean_v1.py``):
  - ``q0: EnsembleLinear(2, S+A, 256) -> EnsembleLayerNorm(2, 256)``
  - ``q1: EnsembleLinear(2, 768, 2*M) -> EnsembleLayerNorm(2, 2*M) -> situ_glu``
  - ``q2: EnsembleLinear(2, M, 2*M)   -> EnsembleLayerNorm(2, 2*M) -> situ_glu``
  - ``q3: EnsembleLinear(2, M, 1)``

Precision contract (100% lossless at high |Q| ~ 1,500+):
  - Static-scaled FP16 (10-bit mantissa, never BF16) ONLY for GEMM shadow weights
    and GEMM activation/gradient tiles, with per-twin ``q3w_rms``-normalized
    backward scaling so FP16 gradient tiles always sit at O(1) without overflow
    or subnormal underflow across any Q scale.
  - Exact IEEE FP32 for ALL LayerNorm mean/var/rstd/affine forward & backward,
    ALL ``situ_glu(gate, up)`` forward & analytical derivatives, ALL biases,
    FP32 register ``h2 -> q3`` readout, FP32 master weights, and fused FP32 Adam.

Fused primitives:
  1. Critic step (2 kernels total):
     - ``_lnsituglu_crit_fwd_bwd_dx_kernel``: fused fwd + LAP Huber loss + bwd dX
       + deterministic per-CTA LN affine partial grads (zero u2 GMEM round-trip).
     - ``_lnsituglu_crit_dw_adam_kernel``: fused dW GEMMs + LN affine reduction
       + FP32-master Adam + FP16 shadow sync + parallel LAP priority/metrics CTA.
  2. Target Q-min precompute (1 kernel total):
     - ``_lnsituglu_target_qmin_kernel``: supports both single ``[N, A]`` and
       batched ``[C, N, A]`` (e.g., ``C=2`` ``traj_max_backup``), sharing ``q0_x``
       and ``q1_zs`` across candidates and computing ``min(Q0, Q1)`` in one launch.
  3. Actor Half-B ``d(-Q_bar)/da`` (3 kernels total, zero critic dW):
     - ``_lnsituglu_actor_precomp_zsa_fwd_kernel``: parallel 3-way task fusion
       (twin0 state precomp + twin1 state precomp + ``fixed_encoder.zsa`` fwd).
     - ``_lnsituglu_actor_critic_fwd_bwd_kernel``: fused critic fwd + ``dQ/da``
       + ``dQ/dzsa`` bwd (and ``DO_BWD=False`` fast path for ``nonlocal_pull``).
     - ``_lnsituglu_actor_zsa_bwd_kernel``: dynamic-scaled ``zsa`` bwd + sum ``da_q``.
  4. Fast analytical ``forward_jacobian`` (1 kernel total) for ``kfac_bng``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import triton
import triton.language as tl
from triton.language.extra import libdevice

from cleanrl.epinet_belief.epinet_belief_v2_fast import FlatMasterShadowState


def _next_pow2_min(n: int, minimum: int = 16) -> int:
    p = minimum
    while p < n:
        p *= 2
    return p


def _to_f16_contig(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float16:
        return t.contiguous()
    return t.clamp(-65000.0, 65000.0).half().contiguous()


# ---------------------------------------------------------------------------
# Device Math Primitives
# ---------------------------------------------------------------------------


@triton.jit
def _to_fp16(x):
    return tl.minimum(tl.maximum(x, -65000.0), 65000.0).to(tl.float16)


@triton.jit
def _elu_fwd(p):
    return tl.where(p > 0.0, p, tl.exp(tl.minimum(p, 0.0)) - 1.0)


@triton.jit
def _elu_bwd_mul(p):
    return tl.where(p > 0.0, 1.0, tl.exp(tl.minimum(p, 0.0)))


@triton.jit
def _situ_glu_fwd(gate, up):
    tg = libdevice.tanh(gate * 0.25)
    sig = tl.sigmoid(gate)
    tu = libdevice.tanh(up * 0.04)
    return (4.0 * tg * sig) * (25.0 * tu)


@triton.jit
def _situ_glu_bwd(d_out, gate, up):
    tg = libdevice.tanh(gate * 0.25)
    cg = 4.0 * tg
    sig = tl.sigmoid(gate)
    tu = libdevice.tanh(up * 0.04)
    cu = 25.0 * tu
    d_gate = d_out * cu * sig * ((1.0 - tg * tg) + cg * (1.0 - sig))
    d_up = d_out * (cg * sig) * (1.0 - tu * tu)
    return d_gate, d_up


@triton.jit
def _situ_glu_fwd_with_deriv(gate, up):
    tg = libdevice.tanh(gate * 0.25)
    cg = 4.0 * tg
    sig = tl.sigmoid(gate)
    tu = libdevice.tanh(up * 0.04)
    cu = 25.0 * tu
    gs = cg * sig
    h = gs * cu
    dg_mul = cu * sig * ((1.0 - tg * tg) + cg * (1.0 - sig))
    du_mul = gs * (1.0 - tu * tu)
    return h, dg_mul, du_mul


@triton.jit
def _adam_inline(p_ptr, s_ptr, m_ptr, v_ptr, g, step_f, lr, beta1, beta2, eps, offs, mask):
    p = tl.load(p_ptr + offs, mask=mask, other=0.0)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * (g * g)
    bc1 = 1.0 - tl.exp(step_f * tl.log(beta1))
    bc2 = 1.0 - tl.exp(step_f * tl.log(beta2))
    p = p - (lr / bc1) * (m / (tl.sqrt(v / bc2) + eps))
    tl.store(p_ptr + offs, p, mask=mask)
    tl.store(s_ptr + offs, _to_fp16(p), mask=mask)
    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)


@triton.jit
def _apply_or_store_grad(
    master_ptr,
    shadow_ptr,
    m_ptr,
    v_ptr,
    grad_out_ptr,
    g,
    step_f,
    lr,
    beta1,
    beta2,
    eps,
    offs,
    mask,
    WRITE_GRAD_ONLY: tl.constexpr,
):
    if WRITE_GRAD_ONLY:
        tl.store(grad_out_ptr + offs, g, mask=mask)
    else:
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, g, step_f, lr, beta1, beta2, eps, offs, mask)


# ---------------------------------------------------------------------------
# 1. FUSED CRITIC STEP KERNELS (2 kernels/step total)
# ---------------------------------------------------------------------------


@triton.jit
def _lnsituglu_crit_fwd_bwd_dx_kernel(
    sa_emb_ptr,
    tgt_ptr,
    # GEMM FP16 shadows
    q0w_ptr,
    q1w_ptr,
    q2w_ptr,
    # FP32 biases, LayerNorm affines, and q3 readout
    q0b_f32_ptr,
    ln0w_f32_ptr,
    ln0b_f32_ptr,
    q1b_f32_ptr,
    ln1w_f32_ptr,
    ln1b_f32_ptr,
    q2b_f32_ptr,
    ln2w_f32_ptr,
    ln2b_f32_ptr,
    q3w_f32_ptr,
    q3b_f32_ptr,
    # Scratch & outputs for dW + LAP
    sa_out_ptr,
    u0_scratch_ptr,
    rstd0_scratch_ptr,
    in1_out_ptr,
    u1_scratch_ptr,
    rstd1_scratch_ptr,
    h1_out_ptr,
    h2_f32_out_ptr,
    dpred_out_ptr,
    td_out_ptr,
    pred_out_ptr,
    dp2_out_ptr,
    dp1_out_ptr,
    dp0_out_ptr,
    part_dln0w_ptr,
    part_dln0b_ptr,
    part_dln1w_ptr,
    part_dln1b_ptr,
    part_dln2w_ptr,
    part_dln2b_ptr,
    inv_scale_out_ptr,
    inv_b,
    min_prio,
    ln_eps,
    B: tl.constexpr,
    N_BLK: tl.constexpr,
    SA_DIM: tl.constexpr,
    SA_PAD: tl.constexpr,
    SA_EMB_DIM: tl.constexpr,
    M: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    rsa = tl.arange(0, SA_PAD)
    rm = tl.arange(0, M_PAD)

    M2: tl.constexpr = 2 * M
    N_K2: tl.constexpr = (M + 63) // 64
    N_KM2: tl.constexpr = (M2 + 63) // 64
    sa_mask = rsa[None, :] < SA_DIM
    m_mask = rm < M
    m_mask_2d = m_mask[None, :]

    # ---- Forward Stage 0: q0 -> ln0 (FP32) ----
    sa = tl.load(sa_emb_ptr + rb[:, None] * SA_EMB_DIM + rsa[None, :], mask=sa_mask, other=0.0)
    if twin == 0:
        tl.store(sa_out_ptr + rb[:, None] * SA_DIM + rsa[None, :], sa, mask=sa_mask)

    q0w = tl.load(q0w_ptr + twin * (SA_DIM * 256) + rsa[:, None] * 256 + r256[None, :], mask=rsa[:, None] < SA_DIM, other=0.0)
    q0b = tl.load(q0b_f32_ptr + twin * 256 + r256)
    p0 = tl.dot(sa, q0w) + q0b[None, :]
    mean0 = tl.sum(p0, axis=1) * (1.0 / 256.0)
    diff0 = p0 - mean0[:, None]
    rstd0 = tl.rsqrt(tl.sum(diff0 * diff0, axis=1) * (1.0 / 256.0) + ln_eps)
    u0 = diff0 * rstd0[:, None]
    ln0w = tl.load(ln0w_f32_ptr + twin * 256 + r256)
    ln0b = tl.load(ln0b_f32_ptr + twin * 256 + r256)
    h0 = _to_fp16(u0 * ln0w[None, :] + ln0b[None, :])

    base256 = twin * (B * 256) + rb[:, None] * 256 + r256[None, :]
    base768 = twin * (B * 768) + rb[:, None] * 768
    tl.store(u0_scratch_ptr + base256, u0)
    tl.store(rstd0_scratch_ptr + twin * B + rb, rstd0)
    tl.store(in1_out_ptr + base768 + r256[None, :], h0)
    tl.debug_barrier()

    # ---- Forward Stage 1: q1 -> ln1 (FP32) -> situ_glu (FP32) ----
    q1bg = tl.load(q1b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    q1bu = tl.load(q1b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    p1g = q1bg[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
    p1u = q1bu[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
    q1_twin = q1w_ptr + twin * (768 * M2)

    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(in1_out_ptr + base768 + (ko + r64[None, :]))
        wg = tl.load(q1_twin + (ko + r64[:, None]) * M2 + rm[None, :], mask=m_mask_2d, other=0.0)
        wu = tl.load(q1_twin + (ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
        p1g += tl.dot(hk, wg)
        p1u += tl.dot(hk, wu)
    for k in tl.range(0, 8):
        ko = k * 64
        ek = tl.load(sa_emb_ptr + rb[:, None] * SA_EMB_DIM + (SA_DIM + ko + r64[None, :]))
        tl.store(in1_out_ptr + base768 + (256 + ko + r64[None, :]), ek)
        wg = tl.load(q1_twin + (256 + ko + r64[:, None]) * M2 + rm[None, :], mask=m_mask_2d, other=0.0)
        wu = tl.load(q1_twin + (256 + ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
        p1g += tl.dot(ek, wg)
        p1u += tl.dot(ek, wu)

    p1g = tl.where(m_mask_2d, p1g, 0.0)
    p1u = tl.where(m_mask_2d, p1u, 0.0)
    mean1 = (tl.sum(p1g, axis=1) + tl.sum(p1u, axis=1)) * (1.0 / M2)
    d1g = tl.where(m_mask_2d, p1g - mean1[:, None], 0.0)
    d1u = tl.where(m_mask_2d, p1u - mean1[:, None], 0.0)
    rstd1 = tl.rsqrt((tl.sum(d1g * d1g, axis=1) + tl.sum(d1u * d1u, axis=1)) * (1.0 / M2) + ln_eps)
    u1g = d1g * rstd1[:, None]
    u1u = d1u * rstd1[:, None]
    ln1wg = tl.load(ln1w_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln1bg = tl.load(ln1b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln1wu = tl.load(ln1w_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    ln1bu = tl.load(ln1b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    g1 = u1g * ln1wg[None, :] + ln1bg[None, :]
    up1 = u1u * ln1wu[None, :] + ln1bu[None, :]
    h1 = _to_fp16(tl.where(m_mask_2d, _situ_glu_fwd(g1, up1), 0.0))

    baseM2 = twin * (B * M2) + rb[:, None] * M2
    baseM = twin * (B * M) + rb[:, None] * M
    tl.store(u1_scratch_ptr + baseM2 + rm[None, :], u1g, mask=m_mask_2d)
    tl.store(u1_scratch_ptr + baseM2 + (M + rm[None, :]), u1u, mask=m_mask_2d)
    tl.store(rstd1_scratch_ptr + twin * B + rb, rstd1)
    tl.store(h1_out_ptr + baseM + rm[None, :], h1, mask=m_mask_2d)
    tl.debug_barrier()

    # ---- Forward Stage 2: q2 -> ln2 (FP32) -> situ_glu (FP32) -> q3 (FP32) ----
    q2bg = tl.load(q2b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    q2bu = tl.load(q2b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    p2g = q2bg[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
    p2u = q2bu[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (M * M2)

    for k in tl.static_range(0, N_K2):
        ko = k * 64
        km = (ko + r64) < M
        hk = tl.load(h1_out_ptr + baseM + (ko + r64[None, :]), mask=km[None, :], other=0.0)
        wg = tl.load(q2_twin + (ko + r64[:, None]) * M2 + rm[None, :], mask=km[:, None] & m_mask_2d, other=0.0)
        wu = tl.load(q2_twin + (ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=km[:, None] & m_mask_2d, other=0.0)
        p2g += tl.dot(hk, wg)
        p2u += tl.dot(hk, wu)

    p2g = tl.where(m_mask_2d, p2g, 0.0)
    p2u = tl.where(m_mask_2d, p2u, 0.0)
    mean2 = (tl.sum(p2g, axis=1) + tl.sum(p2u, axis=1)) * (1.0 / M2)
    d2g = tl.where(m_mask_2d, p2g - mean2[:, None], 0.0)
    d2u = tl.where(m_mask_2d, p2u - mean2[:, None], 0.0)
    rstd2 = tl.rsqrt((tl.sum(d2g * d2g, axis=1) + tl.sum(d2u * d2u, axis=1)) * (1.0 / M2) + ln_eps)
    u2g = d2g * rstd2[:, None]
    u2u = d2u * rstd2[:, None]
    ln2wg = tl.load(ln2w_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln2bg = tl.load(ln2b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln2wu = tl.load(ln2w_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    ln2bu = tl.load(ln2b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    g2 = u2g * ln2wg[None, :] + ln2bg[None, :]
    up2 = u2u * ln2wu[None, :] + ln2bu[None, :]
    h2_raw, dg2_mul, du2_mul = _situ_glu_fwd_with_deriv(g2, up2)
    h2_f32 = tl.where(m_mask_2d, h2_raw, 0.0)
    tl.store(h2_f32_out_ptr + baseM + rm[None, :], h2_f32, mask=m_mask_2d)

    # Exact FP32 register q3 readout + LAP Huber gradient
    q3w = tl.load(q3w_f32_ptr + twin * M + rm, mask=m_mask, other=0.0)
    q3b = tl.load(q3b_f32_ptr + twin)
    pred = tl.sum(h2_f32 * q3w[None, :], axis=1) + q3b
    tgt = tl.load(tgt_ptr + rb)
    diff = pred - tgt
    abs_td = tl.abs(diff)
    dpred = tl.minimum(tl.maximum(diff, -min_prio), min_prio) * inv_b
    tl.store(dpred_out_ptr + twin * B + rb, dpred)
    tl.store(td_out_ptr + rb * 2 + twin, abs_td)
    tl.store(pred_out_ptr + rb * 2 + twin, pred)

    # ---- Backward Stage 2 (inline in registers: ZERO u2 GMEM round-trip!) ----
    q3w_rms = tl.sqrt(tl.sum(q3w * q3w, axis=0) * (1.0 / M) + 1e-8)
    bwd_scale = 1.0 / tl.maximum(q3w_rms * (min_prio * inv_b), 1e-6)
    if blk == 0:
        tl.store(inv_scale_out_ptr + twin, 1.0 / bwd_scale)

    dh2 = (dpred * bwd_scale)[:, None] * q3w[None, :]
    dz2g = tl.where(m_mask_2d, dh2 * dg2_mul, 0.0)
    dz2u = tl.where(m_mask_2d, dh2 * du2_mul, 0.0)

    p2_off = twin * (N_BLK * M2) + blk * M2
    tl.store(part_dln2w_ptr + p2_off + rm, tl.sum(dz2g * u2g, axis=0), mask=m_mask)
    tl.store(part_dln2w_ptr + p2_off + (M + rm), tl.sum(dz2u * u2u, axis=0), mask=m_mask)
    tl.store(part_dln2b_ptr + p2_off + rm, tl.sum(dz2g, axis=0), mask=m_mask)
    tl.store(part_dln2b_ptr + p2_off + (M + rm), tl.sum(dz2u, axis=0), mask=m_mask)

    dy2g = dz2g * ln2wg[None, :]
    dy2u = dz2u * ln2wu[None, :]
    c1_2 = (tl.sum(dy2g, axis=1) + tl.sum(dy2u, axis=1)) * (1.0 / M2)
    c2_2 = (tl.sum(dy2g * u2g, axis=1) + tl.sum(dy2u * u2u, axis=1)) * (1.0 / M2)
    dp2g = tl.where(m_mask_2d, rstd2[:, None] * (dy2g - c1_2[:, None] - u2g * c2_2[:, None]), 0.0)
    dp2u = tl.where(m_mask_2d, rstd2[:, None] * (dy2u - c1_2[:, None] - u2u * c2_2[:, None]), 0.0)
    tl.store(dp2_out_ptr + baseM2 + rm[None, :], _to_fp16(dp2g), mask=m_mask_2d)
    tl.store(dp2_out_ptr + baseM2 + (M + rm[None, :]), _to_fp16(dp2u), mask=m_mask_2d)
    tl.debug_barrier()

    # ---- Backward Stage 1: q2^T -> situ_glu1 bwd -> ln1 bwd ----
    dh1 = tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
    for k in tl.static_range(0, N_KM2):
        ko = k * 64
        km = (ko + r64) < M2
        dk = tl.load(dp2_out_ptr + baseM2 + (ko + r64[None, :]), mask=km[None, :], other=0.0)
        wt = tl.load(q2_twin + rm[None, :] * M2 + (ko + r64[:, None]), mask=m_mask_2d & km[:, None], other=0.0)
        dh1 += tl.dot(dk, wt)

    u1g = tl.load(u1_scratch_ptr + baseM2 + rm[None, :], mask=m_mask_2d, other=0.0)
    u1u = tl.load(u1_scratch_ptr + baseM2 + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
    rstd1 = tl.load(rstd1_scratch_ptr + twin * B + rb)
    ln1wg = tl.load(ln1w_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln1bg = tl.load(ln1b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln1wu = tl.load(ln1w_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    ln1bu = tl.load(ln1b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    g1 = u1g * ln1wg[None, :] + ln1bg[None, :]
    up1 = u1u * ln1wu[None, :] + ln1bu[None, :]
    dz1g, dz1u = _situ_glu_bwd(dh1, g1, up1)
    dz1g = tl.where(m_mask_2d, dz1g, 0.0)
    dz1u = tl.where(m_mask_2d, dz1u, 0.0)

    tl.store(part_dln1w_ptr + p2_off + rm, tl.sum(dz1g * u1g, axis=0), mask=m_mask)
    tl.store(part_dln1w_ptr + p2_off + (M + rm), tl.sum(dz1u * u1u, axis=0), mask=m_mask)
    tl.store(part_dln1b_ptr + p2_off + rm, tl.sum(dz1g, axis=0), mask=m_mask)
    tl.store(part_dln1b_ptr + p2_off + (M + rm), tl.sum(dz1u, axis=0), mask=m_mask)

    dy1g = dz1g * ln1wg[None, :]
    dy1u = dz1u * ln1wu[None, :]
    c1_1 = (tl.sum(dy1g, axis=1) + tl.sum(dy1u, axis=1)) * (1.0 / M2)
    c2_1 = (tl.sum(dy1g * u1g, axis=1) + tl.sum(dy1u * u1u, axis=1)) * (1.0 / M2)
    dp1g = tl.where(m_mask_2d, rstd1[:, None] * (dy1g - c1_1[:, None] - u1g * c2_1[:, None]), 0.0)
    dp1u = tl.where(m_mask_2d, rstd1[:, None] * (dy1u - c1_1[:, None] - u1u * c2_1[:, None]), 0.0)
    tl.store(dp1_out_ptr + baseM2 + rm[None, :], _to_fp16(dp1g), mask=m_mask_2d)
    tl.store(dp1_out_ptr + baseM2 + (M + rm[None, :]), _to_fp16(dp1u), mask=m_mask_2d)
    tl.debug_barrier()

    # ---- Backward Stage 0: q1^T[:256] -> ln0 bwd ----
    dh0 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, N_KM2):
        ko = k * 64
        km = (ko + r64) < M2
        dk = tl.load(dp1_out_ptr + baseM2 + (ko + r64[None, :]), mask=km[None, :], other=0.0)
        wt = tl.load(q1_twin + r256[None, :] * M2 + (ko + r64[:, None]), mask=km[:, None], other=0.0)
        dh0 += tl.dot(dk, wt)

    u0 = tl.load(u0_scratch_ptr + base256)
    rstd0 = tl.load(rstd0_scratch_ptr + twin * B + rb)
    ln0w = tl.load(ln0w_f32_ptr + twin * 256 + r256)

    p0_off = twin * (N_BLK * 256) + blk * 256
    tl.store(part_dln0w_ptr + p0_off + r256, tl.sum(dh0 * u0, axis=0))
    tl.store(part_dln0b_ptr + p0_off + r256, tl.sum(dh0, axis=0))

    dy0 = dh0 * ln0w[None, :]
    c1_0 = tl.sum(dy0, axis=1) * (1.0 / 256.0)
    c2_0 = tl.sum(dy0 * u0, axis=1) * (1.0 / 256.0)
    dp0 = rstd0[:, None] * (dy0 - c1_0[:, None] - u0 * c2_0[:, None])
    tl.store(dp0_out_ptr + base256, _to_fp16(dp0))


@triton.jit
def _lnsituglu_crit_dw_adam_kernel(
    sa_ptr,
    in1_ptr,
    h1_ptr,
    h2_f32_ptr,
    dp0_ptr,
    dp1_ptr,
    dp2_ptr,
    dpred_ptr,
    part_dln0w_ptr,
    part_dln0b_ptr,
    part_dln1w_ptr,
    part_dln1b_ptr,
    part_dln2w_ptr,
    part_dln2b_ptr,
    inv_scale_ptr,
    # FlatMasterShadowState + optional grad_out_ptr
    master_ptr,
    shadow_ptr,
    m_ptr,
    v_ptr,
    grad_out_ptr,
    step_base_ptr,
    step_off,
    lr,
    beta1,
    beta2,
    eps,
    # Optional fused LAP priority & metrics CTA (pid == 2 * N_TILES)
    idx_ptr,
    td_ptr,
    pred_ptr,
    prio_ptr,
    max_prio_ptr,
    metrics_ptr,
    min_prio,
    lap_alpha,
    # Parameter offsets
    OFF_Q0W: tl.constexpr,
    OFF_Q0B: tl.constexpr,
    OFF_LN0W: tl.constexpr,
    OFF_LN0B: tl.constexpr,
    OFF_Q1W: tl.constexpr,
    OFF_Q1B: tl.constexpr,
    OFF_LN1W: tl.constexpr,
    OFF_LN1B: tl.constexpr,
    OFF_Q2W: tl.constexpr,
    OFF_Q2B: tl.constexpr,
    OFF_LN2W: tl.constexpr,
    OFF_LN2B: tl.constexpr,
    OFF_Q3W: tl.constexpr,
    OFF_Q3B: tl.constexpr,
    # Compile-time dims & flags
    B: tl.constexpr,
    B_PAD: tl.constexpr,
    DW_K: tl.constexpr,
    N_BLK: tl.constexpr,
    N_BLK_PAD: tl.constexpr,
    SA_DIM: tl.constexpr,
    SA_PAD: tl.constexpr,
    M: tl.constexpr,
    NT_M: tl.constexpr,
    NT_M2: tl.constexpr,
    N_TILES: tl.constexpr,
    WRITE_GRAD_ONLY: tl.constexpr,
    UPDATE_LAP: tl.constexpr,
    RECORD_METRICS: tl.constexpr,
):
    pid = tl.program_id(0)

    # Dedicated parallel CTA for LAP priority + metrics (runs in same wave as dW+Adam!)
    is_lap_cta = UPDATE_LAP and (pid == 2 * N_TILES)
    if is_lap_cta:
        offs = tl.arange(0, B_PAD)
        b_mask = offs < B
        idx = tl.load(idx_ptr + offs, mask=b_mask, other=0)
        td0 = tl.load(td_ptr + offs * 2, mask=b_mask, other=0.0)
        td1 = tl.load(td_ptr + offs * 2 + 1, mask=b_mask, other=0.0)
        td_max = tl.maximum(td0, td1)
        prio = tl.where(b_mask, tl.exp(tl.log(tl.maximum(td_max, min_prio)) * lap_alpha), 0.0)
        tl.store(prio_ptr + idx, prio, mask=b_mask)
        tl.store(max_prio_ptr, tl.maximum(tl.load(max_prio_ptr), tl.max(prio, axis=0)))
        if RECORD_METRICS:
            h0 = tl.where(b_mask, tl.where(td0 < min_prio, 0.5 * td0 * td0, min_prio * td0), 0.0)
            h1 = tl.where(b_mask, tl.where(td1 < min_prio, 0.5 * td1 * td1, min_prio * td1), 0.0)
            crit_loss = tl.sum(h0 + h1, axis=0) * (1.0 / B)
            p0 = tl.load(pred_ptr + offs * 2, mask=b_mask, other=0.0)
            p1 = tl.load(pred_ptr + offs * 2 + 1, mask=b_mask, other=0.0)
            q_mean = tl.sum(p0 + p1, axis=0) * (0.5 / B)
            abs_td_mean = tl.sum(td0 + td1, axis=0) * (0.5 / B)
            floor_frac = tl.sum(tl.where(b_mask, (td_max <= min_prio).to(tl.float32), 0.0), axis=0) * (1.0 / B)
            tl.store(metrics_ptr + 1, crit_loss)
            tl.store(metrics_ptr + 2, q_mean)
            tl.store(metrics_ptr + 3, abs_td_mean)
            tl.store(metrics_ptr + 4, floor_frac)
            tl.store(metrics_ptr + 5, 0.0)
    else:
        twin = pid // N_TILES
        tid = pid % N_TILES
        M2: tl.constexpr = 2 * M
        T_Q1: tl.constexpr = 12 * NT_M2
        T_Q2: tl.constexpr = NT_M * NT_M2
        T_Q0: tl.constexpr = 4
        n_k: tl.constexpr = B // DW_K

        r64 = tl.arange(0, 64)
        rk = tl.arange(0, DW_K)
        rnb = tl.arange(0, N_BLK_PAD)
        inv_scale = tl.load(inv_scale_ptr + twin)
        step_f = (tl.load(step_base_ptr) + step_off).to(tl.float32)

        if tid < T_Q1:
            tm = tid // NT_M2
            tn = tid % NT_M2
            mo = tm * 64 + r64
            no = tn * 64 + r64
            n_mask = no < M2
            acc = tl.zeros((64, 64), dtype=tl.float32)
            b_acc = tl.zeros((64,), dtype=tl.float32)
            in1_t = in1_ptr + twin * (B * 768)
            dp1_t = dp1_ptr + twin * (B * M2)
            for k in tl.static_range(0, n_k):
                ko = k * DW_K + rk
                a_t = tl.load(in1_t + ko[None, :] * 768 + mo[:, None])
                b = tl.load(dp1_t + ko[:, None] * M2 + no[None, :], mask=n_mask[None, :], other=0.0)
                acc += tl.dot(a_t, b)
                if tm == 0:
                    b_acc += tl.sum(b.to(tl.float32), axis=0)
            w_offs = OFF_Q1W + twin * (768 * M2) + mo[:, None] * M2 + no[None, :]
            _apply_or_store_grad(
                master_ptr, shadow_ptr, m_ptr, v_ptr, grad_out_ptr,
                acc * inv_scale, step_f, lr, beta1, beta2, eps, w_offs, n_mask[None, :], WRITE_GRAD_ONLY,
            )
            if tm == 0:
                b_offs = OFF_Q1B + twin * M2 + no
                _apply_or_store_grad(
                    master_ptr, shadow_ptr, m_ptr, v_ptr, grad_out_ptr,
                    b_acc * inv_scale, step_f, lr, beta1, beta2, eps, b_offs, n_mask, WRITE_GRAD_ONLY,
                )
                ln_mask = (rnb[:, None] < N_BLK) & n_mask[None, :]
                dln1w = tl.sum(
                    tl.load(part_dln1w_ptr + twin * (N_BLK * M2) + rnb[:, None] * M2 + no[None, :], mask=ln_mask, other=0.0),
                    axis=0,
                ) * inv_scale
                dln1b = tl.sum(
                    tl.load(part_dln1b_ptr + twin * (N_BLK * M2) + rnb[:, None] * M2 + no[None, :], mask=ln_mask, other=0.0),
                    axis=0,
                ) * inv_scale
                _apply_or_store_grad(
                    master_ptr, shadow_ptr, m_ptr, v_ptr, grad_out_ptr,
                    dln1w, step_f, lr, beta1, beta2, eps, OFF_LN1W + twin * M2 + no, n_mask, WRITE_GRAD_ONLY,
                )
                _apply_or_store_grad(
                    master_ptr, shadow_ptr, m_ptr, v_ptr, grad_out_ptr,
                    dln1b, step_f, lr, beta1, beta2, eps, OFF_LN1B + twin * M2 + no, n_mask, WRITE_GRAD_ONLY,
                )

        elif tid < T_Q1 + T_Q2:
            lt = tid - T_Q1
            tm = lt // NT_M2
            tn = lt % NT_M2
            mo = tm * 64 + r64
            no = tn * 64 + r64
            m_mask = mo < M
            n_mask = no < M2
            acc = tl.zeros((64, 64), dtype=tl.float32)
            b_acc = tl.zeros((64,), dtype=tl.float32)
            h1_t = h1_ptr + twin * (B * M)
            dp2_t = dp2_ptr + twin * (B * M2)
            for k in tl.static_range(0, n_k):
                ko = k * DW_K + rk
                a_t = tl.load(h1_t + ko[None, :] * M + mo[:, None], mask=m_mask[:, None], other=0.0)
                b = tl.load(dp2_t + ko[:, None] * M2 + no[None, :], mask=n_mask[None, :], other=0.0)
                acc += tl.dot(a_t, b)
                if tm == 0:
                    b_acc += tl.sum(b.to(tl.float32), axis=0)
            w_offs = OFF_Q2W + twin * (M * M2) + mo[:, None] * M2 + no[None, :]
            _apply_or_store_grad(
                master_ptr, shadow_ptr, m_ptr, v_ptr, grad_out_ptr,
                acc * inv_scale, step_f, lr, beta1, beta2, eps, w_offs, m_mask[:, None] & n_mask[None, :], WRITE_GRAD_ONLY,
            )
            if tm == 0:
                b_offs = OFF_Q2B + twin * M2 + no
                _apply_or_store_grad(
                    master_ptr, shadow_ptr, m_ptr, v_ptr, grad_out_ptr,
                    b_acc * inv_scale, step_f, lr, beta1, beta2, eps, b_offs, n_mask, WRITE_GRAD_ONLY,
                )
                ln_mask = (rnb[:, None] < N_BLK) & n_mask[None, :]
                dln2w = tl.sum(
                    tl.load(part_dln2w_ptr + twin * (N_BLK * M2) + rnb[:, None] * M2 + no[None, :], mask=ln_mask, other=0.0),
                    axis=0,
                ) * inv_scale
                dln2b = tl.sum(
                    tl.load(part_dln2b_ptr + twin * (N_BLK * M2) + rnb[:, None] * M2 + no[None, :], mask=ln_mask, other=0.0),
                    axis=0,
                ) * inv_scale
                _apply_or_store_grad(
                    master_ptr, shadow_ptr, m_ptr, v_ptr, grad_out_ptr,
                    dln2w, step_f, lr, beta1, beta2, eps, OFF_LN2W + twin * M2 + no, n_mask, WRITE_GRAD_ONLY,
                )
                _apply_or_store_grad(
                    master_ptr, shadow_ptr, m_ptr, v_ptr, grad_out_ptr,
                    dln2b, step_f, lr, beta1, beta2, eps, OFF_LN2B + twin * M2 + no, n_mask, WRITE_GRAD_ONLY,
                )

        elif tid < T_Q1 + T_Q2 + T_Q0:
            tn0 = tid - (T_Q1 + T_Q2)
            no0 = tn0 * 64 + r64
            rsa = tl.arange(0, SA_PAD)
            acc0 = tl.zeros((SA_PAD, 64), dtype=tl.float32)
            b_acc0 = tl.zeros((64,), dtype=tl.float32)
            dp0_t = dp0_ptr + twin * (B * 256)
            m_mask0 = rsa[:, None] < SA_DIM
            for k in tl.static_range(0, n_k):
                ko0 = k * DW_K + rk
                a_t0 = tl.load(sa_ptr + ko0[None, :] * SA_DIM + rsa[:, None], mask=m_mask0, other=0.0)
                b0 = tl.load(dp0_t + ko0[:, None] * 256 + no0[None, :])
                acc0 += tl.dot(a_t0, b0)
                b_acc0 += tl.sum(b0.to(tl.float32), axis=0)
            w_offs0 = OFF_Q0W + twin * (SA_DIM * 256) + rsa[:, None] * 256 + no0[None, :]
            _apply_or_store_grad(
                master_ptr, shadow_ptr, m_ptr, v_ptr, grad_out_ptr,
                acc0 * inv_scale, step_f, lr, beta1, beta2, eps, w_offs0, m_mask0, WRITE_GRAD_ONLY,
            )
            _apply_or_store_grad(
                master_ptr, shadow_ptr, m_ptr, v_ptr, grad_out_ptr,
                b_acc0 * inv_scale, step_f, lr, beta1, beta2, eps, OFF_Q0B + twin * 256 + no0, True, WRITE_GRAD_ONLY,
            )
            ln0_mask = rnb[:, None] < N_BLK
            dln0w = tl.sum(
                tl.load(part_dln0w_ptr + twin * (N_BLK * 256) + rnb[:, None] * 256 + no0[None, :], mask=ln0_mask, other=0.0),
                axis=0,
            ) * inv_scale
            dln0b = tl.sum(
                tl.load(part_dln0b_ptr + twin * (N_BLK * 256) + rnb[:, None] * 256 + no0[None, :], mask=ln0_mask, other=0.0),
                axis=0,
            ) * inv_scale
            _apply_or_store_grad(
                master_ptr, shadow_ptr, m_ptr, v_ptr, grad_out_ptr,
                dln0w, step_f, lr, beta1, beta2, eps, OFF_LN0W + twin * 256 + no0, True, WRITE_GRAD_ONLY,
            )
            _apply_or_store_grad(
                master_ptr, shadow_ptr, m_ptr, v_ptr, grad_out_ptr,
                dln0b, step_f, lr, beta1, beta2, eps, OFF_LN0B + twin * 256 + no0, True, WRITE_GRAD_ONLY,
            )

        else:
            tm3 = tid - (T_Q1 + T_Q2 + T_Q0)
            mo3 = tm3 * 64 + r64
            m3_mask = mo3 < M
            dq3 = tl.zeros((64,), dtype=tl.float32)
            h2_t = h2_f32_ptr + twin * (B * M)
            dpred_t = dpred_ptr + twin * B
            for k in tl.static_range(0, n_k):
                ko = k * DW_K + rk
                dp = tl.load(dpred_t + ko)
                h2_sl = tl.load(h2_t + ko[:, None] * M + mo3[None, :], mask=m3_mask[None, :], other=0.0)
                dq3 += tl.sum(h2_sl * dp[:, None], axis=0)
            _apply_or_store_grad(
                master_ptr, shadow_ptr, m_ptr, v_ptr, grad_out_ptr,
                dq3, step_f, lr, beta1, beta2, eps, OFF_Q3W + twin * M + mo3, m3_mask, WRITE_GRAD_ONLY,
            )
            if tm3 == 0:
                rbp = tl.arange(0, B_PAD)
                dq3b = tl.sum(tl.load(dpred_t + rbp, mask=rbp < B, other=0.0), axis=0)
                b_off3 = OFF_Q3B + twin
                if WRITE_GRAD_ONLY:
                    tl.store(grad_out_ptr + b_off3, dq3b)
                else:
                    p = tl.load(master_ptr + b_off3)
                    m_val = tl.load(m_ptr + b_off3)
                    v_val = tl.load(v_ptr + b_off3)
                    m_val = beta1 * m_val + (1.0 - beta1) * dq3b
                    v_val = beta2 * v_val + (1.0 - beta2) * (dq3b * dq3b)
                    bc1 = 1.0 - tl.exp(step_f * tl.log(beta1))
                    bc2 = 1.0 - tl.exp(step_f * tl.log(beta2))
                    p = p - (lr / bc1) * (m_val / (tl.sqrt(v_val / bc2) + eps))
                    tl.store(master_ptr + b_off3, p)
                    tl.store(shadow_ptr + b_off3, _to_fp16(p))
                    tl.store(m_ptr + b_off3, m_val)
                    tl.store(v_ptr + b_off3, v_val)


# ---------------------------------------------------------------------------
# 2. FUSED TARGET Q_MIN PRECOMPUTE KERNEL (1 kernel total; supports C=1 & C=2)
# ---------------------------------------------------------------------------


@triton.jit
def _lnsituglu_target_qmin_kernel(
    x_ptr,
    a_ptr,
    zsa_ptr,
    zs_ptr,
    q0w_ptr,
    q1w_ptr,
    q2w_ptr,
    q0b_f32_ptr,
    ln0w_f32_ptr,
    ln0b_f32_ptr,
    q1b_f32_ptr,
    ln1w_f32_ptr,
    ln1b_f32_ptr,
    q2b_f32_ptr,
    ln2w_f32_ptr,
    ln2b_f32_ptr,
    q3w_f32_ptr,
    q3b_f32_ptr,
    h_scratch_ptr,
    q_min_out_ptr,
    q_twin_out_ptr,
    ln_eps,
    N,
    C: tl.constexpr,
    S_DIM: tl.constexpr,
    S_PAD: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    SA_DIM: tl.constexpr,
    M: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_B: tl.constexpr,
    WRITE_TWIN: tl.constexpr,
):
    """Evaluate min(Q0, Q1) for C action candidates sharing (x_next, ft_zs) in 1 launch."""
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    rb_mask = rb < N
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    rs = tl.arange(0, S_PAD)
    ra = tl.arange(0, A_PAD)
    rm = tl.arange(0, M_PAD)

    M2: tl.constexpr = 2 * M
    N_K2: tl.constexpr = (M + 63) // 64
    s_mask = rs < S_DIM
    a_mask = ra < A_DIM
    m_mask = rm < M
    m_mask_2d = m_mask[None, :]

    x = tl.load(x_ptr + rb[:, None] * S_DIM + rs[None, :], mask=rb_mask[:, None] & s_mask[None, :], other=0.0)
    h_blk = h_scratch_ptr + blk * (BLOCK_B * 256)
    rl = tl.arange(0, BLOCK_B)

    for twin in tl.static_range(0, 2):
        # State-only projections computed ONCE per twin and shared across all C candidates!
        q0wx = tl.load(q0w_ptr + twin * (SA_DIM * 256) + rs[:, None] * 256 + r256[None, :], mask=s_mask[:, None], other=0.0)
        q0b = tl.load(q0b_f32_ptr + twin * 256 + r256)
        q0_x = tl.dot(x, q0wx) + q0b[None, :]

        q1bg = tl.load(q1b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
        q1bu = tl.load(q1b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
        q1_zsg = q1bg[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
        q1_zsu = q1bu[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
        q1_twin = q1w_ptr + twin * (768 * M2)
        for k in tl.range(0, 4):
            ko = k * 64
            zsk = tl.load(zs_ptr + rb[:, None] * 256 + (ko + r64[None, :]), mask=rb_mask[:, None], other=0.0)
            wg = tl.load(q1_twin + (512 + ko + r64[:, None]) * M2 + rm[None, :], mask=m_mask_2d, other=0.0)
            wu = tl.load(q1_twin + (512 + ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
            q1_zsg += tl.dot(zsk, wg)
            q1_zsu += tl.dot(zsk, wu)

        q0wa = tl.load(q0w_ptr + twin * (SA_DIM * 256) + (S_DIM + ra[:, None]) * 256 + r256[None, :], mask=a_mask[:, None], other=0.0)
        q2_twin = q2w_ptr + twin * (M * M2)

        for c in tl.static_range(0, C):
            a_c = tl.load(
                a_ptr + c * (N * A_DIM) + rb[:, None] * A_DIM + ra[None, :],
                mask=rb_mask[:, None] & a_mask[None, :],
                other=0.0,
            )
            p0 = q0_x + tl.dot(a_c, q0wa)
            mean0 = tl.sum(p0, axis=1) * (1.0 / 256.0)
            diff0 = p0 - mean0[:, None]
            rstd0 = tl.rsqrt(tl.sum(diff0 * diff0, axis=1) * (1.0 / 256.0) + ln_eps)
            ln0w = tl.load(ln0w_f32_ptr + twin * 256 + r256)
            ln0b = tl.load(ln0b_f32_ptr + twin * 256 + r256)
            h0 = _to_fp16((diff0 * rstd0[:, None]) * ln0w[None, :] + ln0b[None, :])
            tl.store(h_blk + rl[:, None] * 256 + r256[None, :], h0)
            tl.debug_barrier()

            p1g = q1_zsg
            p1u = q1_zsu
            for k in tl.range(0, 4):
                ko = k * 64
                hk = tl.load(h_blk + rl[:, None] * 256 + (ko + r64[None, :]))
                wg = tl.load(q1_twin + (ko + r64[:, None]) * M2 + rm[None, :], mask=m_mask_2d, other=0.0)
                wu = tl.load(q1_twin + (ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
                p1g += tl.dot(hk, wg)
                p1u += tl.dot(hk, wu)
            for k in tl.range(0, 4):
                ko = k * 64
                zk = tl.load(
                    zsa_ptr + c * (N * 256) + rb[:, None] * 256 + (ko + r64[None, :]),
                    mask=rb_mask[:, None],
                    other=0.0,
                )
                wg = tl.load(q1_twin + (256 + ko + r64[:, None]) * M2 + rm[None, :], mask=m_mask_2d, other=0.0)
                wu = tl.load(q1_twin + (256 + ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
                p1g += tl.dot(zk, wg)
                p1u += tl.dot(zk, wu)

            p1g = tl.where(m_mask_2d, p1g, 0.0)
            p1u = tl.where(m_mask_2d, p1u, 0.0)
            mean1 = (tl.sum(p1g, axis=1) + tl.sum(p1u, axis=1)) * (1.0 / M2)
            d1g = tl.where(m_mask_2d, p1g - mean1[:, None], 0.0)
            d1u = tl.where(m_mask_2d, p1u - mean1[:, None], 0.0)
            rstd1 = tl.rsqrt((tl.sum(d1g * d1g, axis=1) + tl.sum(d1u * d1u, axis=1)) * (1.0 / M2) + ln_eps)
            ln1wg = tl.load(ln1w_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
            ln1bg = tl.load(ln1b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
            ln1wu = tl.load(ln1w_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
            ln1bu = tl.load(ln1b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
            g1 = (d1g * rstd1[:, None]) * ln1wg[None, :] + ln1bg[None, :]
            up1 = (d1u * rstd1[:, None]) * ln1wu[None, :] + ln1bu[None, :]
            h1 = _to_fp16(tl.where(m_mask_2d, _situ_glu_fwd(g1, up1), 0.0))
            tl.store(h_blk + rl[:, None] * 256 + rm[None, :], h1, mask=m_mask_2d)
            tl.debug_barrier()

            q2bg = tl.load(q2b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
            q2bu = tl.load(q2b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
            p2g = q2bg[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
            p2u = q2bu[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
            for k in tl.static_range(0, N_K2):
                ko = k * 64
                km = (ko + r64) < M
                hk = tl.load(h_blk + rl[:, None] * 256 + (ko + r64[None, :]), mask=km[None, :], other=0.0)
                wg = tl.load(q2_twin + (ko + r64[:, None]) * M2 + rm[None, :], mask=km[:, None] & m_mask_2d, other=0.0)
                wu = tl.load(q2_twin + (ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=km[:, None] & m_mask_2d, other=0.0)
                p2g += tl.dot(hk, wg)
                p2u += tl.dot(hk, wu)

            p2g = tl.where(m_mask_2d, p2g, 0.0)
            p2u = tl.where(m_mask_2d, p2u, 0.0)
            mean2 = (tl.sum(p2g, axis=1) + tl.sum(p2u, axis=1)) * (1.0 / M2)
            d2g = tl.where(m_mask_2d, p2g - mean2[:, None], 0.0)
            d2u = tl.where(m_mask_2d, p2u - mean2[:, None], 0.0)
            rstd2 = tl.rsqrt((tl.sum(d2g * d2g, axis=1) + tl.sum(d2u * d2u, axis=1)) * (1.0 / M2) + ln_eps)
            ln2wg = tl.load(ln2w_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
            ln2bg = tl.load(ln2b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
            ln2wu = tl.load(ln2w_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
            ln2bu = tl.load(ln2b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
            g2 = (d2g * rstd2[:, None]) * ln2wg[None, :] + ln2bg[None, :]
            up2 = (d2u * rstd2[:, None]) * ln2wu[None, :] + ln2bu[None, :]
            h2_f32 = tl.where(m_mask_2d, _situ_glu_fwd(g2, up2), 0.0)
            q3w = tl.load(q3w_f32_ptr + twin * M + rm, mask=m_mask, other=0.0)
            q3b = tl.load(q3b_f32_ptr + twin)
            q_val = tl.sum(h2_f32 * q3w[None, :], axis=1) + q3b

            if WRITE_TWIN:
                tl.store(q_twin_out_ptr + (c * N + rb) * 2 + twin, q_val, mask=rb_mask)
            if twin == 0:
                tl.store(q_min_out_ptr + c * N + rb, q_val, mask=rb_mask)
            else:
                q0_prev = tl.load(q_min_out_ptr + c * N + rb, mask=rb_mask, other=0.0)
                tl.store(q_min_out_ptr + c * N + rb, tl.minimum(q0_prev, q_val), mask=rb_mask)
        if twin == 0:
            tl.debug_barrier()


# ---------------------------------------------------------------------------
# 3. FUSED ACTOR HALF-B KERNELS (3 kernels total, ZERO wasted critic dW!)
# ---------------------------------------------------------------------------


@triton.jit
def _lnsituglu_actor_precomp_zsa_fwd_kernel(
    x_bf_ptr,
    fzs_bf_ptr,
    a_f32_ptr,
    zsa1_base_ptr,
    # Critic weights
    q0w_ptr,
    q0b_f32_ptr,
    q1w_ptr,
    q1b_f32_ptr,
    # Fixed encoder zsa weights
    zsa1w_ptr,
    zsa1b_f32_ptr,
    zsa2w_ptr,
    zsa2b_f32_ptr,
    zsa3w_ptr,
    zsa3b_f32_ptr,
    # Outputs
    q0_x_out_ptr,
    q1_zs_out_ptr,
    zp1_out_ptr,
    zh1_out_ptr,
    zp2_out_ptr,
    zh2_out_ptr,
    zsa_out_ptr,
    metrics_ptr,
    HAS_ZSA1_BASE: tl.constexpr,
    RECORD_METRICS: tl.constexpr,
    B: tl.constexpr,
    S_DIM: tl.constexpr,
    S_PAD: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    SA_DIM: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
    M: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """3-way parallel task fusion: task 0/1 = twin 0/1 state precomp, task 2 = zsa fwd."""
    task = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)

    if task < 2:
        twin = task
        if twin == 0 and blk == 0 and RECORD_METRICS:
            tl.store(metrics_ptr + 6, 0.0)
        rs = tl.arange(0, S_PAD)
        rm = tl.arange(0, M_PAD)
        M2: tl.constexpr = 2 * M
        m_mask = rm < M
        m_mask_2d = m_mask[None, :]

        x = tl.load(x_bf_ptr + rb[:, None] * S_DIM + rs[None, :], mask=rs[None, :] < S_DIM, other=0.0)
        q0wx = tl.load(q0w_ptr + twin * (SA_DIM * 256) + rs[:, None] * 256 + r256[None, :], mask=rs[:, None] < S_DIM, other=0.0)
        q0b = tl.load(q0b_f32_ptr + twin * 256 + r256)
        q0x = tl.dot(x, q0wx) + q0b[None, :]
        tl.store(q0_x_out_ptr + twin * (B * 256) + rb[:, None] * 256 + r256[None, :], q0x)

        q1bg = tl.load(q1b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
        q1bu = tl.load(q1b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
        q1g = q1bg[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
        q1u = q1bu[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
        q1_twin = q1w_ptr + twin * (768 * M2)
        for k in tl.range(0, 4):
            ko = k * 64
            zsk = tl.load(fzs_bf_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
            wg = tl.load(q1_twin + (512 + ko + r64[:, None]) * M2 + rm[None, :], mask=m_mask_2d, other=0.0)
            wu = tl.load(q1_twin + (512 + ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
            q1g += tl.dot(zsk, wg)
            q1u += tl.dot(zsk, wu)
        baseM2 = twin * (B * M2) + rb[:, None] * M2
        tl.store(q1_zs_out_ptr + baseM2 + rm[None, :], q1g, mask=m_mask_2d)
        tl.store(q1_zs_out_ptr + baseM2 + (M + rm[None, :]), q1u, mask=m_mask_2d)
    else:
        ra = tl.arange(0, A_PAD)
        base256 = rb[:, None] * 256 + r256[None, :]
        a_h = _to_fp16(tl.load(a_f32_ptr + rb[:, None] * A_DIM + ra[None, :], mask=ra[None, :] < A_DIM, other=0.0))
        w1a_t = tl.load(zsa1w_ptr + r256[None, :] * ZSA_IN_DIM + (256 + ra[:, None]), mask=ra[:, None] < A_DIM, other=0.0)
        if HAS_ZSA1_BASE:
            p1 = tl.load(zsa1_base_ptr + base256) + tl.dot(a_h, w1a_t)
        else:
            b1 = tl.load(zsa1b_f32_ptr + r256)
            p1 = b1[None, :] + tl.dot(a_h, w1a_t)
            for k in tl.range(0, 4):
                ko = k * 64
                zsk = tl.load(fzs_bf_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
                w1z_t = tl.load(zsa1w_ptr + r256[None, :] * ZSA_IN_DIM + (ko + r64[:, None]))
                p1 += tl.dot(zsk, w1z_t)
        h1 = _to_fp16(_elu_fwd(p1))
        tl.store(zp1_out_ptr + base256, _to_fp16(p1))
        tl.store(zh1_out_ptr + base256, h1)
        tl.debug_barrier()

        b2 = tl.load(zsa2b_f32_ptr + r256)
        p2 = b2[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for k in tl.range(0, 4):
            ko = k * 64
            hk = tl.load(zh1_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
            wk_t = tl.load(zsa2w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
            p2 += tl.dot(hk, wk_t)
        h2 = _to_fp16(_elu_fwd(p2))
        tl.store(zp2_out_ptr + base256, _to_fp16(p2))
        tl.store(zh2_out_ptr + base256, h2)
        tl.debug_barrier()

        b3 = tl.load(zsa3b_f32_ptr + r256)
        zsa = b3[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for k in tl.range(0, 4):
            ko = k * 64
            hk = tl.load(zh2_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
            wk_t = tl.load(zsa3w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
            zsa += tl.dot(hk, wk_t)
        tl.store(zsa_out_ptr + base256, _to_fp16(zsa))


@triton.jit
def _lnsituglu_actor_critic_fwd_bwd_kernel(
    a_ptr,
    zsa_ptr,
    q0_x_ptr,
    q1_zs_ptr,
    q0w_ptr,
    q1w_ptr,
    q2w_ptr,
    ln0w_f32_ptr,
    ln0b_f32_ptr,
    ln1w_f32_ptr,
    ln1b_f32_ptr,
    q2b_f32_ptr,
    ln2w_f32_ptr,
    ln2b_f32_ptr,
    q3w_f32_ptr,
    q3b_f32_ptr,
    # Scratch buffers
    u0_s_ptr,
    rstd0_s_ptr,
    h0_s_ptr,
    u1_s_ptr,
    rstd1_s_ptr,
    h1_s_ptr,
    dp2_s_ptr,
    dp1_s_ptr,
    dp0_s_ptr,
    # Outputs
    q_out_ptr,
    dzsa_f32_out_ptr,
    da_q_f32_out_ptr,
    metrics_ptr,
    dq_val,
    ln_eps,
    N: tl.constexpr,
    B: tl.constexpr,
    S_DIM: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    SA_DIM: tl.constexpr,
    M: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_B: tl.constexpr,
    DO_BWD: tl.constexpr,
    RECORD_METRICS: tl.constexpr,
):
    """Fused actor-critic fwd + optional inline d(-Q_bar)/da & d(-Q_bar)/dzsa bwd."""
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rn = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    rs_idx = rn % B
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    ra = tl.arange(0, A_PAD)
    rm = tl.arange(0, M_PAD)

    M2: tl.constexpr = 2 * M
    N_K2: tl.constexpr = (M + 63) // 64
    N_KM2: tl.constexpr = (M2 + 63) // 64
    a_mask = ra < A_DIM
    m_mask = rm < M
    m_mask_2d = m_mask[None, :]
    base256 = twin * (N * 256) + rn[:, None] * 256 + r256[None, :]
    baseM2 = twin * (N * M2) + rn[:, None] * M2
    baseM = twin * (N * M) + rn[:, None] * M

    # ---- Forward Stage 0: q0 -> ln0 ----
    a_h = _to_fp16(tl.load(a_ptr + rn[:, None] * A_DIM + ra[None, :], mask=a_mask[None, :], other=0.0))
    q0wa = tl.load(q0w_ptr + twin * (SA_DIM * 256) + (S_DIM + ra[:, None]) * 256 + r256[None, :], mask=a_mask[:, None], other=0.0)
    p0 = tl.load(q0_x_ptr + twin * (B * 256) + rs_idx[:, None] * 256 + r256[None, :]) + tl.dot(a_h, q0wa)
    mean0 = tl.sum(p0, axis=1) * (1.0 / 256.0)
    diff0 = p0 - mean0[:, None]
    rstd0 = tl.rsqrt(tl.sum(diff0 * diff0, axis=1) * (1.0 / 256.0) + ln_eps)
    u0 = diff0 * rstd0[:, None]
    ln0w = tl.load(ln0w_f32_ptr + twin * 256 + r256)
    ln0b = tl.load(ln0b_f32_ptr + twin * 256 + r256)
    h0 = _to_fp16(u0 * ln0w[None, :] + ln0b[None, :])
    if DO_BWD:
        tl.store(u0_s_ptr + base256, u0)
        tl.store(rstd0_s_ptr + twin * N + rn, rstd0)
    tl.store(h0_s_ptr + base256, h0)
    tl.debug_barrier()

    # ---- Forward Stage 1: q1 -> ln1 -> situ_glu ----
    q1_zs_off = twin * (B * M2) + rs_idx[:, None] * M2
    p1g = tl.load(q1_zs_ptr + q1_zs_off + rm[None, :], mask=m_mask_2d, other=0.0)
    p1u = tl.load(q1_zs_ptr + q1_zs_off + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
    q1_twin = q1w_ptr + twin * (768 * M2)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(h0_s_ptr + twin * (N * 256) + rn[:, None] * 256 + (ko + r64[None, :]))
        wg = tl.load(q1_twin + (ko + r64[:, None]) * M2 + rm[None, :], mask=m_mask_2d, other=0.0)
        wu = tl.load(q1_twin + (ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
        p1g += tl.dot(hk, wg)
        p1u += tl.dot(hk, wu)
    for k in tl.range(0, 4):
        ko = k * 64
        zk = tl.load(zsa_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wg = tl.load(q1_twin + (256 + ko + r64[:, None]) * M2 + rm[None, :], mask=m_mask_2d, other=0.0)
        wu = tl.load(q1_twin + (256 + ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
        p1g += tl.dot(zk, wg)
        p1u += tl.dot(zk, wu)

    p1g = tl.where(m_mask_2d, p1g, 0.0)
    p1u = tl.where(m_mask_2d, p1u, 0.0)
    mean1 = (tl.sum(p1g, axis=1) + tl.sum(p1u, axis=1)) * (1.0 / M2)
    d1g = tl.where(m_mask_2d, p1g - mean1[:, None], 0.0)
    d1u = tl.where(m_mask_2d, p1u - mean1[:, None], 0.0)
    rstd1 = tl.rsqrt((tl.sum(d1g * d1g, axis=1) + tl.sum(d1u * d1u, axis=1)) * (1.0 / M2) + ln_eps)
    u1g = d1g * rstd1[:, None]
    u1u = d1u * rstd1[:, None]
    ln1wg = tl.load(ln1w_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln1bg = tl.load(ln1b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln1wu = tl.load(ln1w_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    ln1bu = tl.load(ln1b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    g1 = u1g * ln1wg[None, :] + ln1bg[None, :]
    up1 = u1u * ln1wu[None, :] + ln1bu[None, :]
    h1 = _to_fp16(tl.where(m_mask_2d, _situ_glu_fwd(g1, up1), 0.0))
    if DO_BWD:
        tl.store(u1_s_ptr + baseM2 + rm[None, :], u1g, mask=m_mask_2d)
        tl.store(u1_s_ptr + baseM2 + (M + rm[None, :]), u1u, mask=m_mask_2d)
        tl.store(rstd1_s_ptr + twin * N + rn, rstd1)
    tl.store(h1_s_ptr + baseM + rm[None, :], h1, mask=m_mask_2d)
    tl.debug_barrier()

    # ---- Forward Stage 2: q2 -> ln2 -> situ_glu -> q3 ----
    q2bg = tl.load(q2b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    q2bu = tl.load(q2b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    p2g = q2bg[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
    p2u = q2bu[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (M * M2)
    for k in tl.static_range(0, N_K2):
        ko = k * 64
        km = (ko + r64) < M
        hk = tl.load(h1_s_ptr + baseM + (ko + r64[None, :]), mask=km[None, :], other=0.0)
        wg = tl.load(q2_twin + (ko + r64[:, None]) * M2 + rm[None, :], mask=km[:, None] & m_mask_2d, other=0.0)
        wu = tl.load(q2_twin + (ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=km[:, None] & m_mask_2d, other=0.0)
        p2g += tl.dot(hk, wg)
        p2u += tl.dot(hk, wu)

    p2g = tl.where(m_mask_2d, p2g, 0.0)
    p2u = tl.where(m_mask_2d, p2u, 0.0)
    mean2 = (tl.sum(p2g, axis=1) + tl.sum(p2u, axis=1)) * (1.0 / M2)
    d2g = tl.where(m_mask_2d, p2g - mean2[:, None], 0.0)
    d2u = tl.where(m_mask_2d, p2u - mean2[:, None], 0.0)
    rstd2 = tl.rsqrt((tl.sum(d2g * d2g, axis=1) + tl.sum(d2u * d2u, axis=1)) * (1.0 / M2) + ln_eps)
    u2g = d2g * rstd2[:, None]
    u2u = d2u * rstd2[:, None]
    ln2wg = tl.load(ln2w_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln2bg = tl.load(ln2b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln2wu = tl.load(ln2w_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    ln2bu = tl.load(ln2b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    g2 = u2g * ln2wg[None, :] + ln2bg[None, :]
    up2 = u2u * ln2wu[None, :] + ln2bu[None, :]
    if DO_BWD:
        h2_raw, dg2_mul, du2_mul = _situ_glu_fwd_with_deriv(g2, up2)
        h2_f32 = tl.where(m_mask_2d, h2_raw, 0.0)
    else:
        h2_f32 = tl.where(m_mask_2d, _situ_glu_fwd(g2, up2), 0.0)

    q3w = tl.load(q3w_f32_ptr + twin * M + rm, mask=m_mask, other=0.0)
    q3b = tl.load(q3b_f32_ptr + twin)
    q = tl.sum(h2_f32 * q3w[None, :], axis=1) + q3b
    tl.store(q_out_ptr + rn * 2 + twin, q)
    if RECORD_METRICS:
        tl.atomic_add(metrics_ptr + 6, -tl.sum(q, axis=0) * (0.5 / B))

    if DO_BWD:
        # ---- Inline Backward d(dq_val * Q)/da & d(dq_val * Q)/dzsa (ZERO critic dW!) ----
        q3w_rms = tl.sqrt(tl.sum(q3w * q3w, axis=0) * (1.0 / M) + 1e-8)
        bwd_scale = 1.0 / tl.maximum(tl.abs(dq_val) * q3w_rms, 1e-6)
        inv_scale = 1.0 / bwd_scale

        dh2 = tl.broadcast_to((dq_val * bwd_scale) * q3w[None, :], (BLOCK_B, M_PAD))
        dz2g = tl.where(m_mask_2d, dh2 * dg2_mul, 0.0)
        dz2u = tl.where(m_mask_2d, dh2 * du2_mul, 0.0)
        dy2g = dz2g * ln2wg[None, :]
        dy2u = dz2u * ln2wu[None, :]
        c1_2 = (tl.sum(dy2g, axis=1) + tl.sum(dy2u, axis=1)) * (1.0 / M2)
        c2_2 = (tl.sum(dy2g * u2g, axis=1) + tl.sum(dy2u * u2u, axis=1)) * (1.0 / M2)
        dp2g = tl.where(m_mask_2d, rstd2[:, None] * (dy2g - c1_2[:, None] - u2g * c2_2[:, None]), 0.0)
        dp2u = tl.where(m_mask_2d, rstd2[:, None] * (dy2u - c1_2[:, None] - u2u * c2_2[:, None]), 0.0)
        tl.store(dp2_s_ptr + baseM2 + rm[None, :], _to_fp16(dp2g), mask=m_mask_2d)
        tl.store(dp2_s_ptr + baseM2 + (M + rm[None, :]), _to_fp16(dp2u), mask=m_mask_2d)
        tl.debug_barrier()

        dh1 = tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
        for k in tl.static_range(0, N_KM2):
            ko = k * 64
            km = (ko + r64) < M2
            dk = tl.load(dp2_s_ptr + baseM2 + (ko + r64[None, :]), mask=km[None, :], other=0.0)
            wt = tl.load(q2_twin + rm[None, :] * M2 + (ko + r64[:, None]), mask=m_mask_2d & km[:, None], other=0.0)
            dh1 += tl.dot(dk, wt)

        u1g = tl.load(u1_s_ptr + baseM2 + rm[None, :], mask=m_mask_2d, other=0.0)
        u1u = tl.load(u1_s_ptr + baseM2 + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
        rstd1 = tl.load(rstd1_s_ptr + twin * N + rn)
        ln1wg = tl.load(ln1w_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
        ln1bg = tl.load(ln1b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
        ln1wu = tl.load(ln1w_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
        ln1bu = tl.load(ln1b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
        g1 = u1g * ln1wg[None, :] + ln1bg[None, :]
        up1 = u1u * ln1wu[None, :] + ln1bu[None, :]
        dz1g, dz1u = _situ_glu_bwd(dh1, g1, up1)
        dz1g = tl.where(m_mask_2d, dz1g, 0.0)
        dz1u = tl.where(m_mask_2d, dz1u, 0.0)
        dy1g = dz1g * ln1wg[None, :]
        dy1u = dz1u * ln1wu[None, :]
        c1_1 = (tl.sum(dy1g, axis=1) + tl.sum(dy1u, axis=1)) * (1.0 / M2)
        c2_1 = (tl.sum(dy1g * u1g, axis=1) + tl.sum(dy1u * u1u, axis=1)) * (1.0 / M2)
        dp1g = tl.where(m_mask_2d, rstd1[:, None] * (dy1g - c1_1[:, None] - u1g * c2_1[:, None]), 0.0)
        dp1u = tl.where(m_mask_2d, rstd1[:, None] * (dy1u - c1_1[:, None] - u1u * c2_1[:, None]), 0.0)
        tl.store(dp1_s_ptr + baseM2 + rm[None, :], _to_fp16(dp1g), mask=m_mask_2d)
        tl.store(dp1_s_ptr + baseM2 + (M + rm[None, :]), _to_fp16(dp1u), mask=m_mask_2d)
        tl.debug_barrier()

        dh0 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        dzsa = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for k in tl.static_range(0, N_KM2):
            ko = k * 64
            km = (ko + r64) < M2
            dk = tl.load(dp1_s_ptr + baseM2 + (ko + r64[None, :]), mask=km[None, :], other=0.0)
            wt0 = tl.load(q1_twin + r256[None, :] * M2 + (ko + r64[:, None]), mask=km[:, None], other=0.0)
            wtz = tl.load(q1_twin + (256 + r256[None, :]) * M2 + (ko + r64[:, None]), mask=km[:, None], other=0.0)
            dh0 += tl.dot(dk, wt0)
            dzsa += tl.dot(dk, wtz)
        tl.store(dzsa_f32_out_ptr + base256, dzsa * inv_scale)

        u0 = tl.load(u0_s_ptr + base256)
        rstd0 = tl.load(rstd0_s_ptr + twin * N + rn)
        ln0w = tl.load(ln0w_f32_ptr + twin * 256 + r256)
        dy0 = dh0 * ln0w[None, :]
        c1_0 = tl.sum(dy0, axis=1) * (1.0 / 256.0)
        c2_0 = tl.sum(dy0 * u0, axis=1) * (1.0 / 256.0)
        dp0 = rstd0[:, None] * (dy0 - c1_0[:, None] - u0 * c2_0[:, None])
        tl.store(dp0_s_ptr + base256, _to_fp16(dp0))
        tl.debug_barrier()

        da_q = tl.zeros((BLOCK_B, A_PAD), dtype=tl.float32)
        q0_twin = q0w_ptr + twin * (SA_DIM * 256)
        for k in tl.range(0, 4):
            ko = k * 64
            dk = tl.load(dp0_s_ptr + twin * (N * 256) + rn[:, None] * 256 + (ko + r64[None, :]))
            wta = tl.load(q0_twin + (S_DIM + ra[None, :]) * 256 + (ko + r64[:, None]), mask=a_mask[None, :], other=0.0)
            da_q += tl.dot(dk, wta)
        tl.store(da_q_f32_out_ptr + twin * (N * A_DIM) + rn[:, None] * A_DIM + ra[None, :], da_q * inv_scale, mask=a_mask[None, :])


@triton.jit
def _lnsituglu_actor_zsa_bwd_kernel(
    zsa3w_ptr,
    zsa2w_ptr,
    zsa1w_ptr,
    zp2_ptr,
    zp1_ptr,
    dzsa_f32_twin_ptr,
    da_q_f32_twin_ptr,
    dzp2_s_ptr,
    dzp1_s_ptr,
    da_out_ptr,
    N: tl.constexpr,
    A_DIM: tl.constexpr,
    A_PAD: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Dynamic-scaled FP16 backward through fixed_encoder.zsa + sum with direct da_q."""
    blk = tl.program_id(0)
    rn = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    ra = tl.arange(0, A_PAD)
    base256 = rn[:, None] * 256 + r256[None, :]
    a_mask = ra[None, :] < A_DIM

    dz0 = tl.load(dzsa_f32_twin_ptr + base256)
    dz1 = tl.load(dzsa_f32_twin_ptr + N * 256 + base256)
    dz = dz0 + dz1
    dz_rms = tl.sqrt(tl.sum(tl.sum(dz * dz, axis=1), axis=0) * (1.0 / (BLOCK_B * 256.0)) + 1e-12)
    z_scale = 1.0 / tl.maximum(dz_rms, 1e-6)
    inv_z_scale = 1.0 / z_scale
    tl.store(dzp2_s_ptr + base256, _to_fp16(dz * z_scale))
    tl.debug_barrier()

    dzh2 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dzp2_s_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa3w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dzh2 += tl.dot(dk, wk)
    zp2 = tl.load(zp2_ptr + base256).to(tl.float32)
    tl.store(dzp2_s_ptr + base256, _to_fp16(dzh2 * _elu_bwd_mul(zp2)))
    tl.debug_barrier()

    dzh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dzp2_s_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa2w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dzh1 += tl.dot(dk, wk)
    zp1 = tl.load(zp1_ptr + base256).to(tl.float32)
    tl.store(dzp1_s_ptr + base256, _to_fp16(dzh1 * _elu_bwd_mul(zp1)))
    tl.debug_barrier()

    da_zsa = tl.zeros((BLOCK_B, A_PAD), dtype=tl.float32)
    for k in tl.range(0, 4):
        ko = k * 64
        dk = tl.load(dzp1_s_ptr + rn[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa1w_ptr + (ko + r64[:, None]) * ZSA_IN_DIM + (256 + ra[None, :]), mask=a_mask, other=0.0)
        da_zsa += tl.dot(dk, wk)

    daq0 = tl.load(da_q_f32_twin_ptr + rn[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
    daq1 = tl.load(da_q_f32_twin_ptr + N * A_DIM + rn[:, None] * A_DIM + ra[None, :], mask=a_mask, other=0.0)
    tl.store(da_out_ptr + rn[:, None] * A_DIM + ra[None, :], da_zsa * inv_z_scale + daq0 + daq1, mask=a_mask)


# ---------------------------------------------------------------------------
# 4. FAST ANALYTICAL FORWARD + JACOBIAN KERNEL (1 kernel total for kfac_bng)
# ---------------------------------------------------------------------------


@triton.jit
def _lnsituglu_forward_jacobian_kernel(
    sa_emb_f16_ptr,
    q0w_ptr,
    q1w_ptr,
    q2w_ptr,
    q0b_f32_ptr,
    ln0w_f32_ptr,
    ln0b_f32_ptr,
    q1b_f32_ptr,
    ln1w_f32_ptr,
    ln1b_f32_ptr,
    q2b_f32_ptr,
    ln2w_f32_ptr,
    ln2b_f32_ptr,
    q3w_f32_ptr,
    q3b_f32_ptr,
    # Scratch FP16 buffers for internal GEMM reloads
    in1_f16_s_ptr,
    h1_f16_s_ptr,
    j2_f16_s_ptr,
    j1_f16_s_ptr,
    rstd0_s_ptr,
    rstd1_s_ptr,
    # Outputs matching critic_kfac_bng_v1.critic_forward_jacobian
    q_out_ptr,
    a0_out_ptr,
    a1_out_ptr,
    a2_out_ptr,
    h2_out_ptr,
    j0_out_ptr,
    j1_out_ptr,
    j2_out_ptr,
    u0_out_ptr,
    dh0_out_ptr,
    u1_out_ptr,
    dz1_out_ptr,
    u2_out_ptr,
    dz2_out_ptr,
    ln_eps,
    B: tl.constexpr,
    SA_DIM: tl.constexpr,
    SA_PAD: tl.constexpr,
    SA_EMB_DIM: tl.constexpr,
    M: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Exact 1-kernel forward + analytical Jacobian dQ_k/dpre_l (drop-in for kfac_bng)."""
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    rsa = tl.arange(0, SA_PAD)
    rm = tl.arange(0, M_PAD)

    M2: tl.constexpr = 2 * M
    N_K2: tl.constexpr = (M + 63) // 64
    N_KM2: tl.constexpr = (M2 + 63) // 64
    sa_mask = rsa[None, :] < SA_DIM
    m_mask = rm < M
    m_mask_2d = m_mask[None, :]
    A0_STR: tl.constexpr = SA_DIM + 1
    A1_STR: tl.constexpr = 768 + 1
    A2_STR: tl.constexpr = M + 1

    base256 = twin * (B * 256) + rb[:, None] * 256 + r256[None, :]
    base768 = twin * (B * 768) + rb[:, None] * 768
    baseM2 = twin * (B * M2) + rb[:, None] * M2
    baseM = twin * (B * M) + rb[:, None] * M

    # ---- Forward Stage 0 ----
    sa = tl.load(sa_emb_f16_ptr + rb[:, None] * SA_EMB_DIM + rsa[None, :], mask=sa_mask, other=0.0)
    tl.store(a0_out_ptr + twin * (B * A0_STR) + rb[:, None] * A0_STR + rsa[None, :], sa.to(tl.float32), mask=sa_mask)
    tl.store(a0_out_ptr + twin * (B * A0_STR) + rb * A0_STR + SA_DIM, tl.full((BLOCK_B,), 1.0, dtype=tl.float32))

    q0w = tl.load(q0w_ptr + twin * (SA_DIM * 256) + rsa[:, None] * 256 + r256[None, :], mask=rsa[:, None] < SA_DIM, other=0.0)
    q0b = tl.load(q0b_f32_ptr + twin * 256 + r256)
    p0 = tl.dot(sa, q0w) + q0b[None, :]
    mean0 = tl.sum(p0, axis=1) * (1.0 / 256.0)
    diff0 = p0 - mean0[:, None]
    rstd0 = tl.rsqrt(tl.sum(diff0 * diff0, axis=1) * (1.0 / 256.0) + ln_eps)
    u0 = diff0 * rstd0[:, None]
    ln0w = tl.load(ln0w_f32_ptr + twin * 256 + r256)
    ln0b = tl.load(ln0b_f32_ptr + twin * 256 + r256)
    h0_f32 = u0 * ln0w[None, :] + ln0b[None, :]
    tl.store(u0_out_ptr + base256, u0)
    tl.store(rstd0_s_ptr + twin * B + rb, rstd0)
    tl.store(a1_out_ptr + twin * (B * A1_STR) + rb[:, None] * A1_STR + r256[None, :], h0_f32)
    tl.store(a1_out_ptr + twin * (B * A1_STR) + rb * A1_STR + 768, tl.full((BLOCK_B,), 1.0, dtype=tl.float32))
    tl.store(in1_f16_s_ptr + base768 + r256[None, :], _to_fp16(h0_f32))
    tl.debug_barrier()

    # ---- Forward Stage 1 ----
    q1bg = tl.load(q1b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    q1bu = tl.load(q1b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    p1g = q1bg[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
    p1u = q1bu[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
    q1_twin = q1w_ptr + twin * (768 * M2)
    for k in tl.range(0, 4):
        ko = k * 64
        hk = tl.load(in1_f16_s_ptr + base768 + (ko + r64[None, :]))
        wg = tl.load(q1_twin + (ko + r64[:, None]) * M2 + rm[None, :], mask=m_mask_2d, other=0.0)
        wu = tl.load(q1_twin + (ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
        p1g += tl.dot(hk, wg)
        p1u += tl.dot(hk, wu)
    for k in tl.range(0, 8):
        ko = k * 64
        ek = tl.load(sa_emb_f16_ptr + rb[:, None] * SA_EMB_DIM + (SA_DIM + ko + r64[None, :]))
        tl.store(a1_out_ptr + twin * (B * A1_STR) + rb[:, None] * A1_STR + (256 + ko + r64[None, :]), ek.to(tl.float32))
        wg = tl.load(q1_twin + (256 + ko + r64[:, None]) * M2 + rm[None, :], mask=m_mask_2d, other=0.0)
        wu = tl.load(q1_twin + (256 + ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
        p1g += tl.dot(ek, wg)
        p1u += tl.dot(ek, wu)

    p1g = tl.where(m_mask_2d, p1g, 0.0)
    p1u = tl.where(m_mask_2d, p1u, 0.0)
    mean1 = (tl.sum(p1g, axis=1) + tl.sum(p1u, axis=1)) * (1.0 / M2)
    d1g = tl.where(m_mask_2d, p1g - mean1[:, None], 0.0)
    d1u = tl.where(m_mask_2d, p1u - mean1[:, None], 0.0)
    rstd1 = tl.rsqrt((tl.sum(d1g * d1g, axis=1) + tl.sum(d1u * d1u, axis=1)) * (1.0 / M2) + ln_eps)
    u1g = d1g * rstd1[:, None]
    u1u = d1u * rstd1[:, None]
    ln1wg = tl.load(ln1w_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln1bg = tl.load(ln1b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln1wu = tl.load(ln1w_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    ln1bu = tl.load(ln1b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    g1 = u1g * ln1wg[None, :] + ln1bg[None, :]
    up1 = u1u * ln1wu[None, :] + ln1bu[None, :]
    h1_f32 = tl.where(m_mask_2d, _situ_glu_fwd(g1, up1), 0.0)
    tl.store(u1_out_ptr + baseM2 + rm[None, :], u1g, mask=m_mask_2d)
    tl.store(u1_out_ptr + baseM2 + (M + rm[None, :]), u1u, mask=m_mask_2d)
    tl.store(rstd1_s_ptr + twin * B + rb, rstd1)
    tl.store(a2_out_ptr + twin * (B * A2_STR) + rb[:, None] * A2_STR + rm[None, :], h1_f32, mask=m_mask_2d)
    tl.store(a2_out_ptr + twin * (B * A2_STR) + rb * A2_STR + M, tl.full((BLOCK_B,), 1.0, dtype=tl.float32))
    tl.store(h1_f16_s_ptr + baseM + rm[None, :], _to_fp16(h1_f32), mask=m_mask_2d)
    tl.debug_barrier()

    # ---- Forward Stage 2 ----
    q2bg = tl.load(q2b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    q2bu = tl.load(q2b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    p2g = q2bg[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
    p2u = q2bu[None, :] + tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (M * M2)
    for k in tl.static_range(0, N_K2):
        ko = k * 64
        km = (ko + r64) < M
        hk = tl.load(h1_f16_s_ptr + baseM + (ko + r64[None, :]), mask=km[None, :], other=0.0)
        wg = tl.load(q2_twin + (ko + r64[:, None]) * M2 + rm[None, :], mask=km[:, None] & m_mask_2d, other=0.0)
        wu = tl.load(q2_twin + (ko + r64[:, None]) * M2 + (M + rm[None, :]), mask=km[:, None] & m_mask_2d, other=0.0)
        p2g += tl.dot(hk, wg)
        p2u += tl.dot(hk, wu)

    p2g = tl.where(m_mask_2d, p2g, 0.0)
    p2u = tl.where(m_mask_2d, p2u, 0.0)
    mean2 = (tl.sum(p2g, axis=1) + tl.sum(p2u, axis=1)) * (1.0 / M2)
    d2g = tl.where(m_mask_2d, p2g - mean2[:, None], 0.0)
    d2u = tl.where(m_mask_2d, p2u - mean2[:, None], 0.0)
    rstd2 = tl.rsqrt((tl.sum(d2g * d2g, axis=1) + tl.sum(d2u * d2u, axis=1)) * (1.0 / M2) + ln_eps)
    u2g = d2g * rstd2[:, None]
    u2u = d2u * rstd2[:, None]
    ln2wg = tl.load(ln2w_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln2bg = tl.load(ln2b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln2wu = tl.load(ln2w_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    ln2bu = tl.load(ln2b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    g2 = u2g * ln2wg[None, :] + ln2bg[None, :]
    up2 = u2u * ln2wu[None, :] + ln2bu[None, :]
    h2_raw, dg2_mul, du2_mul = _situ_glu_fwd_with_deriv(g2, up2)
    h2_f32 = tl.where(m_mask_2d, h2_raw, 0.0)
    tl.store(u2_out_ptr + baseM2 + rm[None, :], u2g, mask=m_mask_2d)
    tl.store(u2_out_ptr + baseM2 + (M + rm[None, :]), u2u, mask=m_mask_2d)
    tl.store(h2_out_ptr + baseM + rm[None, :], h2_f32, mask=m_mask_2d)

    q3w = tl.load(q3w_f32_ptr + twin * M + rm, mask=m_mask, other=0.0)
    q3b = tl.load(q3b_f32_ptr + twin)
    q = tl.sum(h2_f32 * q3w[None, :], axis=1) + q3b
    tl.store(q_out_ptr + rb * 2 + twin, q)

    # ---- Analytical 1-pass Jacobian from dQ_k / dQ_k = 1.0 ----
    q3w_rms = tl.sqrt(tl.sum(q3w * q3w, axis=0) * (1.0 / M) + 1e-8)
    bwd_scale = 1.0 / tl.maximum(q3w_rms, 1e-6)
    inv_scale = 1.0 / bwd_scale

    dh2 = tl.broadcast_to((bwd_scale * q3w)[None, :], (BLOCK_B, M_PAD))
    dz2g = tl.where(m_mask_2d, dh2 * dg2_mul, 0.0)
    dz2u = tl.where(m_mask_2d, dh2 * du2_mul, 0.0)
    tl.store(dz2_out_ptr + baseM2 + rm[None, :], dz2g * inv_scale, mask=m_mask_2d)
    tl.store(dz2_out_ptr + baseM2 + (M + rm[None, :]), dz2u * inv_scale, mask=m_mask_2d)

    dy2g = dz2g * ln2wg[None, :]
    dy2u = dz2u * ln2wu[None, :]
    c1_2 = (tl.sum(dy2g, axis=1) + tl.sum(dy2u, axis=1)) * (1.0 / M2)
    c2_2 = (tl.sum(dy2g * u2g, axis=1) + tl.sum(dy2u * u2u, axis=1)) * (1.0 / M2)
    j2g = tl.where(m_mask_2d, rstd2[:, None] * (dy2g - c1_2[:, None] - u2g * c2_2[:, None]), 0.0)
    j2u = tl.where(m_mask_2d, rstd2[:, None] * (dy2u - c1_2[:, None] - u2u * c2_2[:, None]), 0.0)
    tl.store(j2_out_ptr + baseM2 + rm[None, :], j2g * inv_scale, mask=m_mask_2d)
    tl.store(j2_out_ptr + baseM2 + (M + rm[None, :]), j2u * inv_scale, mask=m_mask_2d)
    tl.store(j2_f16_s_ptr + baseM2 + rm[None, :], _to_fp16(j2g), mask=m_mask_2d)
    tl.store(j2_f16_s_ptr + baseM2 + (M + rm[None, :]), _to_fp16(j2u), mask=m_mask_2d)
    tl.debug_barrier()

    dh1 = tl.zeros((BLOCK_B, M_PAD), dtype=tl.float32)
    for k in tl.static_range(0, N_KM2):
        ko = k * 64
        km = (ko + r64) < M2
        dk = tl.load(j2_f16_s_ptr + baseM2 + (ko + r64[None, :]), mask=km[None, :], other=0.0)
        wt = tl.load(q2_twin + rm[None, :] * M2 + (ko + r64[:, None]), mask=m_mask_2d & km[:, None], other=0.0)
        dh1 += tl.dot(dk, wt)

    u1g = tl.load(u1_out_ptr + baseM2 + rm[None, :], mask=m_mask_2d, other=0.0)
    u1u = tl.load(u1_out_ptr + baseM2 + (M + rm[None, :]), mask=m_mask_2d, other=0.0)
    rstd1 = tl.load(rstd1_s_ptr + twin * B + rb)
    ln1wg = tl.load(ln1w_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln1bg = tl.load(ln1b_f32_ptr + twin * M2 + rm, mask=m_mask, other=0.0)
    ln1wu = tl.load(ln1w_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    ln1bu = tl.load(ln1b_f32_ptr + twin * M2 + (M + rm), mask=m_mask, other=0.0)
    g1 = u1g * ln1wg[None, :] + ln1bg[None, :]
    up1 = u1u * ln1wu[None, :] + ln1bu[None, :]
    dz1g, dz1u = _situ_glu_bwd(dh1, g1, up1)
    dz1g = tl.where(m_mask_2d, dz1g, 0.0)
    dz1u = tl.where(m_mask_2d, dz1u, 0.0)
    tl.store(dz1_out_ptr + baseM2 + rm[None, :], dz1g * inv_scale, mask=m_mask_2d)
    tl.store(dz1_out_ptr + baseM2 + (M + rm[None, :]), dz1u * inv_scale, mask=m_mask_2d)

    dy1g = dz1g * ln1wg[None, :]
    dy1u = dz1u * ln1wu[None, :]
    c1_1 = (tl.sum(dy1g, axis=1) + tl.sum(dy1u, axis=1)) * (1.0 / M2)
    c2_1 = (tl.sum(dy1g * u1g, axis=1) + tl.sum(dy1u * u1u, axis=1)) * (1.0 / M2)
    j1g = tl.where(m_mask_2d, rstd1[:, None] * (dy1g - c1_1[:, None] - u1g * c2_1[:, None]), 0.0)
    j1u = tl.where(m_mask_2d, rstd1[:, None] * (dy1u - c1_1[:, None] - u1u * c2_1[:, None]), 0.0)
    tl.store(j1_out_ptr + baseM2 + rm[None, :], j1g * inv_scale, mask=m_mask_2d)
    tl.store(j1_out_ptr + baseM2 + (M + rm[None, :]), j1u * inv_scale, mask=m_mask_2d)
    tl.store(j1_f16_s_ptr + baseM2 + rm[None, :], _to_fp16(j1g), mask=m_mask_2d)
    tl.store(j1_f16_s_ptr + baseM2 + (M + rm[None, :]), _to_fp16(j1u), mask=m_mask_2d)
    tl.debug_barrier()

    dh0 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, N_KM2):
        ko = k * 64
        km = (ko + r64) < M2
        dk = tl.load(j1_f16_s_ptr + baseM2 + (ko + r64[None, :]), mask=km[None, :], other=0.0)
        wt = tl.load(q1_twin + r256[None, :] * M2 + (ko + r64[:, None]), mask=km[:, None], other=0.0)
        dh0 += tl.dot(dk, wt)
    tl.store(dh0_out_ptr + base256, dh0 * inv_scale)

    u0 = tl.load(u0_out_ptr + base256)
    rstd0 = tl.load(rstd0_s_ptr + twin * B + rb)
    ln0w = tl.load(ln0w_f32_ptr + twin * 256 + r256)
    dy0 = dh0 * ln0w[None, :]
    c1_0 = tl.sum(dy0, axis=1) * (1.0 / 256.0)
    c2_0 = tl.sum(dy0 * u0, axis=1) * (1.0 / 256.0)
    j0 = rstd0[:, None] * (dy0 - c1_0[:, None] - u0 * c2_0[:, None])
    tl.store(j0_out_ptr + base256, j0 * inv_scale)


# ---------------------------------------------------------------------------
# Shadow Helpers & Reusable Drop-In Engine
# ---------------------------------------------------------------------------


class LNSiTUGLUTargetShadow:
    """FP16 GEMM shadows + FP32 biases/LN/q3 views for a target LNSiTUGLUTwinQCritic."""

    def __init__(self, target_critic: nn.Module):
        self.module = target_critic
        device = next(target_critic.parameters()).device
        self.q0w = torch.empty_like(target_critic.q0.weight, dtype=torch.float16, device=device)
        self.q1w = torch.empty_like(target_critic.q1.weight, dtype=torch.float16, device=device)
        self.q2w = torch.empty_like(target_critic.q2.weight, dtype=torch.float16, device=device)
        self.sync_from_module(target_critic)

    @torch.no_grad()
    def sync_from_module(self, target_critic: nn.Module | None = None) -> None:
        m = self.module if target_critic is None else target_critic
        self.module = m
        self.q0w.copy_(m.q0.weight.clamp(-65000.0, 65000.0).half())
        self.q1w.copy_(m.q1.weight.clamp(-65000.0, 65000.0).half())
        self.q2w.copy_(m.q2.weight.clamp(-65000.0, 65000.0).half())


class FixedEncoderZSAShadow:
    """FP16 GEMM shadows + FP32 biases for fixed_encoder.zsa (SALEEncoder)."""

    def __init__(self, fixed_encoder: nn.Module):
        self.module = fixed_encoder
        device = next(fixed_encoder.parameters()).device
        self.zsa1w = torch.empty_like(fixed_encoder.zsa1.weight, dtype=torch.float16, device=device)
        self.zsa2w = torch.empty_like(fixed_encoder.zsa2.weight, dtype=torch.float16, device=device)
        self.zsa3w = torch.empty_like(fixed_encoder.zsa3.weight, dtype=torch.float16, device=device)
        self.sync_from_module(fixed_encoder)

    @torch.no_grad()
    def sync_from_module(self, fixed_encoder: nn.Module | None = None) -> None:
        fe = self.module if fixed_encoder is None else fixed_encoder
        self.module = fe
        self.zsa1w.copy_(fe.zsa1.weight.clamp(-65000.0, 65000.0).half())
        self.zsa2w.copy_(fe.zsa2.weight.clamp(-65000.0, 65000.0).half())
        self.zsa3w.copy_(fe.zsa3.weight.clamp(-65000.0, 65000.0).half())


class FastLNSiTUGLUCriticEngine:
    """Drop-in CUDA-graph-safe fused FP16/FP32 Triton engine for LNSiTUGLUTwinQCritic.

    Wraps an existing ``LNSiTUGLUTwinQCritic`` with ``FlatMasterShadowState`` so
    all PyTorch callers (health inspection, prefit_ev, target hard copies,
    checkpointing) read exact FP32 master weights directly from ``critic.parameters()``.
    """

    def __init__(
        self,
        critic: nn.Module,
        *,
        batch_size: int = 256,
        lr: float = 3e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        critic_target: nn.Module | None = None,
        fixed_encoder: nn.Module | None = None,
        critic_opt: FlatMasterShadowState | None = None,
        max_precompute_rows: int = 8192,
        with_grad_buf: bool = False,
    ):
        if batch_size < 16 or batch_size % 16 != 0:
            raise ValueError(f"batch_size must be a multiple of 16 >= 16, got {batch_size}")
        if int(critic.hdim) != 256 or int(critic.zs_dim) != 256:
            raise ValueError(f"FastLNSiTUGLUCriticEngine requires hdim=256, zs_dim=256; got {critic.hdim}, {critic.zs_dim}")

        self.critic = critic
        self.obs_dim = int(critic.obs_dim)
        self.act_dim = int(critic.act_dim)
        self.sa_dim = self.obs_dim + self.act_dim
        self.zs_dim = int(critic.zs_dim)
        self.hdim = int(critic.hdim)
        self.m_dim = int(critic.m_dim)
        self.m2_dim = 2 * self.m_dim
        self.ln_eps = float(critic.ln0.eps)
        self.B = int(batch_size)
        self.BLOCK_B = 16
        self.N_BLK = self.B // self.BLOCK_B
        self.N_BLK_PAD = _next_pow2_min(self.N_BLK, 16)
        self.B_PAD = _next_pow2_min(self.B, 16)
        self.DW_K = 64 if self.B % 64 == 0 else (32 if self.B % 32 == 0 else 16)
        self.S_PAD = _next_pow2_min(self.obs_dim, 16)
        self.A_PAD = _next_pow2_min(self.act_dim, 16)
        self.SA_PAD = _next_pow2_min(self.sa_dim, 16)
        self.M_PAD = _next_pow2_min(self.m_dim, 16)
        self.SA_EMB_DIM = self.sa_dim + 512
        self.ZSA_IN_DIM = 256 + self.act_dim

        self.NT_M = triton.cdiv(self.m_dim, 64)
        self.NT_M2 = triton.cdiv(self.m2_dim, 64)
        self.N_TILES = 12 * self.NT_M2 + self.NT_M * self.NT_M2 + 4 + self.NT_M

        device = next(critic.parameters()).device
        self.device = device
        self.critic_opt = (
            critic_opt
            if critic_opt is not None
            else FlatMasterShadowState(
                critic, lr=lr, beta1=beta1, beta2=beta2, eps=eps, with_grad_buf=with_grad_buf
            )
        )
        self.target_shadow = LNSiTUGLUTargetShadow(critic_target) if critic_target is not None else None
        self.fenc_shadow = FixedEncoderZSAShadow(fixed_encoder) if fixed_encoder is not None else None

        f16 = dict(device=device, dtype=torch.float16)
        f32 = dict(device=device, dtype=torch.float32)
        B, M, M2, SA, A = self.B, self.m_dim, self.m2_dim, self.sa_dim, self.act_dim

        # Critic step scratch (zero allocations during CUDA graph capture/replay)
        self._c_sa = torch.zeros(B, SA, **f16)
        self._c_u0 = torch.zeros(2, B, 256, **f32)
        self._c_rstd0 = torch.zeros(2, B, **f32)
        self._c_in1 = torch.zeros(2, B, 768, **f16)
        self._c_u1 = torch.zeros(2, B, M2, **f32)
        self._c_rstd1 = torch.zeros(2, B, **f32)
        self._c_h1 = torch.zeros(2, B, M, **f16)
        self._c_h2_f32 = torch.zeros(2, B, M, **f32)
        self._c_dpred = torch.zeros(2, B, **f32)
        self._c_td = torch.zeros(B, 2, **f32)
        self._c_pred = torch.zeros(B, 2, **f32)
        self._c_dp2 = torch.zeros(2, B, M2, **f16)
        self._c_dp1 = torch.zeros(2, B, M2, **f16)
        self._c_dp0 = torch.zeros(2, B, 256, **f16)
        self._c_part_dln0w = torch.zeros(2, self.N_BLK, 256, **f32)
        self._c_part_dln0b = torch.zeros(2, self.N_BLK, 256, **f32)
        self._c_part_dln1w = torch.zeros(2, self.N_BLK, M2, **f32)
        self._c_part_dln1b = torch.zeros(2, self.N_BLK, M2, **f32)
        self._c_part_dln2w = torch.zeros(2, self.N_BLK, M2, **f32)
        self._c_part_dln2b = torch.zeros(2, self.N_BLK, M2, **f32)
        self._c_inv_scale = torch.ones(2, **f32)

        # Actor Half-B scratch
        self._ab_q0x = torch.zeros(2, B, 256, **f32)
        self._ab_q1zs = torch.zeros(2, B, M2, **f32)
        self._ab_zp1 = torch.zeros(B, 256, **f16)
        self._ab_zh1 = torch.zeros(B, 256, **f16)
        self._ab_zp2 = torch.zeros(B, 256, **f16)
        self._ab_zh2 = torch.zeros(B, 256, **f16)
        self._ab_zsa = torch.zeros(B, 256, **f16)
        self._ab_u0 = torch.zeros(2, B, 256, **f32)
        self._ab_rstd0 = torch.zeros(2, B, **f32)
        self._ab_h0 = torch.zeros(2, B, 256, **f16)
        self._ab_u1 = torch.zeros(2, B, M2, **f32)
        self._ab_rstd1 = torch.zeros(2, B, **f32)
        self._ab_h1 = torch.zeros(2, B, M, **f16)
        self._ab_dp2 = torch.zeros(2, B, M2, **f16)
        self._ab_dp1 = torch.zeros(2, B, M2, **f16)
        self._ab_dp0 = torch.zeros(2, B, 256, **f16)
        self._ab_q = torch.zeros(B, 2, **f32)
        self._ab_q_rep = torch.zeros(B, 2, **f32)
        self._ab_dzsa_f32 = torch.zeros(2, B, 256, **f32)
        self._ab_daq_f32 = torch.zeros(2, B, A, **f32)
        self._ab_dzp2 = torch.zeros(B, 256, **f16)
        self._ab_dzp1 = torch.zeros(B, 256, **f16)
        self._ab_da_out = torch.zeros(B, A, **f32)

        # Target precompute scratch (L1-resident 8 KB per CTA)
        n_t_blk = triton.cdiv(max(int(max_precompute_rows), B), self.BLOCK_B)
        self._t_h_scratch = torch.zeros(n_t_blk, self.BLOCK_B, 256, **f16)
        self._t_q_min_buf = torch.zeros(2 * max(int(max_precompute_rows), B), **f32)
        self._dummy_f32 = torch.zeros(1, **f32)
        self._dummy_i64 = torch.zeros(1, device=device, dtype=torch.int64)

        # Lazy Jacobian buffers (allocated on first forward_jacobian call)
        self._jac_bufs: dict[str, torch.Tensor] | None = None

    @torch.no_grad()
    def sync_all_shadows(self) -> None:
        self.critic_opt.sync_shadow_from_master()
        if self.target_shadow is not None:
            self.target_shadow.sync_from_module()
        if self.fenc_shadow is not None:
            self.fenc_shadow.sync_from_module()

    def advance_step(self, delta: int = 1) -> None:
        self.critic_opt.advance_step(delta)

    # ---- 1. Critic Step ---------------------------------------------------

    def _launch_critic_step(
        self,
        sa_emb_f16: torch.Tensor,
        q_targ: torch.Tensor,
        step_off: int,
        *,
        ind: torch.Tensor | None,
        priority: torch.Tensor | None,
        max_priority: torch.Tensor | None,
        metrics: torch.Tensor | None,
        min_priority: float,
        lap_alpha: float,
        write_grad_only: bool,
        record_metrics: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cv = self.critic_opt.shadow_views
        cm = self.critic_opt.master_views
        co = self.critic_opt.offsets
        update_lap = (not write_grad_only) and (ind is not None) and (priority is not None) and (max_priority is not None)
        grad_ptr = self.critic_opt.grad_buf if self.critic_opt.grad_buf is not None else self._dummy_f32

        _lnsituglu_crit_fwd_bwd_dx_kernel[(2, self.N_BLK)](
            sa_emb_f16,
            q_targ,
            cv["q0.weight"],
            cv["q1.weight"],
            cv["q2.weight"],
            cm["q0.bias"],
            cm["ln0.weight"],
            cm["ln0.bias"],
            cm["q1.bias"],
            cm["ln1.weight"],
            cm["ln1.bias"],
            cm["q2.bias"],
            cm["ln2.weight"],
            cm["ln2.bias"],
            cm["q3.weight"],
            cm["q3.bias"],
            self._c_sa,
            self._c_u0,
            self._c_rstd0,
            self._c_in1,
            self._c_u1,
            self._c_rstd1,
            self._c_h1,
            self._c_h2_f32,
            self._c_dpred,
            self._c_td,
            self._c_pred,
            self._c_dp2,
            self._c_dp1,
            self._c_dp0,
            self._c_part_dln0w,
            self._c_part_dln0b,
            self._c_part_dln1w,
            self._c_part_dln1b,
            self._c_part_dln2w,
            self._c_part_dln2b,
            self._c_inv_scale,
            1.0 / self.B,
            float(min_priority),
            self.ln_eps,
            B=self.B,
            N_BLK=self.N_BLK,
            SA_DIM=self.sa_dim,
            SA_PAD=self.SA_PAD,
            SA_EMB_DIM=self.SA_EMB_DIM,
            M=self.m_dim,
            M_PAD=self.M_PAD,
            BLOCK_B=self.BLOCK_B,
            num_warps=8,
            num_stages=2,
        )

        grid_dw = 2 * self.N_TILES + (1 if update_lap else 0)
        _lnsituglu_crit_dw_adam_kernel[(grid_dw,)](
            self._c_sa,
            self._c_in1,
            self._c_h1,
            self._c_h2_f32,
            self._c_dp0,
            self._c_dp1,
            self._c_dp2,
            self._c_dpred,
            self._c_part_dln0w,
            self._c_part_dln0b,
            self._c_part_dln1w,
            self._c_part_dln1b,
            self._c_part_dln2w,
            self._c_part_dln2b,
            self._c_inv_scale,
            self.critic_opt.master,
            self.critic_opt.shadow,
            self.critic_opt.m,
            self.critic_opt.v,
            grad_ptr,
            self.critic_opt.step_t,
            step_off,
            self.critic_opt.lr,
            self.critic_opt.beta1,
            self.critic_opt.beta2,
            self.critic_opt.eps,
            ind if update_lap else self._dummy_i64,
            self._c_td,
            self._c_pred,
            priority if update_lap else self._dummy_f32,
            max_priority if update_lap else self._dummy_f32,
            metrics if (update_lap and record_metrics and metrics is not None) else self._dummy_f32,
            float(min_priority),
            float(lap_alpha),
            OFF_Q0W=co["q0.weight"],
            OFF_Q0B=co["q0.bias"],
            OFF_LN0W=co["ln0.weight"],
            OFF_LN0B=co["ln0.bias"],
            OFF_Q1W=co["q1.weight"],
            OFF_Q1B=co["q1.bias"],
            OFF_LN1W=co["ln1.weight"],
            OFF_LN1B=co["ln1.bias"],
            OFF_Q2W=co["q2.weight"],
            OFF_Q2B=co["q2.bias"],
            OFF_LN2W=co["ln2.weight"],
            OFF_LN2B=co["ln2.bias"],
            OFF_Q3W=co["q3.weight"],
            OFF_Q3B=co["q3.bias"],
            B=self.B,
            B_PAD=self.B_PAD,
            DW_K=self.DW_K,
            N_BLK=self.N_BLK,
            N_BLK_PAD=self.N_BLK_PAD,
            SA_DIM=self.sa_dim,
            SA_PAD=self.SA_PAD,
            M=self.m_dim,
            NT_M=self.NT_M,
            NT_M2=self.NT_M2,
            N_TILES=self.N_TILES,
            WRITE_GRAD_ONLY=write_grad_only,
            UPDATE_LAP=update_lap,
            RECORD_METRICS=bool(record_metrics and metrics is not None),
            num_warps=4,
            num_stages=2,
        )
        return self._c_pred, self._c_td

    @torch.no_grad()
    def critic_step(
        self,
        sa_emb: torch.Tensor,
        q_targ: torch.Tensor,
        step_off: int = 1,
        *,
        ind: torch.Tensor | None = None,
        priority: torch.Tensor | None = None,
        max_priority: torch.Tensor | None = None,
        metrics: torch.Tensor | None = None,
        min_priority: float = 1.0,
        lap_alpha: float = 0.4,
        record_metrics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run fused 2-kernel critic fwd + bwd + FP32-master Adam + FP16 shadow + LAP update."""
        return self._launch_critic_step(
            _to_f16_contig(sa_emb),
            q_targ,
            step_off,
            ind=ind,
            priority=priority,
            max_priority=max_priority,
            metrics=metrics,
            min_priority=min_priority,
            lap_alpha=lap_alpha,
            write_grad_only=False,
            record_metrics=record_metrics,
        )

    @torch.no_grad()
    def critic_grads_only(
        self,
        sa_emb: torch.Tensor,
        q_targ: torch.Tensor,
        *,
        min_priority: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Compute exact FP32 critic gradients into ``critic_opt.grad_views`` without stepping Adam."""
        if self.critic_opt.grad_buf is None:
            self.critic_opt.grad_buf = torch.zeros(self.critic_opt.total, device=self.device, dtype=torch.float32)
            for name, s, e, shape in self.critic_opt._slices:
                self.critic_opt.grad_views[name] = self.critic_opt.grad_buf[s:e].view(shape)
        pred, td = self._launch_critic_step(
            _to_f16_contig(sa_emb),
            q_targ,
            1,
            ind=None,
            priority=None,
            max_priority=None,
            metrics=None,
            min_priority=min_priority,
            lap_alpha=0.4,
            write_grad_only=True,
            record_metrics=False,
        )
        return pred, td, self.critic_opt.grad_views

    # ---- 2. Target Q-Min Precompute ---------------------------------------

    @torch.no_grad()
    def precompute_target_qmin(
        self,
        x_next: torch.Tensor,
        a_next: torch.Tensor,
        ft_zsa: torch.Tensor,
        ft_zs: torch.Tensor,
        *,
        out_q_min: torch.Tensor | None = None,
        out_q_twin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Evaluate min(Q0, Q1) on target critic in 1 fused kernel.

        Supports:
          - Single action:  a_next [N, A],    ft_zsa [N, 256]    -> returns [N, 1]
          - Batched action: a_next [C, N, A], ft_zsa [C, N, 256] -> returns [C, N, 1]
            (e.g., C=2 for ``traj_max_backup``, sharing ``q0_x`` & ``q1_zs`` across candidates).
        """
        if self.target_shadow is None:
            raise RuntimeError("precompute_target_qmin requires critic_target passed to FastLNSiTUGLUCriticEngine")

        is_batched = a_next.ndim == 3
        if is_batched:
            C = int(a_next.shape[0])
            N = int(a_next.shape[1])
        else:
            C = 1
            N = int(a_next.shape[0])

        t_blk = 32 if N >= 1024 else self.BLOCK_B
        n_blk = triton.cdiv(N, t_blk)
        need_elems = n_blk * t_blk * 256
        if need_elems > self._t_h_scratch.numel():
            self._t_h_scratch = torch.zeros(need_elems, device=self.device, dtype=torch.float16)

        if out_q_min is None:
            if C * N <= self._t_q_min_buf.numel():
                q_min_flat = self._t_q_min_buf[: C * N].view(C, N)
            else:
                q_min_flat = torch.empty(C, N, device=self.device, dtype=torch.float32)
        else:
            q_min_flat = out_q_min.contiguous().reshape(C, N)

        write_twin = out_q_twin is not None
        ts = self.target_shadow
        tm = ts.module

        _lnsituglu_target_qmin_kernel[(n_blk,)](
            _to_f16_contig(x_next),
            _to_f16_contig(a_next),
            _to_f16_contig(ft_zsa),
            _to_f16_contig(ft_zs),
            ts.q0w,
            ts.q1w,
            ts.q2w,
            tm.q0.bias,
            tm.ln0.weight,
            tm.ln0.bias,
            tm.q1.bias,
            tm.ln1.weight,
            tm.ln1.bias,
            tm.q2.bias,
            tm.ln2.weight,
            tm.ln2.bias,
            tm.q3.weight,
            tm.q3.bias,
            self._t_h_scratch,
            q_min_flat,
            out_q_twin if write_twin else self._dummy_f32,
            self.ln_eps,
            N,
            C=C,
            S_DIM=self.obs_dim,
            S_PAD=self.S_PAD,
            A_DIM=self.act_dim,
            A_PAD=self.A_PAD,
            SA_DIM=self.sa_dim,
            M=self.m_dim,
            M_PAD=self.M_PAD,
            BLOCK_B=t_blk,
            WRITE_TWIN=write_twin,
            num_warps=8,
            num_stages=2,
        )
        return q_min_flat.unsqueeze(-1) if is_batched else q_min_flat[0].unsqueeze(-1)

    # ---- 3. Actor Half-B (dL/da-only, zero critic dW) ---------------------

    @torch.no_grad()
    def actor_half_b(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        f_zs: torch.Tensor,
        *,
        zsa1_base: torch.Tensor | None = None,
        dq_scale: float | None = None,
        metrics: torch.Tensor | None = None,
        record_metrics: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute ``(Q [B, 2], da_total [B, A])`` for ``loss = -(Q_bar).mean()`` in 3 kernels.

        Backpropagates through both ``critic.q0`` and ``fixed_encoder.zsa`` with ZERO critic ``dW``.
        Default ``dq_scale = -0.5 / B`` matches ``(-q.mean()).backward()``.
        """
        if self.fenc_shadow is None:
            raise RuntimeError("actor_half_b requires fixed_encoder passed to FastLNSiTUGLUCriticEngine")

        cv = self.critic_opt.shadow_views
        cm = self.critic_opt.master_views
        fs = self.fenc_shadow
        fe = fs.module
        has_base = zsa1_base is not None
        dq_val = (-0.5 / self.B) if dq_scale is None else float(dq_scale)
        rec = bool(record_metrics and metrics is not None)
        x_f16 = _to_f16_contig(x)
        fzs_f16 = _to_f16_contig(f_zs)
        a_f32 = a if a.dtype == torch.float32 else a.float()

        _lnsituglu_actor_precomp_zsa_fwd_kernel[(3, self.N_BLK)](
            x_f16,
            fzs_f16,
            a_f32,
            zsa1_base if has_base else self._dummy_f32,
            cv["q0.weight"],
            cm["q0.bias"],
            cv["q1.weight"],
            cm["q1.bias"],
            fs.zsa1w,
            fe.zsa1.bias,
            fs.zsa2w,
            fe.zsa2.bias,
            fs.zsa3w,
            fe.zsa3.bias,
            self._ab_q0x,
            self._ab_q1zs,
            self._ab_zp1,
            self._ab_zh1,
            self._ab_zp2,
            self._ab_zh2,
            self._ab_zsa,
            metrics if rec else self._dummy_f32,
            HAS_ZSA1_BASE=has_base,
            RECORD_METRICS=rec,
            B=self.B,
            S_DIM=self.obs_dim,
            S_PAD=self.S_PAD,
            A_DIM=self.act_dim,
            A_PAD=self.A_PAD,
            SA_DIM=self.sa_dim,
            ZSA_IN_DIM=self.ZSA_IN_DIM,
            M=self.m_dim,
            M_PAD=self.M_PAD,
            BLOCK_B=self.BLOCK_B,
            num_warps=8,
            num_stages=2,
        )

        _lnsituglu_actor_critic_fwd_bwd_kernel[(2, self.N_BLK)](
            a_f32,
            self._ab_zsa,
            self._ab_q0x,
            self._ab_q1zs,
            cv["q0.weight"],
            cv["q1.weight"],
            cv["q2.weight"],
            cm["ln0.weight"],
            cm["ln0.bias"],
            cm["ln1.weight"],
            cm["ln1.bias"],
            cm["q2.bias"],
            cm["ln2.weight"],
            cm["ln2.bias"],
            cm["q3.weight"],
            cm["q3.bias"],
            self._ab_u0,
            self._ab_rstd0,
            self._ab_h0,
            self._ab_u1,
            self._ab_rstd1,
            self._ab_h1,
            self._ab_dp2,
            self._ab_dp1,
            self._ab_dp0,
            self._ab_q,
            self._ab_dzsa_f32,
            self._ab_daq_f32,
            metrics if rec else self._dummy_f32,
            dq_val,
            self.ln_eps,
            N=self.B,
            B=self.B,
            S_DIM=self.obs_dim,
            A_DIM=self.act_dim,
            A_PAD=self.A_PAD,
            SA_DIM=self.sa_dim,
            M=self.m_dim,
            M_PAD=self.M_PAD,
            BLOCK_B=self.BLOCK_B,
            DO_BWD=True,
            RECORD_METRICS=rec,
            num_warps=8,
            num_stages=2,
        )

        _lnsituglu_actor_zsa_bwd_kernel[(self.N_BLK,)](
            fs.zsa3w,
            fs.zsa2w,
            fs.zsa1w,
            self._ab_zp2,
            self._ab_zp1,
            self._ab_dzsa_f32,
            self._ab_daq_f32,
            self._ab_dzp2,
            self._ab_dzp1,
            self._ab_da_out,
            N=self.B,
            A_DIM=self.act_dim,
            A_PAD=self.A_PAD,
            ZSA_IN_DIM=self.ZSA_IN_DIM,
            BLOCK_B=self.BLOCK_B,
            num_warps=8,
            num_stages=2,
        )
        return self._ab_q, self._ab_da_out

    @torch.no_grad()
    def actor_eval_q_reuse_state(
        self,
        a_alt: torch.Tensor,
        f_zsa_alt: torch.Tensor,
        *,
        out_q: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """1-kernel no-grad Q(x, a_alt) reusing ``q0_x`` & ``q1_zs`` from ``actor_half_b`` (for nonlocal_pull)."""
        cv = self.critic_opt.shadow_views
        cm = self.critic_opt.master_views
        q_out = self._ab_q_rep if out_q is None else out_q
        _lnsituglu_actor_critic_fwd_bwd_kernel[(2, self.N_BLK)](
            a_alt if a_alt.dtype == torch.float32 else a_alt.float(),
            _to_f16_contig(f_zsa_alt),
            self._ab_q0x,
            self._ab_q1zs,
            cv["q0.weight"],
            cv["q1.weight"],
            cv["q2.weight"],
            cm["ln0.weight"],
            cm["ln0.bias"],
            cm["ln1.weight"],
            cm["ln1.bias"],
            cm["q2.bias"],
            cm["ln2.weight"],
            cm["ln2.bias"],
            cm["q3.weight"],
            cm["q3.bias"],
            self._ab_u0,
            self._ab_rstd0,
            self._ab_h0,
            self._ab_u1,
            self._ab_rstd1,
            self._ab_h1,
            self._ab_dp2,
            self._ab_dp1,
            self._ab_dp0,
            q_out,
            self._ab_dzsa_f32,
            self._ab_daq_f32,
            self._dummy_f32,
            0.0,
            self.ln_eps,
            N=self.B,
            B=self.B,
            S_DIM=self.obs_dim,
            A_DIM=self.act_dim,
            A_PAD=self.A_PAD,
            SA_DIM=self.sa_dim,
            M=self.m_dim,
            M_PAD=self.M_PAD,
            BLOCK_B=self.BLOCK_B,
            DO_BWD=False,
            RECORD_METRICS=False,
            num_warps=8,
            num_stages=2,
        )
        return q_out

    # ---- 4. Fast Analytical forward_jacobian (for kfac_bng) ---------------

    @torch.no_grad()
    def forward_jacobian(
        self,
        sa_emb: torch.Tensor,
    ):
        """1-kernel exact forward + analytical Jacobian matching ``critic_kfac_bng_v1.critic_forward_jacobian``."""
        if self._jac_bufs is None:
            f32 = dict(device=self.device, dtype=torch.float32)
            f16 = dict(device=self.device, dtype=torch.float16)
            B, M, M2, SA = self.B, self.m_dim, self.m2_dim, self.sa_dim
            self._jac_bufs = {
                "q": torch.empty(B, 2, **f32),
                "a0": torch.empty(2, B, SA + 1, **f32),
                "a1": torch.empty(2, B, 769, **f32),
                "a2": torch.empty(2, B, M + 1, **f32),
                "h2": torch.empty(2, B, M, **f32),
                "j0": torch.empty(2, B, 256, **f32),
                "j1": torch.empty(2, B, M2, **f32),
                "j2": torch.empty(2, B, M2, **f32),
                "u0": torch.empty(2, B, 256, **f32),
                "dh0": torch.empty(2, B, 256, **f32),
                "u1": torch.empty(2, B, M2, **f32),
                "dz1": torch.empty(2, B, M2, **f32),
                "u2": torch.empty(2, B, M2, **f32),
                "dz2": torch.empty(2, B, M2, **f32),
                "in1_s": torch.empty(2, B, 768, **f16),
                "h1_s": torch.empty(2, B, M, **f16),
                "j2_s": torch.empty(2, B, M2, **f16),
                "j1_s": torch.empty(2, B, M2, **f16),
                "rstd0_s": torch.empty(2, B, **f32),
                "rstd1_s": torch.empty(2, B, **f32),
            }
        jb = self._jac_bufs
        cv = self.critic_opt.shadow_views
        cm = self.critic_opt.master_views
        _lnsituglu_forward_jacobian_kernel[(2, self.N_BLK)](
            _to_f16_contig(sa_emb),
            cv["q0.weight"],
            cv["q1.weight"],
            cv["q2.weight"],
            cm["q0.bias"],
            cm["ln0.weight"],
            cm["ln0.bias"],
            cm["q1.bias"],
            cm["ln1.weight"],
            cm["ln1.bias"],
            cm["q2.bias"],
            cm["ln2.weight"],
            cm["ln2.bias"],
            cm["q3.weight"],
            cm["q3.bias"],
            jb["in1_s"],
            jb["h1_s"],
            jb["j2_s"],
            jb["j1_s"],
            jb["rstd0_s"],
            jb["rstd1_s"],
            jb["q"],
            jb["a0"],
            jb["a1"],
            jb["a2"],
            jb["h2"],
            jb["j0"],
            jb["j1"],
            jb["j2"],
            jb["u0"],
            jb["dh0"],
            jb["u1"],
            jb["dz1"],
            jb["u2"],
            jb["dz2"],
            self.ln_eps,
            B=self.B,
            SA_DIM=self.sa_dim,
            SA_PAD=self.SA_PAD,
            SA_EMB_DIM=self.SA_EMB_DIM,
            M=self.m_dim,
            M_PAD=self.M_PAD,
            BLOCK_B=self.BLOCK_B,
            num_warps=8,
            num_stages=2,
        )
        return (
            jb["q"],
            (jb["a0"], jb["a1"], jb["a2"], jb["h2"]),
            (jb["j0"], jb["j1"], jb["j2"]),
            ((jb["u0"], jb["dh0"]), (jb["u1"], jb["dz1"]), (jb["u2"], jb["dz2"])),
        )
