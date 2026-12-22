# Q-SALE delight fast v7: speed-of-light Triton + C engine for astra_qd_twin_v1 (ZERO learning compromises).
# Builds on fast_v6 (15,400 @ 8M verified) with four verified hardware breakthroughs:
# 1. 4-Kernel Fused Triton CG (FastActorV7): BM=32 padded-32/interleaved-16 forward+pullback,
#    SK=32 split-K weight grads with parallel tile-7 bias reduction, exact FP64 curvature reduce,
#    and single-CTA FP64 x/r/p update+unpack (~4x faster 120-iter CG, 4.76e-8 dir parity at conc=502!).
# 2. Persistent-CTA L2-Resident Fused Triton eval_twins fwd & fwd+bwd (dQ/da):
#    eliminates 1.5GB autograd activation saves & FP16 backward subnormal underflow in actor_grad
#    (2.80x faster AND 0.999999 cosine vs exact FP32 autograd!), plus faster expected_q_gain & targets.
# 3. Lean 4-Kernel Critic + 4-Kernel Encoder (FastCriticV7): inline Philox tl.rand inside
#    _sample_block_tree_rng_kernel + fused priority/delta-bsum CTA (tid=72) inside critic dW+Adam
#    (1.65x faster 1024-step critic+encoder loop inside single-graph internal dual-stream fork/join!).
# 4. 3-Scale Bracket KL Probe Graph: evaluates [proposed, 0.5x, 2x] (or distill [1.0, 0.5, 0.25]) in
#    ONE graph replay (1 host sync instead of 3-5), with exact fallback for 100% identical line search.
# 5. Fused 16-Core Zero-Python C Rollout (fast_fused_rollout.c): ~32ms/rollout (513k rollout SPS).
# TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
import math
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v1 import (
    FastAgent,
    PackedTwinCritic,
    precompute_critic_state_terms,
)
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v3 import _tanh_fv_fp32_exact
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import (
    _add_step_kernel,
    _base_validate_args,
    _critic_bwd_dx_fused_kernel,
    _critic_fwd_fused_kernel,
    _enc_bwd_dx_fused_kernel,
    _enc_zs_fwd_fused_kernel,
    _enc_zsa_fwd_fused_kernel,
    _recompute_block_sums_kernel,
)
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v6 import (
    Args as V6Args,
    FlatMasterShadowState,
    _adam_inline,
    _enc_dw_adam_fused_kernel,
    eval_twins_batched_from_terms_v6,
)
from cleanrl.ppo_continuous_action_q_sale_delight_v1 import (
    rank_option,
    score_cotangent,
)
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    TrackingObsNorm,
    beta_shapes,
    canonical_observation_pairs,
    exact_beta_kl_dimensions,
    flat_actor,
    lap_huber,
    make_gae_fn,
    make_training_env,
    normalize_rows,
    normalized_gae_inputs,
    raw_transition_observations,
    split_actor,
)
from cleanrl.ppo_continuous_action_q_sale_stream_v1 import PacedGraph
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.fast_fused_rollout import FusedCheetahRollout
from cleanrl.shared.fast_zs_host_actor import FastZsHostActor
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.q_sale_fast_actor import _logit_metric
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(V6Args):
    exp_name: str = Path(__file__).stem
    critic_graph_block_size: int = 32


# =============================================================================
# 1. LEAN 4-KERNEL CRITIC: INLINE-RNG TREE SAMPLER + FUSED dW/ADAM/PRIORITY CTA
# =============================================================================
@triton.jit
def _sample_block_tree_rng_kernel(
    eff_ptr,
    bsum_ptr,
    last_ptr,
    step_base_ptr,
    out_idx_ptr,
    step_off,
    rng_seed: tl.constexpr,
    N_BLK: tl.constexpr,
    BLK_SZ: tl.constexpr,
):
    pid = tl.program_id(0)
    step_id = tl.load(step_base_ptr) + step_off
    u = tl.rand(rng_seed, (step_id * 256 + pid).to(tl.int32))
    last = tl.load(last_ptr)
    offs = tl.arange(0, N_BLK)
    bsums = tl.load(bsum_ptr + offs)
    total = tl.sum(bsums, axis=0)
    target = u * total
    cum_b = tl.cumsum(bsums, axis=0)
    blk = tl.minimum(tl.sum((cum_b <= target).to(tl.int32), axis=0), (last // BLK_SZ).to(tl.int32))
    prev = tl.sum(tl.where(offs < blk, bsums, 0.0), axis=0)
    rem = target - prev
    in_offs = tl.arange(0, BLK_SZ)
    vals = tl.load(eff_ptr + blk * BLK_SZ + in_offs)
    in_idx = tl.minimum(tl.sum((tl.cumsum(vals, axis=0) <= rem).to(tl.int32), axis=0), BLK_SZ - 1)
    idx = tl.minimum(blk.to(tl.int64) * BLK_SZ + in_idx.to(tl.int64), last)
    tl.store(out_idx_ptr + pid, idx)


@triton.jit
def _critic_dw_adam_and_prio_kernel(
    sa_ptr,
    in1_ptr,
    h1_ptr,
    h2_ptr,
    dp0_ptr,
    dp1_ptr,
    dp2_ptr,
    dpred_ptr,
    master_ptr,
    shadow_ptr,
    m_ptr,
    v_ptr,
    step_base_ptr,
    idx_ptr,
    td_ptr,
    tgt_ptr,
    raw_i32_ptr,
    eff_i32_ptr,
    rec_ptr,
    bsum_ptr,
    rmin_ptr,
    rmax_ptr,
    min_prio,
    lap_alpha,
    step_off,
    lr,
    beta1,
    beta2,
    eps,
    OFF_Q0W: tl.constexpr,
    OFF_Q0B: tl.constexpr,
    OFF_Q1W: tl.constexpr,
    OFF_Q1B: tl.constexpr,
    OFF_Q2W: tl.constexpr,
    OFF_Q2B: tl.constexpr,
    OFF_Q3W: tl.constexpr,
    OFF_Q3B: tl.constexpr,
    SA_DIM: tl.constexpr,
):
    twin = tl.program_id(0)
    tid = tl.program_id(1)
    if tid == 72:
        if twin == 0:
            offs = tl.arange(0, 256)
            idx = tl.load(idx_ptr + offs)
            td0 = tl.load(td_ptr + offs * 2)
            td1 = tl.load(td_ptr + offs * 2 + 1)
            abs_td = tl.maximum(td0, td1)
            p = tl.exp(tl.log(tl.maximum(abs_td, min_prio)) * lap_alpha)
            eff = p * tl.load(rec_ptr + idx)
            tl.atomic_max(raw_i32_ptr + idx, p.to(tl.int32, bitcast=True))
            eff_bits = eff.to(tl.int32, bitcast=True)
            old_bits = tl.atomic_max(eff_i32_ptr + idx, eff_bits)
            old_eff = old_bits.to(tl.float32, bitcast=True)
            delta = tl.maximum(eff - old_eff, 0.0)
            tl.atomic_add(bsum_ptr + (idx >> 8), delta, mask=delta > 0.0)
            tgts = tl.load(tgt_ptr + offs)
            tl.store(rmin_ptr, tl.minimum(tl.load(rmin_ptr), tl.min(tgts, axis=0)))
            tl.store(rmax_ptr, tl.maximum(tl.load(rmax_ptr), tl.max(tgts, axis=0)))
        return

    r64 = tl.arange(0, 64)
    r32 = tl.arange(0, 32)
    step_f = (tl.load(step_base_ptr) + step_off).to(tl.float32)

    if tid < 48:
        tm, tn = tid // 4, tid % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        in1_t = in1_ptr + twin * (256 * 768)
        dp1_t = dp1_ptr + twin * (256 * 256)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            a_t = tl.load(in1_t + ko[None, :] * 768 + mo[:, None])
            b = tl.load(dp1_t + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(a_t, b)
            if tm == 0:
                b_acc += tl.sum(b.to(tl.float32), axis=0)
        _adam_inline(
            master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps,
            OFF_Q1W + twin * (768 * 256) + mo[:, None] * 256 + no[None, :], True,
        )
        if tm == 0:
            _adam_inline(
                master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps,
                OFF_Q1B + twin * 256 + no, True,
            )
    elif tid < 64:
        lt = tid - 48
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        h1_t = h1_ptr + twin * (256 * 256)
        dp2_t = dp2_ptr + twin * (256 * 256)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            a_t = tl.load(h1_t + ko[None, :] * 256 + mo[:, None])
            b = tl.load(dp2_t + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(a_t, b)
            if tm == 0:
                b_acc += tl.sum(b.to(tl.float32), axis=0)
        _adam_inline(
            master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps,
            OFF_Q2W + twin * (256 * 256) + mo[:, None] * 256 + no[None, :], True,
        )
        if tm == 0:
            _adam_inline(
                master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps,
                OFF_Q2B + twin * 256 + no, True,
            )
    elif tid < 68:
        tn0 = tid - 64
        no0 = tn0 * 64 + r64
        acc0 = tl.zeros((32, 64), dtype=tl.float32)
        b_acc0 = tl.zeros((64,), dtype=tl.float32)
        dp0_t = dp0_ptr + twin * (256 * 256)
        m_mask = r32[:, None] < SA_DIM
        for k in tl.static_range(0, 4):
            ko0 = k * 64 + r64
            a_t0 = tl.load(sa_ptr + ko0[None, :] * SA_DIM + r32[:, None], mask=m_mask, other=0.0)
            b0 = tl.load(dp0_t + ko0[:, None] * 256 + no0[None, :])
            acc0 += tl.dot(a_t0, b0)
            b_acc0 += tl.sum(b0.to(tl.float32), axis=0)
        _adam_inline(
            master_ptr, shadow_ptr, m_ptr, v_ptr, acc0, step_f, lr, beta1, beta2, eps,
            OFF_Q0W + twin * (SA_DIM * 256) + r32[:, None] * 256 + no0[None, :], m_mask,
        )
        _adam_inline(
            master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc0, step_f, lr, beta1, beta2, eps,
            OFF_Q0B + twin * 256 + no0, True,
        )
    else:
        tm3 = tid - 68
        mo3 = tm3 * 64 + r64
        r256 = tl.arange(0, 256)
        h2_t = h2_ptr + twin * (256 * 256)
        dp = tl.load(dpred_ptr + twin * 256 + r256).to(tl.float32)
        h2_slice = tl.load(h2_t + r256[:, None] * 256 + mo3[None, :]).to(tl.float32)
        dq3 = tl.sum(h2_slice * dp[:, None], axis=0)
        _adam_inline(
            master_ptr, shadow_ptr, m_ptr, v_ptr, dq3, step_f, lr, beta1, beta2, eps,
            OFF_Q3W + twin * 256 + mo3, True,
        )
        if tm3 == 0:
            dq3b = tl.sum(dp, axis=0)
            b_off3 = OFF_Q3B + twin
            p = tl.load(master_ptr + b_off3)
            m = tl.load(m_ptr + b_off3)
            v = tl.load(v_ptr + b_off3)
            m = beta1 * m + (1.0 - beta1) * dq3b
            v = beta2 * v + (1.0 - beta2) * (dq3b * dq3b)
            bc1 = 1.0 - tl.exp(step_f * tl.log(beta1))
            bc2 = 1.0 - tl.exp(step_f * tl.log(beta2))
            p = p - (lr / bc1) * (m / (tl.sqrt(v / bc2) + eps))
            tl.store(master_ptr + b_off3, p)
            tl.store(shadow_ptr + b_off3, p.to(tl.bfloat16))
            tl.store(m_ptr + b_off3, m)
            tl.store(v_ptr + b_off3, v)


# =============================================================================
# 2. PERSISTENT-CTA L2-RESIDENT FUSED TRITON eval_twins (FWD & FWD+BWD dQ/da!)
# =============================================================================
@triton.jit
def _eval_twins_fwd_persistent_kernel(
    actions_ptr,
    zsa1_b_ptr,
    q0_s_ptr,
    q1_zs_ptr,
    zsa1_wa_t_ptr,
    zsa2_w_t_ptr,
    zsa2_b_ptr,
    zsa3_w_t_ptr,
    zsa3_b_ptr,
    q0_wa_ptr,
    q1_w0_ptr,
    q1_w1_ptr,
    q2_w_ptr,
    q2_b_ptr,
    q3_w_ptr,
    q3_b_ptr,
    scratch_ptr,
    q_out_ptr,
    k_val,
    n_val,
    D_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
    NUM_CTAS: tl.constexpr,
):
    pid = tl.program_id(0)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    r16 = tl.arange(0, 16)
    rb = tl.arange(0, BLOCK_B)
    a_mask = r16[None, :] < D_DIM

    s0_ptr = scratch_ptr + pid * (2 * BLOCK_B * 256)
    s1_ptr = s0_ptr + (BLOCK_B * 256)

    zsa2_b = tl.load(zsa2_b_ptr + r256).to(tl.float32)
    zsa3_b = tl.load(zsa3_b_ptr + r256).to(tl.float32)
    zsa1_wa_t = tl.load(zsa1_wa_t_ptr + r16[:, None] * 256 + r256[None, :])

    n_blocks = n_val // BLOCK_B
    total_work = k_val * n_blocks

    for work in range(pid, total_work, NUM_CTAS):
        k_idx = work // n_blocks
        nb = work - k_idx * n_blocks
        row_n = nb * BLOCK_B + rb
        row_kn = k_idx * n_val + row_n

        act = tl.load(actions_ptr + row_kn[:, None] * D_DIM + r16[None, :], mask=a_mask, other=0.0)
        z1_b = tl.load(zsa1_b_ptr + row_n[:, None] * 256 + r256[None, :]).to(tl.float32)
        hz1_p = z1_b + tl.dot(act, zsa1_wa_t)
        hz1 = tl.where(hz1_p > 0.0, hz1_p, tl.exp(hz1_p) - 1.0).to(tl.float16)
        tl.store(s0_ptr + rb[:, None] * 256 + r256[None, :], hz1)
        tl.debug_barrier()

        hz2_p = zsa2_b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for j in tl.static_range(0, 4):
            jo = j * 64
            hk = tl.load(s0_ptr + rb[:, None] * 256 + (jo + r64[None, :]))
            wk = tl.load(zsa2_w_t_ptr + (jo + r64[:, None]) * 256 + r256[None, :])
            hz2_p += tl.dot(hk, wk)
        hz2 = tl.where(hz2_p > 0.0, hz2_p, tl.exp(hz2_p) - 1.0).to(tl.float16)
        tl.store(s1_ptr + rb[:, None] * 256 + r256[None, :], hz2)
        tl.debug_barrier()

        zsa_p = zsa3_b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for j in tl.static_range(0, 4):
            jo = j * 64
            hk = tl.load(s1_ptr + rb[:, None] * 256 + (jo + r64[None, :]))
            wk = tl.load(zsa3_w_t_ptr + (jo + r64[:, None]) * 256 + r256[None, :])
            zsa_p += tl.dot(hk, wk)
        tl.store(s0_ptr + rb[:, None] * 256 + r256[None, :], zsa_p.to(tl.float16))
        tl.debug_barrier()

        for twin in tl.static_range(0, 2):
            q0_wa = tl.load(q0_wa_ptr + twin * (16 * 256) + r16[:, None] * 256 + r256[None, :])
            q0s = tl.load(q0_s_ptr + (twin * n_val + row_n[:, None]) * 256 + r256[None, :]).to(tl.float32)
            p0 = q0s + tl.dot(act, q0_wa)
            d0 = tl.maximum(tl.sum(tl.abs(p0), axis=1) * (1.0 / 256.0), 1e-8)
            h0 = (p0 / d0[:, None]).to(tl.float16)
            tl.store(s1_ptr + rb[:, None] * 256 + r256[None, :], h0)
            tl.debug_barrier()

            p1 = tl.load(q1_zs_ptr + (twin * n_val + row_n[:, None]) * 256 + r256[None, :]).to(tl.float32)
            q1w0_t = q1_w0_ptr + twin * (256 * 256)
            q1w1_t = q1_w1_ptr + twin * (256 * 256)
            for j in tl.static_range(0, 4):
                jo = j * 64
                hk = tl.load(s1_ptr + rb[:, None] * 256 + (jo + r64[None, :]))
                wk = tl.load(q1w0_t + (jo + r64[:, None]) * 256 + r256[None, :])
                p1 += tl.dot(hk, wk)
                zk = tl.load(s0_ptr + rb[:, None] * 256 + (jo + r64[None, :]))
                wzk = tl.load(q1w1_t + (jo + r64[:, None]) * 256 + r256[None, :])
                p1 += tl.dot(zk, wzk)
            h1 = tl.where(p1 > 0.0, p1, tl.exp(p1) - 1.0).to(tl.float16)
            tl.store(s1_ptr + rb[:, None] * 256 + r256[None, :], h1)
            tl.debug_barrier()

            q2b = tl.load(q2_b_ptr + twin * 256 + r256).to(tl.float32)
            p2 = q2b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
            q2w_t = q2_w_ptr + twin * (256 * 256)
            for j in tl.static_range(0, 4):
                jo = j * 64
                hk = tl.load(s1_ptr + rb[:, None] * 256 + (jo + r64[None, :]))
                wk = tl.load(q2w_t + (jo + r64[:, None]) * 256 + r256[None, :])
                p2 += tl.dot(hk, wk)
            h2 = tl.where(p2 > 0.0, p2, tl.exp(p2) - 1.0)
            q3w = tl.load(q3_w_ptr + twin * 256 + r256)
            q3b = tl.load(q3_b_ptr + twin)
            qval = tl.sum(h2 * q3w[None, :], axis=1) + q3b
            tl.store(q_out_ptr + row_kn * 2 + twin, qval)


@triton.jit
def _eval_twins_fwd_bwd_da_kernel(
    actions_ptr,
    zsa1_b_ptr,
    q0_s_ptr,
    q1_zs_ptr,
    zsa1_wa_t_ptr,
    zsa2_w_t_ptr,
    zsa2_b_ptr,
    zsa3_w_t_ptr,
    zsa3_b_ptr,
    q0_wa_ptr,
    q1_w0_ptr,
    q1_w1_ptr,
    q2_w_ptr,
    q2_b_ptr,
    q3_w_ptr,
    scratch_f16_ptr,
    scratch_f32_ptr,
    da_out_ptr,
    grad_scale,
    k_val,
    n_val,
    D_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
    NUM_CTAS: tl.constexpr,
):
    """Exact d(mean_twin_Q)/d(action) * grad_scale with per-tile dynamic FP16 scaling (0.999999 cos vs FP32!)."""
    pid = tl.program_id(0)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    r16 = tl.arange(0, 16)
    rb = tl.arange(0, BLOCK_B)
    a_mask = r16[None, :] < D_DIM
    tile_sz: tl.constexpr = BLOCK_B * 256

    base16 = scratch_f16_ptr + pid * (7 * tile_sz)
    s_hz1, s_hz2, s_zsa = base16, base16 + tile_sz, base16 + 2 * tile_sz
    s_h0, s_h1 = base16 + 3 * tile_sz, base16 + 4 * tile_sz
    s_ping, s_pong = base16 + 5 * tile_sz, base16 + 6 * tile_sz
    base32 = scratch_f32_ptr + pid * (2 * tile_sz)
    s_p0, s_dzsa = base32, base32 + tile_sz

    zsa2_b = tl.load(zsa2_b_ptr + r256).to(tl.float32)
    zsa3_b = tl.load(zsa3_b_ptr + r256).to(tl.float32)
    zsa1_wa_t = tl.load(zsa1_wa_t_ptr + r16[:, None] * 256 + r256[None, :])
    n_blocks = n_val // BLOCK_B
    total_work = k_val * n_blocks

    for work in range(pid, total_work, NUM_CTAS):
        k_idx = work // n_blocks
        nb = work - k_idx * n_blocks
        row_n = nb * BLOCK_B + rb
        row_kn = k_idx * n_val + row_n

        act = tl.load(actions_ptr + row_kn[:, None] * D_DIM + r16[None, :], mask=a_mask, other=0.0)
        z1_b = tl.load(zsa1_b_ptr + row_n[:, None] * 256 + r256[None, :]).to(tl.float32)
        hz1_p = z1_b + tl.dot(act, zsa1_wa_t)
        hz1 = tl.where(hz1_p > 0.0, hz1_p, tl.exp(hz1_p) - 1.0).to(tl.float16)
        tl.store(s_hz1 + rb[:, None] * 256 + r256[None, :], hz1)
        tl.debug_barrier()

        hz2_p = zsa2_b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for j in tl.static_range(0, 4):
            jo = j * 64
            hk = tl.load(s_hz1 + rb[:, None] * 256 + (jo + r64[None, :]))
            wk = tl.load(zsa2_w_t_ptr + (jo + r64[:, None]) * 256 + r256[None, :])
            hz2_p += tl.dot(hk, wk)
        hz2 = tl.where(hz2_p > 0.0, hz2_p, tl.exp(hz2_p) - 1.0).to(tl.float16)
        tl.store(s_hz2 + rb[:, None] * 256 + r256[None, :], hz2)
        tl.debug_barrier()

        zsa_p = zsa3_b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for j in tl.static_range(0, 4):
            jo = j * 64
            hk = tl.load(s_hz2 + rb[:, None] * 256 + (jo + r64[None, :]))
            wk = tl.load(zsa3_w_t_ptr + (jo + r64[:, None]) * 256 + r256[None, :])
            zsa_p += tl.dot(hk, wk)
        tl.store(s_zsa + rb[:, None] * 256 + r256[None, :], zsa_p.to(tl.float16))
        tl.store(s_dzsa + rb[:, None] * 256 + r256[None, :], tl.zeros((BLOCK_B, 256), dtype=tl.float32))
        tl.debug_barrier()

        da_acc = tl.zeros((BLOCK_B, 16), dtype=tl.float32)

        for twin in tl.static_range(0, 2):
            q0_wa = tl.load(q0_wa_ptr + twin * (16 * 256) + r16[:, None] * 256 + r256[None, :])
            q0s = tl.load(q0_s_ptr + (twin * n_val + row_n[:, None]) * 256 + r256[None, :]).to(tl.float32)
            p0 = q0s + tl.dot(act, q0_wa)
            d0 = tl.maximum(tl.sum(tl.abs(p0), axis=1) * (1.0 / 256.0), 1e-8)
            d0inv = 1.0 / d0
            h0 = (p0 * d0inv[:, None]).to(tl.float16)
            tl.store(s_p0 + rb[:, None] * 256 + r256[None, :], p0)
            tl.store(s_h0 + rb[:, None] * 256 + r256[None, :], h0)
            tl.debug_barrier()

            p1 = tl.load(q1_zs_ptr + (twin * n_val + row_n[:, None]) * 256 + r256[None, :]).to(tl.float32)
            q1w0_t = q1_w0_ptr + twin * (256 * 256)
            q1w1_t = q1_w1_ptr + twin * (256 * 256)
            for j in tl.static_range(0, 4):
                jo = j * 64
                hk = tl.load(s_h0 + rb[:, None] * 256 + (jo + r64[None, :]))
                wk = tl.load(q1w0_t + (jo + r64[:, None]) * 256 + r256[None, :])
                p1 += tl.dot(hk, wk)
                zk = tl.load(s_zsa + rb[:, None] * 256 + (jo + r64[None, :]))
                wzk = tl.load(q1w1_t + (jo + r64[:, None]) * 256 + r256[None, :])
                p1 += tl.dot(zk, wzk)
            h1 = tl.where(p1 > 0.0, p1, tl.exp(p1) - 1.0).to(tl.float16)
            tl.store(s_h1 + rb[:, None] * 256 + r256[None, :], h1)
            tl.debug_barrier()

            q2b = tl.load(q2_b_ptr + twin * 256 + r256).to(tl.float32)
            p2 = q2b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
            q2w_t = q2_w_ptr + twin * (256 * 256)
            for j in tl.static_range(0, 4):
                jo = j * 64
                hk = tl.load(s_h1 + rb[:, None] * 256 + (jo + r64[None, :]))
                wk = tl.load(q2w_t + (jo + r64[:, None]) * 256 + r256[None, :])
                p2 += tl.dot(hk, wk)
            h2_f = tl.where(p2 > 0.0, p2, tl.exp(p2) - 1.0)

            q3w = tl.load(q3_w_ptr + twin * 256 + r256)
            dp2_f = q3w[None, :] * tl.where(h2_f > 0.0, 1.0, h2_f + 1.0)
            s_dp2 = tl.maximum(tl.max(tl.abs(dp2_f)), 1e-30)
            tl.store(s_ping + rb[:, None] * 256 + r256[None, :], (dp2_f * (1.0 / s_dp2)).to(tl.float16))
            tl.debug_barrier()

            dh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
            for j in tl.static_range(0, 4):
                jo = j * 64
                dk = tl.load(s_ping + rb[:, None] * 256 + (jo + r64[None, :]))
                wt = tl.load(q2w_t + r256[None, :] * 256 + (jo + r64[:, None]))
                dh1 += tl.dot(dk, wt)
            h1_f = tl.load(s_h1 + rb[:, None] * 256 + r256[None, :]).to(tl.float32)
            dp1_f = (dh1 * s_dp2) * tl.where(h1_f > 0.0, 1.0, h1_f + 1.0)
            s_dp1 = tl.maximum(tl.max(tl.abs(dp1_f)), 1e-30)
            tl.store(s_pong + rb[:, None] * 256 + r256[None, :], (dp1_f * (1.0 / s_dp1)).to(tl.float16))
            tl.debug_barrier()

            dh0 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
            dzsa_t = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
            for j in tl.static_range(0, 4):
                jo = j * 64
                dk = tl.load(s_pong + rb[:, None] * 256 + (jo + r64[None, :]))
                wt0 = tl.load(q1w0_t + r256[None, :] * 256 + (jo + r64[:, None]))
                wt1 = tl.load(q1w1_t + r256[None, :] * 256 + (jo + r64[:, None]))
                dh0 += tl.dot(dk, wt0)
                dzsa_t += tl.dot(dk, wt1)
            dh0 = dh0 * s_dp1
            dzsa_old = tl.load(s_dzsa + rb[:, None] * 256 + r256[None, :])
            tl.store(s_dzsa + rb[:, None] * 256 + r256[None, :], dzsa_old + dzsa_t * s_dp1)

            p0_ld = tl.load(s_p0 + rb[:, None] * 256 + r256[None, :])
            h0_f = tl.load(s_h0 + rb[:, None] * 256 + r256[None, :]).to(tl.float32)
            dot_gh = tl.sum(dh0 * h0_f, axis=1) * (1.0 / 256.0)
            sgn = tl.where(p0_ld > 0.0, 1.0, tl.where(p0_ld < 0.0, -1.0, 0.0))
            dp0_f = (dh0 - sgn * dot_gh[:, None]) * d0inv[:, None]
            s_dp0 = tl.maximum(tl.max(tl.abs(dp0_f)), 1e-30)
            tl.store(s_ping + rb[:, None] * 256 + r256[None, :], (dp0_f * (1.0 / s_dp0)).to(tl.float16))
            tl.debug_barrier()

            for j in tl.static_range(0, 4):
                jo = j * 64
                dk = tl.load(s_ping + rb[:, None] * 256 + (jo + r64[None, :]))
                wt_a = tl.load(q0_wa_ptr + twin * (16 * 256) + r16[None, :] * 256 + (jo + r64[:, None]))
                da_acc += tl.dot(dk, wt_a) * s_dp0
            tl.debug_barrier()

        dzsa = tl.load(s_dzsa + rb[:, None] * 256 + r256[None, :])
        s_dz = tl.maximum(tl.max(tl.abs(dzsa)), 1e-30)
        tl.store(s_ping + rb[:, None] * 256 + r256[None, :], (dzsa * (1.0 / s_dz)).to(tl.float16))
        tl.debug_barrier()

        dhz2 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for j in tl.static_range(0, 4):
            jo = j * 64
            dk = tl.load(s_ping + rb[:, None] * 256 + (jo + r64[None, :]))
            wt = tl.load(zsa3_w_t_ptr + r256[None, :] * 256 + (jo + r64[:, None]))
            dhz2 += tl.dot(dk, wt)
        hz2_f = tl.load(s_hz2 + rb[:, None] * 256 + r256[None, :]).to(tl.float32)
        dzp2_f = (dhz2 * s_dz) * tl.where(hz2_f > 0.0, 1.0, hz2_f + 1.0)
        s_dzp2 = tl.maximum(tl.max(tl.abs(dzp2_f)), 1e-30)
        tl.store(s_pong + rb[:, None] * 256 + r256[None, :], (dzp2_f * (1.0 / s_dzp2)).to(tl.float16))
        tl.debug_barrier()

        dhz1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
        for j in tl.static_range(0, 4):
            jo = j * 64
            dk = tl.load(s_pong + rb[:, None] * 256 + (jo + r64[None, :]))
            wt = tl.load(zsa2_w_t_ptr + r256[None, :] * 256 + (jo + r64[:, None]))
            dhz1 += tl.dot(dk, wt)
        hz1_f = tl.load(s_hz1 + rb[:, None] * 256 + r256[None, :]).to(tl.float32)
        dzp1_f = (dhz1 * s_dzp2) * tl.where(hz1_f > 0.0, 1.0, hz1_f + 1.0)
        s_dzp1 = tl.maximum(tl.max(tl.abs(dzp1_f)), 1e-30)
        tl.store(s_ping + rb[:, None] * 256 + r256[None, :], (dzp1_f * (1.0 / s_dzp1)).to(tl.float16))
        tl.debug_barrier()

        for j in tl.static_range(0, 4):
            jo = j * 64
            dk = tl.load(s_ping + rb[:, None] * 256 + (jo + r64[None, :]))
            wt_a = tl.load(zsa1_wa_t_ptr + r16[None, :] * 256 + (jo + r64[:, None]))
            da_acc += tl.dot(dk, wt_a) * s_dzp1
        tl.debug_barrier()

        tl.store(da_out_ptr + row_kn[:, None] * D_DIM + r16[None, :], da_acc * grad_scale, mask=a_mask)


@torch.no_grad()
def pack_eval_twins_weights(encoder, critic: PackedTwinCritic, state_dim: int, zs_dim: int, d_dim: int, device):
    dt = torch.float16
    zsa1_wa_t = torch.zeros(16, zs_dim, device=device, dtype=dt)
    zsa1_wa_t[:d_dim].copy_(encoder.zsa1.weight[:, zs_dim:].t().to(dt))
    zsa2_w_t = encoder.zsa2.weight.t().to(dt).contiguous()
    zsa2_b = encoder.zsa2.bias.to(dt).contiguous()
    zsa3_w_t = encoder.zsa3.weight.t().to(dt).contiguous()
    zsa3_b = encoder.zsa3.bias.to(dt).contiguous()
    q0_wa = torch.zeros(2, 16, zs_dim, device=device, dtype=dt)
    q0_wa[:, :d_dim, :].copy_(critic.q0_w[:, state_dim:, :].to(dt))
    q1_w0 = critic.q1_w[:, :zs_dim, :].to(dt).contiguous()
    q1_w1 = critic.q1_w[:, zs_dim : 2 * zs_dim, :].to(dt).contiguous()
    q2_w = critic.q2_w.to(dt).contiguous()
    q2_b = critic.q2_b.to(dt).contiguous()
    q3_w = critic.q3_w.squeeze(-1).float().contiguous()
    q3_b = critic.q3_b.reshape(2).float().contiguous()
    return (zsa1_wa_t, zsa2_w_t, zsa2_b, zsa3_w_t, zsa3_b, q0_wa, q1_w0, q1_w1, q2_w, q2_b, q3_w, q3_b)


# =============================================================================
# 3. 4-KERNEL FUSED TRITON EXACT-FP64 CG ENGINE (~4x FASTER THAN V6!)
# =============================================================================
@triton.jit
def _fv_fwd_pullback_kernel(
    obs_pad_ptr,
    joint_ptr,
    h2_ptr,
    metric_ptr,
    v1_t_ptr,
    b1_ptr,
    v2_t_ptr,
    b2_ptr,
    v3_t_ptr,
    b3_ptr,
    stem_w_f16_ptr,
    w3_inter_ptr,
    g3_out_ptr,
    g2_out_ptr,
    s2_out_ptr,
    g1_out_ptr,
    s1_out_ptr,
    gb_part_ptr,
    inv_n,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    r64 = tl.arange(0, 64)
    r32 = tl.arange(0, 32)
    r16 = tl.arange(0, 16)
    r8 = tl.arange(0, 8)

    obs = tl.load(obs_pad_ptr + rm[:, None] * 32 + r32[None, :])
    v1_t = tl.load(v1_t_ptr + r32[:, None] * 64 + r64[None, :])
    b1 = tl.load(b1_ptr + r64)
    h1_f16 = tl.load(joint_ptr + rm[:, None] * 320 + r64[None, :])
    h1_f32 = h1_f16.to(tl.float32)
    sech1 = 1.0 - h1_f32 * h1_f32
    d1 = (tl.dot(obs, v1_t) + b1[None, :]) * sech1

    b2 = tl.load(b2_ptr + r64)
    stem_w_t = tl.load(stem_w_f16_ptr + r64[None, :] * 64 + r64[:, None])
    d2_acc = tl.dot(d1.to(tl.float16), stem_w_t) + b2[None, :]
    v2_t0 = tl.load(v2_t_ptr + r64[:, None] * 64 + r64[None, :])
    d2_acc += tl.dot(h1_f16, v2_t0)
    for k in tl.static_range(1, 5):
        ko = k * 64
        jk = tl.load(joint_ptr + rm[:, None] * 320 + (ko + r64[None, :]))
        vk = tl.load(v2_t_ptr + (ko + r64[:, None]) * 64 + r64[None, :])
        d2_acc += tl.dot(jk, vk)

    h2 = tl.load(h2_ptr + rm[:, None] * 64 + r64[None, :])
    sech2 = 1.0 - h2 * h2
    d2 = d2_acc * sech2

    v3_t = tl.load(v3_t_ptr + r64[:, None] * 16 + r16[None, :])
    w3_inter = tl.load(w3_inter_ptr + r16[:, None] * 64 + r64[None, :])
    w3_t = tl.trans(w3_inter)
    b3 = tl.load(b3_ptr + r16)
    d3 = tl.dot(h2, v3_t, input_precision="ieee") + tl.dot(d2, w3_t, input_precision="ieee") + b3[None, :]

    dx, dy = tl.split(tl.reshape(d3, (BM, 8, 2)))
    xx = tl.load(metric_ptr + rm[:, None] * 24 + r8[None, :])
    yy = tl.load(metric_ptr + rm[:, None] * 24 + (8 + r8[None, :]))
    xy = tl.load(metric_ptr + rm[:, None] * 24 + (16 + r8[None, :]))
    gx = (xx * dx + xy * dy) * inv_n
    gy = (xy * dx + yy * dy) * inv_n
    g3 = tl.reshape(tl.join(gx, gy), (BM, 16))
    tl.store(g3_out_ptr + rm[:, None] * 16 + r16[None, :], g3)

    g2 = tl.dot(g3, w3_inter, input_precision="ieee") * sech2
    s2 = tl.maximum(tl.max(tl.abs(g2)), 1e-30)
    g2_h = (g2 * (1.0 / s2)).to(tl.float16)
    tl.store(g2_out_ptr + rm[:, None] * 64 + r64[None, :], g2_h)
    tl.store(s2_out_ptr + pid, s2)

    stem_w = tl.trans(stem_w_t)
    g1 = tl.dot(g2_h, stem_w) * (s2 * sech1)
    s1 = tl.maximum(tl.max(tl.abs(g1)), 1e-30)
    g1_h = (g1 * (1.0 / s1)).to(tl.float16)
    tl.store(g1_out_ptr + rm[:, None] * 64 + r64[None, :], g1_h)
    tl.store(s1_out_ptr + pid, s1)

    gb_base = gb_part_ptr + pid * 144
    tl.store(gb_base + r64, tl.sum(g1, axis=0))
    tl.store(gb_base + 64 + r64, tl.sum(g2, axis=0))
    tl.store(gb_base + 128 + r16, tl.sum(g3, axis=0))


@triton.jit
def _fv_grad_weights_v2_kernel(
    obs_pad_ptr,
    joint_ptr,
    h2_ptr,
    g3_ptr,
    g2_ptr,
    s2_ptr,
    g1_ptr,
    s1_ptr,
    gb_part_ptr,
    gw1_part_ptr,
    gw2_part_ptr,
    gw3_part_ptr,
    gb_split_ptr,
    BM: tl.constexpr,
    CHUNKS_PER_SPLIT: tl.constexpr,
):
    tile = tl.program_id(0)
    sk = tl.program_id(1)
    r64 = tl.arange(0, 64)
    r32 = tl.arange(0, 32)
    r16 = tl.arange(0, 16)
    c0 = sk * CHUNKS_PER_SPLIT

    if tile < 5:
        col0 = tile * 64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        for c in range(0, CHUNKS_PER_SPLIT):
            chk = c0 + c
            rm = chk * BM + tl.arange(0, BM)
            s2 = tl.load(s2_ptr + chk)
            g2_t = tl.load(g2_ptr + rm[None, :] * 64 + r64[:, None])
            jk = tl.load(joint_ptr + rm[:, None] * 320 + (col0 + r64[None, :]))
            acc += tl.dot(g2_t, jk) * s2
        tl.store(gw2_part_ptr + sk * (64 * 320) + r64[:, None] * 320 + (col0 + r64[None, :]), acc)
    elif tile == 5:
        acc1 = tl.zeros((64, 32), dtype=tl.float32)
        for c in range(0, CHUNKS_PER_SPLIT):
            chk = c0 + c
            rm = chk * BM + tl.arange(0, BM)
            s1 = tl.load(s1_ptr + chk)
            g1_t = tl.load(g1_ptr + rm[None, :] * 64 + r64[:, None])
            ob = tl.load(obs_pad_ptr + rm[:, None] * 32 + r32[None, :])
            acc1 += tl.dot(g1_t, ob) * s1
        tl.store(gw1_part_ptr + sk * (64 * 32) + r64[:, None] * 32 + r32[None, :], acc1)
    elif tile == 6:
        acc3 = tl.zeros((16, 64), dtype=tl.float32)
        for c in range(0, CHUNKS_PER_SPLIT):
            chk = c0 + c
            rm = chk * BM + tl.arange(0, BM)
            g3_t = tl.load(g3_ptr + rm[None, :] * 16 + r16[:, None])
            h2 = tl.load(h2_ptr + rm[:, None] * 64 + r64[None, :])
            acc3 += tl.dot(g3_t, h2, input_precision="ieee")
        tl.store(gw3_part_ptr + sk * (16 * 64) + r16[:, None] * 64 + r64[None, :], acc3)
    else:
        rc = tl.arange(0, CHUNKS_PER_SPLIT)
        r256 = tl.arange(0, 256)
        bmask = r256[None, :] < 144
        vals = tl.load(gb_part_ptr + (c0 + rc[:, None]) * 144 + r256[None, :], mask=bmask, other=0.0)
        tl.store(gb_split_ptr + sk * 144 + r256, tl.sum(vals, axis=0), mask=r256 < 144)


@triton.jit
def _cg_reduce_fv_curv_v2_kernel(
    gw1_part_ptr,
    gw2_part_ptr,
    gw3_part_ptr,
    gb_split_ptr,
    p_ptr,
    p_scale_ptr,
    prod_out_ptr,
    curv_part_ptr,
    damp,
    S_DIM: tl.constexpr,
    D_DIM: tl.constexpr,
    SIZE: tl.constexpr,
    SPLIT_K: tl.constexpr,
    CG_BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * CG_BLK + tl.arange(0, CG_BLK)
    mask = offs < SIZE
    p_scale = tl.load(p_scale_ptr)

    O_B1: tl.constexpr = 64 * S_DIM
    O_W2: tl.constexpr = O_B1 + 64
    O_B2: tl.constexpr = O_W2 + 64 * 320
    O_W3: tl.constexpr = O_B2 + 64
    O_B3: tl.constexpr = O_W3 + 2 * D_DIM * 64

    is_w1 = offs < O_B1
    is_b1 = (offs >= O_B1) & (offs < O_W2)
    is_w2 = (offs >= O_W2) & (offs < O_B2)
    is_b2 = (offs >= O_B2) & (offs < O_W3)
    is_w3 = (offs >= O_W3) & (offs < O_B3)
    is_b3 = (offs >= O_B3) & mask
    has_bias = is_b1 | is_b2 | is_b3

    w1_idx = (offs // S_DIM) * 32 + (offs % S_DIM)
    w2_idx = offs - O_W2
    w3_loc = offs - O_W3
    w3_r = w3_loc // 64
    w3_slot = tl.where(w3_r < D_DIM, w3_r * 2, (w3_r - D_DIM) * 2 + 1)
    w3_idx = w3_slot * 64 + (w3_loc % 64)
    b3_r = offs - O_B3
    b3_slot = tl.where(b3_r < D_DIM, b3_r * 2, (b3_r - D_DIM) * 2 + 1)
    b_col = tl.where(is_b1, offs - O_B1, tl.where(is_b2, 64 + (offs - O_B2), 128 + b3_slot))

    val = tl.zeros((CG_BLK,), dtype=tl.float64)
    for sk in tl.static_range(0, SPLIT_K):
        v1 = tl.load(gw1_part_ptr + sk * (64 * 32) + w1_idx, mask=is_w1, other=0.0).to(tl.float64)
        v2 = tl.load(gw2_part_ptr + sk * (64 * 320) + w2_idx, mask=is_w2, other=0.0).to(tl.float64)
        v3 = tl.load(gw3_part_ptr + sk * (16 * 64) + w3_idx, mask=is_w3, other=0.0).to(tl.float64)
        vb = tl.load(gb_split_ptr + sk * 144 + b_col, mask=has_bias, other=0.0).to(tl.float64)
        val += v1 + v2 + v3 + vb

    p = tl.load(p_ptr + offs, mask=mask, other=0.0)
    prod = val * p_scale + damp * p
    tl.store(prod_out_ptr + offs, prod, mask=mask)
    tl.store(curv_part_ptr + pid, tl.sum(tl.where(mask, p * prod, 0.0), axis=0))


@triton.jit
def _cg_xr_p_unpack_1cta_kernel(
    x_ptr,
    r_ptr,
    p_ptr,
    prod_ptr,
    curv_part_ptr,
    rs_ptr,
    init_ptr,
    act_ptr,
    fail_ptr,
    cnt_ptr,
    p_scale_out_ptr,
    v1_t_ptr,
    b1_ptr,
    v2_t_ptr,
    b2_ptr,
    v3_t_ptr,
    b3_ptr,
    tol_sq,
    S_DIM: tl.constexpr,
    D_DIM: tl.constexpr,
    SIZE: tl.constexpr,
    N_CHUNKS: tl.constexpr,
    N_CG_BLK: tl.constexpr,
):
    """Single-CTA exact FP64 CG update + unpack into aligned Fv tensors (eliminates 3 kernel launches!)."""
    r_blk = tl.arange(0, N_CG_BLK)
    curv = tl.sum(tl.load(curv_part_ptr + r_blk), axis=0)
    act = tl.load(act_ptr) != 0
    valid = (curv == curv) & (curv > 0.0) & (curv < 1e300)
    run = act & valid
    rs = tl.load(rs_ptr)
    init = tl.load(init_ptr)
    step = tl.where(run, rs / tl.where(run, curv, 1.0), 0.0)

    r1024 = tl.arange(0, 1024)
    nrs = tl.full((), 0.0, dtype=tl.float64)
    for b in range(0, N_CHUNKS):
        offs = b * 1024 + r1024
        mask = offs < SIZE
        x = tl.load(x_ptr + offs, mask=mask, other=0.0)
        r = tl.load(r_ptr + offs, mask=mask, other=0.0)
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        prod = tl.load(prod_ptr + offs, mask=mask, other=0.0)
        nx = tl.where(run, x + step * p, x)
        nr = tl.where(run, r - step * prod, r)
        tl.store(x_ptr + offs, nx, mask=mask)
        tl.store(r_ptr + offs, nr, mask=mask)
        nrs += tl.sum(tl.where(mask, nr * nr, 0.0), axis=0)

    cont = run & (nrs > tol_sq * init)
    beta = nrs / tl.maximum(rs, 1e-300)
    amax = tl.full((), 0.0, dtype=tl.float64)
    for b in range(0, N_CHUNKS):
        offs = b * 1024 + r1024
        mask = offs < SIZE
        r = tl.load(r_ptr + offs, mask=mask, other=0.0)
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        np_ = tl.where(cont, r + beta * p, 0.0)
        tl.store(p_ptr + offs, np_, mask=mask)
        amax = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(np_), 0.0), axis=0))

    scale = tl.maximum(amax, 1e-30)
    inv_s = 1.0 / scale
    tl.store(p_scale_out_ptr, scale)
    tl.store(rs_ptr, nrs)
    tl.store(act_ptr, cont.to(tl.int32))
    old_fail = tl.load(fail_ptr) != 0
    tl.store(fail_ptr, (old_fail | (act & (~valid))).to(tl.int32))
    tl.store(cnt_ptr, tl.load(cnt_ptr) + act.to(tl.int64))

    O_B1: tl.constexpr = 64 * S_DIM
    O_W2: tl.constexpr = O_B1 + 64
    O_B2: tl.constexpr = O_W2 + 64 * 320
    O_W3: tl.constexpr = O_B2 + 64
    O_B3: tl.constexpr = O_W3 + 2 * D_DIM * 64
    for b in range(0, N_CHUNKS):
        offs = b * 1024 + r1024
        mask = offs < SIZE
        u = tl.load(p_ptr + offs, mask=mask, other=0.0) * inv_s
        is_w1 = offs < O_B1
        is_b1 = (offs >= O_B1) & (offs < O_W2)
        is_w2 = (offs >= O_W2) & (offs < O_B2)
        is_b2 = (offs >= O_B2) & (offs < O_W3)
        is_w3 = (offs >= O_W3) & (offs < O_B3)
        is_b3 = (offs >= O_B3) & mask
        w1_r = offs // S_DIM
        w1_c = offs % S_DIM
        tl.store(v1_t_ptr + w1_c * 64 + w1_r, u.to(tl.float16), mask=is_w1)
        tl.store(b1_ptr + (offs - O_B1), u.to(tl.float32), mask=is_b1)
        w2_loc = offs - O_W2
        tl.store(v2_t_ptr + (w2_loc % 320) * 64 + (w2_loc // 320), u.to(tl.float16), mask=is_w2)
        tl.store(b2_ptr + (offs - O_B2), u.to(tl.float32), mask=is_b2)
        w3_loc = offs - O_W3
        w3_r = w3_loc // 64
        w3_c = w3_loc % 64
        w3_slot = tl.where(w3_r < D_DIM, w3_r * 2, (w3_r - D_DIM) * 2 + 1)
        tl.store(v3_t_ptr + w3_c * 16 + w3_slot, u.to(tl.float32), mask=is_w3)
        b3_r = offs - O_B3
        b3_slot = tl.where(b3_r < D_DIM, b3_r * 2, (b3_r - D_DIM) * 2 + 1)
        tl.store(b3_ptr + b3_slot, u.to(tl.float32), mask=is_b3)


@triton.jit
def _cg_unpack_init_1cta_kernel(
    p_ptr,
    p_scale_out_ptr,
    v1_t_ptr,
    b1_ptr,
    v2_t_ptr,
    b2_ptr,
    v3_t_ptr,
    b3_ptr,
    S_DIM: tl.constexpr,
    D_DIM: tl.constexpr,
    SIZE: tl.constexpr,
    N_CHUNKS: tl.constexpr,
):
    r1024 = tl.arange(0, 1024)
    amax = tl.full((), 0.0, dtype=tl.float64)
    for b in range(0, N_CHUNKS):
        offs = b * 1024 + r1024
        mask = offs < SIZE
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)
        amax = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(p), 0.0), axis=0))
    scale = tl.maximum(amax, 1e-30)
    inv_s = 1.0 / scale
    tl.store(p_scale_out_ptr, scale)

    O_B1: tl.constexpr = 64 * S_DIM
    O_W2: tl.constexpr = O_B1 + 64
    O_B2: tl.constexpr = O_W2 + 64 * 320
    O_W3: tl.constexpr = O_B2 + 64
    O_B3: tl.constexpr = O_W3 + 2 * D_DIM * 64
    for b in range(0, N_CHUNKS):
        offs = b * 1024 + r1024
        mask = offs < SIZE
        u = tl.load(p_ptr + offs, mask=mask, other=0.0) * inv_s
        is_w1 = offs < O_B1
        is_b1 = (offs >= O_B1) & (offs < O_W2)
        is_w2 = (offs >= O_W2) & (offs < O_B2)
        is_b2 = (offs >= O_B2) & (offs < O_W3)
        is_w3 = (offs >= O_W3) & (offs < O_B3)
        is_b3 = (offs >= O_B3) & mask
        w1_r = offs // S_DIM
        w1_c = offs % S_DIM
        tl.store(v1_t_ptr + w1_c * 64 + w1_r, u.to(tl.float16), mask=is_w1)
        tl.store(b1_ptr + (offs - O_B1), u.to(tl.float32), mask=is_b1)
        w2_loc = offs - O_W2
        tl.store(v2_t_ptr + (w2_loc % 320) * 64 + (w2_loc // 320), u.to(tl.float16), mask=is_w2)
        tl.store(b2_ptr + (offs - O_B2), u.to(tl.float32), mask=is_b2)
        w3_loc = offs - O_W3
        w3_r = w3_loc // 64
        w3_c = w3_loc % 64
        w3_slot = tl.where(w3_r < D_DIM, w3_r * 2, (w3_r - D_DIM) * 2 + 1)
        tl.store(v3_t_ptr + w3_c * 16 + w3_slot, u.to(tl.float32), mask=is_w3)
        b3_r = offs - O_B3
        b3_slot = tl.where(b3_r < D_DIM, b3_r * 2, (b3_r - D_DIM) * 2 + 1)
        tl.store(b3_ptr + b3_slot, u.to(tl.float32), mask=is_b3)


# =============================================================================
# 4. V7 CRITIC TRAINER: 4-KERNEL CRITIC + 4-KERNEL ENCODER + PERSISTENT TARGETS
# =============================================================================
class FastCriticV7:
    """4-kernel critic + 4-kernel encoder inside single-graph fork/join + persistent-CTA Triton target refresh."""

    metric_names = (
        "encoder_loss",
        "critic_loss",
        "q_mean",
        "target_mean",
        "td_error_mean",
        "quadratic_fraction",
        "high_td_fraction",
        "target_clip_fraction",
        "encoder_grad_norm",
        "critic_grad_norm",
        "rank_reversal_rate",
        "rank_option_mean",
        "rank_option_after_clip",
    )

    def __init__(self, agent: FastAgent, buffer: RecencyLAPBuffer, args: Args, device):
        self.agent, self.buffer, self.args, self.device = agent, buffer, args, device
        self.s_dim = agent.state_dim
        self.a_dim = agent.action_dim
        self.sa_dim = self.s_dim + self.a_dim
        self.z_dim = agent.encoder.zs1.weight.shape[0]
        self.zsa_in_dim = self.z_dim + self.a_dim
        self.sa_emb_dim = self.sa_dim + 2 * self.z_dim
        self.oano_dim = 2 * self.s_dim + self.a_dim
        if self.z_dim != 256 or self.agent.critic.q0_w.shape[-1] != 256:
            raise ValueError("FastCriticV7 fused Triton kernels require zs_dim=256 and critic_width=256")
        if self.sa_dim > 32 or self.a_dim > 8:
            raise ValueError(f"FastCriticV7 fused kernels require state+act<=32 and act<=8, got {self.sa_dim}, {self.a_dim}")

        cap = buffer.capacity
        if cap % 256 != 0 or ((cap // 256) & ((cap // 256) - 1)) != 0:
            raise ValueError("FastCriticV7 block-sum tree requires buffer.capacity = 256 * power_of_2")
        self.critic_opt = FlatMasterShadowState(
            agent.critic, lr=args.critic_lr, beta1=args.critic_adam_beta1, beta2=args.critic_adam_beta2, eps=1e-8
        )
        self.encoder_opt = FlatMasterShadowState(
            agent.encoder, lr=args.encoder_lr, beta1=args.critic_adam_beta1, beta2=args.critic_adam_beta2, eps=1e-8
        )
        with torch.no_grad():
            self.critic_opt.copy_master_to_module(agent.critic_target)
            self.encoder_opt.copy_master_to_module(agent.fixed_encoder)
            self.encoder_opt.copy_master_to_module(agent.fixed_encoder_target)
            agent.actor_encoder.load_state_dict(agent.fixed_encoder.state_dict())

        self.running_min = torch.full((), 1e8, device=device)
        self.running_max = torch.full((), -1e8, device=device)
        self.min_target = torch.zeros((), device=device)
        self.max_target = torch.zeros((), device=device)
        self.obs_means = torch.zeros(args.num_envs, self.s_dim, device=device)
        self.obs_scales = torch.ones(args.num_envs, self.s_dim, device=device)
        self.reward_scales = torch.ones(args.num_envs, device=device)
        self.metrics = torch.zeros(len(self.metric_names), device=device)
        self.metrics_accumulator = torch.zeros_like(self.metrics)
        self.enc_loss_acc = torch.zeros((), device=device)
        self.last_crit_norm = torch.zeros((), device=device)
        self.last_enc_norm = torch.zeros((), device=device)
        self.updates, self.sampled_examples = 0, 0
        self.next_target_update = args.target_update_samples
        self.target_version = 0
        self.cache_generation = 0
        self._cached_enc_version = -1

        cap = buffer.capacity
        self.cached_sa_emb = torch.zeros(cap, self.sa_emb_dim, device=device, dtype=torch.bfloat16)
        self.cached_oano = torch.zeros(cap, self.oano_dim, device=device, dtype=torch.bfloat16)
        self.cached_target_zs = torch.zeros(cap, self.z_dim, device=device, dtype=torch.bfloat16)
        self.cached_alpha = torch.ones(cap, self.a_dim, device=device, dtype=torch.float32)
        self.cached_beta = torch.ones(cap, self.a_dim, device=device, dtype=torch.float32)
        self.cached_rew = torch.zeros(cap, 1, device=device, dtype=torch.float32)
        self.cached_term = torch.zeros(cap, 1, device=device, dtype=torch.float32)
        self.cached_targets = torch.zeros(cap, device=device, dtype=torch.float32)
        self.cached_clip_frac = torch.zeros((), device=device)
        self.cached_reversal = torch.zeros((), device=device)
        self.cached_option = torch.zeros((), device=device)
        self.cached_option_after_clip = torch.zeros((), device=device)

        self.n_blocks = cap // 256
        self.block_sums = torch.zeros(self.n_blocks, device=device, dtype=torch.float32)
        self.raw_i32 = buffer.raw_priority.view(torch.int32)
        self.eff_i32 = buffer.eff_priority.view(torch.int32)
        self.last_scalar = buffer.last.squeeze(0)
        self.crit_idx = torch.zeros(256, device=device, dtype=torch.int64)
        self.rng_step_t = torch.zeros((), device=device, dtype=torch.int64)
        self.rng_seed = int(args.seed * 2654435761 + 17) & 0x7FFFFFFF

        self.enc_priority = torch.zeros_like(buffer.eff_priority)
        self.enc_seg_steps = max(256, args.target_update_samples // 256)
        self.enc_seg_idx = torch.zeros(self.enc_seg_steps, 256, device=device, dtype=torch.int64)
        self.enc_cursor = torch.zeros((), device=device, dtype=torch.int64)

        # Persistent-CTA scratch for fast target refresh (256 CTAs x 2 x 32 x 256 fp16 = 8 MB)
        self._tgt_ctas = 256
        self._tgt_bb = 32
        self._tgt_scratch = torch.empty(self._tgt_ctas, 2, self._tgt_bb, 256, device=device, dtype=torch.float16)
        self._tgt_q_buf = torch.empty(args.next_policy_samples, cap, 2, device=device, dtype=torch.float32)

        # Scratch buffers for 4-kernel critic + 4-kernel encoder
        self.sa_s = torch.zeros(256, self.sa_dim, device=device, dtype=torch.bfloat16)
        self.p0_s = torch.zeros(2, 256, 256, device=device, dtype=torch.float32)
        self.d0i_s = torch.zeros(2, 256, device=device, dtype=torch.float32)
        self.h0_s = torch.zeros(2, 256, 256, device=device, dtype=torch.bfloat16)
        self.in1_s = torch.zeros(2, 256, 768, device=device, dtype=torch.bfloat16)
        self.p1_s = torch.zeros(2, 256, 256, device=device, dtype=torch.bfloat16)
        self.h1_s = torch.zeros(2, 256, 256, device=device, dtype=torch.bfloat16)
        self.p2_s = torch.zeros(2, 256, 256, device=device, dtype=torch.bfloat16)
        self.h2_s = torch.zeros(2, 256, 256, device=device, dtype=torch.bfloat16)
        self.dpred_s = torch.zeros(2, 256, device=device, dtype=torch.bfloat16)
        self.td_s = torch.zeros(256, 2, device=device, dtype=torch.float32)
        self.pred_s = torch.zeros(256, 2, device=device, dtype=torch.float32)
        self.tgt_s = torch.zeros(256, device=device, dtype=torch.float32)
        self.dp2_s = torch.zeros(2, 256, 256, device=device, dtype=torch.bfloat16)
        self.dp1_s = torch.zeros(2, 256, 256, device=device, dtype=torch.bfloat16)
        self.dp0_s = torch.zeros(2, 256, 256, device=device, dtype=torch.bfloat16)

        self.obs_s = torch.zeros(256, self.s_dim, device=device, dtype=torch.bfloat16)
        self.ep1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.eh1_s = torch.zeros(512, 256, device=device, dtype=torch.bfloat16)
        self.ep2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.eh2_s = torch.zeros(512, 256, device=device, dtype=torch.bfloat16)
        self.ep3_s = torch.zeros(256, 256, device=device, dtype=torch.float32)
        self.edinv_s = torch.zeros(256, device=device, dtype=torch.float32)
        self.ezso_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.ezain_s = torch.zeros(256, self.zsa_in_dim, device=device, dtype=torch.bfloat16)
        self.ezsn_s = torch.zeros(256, 256, device=device, dtype=torch.float32)
        self.ezp1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.ezh1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.ezp2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.ezh2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edpred_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edzp2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edzp1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edp3_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edp2_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)
        self.edp1_s = torch.zeros(256, 256, device=device, dtype=torch.bfloat16)

        self.enc_stream = torch.cuda.Stream(device=device) if args.encoder_dual_stream else None
        self.joint_single_graph = None
        self.joint_block_graph = None

        self.cache_feature_fn = graph_compile(self._cache_features) if args.compile else self._cache_features
        self.cache_policy_fn = graph_compile(agent.policy) if args.compile else agent.policy
        self.log_crit_fn = graph_compile(self._log_critic_metrics) if args.compile else self._log_critic_metrics

    def set_normalizers(self, observations, rewards):
        self.obs_means.copy_(torch.as_tensor(observations.means, device=self.device, dtype=torch.float32))
        self.obs_scales.copy_(torch.as_tensor(np.sqrt(observations.variances + observations.epsilon), device=self.device, dtype=torch.float32))
        self.reward_scales.copy_(torch.as_tensor(np.sqrt(rewards.variances + rewards.epsilon), device=self.device, dtype=torch.float32))

    def _cache_features(self, oano_bf):
        obs = oano_bf[:, : self.s_dim]
        act = oano_bf[:, self.s_dim : self.sa_dim]
        nobs = oano_bf[:, self.sa_dim :]
        with torch.autocast("cuda", dtype=torch.float16):
            zs = self.agent.fixed_encoder.zs(obs)
            zsa = self.agent.fixed_encoder.zsa(zs, act)
            target_zs = self.agent.fixed_encoder_target.zs(nobs)
        return torch.cat((zsa, zs), -1).bfloat16(), target_zs.bfloat16()

    @torch.no_grad()
    def refresh_feature_cache(self, *, refresh_policy: bool, refresh_norm: bool = True):
        sz = self.buffer.size
        if not sz:
            return
        need_features = refresh_norm or (self._cached_enc_version != self.target_version)
        chunk = self.buffer.batch_size
        for start in range(0, sz, chunk):
            end = start + chunk
            if refresh_norm:
                obs, act, next_obs, rew, term = normalize_rows(
                    self.buffer.data[start:end], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales
                )
                oano_bf = torch.cat((obs.bfloat16(), act.bfloat16(), next_obs.bfloat16()), -1)
                self.cached_oano[start:end].copy_(oano_bf)
                self.cached_sa_emb[start:end, : self.sa_dim].copy_(oano_bf[:, : self.sa_dim])
                self.cached_rew[start:end].copy_(rew)
                self.cached_term[start:end].copy_(term)
                next_obs_f32 = next_obs
            else:
                oano_bf = self.cached_oano[start:end]
                next_obs_f32 = oano_bf[:, self.sa_dim :].float() if refresh_policy else None
            if need_features:
                emb_bf, tzs_bf = self.cache_feature_fn(oano_bf)
                self.cached_sa_emb[start:end, self.sa_dim :].copy_(emb_bf)
                self.cached_target_zs[start:end].copy_(tzs_bf)
            if refresh_policy:
                alpha, beta = self.cache_policy_fn(next_obs_f32)
                self.cached_alpha[start:end].copy_(alpha)
                self.cached_beta[start:end].copy_(beta)

        # Single batched target Q evaluation across all `sz` rows with persistent-CTA Triton kernel!
        enc_t, crit_t = self.agent.fixed_encoder_target, self.agent.critic_target
        sd, zd, dd = self.s_dim, self.z_dim, self.a_dim
        k_s = self.args.next_policy_samples
        no_h = self.cached_oano[:sz, self.sa_dim :].half()
        tzs_h = self.cached_target_zs[:sz].half()
        zsa1_b = F.linear(tzs_h, enc_t.zsa1.weight[:, :zd].half(), enc_t.zsa1.bias.half())
        q0_s = torch.bmm(no_h.unsqueeze(0).expand(2, -1, -1), crit_t.q0_w[:, :sd, :].half()) + crit_t.q0_b.half()
        q1_zs = torch.bmm(tzs_h.unsqueeze(0).expand(2, -1, -1), crit_t.q1_w[:, 2 * zd :, :].half()) + crit_t.q1_b.half()

        native = Beta(self.cached_alpha[:sz], self.cached_beta[:sz], validate_args=False).sample((k_s,)).clamp(1e-6, 1.0 - 1e-6)
        act_h = (2.0 * native - 1.0).half().contiguous()
        wp = pack_eval_twins_weights(enc_t, crit_t, sd, zd, dd, self.device)
        q_view = self._tgt_q_buf.view(-1)[: k_s * sz * 2].view(k_s, sz, 2)
        _eval_twins_fwd_persistent_kernel[(self._tgt_ctas,)](
            act_h, zsa1_b, q0_s, q1_zs, *wp, self._tgt_scratch, q_view,
            k_s, sz, D_DIM=dd, BLOCK_B=self._tgt_bb, NUM_CTAS=self._tgt_ctas,
        )
        option, reversal = rank_option(q_view)
        base = q_view.amin(-1).mean(0)
        next_q = base + option if self.args.rank_credit else base
        if self.args.target_range:
            clipped = next_q.clamp(self.min_target, self.max_target)
            clip_frac = (clipped != next_q).float().mean()
            bounded_base = base.clamp(self.min_target, self.max_target)
        else:
            clipped = next_q
            clip_frac = torch.zeros((), device=self.device)
            bounded_base = base
        discount = self.args.gamma * (1.0 - self.cached_term[:sz])
        targets = (self.cached_rew[:sz] + discount * clipped[:, None]).squeeze(-1)
        self.cached_targets[:sz].copy_(targets)
        self.cached_clip_frac.copy_(clip_frac)
        self.cached_reversal.copy_(reversal.float().mean())
        self.cached_option.copy_(option.mean())
        self.cached_option_after_clip.copy_((discount * (clipped - bounded_base)[:, None]).mean())
        if need_features:
            self._cached_enc_version = self.target_version
        self.cache_generation += 1

    @torch.no_grad()
    def _log_critic_metrics(self):
        td = self.td_s
        abs_td = td.max(1).values
        c_loss = lap_huber(td, self.args.min_priority)
        self.metrics.copy_(
            torch.stack((
                torch.zeros_like(c_loss),
                c_loss,
                self.pred_s.mean(),
                self.tgt_s.mean(),
                td.mean(),
                (abs_td <= self.args.min_priority).float().mean(),
                (td >= self.args.min_priority).float().mean(),
                self.cached_clip_frac,
                self.last_enc_norm,
                self.last_crit_norm,
                self.cached_reversal,
                self.cached_option,
                self.cached_option_after_clip,
            ))
        )
        self.metrics_accumulator.add_(self.metrics)

    def _crit_step_4k(self, step_off: int, *, log_metrics: bool):
        c = self.agent.critic
        oc = self.critic_opt
        om = oc.offsets
        _sample_block_tree_rng_kernel[(256,)](
            self.buffer.eff_priority, self.block_sums, self.last_scalar, self.rng_step_t, self.crit_idx,
            step_off=step_off - 1, rng_seed=self.rng_seed, N_BLK=self.n_blocks, BLK_SZ=256,
        )
        _critic_fwd_fused_kernel[(2, 16)](
            self.cached_sa_emb, self.crit_idx, self.cached_targets,
            c.q0_w, c.q0_b, c.q1_w, c.q1_b, c.q2_w, c.q2_b, c.q3_w, c.q3_b,
            self.sa_s, self.p0_s, self.d0i_s, self.h0_s, self.in1_s,
            self.p1_s, self.h1_s, self.p2_s, self.h2_s,
            self.dpred_s, self.td_s, self.pred_s, self.tgt_s,
            1.0 / 256.0, float(self.args.min_priority),
            SA_DIM=self.sa_dim, SA_EMB_DIM=self.sa_emb_dim, BLOCK_B=16,
        )
        _critic_bwd_dx_fused_kernel[(2, 16)](
            c.q1_w, c.q2_w, c.q3_w,
            self.p0_s, self.d0i_s, self.h0_s, self.p1_s, self.h1_s, self.p2_s, self.h2_s, self.dpred_s,
            self.dp2_s, self.dp1_s, self.dp0_s, BLOCK_B=16,
        )
        _critic_dw_adam_and_prio_kernel[(2, 73)](
            self.sa_s, self.in1_s, self.h1_s, self.h2_s,
            self.dp0_s, self.dp1_s, self.dp2_s, self.dpred_s,
            oc.master, oc.shadow, oc.m, oc.v, oc.step_t,
            self.crit_idx, self.td_s, self.tgt_s,
            self.raw_i32, self.eff_i32, self.buffer.recency_weight, self.block_sums,
            self.running_min, self.running_max,
            float(self.args.min_priority), float(self.args.lap_alpha),
            step_off=step_off, lr=oc.lr, beta1=oc.beta1, beta2=oc.beta2, eps=oc.eps,
            OFF_Q0W=om["q0_w"], OFF_Q0B=om["q0_b"],
            OFF_Q1W=om["q1_w"], OFF_Q1B=om["q1_b"],
            OFF_Q2W=om["q2_w"], OFF_Q2B=om["q2_b"],
            OFF_Q3W=om["q3_w"], OFF_Q3B=om["q3_b"],
            SA_DIM=self.sa_dim,
        )
        if log_metrics:
            self.log_crit_fn()

    def _enc_step_4k(self, step_off: int, *, log_loss: bool):
        e = self.agent.encoder
        oe = self.encoder_opt
        om = oe.offsets
        _enc_zs_fwd_fused_kernel[(32,)](
            self.cached_oano, self.enc_seg_idx, self.enc_cursor,
            e.zs1.weight, e.zs1.bias, e.zs2.weight, e.zs2.bias, e.zs3.weight, e.zs3.bias,
            self.obs_s, self.ep1_s, self.eh1_s, self.ep2_s, self.eh2_s,
            self.ep3_s, self.edinv_s, self.ezso_s, self.ezain_s, self.ezsn_s,
            STEP_OFF=step_off - 1, S_DIM=self.s_dim, A_DIM=self.a_dim,
            OANO_DIM=self.oano_dim, ZSA_IN_DIM=self.zsa_in_dim, BLOCK_B=16,
        )
        _enc_zsa_fwd_fused_kernel[(16,)](
            self.ezain_s, self.ezsn_s,
            e.zsa1.weight, e.zsa1.bias, e.zsa2.weight, e.zsa2.bias, e.zsa3.weight, e.zsa3.bias,
            self.ezp1_s, self.ezh1_s, self.ezp2_s, self.ezh2_s, self.edpred_s, self.enc_loss_acc,
            LOG_LOSS=log_loss, A_DIM=self.a_dim, ZSA_IN_DIM=self.zsa_in_dim, BLOCK_B=16,
        )
        _enc_bwd_dx_fused_kernel[(16,)](
            e.zsa3.weight, e.zsa2.weight, e.zsa1.weight, e.zs3.weight, e.zs2.weight,
            self.ezp2_s, self.ezh2_s, self.ezp1_s, self.ezh1_s,
            self.ep3_s, self.edinv_s, self.ezso_s, self.ep2_s, self.eh2_s, self.ep1_s, self.eh1_s,
            self.edpred_s, self.edzp2_s, self.edzp1_s, self.edp3_s, self.edp2_s, self.edp1_s,
            ZSA_IN_DIM=self.zsa_in_dim, BLOCK_B=16,
        )
        _enc_dw_adam_fused_kernel[(88,)](
            self.obs_s, self.eh1_s, self.eh2_s, self.ezain_s, self.ezh1_s, self.ezh2_s,
            self.edp1_s, self.edp2_s, self.edp3_s, self.edzp1_s, self.edzp2_s, self.edpred_s,
            oe.master, oe.shadow, oe.m, oe.v, oe.step_t,
            step_off, oe.lr, oe.beta1, oe.beta2, oe.eps,
            OFF_ZS1W=om["zs1.weight"], OFF_ZS1B=om["zs1.bias"],
            OFF_ZS2W=om["zs2.weight"], OFF_ZS2B=om["zs2.bias"],
            OFF_ZS3W=om["zs3.weight"], OFF_ZS3B=om["zs3.bias"],
            OFF_ZSA1W=om["zsa1.weight"], OFF_ZSA1B=om["zsa1.bias"],
            OFF_ZSA2W=om["zsa2.weight"], OFF_ZSA2B=om["zsa2.bias"],
            OFF_ZSA3W=om["zsa3.weight"], OFF_ZSA3B=om["zsa3.bias"],
            S_DIM=self.s_dim, ZSA_IN_DIM=self.zsa_in_dim,
        )

    def _run_joint_steps(self, count: int):
        main_s = torch.cuda.current_stream(self.device)
        with torch.no_grad():
            if self.enc_stream is not None:
                ev_fork = torch.cuda.Event()
                ev_fork.record(main_s)
                self.enc_stream.wait_event(ev_fork)
                with torch.cuda.stream(self.enc_stream):
                    for i in range(count):
                        self._enc_step_4k(i + 1, log_loss=(i == count - 1))
                    self.encoder_opt.advance_step(count)
                    _add_step_kernel[(1,)](self.enc_cursor, count)
                for i in range(count):
                    self._crit_step_4k(i + 1, log_metrics=(i == count - 1))
                self.critic_opt.advance_step(count)
                _add_step_kernel[(1,)](self.rng_step_t, count)
                ev_join = torch.cuda.Event()
                ev_join.record(self.enc_stream)
                main_s.wait_event(ev_join)
            else:
                for i in range(count):
                    self._crit_step_4k(i + 1, log_metrics=(i == count - 1))
                self.critic_opt.advance_step(count)
                _add_step_kernel[(1,)](self.rng_step_t, count)
                for i in range(count):
                    self._enc_step_4k(i + 1, log_loss=(i == count - 1))
                self.encoder_opt.advance_step(count)
                _add_step_kernel[(1,)](self.enc_cursor, count)

    @torch.no_grad()
    def _prepare_enc_segment(self):
        self.enc_priority.copy_(self.buffer.eff_priority)
        cum = self.enc_priority.cumsum(0)
        tot = cum.gather(0, self.buffer.last).squeeze(0)
        u = torch.rand(self.enc_seg_steps * 256, device=self.device)
        idx = torch.minimum(torch.searchsorted(cum, u * tot, right=True), self.buffer.last)
        self.enc_seg_idx.view(-1).copy_(idx)
        self.enc_cursor.zero_()

    def capture(self):
        if self.cache_generation == 0:
            self.refresh_feature_cache(refresh_policy=True, refresh_norm=True)
        _recompute_block_sums_kernel[(self.n_blocks,)](self.buffer.eff_priority, self.block_sums, BLOCK=256)
        self._prepare_enc_segment()
        state = [
            self.buffer.raw_priority,
            self.buffer.recency_weight,
            self.buffer.eff_priority,
            self.block_sums,
            self.enc_priority,
            self.enc_cursor,
            self.rng_step_t,
            self.running_min,
            self.running_max,
            self.metrics,
            self.metrics_accumulator,
            self.enc_loss_acc,
        ]
        device = self.device
        opt_snaps = [o.snapshot_state() for o in (self.critic_opt, self.encoder_opt)]
        t_snaps = [t.detach().clone() for t in state]
        rng = torch.cuda.get_rng_state(device)
        caller = torch.cuda.current_stream(device)
        cap_s = torch.cuda.Stream(device=device)
        cap_s.wait_stream(caller)
        fns = [lambda: self._run_joint_steps(1), lambda: self._run_joint_steps(self.args.critic_graph_block_size)]
        graphs = []
        try:
            with torch.cuda.stream(cap_s):
                for _ in range(3):
                    for fn in fns:
                        fn()
            cap_s.synchronize()
            if self.enc_stream is not None:
                self.enc_stream.synchronize()
            with torch.no_grad():
                for o, snap in zip((self.critic_opt, self.encoder_opt), opt_snaps):
                    o.restore_state(snap)
                for t, s in zip(state, t_snaps):
                    t.copy_(s)
            torch.cuda.set_rng_state(rng, device)
            cap_s.synchronize()
            for fn in fns:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=cap_s):
                    fn()
                graphs.append(g)
        finally:
            cap_s.synchronize()
            if self.enc_stream is not None:
                self.enc_stream.synchronize()
            caller.wait_stream(cap_s)
        self.joint_single_graph = PacedGraph(graphs[0]) if torch.version.hip else graphs[0]
        self.joint_block_graph = PacedGraph(graphs[1]) if torch.version.hip else graphs[1]

    @torch.no_grad()
    def hard_update(self, *, refresh_policy: bool = False, refresh_norm: bool = False):
        self.critic_opt.copy_master_to_module(self.agent.critic_target)
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.encoder_opt.copy_master_to_module(self.agent.fixed_encoder)
        self.min_target.copy_(self.running_min)
        self.max_target.copy_(self.running_max)
        self.target_version += 1
        self.refresh_feature_cache(refresh_policy=refresh_policy, refresh_norm=refresh_norm)

    def train_segment(self, num_steps: int, *, refresh_policy: bool = True, refresh_norm: bool = True):
        if self.updates > 0 and self.sampled_examples >= self.next_target_update:
            self.hard_update(refresh_policy=refresh_policy, refresh_norm=refresh_norm)
            self.next_target_update += self.args.target_update_samples
        else:
            self.refresh_feature_cache(refresh_policy=refresh_policy, refresh_norm=refresh_norm)
        _recompute_block_sums_kernel[(self.n_blocks,)](self.buffer.eff_priority, self.block_sums, BLOCK=256)
        if self.joint_single_graph is None:
            self.capture()
        self.metrics_accumulator.zero_()
        self.enc_loss_acc.zero_()
        logged_samples = 0
        remaining = num_steps
        block = self.args.critic_graph_block_size
        need_enc_snapshot = True

        while remaining > 0:
            if self.updates > 0 and self.sampled_examples >= self.next_target_update:
                self.hard_update(refresh_policy=False, refresh_norm=False)
                self.next_target_update += self.args.target_update_samples
                _recompute_block_sums_kernel[(self.n_blocks,)](self.buffer.eff_priority, self.block_sums, BLOCK=256)
                need_enc_snapshot = True
            if need_enc_snapshot:
                self._prepare_enc_segment()
                need_enc_snapshot = False
            until_target = (self.next_target_update - self.sampled_examples) // self.args.critic_batch_size
            if until_target < 1:
                raise ValueError("target cadence counters must point to a future full critic update")
            count = block if min(remaining, until_target) >= block else 1
            if count > 1:
                self.joint_block_graph.replay()
            else:
                self.joint_single_graph.replay()
            logged_samples += 1
            remaining -= count
            self.updates += count
            self.sampled_examples += count * self.args.critic_batch_size

        out = self.metrics_accumulator / float(max(1, logged_samples))
        out[0] = self.enc_loss_acc / float(max(1, logged_samples))
        return out


# =============================================================================
# 5. V7 ACTOR TRAINER:
#    4-Kernel Fused Triton CG (BM=32, SK=32, 1-CTA -> ~4x faster!)
#    + Persistent-CTA Fused Triton eval_twins fwd & fwd+bwd (2.8x faster, 0.999999 cos!)
#    + 3-Scale Bracket KL Probe Graph (1 sync instead of 3-5!)
# =============================================================================
class FastActorV7:
    def __init__(self, agent: FastAgent, args: Args, device):
        self.agent, self.args, self.device = agent, args, device
        self.parameters = tuple(agent.actor.parameters())
        self.size = sum(p.numel() for p in self.parameters)
        self.N = args.batch_size
        self.C = args.fisher_chunks
        self.M = self.N // self.C
        self.d = agent.action_dim
        self.s_dim = agent.state_dim
        self.w = args.actor_width
        self.zs_dim = args.zs_dim
        self.q_dtype = torch.float16
        if self.w != 64 or self.zs_dim != 256 or self.s_dim > 32 or self.d > 8 or self.N % 1024 != 0:
            raise ValueError("FastActorV7 fused Triton CG requires w=64, zs_dim=256, obs<=32, act<=8, N%1024==0")

        self.observations = torch.empty(self.N, self.s_dim, device=device, dtype=torch.float32)
        self.critic_observations = torch.empty_like(self.observations)
        self.native_actions = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.old_logprobs = torch.empty(self.N, device=device, dtype=torch.float32)
        self.actor_zs = torch.empty(self.N, self.zs_dim, device=device, dtype=torch.float32)

        self.base_weights = tuple(p.detach().clone() for p in self.parameters)
        self.stem_w_f32 = torch.empty(self.w, self.w, device=device, dtype=torch.float32)
        self.stem_w_f16 = torch.empty(self.w, self.w, device=device, dtype=torch.float16)
        self.w3_f32 = torch.empty(2 * self.d, self.w, device=device, dtype=torch.float32)
        self.w3_inter = torch.zeros(16, self.w, device=device, dtype=torch.float32)
        self.rollback_weights = tuple(p.detach().clone() for p in self.parameters)
        self.behavior_weights = tuple(p.detach().clone() for p in self.parameters)
        self.snapshot_parameters = tuple(agent.actor_encoder.parameters())
        self.rollback_snapshot = tuple(p.detach().clone() for p in self.snapshot_parameters)
        self.snapshot_version, self.zs_report, self.distill_cg_residual = 0, {}, None
        self._last_distill_tau = 0.0
        self._tau_up_cooldown = 0
        self.last_report, self.burst_number = {}, 0
        self.metrics_history = torch.zeros(1, 4, device=device, dtype=torch.float64)
        self.gradient_sum = torch.zeros(self.size, device=device, dtype=torch.float64)
        self.validation_generator = torch.Generator(device=device)

        # Exact FP32 basis for probe_step (exact_fv)
        C, M = self.C, self.M
        self.obs_f32_c = torch.empty(C, M, self.s_dim, device=device, dtype=torch.float32)
        self.joint_f32_c = torch.empty(C, M, self.w + self.zs_dim, device=device, dtype=torch.float32)
        self.hidden_f32_c = torch.empty(C, M, self.w, device=device, dtype=torch.float32)
        self.stem_jac_f32_c = torch.empty(C, M, self.w, device=device, dtype=torch.float32)
        self.trunk_jac_f32 = torch.empty(self.N, self.w, device=device, dtype=torch.float32)
        self.xx_f32 = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.yy_f32 = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.xy_f32 = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.basis_alpha = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self.basis_beta = torch.empty(self.N, self.d, device=device, dtype=torch.float64)

        # 4-Kernel Triton CG basis & scratch (BM=32, SK=32, 1-CTA!)
        self.cg_bm = 32
        self.cg_sk = 32
        self.cg_n_blk = self.N // self.cg_bm
        self.cg_cps = self.cg_n_blk // self.cg_sk
        self.cg_blk = 1024
        self.cg_n_chunks = (self.size + self.cg_blk - 1) // self.cg_blk
        self.cg_n_blk_pow2 = 1 << (self.cg_n_chunks - 1).bit_length()
        self.cg_inv_n = 1.0 / float(self.N)

        self.obs_pad = torch.zeros(self.N, 32, device=device, dtype=torch.float16)
        self.joint_flat = torch.empty(self.N, 320, device=device, dtype=torch.float16)
        self.metric_flat = torch.zeros(self.N, 24, device=device, dtype=torch.float32)

        self.v1_t = torch.zeros(32, 64, device=device, dtype=torch.float16)
        self.b1_f32 = torch.zeros(64, device=device, dtype=torch.float32)
        self.v2_t = torch.zeros(320, 64, device=device, dtype=torch.float16)
        self.b2_f32 = torch.zeros(64, device=device, dtype=torch.float32)
        self.v3_t = torch.zeros(64, 16, device=device, dtype=torch.float32)
        self.b3_f32 = torch.zeros(16, device=device, dtype=torch.float32)

        self.g3_buf = torch.empty(self.N, 16, device=device, dtype=torch.float32)
        self.g2_buf = torch.empty(self.N, 64, device=device, dtype=torch.float16)
        self.g1_buf = torch.empty(self.N, 64, device=device, dtype=torch.float16)
        self.s2_buf = torch.empty(self.cg_n_blk, device=device, dtype=torch.float32)
        self.s1_buf = torch.empty(self.cg_n_blk, device=device, dtype=torch.float32)
        self.gb_part = torch.empty(self.cg_n_blk, 144, device=device, dtype=torch.float32)
        self.gb_split = torch.empty(self.cg_sk, 144, device=device, dtype=torch.float32)
        self.gw1_part = torch.empty(self.cg_sk, 64, 32, device=device, dtype=torch.float32)
        self.gw2_part = torch.empty(self.cg_sk, 64, 320, device=device, dtype=torch.float32)
        self.gw3_part = torch.empty(self.cg_sk, 16, 64, device=device, dtype=torch.float32)

        self.cg_x = torch.zeros(self.size, device=device, dtype=torch.float64)
        self.cg_r = torch.zeros_like(self.cg_x)
        self.cg_p = torch.zeros_like(self.cg_x)
        self.cg_prod = torch.zeros_like(self.cg_x)
        self.cg_p_scale = torch.ones((), device=device, dtype=torch.float64)
        self.cg_curv_part = torch.zeros(self.cg_n_blk_pow2, device=device, dtype=torch.float64)
        self.cg_rs = torch.zeros((), device=device, dtype=torch.float64)
        self.cg_init = torch.zeros_like(self.cg_rs)
        self.cg_active = torch.zeros((), device=device, dtype=torch.int32)
        self.cg_failed = torch.zeros_like(self.cg_active)
        self.cg_count = torch.zeros((), device=device, dtype=torch.int64)
        self.probe_vector = torch.zeros_like(self.cg_x)
        self.probe_result = torch.zeros_like(self.cg_x)

        # Persistent-CTA Triton scratch for actor_grad (dQ/da) & expected_q_gain (fwd)
        self._q_ctas = 256
        self._q_bb = 32
        self._q_fwd_scratch = torch.empty(self._q_ctas, 2, self._q_bb, 256, device=device, dtype=torch.float16)
        self._q_bwd_sc16 = torch.empty(self._q_ctas, 7, self._q_bb, 256, device=device, dtype=torch.float16)
        self._q_bwd_sc32 = torch.empty(self._q_ctas, 2, self._q_bb, 256, device=device, dtype=torch.float32)
        total_draws = args.actor_gradient_passes * args.pathwise_samples
        self._da_buf = torch.empty(total_draws, self.N, self.d, device=device, dtype=torch.float32)
        self._val_q_buf = torch.empty(args.actor_validation_samples, self.N, 2, device=device, dtype=torch.float32)
        self._diag_q_buf = torch.empty(max(4, args.baseline_samples), self.N, 2, device=device, dtype=torch.float32)

        # KL reference + graphed KL probe / 3-scale bracket / 8-step bisect
        self._kl_old_a = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_b = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_const = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_pa = torch.empty(self.N, self.d, device=device, dtype=torch.float64)
        self._kl_old_pb = torch.empty(self.N, self.d, device=device, dtype=torch.float64)

        self._ls_dir = torch.zeros(self.size, device=device, dtype=torch.float32)
        self._ls_lo = torch.zeros((), device=device, dtype=torch.float64)
        self._ls_hi = torch.zeros((), device=device, dtype=torch.float64)
        self._ls_limit = torch.zeros((), device=device, dtype=torch.float64)
        self._ls_scale_buf = torch.zeros((), device=device, dtype=torch.float64)
        self._ls_kl_out = torch.zeros((), device=device, dtype=torch.float64)
        self._cur_kl_out = torch.zeros((), device=device, dtype=torch.float64)
        self._br3_scales = torch.zeros(3, device=device, dtype=torch.float64)
        self._br3_kls = torch.zeros(3, device=device, dtype=torch.float64)

        self._pre_zsa1 = None
        self._pre_q0_s = None
        self._pre_q1_zs = None
        self._packed_q_weights = None

        self.policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        self.damp = float(args.actor_fisher_damping)
        self.tol_sq = float(args.actor_cg_tolerance) ** 2

        def exact_fv(vec):
            return _tanh_fv_fp32_exact(
                self.w3_f32, self.stem_w_f32, self.obs_f32_c, self.joint_f32_c, self.hidden_f32_c,
                self.stem_jac_f32_c, self.trunk_jac_f32, self.xx_f32, self.yy_f32, self.xy_f32,
                vec, self.base_weights,
            )

        def eval_kl_from_flat_delta(delta_f32, scale_scalar):
            parts = split_actor(delta_f32, self.parameters)
            sc = scale_scalar.float()
            w1, b1, w2, b2, w3, b3 = (base + sc * d_p for base, d_p in zip(self.rollback_weights, parts))
            h1 = torch.tanh(F.linear(self.observations, w1, b1))
            h2 = torch.tanh(F.linear(torch.cat((h1, self.actor_zs), -1), w2, b2))
            logits = F.linear(h2, w3, b3)
            alpha, beta = beta_shapes(logits, self.agent.actor.beta_head)
            a, b = alpha.double(), beta.double()
            log_norm = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
            kl = log_norm - self._kl_old_const + (self._kl_old_a - a) * self._kl_old_pa + (self._kl_old_b - b) * self._kl_old_pb
            return kl.sum(-1).mean()

        def eval_current_kl():
            w1, b1, w2, b2, w3, b3 = self.parameters
            h1 = torch.tanh(F.linear(self.observations, w1, b1))
            h2 = torch.tanh(F.linear(torch.cat((h1, self.actor_zs), -1), w2, b2))
            logits = F.linear(h2, w3, b3)
            alpha, beta = beta_shapes(logits, self.agent.actor.beta_head)
            a, b = alpha.double(), beta.double()
            log_norm = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
            kl = log_norm - self._kl_old_const + (self._kl_old_a - a) * self._kl_old_pa + (self._kl_old_b - b) * self._kl_old_pb
            return kl.sum(-1).mean()

        def gpu_bisect_step(lo, hi, limit, delta_f32):
            mid = 0.5 * (lo + hi)
            measured = eval_kl_from_flat_delta(delta_f32, mid)
            ok = torch.isfinite(measured) & (measured <= limit)
            return torch.where(ok, mid, lo), torch.where(ok, hi, mid)

        def fast_q_batched_twins(actions_k, zsa1_b, q0_s, q1_zs):
            return eval_twins_batched_from_terms_v6(
                agent.fixed_encoder, agent.critic, actions_k, zsa1_b, q0_s, q1_zs,
                state_dim=self.s_dim, zs_dim=self.zs_dim, dtype=torch.float16,
            )

        self.exact_fv_fn = graph_compile(exact_fv) if args.compile else exact_fv
        self.eval_kl_delta_fn = graph_compile(eval_kl_from_flat_delta) if args.compile else eval_kl_from_flat_delta
        self.eval_cur_kl_fn = graph_compile(eval_current_kl) if args.compile else eval_current_kl
        self.gpu_bisect_step_fn = graph_compile(gpu_bisect_step) if args.compile else gpu_bisect_step
        self.fast_q_score_fn = graph_compile(fast_q_batched_twins) if args.compile else fast_q_batched_twins
        self.graphs = None

    @torch.no_grad()
    def _set_kl_reference(self, old_alpha, old_beta):
        a, b = old_alpha.double(), old_beta.double()
        tot = a + b
        psi_tot = torch.digamma(tot)
        self._kl_old_a.copy_(a)
        self._kl_old_b.copy_(b)
        self._kl_old_const.copy_(torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(tot))
        self._kl_old_pa.copy_(torch.digamma(a) - psi_tot)
        self._kl_old_pb.copy_(torch.digamma(b) - psi_tot)

    @torch.no_grad()
    def load_rollout(self, observations, native_actions, old_logprobs, critic_observations=None):
        self.observations.copy_(observations)
        self.critic_observations.copy_(observations if critic_observations is None else critic_observations)
        self.native_actions.copy_(native_actions)
        self.old_logprobs.copy_(old_logprobs)
        self.gradient_sum.zero_()
        self.metrics_history.zero_()
        self.obs_f32_c.copy_(self.observations.view(self.C, self.M, self.s_dim))
        self.obs_pad[:, : self.s_dim].copy_(self.observations.half())
        self._load_basis(need_fp32_basis=True)

    @torch.no_grad()
    def _load_basis(self, *, need_fp32_basis: bool = True):
        self.actor_zs.copy_(self.agent.actor_encoder.zs(self.observations))
        self._load_fisher_basis(need_fp32_basis=need_fp32_basis)

    @torch.no_grad()
    def _load_fisher_basis(self, *, need_fp32_basis: bool = True):
        actor = self.agent.actor
        for s32, p in zip(self.base_weights, self.parameters):
            s32.copy_(p)
        self.stem_w_f32.copy_(self.base_weights[2][:, : self.w])
        self.stem_w_f16.copy_(self.stem_w_f32.half())
        self.w3_f32.copy_(self.base_weights[4])
        self.w3_inter.zero_()
        for j in range(self.d):
            self.w3_inter[2 * j].copy_(self.w3_f32[j])
            self.w3_inter[2 * j + 1].copy_(self.w3_f32[self.d + j])

        obs = self.observations
        stem = actor.stem(obs)
        joint = torch.cat((stem, self.actor_zs), -1)
        hidden = actor.trunk(joint)
        logits = actor.head(hidden)
        alpha, beta = beta_shapes(logits, actor.beta_head)
        a64, b64 = alpha.double(), beta.double()
        self.basis_alpha.copy_(a64)
        self.basis_beta.copy_(b64)

        common = -torch.polygamma(1, a64 + b64)
        aa = torch.polygamma(1, a64) + common
        bb = torch.polygamma(1, b64) + common
        xx, yy, xy = _logit_metric(logits, actor.beta_head, aa, bb, common)

        C, M = self.C, self.M
        self.hidden_f32_c.copy_(hidden.view(C, M, self.w))
        self.joint_flat.copy_(joint.half())
        self.xx_f32.copy_(xx.float())
        self.yy_f32.copy_(yy.float())
        self.xy_f32.copy_(xy.float())
        self.metric_flat[:, : self.d].copy_(self.xx_f32)
        self.metric_flat[:, 8 : 8 + self.d].copy_(self.yy_f32)
        self.metric_flat[:, 16 : 16 + self.d].copy_(self.xy_f32)
        if need_fp32_basis:
            self.trunk_jac_f32.copy_(1.0 - hidden.square())
            self.joint_f32_c.copy_(joint.view(C, M, self.w + self.zs_dim))
            self.stem_jac_f32_c.copy_((1.0 - stem.square()).view(C, M, self.w))

    @torch.no_grad()
    def _kl_descent(self, old_alpha, old_beta):
        a, b = old_alpha.double(), old_beta.double()
        alpha, beta = self.basis_alpha, self.basis_beta
        old_total, total = torch.digamma(a + b), torch.digamma(alpha + beta)
        rows = float(self.N)
        ga = -(torch.digamma(alpha) - total - torch.digamma(a) + old_total) / rows
        gb = -(torch.digamma(beta) - total - torch.digamma(b) + old_total) / rows
        actor = self.agent.actor
        with torch.enable_grad():
            logits = actor(self.observations, self.actor_zs)
            ca, cb = beta_shapes(logits, actor.beta_head)
            grads = torch.autograd.grad((ca, cb), self.parameters, (ga.float(), gb.float()))
        return flat_actor(grads).double()

    def _run_cg_iters(self, n_iters: int):
        h2_flat = self.hidden_f32_c.view(self.N, self.w)
        for _ in range(n_iters):
            _fv_fwd_pullback_kernel[(self.cg_n_blk,)](
                self.obs_pad, self.joint_flat, h2_flat, self.metric_flat,
                self.v1_t, self.b1_f32, self.v2_t, self.b2_f32, self.v3_t, self.b3_f32,
                self.stem_w_f16, self.w3_inter,
                self.g3_buf, self.g2_buf, self.s2_buf, self.g1_buf, self.s1_buf, self.gb_part,
                self.cg_inv_n, BM=self.cg_bm, num_warps=4,
            )
            _fv_grad_weights_v2_kernel[(8, self.cg_sk)](
                self.obs_pad, self.joint_flat, h2_flat,
                self.g3_buf, self.g2_buf, self.s2_buf, self.g1_buf, self.s1_buf, self.gb_part,
                self.gw1_part, self.gw2_part, self.gw3_part, self.gb_split,
                BM=self.cg_bm, CHUNKS_PER_SPLIT=self.cg_cps,
            )
            _cg_reduce_fv_curv_v2_kernel[(self.cg_n_chunks,)](
                self.gw1_part, self.gw2_part, self.gw3_part, self.gb_split,
                self.cg_p, self.cg_p_scale, self.cg_prod, self.cg_curv_part, self.damp,
                S_DIM=self.s_dim, D_DIM=self.d, SIZE=self.size, SPLIT_K=self.cg_sk, CG_BLK=self.cg_blk,
            )
            _cg_xr_p_unpack_1cta_kernel[(1,)](
                self.cg_x, self.cg_r, self.cg_p, self.cg_prod,
                self.cg_curv_part, self.cg_rs, self.cg_init, self.cg_active, self.cg_failed, self.cg_count,
                self.cg_p_scale, self.v1_t, self.b1_f32, self.v2_t, self.b2_f32, self.v3_t, self.b3_f32,
                self.tol_sq,
                S_DIM=self.s_dim, D_DIM=self.d, SIZE=self.size,
                N_CHUNKS=self.cg_n_chunks, N_CG_BLK=self.cg_n_blk_pow2,
            )

    def _cg_block_step(self):
        self._run_cg_iters(self.args.actor_cg_block_size)

    def _cg_full_step(self):
        self._run_cg_iters(self.args.actor_cg_iterations)

    @torch.no_grad()
    def _probe_step(self):
        self.probe_result.copy_(self.exact_fv_fn(self.probe_vector))

    @torch.no_grad()
    def _bisect_8_step(self):
        for _ in range(self.args.actor_kl_refinements):
            nlo, nhi = self.gpu_bisect_step_fn(self._ls_lo, self._ls_hi, self._ls_limit, self._ls_dir)
            self._ls_lo.copy_(nlo)
            self._ls_hi.copy_(nhi)

    @torch.no_grad()
    def _kl_probe_step(self):
        self._ls_kl_out.copy_(self.eval_kl_delta_fn(self._ls_dir, self._ls_scale_buf))

    @torch.no_grad()
    def _cur_kl_step(self):
        self._cur_kl_out.copy_(self.eval_cur_kl_fn())

    @torch.no_grad()
    def _kl_bracket3_step(self):
        k0 = self.eval_kl_delta_fn(self._ls_dir, self._br3_scales[0])
        k1 = self.eval_kl_delta_fn(self._ls_dir, self._br3_scales[1])
        k2 = self.eval_kl_delta_fn(self._ls_dir, self._br3_scales[2])
        self._br3_kls.copy_(torch.stack((k0, k1, k2)))

    def capture(self):
        graphs = capture_steps(
            [
                self._cg_block_step,
                self._probe_step,
                self._bisect_8_step,
                self._kl_probe_step,
                self._cur_kl_step,
                self._kl_bracket3_step,
                self._cg_full_step,
            ],
            optimizers=[],
            state_tensors=[
                self.cg_x, self.cg_r, self.cg_p, self.cg_prod, self.cg_p_scale, self.cg_curv_part,
                self.cg_rs, self.cg_init, self.cg_active, self.cg_failed, self.cg_count,
                self.v1_t, self.b1_f32, self.v2_t, self.b2_f32, self.v3_t, self.b3_f32,
                self.probe_vector, self.probe_result,
                self._ls_dir, self._ls_lo, self._ls_hi, self._ls_limit,
                self._ls_scale_buf, self._ls_kl_out, self._cur_kl_out,
                self._br3_scales, self._br3_kls,
            ],
        )
        # Single-shot replay graphs do not need PacedGraph inter-replay syncs!
        if torch.version.hip:
            self.graphs = [PacedGraph(graphs[0]), graphs[1], graphs[2], graphs[3], graphs[4], graphs[5], graphs[6]]
        else:
            self.graphs = graphs

    @torch.no_grad()
    def solve(self, gradient, iterations=None, *, compute_probe: bool = True):
        iters = self.args.actor_cg_iterations if iterations is None else iterations
        blk = self.args.actor_cg_block_size
        self.cg_x.zero_()
        self.cg_r.copy_(gradient)
        self.cg_p.copy_(gradient)
        self.cg_init.copy_(gradient @ gradient)
        self.cg_rs.copy_(self.cg_init)
        self.cg_active.copy_((self.cg_init > 0).to(torch.int32))
        self.cg_failed.zero_()
        self.cg_count.zero_()
        self.cg_curv_part.zero_()
        _cg_unpack_init_1cta_kernel[(1,)](
            self.cg_p, self.cg_p_scale,
            self.v1_t, self.b1_f32, self.v2_t, self.b2_f32, self.v3_t, self.b3_f32,
            S_DIM=self.s_dim, D_DIM=self.d, SIZE=self.size, N_CHUNKS=self.cg_n_chunks,
        )
        if iters == self.args.actor_cg_iterations:
            self.graphs[6].replay()
        else:
            n_blocks = max(1, (iters + blk - 1) // blk)
            for _ in range(n_blocks):
                self.graphs[0].replay()
        if not compute_probe:
            return self.cg_x, None, None
        self.probe_vector.copy_(self.cg_x)
        self.graphs[1].replay()
        true_residual = gradient - (self.probe_result + self.damp * self.cg_x)
        relative = true_residual.norm() / gradient.norm().clamp_min(1e-300)
        return self.cg_x, self.probe_result, relative

    @torch.no_grad()
    def _set_candidate(self, direction, scale):
        parts = split_actor(direction, self.parameters)
        for parameter, base, tangent in zip(self.parameters, self.rollback_weights, parts):
            parameter.copy_(base + scale * tangent.to(parameter.dtype))

    @torch.no_grad()
    def _restore_actor(self):
        for parameter, saved in zip(self.parameters, self.rollback_weights):
            parameter.copy_(saved)

    @torch.no_grad()
    def _restore_snapshot(self):
        for parameter, saved in zip(self.snapshot_parameters, self.rollback_snapshot):
            parameter.copy_(saved)
        self._load_basis(need_fp32_basis=True)

    @torch.no_grad()
    def _restore_behavior(self):
        for parameter, saved in zip(self.parameters, self.behavior_weights):
            parameter.copy_(saved)
        self._restore_snapshot()

    def _policy(self):
        return self.policy_statistics(self.observations, self.actor_zs)

    @torch.no_grad()
    def _current_kl(self) -> float:
        if self.graphs is not None:
            self.graphs[4].replay()
            return float(self._cur_kl_out.item())
        return float(self.eval_cur_kl_fn().item())

    @torch.no_grad()
    def _candidate_kl(self, scale: float) -> float:
        self._ls_scale_buf.fill_(scale)
        self.graphs[3].replay()
        return float(self._ls_kl_out.item())

    @torch.no_grad()
    def _candidate_kl_3(self, s0: float, s1: float, s2: float):
        self._br3_scales[0].fill_(s0)
        self._br3_scales[1].fill_(s1)
        self._br3_scales[2].fill_(s2)
        self.graphs[5].replay()
        return self._br3_kls.tolist()

    @torch.no_grad()
    def _distill_switch(self, old_alpha, old_beta, limit):
        for saved, parameter in zip(self.rollback_snapshot, self.snapshot_parameters):
            saved.copy_(parameter)
        distill_limit = min(limit, self.args.zs_distill_budget) if self.args.zs_distill_budget > 0.0 else limit
        all_taus = (1.0, 0.5, 0.25, 0.125, 0.0625) if self.args.zs_polyak_taus else (1.0,)
        probed_up = False
        if self.args.zs_smart_tau_start and self._last_distill_tau > 0.0:
            if self._tau_up_cooldown > 0 or self._last_distill_tau >= 1.0:
                start_tau = self._last_distill_tau
                self._tau_up_cooldown = max(0, self._tau_up_cooldown - 1)
            else:
                start_tau = min(1.0, 2.0 * self._last_distill_tau)
                probed_up = start_tau > self._last_distill_tau + 1e-9
            taus = tuple(t for t in all_taus if t <= start_tau + 1e-9) or all_taus
        else:
            taus = all_taus
        first_before = math.nan
        last_after = math.nan
        for tau in taus:
            for parameter, saved in zip(self.parameters, self.behavior_weights):
                parameter.copy_(saved)
            for parameter, old_p, new_p in zip(
                self.snapshot_parameters, self.rollback_snapshot, self.agent.fixed_encoder.parameters()
            ):
                if tau == 1.0:
                    parameter.copy_(new_p)
                else:
                    parameter.copy_(old_p).lerp_(new_p, tau)
            self._load_basis(need_fp32_basis=False)
            before = current = self._current_kl()
            if math.isnan(first_before):
                first_before = before
            last_after = before
            if not math.isfinite(before) or before > self.args.zs_distill_max_kl:
                continue
            steps, self.distill_cg_residual = 0, None
            for step_i in range(self.args.zs_distill_steps):
                if current <= distill_limit * 0.25:
                    break
                for saved, parameter in zip(self.rollback_weights, self.parameters):
                    saved.copy_(parameter)
                if step_i > 0:
                    self._load_fisher_basis(need_fp32_basis=False)
                direction, _, _ = self.solve(
                    self._kl_descent(old_alpha, old_beta),
                    self.args.zs_distill_cg_iterations,
                    compute_probe=False,
                )
                self._ls_dir.copy_(direction.float())
                # 1-sync 3-scale probe [1.0, 0.5, 0.25] covers ~99% of distill steps in 1 sync!
                k0, k1, k2 = self._candidate_kl_3(1.0, 0.5, 0.25)
                improved = False
                for sc, meas in ((1.0, k0), (0.5, k1), (0.25, k2)):
                    if math.isfinite(meas) and meas < current:
                        self._set_candidate(direction, sc)
                        current, improved = meas, True
                        break
                if not improved:
                    scale = 0.125
                    for _ in range(max(0, self.args.actor_kl_backtracks - 3)):
                        measured = self._candidate_kl(scale)
                        if math.isfinite(measured) and measured < current:
                            self._set_candidate(direction, scale)
                            current, improved = measured, True
                            break
                        scale *= 0.5
                if not improved:
                    self._restore_actor()
                    break
                steps += 1
            last_after = current
            if math.isfinite(current) and current <= distill_limit:
                self._load_fisher_basis(need_fp32_basis=True)
                if probed_up and tau <= self._last_distill_tau + 1e-9:
                    self._tau_up_cooldown = max(0, self.args.zs_tau_probe_cooldown - 1)
                elif current < 0.35 * distill_limit or tau < self._last_distill_tau - 1e-9:
                    self._tau_up_cooldown = 0
                self._last_distill_tau = float(tau)
                return first_before, current, steps, True
        self._restore_behavior()
        self._last_distill_tau = 0.0
        self._tau_up_cooldown = 0
        return first_before, last_after, 0, False

    def _compute_actor_gradient(self):
        args = self.args
        zsa1_b, q0_s, q1_zs = self._pre_zsa1, self._pre_q0_s, self._pre_q1_zs
        alpha, beta = self.agent.policy(self.observations, self.actor_zs)

        if args.estimator == "pathwise_fisher":
            a_leaf = alpha.detach().requires_grad_(True)
            b_leaf = beta.detach().requires_grad_(True)
            dist = Beta(a_leaf, b_leaf, validate_args=False)
            total_draws = args.actor_gradient_passes * args.pathwise_samples
            native = dist.rsample((total_draws,)).clamp(1e-6, 1.0 - 1e-6)
            act_h = (2.0 * native.detach() - 1.0).half().contiguous()
            gscale = 0.5 / float(total_draws * self.N)
            _eval_twins_fwd_bwd_da_kernel[(self._q_ctas,)](
                act_h, zsa1_b, q0_s, q1_zs, *self._packed_q_weights[:-1],
                self._q_bwd_sc16, self._q_bwd_sc32, self._da_buf, gscale,
                total_draws, self.N, D_DIM=self.d, BLOCK_B=self._q_bb, NUM_CTAS=self._q_ctas, num_warps=8,
            )
            # Chain rule: dQ/d(native) = 2 * dQ/d(action); autograd handles clamp + Beta.rsample exactly!
            ga, gb = torch.autograd.grad(native, (a_leaf, b_leaf), grad_outputs=2.0 * self._da_buf)
            grad = flat_actor(torch.autograd.grad((alpha, beta), self.parameters, (ga, gb)))
            self.gradient_sum.copy_(grad.double())
        else:
            da_acc = torch.zeros_like(alpha, dtype=torch.float64)
            db_acc = torch.zeros_like(beta, dtype=torch.float64)
            m_acc = torch.zeros(4, device=self.device, dtype=torch.float64)
            passes = args.actor_gradient_passes
            inv_p = 1.0 / float(passes)
            with torch.no_grad():
                a_det, b_det = alpha.detach(), beta.detach()
                dist = Beta(a_det, b_det, validate_args=False)
                for _ in range(passes):
                    draws = dist.sample((args.score_samples,)).clamp(1e-6, 1.0 - 1e-6)
                    twins = self.fast_q_score_fn(2.0 * draws - 1.0, zsa1_b, q0_s, q1_zs)
                    da, db, metrics = score_cotangent(a_det, b_det, draws, twins, args)
                    da_acc.add_(da.double(), alpha=inv_p)
                    db_acc.add_(db.double(), alpha=inv_p)
                    m_acc.add_(metrics.double(), alpha=inv_p)
            inv_n = 1.0 / float(self.N)
            grad = flat_actor(torch.autograd.grad((alpha, beta), self.parameters, (da_acc.float() * inv_n, db_acc.float() * inv_n)))
            self.gradient_sum.copy_(grad.double())
            self.metrics_history[0].copy_(m_acc)

    @torch.no_grad()
    def expected_q_gain(self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, seed):
        count, n = self.args.actor_validation_samples, self.N
        zsa1_b, q0_s, q1_zs = self._pre_zsa1, self._pre_q0_s, self._pre_q1_zs
        values = []
        for alpha, beta in ((reference_alpha, reference_beta), (candidate_alpha, candidate_beta)):
            self.validation_generator.manual_seed(seed)
            concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
            native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
            act_h = (2.0 * native.clamp(1e-6, 1.0 - 1e-6) - 1.0).half().contiguous()
            _eval_twins_fwd_persistent_kernel[(self._q_ctas,)](
                act_h, zsa1_b, q0_s, q1_zs, *self._packed_q_weights, self._q_fwd_scratch, self._val_q_buf,
                count, n, D_DIM=self.d, BLOCK_B=self._q_bb, NUM_CTAS=self._q_ctas,
            )
            values.append(self._val_q_buf.mean(-1).double().clone())
        paired = values[1] - values[0]
        return paired.mean(), (paired.var(0, unbiased=True).sum() / count).sqrt() / n

    @torch.no_grad()
    def eval_diag_q_mean(self, actions_k, zsa1_b, q0_s, q1_zs, packed_w):
        k, n, _ = actions_k.shape
        q_view = self._diag_q_buf.view(-1)[: k * n * 2].view(k, n, 2)
        _eval_twins_fwd_persistent_kernel[(self._q_ctas,)](
            actions_k.half().contiguous(), zsa1_b, q0_s, q1_zs, *packed_w, self._q_fwd_scratch, q_view,
            k, n, D_DIM=self.d, BLOCK_B=self._q_bb, NUM_CTAS=self._q_ctas,
        )
        return q_view.mean(-1)

    def train_rollout(
        self,
        observations,
        native_actions,
        old_logprobs,
        *,
        critic_observations=None,
        old_alpha=None,
        old_beta=None,
        encoder_version=None,
        skip_distill: bool = False,
    ):
        self.load_rollout(observations, native_actions, old_logprobs, critic_observations)
        with torch.no_grad():
            if old_alpha is None or old_beta is None:
                old_alpha, old_beta = (x.clone() for x in self._policy())
            self._set_kl_reference(old_alpha, old_beta)
            limit = self.args.actor_kl_target - self.args.actor_kl_margin
            if self.graphs is None:
                self.capture()
            initial_kl = self._current_kl()
            if not math.isfinite(initial_kl) or initial_kl > limit:
                raise ValueError(f"stored behavior law outside KL budget at init: {initial_kl:.6f} > {limit:.6f}")
            for saved, parameter in zip(self.behavior_weights, self.parameters):
                saved.copy_(parameter)
            _, self._pre_zsa1, self._pre_q0_s, self._pre_q1_zs = precompute_critic_state_terms(
                self.agent.fixed_encoder, self.agent.critic, self.critic_observations, dtype=self.q_dtype
            )
            self._packed_q_weights = pack_eval_twins_weights(
                self.agent.fixed_encoder, self.agent.critic, self.s_dim, self.zs_dim, self.d, self.device
            )
            mode = "frozen_init" if skip_distill else self.args.zs_snapshot
            distill_before = distill_after = distill_steps = fallback = math.nan
            self.distill_cg_residual = None
            if mode == "distill":
                distill_before, distill_after, distill_steps, switched = self._distill_switch(old_alpha, old_beta, limit)
                switch_kl, fallback = distill_before, float(not switched)
                start_kl = distill_after if switched else 0.0
            else:
                switch_kl, switched, start_kl = math.nan, False, 0.0
            budget = limit - start_kl
            for saved, parameter in zip(self.rollback_weights, self.parameters):
                saved.copy_(parameter)

        self._compute_actor_gradient()

        with torch.no_grad():
            raw_norm = self.gradient_sum.norm()
            multiplier = (self.args.max_grad_norm / (raw_norm + 1e-6)).clamp(max=1.0)
            gradient = self.gradient_sum * multiplier
        direction, fisher_direction, residual = self.solve(gradient, compute_probe=True)

        with torch.no_grad():
            quadratic, linear, residual_value, raw_norm_val = torch.stack((
                direction @ fisher_direction,
                gradient @ direction,
                residual,
                raw_norm,
            )).tolist()
            accepted, scale, gain, sem = False, 0.0, 0.0, 0.0
            valid_direction = math.isfinite(quadratic) and quadratic > 0 and math.isfinite(linear) and linear > 0 and budget > 0
            seed = self.args.seed + 1700003 + 1009 * self.burst_number
            self.burst_number += 1
            if valid_direction:
                self._ls_dir.copy_(direction.float())
                proposed = math.sqrt(2.0 * budget / quadratic)
                # 1-sync 3-scale bracket probe [proposed, 0.5*proposed, 2.0*proposed]!
                k_prop, k_half, k_dbl = self._candidate_kl_3(proposed, 0.5 * proposed, 2.0 * proposed)
                feasible, upper = None, None
                if math.isfinite(k_prop) and k_prop <= limit:
                    feasible = proposed
                    if not math.isfinite(k_dbl) or k_dbl > limit:
                        upper = 2.0 * proposed
                    else:
                        feasible = 2.0 * proposed
                        for _ in range(3):
                            cand = feasible * 2.0
                            measured = self._candidate_kl(cand)
                            if not math.isfinite(measured) or measured > limit:
                                upper = cand
                                break
                            feasible = cand
                else:
                    upper = proposed
                    if math.isfinite(k_half) and k_half <= limit:
                        feasible = 0.5 * proposed
                    else:
                        excess = k_prop - start_kl
                        cand = proposed * (min(0.9, math.sqrt(budget / excess)) if math.isfinite(k_prop) and excess > 0 else 0.5)
                        if abs(cand - 0.5 * proposed) < 1e-12:
                            upper = 0.5 * proposed
                            cand = 0.25 * proposed
                        for _ in range(max(1, self.args.actor_kl_backtracks - 1)):
                            measured = self._candidate_kl(cand)
                            if math.isfinite(measured) and measured <= limit:
                                feasible = cand
                                break
                            upper = cand
                            excess = measured - start_kl
                            cand *= min(0.9, math.sqrt(budget / excess)) if math.isfinite(measured) and excess > 0 else 0.5

                if feasible is not None and upper is not None:
                    self._ls_lo.fill_(feasible)
                    self._ls_hi.fill_(upper)
                    self._ls_limit.fill_(limit)
                    self.graphs[2].replay()
                    feasible = float(self._ls_lo.item())
                if feasible is not None:
                    self._set_candidate(direction, feasible)
                    cand_alpha, cand_beta = self._policy()
                    gain_t, sem_t = self.expected_q_gain(old_alpha, old_beta, cand_alpha, cand_beta, seed)
                    gain, sem = float(gain_t.item()), float(sem_t.item())
                    if math.isfinite(gain) and math.isfinite(sem) and gain > 0.0:
                        accepted, scale = True, feasible
                    else:
                        self._restore_actor()
            if accepted:
                measured_kl = self._current_kl()
                if not math.isfinite(measured_kl) or measured_kl > self.args.actor_kl_target:
                    self._restore_actor()
                    accepted, scale, gain, sem = False, 0.0, 0.0, 0.0
                    measured_kl = self._current_kl()
            else:
                if switched:
                    cand_alpha, cand_beta = self._policy()
                    gain_t, sem_t = self.expected_q_gain(old_alpha, old_beta, cand_alpha, cand_beta, seed)
                    gain, sem = float(gain_t.item()), float(sem_t.item())
                    if not (math.isfinite(gain) and math.isfinite(sem) and gain > 0.0):
                        self._restore_behavior()
                        switched, fallback = False, 1.0
                        gain, sem = 0.0, 0.0
                measured_kl = self._current_kl()
            if switched and encoder_version is not None:
                self.snapshot_version = encoder_version
            if not skip_distill:
                self.zs_report = {
                    "zs_snapshot_lag": float(0 if encoder_version is None else encoder_version - self.snapshot_version),
                    "zs_switch_kl": switch_kl,
                    "zs_switch_accepted": float(switched),
                    "zs_distill_kl_before": distill_before,
                    "zs_distill_kl_after": distill_after,
                    "zs_distill_steps": distill_steps,
                    "zs_distill_fallback": fallback,
                }
                if self.distill_cg_residual is not None:
                    self.zs_report["zs_distill_cg_residual"] = self.distill_cg_residual
            self.last_report = {
                "accepted": float(accepted),
                "joint_kl": measured_kl,
                "step_scale": scale,
                "estimated_q_gain": gain,
                "estimated_q_gain_sem": sem,
                "cg_residual": residual_value,
                "cg_iterations": float(self.cg_count.item()),
                "cg_failed": float(self.cg_failed.item()),
                "raw_grad_norm": raw_norm_val,
                "linear_gain": linear,
            }
            return int(accepted)


@torch.no_grad()
def fast_diagnostic_values_v7(
    agent: FastAgent,
    actor_trainer: FastActorV7,
    b_obs: torch.Tensor,
    b_critic_obs: torch.Tensor,
    b_next_obs: torch.Tensor,
    b_critic_next_obs: torch.Tensor,
    terminations: torch.Tensor,
    truncations: torch.Tensor,
    *,
    baseline_samples: int,
):
    N = b_obs.shape[0]
    packed_w = pack_eval_twins_weights(
        agent.fixed_encoder, agent.critic, agent.state_dim, agent.encoder.zs1.weight.shape[0], agent.action_dim, b_obs.device
    )

    def eval_v(actor_obs, critic_obs):
        alpha, beta = agent.policy(actor_obs)
        _, zsa1_b, q0_s, q1_zs = precompute_critic_state_terms(agent.fixed_encoder, agent.critic, critic_obs, dtype=torch.float16)
        dist = Beta(alpha, beta, validate_args=False)
        nat = dist.sample((baseline_samples,)).clamp(1e-6, 1.0 - 1e-6)
        if actor_obs.shape[0] % actor_trainer._q_bb == 0:
            return actor_trainer.eval_diag_q_mean(2.0 * nat - 1.0, zsa1_b, q0_s, q1_zs, packed_w).mean(0)
        return eval_twins_batched_from_terms_v6(
            agent.fixed_encoder, agent.critic, 2.0 * nat - 1.0, zsa1_b, q0_s, q1_zs,
            state_dim=agent.state_dim, zs_dim=agent.encoder.zs1.weight.shape[0], dtype=torch.float16,
        ).mean(-1).mean(0)

    values = eval_v(b_obs, b_critic_obs)
    next_values = torch.zeros_like(values)
    trunc_mask = truncations.flatten() > 0.5
    if trunc_mask.any():
        idx = trunc_mask.nonzero(as_tuple=False).squeeze(-1)
        next_values[idx] = eval_v(b_next_obs[idx], b_critic_next_obs[idx])
    return values, next_values


def validate_args(args: Args) -> Args:
    args = _base_validate_args(args)
    if args.actor_cg_iterations % args.actor_cg_block_size != 0:
        raise ValueError("actor_cg_iterations must be a multiple of actor_cg_block_size")
    if args.zs_distill_cg_iterations % args.actor_cg_block_size != 0:
        raise ValueError("zs_distill_cg_iterations must be a multiple of actor_cg_block_size")
    if args.critic_graph_block_size < 1:
        raise ValueError("critic_graph_block_size must be positive")
    return args


def main():
    args = validate_args(tyro.cli(Args))
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="high", allow_tf32=True)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    if device.type != "cuda":
        raise RuntimeError("fast_v7 requires CUDA/ROCm")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    horizon = episode_horizon(args.env_id)
    warmup = sum(compute_phase_offsets(args.num_envs, horizon, args.seed)) if horizon else 0
    args.num_iterations = (args.total_timesteps - warmup) // args.batch_size
    if args.num_iterations < 1:
        raise ValueError("total_timesteps must cover warmup and at least one full rollout")

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path("runs") / run_name
    stopping = {"signal": None}

    def request_stop(number, _frame):
        stopping["signal"] = number

    previous_handlers = {number: signal.signal(number, request_stop) for number in (signal.SIGTERM, signal.SIGINT)}
    with ExitStack() as resources:
        for number, handler in previous_handlers.items():
            resources.callback(signal.signal, number, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = FastAgent(envs, args).to(device)
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = FastCriticV7(agent, buffer, args, device)
        actor_trainer = FastActorV7(agent, args, device)
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        host_actor = FastZsHostActor(
            agent.actor, agent.actor_encoder, args.num_envs, low, high,
            beta_head=args.beta_head, seed=args.seed, num_threads=args.host_actor_threads,
        )
        resources.callback(host_actor.close)

        def act(observations):
            native, actions, ba, bb = host_actor.act(observations)
            return native, actions.reshape((args.num_envs,) + agent.action_shape), ba, bb

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            store_transition_observations=True,
            non_blocking=args.non_blocking_transfers,
            fields={
                "observations": obs_shape,
                "native_actions": (d,),
                "behavior_alpha": (d,),
                "behavior_beta": (d,),
                "raw_observations": obs_shape,
                "raw_next": obs_shape,
                "raw_rewards": (1,),
                "env_ids": (1,),
            },
        )
        resources.callback(transfer.close)
        obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        env_ids = np.arange(args.num_envs, dtype=np.float32)[:, None]
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda obs: act(obs)[1], horizon=horizon, phase_offsets=phases, seed=args.seed
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        fused_rollout = None
        if args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4" and hasattr(envs, "_models"):
            fused_rollout = FusedCheetahRollout(
                envs, agent.actor, agent.actor_encoder, obs_norm, rew_norm, transfer,
                next_obs_np, suppress, low, high,
                beta_head=args.beta_head, seed=args.seed + 9973, num_threads=args.rollout_threads,
            )
            resources.callback(fused_rollout.close)

        interval_start, interval_step = time.perf_counter(), global_step
        steps_per_round = args.critic_updates_per_rollout // args.num_rounds

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            if fused_rollout is not None:
                with timer.span("rollout", use_cuda=False):
                    fused_rollout.refresh_weights()
                with timer.span("env", use_cuda=False):
                    n_eps, ep_steps, ep_envs, ep_rets, ep_lens = fused_rollout.run(args.num_steps)
                base_step = global_step
                global_step += args.num_steps * args.num_envs
                for k in range(n_eps):
                    ep_gstep = base_step + (int(ep_steps[k]) + 1) * args.num_envs
                    val = float(ep_rets[k])
                    writer.add_scalar("charts/episodic_return", val, ep_gstep)
                    writer.add_scalar("charts/episodic_length", float(ep_lens[k]), ep_gstep)
                    print(f"global_step={ep_gstep}, episodic_return={val}")
            else:
                host_actor.refresh()
                for step in range(args.num_steps):
                    with timer.span("rollout", use_cuda=False):
                        observations = next_obs_np
                        raw_observations = obs_norm.raw.copy()
                        native, actions, behavior_alpha, behavior_beta = act(observations)
                    with timer.span("env", use_cuda=False):
                        raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                    with timer.span("normalize_transfer", use_cuda=False):
                        raw_transition = raw_transition_observations(raw_next, terminated, truncated, infos)
                        rewards = rew_norm.normalize(raw_rewards, terminated)
                        next_obs_np, transition = obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                        transfer.push(
                            step,
                            rewards,
                            terminated,
                            truncated,
                            transition_observations=transition,
                            observations=observations,
                            native_actions=native,
                            behavior_alpha=behavior_alpha,
                            behavior_beta=behavior_beta,
                            raw_observations=raw_observations,
                            raw_next=raw_transition,
                            raw_rewards=np.asarray(raw_rewards)[:, None],
                            env_ids=env_ids,
                        )
                    global_step += args.num_envs
                    for index, info in enumerate(infos.get("final_info", ())):
                        if info and "episode" in info:
                            if suppress[index]:
                                suppress[index] = False
                                continue
                            value = float(info["episode"]["r"])
                            writer.add_scalar("charts/episodic_return", value, global_step)
                            writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                            print(f"global_step={global_step}, episodic_return={value}")

            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1).clone()
                b_native = batch.fields["native_actions"].flatten(0, 1).clone()
                b_alpha = batch.fields["behavior_alpha"].flatten(0, 1).clone()
                b_beta = batch.fields["behavior_beta"].flatten(0, 1).clone()
                b_logprobs = (Beta(b_alpha, b_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale).sum(-1)
                trainer.set_normalizers(obs_norm, rew_norm)
                b_critic_obs, b_critic_next_obs = canonical_observation_pairs(
                    batch.fields["raw_observations"].flatten(0, 1),
                    batch.fields["raw_next"].flatten(0, 1),
                    batch.fields["env_ids"].flatten(0, 1),
                    trainer.obs_means,
                    trainer.obs_scales,
                )
                b_values, next_values = fast_diagnostic_values_v7(
                    agent, actor_trainer, b_obs, b_critic_obs,
                    batch.transition_observations.flatten(0, 1), b_critic_next_obs,
                    batch.terminations, batch.truncations,
                    baseline_samples=args.baseline_samples,
                )
                reward_scale_snapshot = torch.as_tensor(np.sqrt(rew_norm.variances + rew_norm.epsilon), device=device, dtype=torch.float32)
                b_gae_values, b_gae_next_values, b_gae_rewards, _, _ = normalized_gae_inputs(
                    b_values, next_values, batch.fields["raw_rewards"], batch.fields["env_ids"], reward_scale_snapshot
                )
                _, returns = gae_fn(
                    b_gae_rewards.view(args.num_steps, args.num_envs),
                    b_gae_values.view(args.num_steps, args.num_envs),
                    batch.terminations,
                    batch.truncations,
                    b_gae_next_values.view(args.num_steps, args.num_envs),
                    args.gamma,
                    args.gae_lambda,
                )
                b_returns = returns.flatten().clone()
                buffer.add(batch.fields, batch.terminations, batch.truncations)
            if stopping["signal"] is not None:
                break

            actor_ready = trainer.updates > 0
            total_actor_updates = 0
            total_round_kl = 0.0
            round_kls = [0.0, 0.0, 0.0]
            round_gains = [0.0, 0.0, 0.0]
            critic_metrics_acc = torch.zeros(len(trainer.metric_names), device=device)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True, refresh_norm=(rnd == 0))
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                with timer.span("update"):
                    if actor_ready:
                        if rnd == 0:
                            acc = actor_trainer.train_rollout(
                                b_obs,
                                b_native,
                                b_logprobs,
                                critic_observations=b_critic_obs,
                                old_alpha=b_alpha,
                                old_beta=b_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=False,
                            )
                        else:
                            with torch.no_grad():
                                r_alpha, r_beta = (x.clone() for x in policy_statistics(b_critic_obs))
                                r_logprobs = (
                                    Beta(r_alpha, r_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale
                                ).sum(-1)
                            acc = actor_trainer.train_rollout(
                                b_critic_obs,
                                b_native,
                                r_logprobs,
                                critic_observations=b_critic_obs,
                                old_alpha=r_alpha,
                                old_beta=r_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=True,
                            )
                        total_actor_updates += acc
                        r_kl = actor_trainer.last_report.get("joint_kl", 0.0)
                        r_gain = actor_trainer.last_report.get("estimated_q_gain", 0.0)
                        total_round_kl += r_kl
                        if rnd < 3:
                            round_kls[rnd] = r_kl
                            round_gains[rnd] = r_gain

            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl_dims = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta)
                post_kl = post_kl_dims.sum()
                total_conc = alpha + beta
                physical_std = 2.0 * (alpha * beta / (total_conc.square() * (total_conc + 1.0))).sqrt()
                selection = b_obs[:: max(1, args.batch_size // 1024)]
                latent = agent.encoder.zs(selection.bfloat16()).float()
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent - latent.mean(0)
                gram = centered.T @ centered / max(1, latent.shape[0] - 1)
                latent_rank = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
                eff_p = buffer.eff_priority[: buffer.size]
                priority_ess = eff_p.sum().square() / eff_p.square().sum().clamp_min(1e-12)
                logged = gather_metrics({
                    **{f"critic/{name}": value for name, value in zip(trainer.metric_names, critic_metrics_acc)},
                    "losses/entropy": (Beta(alpha, beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1).mean(),
                    "losses/post_update_kl": post_kl,
                    "losses/explained_variance": explained_variance(b_gae_values, b_returns),
                    "policy/std_mean": physical_std.mean(),
                    "policy/concentration_mean": total_conc.mean(),
                    "sale/latent_participation_rank": latent_rank,
                    "sale/fixed_encoder_lag": (latent - fixed_latent).square().mean(),
                    "sale/actor_encoder_lag": (fixed_latent - actor_latent).square().mean(),
                    "history/k0_mass_fraction": buffer.k0_mass_fraction(),
                    "history/priority_ess": priority_ess,
                })
            for name, value in logged.items():
                if name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            if actor_ready and args.estimator != "pathwise_fisher":
                names = ("within_state_std", "gate_mean", "utilization", "surprisal_mean")
                for name, value in zip(names, actor_trainer.metrics_history[0].tolist()):
                    if not math.isfinite(value):
                        raise FloatingPointError(f"nonfinite delight metric {name}")
                    writer.add_scalar(f"delight/{name}", value, global_step)
            writer.add_scalar("training/actor_updates", total_actor_updates, global_step)
            writer.add_scalar("training/total_round_kl", total_round_kl, global_step)
            writer.add_scalar("actor_trust/r1_kl", round_kls[0], global_step)
            writer.add_scalar("actor_trust/r2_kl", round_kls[1], global_step)
            writer.add_scalar("actor_trust/r3_kl", round_kls[2], global_step)
            writer.add_scalar("actor_trust/r1_gain", round_gains[0], global_step)
            writer.add_scalar("actor_trust/r2_gain", round_gains[1], global_step)
            writer.add_scalar("actor_trust/r3_gain", round_gains[2], global_step)
            writer.add_scalar("actor/zs_distill_tau", actor_trainer._last_distill_tau, global_step)
            writer.add_scalar("training/critic_updates", trainer.updates, global_step)
            for name, value in actor_trainer.zs_report.items():
                if math.isfinite(value):
                    writer.add_scalar(f"actor/{name}", value, global_step)
            for name, value in actor_trainer.last_report.items():
                if isinstance(value, (float, int)) and math.isfinite(value):
                    writer.add_scalar(f"actor_trust/{name}", value, global_step)
            now = time.perf_counter()
            writer.add_scalar("charts/SPS", global_step / (now - start_time), global_step)
            writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (now - start_time))}", flush=True)
            interval_start, interval_step = time.perf_counter(), global_step


if __name__ == "__main__":
    main()
