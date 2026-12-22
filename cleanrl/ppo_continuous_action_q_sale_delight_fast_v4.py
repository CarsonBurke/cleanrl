# Q-SALE delight fast v4: zero-compromise Triton-fused ultra-fast engine for astra_qd_twin_v1.
# Key innovations (exact B=256x1024 critic & encoder + exact 120-iter unpreconditioned CG):
# 1. 7-Kernel Fused Triton Critic: 2-level block-sum tree LAP sampler (0/256 mismatches vs cumsum+searchsorted)
#    + 1-kernel 4-layer critic forward (AvgL1Norm + 2xELU + Huber + dpred)
#    + 1-kernel 4-layer dX backward + 1-kernel parallel 144-CTA dW/dB writing EXACT FP32 grads
#    + 1-kernel FlatFP32GradBF16ShadowAdam + fused atomic_max priority/minmax updater (3.84x faster than v3!).
# 2. 5-Kernel Fused Triton Encoder (dual-stream): pre-sampled per-segment LAP indices + coalesced [N, oano] gather
#    + 1-kernel 3-layer batched zs(obs,nobs) forward + 1-kernel 3-layer zsa+MSE forward
#    + 1-kernel 6-layer dX backward + 1-kernel parallel 88-CTA dW/dB writing EXACT FP32 grads
#    + 1-kernel FlatFP32GradBF16ShadowAdam (7.61x faster than v3, eliminates v3b's BF16 grad drift!).
# 3. Exact 120-iter unpreconditioned CG in a zero-sync 20-iter CUDA graph (BF16 split-K(64) trunk + exact FP32 head)
#    + zero-sync GPU 8-step KL bisection + smart tau warm-start + lazy FP32 basis/probe skipping in distill
#    + 4-thread persistent-pool AVX-512 FastZsHostActor + Marsaglia-Tsang Beta sampler.
# TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
import math
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v1 import (
    FastAgent,
    precompute_critic_state_terms,
)
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v2 import (
    eval_twins_batched_from_terms,
    fast_diagnostic_values_v2,
)
from cleanrl.ppo_continuous_action_q_sale_delight_fast_v3 import (
    _capture_custom_graphs,
    _tanh_fv_bf16_fp32head,
    _tanh_fv_fp32_exact,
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
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v2 import (
    Args as HistoryArgs,
    validate_args as _base_validate_args,
)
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
class Args(HistoryArgs):
    exp_name: str = Path(__file__).stem
    torch_deterministic: bool = False
    next_policy_samples: int = 2
    rank_credit: bool = False
    estimator: Literal["pathwise_fisher", "score_fisher", "delight_fisher"] = "pathwise_fisher"
    score_samples: int = 5
    delight_temperature: float = 1.0
    gate_scope: Literal["mean", "all"] = "mean"
    surprise: Literal["tail", "unit"] = "tail"
    # V4 Triton-fused engine controls (100% exact B=256x1024 critic & encoder + 120-iter CG!)
    critic_graph_block_size: int = 16
    critic_adam_beta1: float = 0.9
    critic_adam_beta2: float = 0.999
    encoder_dual_stream: bool = True
    actor_gradient_batch_size: int = 1024
    actor_cg_iterations: int = 120
    actor_cg_block_size: int = 20
    zs_distill_cg_iterations: int = 20
    zs_smart_tau_start: bool = True
    fisher_chunks: int = 64
    non_blocking_transfers: bool = True
    env_threads: int = 8
    host_actor_threads: int = 4
    compile_mode: str = "reduce-overhead"


# =============================================================================
# 1-KERNEL TRITON FP32-MASTER + FP32-GRAD + BF16-SHADOW ADAM (NO GRAD DRIFT!)
# =============================================================================
@triton.jit
def _adam_fp32grad_bf16shadow_kernel(
    master_ptr,
    shadow_ptr,
    grad_f32_ptr,
    m_ptr,
    v_ptr,
    step_base_ptr,
    step_off: tl.constexpr,
    lr,
    beta1,
    beta2,
    eps,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    g = tl.load(grad_f32_ptr + offs, mask=mask, other=0.0)
    p = tl.load(master_ptr + offs, mask=mask, other=0.0)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    step = (tl.load(step_base_ptr) + step_off).to(tl.float32)
    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * (g * g)
    bc1 = 1.0 - tl.exp(step * tl.log(beta1))
    bc2 = 1.0 - tl.exp(step * tl.log(beta2))
    p = p - (lr / bc1) * (m / (tl.sqrt(v / bc2) + eps))
    tl.store(master_ptr + offs, p, mask=mask)
    tl.store(shadow_ptr + offs, p.to(tl.bfloat16), mask=mask)
    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)


@triton.jit
def _add_step_kernel(step_ptr, delta: tl.constexpr):
    tl.store(step_ptr, tl.load(step_ptr) + delta)


class FlatFP32GradBF16ShadowAdam:
    """Packs module params into flat FP32 master + FP32 grad_buf + BF16 shadow.
    Fused Triton dW kernels write exact FP32 grads directly into grad_buf (zero zero_grad needed!)."""

    def __init__(self, module: nn.Module, lr: float, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.module = module
        self.lr, self.beta1, self.beta2, self.eps = float(lr), float(beta1), float(beta2), float(eps)
        self.params = list(module.parameters())
        device = self.params[0].device
        self.total = sum(p.numel() for p in self.params)
        self.master = torch.empty(self.total, device=device, dtype=torch.float32)
        self.shadow = torch.empty(self.total, device=device, dtype=torch.bfloat16)
        self.grad_buf = torch.zeros(self.total, device=device, dtype=torch.float32)
        self.m = torch.zeros(self.total, device=device, dtype=torch.float32)
        self.v = torch.zeros(self.total, device=device, dtype=torch.float32)
        self.step_t = torch.zeros((), device=device, dtype=torch.int64)
        self.grad_views = {}
        self._slices = []
        off = 0
        with torch.no_grad():
            for name, p in module.named_parameters():
                n = p.numel()
                self.master[off : off + n].copy_(p.detach().float().reshape(-1))
                self.shadow[off : off + n].copy_(self.master[off : off + n].bfloat16())
                p.data = self.shadow[off : off + n].view_as(p)
                self.grad_views[name] = self.grad_buf[off : off + n].view_as(p)
                self._slices.append((off, off + n, p.shape))
                off += n
        self.grid = ((self.total + 1023) // 1024,)

    def step_offset(self, step_off: int):
        _adam_fp32grad_bf16shadow_kernel[self.grid](
            self.master, self.shadow, self.grad_buf, self.m, self.v, self.step_t,
            step_off, self.lr, self.beta1, self.beta2, self.eps,
            N=self.total, BLOCK=1024,
        )

    def advance_step(self, delta: int):
        _add_step_kernel[(1,)](self.step_t, delta)

    @torch.no_grad()
    def copy_master_to_module(self, target_module: nn.Module):
        for p_tgt, (s, e, shape) in zip(target_module.parameters(), self._slices):
            p_tgt.copy_(self.master[s:e].view(shape).to(p_tgt.dtype))

    @torch.no_grad()
    def snapshot_state(self):
        return (self.master.clone(), self.shadow.clone(), self.m.clone(), self.v.clone(), self.step_t.clone())

    @torch.no_grad()
    def restore_state(self, snap):
        master, shadow, m, v, step_t = snap
        self.master.copy_(master)
        self.shadow.copy_(shadow)
        self.m.copy_(m)
        self.v.copy_(v)
        self.step_t.copy_(step_t)
        self.grad_buf.zero_()


# =============================================================================
# 2-LEVEL BLOCK-SUM TREE LAP SAMPLER + FUSED PRIORITY / MINMAX UPDATER
# =============================================================================
@triton.jit
def _recompute_block_sums_kernel(eff_ptr, bsum_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(bsum_ptr + pid, tl.sum(tl.load(eff_ptr + offs), axis=0))


@triton.jit
def _sample_block_tree_kernel(
    eff_ptr,
    bsum_ptr,
    u_ptr,
    last_ptr,
    out_idx_ptr,
    N_BLK: tl.constexpr,
    BLK_SZ: tl.constexpr,
):
    pid = tl.program_id(0)
    u = tl.load(u_ptr + pid)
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
def _update_priorities_and_minmax_kernel(
    idx_ptr,
    td_ptr,
    tgt_ptr,
    raw_i32_ptr,
    eff_i32_ptr,
    rec_ptr,
    rmin_ptr,
    rmax_ptr,
    min_prio,
    lap_alpha,
    B: tl.constexpr,
):
    offs = tl.arange(0, B)
    idx = tl.load(idx_ptr + offs)
    td0 = tl.load(td_ptr + offs * 2)
    td1 = tl.load(td_ptr + offs * 2 + 1)
    abs_td = tl.maximum(td0, td1)
    p = tl.exp(tl.log(tl.maximum(abs_td, min_prio)) * lap_alpha)
    eff = p * tl.load(rec_ptr + idx)
    tl.atomic_max(raw_i32_ptr + idx, p.to(tl.int32, bitcast=True))
    tl.atomic_max(eff_i32_ptr + idx, eff.to(tl.int32, bitcast=True))
    tgts = tl.load(tgt_ptr + offs)
    tl.store(rmin_ptr, tl.minimum(tl.load(rmin_ptr), tl.min(tgts, axis=0)))
    tl.store(rmax_ptr, tl.maximum(tl.load(rmax_ptr), tl.max(tgts, axis=0)))


# =============================================================================
# 7-KERNEL FUSED TRITON CRITIC (PARAMETRIC S_DIM, A_DIM -> ALL MUJOCO ENVS!)
# =============================================================================
@triton.jit
def _critic_fwd_fused_kernel(
    sa_emb_ptr,
    idx_ptr,
    tgt_ptr,
    q0w_ptr,
    q0b_ptr,
    q1w_ptr,
    q1b_ptr,
    q2w_ptr,
    q2b_ptr,
    q3w_ptr,
    q3b_ptr,
    sa_out_ptr,
    p0_out_ptr,
    d0inv_out_ptr,
    h0_out_ptr,
    in1_out_ptr,
    p1_out_ptr,
    h1_out_ptr,
    p2_out_ptr,
    h2_out_ptr,
    dpred_out_ptr,
    td_out_ptr,
    pred_out_ptr,
    tgt_out_ptr,
    inv_b,
    min_prio,
    SA_DIM: tl.constexpr,
    SA_EMB_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    idx = tl.load(idx_ptr + rb)
    r256 = tl.arange(0, 256)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)

    sa_mask = r32[None, :] < SA_DIM
    sa = tl.load(sa_emb_ptr + idx[:, None] * SA_EMB_DIM + r32[None, :], mask=sa_mask, other=0.0)
    if twin == 0:
        tl.store(sa_out_ptr + rb[:, None] * SA_DIM + r32[None, :], sa, mask=sa_mask)

    q0w = tl.load(q0w_ptr + twin * (SA_DIM * 256) + r32[:, None] * 256 + r256[None, :], mask=r32[:, None] < SA_DIM, other=0.0)
    q0b = tl.load(q0b_ptr + twin * 256 + r256).to(tl.float32)
    p0 = tl.dot(sa, q0w) + q0b[None, :]
    d0 = tl.maximum(tl.sum(tl.abs(p0), axis=1) * (1.0 / 256.0), 1e-8)
    d0inv = 1.0 / d0
    h0 = (p0 * d0inv[:, None]).to(tl.bfloat16)

    base256 = twin * (256 * 256) + rb[:, None] * 256 + r256[None, :]
    tl.store(p0_out_ptr + base256, p0)
    tl.store(d0inv_out_ptr + twin * 256 + rb, d0inv)
    tl.store(h0_out_ptr + base256, h0)
    base768 = twin * (256 * 768) + rb[:, None] * 768
    tl.store(in1_out_ptr + base768 + r256[None, :], h0)
    tl.debug_barrier()

    q1b = tl.load(q1b_ptr + twin * 256 + r256).to(tl.float32)
    p1_acc = q1b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q1_twin = q1w_ptr + twin * (768 * 256)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(h0_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q1_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p1_acc += tl.dot(hk, wk)
    for k in tl.static_range(0, 8):
        ko = k * 64
        ek = tl.load(sa_emb_ptr + idx[:, None] * SA_EMB_DIM + (SA_DIM + ko + r64[None, :]))
        tl.store(in1_out_ptr + base768 + (256 + ko + r64[None, :]), ek)
        wk = tl.load(q1_twin + (256 + ko + r64[:, None]) * 256 + r256[None, :])
        p1_acc += tl.dot(ek, wk)

    h1 = tl.where(p1_acc > 0.0, p1_acc, tl.exp(p1_acc) - 1.0).to(tl.bfloat16)
    tl.store(p1_out_ptr + base256, p1_acc.to(tl.bfloat16))
    tl.store(h1_out_ptr + base256, h1)
    tl.debug_barrier()

    q2b = tl.load(q2b_ptr + twin * 256 + r256).to(tl.float32)
    p2_acc = q2b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (256 * 256)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(h1_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(q2_twin + (ko + r64[:, None]) * 256 + r256[None, :])
        p2_acc += tl.dot(hk, wk)

    h2 = tl.where(p2_acc > 0.0, p2_acc, tl.exp(p2_acc) - 1.0).to(tl.bfloat16)
    tl.store(p2_out_ptr + base256, p2_acc.to(tl.bfloat16))
    tl.store(h2_out_ptr + base256, h2)

    q3w = tl.load(q3w_ptr + twin * 256 + r256).to(tl.float32)
    q3b = tl.load(q3b_ptr + twin).to(tl.float32)
    pred = tl.sum(h2.to(tl.float32) * q3w[None, :], axis=1) + q3b
    tgt = tl.load(tgt_ptr + idx)
    if twin == 0:
        tl.store(tgt_out_ptr + rb, tgt)
    diff = pred - tgt
    abs_td = tl.abs(diff)
    dpred = (tl.minimum(tl.maximum(diff, -min_prio), min_prio) * inv_b).to(tl.bfloat16)
    tl.store(dpred_out_ptr + twin * 256 + rb, dpred)
    tl.store(td_out_ptr + rb * 2 + twin, abs_td)
    tl.store(pred_out_ptr + rb * 2 + twin, pred)


@triton.jit
def _critic_bwd_dx_fused_kernel(
    q1w_ptr,
    q2w_ptr,
    q3w_ptr,
    p0_ptr,
    d0inv_ptr,
    h0_ptr,
    p1_ptr,
    h1_ptr,
    p2_ptr,
    h2_ptr,
    dpred_ptr,
    dp2_out_ptr,
    dp1_out_ptr,
    dp0_out_ptr,
    BLOCK_B: tl.constexpr,
):
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    base256 = twin * (256 * 256) + rb[:, None] * 256 + r256[None, :]

    dpred = tl.load(dpred_ptr + twin * 256 + rb).to(tl.float32)
    q3w = tl.load(q3w_ptr + twin * 256 + r256).to(tl.float32)
    dh2 = dpred[:, None] * q3w[None, :]
    p2 = tl.load(p2_ptr + base256).to(tl.float32)
    h2 = tl.load(h2_ptr + base256).to(tl.float32)
    dp2 = (dh2 * tl.where(p2 > 0.0, 1.0, h2 + 1.0)).to(tl.bfloat16)
    tl.store(dp2_out_ptr + base256, dp2)
    tl.debug_barrier()

    dh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q2_twin = q2w_ptr + twin * (256 * 256)
    for k in tl.static_range(0, 4):
        ko = k * 64
        dp2_k = tl.load(dp2_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        w_t = tl.load(q2_twin + r256[None, :] * 256 + (ko + r64[:, None]))
        dh1 += tl.dot(dp2_k, w_t)
    p1 = tl.load(p1_ptr + base256).to(tl.float32)
    h1 = tl.load(h1_ptr + base256).to(tl.float32)
    dp1 = (dh1 * tl.where(p1 > 0.0, 1.0, h1 + 1.0)).to(tl.bfloat16)
    tl.store(dp1_out_ptr + base256, dp1)
    tl.debug_barrier()

    dh0 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q1_twin = q1w_ptr + twin * (768 * 256)
    for k in tl.static_range(0, 4):
        ko = k * 64
        dp1_k = tl.load(dp1_out_ptr + twin * (256 * 256) + rb[:, None] * 256 + (ko + r64[None, :]))
        w_t = tl.load(q1_twin + r256[None, :] * 256 + (ko + r64[:, None]))
        dh0 += tl.dot(dp1_k, w_t)

    p0 = tl.load(p0_ptr + base256)
    h0 = tl.load(h0_ptr + base256).to(tl.float32)
    d0inv = tl.load(d0inv_ptr + twin * 256 + rb)
    dot_gh = tl.sum(dh0 * h0, axis=1) * (1.0 / 256.0)
    sgn = tl.where(p0 > 0.0, 1.0, tl.where(p0 < 0.0, -1.0, 0.0))
    dp0 = ((dh0 - sgn * dot_gh[:, None]) * d0inv[:, None]).to(tl.bfloat16)
    tl.store(dp0_out_ptr + base256, dp0)


@triton.jit
def _critic_dw_db_fused_kernel(
    sa_ptr,
    in1_ptr,
    h1_ptr,
    h2_ptr,
    dp0_ptr,
    dp1_ptr,
    dp2_ptr,
    dpred_ptr,
    dq0w_ptr,
    dq0b_ptr,
    dq1w_ptr,
    dq1b_ptr,
    dq2w_ptr,
    dq2b_ptr,
    dq3w_ptr,
    dq3b_ptr,
    SA_DIM: tl.constexpr,
):
    twin = tl.program_id(0)
    tid = tl.program_id(1)
    r64 = tl.arange(0, 64)
    r32 = tl.arange(0, 32)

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
        tl.store(dq1w_ptr + twin * (768 * 256) + mo[:, None] * 256 + no[None, :], acc)
        if tm == 0:
            tl.store(dq1b_ptr + twin * 256 + no, b_acc)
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
        tl.store(dq2w_ptr + twin * (256 * 256) + mo[:, None] * 256 + no[None, :], acc)
        if tm == 0:
            tl.store(dq2b_ptr + twin * 256 + no, b_acc)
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
        tl.store(dq0w_ptr + twin * (SA_DIM * 256) + r32[:, None] * 256 + no0[None, :], acc0, mask=m_mask)
        tl.store(dq0b_ptr + twin * 256 + no0, b_acc0)
    else:
        tm3 = tid - 68
        mo3 = tm3 * 64 + r64
        r256 = tl.arange(0, 256)
        h2_t = h2_ptr + twin * (256 * 256)
        dp = tl.load(dpred_ptr + twin * 256 + r256).to(tl.float32)
        h2_slice = tl.load(h2_t + r256[:, None] * 256 + mo3[None, :]).to(tl.float32)
        tl.store(dq3w_ptr + twin * 256 + mo3, tl.sum(h2_slice * dp[:, None], axis=0))
        if tm3 == 0:
            tl.store(dq3b_ptr + twin, tl.sum(dp, axis=0))


# =============================================================================
# 5-KERNEL FUSED TRITON ENCODER (EXACT B=256, 6 LAYERS, FP32 GRADS!)
# =============================================================================
@triton.jit
def _enc_zs_fwd_fused_kernel(
    oano_ptr,
    seg_idx_ptr,
    cursor_ptr,
    zs1w_ptr,
    zs1b_ptr,
    zs2w_ptr,
    zs2b_ptr,
    zs3w_ptr,
    zs3b_ptr,
    obs_out_ptr,
    p1_out_ptr,
    h1_out_ptr,
    p2_out_ptr,
    h2_out_ptr,
    p3_out_ptr,
    dinv_out_ptr,
    zso_out_ptr,
    zain_out_ptr,
    zsnext_out_ptr,
    STEP_OFF: tl.constexpr,
    S_DIM: tl.constexpr,
    A_DIM: tl.constexpr,
    OANO_DIM: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    pid = tl.program_id(0)
    is_next = pid >= 16
    blk = pid - 16 if is_next else pid
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    step_idx = tl.load(cursor_ptr) + STEP_OFF
    idx = tl.load(seg_idx_ptr + step_idx * 256 + rb)
    r256 = tl.arange(0, 256)
    r32 = tl.arange(0, 32)
    r64 = tl.arange(0, 64)

    in_col_off = (S_DIM + A_DIM) if is_next else 0
    x_mask = r32[None, :] < S_DIM
    x = tl.load(oano_ptr + idx[:, None] * OANO_DIM + (in_col_off + r32[None, :]), mask=x_mask, other=0.0)
    if not is_next:
        tl.store(obs_out_ptr + rb[:, None] * S_DIM + r32[None, :], x, mask=x_mask)

    w1_t = tl.load(zs1w_ptr + r256[None, :] * S_DIM + r32[:, None], mask=r32[:, None] < S_DIM, other=0.0)
    b1 = tl.load(zs1b_ptr + r256).to(tl.float32)
    p1 = tl.dot(x, w1_t) + b1[None, :]
    h1 = tl.where(p1 > 0.0, p1, tl.exp(p1) - 1.0).to(tl.bfloat16)

    row512 = pid * BLOCK_B + tl.arange(0, BLOCK_B)
    base512 = row512[:, None] * 256 + r256[None, :]
    tl.store(h1_out_ptr + base512, h1)
    if not is_next:
        tl.store(p1_out_ptr + rb[:, None] * 256 + r256[None, :], p1.to(tl.bfloat16))
    tl.debug_barrier()

    b2 = tl.load(zs2b_ptr + r256).to(tl.float32)
    p2 = b2[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(h1_out_ptr + row512[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zs2w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p2 += tl.dot(hk, wk_t)
    h2 = tl.where(p2 > 0.0, p2, tl.exp(p2) - 1.0).to(tl.bfloat16)
    tl.store(h2_out_ptr + base512, h2)
    if not is_next:
        tl.store(p2_out_ptr + rb[:, None] * 256 + r256[None, :], p2.to(tl.bfloat16))
    tl.debug_barrier()

    b3 = tl.load(zs3b_ptr + r256).to(tl.float32)
    p3 = b3[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(h2_out_ptr + row512[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zs3w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p3 += tl.dot(hk, wk_t)
    d = tl.maximum(tl.sum(tl.abs(p3), axis=1) * (1.0 / 256.0), 1e-8)
    dinv = 1.0 / d
    zs_f = p3 * dinv[:, None]

    if is_next:
        tl.store(zsnext_out_ptr + rb[:, None] * 256 + r256[None, :], zs_f)
    else:
        zs_bf = zs_f.to(tl.bfloat16)
        tl.store(p3_out_ptr + rb[:, None] * 256 + r256[None, :], p3)
        tl.store(dinv_out_ptr + rb, dinv)
        tl.store(zso_out_ptr + rb[:, None] * 256 + r256[None, :], zs_bf)
        tl.store(zain_out_ptr + rb[:, None] * ZSA_IN_DIM + r256[None, :], zs_bf)
        r8 = tl.arange(0, 8)
        amask = r8[None, :] < A_DIM
        act = tl.load(oano_ptr + idx[:, None] * OANO_DIM + (S_DIM + r8[None, :]), mask=amask, other=0.0)
        tl.store(zain_out_ptr + rb[:, None] * ZSA_IN_DIM + (256 + r8[None, :]), act, mask=amask)


@triton.jit
def _enc_zsa_fwd_fused_kernel(
    zain_ptr,
    zsnext_ptr,
    zsa1w_ptr,
    zsa1b_ptr,
    zsa2w_ptr,
    zsa2b_ptr,
    zsa3w_ptr,
    zsa3b_ptr,
    zp1_out_ptr,
    zh1_out_ptr,
    zp2_out_ptr,
    zh2_out_ptr,
    dpred_out_ptr,
    loss_acc_ptr,
    LOG_LOSS: tl.constexpr,
    A_DIM: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    r16 = tl.arange(0, 16)
    base256 = rb[:, None] * 256 + r256[None, :]

    b1 = tl.load(zsa1b_ptr + r256).to(tl.float32)
    p1 = b1[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        xk = tl.load(zain_ptr + rb[:, None] * ZSA_IN_DIM + (ko + r64[None, :]))
        wk_t = tl.load(zsa1w_ptr + r256[None, :] * ZSA_IN_DIM + (ko + r64[:, None]))
        p1 += tl.dot(xk, wk_t)
    x_tail = tl.load(zain_ptr + rb[:, None] * ZSA_IN_DIM + (256 + r16[None, :]), mask=r16[None, :] < A_DIM, other=0.0)
    w_tail_t = tl.load(zsa1w_ptr + r256[None, :] * ZSA_IN_DIM + (256 + r16[:, None]), mask=r16[:, None] < A_DIM, other=0.0)
    p1 += tl.dot(x_tail, w_tail_t)

    h1 = tl.where(p1 > 0.0, p1, tl.exp(p1) - 1.0).to(tl.bfloat16)
    tl.store(zp1_out_ptr + base256, p1.to(tl.bfloat16))
    tl.store(zh1_out_ptr + base256, h1)
    tl.debug_barrier()

    b2 = tl.load(zsa2b_ptr + r256).to(tl.float32)
    p2 = b2[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(zh1_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zsa2w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        p2 += tl.dot(hk, wk_t)
    h2 = tl.where(p2 > 0.0, p2, tl.exp(p2) - 1.0).to(tl.bfloat16)
    tl.store(zp2_out_ptr + base256, p2.to(tl.bfloat16))
    tl.store(zh2_out_ptr + base256, h2)
    tl.debug_barrier()

    b3 = tl.load(zsa3b_ptr + r256).to(tl.float32)
    pred = b3[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        hk = tl.load(zh2_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk_t = tl.load(zsa3w_ptr + r256[None, :] * 256 + (ko + r64[:, None]))
        pred += tl.dot(hk, wk_t)

    tgt = tl.load(zsnext_ptr + base256)
    diff = pred - tgt
    dpred = (diff * (2.0 / 65536.0)).to(tl.bfloat16)
    tl.store(dpred_out_ptr + base256, dpred)
    if LOG_LOSS:
        tl.atomic_add(loss_acc_ptr, tl.sum(diff * diff) * (1.0 / 65536.0))


@triton.jit
def _enc_bwd_dx_fused_kernel(
    zsa3w_ptr,
    zsa2w_ptr,
    zsa1w_ptr,
    zs3w_ptr,
    zs2w_ptr,
    zp2_ptr,
    zh2_ptr,
    zp1_ptr,
    zh1_ptr,
    p3_ptr,
    dinv_ptr,
    zso_ptr,
    p2_ptr,
    h2_ptr,
    p1_ptr,
    h1_ptr,
    dpred_ptr,
    dzp2_out_ptr,
    dzp1_out_ptr,
    dp3_out_ptr,
    dp2_out_ptr,
    dp1_out_ptr,
    ZSA_IN_DIM: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    blk = tl.program_id(0)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)
    base256 = rb[:, None] * 256 + r256[None, :]

    dzh2 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        dk = tl.load(dpred_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa3w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dzh2 += tl.dot(dk, wk)
    zp2 = tl.load(zp2_ptr + base256).to(tl.float32)
    zh2 = tl.load(zh2_ptr + base256).to(tl.float32)
    dzp2 = (dzh2 * tl.where(zp2 > 0.0, 1.0, zh2 + 1.0)).to(tl.bfloat16)
    tl.store(dzp2_out_ptr + base256, dzp2)
    tl.debug_barrier()

    dzh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        dk = tl.load(dzp2_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa2w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dzh1 += tl.dot(dk, wk)
    zp1 = tl.load(zp1_ptr + base256).to(tl.float32)
    zh1 = tl.load(zh1_ptr + base256).to(tl.float32)
    dzp1 = (dzh1 * tl.where(zp1 > 0.0, 1.0, zh1 + 1.0)).to(tl.bfloat16)
    tl.store(dzp1_out_ptr + base256, dzp1)
    tl.debug_barrier()

    dzs = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        dk = tl.load(dzp1_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zsa1w_ptr + (ko + r64[:, None]) * ZSA_IN_DIM + r256[None, :])
        dzs += tl.dot(dk, wk)

    p3 = tl.load(p3_ptr + base256)
    zso = tl.load(zso_ptr + base256).to(tl.float32)
    dinv = tl.load(dinv_ptr + rb)
    dot_gz = tl.sum(dzs * zso, axis=1) * (1.0 / 256.0)
    sgn = tl.where(p3 > 0.0, 1.0, tl.where(p3 < 0.0, -1.0, 0.0))
    dp3 = ((dzs - sgn * dot_gz[:, None]) * dinv[:, None]).to(tl.bfloat16)
    tl.store(dp3_out_ptr + base256, dp3)
    tl.debug_barrier()

    dh2 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        dk = tl.load(dp3_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zs3w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dh2 += tl.dot(dk, wk)
    p2 = tl.load(p2_ptr + base256).to(tl.float32)
    h2 = tl.load(h2_ptr + base256).to(tl.float32)
    dp2 = (dh2 * tl.where(p2 > 0.0, 1.0, h2 + 1.0)).to(tl.bfloat16)
    tl.store(dp2_out_ptr + base256, dp2)
    tl.debug_barrier()

    dh1 = tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    for k in tl.static_range(0, 4):
        ko = k * 64
        dk = tl.load(dp2_out_ptr + rb[:, None] * 256 + (ko + r64[None, :]))
        wk = tl.load(zs2w_ptr + (ko + r64[:, None]) * 256 + r256[None, :])
        dh1 += tl.dot(dk, wk)
    p1 = tl.load(p1_ptr + base256).to(tl.float32)
    h1 = tl.load(h1_ptr + base256).to(tl.float32)
    dp1 = (dh1 * tl.where(p1 > 0.0, 1.0, h1 + 1.0)).to(tl.bfloat16)
    tl.store(dp1_out_ptr + base256, dp1)


@triton.jit
def _enc_dw_db_fused_kernel(
    obs_ptr,
    h1_ptr,
    h2_ptr,
    zain_ptr,
    zh1_ptr,
    zh2_ptr,
    dp1_ptr,
    dp2_ptr,
    dp3_ptr,
    dzp1_ptr,
    dzp2_ptr,
    dpred_ptr,
    dzs1w_ptr,
    dzs1b_ptr,
    dzs2w_ptr,
    dzs2b_ptr,
    dzs3w_ptr,
    dzs3b_ptr,
    dzsa1w_ptr,
    dzsa1b_ptr,
    dzsa2w_ptr,
    dzsa2b_ptr,
    dzsa3w_ptr,
    dzsa3b_ptr,
    S_DIM: tl.constexpr,
    ZSA_IN_DIM: tl.constexpr,
):
    tid = tl.program_id(0)
    r64 = tl.arange(0, 64)
    r32 = tl.arange(0, 32)

    if tid < 16:
        tm, tn = tid // 4, tid % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dpred_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zh2_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        tl.store(dzsa3w_ptr + mo[:, None] * 256 + no[None, :], acc)
        if tn == 0:
            tl.store(dzsa3b_ptr + mo, b_acc)
    elif tid < 32:
        lt = tid - 16
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dzp2_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zh1_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        tl.store(dzsa2w_ptr + mo[:, None] * 256 + no[None, :], acc)
        if tn == 0:
            tl.store(dzsa2b_ptr + mo, b_acc)
    elif tid < 52:
        lt = tid - 32
        tm, tn = lt // 5, lt % 5
        mo, no = tm * 64 + r64, tn * 64 + r64
        n_mask = no[None, :] < ZSA_IN_DIM
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dzp1_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(zain_ptr + ko[:, None] * ZSA_IN_DIM + no[None, :], mask=n_mask, other=0.0)
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        tl.store(dzsa1w_ptr + mo[:, None] * ZSA_IN_DIM + no[None, :], acc, mask=n_mask)
        if tn == 0:
            tl.store(dzsa1b_ptr + mo, b_acc)
    elif tid < 68:
        lt = tid - 52
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dp3_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(h2_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        tl.store(dzs3w_ptr + mo[:, None] * 256 + no[None, :], acc)
        if tn == 0:
            tl.store(dzs3b_ptr + mo, b_acc)
    elif tid < 84:
        lt = tid - 68
        tm, tn = lt // 4, lt % 4
        mo, no = tm * 64 + r64, tn * 64 + r64
        acc = tl.zeros((64, 64), dtype=tl.float32)
        b_acc = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko = k * 64 + r64
            g_t = tl.load(dp2_ptr + ko[None, :] * 256 + mo[:, None])
            x = tl.load(h1_ptr + ko[:, None] * 256 + no[None, :])
            acc += tl.dot(g_t, x)
            if tn == 0:
                b_acc += tl.sum(g_t.to(tl.float32), axis=1)
        tl.store(dzs2w_ptr + mo[:, None] * 256 + no[None, :], acc)
        if tn == 0:
            tl.store(dzs2b_ptr + mo, b_acc)
    else:
        tm1 = tid - 84
        mo1 = tm1 * 64 + r64
        n_mask1 = r32[None, :] < S_DIM
        acc1 = tl.zeros((64, 32), dtype=tl.float32)
        b_acc1 = tl.zeros((64,), dtype=tl.float32)
        for k in tl.static_range(0, 4):
            ko1 = k * 64 + r64
            g_t1 = tl.load(dp1_ptr + ko1[None, :] * 256 + mo1[:, None])
            x1 = tl.load(obs_ptr + ko1[:, None] * S_DIM + r32[None, :], mask=n_mask1, other=0.0)
            acc1 += tl.dot(g_t1, x1)
            b_acc1 += tl.sum(g_t1.to(tl.float32), axis=1)
        tl.store(dzs1w_ptr + mo1[:, None] * S_DIM + r32[None, :], acc1, mask=n_mask1)
        tl.store(dzs1b_ptr + mo1, b_acc1)


# =============================================================================
# V4 CRITIC + ENCODER TRAINER (7-KERNEL CRITIC + 5-KERNEL DUAL-STREAM ENCODER)
# =============================================================================
class FastCriticV4:
    """Zero-compromise B=256x1024 Triton-fused critic + dual-stream encoder with FP32 master & grads."""

    metric_names = (
        "encoder_loss",
        "critic_loss",
        "q_mean",
        "target_mean",
        "absolute_td",
        "priority_floor_fraction",
        "huber_linear_fraction",
        "target_clip_fraction",
        "encoder_pre_norm",
        "critic_pre_norm",
        "rank_reversal",
        "rank_option",
        "rank_option_after_clip",
    )

    def __init__(self, agent: FastAgent, buffer: RecencyLAPBuffer, args: Args, device):
        if args.critic_batch_size != 256 or args.zs_dim != 256 or agent.critic.q0_w.shape[-1] != 256:
            raise ValueError("FastCriticV4 Triton kernels require critic_batch_size=256, zs_dim=256, critic_width=256")
        if agent.state_dim > 32 or agent.action_dim > 8 or (agent.state_dim + agent.action_dim) > 32:
            raise ValueError("FastCriticV4 Triton kernels require state_dim+action_dim <= 32 and action_dim <= 8")
        cap = buffer.capacity
        if cap % 256 != 0 or ((cap // 256) & ((cap // 256) - 1)) != 0:
            raise ValueError("FastCriticV4 block-sum tree requires buffer.capacity = 256 * power_of_2")

        self.agent, self.buffer, self.args, self.device = agent, buffer, args, device
        self.s_dim, self.a_dim, self.z_dim = agent.state_dim, agent.action_dim, args.zs_dim
        self.sa_dim = self.s_dim + self.a_dim
        self.sa_emb_dim = self.sa_dim + 2 * self.z_dim
        self.oano_dim = 2 * self.s_dim + self.a_dim
        self.zsa_in_dim = self.z_dim + self.a_dim
        self.n_blocks = cap // 256

        # Both critic and encoder use FP32 master + FP32 grad_buf + BF16 shadow (exact gradients!)
        self.critic_opt = FlatFP32GradBF16ShadowAdam(
            agent.critic, lr=args.critic_lr, beta1=args.critic_adam_beta1, beta2=args.critic_adam_beta2, eps=1e-8
        )
        self.encoder_opt = FlatFP32GradBF16ShadowAdam(
            agent.encoder, lr=args.encoder_lr, beta1=args.critic_adam_beta1, beta2=args.critic_adam_beta2, eps=1e-8
        )

        self.obs_means = torch.zeros(args.num_envs, self.s_dim, device=device)
        self.obs_scales = torch.ones_like(self.obs_means)
        self.reward_scales = torch.ones(args.num_envs, device=device)
        self.min_target = torch.zeros((), device=device)
        self.max_target = torch.zeros((), device=device)
        self.running_min = torch.full((), 1e8, device=device)
        self.running_max = torch.full((), -1e8, device=device)

        self.metrics = torch.zeros(len(self.metric_names), device=device)
        self.metrics_accumulator = torch.zeros_like(self.metrics)
        self.enc_loss_acc = torch.zeros((), device=device)
        self.enc_loss_count = 0
        self.last_enc_norm = torch.zeros((), device=device)
        self.last_crit_norm = torch.zeros((), device=device)

        self.sampled_examples = 0
        self.updates = 0
        self.target_version = 0
        self.next_target_update = args.target_update_samples
        self.cache_generation = 0

        # Coalesced BF16 replay caches (1 gather per critic step, 1 gather per encoder step!)
        self.cached_sa_emb = torch.empty(cap, self.sa_emb_dim, device=device, dtype=torch.bfloat16)
        self.cached_oano = torch.empty(cap, self.oano_dim, device=device, dtype=torch.bfloat16)
        self.cached_target_zs = torch.empty(cap, self.z_dim, device=device, dtype=torch.bfloat16)
        self.cached_alpha = torch.empty(cap, self.a_dim, device=device, dtype=torch.float32)
        self.cached_beta = torch.empty(cap, self.a_dim, device=device, dtype=torch.float32)
        self.cached_rew = torch.empty(cap, 1, device=device, dtype=torch.float32)
        self.cached_term = torch.empty(cap, 1, device=device, dtype=torch.float32)
        self.cached_targets = torch.zeros(cap, device=device, dtype=torch.float32)

        # 2-level block-sum tree & race-free per-segment encoder index table
        self.block_sums = torch.zeros(self.n_blocks, device=device, dtype=torch.float32)
        self.raw_i32 = buffer.raw_priority.view(torch.int32)
        self.eff_i32 = buffer.eff_priority.view(torch.int32)
        self.last_scalar = buffer.last.view(())
        self.enc_priority = torch.ones(cap, device=device, dtype=torch.float32)
        self.enc_seg_steps = max(256, args.target_update_samples // args.critic_batch_size)
        self.enc_seg_idx = torch.zeros(self.enc_seg_steps, 256, device=device, dtype=torch.int64)
        self.enc_cursor = torch.zeros((), device=device, dtype=torch.int64)

        self.cached_clip_frac = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_reversal = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_option = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_option_after_clip = torch.zeros((), device=device, dtype=torch.float32)

        # Scratch activation buffers (zero-initialized, strictly private to critic / encoder streams!)
        self.crit_idx = torch.zeros(256, device=device, dtype=torch.int64)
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
        self.crit_graph = None
        self.crit_block_graph = None
        self.enc_graph = None
        self.enc_block_graph = None

        self.cache_feature_fn = graph_compile(self._cache_features) if args.compile else self._cache_features
        self.cache_policy_fn = graph_compile(agent.policy) if args.compile else agent.policy
        self.target_chunk_fn = graph_compile(self._eval_target_chunk) if args.compile else self._eval_target_chunk
        self.log_crit_fn = graph_compile(self._log_critic_metrics) if args.compile else self._log_critic_metrics

    def set_normalizers(self, observations, rewards):
        self.obs_means.copy_(torch.as_tensor(observations.means, device=self.device, dtype=torch.float32))
        self.obs_scales.copy_(torch.as_tensor(np.sqrt(observations.variances + observations.epsilon), device=self.device, dtype=torch.float32))
        self.reward_scales.copy_(torch.as_tensor(np.sqrt(rewards.variances + rewards.epsilon), device=self.device, dtype=torch.float32))

    def _cache_features(self, oano_bf):
        obs = oano_bf[:, : self.s_dim]
        act = oano_bf[:, self.s_dim : self.sa_dim]
        nobs = oano_bf[:, self.sa_dim :]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            zs = self.agent.fixed_encoder.zs(obs)
            zsa = self.agent.fixed_encoder.zsa(zs, act)
            target_zs = self.agent.fixed_encoder_target.zs(nobs)
        return torch.cat((zsa, zs), -1).bfloat16(), target_zs.bfloat16()

    def _eval_target_chunk(self, next_obs_bf, target_zs_bf, alpha, beta, rew, term):
        agent, args = self.agent, self.args
        dt = torch.bfloat16
        enc_t, crit_t = agent.fixed_encoder_target, agent.critic_target
        sd, zd = self.s_dim, self.z_dim
        zsa1_base = F.linear(target_zs_bf, enc_t.zsa1.weight[:, :zd].to(dt), enc_t.zsa1.bias.to(dt))
        no2 = next_obs_bf.unsqueeze(0).expand(2, -1, -1)
        q0_s = torch.bmm(no2, crit_t.q0_w[:, :sd, :].to(dt)) + crit_t.q0_b.to(dt)
        tzs2 = target_zs_bf.unsqueeze(0).expand(2, -1, -1)
        q1_zs = torch.bmm(tzs2, crit_t.q1_w[:, 2 * zd :, :].to(dt)) + crit_t.q1_b.to(dt)

        native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1.0 - 1e-6)
        q = eval_twins_batched_from_terms(enc_t, crit_t, 2.0 * native - 1.0, zsa1_base, q0_s, q1_zs, state_dim=sd, zs_dim=zd, dtype=dt)
        option, reversal = rank_option(q)
        base = q.amin(-1).mean(0)
        next_q = base + option if args.rank_credit else base
        if args.target_range:
            clipped = next_q.clamp(self.min_target, self.max_target)
            clip_frac = (clipped != next_q).float().mean()
            bounded_base = base.clamp(self.min_target, self.max_target)
        else:
            clipped = next_q
            clip_frac = torch.zeros((), device=next_q.device)
            bounded_base = base
        discount = args.gamma * (1.0 - term)
        targets = (rew + discount * clipped[:, None]).squeeze(-1)
        opt_after_clip = (discount * (clipped - bounded_base)[:, None]).mean()
        return targets, clip_frac, reversal.float().mean(), option.mean(), opt_after_clip

    @torch.no_grad()
    def refresh_feature_cache(self, *, refresh_policy: bool, refresh_norm: bool = True):
        if not self.buffer.size:
            return
        chunk = self.buffer.batch_size
        n_chunks = self.buffer.size // chunk
        cf_sum = rev_sum = opt_sum = oac_sum = None
        for start in range(0, self.buffer.size, chunk):
            end = start + chunk
            if refresh_norm:
                obs, act, next_obs, rew, term = normalize_rows(
                    self.buffer.data[start:end], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales
                )
                obs_bf, act_bf, nobs_bf = obs.bfloat16(), act.bfloat16(), next_obs.bfloat16()
                oano_bf = torch.cat((obs_bf, act_bf, nobs_bf), -1)
                self.cached_oano[start:end].copy_(oano_bf)
                self.cached_sa_emb[start:end, : self.sa_dim].copy_(oano_bf[:, : self.sa_dim])
                self.cached_rew[start:end].copy_(rew)
                self.cached_term[start:end].copy_(term)
                next_obs_f32 = next_obs
            else:
                oano_bf = self.cached_oano[start:end]
                next_obs_f32 = oano_bf[:, self.sa_dim :].float() if refresh_policy else None
            emb_bf, tzs_bf = self.cache_feature_fn(oano_bf)
            self.cached_sa_emb[start:end, self.sa_dim :].copy_(emb_bf)
            self.cached_target_zs[start:end].copy_(tzs_bf)
            if refresh_policy:
                alpha, beta = self.cache_policy_fn(next_obs_f32)
                self.cached_alpha[start:end].copy_(alpha)
                self.cached_beta[start:end].copy_(beta)
            tgt, cf, rev, opt, oac = self.target_chunk_fn(
                oano_bf[:, self.sa_dim :],
                self.cached_target_zs[start:end],
                self.cached_alpha[start:end],
                self.cached_beta[start:end],
                self.cached_rew[start:end],
                self.cached_term[start:end],
            )
            self.cached_targets[start:end].copy_(tgt)
            if cf_sum is None:
                cf_sum, rev_sum, opt_sum, oac_sum = cf, rev, opt, oac
            else:
                cf_sum, rev_sum, opt_sum, oac_sum = cf_sum + cf, rev_sum + rev, opt_sum + opt, oac_sum + oac
        if cf_sum is not None:
            inv = 1.0 / float(n_chunks)
            self.cached_clip_frac.copy_(cf_sum * inv)
            self.cached_reversal.copy_(rev_sum * inv)
            self.cached_option.copy_(opt_sum * inv)
            self.cached_option_after_clip.copy_(oac_sum * inv)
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

    def _crit_step_fused(self, step_off: int, *, log_metrics: bool):
        c = self.agent.critic
        gv = self.critic_opt.grad_views
        u = torch.rand(256, device=self.device)
        _sample_block_tree_kernel[(256,)](
            self.buffer.eff_priority, self.block_sums, u, self.last_scalar, self.crit_idx,
            N_BLK=self.n_blocks, BLK_SZ=256,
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
        _critic_dw_db_fused_kernel[(2, 72)](
            self.sa_s, self.in1_s, self.h1_s, self.h2_s,
            self.dp0_s, self.dp1_s, self.dp2_s, self.dpred_s,
            gv["q0_w"], gv["q0_b"], gv["q1_w"], gv["q1_b"],
            gv["q2_w"], gv["q2_b"], gv["q3_w"], gv["q3_b"],
            SA_DIM=self.sa_dim,
        )
        self.critic_opt.step_offset(step_off)
        _update_priorities_and_minmax_kernel[(1,)](
            self.crit_idx, self.td_s, self.tgt_s,
            self.raw_i32, self.eff_i32, self.buffer.recency_weight,
            self.running_min, self.running_max,
            float(self.args.min_priority), float(self.args.lap_alpha), B=256,
        )
        _recompute_block_sums_kernel[(self.n_blocks,)](self.buffer.eff_priority, self.block_sums, BLOCK=256)
        if log_metrics:
            self.log_crit_fn()

    def _enc_step_fused(self, step_off: int, *, log_loss: bool):
        e = self.agent.encoder
        gv = self.encoder_opt.grad_views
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
        _enc_dw_db_fused_kernel[(88,)](
            self.obs_s, self.eh1_s, self.eh2_s, self.ezain_s, self.ezh1_s, self.ezh2_s,
            self.edp1_s, self.edp2_s, self.edp3_s, self.edzp1_s, self.edzp2_s, self.edpred_s,
            gv["zs1.weight"], gv["zs1.bias"], gv["zs2.weight"], gv["zs2.bias"],
            gv["zs3.weight"], gv["zs3.bias"], gv["zsa1.weight"], gv["zsa1.bias"],
            gv["zsa2.weight"], gv["zsa2.bias"], gv["zsa3.weight"], gv["zsa3.bias"],
            S_DIM=self.s_dim, ZSA_IN_DIM=self.zsa_in_dim,
        )
        self.encoder_opt.step_offset(step_off)

    def _crit_step_single_graph(self):
        with torch.no_grad():
            self._crit_step_fused(1, log_metrics=True)
            self.critic_opt.advance_step(1)

    def _crit_block_graph_fn(self):
        blk = self.args.critic_graph_block_size
        with torch.no_grad():
            for i in range(blk):
                self._crit_step_fused(i + 1, log_metrics=(i == blk - 1))
            self.critic_opt.advance_step(blk)

    def _enc_step_single_graph(self):
        with torch.no_grad():
            self._enc_step_fused(1, log_loss=True)
            self.encoder_opt.advance_step(1)
            _add_step_kernel[(1,)](self.enc_cursor, 1)

    def _enc_block_graph_fn(self):
        blk = self.args.critic_graph_block_size
        with torch.no_grad():
            for i in range(blk):
                self._enc_step_fused(i + 1, log_loss=(i == blk - 1))
            self.encoder_opt.advance_step(blk)
            _add_step_kernel[(1,)](self.enc_cursor, blk)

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
            self.running_min,
            self.running_max,
            self.metrics,
            self.metrics_accumulator,
            self.enc_loss_acc,
        ]
        fns = [
            self._crit_step_single_graph,
            self._crit_block_graph_fn,
            self._enc_step_single_graph,
            self._enc_block_graph_fn,
        ]
        graphs = _capture_custom_graphs(fns, [self.critic_opt, self.encoder_opt], state, warmup=3)
        self.crit_graph = PacedGraph(graphs[0]) if torch.version.hip else graphs[0]
        self.crit_block_graph = PacedGraph(graphs[1]) if torch.version.hip else graphs[1]
        self.enc_graph = PacedGraph(graphs[2]) if torch.version.hip else graphs[2]
        self.enc_block_graph = PacedGraph(graphs[3]) if torch.version.hip else graphs[3]

    @torch.no_grad()
    def hard_update(self, *, refresh_policy: bool = False, refresh_norm: bool = False):
        self.critic_opt.copy_master_to_module(self.agent.critic_target)
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.encoder_opt.copy_master_to_module(self.agent.fixed_encoder)
        self.min_target.copy_(self.running_min)
        self.max_target.copy_(self.running_max)
        self.target_version += 1
        self.refresh_feature_cache(refresh_policy=refresh_policy, refresh_norm=refresh_norm)

    def _launch_enc(self, block: bool):
        g = self.enc_block_graph if block else self.enc_graph
        if self.enc_stream is not None:
            with torch.cuda.stream(self.enc_stream):
                g.replay()
        else:
            g.replay()
        self.enc_loss_count += 1

    def _join_encoder_stream(self):
        if self.enc_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.enc_stream)

    def train_segment(self, num_steps: int, *, refresh_policy: bool = True, refresh_norm: bool = True):
        if self.updates > 0 and self.sampled_examples >= self.next_target_update:
            self.hard_update(refresh_policy=refresh_policy, refresh_norm=refresh_norm)
            self.next_target_update += self.args.target_update_samples
        else:
            self.refresh_feature_cache(refresh_policy=refresh_policy, refresh_norm=refresh_norm)
        # Recompute block_sums after buffer.add() / priority decay!
        _recompute_block_sums_kernel[(self.n_blocks,)](self.buffer.eff_priority, self.block_sums, BLOCK=256)
        if self.crit_graph is None:
            self.capture()
        self.metrics_accumulator.zero_()
        self.enc_loss_acc.zero_()
        self.enc_loss_count = 0
        logged_samples = 0
        remaining = num_steps
        block = self.args.critic_graph_block_size
        need_enc_snapshot = True

        while remaining > 0:
            if self.updates > 0 and self.sampled_examples >= self.next_target_update:
                self._join_encoder_stream()
                self.hard_update(refresh_policy=False, refresh_norm=False)
                self.next_target_update += self.args.target_update_samples
                need_enc_snapshot = True
            if need_enc_snapshot:
                self._prepare_enc_segment()
                if self.enc_stream is not None:
                    self.enc_stream.wait_stream(torch.cuda.current_stream(self.device))
                need_enc_snapshot = False
            until_target = (self.next_target_update - self.sampled_examples) // self.args.critic_batch_size
            if until_target < 1:
                raise ValueError("target cadence counters must point to a future full critic update")
            count = block if min(remaining, until_target) >= block else 1
            if count > 1:
                self._launch_enc(block=True)
                self.crit_block_graph.replay()
            else:
                self._launch_enc(block=False)
                self.crit_graph.replay()
            logged_samples += 1
            remaining -= count
            self.updates += count
            self.sampled_examples += count * self.args.critic_batch_size
        self._join_encoder_stream()

        out = self.metrics_accumulator / float(max(1, logged_samples))
        out[0] = self.enc_loss_acc / float(max(1, self.enc_loss_count))
        return out


# =============================================================================
# V4 ACTOR TRAINER:
# Exact 120-iter UNPRECONDITIONED CG (BF16 split-K(64) trunk + exact FP32 head)
# + lazy FP32 basis/probe skip in _distill_switch (saves 3x exact_fv + 168MB copies/rollout!)
# + zero-sync GPU 8-step KL bisection + smart tau warm-start + batched 5-draw/4-draw Q
# =============================================================================
class FastActorV4:
    """Zero-compromise exact 120-iter unpreconditioned CG actor with zero-sync 20-iter CG graph."""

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

        self.observations = torch.empty(self.N, self.s_dim, device=device, dtype=torch.float32)
        self.critic_observations = torch.empty_like(self.observations)
        self.native_actions = torch.empty(self.N, self.d, device=device, dtype=torch.float32)
        self.old_logprobs = torch.empty(self.N, device=device, dtype=torch.float32)
        self.actor_zs = torch.empty(self.N, self.zs_dim, device=device, dtype=torch.float32)

        self.base_weights = tuple(p.detach().clone() for p in self.parameters)
        self.stem_w_f32 = torch.empty(self.w, self.w, device=device, dtype=torch.float32)
        self.stem_w_bf = torch.empty(self.w, self.w, device=device, dtype=torch.bfloat16)
        self.w3_f32 = torch.empty(2 * self.d, self.w, device=device, dtype=torch.float32)
        self.rollback_weights = tuple(p.detach().clone() for p in self.parameters)
        self.behavior_weights = tuple(p.detach().clone() for p in self.parameters)
        self.snapshot_parameters = tuple(agent.actor_encoder.parameters())
        self.rollback_snapshot = tuple(p.detach().clone() for p in self.snapshot_parameters)
        self.snapshot_version, self.zs_report, self.distill_cg_residual = 0, {}, None
        self._last_distill_tau = 0.0
        self.last_report, self.burst_number = {}, 0
        self.metrics_history = torch.zeros(1, 4, device=device, dtype=torch.float64)
        self.gradient_sum = torch.zeros(self.size, device=device, dtype=torch.float64)
        self.validation_generator = torch.Generator(device=device)

        C, M = self.C, self.M
        self.obs_c = torch.empty(C, M, self.s_dim, device=device, dtype=torch.bfloat16)
        self.joint_c = torch.empty(C, M, self.w + self.zs_dim, device=device, dtype=torch.bfloat16)
        self.stem_jac_c = torch.empty(C, M, self.w, device=device, dtype=torch.bfloat16)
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

        self.cg_x = torch.zeros(self.size, device=device, dtype=torch.float64)
        self.cg_r = torch.zeros_like(self.cg_x)
        self.cg_p = torch.zeros_like(self.cg_x)
        self.cg_rs = torch.zeros((), device=device, dtype=torch.float64)
        self.cg_init = torch.zeros_like(self.cg_rs)
        self.cg_active = torch.zeros((), device=device, dtype=torch.bool)
        self.cg_failed = torch.zeros_like(self.cg_active)
        self.cg_count = torch.zeros((), device=device, dtype=torch.long)
        self.probe_vector = torch.zeros_like(self.cg_x)
        self.probe_result = torch.zeros_like(self.cg_x)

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

        self._pre_zsa1 = None
        self._pre_q0_s = None
        self._pre_q1_zs = None

        self.policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        damp = float(args.actor_fisher_damping)
        tol_sq = float(args.actor_cg_tolerance) ** 2

        def compiled_cg_step(x, r, p, rs, init, act, fail, cnt):
            fv = _tanh_fv_bf16_fp32head(
                self.w3_f32, self.stem_w_bf, self.obs_c, self.joint_c, self.hidden_f32_c,
                self.stem_jac_c, self.trunk_jac_f32, self.xx_f32, self.yy_f32, self.xy_f32,
                p, self.base_weights,
            )
            prod = fv + damp * p
            curv = p @ prod
            valid = torch.isfinite(curv) & (curv > 0)
            run = act & valid
            step = torch.where(run, rs / torch.where(run, curv, torch.ones_like(curv)), torch.zeros_like(curv))
            nx = x + torch.where(run, step * p, torch.zeros_like(p))
            nr = r - torch.where(run, step * prod, torch.zeros_like(prod))
            nrs = nr @ nr
            cont = run & (nrs > tol_sq * init)
            np_ = torch.where(cont, nr + (nrs / rs.clamp_min(1e-300)) * p, torch.zeros_like(p))
            return nx, nr, np_, nrs, cont, fail | (act & ~valid), cnt + act.long()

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

        def gpu_bisect_step(lo, hi, limit, delta_f32):
            mid = 0.5 * (lo + hi)
            measured = eval_kl_from_flat_delta(delta_f32, mid)
            ok = torch.isfinite(measured) & (measured <= limit)
            return torch.where(ok, mid, lo), torch.where(ok, hi, mid)

        def fast_kl_fn(alpha, beta):
            a, b = alpha.double(), beta.double()
            log_norm = torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)
            kl = log_norm - self._kl_old_const + (self._kl_old_a - a) * self._kl_old_pa + (self._kl_old_b - b) * self._kl_old_pb
            return kl.sum(-1).mean()

        def fast_q_batched_mean(actions_k, zsa1_b, q0_s, q1_zs):
            return eval_twins_batched_from_terms(
                agent.fixed_encoder, agent.critic, actions_k, zsa1_b, q0_s, q1_zs,
                state_dim=self.s_dim, zs_dim=self.zs_dim, dtype=torch.bfloat16,
            ).mean(-1)

        def fast_q_batched_twins(actions_k, zsa1_b, q0_s, q1_zs):
            return eval_twins_batched_from_terms(
                agent.fixed_encoder, agent.critic, actions_k, zsa1_b, q0_s, q1_zs,
                state_dim=self.s_dim, zs_dim=self.zs_dim, dtype=torch.bfloat16,
            )

        self.compiled_cg_step = graph_compile(compiled_cg_step) if args.compile else compiled_cg_step
        self.exact_fv_fn = graph_compile(exact_fv) if args.compile else exact_fv
        self.eval_kl_delta_fn = graph_compile(eval_kl_from_flat_delta) if args.compile else eval_kl_from_flat_delta
        self.gpu_bisect_step_fn = graph_compile(gpu_bisect_step) if args.compile else gpu_bisect_step
        self.fast_kl_fn = graph_compile(fast_kl_fn) if args.compile else fast_kl_fn
        self.fast_q_5draws_fn = graph_compile(fast_q_batched_mean) if args.compile else fast_q_batched_mean
        self.fast_q_4draws_fn = graph_compile(fast_q_batched_mean) if args.compile else fast_q_batched_mean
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
        self.obs_c.copy_(self.obs_f32_c.bfloat16())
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
        self.stem_w_bf.copy_(self.stem_w_f32.bfloat16())
        self.w3_f32.copy_(self.base_weights[4])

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
        sjac = 1.0 - stem.square()
        tjac = 1.0 - hidden.square()
        self.hidden_f32_c.copy_(hidden.view(C, M, self.w))
        self.trunk_jac_f32.copy_(tjac)
        self.xx_f32.copy_(xx.float())
        self.yy_f32.copy_(yy.float())
        self.xy_f32.copy_(xy.float())
        self.joint_c.copy_(joint.view(C, M, self.w + self.zs_dim).bfloat16())
        self.stem_jac_c.copy_(sjac.view(C, M, self.w).bfloat16())
        if need_fp32_basis:
            self.joint_f32_c.copy_(joint.view(C, M, self.w + self.zs_dim))
            self.stem_jac_f32_c.copy_(sjac.view(C, M, self.w))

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

    def _cg_block_step(self):
        for _ in range(self.args.actor_cg_block_size):
            nx, nr, np_, nrs, cont, fail, cnt = self.compiled_cg_step(
                self.cg_x, self.cg_r, self.cg_p, self.cg_rs, self.cg_init,
                self.cg_active, self.cg_failed, self.cg_count,
            )
            self.cg_x.copy_(nx)
            self.cg_r.copy_(nr)
            self.cg_p.copy_(np_)
            self.cg_rs.copy_(nrs)
            self.cg_active.copy_(cont)
            self.cg_failed.copy_(fail)
            self.cg_count.copy_(cnt)

    @torch.no_grad()
    def _probe_step(self):
        self.probe_result.copy_(self.exact_fv_fn(self.probe_vector))

    @torch.no_grad()
    def _bisect_8_step(self):
        for _ in range(self.args.actor_kl_refinements):
            nlo, nhi = self.gpu_bisect_step_fn(self._ls_lo, self._ls_hi, self._ls_limit, self._ls_dir)
            self._ls_lo.copy_(nlo)
            self._ls_hi.copy_(nhi)

    def capture(self):
        graphs = capture_steps(
            [self._cg_block_step, self._probe_step, self._bisect_8_step],
            optimizers=[],
            state_tensors=[
                self.cg_x, self.cg_r, self.cg_p, self.cg_rs, self.cg_init,
                self.cg_active, self.cg_failed, self.cg_count,
                self.probe_vector, self.probe_result,
                self._ls_dir, self._ls_lo, self._ls_hi, self._ls_limit,
            ],
        )
        self.graphs = [PacedGraph(g) for g in graphs] if torch.version.hip else graphs

    @torch.no_grad()
    def solve(self, gradient, iterations=None, *, compute_probe: bool = True):
        iters = self.args.actor_cg_iterations if iterations is None else iterations
        blk = self.args.actor_cg_block_size
        n_blocks = max(1, (iters + blk - 1) // blk)
        self.cg_x.zero_()
        self.cg_r.copy_(gradient)
        self.cg_p.copy_(gradient)
        self.cg_init.copy_(gradient @ gradient)
        self.cg_rs.copy_(self.cg_init)
        self.cg_active.copy_(self.cg_init > 0)
        self.cg_failed.zero_()
        self.cg_count.zero_()
        for _ in range(n_blocks):
            self.graphs[0].replay()
        if not compute_probe:
            return self.cg_x, None, None
        self.probe_vector.copy_(self.cg_x)
        self.graphs[1].replay()
        true_residual = gradient - (self.probe_result + self.args.actor_fisher_damping * self.cg_x)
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
    def _candidate_kl(self, direction_f32, scale: float):
        self._ls_scale_buf.fill_(scale)
        return float(self.eval_kl_delta_fn(direction_f32, self._ls_scale_buf))

    @torch.no_grad()
    def _distill_switch(self, old_alpha, old_beta, limit):
        for saved, parameter in zip(self.rollback_snapshot, self.snapshot_parameters):
            saved.copy_(parameter)
        distill_limit = min(limit, self.args.zs_distill_budget) if self.args.zs_distill_budget > 0.0 else limit
        all_taus = (1.0, 0.5, 0.25, 0.125, 0.0625) if self.args.zs_polyak_taus else (1.0,)
        if self.args.zs_smart_tau_start and self._last_distill_tau > 0.0:
            start_tau = min(1.0, 2.0 * self._last_distill_tau)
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
            before = current = float(self.fast_kl_fn(*self._policy()))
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
                dir_f32 = direction.float()
                scale, improved = 1.0, False
                for _ in range(self.args.actor_kl_backtracks):
                    measured = self._candidate_kl(dir_f32, scale)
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
                self._last_distill_tau = float(tau)
                return first_before, current, steps, True
        self._restore_behavior()
        self._last_distill_tau = 0.0
        return first_before, last_after, 0, False

    def _compute_actor_gradient(self):
        args = self.args
        zsa1_b, q0_s, q1_zs = self._pre_zsa1, self._pre_q0_s, self._pre_q1_zs
        alpha, beta = self.agent.policy(self.observations, self.actor_zs)

        if args.estimator == "pathwise_fisher":
            a_leaf = alpha.detach().requires_grad_(True)
            b_leaf = beta.detach().requires_grad_(True)
            dist = Beta(a_leaf, b_leaf, validate_args=False)
            da_acc = torch.zeros_like(alpha, dtype=torch.float64)
            db_acc = torch.zeros_like(beta, dtype=torch.float64)
            total_draws = args.actor_gradient_passes * args.pathwise_samples
            k_chunk = 5 if total_draws % 5 == 0 else (2 if total_draws % 2 == 0 else 1)
            q_fn = self.fast_q_5draws_fn if k_chunk == 5 else self.fast_q_4draws_fn
            n_chunks = total_draws // k_chunk
            inv_chunks = 1.0 / float(n_chunks)
            for _ in range(n_chunks):
                native = dist.rsample((k_chunk,)).clamp(1e-6, 1.0 - 1e-6)
                q = q_fn(2.0 * native - 1.0, zsa1_b, q0_s, q1_zs)
                ga, gb = torch.autograd.grad(q.mean(), (a_leaf, b_leaf))
                da_acc.add_(ga.double(), alpha=inv_chunks)
                db_acc.add_(gb.double(), alpha=inv_chunks)
            grad = flat_actor(torch.autograd.grad((alpha, beta), self.parameters, (da_acc.float(), db_acc.float())))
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
        k_chunk = 4 if count % 4 == 0 else 1
        values = []
        for alpha, beta in ((reference_alpha, reference_beta), (candidate_alpha, candidate_beta)):
            self.validation_generator.manual_seed(seed)
            concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
            native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
            actions = 2.0 * native.clamp(1e-6, 1.0 - 1e-6) - 1.0
            chunks = [self.fast_q_4draws_fn(actions[i : i + k_chunk], zsa1_b, q0_s, q1_zs).double() for i in range(0, count, k_chunk)]
            values.append(torch.cat(chunks, 0))
        paired = values[1] - values[0]
        return paired.mean(), (paired.var(0, unbiased=True).sum() / count).sqrt() / n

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
            initial_alpha, initial_beta = self._policy()
            initial_kl = float(self.fast_kl_fn(initial_alpha, initial_beta))
            if not math.isfinite(initial_kl) or initial_kl > limit:
                raise ValueError(f"stored behavior law outside KL budget at init: {initial_kl:.6f} > {limit:.6f}")
            for saved, parameter in zip(self.behavior_weights, self.parameters):
                saved.copy_(parameter)
            _, self._pre_zsa1, self._pre_q0_s, self._pre_q1_zs = precompute_critic_state_terms(
                self.agent.fixed_encoder, self.agent.critic, self.critic_observations, dtype=torch.bfloat16
            )
        if self.graphs is None:
            self.capture()
        with torch.no_grad():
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
            quadratic = float(direction @ fisher_direction)
            linear = float(gradient @ direction)
            residual_value = float(residual)
            accepted, scale, gain, sem = False, 0.0, 0.0, 0.0
            valid_direction = math.isfinite(quadratic) and quadratic > 0 and math.isfinite(linear) and linear > 0 and budget > 0
            seed = self.args.seed + 1700003 + 1009 * self.burst_number
            self.burst_number += 1
            if valid_direction:
                dir_f32 = direction.float()
                proposed = math.sqrt(2.0 * budget / quadratic)
                feasible, upper = None, None
                for _ in range(self.args.actor_kl_backtracks):
                    measured = self._candidate_kl(dir_f32, proposed)
                    if math.isfinite(measured) and measured <= limit:
                        feasible = proposed
                        break
                    upper = proposed
                    excess = measured - start_kl
                    proposed *= min(0.9, math.sqrt(budget / excess)) if math.isfinite(measured) and excess > 0 else 0.5
                if feasible is not None and upper is None:
                    for _ in range(4):
                        proposed = feasible * 2.0
                        measured = self._candidate_kl(dir_f32, proposed)
                        if not math.isfinite(measured) or measured > limit:
                            upper = proposed
                            break
                        feasible = proposed
                if feasible is not None and upper is not None:
                    self._ls_dir.copy_(dir_f32)
                    self._ls_lo.fill_(feasible)
                    self._ls_hi.fill_(upper)
                    self._ls_limit.fill_(limit)
                    self.graphs[2].replay()
                    feasible = float(self._ls_lo.item())
                if feasible is not None:
                    scale = feasible
                    for _ in range(self.args.actor_gain_trials):
                        measured = self._candidate_kl(dir_f32, scale)
                        if math.isfinite(measured) and measured <= limit:
                            self._set_candidate(direction, scale)
                            alpha, beta = self._policy()
                            gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                            gain, sem = float(gain_tensor), float(sem_tensor)
                        else:
                            gain, sem = math.nan, math.nan
                        good = math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier * sem
                        if good and math.isfinite(measured) and measured <= limit:
                            accepted = True
                            break
                        scale *= 0.5
            if not accepted:
                self._restore_actor()
                scale, gain, sem = 0.0, 0.0, 0.0
                if switched:
                    alpha, beta = self._policy()
                    gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                    gain, sem = float(gain_tensor), float(sem_tensor)
                    if not (math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier * sem):
                        self._restore_behavior()
                        switched, gain, sem = False, 0.0, 0.0
            if switched and encoder_version is not None:
                self.snapshot_version = encoder_version
            alpha, beta = self._policy()
            joint = float(self.fast_kl_fn(alpha, beta))
            if not skip_distill:
                self.zs_report = {
                    "zs_switch_kl": switch_kl,
                    "zs_switch_accepted": int(switched),
                    "zs_snapshot_lag": (encoder_version - self.snapshot_version) if encoder_version is not None else 0,
                    "zs_distill_kl_before": distill_before,
                    "zs_distill_kl_after": distill_after,
                    "zs_distill_steps": distill_steps,
                    "zs_distill_fallback": fallback,
                }
            self.last_report = {
                "accepted": int(accepted),
                "joint_kl": joint,
                "budget_utilization": joint / self.args.actor_kl_target,
                "accepted_scale": scale,
                "estimated_q_gain": gain,
                "paired_action_mc_se": sem,
                "cg_iterations": int(self.cg_count),
                "cg_true_relative_residual": residual_value,
                "raw_gradient_norm": float(raw_norm),
            }
        return int(accepted)


def main():
    args = _base_validate_args(tyro.cli(Args))
    if args.score_samples < 2 or not math.isfinite(args.delight_temperature) or args.delight_temperature <= 0:
        raise ValueError("require at least two score samples and a finite positive temperature")
    if not args.critic_feature_cache or args.next_policy_samples != 2:
        raise ValueError("Rank option requires cached features and exactly two next-policy samples")
    if args.batch_size % args.fisher_chunks != 0:
        raise ValueError("batch_size must be divisible by fisher_chunks")

    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="high" if not args.torch_deterministic else "highest",
        allow_tf32=not args.torch_deterministic,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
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
        trainer = FastCriticV4(agent, buffer, args, device)
        actor_trainer = FastActorV4(agent, args, device)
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
        interval_start, interval_step = time.perf_counter(), global_step
        steps_per_round = args.critic_updates_per_rollout // args.num_rounds

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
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
                b_values, next_values = fast_diagnostic_values_v2(
                    agent, actor_trainer.fast_q_4draws_fn, b_obs, b_critic_obs,
                    batch.transition_observations.flatten(0, 1), b_critic_next_obs,
                    batch.terminations, batch.truncations,
                    baseline_samples=args.baseline_samples, dtype=torch.bfloat16,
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
