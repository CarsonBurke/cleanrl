# qsd_fast_ens_qwall_v2: Fast Triton fp32-accumulated Q(w_all, activations_all) on qsd_fast_ens_v7.
#
# Fixes two bugs identified during qwall_v1 screening:
#   1. Precision & speed: v1's PyTorch bmm critic truncated matmul accumulators AND weight grads
#      to 7-bit bf16 (~4x slower, ~2x higher td_rms than v7). v2 uses generalized Triton kernels
#      for q0 (looping Q0_TILES = ceil(Q0_DIM/64)) and reuses v7's exact fp32-accumulated Triton
#      bwd_dx, fused encoder, LAP sampling, and priority-update kernels — matching v7's exact
#      numerics and fused speed (~3.6k SPS solo).
#   2. Control confound: v1 ran sa_ctrl and act_only with --w-source hist, mixing TD targets from
#      4 different policies into critics that couldn't see w_hist. v2 supports clean matched
#      --w-source current on sa_ctrl, act_only, and w_act_cur alongside --w-source hist on w_act_hist.
#
# No slow/fast weight split: WeightReader projects 100% of acting-model parameters (actor +
# actor_encoder) with per-module Rademacher signed projections + smooth soft_rms.
# Modes (--critic-input): w_act | act_only | w_only | sa.
#
# TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
import copy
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

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import (
    _add_step_kernel,
    _base_validate_args,
    _critic_bwd_dx_fused_kernel,
    _enc_bwd_dx_fused_kernel,
    _enc_zs_fwd_fused_kernel,
    _enc_zsa_fwd_fused_kernel,
    _recompute_block_sums_kernel,
    _sample_block_tree_kernel,
)
from cleanrl.ppo_continuous_action_q_sale_delight_v1 import rank_option
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    TrackingObsNorm,
    beta_shapes,
    canonical_observation_pairs,
    exact_beta_kl_dimensions,
    lap_huber,
    make_gae_fn,
    make_training_env,
    normalize_rows,
    normalized_gae_inputs,
    raw_transition_observations,
)
from cleanrl.ppo_continuous_action_q_sale_stream_v1 import PacedGraph
from cleanrl.ppo_continuous_action_qsd_fast_ens_qwall_v1 import (
    Args as V1Args,
    PackedQWallCritic,
    QWallActorTrainer,
    QWallAgent,
    WeightReader,
    actor_forward_with_acts,
    eval_qwall_heads_from_terms,
    eval_sa_heads_from_terms,
    fast_diagnostic_values_qwall,
    pack_q0_in,
    precompute_qwall_state_terms,
)
from cleanrl.ppo_continuous_action_qsd_fast_ens_v7 import (
    FlatMasterShadowState,
    HindsightTrust,
    _adam_inline,
    _enc_dw_adam_fused_kernel,
    _ens_update_priorities_kernel,
    physical_mean_action,
    sample_centered_gaussian_z,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.fast_fused_rollout import FusedCheetahRollout
from cleanrl.shared.fast_fused_rollout_indexed_v2 import FusedCheetahRolloutIndexed
from cleanrl.shared.fast_zs_host_actor import FastZsHostActor
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(V1Args):
    exp_name: str = Path(__file__).stem
    critic_graph_block_size: int = 32
    critic_input: Literal["w_act", "act_only", "w_only", "sa"] = "w_act"
    w_source: Literal["hist", "current"] = "current"


# =============================================================================
# GENERALIZED-Q0 TRITON KERNELS (fp32 accumulation, matching fast_ens_v7 exactly)
# =============================================================================
@triton.jit
def _qwall_critic_fwd_fused_kernel(
    q0_in_ptr,
    emb_ptr,
    idx_ptr,
    tgt_ptr,
    prior_ptr,
    td_ms_ptr,
    q0w_ptr,
    q0b_ptr,
    q1w_ptr,
    q1b_ptr,
    q2w_ptr,
    q2b_ptr,
    q3w_ptr,
    q3b_ptr,
    q0_s_ptr,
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
    prior_coef,
    Q0_DIM: tl.constexpr,
    Q0_TILES: tl.constexpr,
    BLOCK_B: tl.constexpr,
    NH: tl.constexpr,
    HAS_PRIOR: tl.constexpr,
):
    twin = tl.program_id(0)
    blk = tl.program_id(1)
    rb = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    idx = tl.load(idx_ptr + rb)
    r256 = tl.arange(0, 256)
    r64 = tl.arange(0, 64)

    q0b = tl.load(q0b_ptr + twin * 256 + r256).to(tl.float32)
    p0 = q0b[None, :] + tl.zeros((BLOCK_B, 256), dtype=tl.float32)
    q0w_twin = q0w_ptr + twin * (Q0_DIM * 256)
    for k in tl.static_range(0, Q0_TILES):
        ko = k * 64 + r64
        km = ko < Q0_DIM
        xk = tl.load(q0_in_ptr + idx[:, None] * Q0_DIM + ko[None, :], mask=km[None, :], other=0.0)
        if twin == 0:
            tl.store(q0_s_ptr + rb[:, None] * Q0_DIM + ko[None, :], xk, mask=km[None, :])
        wk = tl.load(q0w_twin + ko[:, None] * 256 + r256[None, :], mask=km[:, None], other=0.0)
        p0 += tl.dot(xk, wk)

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
        ek = tl.load(emb_ptr + idx[:, None] * 512 + (ko + r64[None, :]))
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
    if HAS_PRIOR:
        pred += (prior_coef * tl.sqrt(tl.load(td_ms_ptr))) * tl.load(prior_ptr + idx * NH + twin)
    tgt = tl.load(tgt_ptr + idx)
    if twin == 0:
        tl.store(tgt_out_ptr + rb, tgt)
    diff = pred - tgt
    abs_td = tl.abs(diff)
    dpred = (tl.minimum(tl.maximum(diff, -min_prio), min_prio) * inv_b).to(tl.bfloat16)
    tl.store(dpred_out_ptr + twin * 256 + rb, dpred)
    tl.store(td_out_ptr + rb * NH + twin, abs_td)
    tl.store(pred_out_ptr + rb * NH + twin, pred)


@triton.jit
def _qwall_critic_dw_adam_fused_kernel(
    q0_s_ptr,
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
    step_off: tl.constexpr,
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
    Q0_DIM: tl.constexpr,
    Q0_TILES: tl.constexpr,
):
    twin = tl.program_id(0)
    tid = tl.program_id(1)
    r64 = tl.arange(0, 64)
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
        w_offs = OFF_Q1W + twin * (768 * 256) + mo[:, None] * 256 + no[None, :]
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, w_offs, True)
        if tm == 0:
            b_offs = OFF_Q1B + twin * 256 + no
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, b_offs, True)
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
        w_offs = OFF_Q2W + twin * (256 * 256) + mo[:, None] * 256 + no[None, :]
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc, step_f, lr, beta1, beta2, eps, w_offs, True)
        if tm == 0:
            b_offs = OFF_Q2B + twin * 256 + no
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc, step_f, lr, beta1, beta2, eps, b_offs, True)
    elif tid < 68:
        tm3 = tid - 64
        mo3 = tm3 * 64 + r64
        r256 = tl.arange(0, 256)
        h2_t = h2_ptr + twin * (256 * 256)
        dp = tl.load(dpred_ptr + twin * 256 + r256).to(tl.float32)
        h2_slice = tl.load(h2_t + r256[:, None] * 256 + mo3[None, :]).to(tl.float32)
        dq3 = tl.sum(h2_slice * dp[:, None], axis=0)
        w_offs3 = OFF_Q3W + twin * 256 + mo3
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, dq3, step_f, lr, beta1, beta2, eps, w_offs3, True)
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
    else:
        lt0 = tid - 68
        tm0, tn0 = lt0 // 4, lt0 % 4
        mo0, no0 = tm0 * 64 + r64, tn0 * 64 + r64
        m_mask = mo0 < Q0_DIM
        acc0 = tl.zeros((64, 64), dtype=tl.float32)
        b_acc0 = tl.zeros((64,), dtype=tl.float32)
        dp0_t = dp0_ptr + twin * (256 * 256)
        for k in tl.static_range(0, 4):
            ko0 = k * 64 + r64
            a_t0 = tl.load(q0_s_ptr + ko0[None, :] * Q0_DIM + mo0[:, None], mask=m_mask[:, None], other=0.0)
            b0 = tl.load(dp0_t + ko0[:, None] * 256 + no0[None, :])
            acc0 += tl.dot(a_t0, b0)
            if tm0 == 0:
                b_acc0 += tl.sum(b0.to(tl.float32), axis=0)
        w_offs0 = OFF_Q0W + twin * (Q0_DIM * 256) + mo0[:, None] * 256 + no0[None, :]
        _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, acc0, step_f, lr, beta1, beta2, eps, w_offs0, m_mask[:, None])
        if tm0 == 0:
            b_offs0 = OFF_Q0B + twin * 256 + no0
            _adam_inline(master_ptr, shadow_ptr, m_ptr, v_ptr, b_acc0, step_f, lr, beta1, beta2, eps, b_offs0, True)


class QWallTritonCriticTrainer:
    """Fast Triton K-head critic trainer for w_act, act_only, and sa (exact v7 fp32-accum math)."""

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
        "pess_sigma",
        "pess_beta",
        "pess_gate",
        "td_rms",
        "head_pred_std",
        "twin_gap",
    )

    def __init__(self, agent: QWallAgent, buffer: RecencyLAPBuffer, args: Args, device: torch.device):
        if args.critic_batch_size != 256 or args.zs_dim != 256 or agent.q_critic.hdim != 256:
            raise ValueError("requires critic_batch_size=256, zs_dim=256, hidden_dim=256")
        if not agent.q_critic.use_emb:
            raise ValueError("QWallTritonCriticTrainer expects use_emb=True (w_act, act_only, or sa)")
        cap = buffer.capacity
        if cap % 256 != 0 or ((cap // 256) & ((cap // 256) - 1)) != 0:
            raise ValueError("block-sum tree requires buffer.capacity = 256 * power_of_2")
        self.agent, self.buffer, self.args, self.device = agent, buffer, args, device
        self.mode = args.critic_input
        self.heads = K = agent.q_critic.heads
        self.s_dim, self.a_dim, self.z_dim = agent.state_dim, agent.action_dim, args.zs_dim
        self.w_dim = agent.weight_reader.total_dim
        self.q0_dim = agent.q_critic.q0_in_dim
        self.q0_tiles = (self.q0_dim + 63) // 64
        self.sa_dim = self.s_dim + self.a_dim
        self.oano_dim = 2 * self.s_dim + self.a_dim
        self.zsa_in_dim = self.z_dim + self.a_dim
        self.n_blocks = cap // 256
        self.history_span = args.history_span

        self.critic_opt = FlatMasterShadowState(
            agent.q_critic, lr=args.critic_lr, beta1=args.critic_adam_beta1, beta2=args.critic_adam_beta2, eps=1e-8
        )
        self.encoder_opt = FlatMasterShadowState(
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
        self._cached_enc_version = -1
        self.next_target_update = args.target_update_samples
        self.cache_generation = 0

        self.cached_oano = torch.empty(cap, self.oano_dim, device=device, dtype=torch.bfloat16)
        self.cached_q0_in = torch.empty(cap, self.q0_dim, device=device, dtype=torch.bfloat16)
        self.cached_emb = torch.empty(cap, 512, device=device, dtype=torch.bfloat16)
        self.cached_target_zs = torch.empty(cap, self.z_dim, device=device, dtype=torch.bfloat16)
        self.cached_alpha = torch.empty(cap, self.a_dim, device=device, dtype=torch.float32)
        self.cached_beta = torch.empty(cap, self.a_dim, device=device, dtype=torch.float32)
        self.cached_rew = torch.empty(cap, 1, device=device, dtype=torch.float32)
        self.cached_term = torch.empty(cap, 1, device=device, dtype=torch.float32)
        self.cached_targets = torch.zeros(cap, device=device, dtype=torch.float32)
        self.cached_prior = torch.zeros(cap, K, device=device, dtype=torch.float32)

        # Rollout-slot weight snapshots (used only when args.w_source == "hist")
        self._actor_snaps = [tuple(p.detach().clone() for p in agent.actor.parameters()) for _ in range(self.history_span)]
        self._enc_snaps = [tuple(p.detach().clone() for p in agent.actor_encoder.parameters()) for _ in range(self.history_span)]
        self._w_code_snaps = torch.zeros(self.history_span, self.w_dim, device=device, dtype=torch.float32)
        self._slot_valid = [False] * self.history_span
        self._scratch_actor = copy.deepcopy(agent.actor).requires_grad_(False)
        self._scratch_enc = copy.deepcopy(agent.actor_encoder).requires_grad_(False)

        self.pess_beta = torch.zeros((), device=device)
        self.pess_gate = torch.zeros((), device=device)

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
        self.cached_pess_sigma = torch.zeros((), device=device, dtype=torch.float32)
        self.cached_twin_gap = torch.zeros((), device=device, dtype=torch.float32)

        # Private Triton scratch (exact v7 layouts)
        self.crit_idx = torch.zeros(256, device=device, dtype=torch.int64)
        self.q0_s = torch.zeros(256, self.q0_dim, device=device, dtype=torch.bfloat16)
        self.p0_s = torch.zeros(K, 256, 256, device=device, dtype=torch.float32)
        self.d0i_s = torch.zeros(K, 256, device=device, dtype=torch.float32)
        self.h0_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.in1_s = torch.zeros(K, 256, 768, device=device, dtype=torch.bfloat16)
        self.p1_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.h1_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.p2_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.h2_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.dpred_s = torch.zeros(K, 256, device=device, dtype=torch.bfloat16)
        self.td_s = torch.zeros(256, K, device=device, dtype=torch.float32)
        self.pred_s = torch.zeros(256, K, device=device, dtype=torch.float32)
        self.tgt_s = torch.zeros(256, device=device, dtype=torch.float32)
        self.dp2_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.dp1_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)
        self.dp0_s = torch.zeros(K, 256, 256, device=device, dtype=torch.bfloat16)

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
        self.target_chunk_fn = graph_compile(self._eval_target_chunk) if args.compile else self._eval_target_chunk
        self.log_crit_fn = graph_compile(self._log_critic_metrics) if args.compile else self._log_critic_metrics

    @torch.no_grad()
    def record_rollout_snapshot(self):
        if self.args.w_source != "hist":
            return
        slot = self.buffer.last_slot_start // self.buffer.batch_size
        for dst, src in zip(self._actor_snaps[slot], self.agent.actor.parameters()):
            dst.copy_(src)
        for dst, src in zip(self._enc_snaps[slot], self.agent.actor_encoder.parameters()):
            dst.copy_(src)
        self._w_code_snaps[slot].copy_(
            self.agent.weight_reader.encode(
                self.agent.actor, self.agent.actor_encoder, self.agent.q_critic,
                detach_actor=True, detach_encoder=True,
            )
        )
        self._slot_valid[slot] = True

    @torch.no_grad()
    def _load_slot_model(self, slot: int):
        if self.args.w_source == "hist" and self._slot_valid[slot]:
            for dst, src in zip(self._scratch_actor.parameters(), self._actor_snaps[slot]):
                dst.copy_(src)
            for dst, src in zip(self._scratch_enc.parameters(), self._enc_snaps[slot]):
                dst.copy_(src)
            if self.args.include_critic_weights:
                w_code = torch.cat(
                    (self._w_code_snaps[slot, : self.agent.weight_reader.actor_dim],
                     self.agent.weight_reader.encode_critic_detached(self.agent.q_critic)),
                    dim=-1,
                )
            else:
                w_code = self._w_code_snaps[slot]
            return self._scratch_actor, self._scratch_enc, w_code
        w_code = self.agent.weight_reader.encode(
            self.agent.actor, self.agent.actor_encoder, self.agent.q_critic,
            detach_actor=True, detach_encoder=True,
        )
        return self.agent.actor, self.agent.actor_encoder, w_code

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

    def _eval_target_chunk(self, next_obs_bf, target_zs_bf, next_q0_bf, alpha, beta, rew, term):
        agent, args = self.agent, self.args
        dt = torch.float16
        enc_t, crit_t = agent.fixed_encoder_target, agent.q_critic_target
        sd, zd = self.s_dim, self.z_dim
        zsa1_b, q1_b, q0_s = precompute_qwall_state_terms(
            enc_t, crit_t,
            states=next_obs_bf, zs=target_zs_bf, q0_in_static=next_q0_bf,
            mode=self.mode, state_dim=sd, zs_dim=zd, dtype=dt,
        )
        native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1.0 - 1e-6)
        physical = 2.0 * native - 1.0
        if self.mode == "sa":
            q = eval_sa_heads_from_terms(enc_t, crit_t, physical, zsa1_b, q0_s, q1_b, state_dim=sd, zs_dim=zd, dtype=dt)
            if crit_t.prior_coef:
                q = q + crit_t.prior_scale() * crit_t.prior(next_obs_bf.float().unsqueeze(0), physical)
        else:
            q, zsa = eval_qwall_heads_from_terms(enc_t, crit_t, physical, zsa1_b, q1_b, zs_dim=zd, dtype=dt, return_zsa=True)
            if crit_t.prior_coef:
                px = next_q0_bf.float().unsqueeze(0).expand(args.next_policy_samples, -1, -1)
                pa = zsa.float() if crit_t.prior_act_dim > 0 else None
                q = q + crit_t.prior_scale() * crit_t.prior(px, pa)
        twin = q[..., :2]
        option, reversal = rank_option(twin)
        twin_min = twin.amin(-1)
        twin_gap = 0.5 * (twin[..., 0] - twin[..., 1]).abs().mean()
        if args.target == "ens_pess":
            sigma = q.std(-1)
            lcb = q.mean(-1) - self.pess_beta * sigma
            base = torch.lerp(twin_min, lcb, self.pess_gate).mean(0)
            pess_sigma = sigma.mean()
        else:
            base = twin_min.mean(0)
            pess_sigma = torch.zeros((), device=q.device)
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
        stats = torch.stack((clip_frac, reversal.float().mean(), option.mean(), opt_after_clip, pess_sigma, twin_gap))
        return targets, stats

    @torch.no_grad()
    def refresh_feature_cache(self, *, refresh_policy: bool, refresh_norm: bool = True):
        if not self.buffer.size:
            return
        need_features = refresh_norm or (self._cached_enc_version != self.target_version)
        chunk = self.buffer.batch_size
        n_chunks = self.buffer.size // chunk
        stat_sum = None
        for slot, start in enumerate(range(0, self.buffer.size, chunk)):
            end = start + chunk
            if refresh_norm:
                obs, act, next_obs, rew, term = normalize_rows(
                    self.buffer.data[start:end], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales
                )
                oano_bf = torch.cat((obs.bfloat16(), act.bfloat16(), next_obs.bfloat16()), -1)
                self.cached_oano[start:end].copy_(oano_bf)
                self.cached_rew[start:end].copy_(rew)
                self.cached_term[start:end].copy_(term)
            else:
                oano_bf = self.cached_oano[start:end]
                obs = oano_bf[:, : self.s_dim].float()
                act = oano_bf[:, self.s_dim : self.sa_dim].float()
                next_obs = oano_bf[:, self.sa_dim :].float()

            if need_features:
                emb_bf, tzs_bf = self.cache_feature_fn(oano_bf)
                self.cached_emb[start:end].copy_(emb_bf)
                self.cached_target_zs[start:end].copy_(tzs_bf)

            if self.mode == "sa":
                if refresh_norm:
                    self.cached_q0_in[start:end].copy_(oano_bf[:, : self.sa_dim])
                    self.cached_prior[start:end].copy_(self.agent.q_critic.prior(obs, act))
                next_q0_bf = oano_bf[:, self.sa_dim :]
                if refresh_policy:
                    if self.args.w_source == "hist":
                        a_mod, e_mod, _ = self._load_slot_model(slot)
                        alpha, beta = beta_shapes(a_mod(next_obs, e_mod.zs(next_obs)), a_mod.beta_head)
                    else:
                        alpha, beta = self.cache_policy_fn(next_obs)
                    self.cached_alpha[start:end].copy_(alpha)
                    self.cached_beta[start:end].copy_(beta)
            else:
                a_mod, e_mod, w_code = self._load_slot_model(slot)
                w_exp = w_code.unsqueeze(0).expand(chunk, -1)
                zs_c = e_mod.zs(obs)
                logits_c, stem_c, trunk_c, _ = actor_forward_with_acts(a_mod, obs, zs_c, None)
                q0_cur = pack_q0_in(self.mode, w_code=w_exp, stem_h=stem_c, trunk_h=trunk_c, logits=logits_c, obs=None, action=None)
                self.cached_q0_in[start:end].copy_(q0_cur.bfloat16())
                zsa_c = self.cached_emb[start:end, : self.z_dim].float()
                self.cached_prior[start:end].copy_(self.agent.q_critic.prior(q0_cur, zsa_c))

                zs_n = e_mod.zs(next_obs)
                logits_n, stem_n, trunk_n, _ = actor_forward_with_acts(a_mod, next_obs, zs_n, None)
                if refresh_policy:
                    alpha, beta = beta_shapes(logits_n, a_mod.beta_head)
                    self.cached_alpha[start:end].copy_(alpha)
                    self.cached_beta[start:end].copy_(beta)
                next_q0_bf = pack_q0_in(
                    self.mode, w_code=w_exp, stem_h=stem_n, trunk_h=trunk_n, logits=logits_n, obs=None, action=None
                ).bfloat16()

            tgt, stats = self.target_chunk_fn(
                oano_bf[:, self.sa_dim :],
                self.cached_target_zs[start:end],
                next_q0_bf,
                self.cached_alpha[start:end],
                self.cached_beta[start:end],
                self.cached_rew[start:end],
                self.cached_term[start:end],
            )
            self.cached_targets[start:end].copy_(tgt)
            stat_sum = stats if stat_sum is None else stat_sum + stats
        if stat_sum is not None:
            stat_sum = stat_sum * (1.0 / float(n_chunks))
            for dst, value in zip(
                (self.cached_clip_frac, self.cached_reversal, self.cached_option, self.cached_option_after_clip,
                 self.cached_pess_sigma, self.cached_twin_gap),
                stat_sum.unbind(0),
            ):
                dst.copy_(value)
        if need_features:
            self._cached_enc_version = self.target_version
        self.cache_generation += 1

    @torch.no_grad()
    def _log_critic_metrics(self):
        td = self.td_s
        abs_td = td[:, :2].max(1).values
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
                self.cached_pess_sigma,
                self.pess_beta,
                self.pess_gate,
                self.agent.q_critic.td_ms.sqrt(),
                self.pred_s.std(-1).mean(),
                self.cached_twin_gap,
            ))
        )
        self.metrics_accumulator.add_(self.metrics)

    def _crit_step_5k(self, step_off: int, *, log_metrics: bool):
        c = self.agent.q_critic
        oc = self.critic_opt
        om = oc.offsets
        u = torch.rand(256, device=self.device)
        _sample_block_tree_kernel[(256,)](
            self.buffer.eff_priority, self.block_sums, u, self.last_scalar, self.crit_idx,
            N_BLK=self.n_blocks, BLK_SZ=256,
        )
        K = self.heads
        _qwall_critic_fwd_fused_kernel[(K, 16)](
            self.cached_q0_in, self.cached_emb, self.crit_idx, self.cached_targets, self.cached_prior, c.td_ms,
            c.q0_w, c.q0_b, c.q1_w, c.q1_b, c.q2_w, c.q2_b, c.q3_w, c.q3_b,
            self.q0_s, self.p0_s, self.d0i_s, self.h0_s, self.in1_s,
            self.p1_s, self.h1_s, self.p2_s, self.h2_s,
            self.dpred_s, self.td_s, self.pred_s, self.tgt_s,
            1.0 / 256.0, float(self.args.min_priority), float(c.prior_coef),
            Q0_DIM=self.q0_dim, Q0_TILES=self.q0_tiles, BLOCK_B=16, NH=K, HAS_PRIOR=bool(c.prior_coef),
        )
        _critic_bwd_dx_fused_kernel[(K, 16)](
            c.q1_w, c.q2_w, c.q3_w,
            self.p0_s, self.d0i_s, self.h0_s, self.p1_s, self.h1_s, self.p2_s, self.h2_s, self.dpred_s,
            self.dp2_s, self.dp1_s, self.dp0_s, BLOCK_B=16,
        )
        _qwall_critic_dw_adam_fused_kernel[(K, 68 + 4 * self.q0_tiles)](
            self.q0_s, self.in1_s, self.h1_s, self.h2_s,
            self.dp0_s, self.dp1_s, self.dp2_s, self.dpred_s,
            oc.master, oc.shadow, oc.m, oc.v, oc.step_t,
            step_off, oc.lr, oc.beta1, oc.beta2, oc.eps,
            OFF_Q0W=om["q0_w"], OFF_Q0B=om["q0_b"],
            OFF_Q1W=om["q1_w"], OFF_Q1B=om["q1_b"],
            OFF_Q2W=om["q2_w"], OFF_Q2B=om["q2_b"],
            OFF_Q3W=om["q3_w"], OFF_Q3B=om["q3_b"],
            Q0_DIM=self.q0_dim, Q0_TILES=self.q0_tiles,
        )
        _ens_update_priorities_kernel[(1,)](
            self.crit_idx, self.td_s, self.tgt_s,
            self.raw_i32, self.eff_i32, self.buffer.recency_weight, self.block_sums,
            self.running_min, self.running_max, c.td_ms,
            float(self.args.min_priority), float(self.args.lap_alpha), 1.0 - float(self.args.td_rms_decay),
            B=256, NH=K, NHP=triton.next_power_of_2(K),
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
                    self._crit_step_5k(i + 1, log_metrics=(i == count - 1))
                self.critic_opt.advance_step(count)
                ev_join = torch.cuda.Event()
                ev_join.record(self.enc_stream)
                main_s.wait_event(ev_join)
            else:
                for i in range(count):
                    self._crit_step_5k(i + 1, log_metrics=(i == count - 1))
                self.critic_opt.advance_step(count)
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
            self.running_min,
            self.running_max,
            self.agent.q_critic.td_ms,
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
        blk = max(1, int(self.args.critic_graph_block_size))
        fns = [lambda: self._run_joint_steps(1), lambda: self._run_joint_steps(blk)]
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

    def train_segment(self, updates: int, *, refresh_policy: bool = True, refresh_norm: bool = True) -> torch.Tensor:
        if self.joint_single_graph is None:
            self.capture()
        if refresh_norm or refresh_policy or self.cache_generation == 0:
            self.refresh_feature_cache(refresh_policy=refresh_policy, refresh_norm=refresh_norm)
        _recompute_block_sums_kernel[(self.n_blocks,)](self.buffer.eff_priority, self.block_sums, BLOCK=256)
        self._prepare_enc_segment()
        self.metrics_accumulator.zero_()
        self.enc_loss_acc.zero_()
        self.enc_loss_count = 0

        blk = max(1, int(self.args.critic_graph_block_size))
        done = 0
        while done < updates:
            remaining_target = max(1, (self.next_target_update - self.sampled_examples) // 256)
            step_n = min(updates - done, remaining_target)
            if self.joint_block_graph is not None and step_n >= blk:
                n_blk = step_n // blk
                for _ in range(n_blk):
                    self.joint_block_graph.replay()
                    self.enc_loss_count += 1
                adv = n_blk * blk
            else:
                self.joint_single_graph.replay()
                self.enc_loss_count += 1
                adv = 1
            done += adv
            self.updates += adv
            self.sampled_examples += adv * 256
            if self.sampled_examples >= self.next_target_update:
                self._refresh_targets()
                self.next_target_update += self.args.target_update_samples
                if done < updates:
                    self.refresh_feature_cache(refresh_policy=False, refresh_norm=False)
                    self._prepare_enc_segment()
        n_logs = max(1, self.enc_loss_count)
        out = self.metrics_accumulator / float(n_logs)
        out[0] = self.enc_loss_acc / float(n_logs)
        return out

    @torch.no_grad()
    def _refresh_targets(self):
        self.critic_opt.copy_master_to_module(self.agent.q_critic_target)
        self.encoder_opt.copy_master_to_module(self.agent.fixed_encoder_target)
        self.encoder_opt.copy_master_to_module(self.agent.fixed_encoder)
        self.min_target.copy_(self.running_min)
        self.max_target.copy_(self.running_max)
        self.target_version += 1


def main():
    args = _base_validate_args(tyro.cli(Args))
    if args.estimator != "pathwise_fisher":
        raise ValueError("qsd_fast_ens_qwall_v2 implements pathwise_fisher only")
    if args.critic_input == "w_only":
        raise ValueError("qsd_fast_ens_qwall_v2 Triton kernels require use_emb=True (w_act, act_only, sa)")
    if args.ensemble_heads < 2:
        raise ValueError("ensemble_heads must be >= 2")
    if not (0 < args.trust_min_kl <= args.actor_kl_target <= args.trust_max_kl and args.trust_growth >= 1.0):
        raise ValueError("need 0 < trust_min_kl <= actor_kl_target <= trust_max_kl and trust_growth >= 1")
    if not args.critic_feature_cache or args.next_policy_samples != 2:
        raise ValueError("requires cached features and next_policy_samples == 2")
    if args.batch_size % args.fisher_chunks != 0 or args.fisher_chunks % 2:
        raise ValueError("batch_size must be divisible by an even fisher_chunks")
    if args.indexed and not (args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4"):
        raise ValueError("indexed behavior runs in the fused C rollout (HalfCheetah-v4 only)")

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
        agent = QWallAgent(envs, args, device).to(device)
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = QWallTritonCriticTrainer(agent, buffer, args, device)
        actor_trainer = QWallActorTrainer(agent, args, device)
        pess_sigma_index = trainer.metric_names.index("pess_sigma")
        trust = HindsightTrust(args)
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        diagnostic_generator = torch.Generator(device=device).manual_seed(args.seed + 7919)

        writer.add_text(
            "qwall/layout",
            f"v2_triton mode={args.critic_input} w_source={args.w_source} w_grad={args.w_grad} act_grad={args.act_grad} "
            f"include_critic={args.include_critic_weights} w_dim={agent.weight_reader.total_dim} "
            f"q0_dim={agent.q_critic.q0_in_dim} q0_tiles={trainer.q0_tiles}",
        )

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
            args.num_steps, args.num_envs, obs_shape, device,
            store_transition_observations=True, non_blocking=args.non_blocking_transfers,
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
                envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda obs: act(obs)[1],
                horizon=horizon, phase_offsets=phases, seed=args.seed,
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        if args.indexed:
            if not hasattr(envs, "_models"):
                raise ValueError("the indexed fused rollout needs the native MuJoCo vector env")
            fused_rollout = FusedCheetahRolloutIndexed(
                envs, agent.actor, agent.actor_encoder, obs_norm, rew_norm, transfer,
                next_obs_np, suppress, low, high,
                beta_head=args.beta_head, seed=args.seed + 9973, num_threads=args.rollout_threads,
                heads=args.ensemble_heads, index_width=args.index_width, z_seed=args.seed + 31,
            )
            resources.callback(fused_rollout.close)
        else:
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

        @torch.no_grad()
        def trust_record(rnd, b_obs, b_critic_obs, batch):
            policy_obs = b_critic_obs if rnd else b_obs
            current = tuple(p.detach().clone() for p in actor_trainer.parameters)
            points = []
            for weight in (0.0, 0.5, 1.0):
                for parameter, base, moved in zip(actor_trainer.parameters, actor_trainer.rollback_weights, current):
                    parameter.copy_(torch.lerp(base, moved, weight))
                points.append(tuple(x.clone() for x in policy_statistics(policy_obs)))
            for parameter, moved in zip(actor_trainer.parameters, current):
                parameter.copy_(moved)
            seed = args.seed + 1700003 + 1009 * (actor_trainer.burst_number - 1)
            cand_terms = (
                actor_trainer.state_terms(actor_trainer.critic_observations[: actor_trainer.N0], actor_trainer.observations[: actor_trainer.N0], None)
                if actor_trainer.any_direct_attach
                else None
            )
            trust.record(
                batch.fields["raw_observations"].flatten(0, 1).clone(),
                batch.fields["env_ids"].flatten(0, 1).clone(),
                *points,
                actor_trainer.last_report.get("estimated_q_gain", math.nan),
                seed,
                actor_trainer.predicted_head_gains(points[0], points[2], seed, cand_terms=cand_terms),
                actor_trainer.last_report.get("joint_kl", math.nan),
            )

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
                            step, rewards, terminated, truncated,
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
                b_values, next_values = fast_diagnostic_values_qwall(
                    agent, actor_trainer, b_obs, b_critic_obs,
                    batch.transition_observations.flatten(0, 1), b_critic_next_obs,
                    batch.terminations, batch.truncations,
                    baseline_samples=args.baseline_samples, dtype=actor_trainer.q_dtype,
                )
                reward_scale_snapshot = torch.as_tensor(np.sqrt(rew_norm.variances + rew_norm.epsilon), device=device, dtype=torch.float32)
                b_gae_values, b_gae_next_values, b_gae_rewards, _, _ = normalized_gae_inputs(
                    b_values, next_values, batch.fields["raw_rewards"], batch.fields["env_ids"], reward_scale_snapshot
                )
                _, returns = gae_fn(
                    b_gae_rewards.view(args.num_steps, args.num_envs),
                    b_gae_values.view(args.num_steps, args.num_envs),
                    batch.terminations, batch.truncations,
                    b_gae_next_values.view(args.num_steps, args.num_envs),
                    args.gamma, args.gae_lambda,
                )
                b_returns = returns.flatten().clone()
                buffer.add(batch.fields, batch.terminations, batch.truncations)
                trainer.record_rollout_snapshot()
            if stopping["signal"] is not None:
                break

            with torch.no_grad():
                behavior_kl_from_mean = exact_beta_kl_dimensions(b_alpha, b_beta, *policy_statistics(b_obs)).sum(-1).mean()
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
                    last_round = rnd == args.num_rounds - 1
                    if last_round:
                        trust.update(actor_trainer, trainer, seg_metrics[pess_sigma_index])
                        if args.target == "ens_pess":
                            pess_beta, pess_gate = trust.pessimism()
                            trainer.pess_beta.fill_(pess_beta)
                            trainer.pess_gate.fill_(pess_gate)
                    if actor_ready:
                        actor_trainer.c_cal = trust.c_cal
                        if rnd == 0:
                            acc = actor_trainer.train_rollout(
                                b_obs, b_native, b_logprobs,
                                critic_observations=b_critic_obs,
                                old_alpha=b_alpha, old_beta=b_beta,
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
                                b_critic_obs, b_native, r_logprobs,
                                critic_observations=b_critic_obs,
                                old_alpha=r_alpha, old_beta=r_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=True,
                            )
                        total_actor_updates += acc
                        if last_round and acc:
                            trust_record(rnd, b_obs, b_critic_obs, batch)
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
                index_z = sample_centered_gaussian_z(
                    (selection.shape[0],), args.ensemble_heads, device=device, generator=diagnostic_generator
                )
                index_alpha, index_beta = agent.policy(selection, None, index_z)
                mean_alpha, mean_beta = policy_statistics(selection)
                index_shift = (physical_mean_action(index_alpha, index_beta) - physical_mean_action(mean_alpha, mean_beta)).abs().mean()
                logged = gather_metrics({
                    "policy/index_mean_shift": index_shift,
                    "policy/behavior_kl_from_mean": behavior_kl_from_mean,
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
            writer.add_scalar("qwall/action_grad_norm", actor_trainer._last_action_gnorm, global_step)
            writer.add_scalar("qwall/direct_grad_norm", actor_trainer._last_direct_gnorm, global_step)
            writer.add_scalar("qwall/direct_grad_cos", actor_trainer._last_direct_cos, global_step)
            writer.add_scalar("qwall/dq0_w_norm", actor_trainer._last_w_gnorm, global_step)
            writer.add_scalar("qwall/dq0_act_norm", actor_trainer._last_act_gnorm, global_step)
            writer.add_scalar("trust/eps", args.actor_kl_target, global_step)
            writer.add_scalar("trust/zs_distill_budget", args.zs_distill_budget, global_step)
            for name, value in trust.report.items():
                if math.isfinite(value):
                    writer.add_scalar(name, value, global_step)
            trust.report = {}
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
