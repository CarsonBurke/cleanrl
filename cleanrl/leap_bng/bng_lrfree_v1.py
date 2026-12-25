# LR-Free Levenberg-Marquardt Natural-Gradient Actor (bng_lrfree_v1) on Polyak & KTD Engines.
#
# Key ideas & novelty:
#   - True LR-free (ZERO arbitrary lr_act) eta=1.0 natural-Newton actor with dimensionless first-moment
#     momentum (`--actor-beta1 0.5`, bias-corrected EMA of g / tau_a) to eliminate single-batch early
#     TD bounce while preserving exact Q -> c*Q + b affine scale invariance.
#   - Batched 4-bmm eigenbasis solve (`FastLRFreeActorHAABNGOptimizer`) + exact Cauchy-Schwarz active
#     layer normalization L_eff in [1, 5] + dimensionless curvature trust region (`delta_tr`) + cheap
#     action-space RMS guard (`delta_a`). Distinct `-10 - arange` batched eigh padding with FP64/SVD
#     fallback guarantees zero cuSOLVER failures even on zero-initialized KTD heads.
#   - Exact once-per-block Levenberg-Marquardt gain ratio `rho_lm = actual_dQ / pred_dQ` with 2-point
#     parabolic ray backtracking and 4-regime adaptive damping `lam_act` in [lam_min, lam_max],
#     keeping full CUDA-graphed streaming speed (>= 2,000 SPS at UTD=1.0).
#   - Two clean isolation modes (`--critic-mode`):
#       * `polyak`: isolates LR-free LM actor on `NoTargetLagAgent` (`PreRMSNormResSiTUGLUCritic` +
#         Polyak 0.05 + `actor_bng` exploration -> `bng_v4_lrfree_actor`).
#       * `ktd`: pairs LR-free LM actor with `KTDReadoutAgent` + exact 1-pass differentiable LCB
#         braking (`-actor_beta_lcb * sigma_Q(s, a)`) + per-state epistemic weighting
#         `w_b = 1 / (1 + (sigma_Q / sigma_obs)^2)` + `--explore-mode ktd_ift_ts` (`bng_v5_lrfree_ktd_ts`).
#
# Hypothesis: Combining momentum-smoothed LR-free LM natural steps (zero arbitrary lr_act) with
# no-lag Polyak or KTD epistemic LCB braking + IFT Thompson sampling removes early TD bounce while
# delivering fast, scale-invariant Q-ridge ascent at full streaming GPU throughput.

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import signal
import time
from typing import Callable, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.leap_bng import actor_haa_bng_v1 as bng_mod
from cleanrl.leap_bng import ktd_readout_v1 as ktd_mod
from cleanrl.leap_bng import no_target_lag_v1 as ntl_mod
from cleanrl.leap_bng import pre_ln_situglu_v1 as preln_mod
from cleanrl.leap_bng import td7_clean_v1 as td7
from cleanrl.leap_bng.td7_clean_v1 import (
    SiTUGLUActorLayout,
    TrackingPooledObsNorm,
    _capture_hybrid_graphs,
    compute_nonlocal_pull_terms,
    compute_rollout_next_actions,
    evaluate_with_q_telemetry,
    lift_obs_np,
    save_checkpoint,
    transform_obs_torch,
)
from cleanrl.shared.graph_step import ReplayWindow
from cleanrl.shared.host_actor import situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer


# ---------------------------------------------------------------------------
# Configuration (ZERO arbitrary actor lr_act)
# ---------------------------------------------------------------------------


@dataclass
class Args(td7.Args):
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """experiment name"""
    critic_mode: Literal["polyak", "ktd"] = "polyak"
    """Critic engine: polyak (NoTargetLagAgent / PreRMSNormRes) or ktd (KTDReadoutAgent)"""

    # Streaming UTD=1.0 defaults matching unified bng_v* suite
    num_steps: int = 8
    """rollout length per env (128 transitions/rollout at 16x8)"""
    critic_updates_per_rollout: int = 128
    """critic + encoder updates per rollout (UTD = 1.0 at 16x8)"""
    learning_starts: int = 2048
    """recorded transitions of uniform exploration before training starts"""
    log_interval_rollouts: int = 16
    """scalar logging cadence in rollouts"""
    diag_interval_rollouts: int = 64
    """critic health diagnostics cadence in rollouts"""
    traj_max_backup: bool = True
    """Smoothed Conservative Trajectory-Max Bellman backup"""

    # LR-Free Levenberg-Marquardt Natural-Gradient Actor (ZERO lr_act!)
    actor_beta1: float = 0.5
    """dimensionless gradient momentum EMA decay on g / tau_a (0.0 = pure minibatch Newton)"""
    beta_2: float = 0.15
    """Kronecker curvature EMA decay"""
    lam_init: float = 1e-2
    """initial adaptive Levenberg-Marquardt damping"""
    lam_min: float = 1e-3
    """minimum adaptive LM damping"""
    lam_max: float = 1e2
    """maximum adaptive LM damping"""
    lam_inc_reject: float = 1.5
    """LM damping multiplier when actual_dQ <= 0"""
    lam_inc_low: float = 1.25
    """LM damping multiplier when 0 < rho_lm < 0.25"""
    lam_dec_high: float = 0.85
    """LM damping multiplier when rho_lm > 0.75"""
    delta_tr: float = 0.01
    """dimensionless curvature trust-region radius: alpha_tr = min(1, sqrt(2*delta_tr / quad))"""
    delta_a: float = 0.10
    """action-space RMS step guard per actor step (0 disables)"""
    grad_obj: Literal["q_min", "q_bar"] = "q_min"
    """base Twin-Q actor objective (q_min conservative or q_bar mean)"""
    cross_layer_norm: bool = True
    """normalize 5-block Newton step & curvature by exact Cauchy-Schwarz active-layer count L_eff"""
    curv_batch_size: int = 32
    """subsampled states per batch-6 exact FP32 H_aa update"""
    curv_freq: int = 16
    """actor steps between curvature & LM damping updates"""
    curvature_warmup_steps: int = 16
    """actor steps to accumulate initial curvature before moving mu"""

    # Shared Critic / Exploration Knobs
    critic_arch: Literal[
        "pre_rmsnorm_res_situglu",
        "pre_ln_gatenorm_situglu",
        "pre_ln_situglu",
        "ln_elu",
        "ln_situglu",
    ] = "pre_rmsnorm_res_situglu"
    """Twin-Q critic architecture (for critic_mode=polyak)"""
    critic_situglu_dim: int = 256
    """Full SiTU-GLU gated width M"""
    critic_amp_fp16: bool = True
    """Static-scaled (S=256) FP16 trunk GEMMs with FP32 norms/activations/readout"""
    down1_init_gain: float = 0.5
    """Orthogonal init gain for Block-1 residual down1 projection"""
    b2_skip: bool = True
    """Include Pre-RMSNorm residual skip on Block 2 (polyak mode)"""
    explore_mode: Literal["actor_bng", "ktd_ift_ts", "gauss"] = "actor_bng"
    """Rollout exploration mode (actor_bng, ktd_ift_ts for ktd mode, or gauss)"""
    n_eff_act: float = 20_000.0
    """Effective sample size scaling actor_bng exploration covariance"""
    c_exp: float = 1.0
    """Initial exploration scale (auto-calibrated to target_act_std)"""
    target_act_std: float = 0.12
    """Target rollout action std across exploratory envs 1..E-1"""

    # Polyak / No-Target-Lag Knobs (used when critic_mode=polyak)
    target_mode: Literal["polyak", "target_free", "hard_legacy"] = "polyak"
    """Target tracking mode in polyak critic engine"""
    tau_critic: float = 0.05
    """Polyak rate for critic_target & fixed_encoder_target"""
    tau_actor: float = 0.05
    """Polyak rate for actor_target_w"""
    tau_enc: float = 0.05
    """Polyak rate for fixed_encoder <- encoder"""
    clamp_target: bool = False
    """Apply legacy TD7 [min_target, max_target] clamp ratchet"""
    max_prio_refresh_rate: int = 256
    """Periodic interval to refresh replay.max_priority outside CUDA graphs"""

    # KTD Belief & 1-Pass Epistemic Actor Control Knobs (used when critic_mode=ktd)
    final_rms_norm: bool = True
    """Parameter-free F.rms_norm before KTD linear readout q3"""
    ktd_q0_init_scale: float = 0.72
    ktd_b_scale: float = 1.0
    ktd_alpha_td_min: float = 0.0005
    ktd_alpha_vis_min: float = 0.003
    ktd_alpha_max: float = 0.60
    ktd_kappa_nis: float = 0.50
    ktd_kappa_drift: float = 4.0
    ktd_nis_deadzone: float = 1.15
    ktd_nis_cap: float = 50.0
    ktd_nu_ema: float = 0.30
    ktd_r_ema: float = 0.02
    ktd_huber_c: float = 3.0
    ktd_rho_vis: float = 0.013
    ktd_kappa_vis: float = 6000.0
    ktd_vis_max_cond: float = 9500.0
    ktd_vis_cap_freq: int = 32
    ktd_rho_prior: float = 0.015
    ktd_rho_prior_init: float = 0.0
    ktd_bellman_mode: Literal["self_cons", "twin_min"] = "self_cons"
    ktd_lam_rank: float = 0.25
    ktd_trunk_plast: bool = False
    tau_targ: float = 1.0
    beta_td: float = 0.10
    twin_cons_scale: float = 1.0
    epi_batch_size: int = 256
    epi_ift_denom: float = 5.0
    epi_q_tr: float = 0.5
    epi_da_cap: float = 0.20
    actor_beta_lcb: float = 0.10
    """1-pass epistemic LCB braking weight -actor_beta_lcb * sigma_Q(s, a) in ktd mode"""
    actor_epi_weight: bool = True
    """Per-state epistemic weighting w_b = 1 / (1 + (sigma_Q / sigma_obs)^2) in ktd mode"""


# ---------------------------------------------------------------------------
# Fast Batched LR-Free LM Natural-Gradient Optimizer (ZERO lr_act)
# ---------------------------------------------------------------------------


def _safe_batched_eigh(mat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Degeneracy-safe batched symmetric eigh: FP32 -> FP64 -> FP64 SVD fallback."""
    try:
        return torch.linalg.eigh(mat)
    except torch._C._LinAlgError:
        try:
            ev64, U64 = torch.linalg.eigh(mat.double())
            return ev64.float(), U64.float()
        except torch._C._LinAlgError:
            U64, sv64, Vt64 = torch.linalg.svd(mat.double())
            # Match signs of symmetric PSD/shifted matrix via Rayleigh quotients
            rq = (U64 * torch.matmul(mat.double(), U64)).sum(dim=-2)
            idx = torch.argsort(rq, dim=-1)
            ev_s = torch.gather(rq, -1, idx)
            U_s = torch.gather(U64, -1, idx.unsqueeze(-2).expand_as(U64))
            return ev_s.float(), U_s.float()


class FastLRFreeActorHAABNGOptimizer(bng_mod.ActorHAABNGOptimizer):
    """Fast batched 4-bmm eigenbasis LR-free LM natural-gradient optimizer (ZERO lr_act).

    - Batch-6 exact FP32 H_aa (`precompute_curvature_inputs`, CUDA-graph capturable).
    - Single batched 10xN_max x N_max eigh with distinct `-10 - arange` corner padding + FP64/SVD fallback.
    - Batched 4-bmm `apply_mean_step` with dimensionless momentum `actor_beta1`, Cauchy-Schwarz `L_eff`,
      dimensionless trust region `delta_tr`, and cheap actor-only `delta_a` guard (zero extra critic fwd).
    - Exact once-per-block `verify_block_lm()` evaluating conservative `actual_dQ / pred_dQ`, exact
      2-point parabolic ray backtracking on overshoot, and 4-regime adaptive LM damping `lam_act`.
    """

    # metrics layout:
    # [0]=hessian_align, [1]=quad_norm, [2]=lm_rho, [3]=alpha_eff,
    # [4]=da_rms_step, [5]=reject_ema, [6]=delta_q_actual, [7]=delta_m_pred,
    # [8]=max_cond, [9]=l_eff
    def __init__(self, layout: SiTUGLUActorLayout, mu: nn.Parameter, args: Args, device: torch.device):
        # Initialize parent attributes without referencing legacy args.lr_act / args.lam_act
        self.layout, self.mu, self.args, self.device = layout, mu, args, device
        s, h, m, a = layout.obs_dim, layout.hidden_dim, layout.branch_hidden, layout.act_dim
        self.block_dims = [(2 * m, s), (h, m), (2 * m, h), (h, m), (a, h + 1)]
        f32 = dict(device=device, dtype=torch.float32)

        self.tau_a = torch.zeros((), **f32)
        self.lam_act = torch.tensor(float(args.lam_init), **f32)
        self.m_bufs = [torch.zeros(no, ni, **f32) for no, ni in self.block_dims]
        self.A_ema = [torch.zeros(ni, ni, **f32) for _, ni in self.block_dims]
        self.B_ema = [torch.zeros(no, no, **f32) for no, _ in self.block_dims]
        self.L_A = [torch.eye(ni, **f32) for _, ni in self.block_dims]
        self.L_B = [torch.eye(no, **f32) for no, _ in self.block_dims]
        self.L_A_inv = [torch.eye(ni, **f32) for _, ni in self.block_dims]
        self.L_B_invT = [torch.eye(no, **f32) for no, _ in self.block_dims]
        self.A_d_inv = [torch.eye(ni, **f32) for _, ni in self.block_dims]
        self.B_d_inv = [torch.eye(no, **f32) for no, _ in self.block_dims]
        self._eye_A = [torch.eye(ni, **f32) for _, ni in self.block_dims]
        self._eye_B = [torch.eye(no, **f32) for no, _ in self.block_dims]
        self._eye_act = torch.eye(a, **f32)

        # Padded batched-bmm eigenbasis buffers (updated strictly in-place for CUDA graphs)
        self._max_no = max(no for no, _ in self.block_dims)
        self._max_ni = max(ni for _, ni in self.block_dims)
        self._eigh_nmax = max(self._max_no, self._max_ni)

        self._m_pad = torch.zeros(5, self._max_no, self._max_ni, **f32)
        self._UB_pad = torch.zeros(5, self._max_no, self._max_no, **f32)
        self._UA_pad = torch.zeros(5, self._max_ni, self._max_ni, **f32)
        self._eB_pad = torch.zeros(5, self._max_no, **f32)
        self._eA_pad = torch.zeros(5, self._max_ni, **f32)
        self._pi_vec = torch.ones(5, 1, **f32)
        self._mask_pad = torch.zeros(5, self._max_no, self._max_ni, **f32)
        for l, (no, ni) in enumerate(self.block_dims):
            self._UB_pad[l, :no, :no] = torch.eye(no, **f32)
            self._UA_pad[l, :ni, :ni] = torch.eye(ni, **f32)
            self._mask_pad[l, :no, :ni] = 1.0

        # Distinct `-10 - arange` unused diagonal guarantees zero repeated-eigenvalue cuSOLVER failures
        pad_diag = -10.0 - torch.arange(self._eigh_nmax, **f32)
        self._eigh_template = torch.diag(pad_diag).unsqueeze(0).repeat(10, 1, 1).contiguous()
        self._eigh_buf = self._eigh_template.clone()

        # Persistent buffers capturing the last actor step for exact once-per-block LM verification
        self._lm_mu_pre = mu.detach().clone()
        self._lm_d_flat = torch.zeros_like(mu.detach())
        self._lm_alpha1 = torch.zeros((), **f32)
        self._lm_d1_norm = torch.zeros((), **f32)
        self._lm_d2_norm = torch.zeros((), **f32)
        self._lm_quad_m = torch.zeros((), **f32)
        self._lm_active = torch.zeros((), device=device, dtype=torch.bool)
        self._lm_da_rms1 = torch.zeros((), **f32)

        self.actor_step = torch.zeros((), device=device, dtype=torch.int64)
        self.curv_step = 0
        self._curv_step_t = torch.zeros((), **f32)
        self.metrics = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0], **f32)
        self.total_lm_checks = torch.zeros((), **f32)
        self.total_lm_rejects = torch.zeros((), **f32)

        # Preallocated 0-d GPU scalar constants (zero H2D copies during CUDA graph capture)
        self._t_zero = torch.tensor(0.0, **f32)
        self._t_half = torch.tensor(0.5, **f32)
        self._t_one = torch.tensor(1.0, **f32)
        self._t_lam_inc_rej = torch.tensor(float(args.lam_inc_reject), **f32)
        self._t_lam_inc_low = torch.tensor(float(args.lam_inc_low), **f32)
        self._t_lam_dec_high = torch.tensor(float(args.lam_dec_high), **f32)
        self.sync_damped_factors()

    def state_tensors(self) -> list[torch.Tensor]:
        return [
            self.mu,
            self.tau_a,
            self.lam_act,
            self.actor_step,
            self._curv_step_t,
            self.metrics,
            self._m_pad,
            self._lm_mu_pre,
            self._lm_d_flat,
            self._lm_alpha1,
            self._lm_d1_norm,
            self._lm_d2_norm,
            self._lm_quad_m,
            self._lm_active,
            self._lm_da_rms1,
            self.total_lm_checks,
            self.total_lm_rejects,
        ]

    @torch.no_grad()
    def update_tau_a_from_da(self, da_q: torch.Tensor) -> torch.Tensor:
        """Update action-only EMA tau_a = EMA(rms(grad_a Q)) from da_q = -(1/B)*grad_a Q.

        Leaves tau_a at 0.0 if grad_a is identically zero (e.g. zero-init KTD head before step 1)
        so the first non-zero gradient initializes tau_a instantaneously without 1e-3 lag.
        """
        grad_a_q = -float(da_q.shape[0]) * da_q
        btau_raw = grad_a_q.square().mean().clamp_min(0.0).sqrt()
        has_grad = btau_raw > 1e-6
        btau = btau_raw.clamp_min(1e-3)
        ema = float(self.args.tau_a_ema)
        next_tau = torch.where(self.tau_a <= 0.0, btau, (1.0 - ema) * self.tau_a + ema * btau).clamp_min(1e-3)
        self.tau_a.copy_(torch.where(has_grad, next_tau, self.tau_a))
        return self.tau_a

    def compile_curvature_finish(self, maybe_compile) -> None:
        # Finish step runs once per block outside CUDA graph with safe try/except eigh fallback
        del maybe_compile

    @torch.no_grad()
    def sync_damped_factors(self) -> None:
        """Sync L_B_invT, L_A_inv, B_d_inv, A_d_inv, and max_cond from eigenbasis + live lam_act."""
        sqrt_lam = self.lam_act.clamp(self.args.lam_min, self.args.lam_max).sqrt()
        max_cond = torch.ones((), device=self.device, dtype=torch.float32)
        for l, (no, ni) in enumerate(self.block_dims):
            pi_l = self._pi_vec[l, 0]
            e_B = self._eB_pad[l, :no]
            e_A = self._eA_pad[l, :ni]
            U_B = self._UB_pad[l, :no, :no]
            U_A = self._UA_pad[l, :ni, :ni]
            d_B = (e_B + pi_l * sqrt_lam).clamp_min(1e-12)
            d_A = (e_A + sqrt_lam / pi_l).clamp_min(1e-12)
            fb = U_B * d_B.rsqrt().unsqueeze(0)          # F_B @ F_B^T = B_d^{-1}
            fa = d_A.rsqrt().unsqueeze(1) * U_A.T        # F_A^T @ F_A = A_d^{-1}
            self.L_B_invT[l].copy_(fb)
            self.L_A_inv[l].copy_(fa)
            self.B_d_inv[l].copy_(fb @ fb.T)
            self.A_d_inv[l].copy_(fa.T @ fa)
            max_cond = torch.maximum(max_cond, torch.maximum(d_B[-1] / d_B[0], d_A[-1] / d_A[0]))
        self.metrics[8].copy_(max_cond)

    def compute_grad_hess_batch6(
        self,
        x_sub: torch.Tensor,
        a_sub: torch.Tensor,
        fzs_sub: torch.Tensor,
        critic: nn.Module,
        fixed_encoder: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact FP32 (grad_a, H_aa) in 1 forward + 1 1st-order bwd + 1 2nd-order bwd (CUDA-graphable)."""
        B_h = x_sub.shape[0]
        A = self.layout.act_dim
        a_rep = a_sub.detach().unsqueeze(0).expand(A, B_h, A).reshape(A * B_h, A).requires_grad_(True)
        x_rep = x_sub.unsqueeze(0).expand(A, B_h, -1).reshape(A * B_h, -1)
        fzs_rep = fzs_sub.unsqueeze(0).expand(A, B_h, -1).reshape(A * B_h, -1)
        qb = bng_mod.eval_q_bar_detached(critic, fixed_encoder, x_rep, a_rep, fzs_rep)
        (ga_rep,) = torch.autograd.grad(qb.sum(), a_rep, create_graph=True)
        diag_sel = (ga_rep.view(A, B_h, A) * self._eye_act.view(A, 1, A)).sum()
        (H_rep,) = torch.autograd.grad(diag_sel, a_rep)
        return ga_rep[:B_h].detach(), H_rep.view(A, B_h, A).transpose(0, 1).detach()

    def precompute_curvature_inputs(
        self,
        x: torch.Tensor,
        f_zs: torch.Tensor,
        critic: nn.Module,
        fixed_encoder: nn.Module,
    ) -> tuple:
        """CUDA-graph-capturable Part 1: actor activations, A_hats, SiTU derivs, and batch-6 exact H_aa."""
        B = x.shape[0]
        B_h = min(self.args.curv_batch_size, B)
        weights = self.split_flat(self.mu.detach())
        gu1, d1, gu2, d2, w3b = weights
        g1, u1 = F.linear(x, gu1).chunk(2, dim=-1)
        a1 = situ_glu(g1, u1)
        h1 = F.linear(a1, d1)
        g2, u2 = F.linear(h1, gu2).chunk(2, dim=-1)
        a2 = situ_glu(g2, u2)
        h2 = F.linear(a2, d2)
        h2_aug = torch.cat([h2, torch.ones((B, 1), device=x.device, dtype=x.dtype)], dim=-1)
        u_pre = F.linear(h2_aug, w3b)

        x_acts = (x, a1, h1, a2, h2_aug)
        A_hats = tuple((act.T @ act) * (1.0 / B) for act in x_acts)
        x_acts_sub = tuple(act[:B_h].detach() for act in x_acts)
        dg1_f, du1_f = bng_mod._situglu_derivs(g1[:B_h].detach(), u1[:B_h].detach())
        dg2_f, du2_f = bng_mod._situglu_derivs(g2[:B_h].detach(), u2[:B_h].detach())

        a_sub = u_pre[:B_h].clamp(-1.0, 1.0).detach()
        grad_a_det, H_aa = self.compute_grad_hess_batch6(x[:B_h], a_sub, f_zs[:B_h], critic, fixed_encoder)
        return (
            grad_a_det,
            H_aa,
            u_pre[:B_h].detach(),
            dg1_f,
            du1_f,
            dg2_f,
            du2_f,
            *A_hats,
            *x_acts_sub,
        )

    @torch.no_grad()
    def finish_curvature_from_precomp(
        self,
        grad_a_det: torch.Tensor,
        H_aa: torch.Tensor,
        u_sub: torch.Tensor,
        dg1_f: torch.Tensor,
        du1_f: torch.Tensor,
        dg2_f: torch.Tensor,
        du2_f: torch.Tensor,
        A_hats: tuple[torch.Tensor, ...],
        x_acts_sub: tuple[torch.Tensor, ...],
        *,
        init_tau_if_zero: bool = False,
        compute_align: bool = True,
    ) -> None:
        """Part 2: degeneracy-safe batched eigh + pullback + eigenbasis & exploration factor refresh."""
        args = self.args
        A = self.layout.act_dim
        B_h = u_sub.shape[0]
        if init_tau_if_zero:
            btau_raw = grad_a_det.square().mean().clamp_min(0.0).sqrt()
            init_mask = (self.tau_a <= 0.0) & (btau_raw > 1e-6)
            self.tau_a.copy_(torch.where(init_mask, btau_raw.clamp_min(1e-3), self.tau_a))
        tau = self.tau_a.clamp_min(1e-3)

        weights = self.split_flat(self.mu.detach())
        H_neg = -0.5 * (H_aa + H_aa.transpose(-1, -2)) / tau
        evals, evecs = _safe_batched_eigh(H_neg)
        V = evecs * evals.clamp_min(0.0).sqrt().unsqueeze(-2)
        active = (~(((u_sub >= 1.0) & (grad_a_det > 0.0)) | ((u_sub <= -1.0) & (grad_a_det < 0.0)))).to(u_sub.dtype)
        V_modes = V.permute(2, 0, 1).contiguous() * active.unsqueeze(0)

        d_blocks = self._linearized_backprop(V_modes, weights, dg1_f, du1_f, dg2_f, du2_f)
        B_hats = [(db.reshape(-1, db.shape[-1]).T @ db.reshape(-1, db.shape[-1])) * (1.0 / B_h) for db in d_blocks]

        self.curv_step += 1
        self._curv_step_t.add_(1.0)
        b2 = float(args.beta_2)
        bc2 = 1.0 - (1.0 - b2) ** self.curv_step
        self._eigh_buf.copy_(self._eigh_template)
        for l, (n_out, n_in) in enumerate(self.block_dims):
            self.A_ema[l].mul_(1.0 - b2).add_(A_hats[l], alpha=b2)
            self.B_ema[l].mul_(1.0 - b2).add_(B_hats[l], alpha=b2)
            A_l = 0.5 * (self.A_ema[l] + self.A_ema[l].T) / bc2
            B_l = 0.5 * (self.B_ema[l] + self.B_ema[l].T) / bc2
            pi_l = torch.sqrt(
                (B_l.diagonal().sum() / n_out).clamp_min(1e-8) / (A_l.diagonal().sum() / n_in).clamp_min(1e-8)
            ).clamp(1e-4, 1e4)
            self._pi_vec[l, 0].copy_(pi_l)
            self._eigh_buf[l, :n_out, :n_out].copy_(B_l)
            self._eigh_buf[5 + l, :n_in, :n_in].copy_(A_l)

        ev_all, U_all = _safe_batched_eigh(self._eigh_buf)
        nmax = self._eigh_nmax
        for l, (n_out, n_in) in enumerate(self.block_dims):
            off_B = nmax - n_out
            off_A = nmax - n_in
            self._eB_pad[l, :n_out].copy_(ev_all[l, off_B:].clamp_min(0.0))
            self._UB_pad[l, :n_out, :n_out].copy_(U_all[l, :n_out, off_B:])
            self._eA_pad[l, :n_in].copy_(ev_all[5 + l, off_A:].clamp_min(0.0))
            self._UA_pad[l, :n_in, :n_in].copy_(U_all[5 + l, :n_in, off_A:])

        self.sync_damped_factors()

        if compute_align:
            E_modes = self._eye_act.unsqueeze(1).expand(A, B_h, A) * active.unsqueeze(0)
            e_blocks = self._linearized_backprop(E_modes, weights, dg1_f, du1_f, dg2_f, du2_f)
            tr_H_Sigma = torch.zeros(B_h, device=self.device, dtype=torch.float32)
            tr_Sigma = torch.zeros(B_h, device=self.device, dtype=torch.float32)
            for l in range(5):
                q_x = (x_acts_sub[l] @ self.L_A_inv[l].T).square().sum(dim=-1)
                tr_H_Sigma.add_(q_x * (d_blocks[l] @ self.L_B_invT[l]).square().sum(dim=(0, 2)))
                tr_Sigma.add_(q_x * (e_blocks[l] @ self.L_B_invT[l]).square().sum(dim=(0, 2)))
            tr_H = V_modes.square().sum(dim=(0, 2))
            a_act_mean = active.sum(dim=-1).mean().clamp_min(1.0)
            iso_cost = (tr_Sigma.mean() / a_act_mean) * tr_H.mean()
            self.metrics[0].copy_(tr_H_Sigma.mean() / iso_cost.clamp_min(1e-12))

    def update_curvature(
        self,
        x: torch.Tensor,
        f_zs: torch.Tensor,
        critic: nn.Module,
        fixed_encoder: nn.Module,
        *,
        init_tau_if_zero: bool = False,
        compute_align: bool = True,
    ) -> None:
        with torch.enable_grad():
            pre = self.precompute_curvature_inputs(x, f_zs, critic, fixed_encoder)
        self.finish_curvature_from_precomp(
            pre[0], pre[1], pre[2], pre[3], pre[4], pre[5], pre[6],
            pre[7:12], pre[12:17],
            init_tau_if_zero=init_tau_if_zero,
            compute_align=compute_align,
        )

    @torch.no_grad()
    def compute_max_cond(self) -> torch.Tensor:
        self.sync_damped_factors()
        return self.metrics[8]

    @torch.no_grad()
    def apply_mean_step(
        self,
        grad_flat: torch.Tensor,
        x: torch.Tensor | None = None,
        a_0: torch.Tensor | None = None,
    ) -> None:
        """CUDA-graphable & torch.compile-safe batched 4-bmm LR-free LM natural step (ZERO lr_act)."""
        args = self.args
        self.actor_step.add_(1)
        t_f = self.actor_step.to(torch.float32)
        tau = self.tau_a.clamp_min(1e-3)
        inv_tau = 1.0 / tau
        lam = self.lam_act.clamp(args.lam_min, args.lam_max)
        sqrt_lam = lam.sqrt()

        # Ascent gradient g_pos = -grad_flat (grad_theta(+Q_obj)) padded to [5, max_no, max_ni]
        g_pos_blocks = self.split_flat(-grad_flat)
        g_sc_pad = torch.stack(
            [
                F.pad(g_pos_blocks[l] * inv_tau, (0, self._max_ni - ni, 0, self._max_no - no))
                for l, (no, ni) in enumerate(self.block_dims)
            ],
            dim=0,
        )

        # Dimensionless first-moment EMA on g_pos / tau_a (exact Q -> c*Q + b invariance)
        b1 = float(args.actor_beta1)
        if b1 > 0.0:
            bc1 = (1.0 - torch.exp(t_f * math.log(b1))).clamp_min(1e-8)
            self._m_pad.mul_(b1).add_(g_sc_pad, alpha=(1.0 - b1))
            m_hat_pad = self._m_pad / bc1
        else:
            m_hat_pad = g_sc_pad

        # Batched 4-bmm eigenbasis solve against live H_LM(lam) at eta=1.0
        M_eig = torch.bmm(torch.bmm(self._UB_pad.mT, m_hat_pad), self._UA_pad)
        d_B = self._eB_pad + self._pi_vec * sqrt_lam
        d_A = self._eA_pad + sqrt_lam / self._pi_vec
        denom = (d_B.unsqueeze(2) * d_A.unsqueeze(1)).clamp_min(1e-12)
        D_eig = (M_eig / denom) * self._mask_pad
        D_raw_pad = torch.bmm(torch.bmm(self._UB_pad, D_eig), self._UA_pad.mT)

        # Per-block quadratic forms (dimensionless tau_a units, zero extra matmuls)
        q_l = (M_eig * D_eig).sum(dim=(1, 2)).clamp_min(0.0)
        c_l = (
            D_eig.square() * (self._eB_pad.unsqueeze(2) * self._eA_pad.unsqueeze(1))
        ).sum(dim=(1, 2)).clamp_min(0.0)
        sum_q = q_l.sum()
        l_eff = (q_l.clamp_min(1e-18).sqrt().sum().square() / sum_q.clamp_min(1e-12)).clamp(1.0, 5.0)

        if args.cross_layer_norm:
            layer_scale = 1.0 / l_eff
            d2_norm = (layer_scale * c_l.clamp_min(1e-18).sqrt().sum()).square()
        else:
            layer_scale = self._t_one
            d2_norm = c_l.sum()

        d_blocks = [D_raw_pad[l, :no, :ni] for l, (no, ni) in enumerate(self.block_dims)]
        d_flat = self.pack_flat(d_blocks) * layer_scale
        quad_m = sum_q * layer_scale
        d1_norm = (g_sc_pad * D_raw_pad).sum() * layer_scale

        # True eta=1.0 trust-region step (ZERO lr_act!)
        active = (self.actor_step > args.curvature_warmup_steps) & (quad_m > 1e-12)
        active_f = active.to(torch.float32)
        alpha_tr = torch.sqrt(2.0 * float(args.delta_tr) / quad_m.clamp_min(1e-12)).clamp_max(1.0)
        alpha_0 = alpha_tr * active_f

        mu_cur = self.mu.detach()
        if args.delta_a > 0.0 and x is not None and a_0 is not None:
            a_probe = self.layout.forward_single(x, mu_cur + alpha_0 * d_flat, "proj_box")
            da_rms_probe = (a_probe - a_0).square().mean().clamp_min(1e-12).sqrt()
            scale_a = (float(args.delta_a) / da_rms_probe).clamp_max(1.0)
            alpha_1 = alpha_0 * scale_a
            da_rms_1 = da_rms_probe * scale_a
        else:
            alpha_1 = alpha_0
            da_rms_1 = self._t_zero

        # Snapshot pre-step state for exact once-per-block LM verification
        self._lm_mu_pre.copy_(mu_cur)
        self._lm_d_flat.copy_(d_flat)
        self._lm_alpha1.copy_(alpha_1)
        self._lm_d1_norm.copy_(d1_norm)
        self._lm_d2_norm.copy_(d2_norm)
        self._lm_quad_m.copy_(quad_m)
        self._lm_active.copy_(active)
        self._lm_da_rms1.copy_(da_rms_1)

        # Apply eta=1.0 LR-free natural step
        self.mu.add_(d_flat * alpha_1)
        self.metrics[1].copy_(quad_m.clamp_min(0.0).sqrt())
        self.metrics[3].copy_(alpha_1)
        self.metrics[4].copy_(da_rms_1)
        self.metrics[9].copy_(l_eff)

    @torch.no_grad()
    def verify_block_lm(
        self,
        x: torch.Tensor,
        eval_obj_batch_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        """Exact once-per-block LM gain ratio rho_lm = actual_dQ / pred_dQ + backtrack + adapt lam_act.

        Args:
            x: [B, S] probe batch from the final actor step of the block.
            eval_obj_batch_fn: callable taking actions [N*B, A] -> objective tensor [N] (mean per candidate).
        """
        args = self.args
        active = self._lm_active
        alpha_1 = self._lm_alpha1
        tau = self.tau_a.clamp_min(1e-3)
        inv_tau = 1.0 / tau
        mu_pre = self._lm_mu_pre
        d_flat = self._lm_d_flat

        # 1 batched no-grad critic eval for [a_0, a_1] on identical critic & encoder snapshot
        a_0 = self.layout.forward_single(x, mu_pre, "proj_box")
        a_1 = self.layout.forward_single(x, mu_pre + alpha_1 * d_flat, "proj_box")
        q_pair = eval_obj_batch_fn(torch.cat([a_0, a_1], dim=0))
        q_0, q_1 = q_pair[0], q_pair[1]
        da_rms_1 = (a_1 - a_0).square().mean().clamp_min(1e-12).sqrt()

        delta_q_1 = q_1 - q_0
        delta_q_1_norm = delta_q_1 * inv_tau
        d1_for_m = torch.where(self._lm_d1_norm > 0.0, self._lm_d1_norm, self._lm_quad_m).clamp_min(0.0)
        delta_m_1_norm = torch.maximum(
            alpha_1 * d1_for_m - 0.5 * alpha_1 * alpha_1 * self._lm_d2_norm,
            0.25 * alpha_1 * d1_for_m,
        )
        rho_1 = delta_q_1_norm / delta_m_1_norm.clamp_min(1e-8)

        # Exact 2-point parabolic backtrack candidate along ray d (evaluated on overshoot or low rho)
        d1_pos = self._lm_d1_norm.clamp_min(0.0)
        denom_norm = (alpha_1 * d1_pos - delta_q_1_norm).clamp_min(1e-8)
        alpha_2 = torch.minimum((0.5 * alpha_1 * alpha_1 * d1_pos / denom_norm).clamp_min(0.0), 0.5 * alpha_1)
        a_2 = self.layout.forward_single(x, mu_pre + alpha_2 * d_flat, "proj_box")
        da_rms_2 = (a_2 - a_0).square().mean().clamp_min(1e-12).sqrt()
        q_2 = eval_obj_batch_fn(a_2)[0]
        delta_q_2 = q_2 - q_0

        use_c1 = active & (delta_q_1 > 0.0) & (~((rho_1 < 0.25) & (delta_q_2 > delta_q_1)))
        use_c2 = active & (~use_c1) & (delta_q_2 > 0.0)
        alpha_eff = torch.where(use_c1, alpha_1, torch.where(use_c2, alpha_2, self._t_zero))
        da_rms_eff = torch.where(use_c1, da_rms_1, torch.where(use_c2, da_rms_2, self._t_zero))
        delta_q_eff = torch.where(use_c1, delta_q_1, torch.where(use_c2, delta_q_2, self._t_zero))
        rejected = active & (~use_c1) & (~use_c2)

        # Correct mu cleanly from mu_1 -> mu_pre + alpha_eff * d_flat (exact no-op when use_c1 is True)
        self.mu.copy_(torch.where(active, mu_pre + alpha_eff * d_flat, self.mu))

        if float(args.actor_beta1) > 0.0:
            self._m_pad.mul_(torch.where(rejected, self._t_half, self._t_one))

        # Dual-Lagrange-multiplier LM damping update (strictly gated on active steps, zero H2D copies):
        # Never decrease lam when trust region / delta_a is binding (alpha_1 < 0.99); increase lam
        # when either the quadratic model is poor (rho_1 < 0.25) or trust region is binding (quad_m > 2*delta_tr).
        tr_binding = self._lm_quad_m > (2.0 * float(args.delta_tr))
        lam_mult_active = torch.where(
            delta_q_1 <= 0.0,
            self._t_lam_inc_rej,
            torch.where(
                (rho_1 < 0.25) | tr_binding,
                self._t_lam_inc_low,
                torch.where((rho_1 > 0.75) & (alpha_1 >= 0.99), self._t_lam_dec_high, self._t_one),
            ),
        )
        lam_mult = torch.where(active, lam_mult_active, self._t_one)
        self.lam_act.copy_((self.lam_act * lam_mult).clamp(args.lam_min, args.lam_max))

        active_f = active.to(torch.float32)
        rej_f = rejected.to(torch.float32)
        self.total_lm_checks.add_(active_f)
        self.total_lm_rejects.add_(rej_f)
        self.metrics[2].copy_(torch.where(active, rho_1.clamp(-10.0, 10.0), self.metrics[2]))
        self.metrics[3].copy_(alpha_eff)
        self.metrics[4].copy_(da_rms_eff)
        self.metrics[5].copy_(torch.where(active, 0.90 * self.metrics[5] + 0.10 * rej_f, self.metrics[5]))
        self.metrics[6].copy_(delta_q_eff)
        self.metrics[7].copy_(delta_m_1_norm * tau)


# ---------------------------------------------------------------------------
# Unified Host Policy (actor_bng | ktd_ift_ts | gauss — live lam_act sync)
# ---------------------------------------------------------------------------


class LRFreeHostPolicy(ktd_mod.KTDHostPolicy):
    """Host mirror keeping actor_bng / ktd_ift_ts synced with live adaptive lam_act + wide c_exp."""

    @torch.no_grad()
    def refresh(self) -> None:
        if self.explore_mode in ("actor_bng", "ktd_ift_ts"):
            self.bng.sync_damped_factors()
        super().refresh()

    def calibrate_on_probe(self, x_probe_np: np.ndarray) -> None:
        if self.explore_mode != "actor_bng" or self.target_act_std <= 0.0 or self.num_envs <= 1:
            return
        a_mu = self.forward_single(x_probe_np, self.mu_np)
        n_iters = 3 if not self._did_initial_cal else 2
        for it in range(n_iters):
            sq = sum(
                float(np.mean((self.forward_single(x_probe_np, self.w_env[e]) - a_mu) ** 2))
                for e in range(1, self.num_envs)
            )
            pred_std = math.sqrt(max(sq / (self.num_envs - 1), 1e-12))
            if pred_std <= 1e-6:
                break
            far = (
                (not self._did_initial_cal)
                or (pred_std > 1.35 * self.target_act_std)
                or (pred_std < 0.70 * self.target_act_std)
            )
            if it > 0 and not far:
                break
            rate = 1.0 if far else 0.5
            self.c_exp = float(np.clip(self.c_exp * ((self.target_act_std / pred_std) ** rate), 1e-3, 1e3))
            self._rebuild_w_env()
        self._did_initial_cal = True


# ---------------------------------------------------------------------------
# Engine 1: LR-Free LM Actor on NoTargetLagAgent (Polyak 0.05 / bng_v4)
# ---------------------------------------------------------------------------


class LRFreePolyakAgent(ntl_mod.NoTargetLagAgent):
    """NoTargetLagAgent (`PreRMSNormResSiTUGLUCritic` + Polyak) with LR-free LM actor."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        if args.explore_mode == "ktd_ift_ts":
            raise ValueError("--explore-mode ktd_ift_ts requires --critic-mode ktd")
        orig_opt = preln_mod.FastActorHAABNGOptimizer
        preln_mod.FastActorHAABNGOptimizer = FastLRFreeActorHAABNGOptimizer
        try:
            super().__init__(raw_obs_dim, act_dim, args, device)
        finally:
            preln_mod.FastActorHAABNGOptimizer = orig_opt

    def make_host_policy(self, num_envs: int) -> LRFreeHostPolicy:
        return LRFreeHostPolicy(self, num_envs)

    def can_sample_ift_ts(self) -> bool:
        return False

    def pop_epistemic_metrics(self) -> dict[str, float]:
        return {}

    def _fast_actor_step_fn(
        self, x: torch.Tensor, a_rep: torch.Tensor, f_zs: torch.Tensor, f_zsa: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        args = self.args
        B = x.shape[0]
        fe = self.fixed_encoder
        use_amp = bool(self._critic_has_amp)

        a_0 = self.layout.forward_single(x, self.mu, "proj_box")
        a_leaf = a_0.detach().requires_grad_(True)
        if use_amp:
            with torch.autocast("cuda", dtype=torch.float16):
                zh = F.elu(F.linear(torch.cat([f_zs, a_leaf], dim=-1), fe.zsa1.weight.detach(), fe.zsa1.bias.detach()))
                zh = F.elu(F.linear(zh, fe.zsa2.weight.detach(), fe.zsa2.bias.detach()))
                zsa_0 = F.linear(zh, fe.zsa3.weight.detach(), fe.zsa3.bias.detach())
            q_0 = self.critic.forward_detached_amp(x, a_leaf, zsa_0.float(), f_zs)
        else:
            zh = F.elu(F.linear(torch.cat([f_zs, a_leaf], dim=-1), fe.zsa1.weight.detach(), fe.zsa1.bias.detach()))
            zh = F.elu(F.linear(zh, fe.zsa2.weight.detach(), fe.zsa2.bias.detach()))
            zsa_0 = F.linear(zh, fe.zsa3.weight.detach(), fe.zsa3.bias.detach())
            q_0 = self.critic.forward_detached_weights(x, a_leaf, zsa_0, f_zs)

        q_obj = q_0.min(dim=1).values if args.grad_obj == "q_min" else q_0.mean(dim=1)
        loss_q = -q_obj.mean()
        (da_sum,) = torch.autograd.grad(-q_obj.sum(), (a_leaf,))
        da_q = da_sum * (1.0 / B)

        self.bng.update_tau_a_from_da(da_q)
        if args.nonlocal_pull:
            with torch.no_grad():
                q_rep = (
                    self.critic.forward_detached_amp(x, a_rep, f_zsa, f_zs)
                    if use_amp
                    else self.critic.forward_detached_weights(x, a_rep, f_zsa, f_zs)
                )
                da_nl, new_tau, loss_nl, jf, wm, gr = compute_nonlocal_pull_terms(
                    q_rep.min(dim=1).values, q_0.mean(dim=1).detach(), a_0.detach(), a_rep, da_q, self.tau_a,
                    beta_awr=args.beta_awr, lambda_nl=args.lambda_nl, w_max=args.w_max, tau_a_ema=args.tau_a_ema,
                )
                self.tau_a.copy_(new_tau)
                da_total = da_q + da_nl
                act_loss = loss_q.detach() + loss_nl
        else:
            da_total = da_q
            act_loss = loss_q.detach()
            jf = wm = gr = torch.zeros((), device=self.device, dtype=torch.float32)

        (g_flat,) = torch.autograd.grad(a_0, (self.mu,), grad_outputs=(da_total,))
        self.bng.apply_mean_step(g_flat, x, a_0.detach())
        return act_loss, jf, wm, gr

    @torch.no_grad()
    def _eval_lm_probe_batch(self, a_cat: torch.Tensor) -> torch.Tensor:
        B = self._curv_x.shape[0]
        n = a_cat.shape[0] // B
        x_cat = self._curv_x.repeat(n, 1)
        fzs_cat = self._curv_fzs.repeat(n, 1)
        use_amp = bool(self._critic_has_amp)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            zsa_cat = self.fixed_encoder.zsa(fzs_cat, a_cat)
        q_cat = (
            self.critic.forward_detached_amp(x_cat, a_cat, zsa_cat.float(), fzs_cat)
            if use_amp
            else self.critic.forward_detached_weights(x_cat, a_cat, zsa_cat.float(), fzs_cat)
        )
        q_min = q_cat.min(dim=1).values
        return q_min.view(n, B).mean(dim=1)

    def run_updates(self, num_updates: int) -> None:
        if self.bng.curv_step == 0 and self.replay.size >= self.args.batch_size:
            with torch.no_grad():
                s_raw = self.replay.split(self.replay.sample_graph_safe(self.args.batch_size)[1])[0]
                x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
                f_zs = self.fixed_encoder.zs(x)
            self.bng.update_curvature(x, f_zs, self.critic, self.fixed_encoder, init_tau_if_zero=True)

        remaining = int(num_updates)
        is_hard = self.args.target_mode == "hard_legacy"
        sync_rate = int(self.args.target_update_rate) if is_hard else int(self.args.max_prio_refresh_rate)
        pf = self.args.policy_freq
        bs = self.graph_block_size

        while remaining > 0:
            until_sync = (sync_rate - (self.training_steps % sync_rate)) if sync_rate > 0 else remaining
            if bs > 1 and remaining >= bs and until_sync >= bs and (self.training_steps % pf == 0):
                self._replay_graph(self._graphs[2]) if self._graphs is not None else self._step_block()
                self.bng.verify_block_lm(self._curv_x, self._eval_lm_probe_batch)
                self.bng.finish_curvature_from_precomp(
                    self._cg_grad_a, self._cg_H_aa, self._cg_u_sub,
                    self._cg_dg1, self._cg_du1, self._cg_dg2, self._cg_du2,
                    tuple(self._cg_A_hats), tuple(self._cg_x_acts_sub),
                    compute_align=(remaining <= bs),
                )
                self.training_steps += bs
                remaining -= bs
            else:
                self.training_steps += 1
                do_actor = (self.training_steps % pf == 0)
                if self._graphs is not None:
                    self._replay_graph(self._graphs[int(do_actor)])
                else:
                    (self._step_both if do_actor else self._step_critic)()
                if do_actor:
                    self._single_actor_since_curv += 1
                    if self._single_actor_since_curv >= self.args.curv_freq:
                        self.bng.verify_block_lm(self._curv_x, self._eval_lm_probe_batch)
                        self.bng.update_curvature(self._curv_x, self._curv_fzs, self.critic, self.fixed_encoder)
                        self._single_actor_since_curv = 0
                remaining -= 1

            if sync_rate > 0 and self.training_steps % sync_rate == 0:
                if is_hard:
                    self.hard_update()
                else:
                    self.refresh_max_priority()


# ---------------------------------------------------------------------------
# Engine 2: LR-Free LM Actor + 1-Pass LCB + Epistemic Weighting on KTD (bng_v5)
# ---------------------------------------------------------------------------


def compute_1pass_ktd_actor_objective(
    critic: ktd_mod.KTDPreRMSNormCritic,
    fixed_encoder: nn.Module,
    x: torch.Tensor,
    a_leaf: torch.Tensor,
    f_zs: torch.Tensor,
    L_vis_inv_f32: torch.Tensor,
    R_t_f32: torch.Tensor,
    *,
    b_scale: float = 1.0,
    grad_obj: str = "q_min",
    beta_lcb: float = 0.10,
    epi_weight: bool = True,
    use_amp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass differentiable KTD actor objective: Q_base - beta_lcb * sigma_Q + epistemic w_b.

    Returns (obj_vec [B], q_twin [B, 2], sigma_q [B], w_raw_mean [()], w_norm [B]).
    Strictly 1 forward pass through fixed_encoder.zsa and critic.forward_features; exact c-equivariant.
    """
    B = x.shape[0]
    fe = fixed_encoder
    if use_amp:
        with torch.autocast("cuda", dtype=torch.float16):
            zh = F.elu(F.linear(torch.cat([f_zs, a_leaf], dim=-1), fe.zsa1.weight.detach(), fe.zsa1.bias.detach()))
            zh = F.elu(F.linear(zh, fe.zsa2.weight.detach(), fe.zsa2.bias.detach()))
            zsa_0 = F.linear(zh, fe.zsa3.weight.detach(), fe.zsa3.bias.detach())
        phi_0 = critic.forward_features(x, a_leaf, zsa_0.float(), f_zs, amp=True, detached=True)
    else:
        zh = F.elu(F.linear(torch.cat([f_zs, a_leaf], dim=-1), fe.zsa1.weight.detach(), fe.zsa1.bias.detach()))
        zh = F.elu(F.linear(zh, fe.zsa2.weight.detach(), fe.zsa2.bias.detach()))
        zsa_0 = F.linear(zh, fe.zsa3.weight.detach(), fe.zsa3.bias.detach())
        phi_0 = critic.forward_features(x, a_leaf, zsa_0, f_zs, amp=False, detached=True)

    q_twin = critic.readout(phi_0, detached=True)
    q_base = q_twin.min(dim=1).values if grad_obj == "q_min" else q_twin.mean(dim=1)

    # Exact 1-pass differentiable sigma_Q(s, a) = sqrt(R_t * f^T M_vis^{-1} f) via 1 bmm
    dt = phi_0.dtype
    b_col = torch.full((2, B, 1), float(b_scale), device=x.device, dtype=dt)
    f_aug = torch.cat([phi_0, b_col], dim=-1)          # [2, B, D+1]
    Y = torch.bmm(f_aug, L_vis_inv_f32.to(dt).mT)      # [2, B, D+1]
    v_k = Y.square().sum(dim=-1)                       # [2, B]
    r_pos = R_t_f32.to(dt).clamp_min(0.0)
    var_k = r_pos.unsqueeze(-1) * v_k
    sig_k = (var_k + 1e-12 * r_pos.unsqueeze(-1) + 1e-36).sqrt()
    sigma_q = 0.5 * (sig_k[0] + sig_k[1])

    if epi_weight:
        r_mean = r_pos.mean()
        ratio_sq = torch.where(
            r_mean > 1e-24,
            sigma_q.detach().square() / r_mean.clamp_min(1e-24),
            torch.zeros_like(sigma_q),
        )
        w_raw = 1.0 / (1.0 + ratio_sq)
        w_raw_mean = w_raw.mean()
        w_norm = w_raw / w_raw_mean.clamp_min(1e-12)
    else:
        w_raw_mean = torch.ones((), device=x.device, dtype=dt)
        w_norm = torch.ones_like(sigma_q)

    lcb_val = (q_base - float(beta_lcb) * sigma_q) if beta_lcb > 0.0 else q_base
    obj_vec = w_norm * lcb_val
    return obj_vec, q_twin, sigma_q, w_raw_mean, w_norm


class LRFreeKTDAgent(ktd_mod.KTDReadoutAgent):
    """KTDReadoutAgent with LR-free LM actor + 1-pass LCB braking + per-state epistemic weighting."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        orig_opt = ktd_mod.FastActorHAABNGOptimizer
        ktd_mod.FastActorHAABNGOptimizer = FastLRFreeActorHAABNGOptimizer
        try:
            super().__init__(raw_obs_dim, act_dim, args, device)
        finally:
            ktd_mod.FastActorHAABNGOptimizer = orig_opt

    def make_host_policy(self, num_envs: int) -> LRFreeHostPolicy:
        return LRFreeHostPolicy(self, num_envs)

    def _init_engine(self, maybe_compile) -> None:
        want_graphs = self.args.use_cuda_graphs
        self.args.use_cuda_graphs = False
        super()._init_engine(maybe_compile)
        self.args.use_cuda_graphs = want_graphs

        f32 = dict(device=self.device, dtype=torch.float32)
        fdim = self.ktd.fdim
        self._eye_fdim_f32 = torch.eye(fdim, **f32).unsqueeze(0).expand(2, -1, -1).contiguous()
        self._st_L_vis_inv = torch.eye(fdim, **f32).unsqueeze(0).repeat(2, 1, 1).contiguous()
        self._st_R_t = torch.zeros(2, **f32)
        self._lm_w_norm = torch.ones(self.args.batch_size, **f32)
        self.actor_sigma_q = torch.zeros((), **f32)
        self.actor_w_eff = torch.ones((), **f32)
        self._sync_ktd_vis_inv(full_inv=True)

        # Recompile actor step now that _st_L_vis_inv & _st_R_t exist, then capture CUDA graphs ONCE
        self._actor_step_fn_c = maybe_compile(self._fast_actor_step_fn)
        self._gfn_trunk_actor = self._make_trunk_actor_graph_fn(update_actor=True)

        if want_graphs:
            custom_objs = [self.encoder_opt] if self.use_triton_encoder else []
            torch_opts = [] if self.use_triton_encoder else [self.encoder_optimizer]
            state_tensors = [
                self.replay.priority, self.replay.max_priority,
                self.running_max, self.running_min, self.tau_a, self.metrics,
                self._blk_ind, self._blk_x, self._blk_a, self._blk_fzs, self._blk_fzsa,
                self._blk_r, self._blk_nd, self._blk_xn, self._blk_an, self._blk_fzsn, self._blk_fzsan,
                self._st_ind, self._st_x, self._st_a, self._st_fzs, self._st_fzsa,
                self._st_xn, self._st_an, self._st_fzsn, self._st_fzsan,
                self._st_phi_cur, self._st_phi_nxt, self._st_w_phi_n, self._st_b_n,
                self._st_y_n, self._st_W_b, self._st_lr_scale, self._st_td_abs,
                self._st_L_vis_inv, self._st_R_t, self._lm_w_norm, self.actor_sigma_q, self.actor_w_eff,
                self._curv_x, self._curv_fzs,
                self._cg_grad_a, self._cg_H_aa, self._cg_u_sub,
                self._cg_dg1, self._cg_du1, self._cg_dg2, self._cg_du2,
                *self._cg_A_hats, *self._cg_x_acts_sub,
                *self.ktd.trunk_state_tensors(),
                *list(self.critic_target.parameters()),
                *self.bng.state_tensors(),
            ]
            step_fns = [
                self._gfn_blk_pre,
                self._gfn_feat_pair,
                self._gfn_trunk_only,
                self._gfn_trunk_actor,
                self._gfn_curv1,
            ]
            self._graphs = _capture_hybrid_graphs(step_fns, custom_objs, torch_opts, state_tensors, warmup=3)
            self._replay_window = ReplayWindow(depth=2) if torch.version.hip else None
        else:
            self._graphs = None
            self._replay_window = None

    @torch.no_grad()
    def _sync_ktd_vis_inv(self, *, full_inv: bool = True) -> None:
        """Fast FP32 inverse of lower-triangular L_vis (cond<=98 -> ~1e-5 precision, 64x faster than FP64)."""
        self._st_R_t.copy_(self.ktd.R_t.float())
        if full_inv:
            L_inv = torch.linalg.solve_triangular(self.ktd.L_vis.float(), self._eye_fdim_f32, upper=False)
            self._st_L_vis_inv.copy_(L_inv)

    def _fast_actor_step_fn(self, x, a_rep, f_zs, f_zsa):
        args = self.args
        B = x.shape[0]
        use_amp = bool(args.critic_amp_fp16)

        a_0 = self.layout.forward_single(x, self.mu, "proj_box")
        a_leaf = a_0.detach().requires_grad_(True)
        obj_vec, q_0, sigma_q, w_raw_mean, w_norm = compute_1pass_ktd_actor_objective(
            self.critic, self.fixed_encoder, x, a_leaf, f_zs,
            self._st_L_vis_inv, self._st_R_t,
            b_scale=args.ktd_b_scale,
            grad_obj=args.grad_obj,
            beta_lcb=args.actor_beta_lcb,
            epi_weight=args.actor_epi_weight,
            use_amp=use_amp,
        )
        loss_q = -obj_vec.mean()
        (da_sum,) = torch.autograd.grad(-obj_vec.sum(), (a_leaf,))
        da_q = da_sum * (1.0 / B)

        self._lm_w_norm.copy_(w_norm.detach())
        self.actor_sigma_q.copy_(sigma_q.detach().mean())
        self.actor_w_eff.copy_(w_raw_mean.detach())
        self.bng.update_tau_a_from_da(da_q)
        if args.nonlocal_pull:
            with torch.no_grad():
                q_rep = (
                    self.critic.forward_detached_amp(x, a_rep, f_zsa, f_zs)
                    if use_amp
                    else self.critic.forward_detached_weights(x, a_rep, f_zsa, f_zs)
                )
                da_nl, new_tau, loss_nl, jf, wm, gr = compute_nonlocal_pull_terms(
                    q_rep.min(dim=1).values, q_0.mean(dim=1).detach(), a_0.detach(), a_rep, da_q, self.tau_a,
                    beta_awr=args.beta_awr, lambda_nl=args.lambda_nl, w_max=args.w_max, tau_a_ema=args.tau_a_ema,
                )
                self.tau_a.copy_(new_tau)
                da_total = da_q + da_nl
                act_loss = loss_q.detach() + loss_nl
        else:
            da_total = da_q
            act_loss = loss_q.detach()
            jf = wm = gr = torch.zeros((), device=self.device, dtype=torch.float32)

        (g_flat,) = torch.autograd.grad(a_0, (self.mu,), grad_outputs=(da_total,))
        self.bng.apply_mean_step(g_flat, x, a_0.detach())
        return act_loss, jf, wm, gr

    def _run_slice_step(self, sl: slice, do_actor: bool) -> None:
        with torch.no_grad():
            self._st_ind.copy_(self._blk_ind[sl])
            self._st_x.copy_(self._blk_x[sl])
            self._st_a.copy_(self._blk_a[sl])
            self._st_fzs.copy_(self._blk_fzs[sl])
            self._st_fzsa.copy_(self._blk_fzsa[sl])
            self._st_xn.copy_(self._blk_xn[sl])
            self._st_an.copy_(self._blk_an[sl])
            self._st_fzsn.copy_(self._blk_fzsn[sl])
            self._st_fzsan.copy_(self._blk_fzsan[sl])

        self._replay_graph(self._graphs[1]) if self._graphs is not None else self._gfn_feat_pair()

        w_phi_n, b_n, y_n, W_b, lr_scale, q_mean, td_abs = self.ktd.readout_step_from_features(
            self._st_phi_cur, self._st_phi_nxt, self._blk_r[sl], self._blk_nd[sl], gamma=self.args.gamma
        )
        with torch.no_grad():
            self._st_w_phi_n.copy_(w_phi_n)
            self._st_b_n.copy_(b_n)
            self._st_y_n.copy_(y_n)
            self._st_W_b.copy_(W_b)
            self._st_lr_scale.copy_(lr_scale)
            self._st_td_abs.copy_(td_abs)
            self.metrics[2].copy_(q_mean)
            self.metrics[3].copy_(td_abs.mean())
            if do_actor:
                # Refresh R_t every actor step (2 floats); refresh 257x257 FP32 L_vis^{-1} on early steps or block boundary
                self._sync_ktd_vis_inv(full_inv=(self.ktd.step_count <= 4))

        if self._graphs is not None:
            self._replay_graph(self._graphs[3 if do_actor else 2])
        else:
            (self._gfn_trunk_actor if do_actor else self._gfn_trunk_only)()

    @torch.no_grad()
    def _eval_lm_probe_batch(self, a_cat: torch.Tensor) -> torch.Tensor:
        args = self.args
        B = self._curv_x.shape[0]
        n = a_cat.shape[0] // B
        x_cat = self._curv_x.repeat(n, 1)
        fzs_cat = self._curv_fzs.repeat(n, 1)
        # Evaluate with identical frozen per-state weights _lm_w_norm used in the actor gradient!
        lcb_cat, *_ = compute_1pass_ktd_actor_objective(
            self.critic, self.fixed_encoder, x_cat, a_cat, fzs_cat,
            self._st_L_vis_inv, self._st_R_t,
            b_scale=args.ktd_b_scale,
            grad_obj=args.grad_obj,
            beta_lcb=args.actor_beta_lcb,
            epi_weight=False,
            use_amp=bool(args.critic_amp_fp16),
        )
        w = self._lm_w_norm.view(1, B) if args.actor_epi_weight else 1.0
        return (lcb_cat.view(n, B) * w).mean(dim=1)

    def run_updates(self, num_updates: int) -> None:
        if self.bng.curv_step == 0 and self.replay.size >= self.args.batch_size:
            with torch.no_grad():
                s_raw = self.replay.split(self.replay.sample_graph_safe(self.args.batch_size)[1])[0]
                x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
                f_zs = self.fixed_encoder.zs(x)
            self.bng.update_curvature(x, f_zs, self.critic, self.fixed_encoder, init_tau_if_zero=True)

        remaining = int(num_updates)
        rate = self.args.target_update_rate
        pf = self.args.policy_freq
        bs = self.graph_block_size
        B = self.args.batch_size

        while remaining > 0:
            until_hard = rate - (self.training_steps % rate)
            n_run = min(bs, remaining, until_hard)
            if n_run == bs:
                self._replay_graph(self._graphs[0]) if self._graphs is not None else self._gfn_blk_pre()
                for i in range(bs):
                    self.training_steps += 1
                    do_actor = (self.training_steps % pf == 0)
                    self._run_slice_step(slice(i * B, (i + 1) * B), do_actor)
                self._sync_ktd_vis_inv(full_inv=True)
                self.bng.verify_block_lm(self._curv_x, self._eval_lm_probe_batch)
                self._replay_graph(self._graphs[4]) if self._graphs is not None else self._gfn_curv1()
                self.bng.finish_curvature_from_precomp(
                    self._cg_grad_a, self._cg_H_aa, self._cg_u_sub,
                    self._cg_dg1, self._cg_du1, self._cg_dg2, self._cg_du2,
                    tuple(self._cg_A_hats), tuple(self._cg_x_acts_sub),
                    compute_align=(remaining <= bs),
                )
                remaining -= bs
            else:
                for _ in range(n_run):
                    ind, batch = self.replay.sample_graph_safe(B)
                    s_raw, a, s_next_raw, r, nd, next_a, has_na = self.replay.split(batch)
                    n1, n2 = self._draw_noises(B)
                    with torch.no_grad():
                        oano, x, a_c, fzs, fzsa, r_v, nd_v, xn, an, fzsn, fzsan, rmax_frac = self._ktd_precompute_fn_c(
                            s_raw, a, s_next_raw, r, nd, next_a, has_na, n1, n2
                        )
                        sl0 = slice(0, B)
                        self._blk_ind[sl0].copy_(ind)
                        self._blk_x[sl0].copy_(x)
                        self._blk_a[sl0].copy_(a_c)
                        self._blk_fzs[sl0].copy_(fzs)
                        self._blk_fzsa[sl0].copy_(fzsa)
                        self._blk_r[sl0].copy_(r_v)
                        self._blk_nd[sl0].copy_(nd_v)
                        self._blk_xn[sl0].copy_(xn)
                        self._blk_an[sl0].copy_(an)
                        self._blk_fzsn[sl0].copy_(fzsn)
                        self._blk_fzsan[sl0].copy_(fzsan)
                        self.metrics[8].copy_(rmax_frac)
                    if self.use_triton_encoder:
                        with torch.no_grad():
                            self._run_enc_step_triton(oano, 1, log_loss=True)
                            self.encoder_opt.advance_step(1)
                    else:
                        self.encoder_optimizer.zero_grad(set_to_none=False)
                        enc_loss = self._encoder_loss_compiled(x, a_c, xn)
                        enc_loss.backward()
                        self.encoder_optimizer.step()
                        self.metrics[0].copy_(enc_loss.detach())
                    self.training_steps += 1
                    do_actor = (self.training_steps % pf == 0)
                    self._run_slice_step(sl0, do_actor)
                    if do_actor:
                        self._single_actor_since_curv += 1
                        if self._single_actor_since_curv >= self.args.curv_freq:
                            self._sync_ktd_vis_inv(full_inv=True)
                            self.bng.verify_block_lm(self._curv_x, self._eval_lm_probe_batch)
                            self.bng.update_curvature(self._curv_x, self._curv_fzs, self.critic, self.fixed_encoder)
                            self._single_actor_since_curv = 0
                remaining -= n_run

            if self.training_steps % rate == 0:
                self.hard_update()


# ---------------------------------------------------------------------------
# Unified Streaming Trainer (polyak & ktd)
# ---------------------------------------------------------------------------


def make_agent(raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
    if args.critic_mode == "polyak":
        return LRFreePolyakAgent(raw_obs_dim, act_dim, args, device)
    if args.critic_mode == "ktd":
        return LRFreeKTDAgent(raw_obs_dim, act_dim, args, device)
    raise ValueError(f"unknown critic_mode: {args.critic_mode!r}")


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for bng_lrfree_v1")
    device = torch.device("cuda")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir))
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

    stopping, old_handlers = {"signal": None}, {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            old_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda s, _f: stopping.__setitem__("signal", s))
        except ValueError:
            pass

    summary: dict = {"run_dir": str(run_dir), "eval_returns": [], "checkpoints": []}
    with ExitStack() as resources:
        resources.callback(writer.close)
        for sig, prev in old_handlers.items():
            resources.callback(signal.signal, sig, prev)

        envs = make_mujoco_vector_env(
            args.env_id, args.num_envs, backend=args.env_backend,
            num_threads=args.env_threads, capture_video=args.capture_video, run_name=run_name,
        )
        eval_envs = make_mujoco_vector_env(
            args.env_id, args.eval_eps, backend=args.env_backend,
            num_threads=min(args.env_threads, max(1, args.eval_eps)), capture_video=False, run_name="",
        )
        resources.callback(envs.close)
        resources.callback(eval_envs.close)
        rollout_step = make_rollout_step(envs)

        raw_obs_shape = tuple(envs.single_observation_space.shape)
        raw_obs_dim, act_dim = int(np.prod(raw_obs_shape)), int(np.prod(envs.single_action_space.shape))
        act_low = np.asarray(envs.single_action_space.low, dtype=np.float32).reshape(-1)
        act_high = np.asarray(envs.single_action_space.high, dtype=np.float32).reshape(-1)
        act_mid, act_half = 0.5 * (act_low + act_high), 0.5 * (act_high - act_low)

        obs_norm = TrackingPooledObsNorm(args.num_envs, raw_obs_shape, clip=None)
        agent = make_agent(raw_obs_dim, act_dim, args, device)
        host_policy = agent.make_host_policy(args.num_envs)
        host_policy.refresh()
        host_policy.init_episodes(rng)

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, raw_obs_shape, device,
            store_transition_observations=True, non_blocking=True,
            fields={"observations": raw_obs_shape, "actions": (act_dim,)},
        )
        resources.callback(transfer.close)

        timer, start_time = PhaseTimer(), time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if args.stagger_phases:
            horizon = episode_horizon(args.env_id)
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm,
                act_fn=lambda _o: np.ascontiguousarray(
                    act_mid + act_half * rng.uniform(-1.0, 1.0, (args.num_envs, act_dim)).astype(np.float32)
                ),
                horizon=horizon, phase_offsets=compute_phase_offsets(args.num_envs, horizon, args.seed),
                seed=args.seed, rew_norm=None,
            )
            next_obs_norm, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_norm, global_step = obs_norm.normalize(raw_obs), 0

        raw_obs_curr = obs_norm.raw.copy()
        agent.sync_obs_stats(obs_norm)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        num_iterations = max(0, (args.total_timesteps - global_step) // (args.num_envs * args.num_steps))
        next_eval_step = args.eval_freq if args.eval_freq > 0 else 0
        next_ckpt_step = args.checkpoint_interval if args.checkpoint_interval > 0 else 0
        last_saved_step, last_logged = -1, {}
        train_start_time, train_start_step = time.perf_counter(), global_step
        act_std_t = torch.zeros((), device=device, dtype=torch.float32)
        update_times_ms, rollout_times_ms = [], []

        for iteration in range(1, num_iterations + 1):
            if stopping["signal"] is not None:
                break
            allow_policy = agent.replay.size >= args.learning_starts
            t_roll0 = time.perf_counter()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    if allow_policy:
                        policy_action = host_policy.act_rollout(
                            lift_obs_np(next_obs_norm, raw_obs_curr, args.obs_lift), rng, args.exploration_noise
                        )
                    else:
                        policy_action = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
                    env_action = np.ascontiguousarray(act_mid + act_half * policy_action, dtype=np.float32)
                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = rollout_step(env_action)
                with timer.span("rollout", use_cuda=False):
                    next_obs_norm, _ = obs_norm.normalize_step(raw_next_obs, terms, truncs, infos)
                    transfer.push(
                        step, raw_reward, terms, truncs,
                        transition_observations=obs_norm.raw_transition,
                        observations=raw_obs_curr, actions=policy_action,
                    )
                    raw_obs_curr[...] = obs_norm.raw
                    global_step += args.num_envs
                    if np.count_nonzero(terms) or np.count_nonzero(truncs):
                        final_infos = infos.get("final_info", ())
                        for idx_i in map(int, np.flatnonzero(np.logical_or(terms, truncs))):
                            host_policy.on_episode_reset(idx_i, rng)
                            if idx_i < len(final_infos) and final_infos[idx_i] and "episode" in final_infos[idx_i]:
                                if suppress[idx_i]:
                                    suppress[idx_i] = False
                                else:
                                    ep_r = float(final_infos[idx_i]["episode"]["r"][0])
                                    writer.add_scalar("charts/episodic_return", ep_r, global_step)
                                    writer.add_scalar(
                                        "charts/episodic_length", int(final_infos[idx_i]["episode"]["l"][0]), global_step
                                    )
                                    if idx_i == 0:
                                        writer.add_scalar("charts/env0_return", ep_r, global_step)
            roll_ms = (time.perf_counter() - t_roll0) * 1000.0

            t_upd0 = time.perf_counter()
            with timer.span("update"):
                batch = transfer.upload()
                obs_te, actions_te = batch.fields["observations"], batch.fields["actions"]
                s_flat, a_flat = obs_te.reshape(-1, raw_obs_dim), actions_te.reshape(-1, act_dim)
                s_next_flat = batch.transition_observations.reshape(-1, raw_obs_dim)
                r_flat, term_flat = batch.rewards.reshape(-1), batch.terminations.reshape(-1)
                next_a_te, has_next_te = compute_rollout_next_actions(actions_te, batch.terminations, batch.truncations)

                agent.sync_obs_stats(obs_norm)
                if allow_policy:
                    act_std_t = agent.measure_rollout_act_std(obs_te, actions_te)
                prefit_ev = agent.compute_prefit_ev(s_flat, a_flat, s_next_flat, r_flat, term_flat)
                agent.replay.add_batch(
                    s_flat, a_flat, s_next_flat, r_flat, term_flat,
                    next_a_te.reshape(-1, act_dim), has_next_te.reshape(-1),
                )
                did_update = agent.replay.size >= args.learning_starts
                if did_update:
                    agent.run_updates(args.critic_updates_per_rollout)
                    host_policy.refresh()
                    if args.explore_mode == "actor_bng" and args.target_act_std > 0.0:
                        probe_raw = s_flat[:64].detach().cpu().numpy()
                        host_policy.calibrate_on_probe(
                            lift_obs_np(obs_norm.freeze_normalize(probe_raw), probe_raw, args.obs_lift)
                        )
            if did_update:
                update_times_ms.append((time.perf_counter() - t_upd0) * 1000.0)
                rollout_times_ms.append(roll_ms)

            should_log = did_update and (iteration % args.log_interval_rollouts == 0 or iteration == num_iterations)
            should_diag = did_update and (
                iteration % args.diag_interval_rollouts == 0
                or iteration == num_iterations
                or "critic/h2_eff_rank" not in last_logged
            )
            if should_log or should_diag:
                bm = agent.bng.metrics
                mt = {
                    "critic/encoder_loss": agent.metrics[0],
                    "critic/loss": agent.metrics[1],
                    "critic/q_mean": agent.metrics[2],
                    "critic/absolute_td": agent.metrics[3],
                    "critic/priority_floor_fraction": agent.metrics[4],
                    "actor/loss": agent.metrics[6],
                    "critic/prefit_ev": prefit_ev,
                    "bng/tau_a": agent.bng.tau_a,
                    "bng/act_std": act_std_t,
                    "bng/hessian_align": bm[0],
                    "bng/quad_norm": bm[1],
                    "bng/lm_lam": agent.bng.lam_act,
                    "bng/lm_rho": bm[2],
                    "bng/alpha_eff": bm[3],
                    "bng/da_rms_step": bm[4],
                    "bng/reject_frac": bm[5],
                    "bng/delta_q_actual": bm[6],
                    "bng/delta_m_pred": bm[7],
                    "bng/max_cond": agent.bng.compute_max_cond(),
                    "bng/l_eff": bm[9],
                }
                if args.critic_mode == "ktd":
                    mt["bng/actor_sigma_q"] = agent.actor_sigma_q
                    mt["bng/actor_w_eff"] = agent.actor_w_eff
                if args.traj_max_backup:
                    mt["leap/replay_max_frac"] = agent.metrics[8]
                if args.nonlocal_pull:
                    mt.update({
                        "leap/nl_jump_frac": agent.metrics[9],
                        "leap/nl_w_mean": agent.metrics[10],
                        "leap/nl_grad_ratio": agent.metrics[11],
                    })
                if should_diag:
                    mt.update(agent.compute_diagnostics())
                gathered = gather_metrics(mt)
                for k, v in gathered.items():
                    if k != "critic/prefit_ev" and not math.isfinite(v):
                        raise FloatingPointError(f"nonfinite metric {k}: {v}")
                    writer.add_scalar(k, v, global_step)
                writer.add_scalar("bng/c_exp", host_policy.c_exp, global_step)
                for ek, ev in agent.pop_epistemic_metrics().items():
                    writer.add_scalar(ek, ev, global_step)
                    gathered[ek] = ev
                last_logged.update(gathered)
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("training/replay_size", agent.replay.size, global_step)
                writer.add_scalar("training/updates", agent.training_steps, global_step)
                for phase_name, st in timer.summary().items():
                    writer.add_scalar(f"timing/{phase_name}_s", st["total_s"], global_step)
                timer.reset()

            if args.eval_freq > 0 and global_step >= next_eval_step:
                with timer.span("eval", use_cuda=False):
                    em = evaluate_with_q_telemetry(
                        agent, host_policy, obs_norm, eval_envs, args.obs_lift,
                        act_mid, act_half, eval_seed=args.seed + 1000, gamma=args.gamma,
                    )
                for k, v in em.items():
                    writer.add_scalar(k, v, global_step)
                summary["eval_returns"].append((global_step, em["eval/episodic_return"], em["eval/episodic_length"]))
                summary["last_eval"] = em
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                print(
                    f"[bng_lrfree|{args.critic_mode}|{args.explore_mode}|b1={args.actor_beta1:.1f}] "
                    f"step={global_step} eval_ret={em['eval/episodic_return']:.1f} "
                    f"overest={em['eval/q_overest_ratio']:.3f} SPS={int(sps)} "
                    f"lam={last_logged.get('bng/lm_lam', 0.0):.2e} rho={last_logged.get('bng/lm_rho', 0.0):.2f} "
                    f"a={last_logged.get('bng/alpha_eff', 0.0):.3f} da={last_logged.get('bng/da_rms_step', 0.0):.3f} "
                    f"rej={last_logged.get('bng/reject_frac', 0.0):.2f} align={last_logged.get('bng/hessian_align', 1.0):.3f} "
                    f"act_std={last_logged.get('bng/act_std', 0.0):.3f}",
                    flush=True,
                )
                while next_eval_step <= global_step:
                    next_eval_step += args.eval_freq

            if args.save_model and (
                (args.checkpoint_interval > 0 and global_step >= next_ckpt_step) or stopping["signal"] is not None
            ):
                tag = "signal" if stopping["signal"] is not None else f"step_{global_step}"
                summary["checkpoints"].append(
                    str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, iteration), tag))
                )
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_ckpt_step <= global_step:
                    next_ckpt_step += args.checkpoint_interval

        if args.save_model and global_step != last_saved_step:
            tag = "signal" if stopping["signal"] is not None else "final"
            summary["checkpoints"].append(
                str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, num_iterations), tag))
            )

        med_upd = float(np.median(update_times_ms)) if update_times_ms else 0.0
        med_roll = float(np.median(rollout_times_ms)) if rollout_times_ms else 0.0
        summary.update(
            global_step=global_step,
            training_steps=agent.training_steps,
            replay_size=agent.replay.size,
            last_logged=last_logged,
            update_ms_per_rollout=med_upd,
            rollout_ms_per_rollout=med_roll,
            total_ms_per_rollout=med_upd + med_roll,
            sps=(global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6),
            agent=agent,
            host_policy=host_policy,
        )
    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))
