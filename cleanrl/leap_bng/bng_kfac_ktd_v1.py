# Zero-Adam Full-Network Second-Order RL: 1-Pass True-GGN Matrix-Normal K-FAC Trunk
# + Exact 257x257 Online Projected IV-Kalman-TD Readout + True eta=1.0 LR-Free LM Actor.
#
# Key ideas & novelty:
#   - ZERO Adam in critic, ZERO Adam in actor, ZERO LayerNorm affines, ZERO arbitrary lr_act/critic_lr.
#   - Strictly ONE Twin-Q (K=2) pure-Q(s, a) critic (`KFACPreRMSNormCritic`, explicit eps=1e-6)
#     and ONE 64x64 SiTU-GLU actor (strictly 1 actor forward pass per env step / eval).
#   - 1-pass analytical forward + batched [2, 2, B, ...] backward through `KFACPreRMSNormCritic`
#     producing exact TD Jacobians (j_l for q0/q_in/up1/down1/up2/down2, J_res for r1/p1/r2/p2)
#     and exact analytical L_rank gradients simultaneously with static-FP16 unit-norm safety.
#   - True-GGN Matrix-Normal K-FAC + exact 4x4 residual-scalar Gauss-Newton + scale-invariant MAP
#     prior (rho_map=1e-4 on non-bias weights) + zero-extra-Cholesky nullspace-projected L_rank
#     (D_rank_raw = lam_crit * B_d_inv @ grad_rank @ A_d_inv, capped at c_rank * ||D_td||_F) +
#     eta=1.0 Cauchy-Schwarz L_eff trust region + once-per-32-step block LM verification & GPU
#     Cholesky refresh (NO eigh on 769x769).
#   - Fast single-graph 32-step KTD+KFAC+Actor block: exact FP64 KTD for the 32 cold-start steps,
#     then in-graph FP32 KTD using amortized FP64-refreshed (L_vis_inv_f32, n_td-scaled A_bar_inv_f32)
#     + exact NLMS singularity guard + step-0 intercept init for exact Q -> c*Q + b affine invariance.
#
# Hypothesis: Unifying exact 257x257 IV-Kalman-TD readout belief, LR-free True-GGN K-FAC trunk
# optimization with nullspace rank preservation, and LR-free LM natural-gradient actor ascent inside
# one 32-step CUDA graph delivers scale-invariant second-order control at >=500-1,200+ SPS (UTD=1.0).

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import signal
import time
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.epinet_belief.epinet_belief_v2_fast import (
    EnsembleLinear,
    FlatMasterShadowState,
    SALEEncoder,
    SiTUGLUActorLayout,
    TrackingPooledObsNorm,
    _next_pow2_min,
    lift_obs_np,
    save_checkpoint,
    transform_obs_torch,
)
from cleanrl.leap_bng import bng_lrfree_v1 as lrfree_mod
from cleanrl.leap_bng import ktd_readout_v1 as ktd_mod
from cleanrl.leap_bng import td7_clean_v1 as td7
from cleanrl.leap_bng.bng_lrfree_v1 import (
    FastLRFreeActorHAABNGOptimizer,
    LRFreeHostPolicy,
    compute_1pass_ktd_actor_objective,
)
from cleanrl.leap_bng.td7_clean_v1 import (
    _capture_hybrid_graphs,
    _situglu_grad_mag,
    compute_nonlocal_pull_terms,
    compute_rollout_next_actions,
    evaluate_with_q_telemetry,
)
from cleanrl.shared.graph_step import ReplayWindow
from cleanrl.shared.host_actor import situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer

RMS_EPS = 1e-6


# ---------------------------------------------------------------------------
# Configuration (ZERO Adam, ZERO lr_act, ZERO critic_lr)
# ---------------------------------------------------------------------------


@dataclass
class Args(td7.Args):
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """experiment name"""
    critic_mode: Literal["ktd"] = "ktd"
    """Critic engine: exact 257x257 IV-KTD readout + True-GGN K-FAC trunk (zero Adam)"""

    # Streaming UTD=1.0 defaults matching unified bng_v* suite
    num_steps: int = 8
    """rollout length per env (128 transitions/rollout at 16x8)"""
    critic_updates_per_rollout: int = 128
    """critic + encoder updates per rollout (UTD = 1.0 at 16x8)"""
    learning_starts: int = 25_000
    """recorded transitions of uniform exploration before training starts"""
    log_interval_rollouts: int = 16
    """scalar logging cadence in rollouts"""
    diag_interval_rollouts: int = 64
    """critic health diagnostics cadence in rollouts"""
    traj_max_backup: bool = True
    """Smoothed Conservative Trajectory-Max Bellman backup"""

    # True eta=1.0 LR-Free Levenberg-Marquardt Natural-Gradient Actor (ZERO lr_act!)
    actor_beta1: float = 0.5
    """dimensionless gradient momentum EMA decay on g / tau_a"""
    beta_2: float = 0.15
    """actor Kronecker curvature EMA decay"""
    lam_init: float = 1e-2
    """initial adaptive actor LM damping"""
    lam_min: float = 1e-3
    """minimum adaptive actor LM damping"""
    lam_max: float = 1e2
    """maximum adaptive actor LM damping"""
    lam_inc_reject: float = 1.5
    """actor LM damping multiplier when actual_dQ <= 0"""
    lam_inc_low: float = 1.25
    """actor LM damping multiplier when 0 < rho_lm < 0.25 or TR binding"""
    lam_dec_high: float = 0.85
    """actor LM damping multiplier when rho_lm > 0.75 and alpha_1 >= 0.99"""
    delta_tr: float = 0.05
    """dimensionless actor curvature trust-region radius (0.05 keeps lam sharp at 3..12)"""
    delta_a: float = 0.10
    """action-space RMS step guard per actor step (0 disables)"""
    grad_obj: Literal["q_min", "q_bar"] = "q_min"
    """base Twin-Q actor objective (q_min conservative or q_bar mean)"""
    cross_layer_norm: bool = True
    """normalize 5-block actor Newton step & curvature by exact Cauchy-Schwarz L_eff"""
    curv_batch_size: int = 32
    """subsampled states per batch-6 exact FP32 H_aa update"""
    curv_freq: int = 16
    """actor steps between curvature & LM damping updates (16 * policy_freq=2 -> 32-step block)"""
    curvature_warmup_steps: int = 16
    """actor steps to accumulate initial curvature before moving mu"""

    # True eta=1.0 LR-Free True-GGN Matrix-Normal K-FAC Critic Trunk (ZERO Adam!)
    crit_beta1: float = 0.5
    """critic K-FAC momentum decay on trunk TD gradients"""
    crit_beta2: float = 0.05
    """responsive True-GGN curvature EMA rate (bias-corrected)"""
    crit_rho_map: float = 1e-4
    """scale-invariant MAP prior precision on non-bias trunk weights (pulls dead SiTU units active)"""
    crit_c_rank: float = 0.25
    """nullspace L_rank relative step norm cap: ||D_rank_l||_F <= c_rank * ||D_td_l||_F"""
    delta_tr_crit: float = 0.01
    """dimensionless critic trunk curvature trust-region radius"""
    crit_lam_init: float = 1.0
    """initial adaptive critic LM damping"""
    crit_lam_min: float = 1e-3
    """minimum adaptive critic LM damping"""
    crit_lam_max: float = 1e3
    """maximum adaptive critic LM damping"""
    crit_lam_inc_reject: float = 1.5
    """critic LM damping multiplier when actual_dL <= 0"""
    crit_lam_inc_low: float = 1.25
    """critic LM damping multiplier when rho_lm < 0.25 or quad_m > 2*delta_tr_crit"""
    crit_lam_dec_high: float = 0.85
    """critic LM damping multiplier when rho_lm > 0.75 and alpha_1 >= 0.99"""
    critic_inv_freq: int = 32
    """amortized GPU Cholesky refresh period for critic K-FAC factors"""
    ktd_cold_start_steps: int = 32
    """exact per-step FP64 KTD cold-start steps before switching to 32-step FP32 CUDA graph"""

    # Pure-Q(s, a) Critic & Exact 257x257 Online Projected IV-Kalman-TD Readout
    critic_situglu_dim: int = 256
    """Full SiTU-GLU gated width M for Pre-RMSNorm Residual SiTU-GLU critic"""
    final_rms_norm: bool = True
    """Apply parameter-free RMSNorm (eps=1e-6) before linear readout q3"""
    critic_amp_fp16: bool = True
    """Use static-FP16 unit-scaled GEMMs on trunk q_in/up1/down1/up2/down2 with FP32 q0/norms/KFAC/q3"""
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
    ktd_rho_prior_init: float = 0.5
    ktd_bellman_mode: Literal["self_cons", "twin_min"] = "self_cons"
    ktd_lam_rank: float = 1.0
    """Nullspace L_rank gain multiplier (0.0 disables; 1.0 = exact lam_crit * B_d_inv @ g_rank @ A_d_inv)"""
    ktd_trunk_plast: bool = False
    """Unused in LR-free K-FAC trunk (kept for CLI parity; default False)"""
    tau_targ: float = 1.0
    """Target trunk Polyak rate (1.0 = target-free exact phi alignment)"""
    beta_td: float = 0.10
    """Epistemic LCB conservatism in Q-scale units (applied as (1-gamma)*beta_td per step)"""
    twin_cons_scale: float = 1.0
    """Conservative twin-min consensus multiplier (applied as (1-gamma)*twin_cons_scale per step)"""

    # Exploration & Epistemic Actor Control
    explore_mode: Literal["actor_bng", "ktd_ift_ts", "gauss"] = "actor_bng"
    """Rollout exploration mode: actor_bng | ktd_ift_ts | gauss"""
    n_eff_act: float = 20_000.0
    c_exp: float = 1.0
    target_act_std: float = 0.12
    epi_batch_size: int = 256
    epi_ift_denom: float = 5.0
    epi_q_tr: float = 0.5
    epi_da_cap: float = 0.20
    actor_beta_lcb: float = 0.10
    """1-pass epistemic LCB braking weight -actor_beta_lcb * sigma_Q(s, a)"""
    actor_epi_weight: bool = True
    """Per-state epistemic weighting w_b = 1 / (1 + (sigma_Q / sigma_obs)^2)"""


# ---------------------------------------------------------------------------
# Exact Analytical Primitives (RMSNorm eps=1e-6, SiTU-GLU, L_rank)
# ---------------------------------------------------------------------------


def rms_norm_eps(v: torch.Tensor) -> torch.Tensor:
    """Parameter-free RMSNorm with explicit eps=1e-6 matching rms_norm_with_inv exactly."""
    return F.rms_norm(v, (v.size(-1),), eps=RMS_EPS)


def rms_norm_with_inv(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward RMSNorm returning (u, s) where s = rsqrt(mean(v^2) + 1e-6), u = v * s."""
    s = torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + RMS_EPS)
    return v * s, s


def rms_bwd(du: torch.Tensor, u: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Exact VJP of u = v * rsqrt(mean(v^2) + eps) for any eps >= 0."""
    return s * (du - u * (du * u).mean(dim=-1, keepdim=True))


def situ_glu_with_derivs(g: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact SiTU-GLU forward + analytical derivatives (h, dh/dg, dh/du)."""
    tg = torch.tanh(0.25 * g)
    tu = torch.tanh(0.04 * u)
    sig = torch.sigmoid(g)
    cg = 4.0 * tg
    cu = 25.0 * tu
    cs = cg * sig
    h = cs * cu
    dg = ((1.0 - tg * tg) * sig + cs * (1.0 - sig)) * cu
    du = cs * (1.0 - tu * tu)
    return h, dg, du


def phi_rank_loss_and_grad(phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact analytical _phi_rank_loss(phi) and its gradient d(L_rank)/d(phi) of shape [2, B, D].

    Matches ktd_readout_v1._phi_rank_loss(phi) including the 0.5 twin-average factor to machine precision.
    """
    B = float(phi.shape[1])
    D = float(phi.shape[2])
    pc = phi - phi.mean(dim=1, keepdim=True)
    C = torch.bmm(pc.mT, pc) * (1.0 / B)
    t_raw = C.diagonal(dim1=-2, dim2=-1).sum(dim=-1)          # [2]
    t_active = (t_raw > 1e-6).to(phi.dtype)                    # [2]
    t = t_raw.clamp_min(1e-6)                                  # [2]
    s = C.square().sum(dim=(-2, -1))                           # [2]
    inv_pr = s / t.square()
    var_floor = F.relu(0.5 * D - t) * (1.0 / D)
    loss = (inv_pr + var_floor).mean()

    floor_ind = (t < 0.5 * D).to(phi.dtype) * t_active         # [2]
    t2 = t.square()
    t3 = t2 * t
    c1 = (2.0 / (B * t2)).view(2, 1, 1)
    c2 = (t_active * (2.0 * s / (B * t3)) + floor_ind / (B * D)).view(2, 1, 1)
    g_phi = c1 * torch.bmm(pc, C) - c2 * pc
    return loss, g_phi


def _baddbmm_fast(layer: EnsembleLinear, x: torch.Tensor, *, amp: bool, detached: bool) -> torch.Tensor:
    w = layer.weight.detach() if detached else layer.weight
    b = layer.bias.detach() if detached else layer.bias
    if amp:
        return torch.baddbmm(b.half(), x.half(), w.half()).float()
    return torch.baddbmm(b, x, w)


def _bmm_wt_batched(d_out: torch.Tensor, weight: torch.Tensor, *, amp: bool) -> torch.Tensor:
    """Linear VJP for batched [2, C, B, n_out] cotangents against EnsembleLinear weight [2, n_in, n_out]."""
    K, C, B, n_out = d_out.shape
    d_flat = d_out.reshape(K, C * B, n_out)
    if amp:
        res = torch.bmm(d_flat.half(), weight.mT.half()).float()
    else:
        res = torch.bmm(d_flat, weight.mT)
    return res.view(K, C, B, weight.shape[1])


# ---------------------------------------------------------------------------
# Pure-Q(s, a) Critic with Exact 1-Pass Forward Cache & Batched Analytical Bwd
# ---------------------------------------------------------------------------


class KFACPreRMSNormCritic(ktd_mod.KTDPreRMSNormCritic):
    """KTDPreRMSNormCritic with explicit eps=1e-6 RMSNorm + 1-pass analytical Jacobian/L_rank backward."""

    def forward_features(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        *,
        amp: bool = False,
        detached: bool = False,
    ) -> torch.Tensor:
        batch = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)

        h0 = rms_norm_eps(_baddbmm_fast(self.q0, sa, amp=False, detached=detached))
        h = rms_norm_eps(_baddbmm_fast(self.q_in, torch.cat([h0, emb], dim=-1), amp=amp, detached=detached))

        r1 = self.r1.detach() if detached else self.r1
        p1 = self.p1.detach() if detached else self.p1
        g1, u1 = _baddbmm_fast(self.up1, rms_norm_eps(h), amp=amp, detached=detached).chunk(2, dim=-1)
        h = r1 * h + p1 * _baddbmm_fast(self.down1, situ_glu(g1, u1), amp=amp, detached=detached)

        r2 = self.r2.detach() if detached else self.r2
        p2 = self.p2.detach() if detached else self.p2
        g2, u2 = _baddbmm_fast(self.up2, rms_norm_eps(h), amp=amp, detached=detached).chunk(2, dim=-1)
        h = r2 * h + p2 * _baddbmm_fast(self.down2, situ_glu(g2, u2), amp=amp, detached=detached)

        return rms_norm_eps(h) if self.final_rms_norm else h

    def forward_with_cache(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        *,
        amp: bool = False,
    ) -> tuple[torch.Tensor, tuple]:
        """Exact 1-pass forward returning (phi [2, B, D], cache) for analytical backward."""
        B = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, B, -1)
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, B, -1)

        pre0 = _baddbmm_fast(self.q0, sa, amp=False, detached=True)
        h0, s0 = rms_norm_with_inv(pre0)

        in_qin = torch.cat([h0, emb], dim=-1)
        pre_in = _baddbmm_fast(self.q_in, in_qin, amp=amp, detached=True)
        h_in, s_in = rms_norm_with_inv(pre_in)

        u_b1, s_b1 = rms_norm_with_inv(h_in)
        pre_up1 = _baddbmm_fast(self.up1, u_b1, amp=amp, detached=True)
        g1, u1 = pre_up1.chunk(2, dim=-1)
        act1, dg1, du1 = situ_glu_with_derivs(g1, u1)
        out_d1 = _baddbmm_fast(self.down1, act1, amp=amp, detached=True)
        h1 = self.r1.detach() * h_in + self.p1.detach() * out_d1

        u_b2, s_b2 = rms_norm_with_inv(h1)
        pre_up2 = _baddbmm_fast(self.up2, u_b2, amp=amp, detached=True)
        g2, u2 = pre_up2.chunk(2, dim=-1)
        act2, dg2, du2 = situ_glu_with_derivs(g2, u2)
        out_d2 = _baddbmm_fast(self.down2, act2, amp=amp, detached=True)
        h2 = self.r2.detach() * h1 + self.p2.detach() * out_d2

        if self.final_rms_norm:
            phi, s_phi = rms_norm_with_inv(h2)
        else:
            phi, s_phi = h2, None

        cache = (
            sa, h0, s0, in_qin, h_in, s_in,
            u_b1, s_b1, act1, dg1, du1, out_d1, h1,
            u_b2, s_b2, act2, dg2, du2, out_d2,
            phi, s_phi,
        )
        return phi, cache

    def backward_batched(
        self,
        cache: tuple,
        w_phi_n: torch.Tensor,
        g_phi_rank: torch.Tensor | None = None,
        *,
        amp: bool = False,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], torch.Tensor, tuple[torch.Tensor, ...] | None]:
        """Exact 1-pass batched analytical backward for TD Jacobians AND optional L_rank cotangents.

        Unit-scales both channels before backward (static-FP16-safe!) and rescales final outputs in FP32.
        Returns:
            a_list: (a_q0, a_qin, a_up1, a_down1, a_up2, a_down2), each [2, B, n_in + 1] with bias +1 folded
            j_list: (j_q0, j_qin, j_up1, j_down1, j_up2, j_down2), each [2, B, n_out] = d(q_n)/d(pre_l)
            J_res:  [2, B, 4] = [d(q_n)/d(r1), d(q_n)/d(p1), d(q_n)/d(r2), d(q_n)/d(p2)]
            d_pre_rank_list: 6-tuple of [2, B, n_out] = d(L_rank)/d(pre_l), or None if g_phi_rank is None
        """
        (
            sa, h0, s0, in_qin, h_in, s_in,
            u_b1, s_b1, act1, dg1, du1, out_d1, h1,
            u_b2, s_b2, act2, dg2, du2, out_d2,
            phi, s_phi,
        ) = cache
        B = sa.shape[1]

        # Unit-norm channel 0: d(q_n)/d(phi) = w_phi_n -> unit-norm d_phi_0 (O(1), static-FP16-safe)
        s_w_raw = w_phi_n.norm(dim=-1, keepdim=True)                                # [2, 1]
        s_w = s_w_raw.clamp_min(1e-12)                                              # [2, 1]
        d_phi_0 = torch.where(
            s_w_raw > 1e-12, w_phi_n / s_w, torch.zeros_like(w_phi_n)
        ).unsqueeze(1).expand(2, B, -1)                                             # [2, B, D]

        has_rank = g_phi_rank is not None
        if has_rank:
            # RMS-normalize g_phi_rank to O(1) so FP16 backward never underflows subnormals (~1e-6)
            s_rk_raw = g_phi_rank.square().mean(dim=(1, 2), keepdim=True).sqrt()    # [2, 1, 1]
            d_phi_1 = torch.where(
                s_rk_raw > 1e-24, g_phi_rank / s_rk_raw.clamp_min(1e-24), torch.zeros_like(g_phi_rank)
            )
            d_phi = torch.stack([d_phi_0, d_phi_1], dim=1)                          # [2, 2, B, D]
        else:
            s_rk_raw = None
            d_phi = d_phi_0.unsqueeze(1)                                            # [2, 1, B, D]

        # Final RMSNorm
        dh2 = rms_bwd(d_phi, phi.unsqueeze(1), s_phi.unsqueeze(1)) if (self.final_rms_norm and s_phi is not None) else d_phi

        # Block 2
        r2 = self.r2.detach().unsqueeze(1)                                          # [2, 1, 1, 1]
        p2 = self.p2.detach().unsqueeze(1)
        j_r2_both = (dh2 * h1.unsqueeze(1)).sum(dim=-1)                             # [2, C, B]
        j_p2_both = (dh2 * out_d2.unsqueeze(1)).sum(dim=-1)
        j_down2_both = p2 * dh2
        d_act2 = _bmm_wt_batched(j_down2_both, self.down2.weight.detach(), amp=amp)
        j_up2_both = torch.cat([d_act2 * dg2.unsqueeze(1), d_act2 * du2.unsqueeze(1)], dim=-1)
        d_ub2 = _bmm_wt_batched(j_up2_both, self.up2.weight.detach(), amp=amp)
        dh1 = r2 * dh2 + rms_bwd(d_ub2, u_b2.unsqueeze(1), s_b2.unsqueeze(1))

        # Block 1
        r1 = self.r1.detach().unsqueeze(1)
        p1 = self.p1.detach().unsqueeze(1)
        j_r1_both = (dh1 * h_in.unsqueeze(1)).sum(dim=-1)
        j_p1_both = (dh1 * out_d1.unsqueeze(1)).sum(dim=-1)
        j_down1_both = p1 * dh1
        d_act1 = _bmm_wt_batched(j_down1_both, self.down1.weight.detach(), amp=amp)
        j_up1_both = torch.cat([d_act1 * dg1.unsqueeze(1), d_act1 * du1.unsqueeze(1)], dim=-1)
        d_ub1 = _bmm_wt_batched(j_up1_both, self.up1.weight.detach(), amp=amp)
        dh_in = r1 * dh1 + rms_bwd(d_ub1, u_b1.unsqueeze(1), s_b1.unsqueeze(1))

        # q_in (only slice :hdim flows back to h0; emb is detached input)
        j_qin_both = rms_bwd(dh_in, h_in.unsqueeze(1), s_in.unsqueeze(1))
        dh0 = _bmm_wt_batched(j_qin_both, self.q_in.weight.detach()[:, : self.hdim, :], amp=amp)

        # q0 (always FP32)
        j_q0_both = rms_bwd(dh0, h0.unsqueeze(1), s0.unsqueeze(1))

        # Rescale TD Jacobians & L_rank cotangents back in FP32
        s_w3 = s_w.unsqueeze(-1)                                                    # [2, 1, 1]
        raw_j_both = (j_q0_both, j_qin_both, j_up1_both, j_down1_both, j_up2_both, j_down2_both)
        j_list = tuple(jb[:, 0] * s_w3 for jb in raw_j_both)
        J_res = torch.stack(
            [j_r1_both[:, 0], j_p1_both[:, 0], j_r2_both[:, 0], j_p2_both[:, 0]], dim=-1
        ) * s_w3                                                                    # [2, B, 4]

        if has_rank:
            d_pre_rank_list = tuple(jb[:, 1] * s_rk_raw for jb in raw_j_both)
        else:
            d_pre_rank_list = None

        ones = torch.ones((2, B, 1), device=sa.device, dtype=sa.dtype)
        a_list = (
            torch.cat([sa, ones], dim=-1),
            torch.cat([in_qin, ones], dim=-1),
            torch.cat([u_b1, ones], dim=-1),
            torch.cat([act1, ones], dim=-1),
            torch.cat([u_b2, ones], dim=-1),
            torch.cat([act2, ones], dim=-1),
        )
        return a_list, j_list, J_res, d_pre_rank_list

    @torch.no_grad()
    def forward_features_custom_weights(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        w_list: list[torch.Tensor],
        b_list: list[torch.Tensor],
        res_vec: torch.Tensor,
        *,
        amp: bool = False,
    ) -> torch.Tensor:
        """Pure-functional feature evaluation at explicit (w_list[0..5], b_list[0..5], res_vec[2, 4])."""
        B = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, B, -1)
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, B, -1)

        def _lin(inp: torch.Tensor, idx: int, use_amp: bool) -> torch.Tensor:
            w, b = w_list[idx], b_list[idx]
            if use_amp:
                return torch.baddbmm(b.half(), inp.half(), w.half()).float()
            return torch.baddbmm(b, inp, w)

        h0 = rms_norm_eps(_lin(sa, 0, False))
        h = rms_norm_eps(_lin(torch.cat([h0, emb], dim=-1), 1, amp))
        r1 = res_vec[:, 0].view(2, 1, 1)
        p1 = res_vec[:, 1].view(2, 1, 1)
        g1, u1 = _lin(rms_norm_eps(h), 2, amp).chunk(2, dim=-1)
        h = r1 * h + p1 * _lin(situ_glu(g1, u1), 3, amp)
        r2 = res_vec[:, 2].view(2, 1, 1)
        p2 = res_vec[:, 3].view(2, 1, 1)
        g2, u2 = _lin(rms_norm_eps(h), 4, amp).chunk(2, dim=-1)
        h = r2 * h + p2 * _lin(situ_glu(g2, u2), 5, amp)
        return rms_norm_eps(h) if self.final_rms_norm else h


@torch.no_grad()
def inspect_kfac_critic_health(
    critic: KFACPreRMSNormCritic, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Dead-unit fractions, feature participation-ratio rank, norms, and Q disagreement (eps=1e-6)."""
    B = x.shape[0]
    sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, B, -1)
    emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, B, -1)

    h0 = rms_norm_eps(critic.q0(sa))
    h = rms_norm_eps(critic.q_in(torch.cat([h0, emb], dim=-1)))
    g1, u1 = critic.up1(rms_norm_eps(h)).chunk(2, dim=-1)
    h = critic.r1 * h + critic.p1 * critic.down1(situ_glu(g1, u1))
    g2, u2 = critic.up2(rms_norm_eps(h)).chunk(2, dim=-1)
    h2 = critic.r2 * h + critic.p2 * critic.down2(situ_glu(g2, u2))
    phi = rms_norm_eps(h2) if critic.final_rms_norm else h2
    q = critic.readout(phi)

    d1, d2 = _situglu_grad_mag(g1, u1), _situglu_grad_mag(g2, u2)
    ranks = []
    for k in range(2):
        hc = phi[k] - phi[k].mean(dim=0, keepdim=True)
        lam = torch.linalg.svdvals(hc).square()
        ranks.append(lam.sum().square() / lam.square().sum().clamp_min(1e-12))

    return {
        "critic/dead_q1_frac": (d1 < 1e-3).float().mean(),
        "critic/dead_q2_frac": (d2 < 1e-3).float().mean(),
        "critic/g1_std": g1.std(),
        "critic/g2_std": g2.std(),
        "critic/u1_std": u1.std(),
        "critic/u2_std": u2.std(),
        "critic/h2_eff_rank": 0.5 * (ranks[0] + ranks[1]),
        "critic/h2_norm": h2.norm(dim=-1).mean(),
        "critic/phi_norm": phi.norm(dim=-1).mean(),
        "critic/up1_wnorm": critic.up1.weight.norm(dim=1).mean(),
        "critic/up2_wnorm": critic.up2.weight.norm(dim=1).mean(),
        "critic/down1_wnorm": critic.down1.weight.norm(dim=1).mean(),
        "critic/down2_wnorm": critic.down2.weight.norm(dim=1).mean(),
        "critic/q3_wnorm": critic.q3.weight.norm(dim=1).mean(),
        "critic/r1": critic.r1.mean(),
        "critic/p1": critic.p1.mean(),
        "critic/r2": critic.r2.mean(),
        "critic/p2": critic.p2.mean(),
        "critic/q_disagreement": (q[:, 0] - q[:, 1]).abs().mean(),
    }


def _cholesky_inv_spd(mat: torch.Tensor, eye: torch.Tensor, prev_inv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sync-free GPU SPD Cholesky inverse with fallback to prev_inv on numerical failure."""
    sym = 0.5 * (mat + mat.mT)
    diag_mean = sym.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
    L, info = torch.linalg.cholesky_ex(sym + (1e-7 * diag_mean) * eye, check_errors=False)
    ok = (info == 0).view(-1, 1, 1)
    L_safe = torch.where(ok, L, eye.expand_as(L))
    L_inv = torch.linalg.solve_triangular(L_safe, eye.expand_as(L), upper=False)
    mat_inv = torch.bmm(L_inv.mT, L_inv)
    mat_inv = torch.where(ok & torch.isfinite(mat_inv).all(dim=(-2, -1)).view(-1, 1, 1), mat_inv, prev_inv)
    d = L_safe.diagonal(dim1=-2, dim2=-1).abs()
    cond = (d.max(dim=-1).values / d.min(dim=-1).values.clamp_min(1e-12)).square().max()
    return mat_inv, cond


# ---------------------------------------------------------------------------
# Unified Zero-Adam KTD Readout + True-GGN Matrix-Normal K-FAC Trunk Optimizer
# ---------------------------------------------------------------------------


class KTDKFACCriticOptimizer:
    """Zero-Adam critic optimizer: Exact 257x257 IV-KTD readout + True-GGN Matrix-Normal K-FAC trunk.

    Readout (q3):
      - Exact FP64 cold-start steps (first `ktd_cold_start_steps`) with exact step-0 intercept init
        for bit-exact Q -> c*Q + b affine invariance.
      - Fast in-graph FP32 KTD steps using amortized FP64-refreshed `L_vis_inv_f32` and
        `n_td`-scaled `A_bar_inv_f32` + exact NLMS singularity guard (pure bmm, zero cuSOLVER!).
      - Once-per-32-step FP64 spectral saturation (`cond(M_vis) <= 9500`) + inverse refresh.

    Trunk (q0, q_in, up1, down1, up2, down2 + residual scalars r1, p1, r2, p2):
      - 1-pass analytical forward + batched [2, 2, B, ...] backward (ZERO autograd, ZERO Adam!).
      - True-GGN Matrix-Normal K-FAC (`crit_beta2=0.05`, `crit_beta1=0.5`, `rho_map=1e-4` non-bias)
        + exact 4x4 Gauss-Newton on `(r1, p1, r2, p2)`.
      - Zero-extra-Cholesky nullspace-projected L_rank (`D_rank_raw = lam_crit * B_d_inv @ g_rank @ A_d_inv`,
        capped at `||D_rank_l||_F <= c_rank * ||D_td_l||_F`).
      - True eta=1.0 Cauchy-Schwarz L_eff trust region (`delta_tr_crit=0.01`) + once-per-32-step block
        LM verification on pure Huber TD loss with 1 parabolic backtrack & trust-region-consistent lam_crit.
    """

    # crit_metrics layout:
    # [0]=rho_lm, [1]=alpha_eff, [2]=quad_norm, [3]=l_eff, [4]=reject_ema,
    # [5]=cond_max, [6]=rank_ratio, [7]=dL_actual, [8]=dL_pred
    def __init__(self, critic: KFACPreRMSNormCritic, args: Args, device: torch.device):
        self.critic = critic
        self.args = args
        self.device = device
        self.hdim = critic.hdim
        self.fdim = self.hdim + 1
        self.b_scale = float(args.ktd_b_scale)
        f64 = dict(device=device, dtype=torch.float64)
        f32 = dict(device=device, dtype=torch.float32)

        # ---- 257x257 IV-Kalman-TD Readout State (FP64 master + FP32 in-graph) ----
        eye64 = torch.eye(self.fdim, **f64).unsqueeze(0).expand(2, -1, -1).contiguous()
        self._eye = eye64
        self._eye_f32 = eye64.float().contiguous()

        reg_mask = torch.ones(self.fdim, **f64)
        reg_mask[self.hdim] = 0.0  # strictly unpenalized bias/intercept coordinate!
        self._reg_mask = reg_mask.unsqueeze(0)                              # [1, D+1]
        self._reg_mask_f32 = self._reg_mask.float().contiguous()
        self._reg_mask_mat = torch.diag_embed(self._reg_mask).contiguous()  # [1, D+1, D+1]
        self._reg_mat = eye64[:1].contiguous()
        self._eigh_jitter = torch.diag(
            torch.linspace(0.0, 1e-5, self.fdim, **f64)
        ).unsqueeze(0).contiguous()

        rho_v = float(args.ktd_rho_vis)
        self.M_vis = eye64 * rho_v
        self.L_vis = eye64 * math.sqrt(rho_v)
        self.A_td = torch.zeros(2, self.fdim, self.fdim, **f64)
        self.n_td = torch.zeros(2, **f64)
        self.w = torch.zeros(2, self.fdim, **f64)
        self.R_t = torch.zeros(2, **f64)
        self.nu_ema = torch.ones(2, **f64)
        self.nu_last = torch.ones(2, **f64)
        self.alpha_vis_last = torch.full((2,), float(args.ktd_alpha_vis_min), **f64)
        self.alpha_td_last = torch.full((2,), float(args.ktd_alpha_td_min), **f64)
        self.last_drift = torch.zeros(2, **f64)

        # FP32 in-graph KTD buffers & cached inverses
        self.M_vis_f32 = self.M_vis.float().clone()
        self.A_td_f32 = self.A_td.float().clone()
        self.n_td_f32 = self.n_td.float().clone()
        self.w_f32 = self.w.float().clone()
        self.R_t_f32 = self.R_t.float().clone()
        self.nu_ema_f32 = self.nu_ema.float().clone()
        self.nu_last_f32 = self.nu_last.float().clone()
        self.alpha_vis_last_f32 = self.alpha_vis_last.float().clone()
        self.alpha_td_last_f32 = self.alpha_td_last.float().clone()
        self.last_drift_f32 = self.last_drift.float().clone()
        self.L_vis_inv_f32 = (self._eye_f32 / math.sqrt(rho_v)).clone()
        self.A_bar_inv_f32 = self._eye_f32.clone()

        self.step_count = 0
        self.last_sigma_q = torch.zeros((), **f32)
        self.last_td_abs = torch.zeros((), **f32)
        self.last_trunk_loss = torch.zeros((), **f32)
        self.last_chol_ok = torch.ones((), **f32)

        # ---- True-GGN Matrix-Normal K-FAC Trunk State (6 linear blocks + 4x4 residual scalars) ----
        self._lin_layers = (
            critic.q0,
            critic.q_in,
            critic.up1,
            critic.down1,
            critic.up2,
            critic.down2,
        )
        self._res_params = (critic.r1, critic.p1, critic.r2, critic.p2)
        self._block_shapes = tuple(
            (layer.weight.shape[2], layer.weight.shape[1] + 1) for layer in self._lin_layers
        )

        self.A_ema = [torch.zeros(2, nin, nin, **f32) for _, nin in self._block_shapes]
        self.G_ema = [torch.zeros(2, nout, nout, **f32) for nout, _ in self._block_shapes]
        self.m_w = [torch.zeros(2, nout, nin, **f32) for nout, nin in self._block_shapes]
        self.H_res_ema = torch.zeros(2, 4, 4, **f32)
        self.m_res = torch.zeros(2, 4, **f32)

        self._eye_a = [torch.eye(nin, **f32).unsqueeze(0) for _, nin in self._block_shapes]
        self._eye_b = [torch.eye(nout, **f32).unsqueeze(0) for nout, _ in self._block_shapes]
        self._eye_res = torch.eye(4, **f32).unsqueeze(0)

        lam0 = float(args.crit_lam_init)
        s_lam0 = math.sqrt(lam0)
        self.lam_crit = torch.full((2,), lam0, **f32)
        self.B_d_inv = [
            (torch.eye(nout, **f32).unsqueeze(0).repeat(2, 1, 1) / s_lam0).contiguous()
            for nout, _ in self._block_shapes
        ]
        self.A_d_inv = [
            (torch.eye(nin, **f32).unsqueeze(0).repeat(2, 1, 1) / s_lam0).contiguous()
            for _, nin in self._block_shapes
        ]
        self.H_res_inv = (torch.eye(4, **f32).unsqueeze(0).repeat(2, 1, 1) / lam0).contiguous()

        self.kfac_step_t = torch.zeros((), **f32)
        self.crit_metrics = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0], **f32)
        self.total_lm_checks = torch.zeros((), **f32)
        self.total_lm_rejects = torch.zeros((), **f32)

        # Persistent step-32 trunk LM snapshot buffers (all in-place updated inside CUDA graph!)
        B = int(args.batch_size)
        self._lm_x = torch.zeros(B, critic.obs_dim, **f32)
        self._lm_a = torch.zeros(B, critic.act_dim, **f32)
        self._lm_fzs = torch.zeros(B, critic.zs_dim, **f32)
        self._lm_fzsa = torch.zeros(B, critic.zs_dim, **f32)
        self._lm_w_phi_n = torch.zeros(2, self.hdim, **f32)
        self._lm_y_centered_n = torch.zeros(2, B, **f32)
        self._lm_W_b = torch.ones(2, B, **f32)

        self._lm_pre_w = [layer.weight.detach().clone() for layer in self._lin_layers]
        self._lm_pre_b = [layer.bias.detach().clone() for layer in self._lin_layers]
        self._lm_pre_res = torch.zeros(2, 4, **f32)
        self._lm_D_total = [torch.zeros(2, nout, nin, **f32) for nout, nin in self._block_shapes]
        self._lm_D_td_eff = [torch.zeros(2, nout, nin, **f32) for nout, nin in self._block_shapes]
        self._lm_D_res_eff = torch.zeros(2, 4, **f32)
        self._lm_alpha1 = torch.zeros(2, **f32)
        self._lm_d1 = torch.zeros(2, **f32)
        self._lm_quad_m = torch.zeros(2, **f32)
        self._lm_active = torch.zeros(2, device=device, dtype=torch.bool)

        # Preallocated 0-d GPU scalar constants (zero H2D copies)
        self._t_zero = torch.tensor(0.0, **f32)
        self._t_half = torch.tensor(0.5, **f32)
        self._t_one = torch.tensor(1.0, **f32)
        self._t_lam_inc_rej = torch.tensor(float(args.crit_lam_inc_reject), **f32)
        self._t_lam_inc_low = torch.tensor(float(args.crit_lam_inc_low), **f32)
        self._t_lam_dec_high = torch.tensor(float(args.crit_lam_dec_high), **f32)

    def state_tensors(self) -> list[torch.Tensor]:
        """Every tensor mutated inside CUDA-graphed steps (for _capture_hybrid_graphs snapshot/restore)."""
        return [
            *list(self.critic.parameters()),
            self.M_vis_f32, self.A_td_f32, self.n_td_f32, self.w_f32, self.R_t_f32,
            self.nu_ema_f32, self.nu_last_f32, self.alpha_vis_last_f32, self.alpha_td_last_f32,
            self.last_drift_f32, self.last_sigma_q, self.last_td_abs, self.last_trunk_loss, self.last_chol_ok,
            *self.A_ema, *self.G_ema, *self.m_w, self.H_res_ema, self.m_res,
            self.kfac_step_t, self.lam_crit, self.crit_metrics, self.total_lm_checks, self.total_lm_rejects,
            self._lm_x, self._lm_a, self._lm_fzs, self._lm_fzsa,
            self._lm_w_phi_n, self._lm_y_centered_n, self._lm_W_b,
            *self._lm_pre_w, *self._lm_pre_b, self._lm_pre_res,
            *self._lm_D_total, *self._lm_D_td_eff, self._lm_D_res_eff,
            self._lm_alpha1, self._lm_d1, self._lm_quad_m, self._lm_active,
        ]

    # ---- KTD Helpers & Exact Prediction / Posterior Sampling --------------

    def augment64(self, phi: torch.Tensor) -> torch.Tensor:
        b_col = torch.full((2, phi.shape[1], 1), self.b_scale, device=phi.device, dtype=torch.float64)
        return torch.cat([phi.double(), b_col], dim=-1)

    def augment32(self, phi: torch.Tensor) -> torch.Tensor:
        b_col = torch.full((2, phi.shape[1], 1), self.b_scale, device=phi.device, dtype=torch.float32)
        return torch.cat([phi.float(), b_col], dim=-1)

    @torch.no_grad()
    def _cap_vis_precision(self) -> None:
        """Degeneracy-safe FP64 spectral saturation guaranteeing cond(M_vis) <= ktd_vis_max_cond."""
        rho_v = float(self.args.ktd_rho_vis)
        max_c = float(self.args.ktd_vis_max_cond)
        M_norm = (0.5 * (self.M_vis + self.M_vis.mT) * (1.0 / rho_v)) + self._eigh_jitter
        try:
            ev, V = torch.linalg.eigh(M_norm)
        except torch._C._LinAlgError:
            V, ev, _ = torch.linalg.svd(M_norm)
        ev_c = ev.clamp(min=1.0, max=max_c) * rho_v
        M_c = torch.bmm(V * ev_c.unsqueeze(1), V.mT)
        M_c = 0.5 * (M_c + M_c.mT)
        L_c, info = torch.linalg.cholesky_ex(M_c, check_errors=False)
        ok = (info == 0).view(2, 1, 1)
        self.M_vis.copy_(torch.where(ok, M_c, self.M_vis))
        self.L_vis.copy_(torch.where(ok, L_c, self.L_vis))

    @torch.no_grad()
    def predict_variance_from_features(self, phi: torch.Tensor) -> torch.Tensor:
        """Exact epistemic variance sigma_Q^2(s, a) = R_t * f^T M_vis^{-1} f of shape [B, 2] FP32."""
        F_aug = self.augment64(phi)
        Y = torch.linalg.solve_triangular(self.L_vis, F_aug.mT, upper=False)
        v = Y.square().sum(dim=1)  # [2, B]
        return (self.R_t.clamp_min(1e-24).unsqueeze(-1) * v).transpose(0, 1).float()

    @torch.no_grad()
    def predict_q_and_std(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        *,
        critic: KFACPreRMSNormCritic | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.critic if critic is None else critic
        phi = c.forward_features(x, a, zsa, zs, amp=False, detached=True)
        q = c.readout(phi, detached=True)
        var = self.predict_variance_from_features(phi)
        return q, var.clamp_min(1e-12).sqrt()

    @torch.no_grad()
    def sample_posterior_delta(self, generator: torch.Generator | None = None) -> torch.Tensor:
        """Exact 1-draw FP64 posterior sample dw_k = sqrt(R_t) * L_vis_k^{-T} z_k of shape [2, D+1] FP32."""
        z = torch.randn(2, self.fdim, 1, device=self.device, dtype=torch.float64, generator=generator)
        sol = torch.linalg.solve_triangular(self.L_vis.mT, z, upper=True).squeeze(-1)
        return (sol * self.R_t.clamp_min(1e-24).sqrt().unsqueeze(-1)).float()

    @torch.no_grad()
    def _compute_bellman_centered_and_H(
        self,
        phi_cur: torch.Tensor,
        phi_nxt: torch.Tensor,
        F_cur: torch.Tensor,
        F_nxt: torch.Tensor,
        w: torch.Tensor,
        r_vec: torch.Tensor,
        nd: torch.Tensor,
        sig_nxt: torch.Tensor,
        gamma: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute affine-shift-safe centered target y_centered = y_k - b_val and Bellman Jacobian H_bell.

        Under Q -> c*Q + b (r -> c*r + (1 - gamma*nd)*b), b_val -> c*b_val + b, so:
          r + (gamma*nd - 1)*b_val -> c*(r + (gamma*nd - 1)*b_val)  (exact +b cancellation!).
        Returns (y_centered [2, B], q_phi_cur [2, B], q_cur [2, B], H_bell [2, B, D+1]).
        """
        args = self.args
        B = phi_cur.shape[1]
        dt = w.dtype
        w_phi = w[:, : self.hdim].unsqueeze(-1)                         # [2, D, 1]
        b_val = (w[:, self.hdim] * self.b_scale).unsqueeze(-1)          # [2, 1]

        q_phi_cur = torch.bmm(phi_cur.to(dt), w_phi).squeeze(-1)        # [2, B]
        q_phi_nxt = torch.bmm(phi_nxt.to(dt), w_phi).squeeze(-1)        # [2, B]
        q_cur = q_phi_cur + b_val
        q_nxt_self = q_phi_nxt + b_val
        q_nxt_min = q_nxt_self.min(dim=0, keepdim=True).values          # [1, B]

        one_m_g = max(1.0 - gamma, 1e-4)
        lcb_pen = float(args.beta_td) * one_m_g * sig_nxt
        g_nd = (gamma * nd).view(1, B)

        if args.ktd_bellman_mode == "twin_min":
            q_nxt_centered = (q_nxt_min - b_val) - lcb_pen
            is_min = (q_nxt_self <= q_nxt_min + 1e-12).to(dt)
            H_bell = F_cur - (g_nd * is_min).unsqueeze(-1) * F_nxt
        else:
            twin_pen = float(args.twin_cons_scale) * one_m_g * F.relu(q_nxt_self - q_nxt_min)
            q_nxt_centered = q_phi_nxt - twin_pen - lcb_pen
            H_bell = F_cur - g_nd.unsqueeze(-1) * F_nxt

        y_centered = r_vec.view(1, B) + (g_nd - 1.0) * b_val + g_nd * q_nxt_centered
        return y_centered, q_phi_cur, q_cur, H_bell

    # ---- Exact FP64 Cold-Start KTD Readout Step ---------------------------

    @torch.no_grad()
    def readout_step_fp64(
        self,
        phi_cur: torch.Tensor,
        phi_nxt: torch.Tensor,
        r_rew: torch.Tensor,
        not_done: torch.Tensor,
        *,
        gamma: float = 0.99,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact FP64 257x257 online IV-KTD readout step (cold-start & standalone tests).

        Initializes stationary intercept w[:, D] on step 0 for bit-exact Q -> c*Q + b affine invariance.
        Returns FP32 (w_phi_n [2, D], y_centered_n [2, B], W_b [2, B], q_mean [()], td_abs [B, 2]).
        """
        args = self.args
        B = phi_cur.shape[1]
        inv_B = 1.0 / float(B)
        rho_v = float(args.ktd_rho_vis)

        F_cur = self.augment64(phi_cur)
        F_nxt = self.augment64(phi_nxt)
        r_vec = r_rew.reshape(B).double()
        nd = not_done.reshape(B).double()
        is_first = (self.step_count == 0)

        if is_first:
            # Exact affine-equivariant intercept init: b0 = mean(r) / mean(1 - gamma*nd)
            # Under r -> c*r + (1 - gamma*nd)*b, b0 -> c*b0 + b identically (even with terminals!).
            denom_b0 = (1.0 - gamma * nd).mean().clamp_min(1e-4)
            b0 = r_vec.mean() / denom_b0
            self.w[:, self.hdim].fill_(b0 / self.b_scale)

        if args.beta_td > 0.0 and not is_first:
            Y_nxt = torch.linalg.solve_triangular(self.L_vis, F_nxt.mT, upper=False)
            v_nxt = Y_nxt.square().sum(dim=1)
            sig_nxt = (self.R_t.clamp_min(1e-24).unsqueeze(-1) * v_nxt).clamp_min(1e-24).sqrt()
        else:
            sig_nxt = torch.zeros(2, B, device=self.device, dtype=torch.float64)

        y_centered, q_phi_cur, q_cur, H_bell = self._compute_bellman_centered_and_H(
            phi_cur, phi_nxt, F_cur, F_nxt, self.w, r_vec, nd, sig_nxt, gamma
        )
        e = y_centered - q_phi_cur  # exact (y_k - q_cur) with zero +b cancellation!

        nis_cap = float(args.ktd_nis_cap)
        if is_first:
            r_init = e.square().mean(dim=-1).clamp_min(1e-24)
            self.R_t.copy_(r_init)
            W_b = torch.ones_like(e)
            alpha_v_base = torch.full((2,), float(args.ktd_alpha_vis_min), device=self.device, dtype=torch.float64)
            alpha_v = alpha_v_base
            alpha_t = torch.full((2,), float(args.ktd_alpha_td_min), device=self.device, dtype=torch.float64)
            self.nu_last.fill_(1.0)
        else:
            Y_pred = torch.linalg.solve_triangular(self.L_vis, H_bell.mT, upper=False)
            v_1 = rho_v * Y_pred.square().sum(dim=1)
            S_pred = self.R_t.clamp_min(1e-24).unsqueeze(-1) * (1.0 + v_1)
            z2 = e.square() / S_pred.clamp_min(1e-24)

            nu_t = z2.clamp_max(nis_cap).mean(dim=-1)
            self.nu_last.copy_(nu_t)
            b_nu = float(args.ktd_nu_ema)
            self.nu_ema.mul_(1.0 - b_nu).add_(nu_t, alpha=b_nu)

            boost = float(args.ktd_kappa_nis) * (self.nu_ema - float(args.ktd_nis_deadzone)).clamp_min(0.0)
            drift_boost = float(args.ktd_kappa_drift) * self.last_drift
            alpha_v_base = (float(args.ktd_alpha_vis_min) + drift_boost).clamp(
                float(args.ktd_alpha_vis_min), float(args.ktd_alpha_max)
            )
            alpha_v = (alpha_v_base + boost).clamp(float(args.ktd_alpha_vis_min), float(args.ktd_alpha_max))
            alpha_t = (float(args.ktd_alpha_td_min) + boost + drift_boost).clamp(
                float(args.ktd_alpha_td_min), float(args.ktd_alpha_max)
            )
            c_hub = float(args.ktd_huber_c)
            W_b = (c_hub * z2.clamp_min(1e-24).rsqrt()).clamp_max(1.0)

            r_obs = (e.square() / (1.0 + v_1)).clamp_max(nis_cap * self.R_t.unsqueeze(-1)).mean(dim=-1)
            b_r = float(args.ktd_r_ema)
            self.R_t.mul_(1.0 - b_r).add_(r_obs, alpha=b_r).clamp_min_(1e-24)

        self.alpha_vis_last.copy_(alpha_v)
        self.alpha_td_last.copy_(alpha_t)

        # 1. Exact 257x257 visitation precision M_vis update
        av3 = alpha_v.view(2, 1, 1)
        gv3 = (rho_v * float(args.ktd_kappa_vis) * alpha_v_base).view(2, 1, 1)
        G_vis = torch.bmm((F_cur * W_b.unsqueeze(-1)).mT, F_cur) * inv_B
        self.M_vis.mul_(1.0 - av3).add_(self._eye * (av3 * rho_v)).add_(G_vis * gv3)
        if (self.step_count + 1) % max(1, int(args.ktd_vis_cap_freq)) == 0:
            self._cap_vis_precision()
            ok_v = torch.ones(2, device=self.device, dtype=torch.bool)
        else:
            L_v_new, info_v = torch.linalg.cholesky_ex(0.5 * (self.M_vis + self.M_vis.mT), check_errors=False)
            ok_v = (info_v == 0)
            self.L_vis.copy_(torch.where(ok_v.view(2, 1, 1), L_v_new, self.L_vis))

        # 2. Exact 257x257 online projected-Bellman operator A_td update + MAP solve
        at3 = alpha_t.view(2, 1, 1)
        G_td = torch.bmm((F_cur * W_b.unsqueeze(-1)).mT, H_bell) * inv_B
        self.n_td.mul_(1.0 - alpha_t).add_(1.0)
        self.A_td.mul_(1.0 - at3).add_(G_td)
        rho_p = float(args.ktd_rho_prior)
        rho_0 = float(args.ktd_rho_prior_init)
        A_reg = (
            self.A_td
            + (rho_p * self.n_td).view(2, 1, 1) * self._reg_mat
            + rho_0 * self._reg_mask_mat
        )
        g_td = torch.bmm(F_cur.mT, (W_b * e).unsqueeze(-1)) * inv_B
        rhs = g_td - (rho_p * self._reg_mask * self.w).unsqueeze(-1)
        dw_sol, info_td = torch.linalg.solve_ex(A_reg, rhs, check_errors=False)
        dw = dw_sol.squeeze(-1)

        dq_rms = torch.bmm(F_cur, dw.unsqueeze(-1)).squeeze(-1).square().mean(dim=-1).sqrt()
        e_rms = (W_b * e.square()).mean(dim=-1).clamp_min(1e-24).sqrt()
        max_dq = (2.0 / max(1.0 - gamma, 1e-4)) * e_rms
        ok_td = (info_td == 0) & torch.isfinite(dw).all(dim=-1) & (dq_rms <= max_dq)
        nlms_scale = 1.0 / (float(self.fdim) * self.n_td.clamp_min(1.0))
        dw_safe = g_td.squeeze(-1) * nlms_scale.unsqueeze(-1)
        dw_safe = torch.where(torch.isfinite(dw_safe), dw_safe, torch.zeros_like(dw_safe))
        dw = torch.where(ok_td.unsqueeze(-1), dw, dw_safe)
        self.w.add_(dw)

        # Sync FP32 readout weights into critic.q3
        self.critic.q3.weight.data[:, :, 0].copy_(self.w[:, : self.hdim].float())
        self.critic.q3.bias.data[:, 0, 0].copy_((self.w[:, self.hdim] * self.b_scale).float())

        # Strictly O(1), bit-exact Q -> c*Q + b invariant targets for K-FAC trunk
        y_centered_post, *_ = self._compute_bellman_centered_and_H(
            phi_cur, phi_nxt, F_cur, F_nxt, self.w, r_vec, nd, sig_nxt, gamma
        )
        inv_sqrt_R = self.R_t.clamp_min(1e-24).rsqrt()
        w_phi_n = (self.w[:, : self.hdim] * inv_sqrt_R.unsqueeze(-1)).float()
        y_centered_n = (y_centered_post * inv_sqrt_R.unsqueeze(-1)).float()
        W_b_f = W_b.float()

        self.step_count += 1
        self.last_chol_ok.copy_((ok_v & ok_td).all().to(torch.float32))
        self.last_sigma_q.copy_(sig_nxt.mean().float())
        td_abs = e.abs().transpose(0, 1).float()
        self.last_td_abs.copy_(td_abs.mean())
        return w_phi_n, y_centered_n, W_b_f, q_cur.mean().float(), td_abs

    # ---- Fast In-Graph FP32 KTD Readout Step (Zero cuSOLVER, Pure bmm!) ---

    @torch.no_grad()
    def readout_step_fp32(
        self,
        phi_cur: torch.Tensor,
        phi_nxt: torch.Tensor,
        r_rew: torch.Tensor,
        not_done: torch.Tensor,
        *,
        gamma: float = 0.99,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """100% CUDA-graphable FP32 IV-KTD step using amortized FP64-refreshed inverses + NLMS guard."""
        args = self.args
        B = phi_cur.shape[1]
        inv_B = 1.0 / float(B)
        rho_v = float(args.ktd_rho_vis)

        F_cur = self.augment32(phi_cur)
        F_nxt = self.augment32(phi_nxt)
        r_vec = r_rew.reshape(B).float()
        nd = not_done.reshape(B).float()

        if args.beta_td > 0.0:
            Y_nxt = torch.bmm(F_nxt, self.L_vis_inv_f32.mT)
            v_nxt = Y_nxt.square().sum(dim=-1)
            sig_nxt = (self.R_t_f32.clamp_min(1e-24).unsqueeze(-1) * v_nxt).clamp_min(1e-24).sqrt()
        else:
            sig_nxt = torch.zeros(2, B, device=self.device, dtype=torch.float32)

        y_centered, q_phi_cur, q_cur, H_bell = self._compute_bellman_centered_and_H(
            phi_cur, phi_nxt, F_cur, F_nxt, self.w_f32, r_vec, nd, sig_nxt, gamma
        )
        e = y_centered - q_phi_cur  # [2, B], affine-shift-free

        # Prediction variance & adaptive forgetting via cached L_vis_inv_f32 (1 bmm!)
        Y_pred = torch.bmm(H_bell, self.L_vis_inv_f32.mT)
        v_1 = rho_v * Y_pred.square().sum(dim=-1)
        S_pred = self.R_t_f32.clamp_min(1e-24).unsqueeze(-1) * (1.0 + v_1)
        z2 = e.square() / S_pred.clamp_min(1e-24)

        nis_cap = float(args.ktd_nis_cap)
        nu_t = z2.clamp_max(nis_cap).mean(dim=-1)
        self.nu_last_f32.copy_(nu_t)
        b_nu = float(args.ktd_nu_ema)
        self.nu_ema_f32.mul_(1.0 - b_nu).add_(nu_t, alpha=b_nu)

        boost = float(args.ktd_kappa_nis) * (self.nu_ema_f32 - float(args.ktd_nis_deadzone)).clamp_min(0.0)
        drift_boost = float(args.ktd_kappa_drift) * self.last_drift_f32
        alpha_v_base = (float(args.ktd_alpha_vis_min) + drift_boost).clamp(
            float(args.ktd_alpha_vis_min), float(args.ktd_alpha_max)
        )
        alpha_v = (alpha_v_base + boost).clamp(float(args.ktd_alpha_vis_min), float(args.ktd_alpha_max))
        alpha_t = (float(args.ktd_alpha_td_min) + boost + drift_boost).clamp(
            float(args.ktd_alpha_td_min), float(args.ktd_alpha_max)
        )
        c_hub = float(args.ktd_huber_c)
        W_b = (c_hub * z2.clamp_min(1e-24).rsqrt()).clamp_max(1.0)

        r_obs = (e.square() / (1.0 + v_1)).clamp_max(nis_cap * self.R_t_f32.clamp_min(1e-24).unsqueeze(-1)).mean(dim=-1)
        b_r = float(args.ktd_r_ema)
        self.R_t_f32.mul_(1.0 - b_r).add_(r_obs, alpha=b_r).clamp_min_(1e-24)

        self.alpha_vis_last_f32.copy_(alpha_v)
        self.alpha_td_last_f32.copy_(alpha_t)

        # 1. In-graph M_vis_f32 accumulation (exact spectral cap runs once per 32 steps in FP64)
        av3 = alpha_v.view(2, 1, 1)
        gv3 = (rho_v * float(args.ktd_kappa_vis) * alpha_v_base).view(2, 1, 1)
        G_vis = torch.bmm((F_cur * W_b.unsqueeze(-1)).mT, F_cur) * inv_B
        self.M_vis_f32.mul_(1.0 - av3).add_(self._eye_f32 * (av3 * rho_v)).add_(G_vis * gv3)

        # 2. In-graph A_td_f32 accumulation + cached n_td-scaled A_bar_inv_f32 solve + NLMS guard
        at3 = alpha_t.view(2, 1, 1)
        G_td = torch.bmm((F_cur * W_b.unsqueeze(-1)).mT, H_bell) * inv_B
        self.n_td_f32.mul_(1.0 - alpha_t).add_(1.0)
        self.A_td_f32.mul_(1.0 - at3).add_(G_td)

        rho_p = float(args.ktd_rho_prior)
        g_td = torch.bmm(F_cur.mT, (W_b * e).unsqueeze(-1)) * inv_B
        rhs = g_td - (rho_p * self._reg_mask_f32 * self.w_f32).unsqueeze(-1)
        inv_n_td = 1.0 / self.n_td_f32.clamp_min(1.0)
        dw = torch.bmm(self.A_bar_inv_f32, rhs).squeeze(-1) * inv_n_td.unsqueeze(-1)

        dq_rms = torch.bmm(F_cur, dw.unsqueeze(-1)).squeeze(-1).square().mean(dim=-1).sqrt()
        e_rms = (W_b * e.square()).mean(dim=-1).clamp_min(1e-24).sqrt()
        max_dq = (2.0 / max(1.0 - gamma, 1e-4)) * e_rms
        ok_td = torch.isfinite(dw).all(dim=-1) & (dq_rms <= max_dq)
        nlms_scale = inv_n_td / float(self.fdim)
        dw_safe = g_td.squeeze(-1) * nlms_scale.unsqueeze(-1)
        dw_safe = torch.where(torch.isfinite(dw_safe), dw_safe, torch.zeros_like(dw_safe))
        dw = torch.where(ok_td.unsqueeze(-1), dw, dw_safe)
        self.w_f32.add_(dw)

        # Sync readout weights into critic.q3
        self.critic.q3.weight.data[:, :, 0].copy_(self.w_f32[:, : self.hdim])
        self.critic.q3.bias.data[:, 0, 0].copy_(self.w_f32[:, self.hdim] * self.b_scale)

        # Centered O(1) invariant targets for analytical K-FAC trunk step
        y_centered_post, *_ = self._compute_bellman_centered_and_H(
            phi_cur, phi_nxt, F_cur, F_nxt, self.w_f32, r_vec, nd, sig_nxt, gamma
        )
        inv_sqrt_R = self.R_t_f32.clamp_min(1e-24).rsqrt()
        w_phi_n = self.w_f32[:, : self.hdim] * inv_sqrt_R.unsqueeze(-1)
        y_centered_n = y_centered_post * inv_sqrt_R.unsqueeze(-1)

        self.last_chol_ok.copy_(ok_td.all().to(torch.float32))
        self.last_sigma_q.copy_(sig_nxt.mean())
        td_abs = e.abs().transpose(0, 1)
        self.last_td_abs.copy_(td_abs.mean())
        return w_phi_n, y_centered_n, W_b, q_cur.mean(), td_abs

    @torch.no_grad()
    def refresh_ktd_fp64(self, *, from_fp32: bool = True) -> None:
        """Amortized once-per-32-step FP64 spectral cap & inverse refresh (L_vis_inv_f32, A_bar_inv_f32)."""
        if from_fp32:
            M_sym = 0.5 * (self.M_vis_f32.double() + self.M_vis_f32.double().mT)
            self.M_vis.copy_(M_sym)
            self.A_td.copy_(self.A_td_f32.double())
            self.n_td.copy_(self.n_td_f32.double())
            self.w.copy_(self.w_f32.double())
            self.R_t.copy_(self.R_t_f32.double().clamp_min(1e-24))
            self.nu_ema.copy_(self.nu_ema_f32.double())
            self.nu_last.copy_(self.nu_last_f32.double())
            self.alpha_vis_last.copy_(self.alpha_vis_last_f32.double())
            self.alpha_td_last.copy_(self.alpha_td_last_f32.double())
            self.last_drift.copy_(self.last_drift_f32.double())

        # Exact FP64 spectral saturation: cond(M_vis) <= ktd_vis_max_cond strictly
        self._cap_vis_precision()
        L_vis_inv64 = torch.linalg.solve_triangular(self.L_vis, self._eye, upper=False)
        self.L_vis_inv_f32.copy_(L_vis_inv64.float())

        # Exact FP64 inversion of n_td-normalized A_bar_reg = A_reg / n_td
        args = self.args
        n_safe = self.n_td.clamp_min(1.0)
        rho_p = float(args.ktd_rho_prior)
        rho_0 = float(args.ktd_rho_prior_init)
        A_reg = (
            self.A_td
            + (rho_p * n_safe).view(2, 1, 1) * self._reg_mat
            + rho_0 * self._reg_mask_mat
        )
        A_bar_reg = A_reg / n_safe.view(2, 1, 1)
        A_bar_inv64, info_a = torch.linalg.solve_ex(A_bar_reg, self._eye, check_errors=False)
        ok_a = (info_a == 0) & torch.isfinite(A_bar_inv64).all(dim=(-2, -1))
        self.A_bar_inv_f32.copy_(
            torch.where(ok_a.view(2, 1, 1), A_bar_inv64.float(), self.A_bar_inv_f32)
        )

        # Sync refreshed FP64 state back to FP32 in-graph buffers + critic.q3
        self.M_vis_f32.copy_(self.M_vis.float())
        self.A_td_f32.copy_(self.A_td.float())
        self.n_td_f32.copy_(self.n_td.float())
        self.w_f32.copy_(self.w.float())
        self.R_t_f32.copy_(self.R_t.float())
        self.nu_ema_f32.copy_(self.nu_ema.float())
        self.nu_last_f32.copy_(self.nu_last.float())
        self.alpha_vis_last_f32.copy_(self.alpha_vis_last.float())
        self.alpha_td_last_f32.copy_(self.alpha_td_last.float())
        self.last_drift_f32.copy_(self.last_drift.float())
        self.critic.q3.weight.data[:, :, 0].copy_(self.w[:, : self.hdim].float())
        self.critic.q3.bias.data[:, 0, 0].copy_((self.w[:, self.hdim] * self.b_scale).float())

    # ---- True-GGN Matrix-Normal K-FAC Trunk Step (100% Analytical, Zero Adam!) ----

    @torch.no_grad()
    def snapshot_trunk_pre_lm(
        self, x: torch.Tensor, a: torch.Tensor, fzsa: torch.Tensor, fzs: torch.Tensor
    ) -> None:
        """Snapshot pre-step trunk weights & probe batch inputs before the final step of a block."""
        self._lm_x.copy_(x)
        self._lm_a.copy_(a)
        self._lm_fzsa.copy_(fzsa)
        self._lm_fzs.copy_(fzs)
        for l, layer in enumerate(self._lin_layers):
            self._lm_pre_w[l].copy_(layer.weight.data)
            self._lm_pre_b[l].copy_(layer.bias.data)
        self._lm_pre_res[:, 0].copy_(self.critic.r1.data.view(2))
        self._lm_pre_res[:, 1].copy_(self.critic.p1.data.view(2))
        self._lm_pre_res[:, 2].copy_(self.critic.r2.data.view(2))
        self._lm_pre_res[:, 3].copy_(self.critic.p2.data.view(2))

    @torch.no_grad()
    def trunk_kfac_step_from_cache(
        self,
        cache: tuple,
        w_phi_n: torch.Tensor,
        y_centered_n: torch.Tensor,
        W_b: torch.Tensor,
        *,
        amp: bool = True,
        save_lm: bool = False,
    ) -> torch.Tensor:
        """1-pass analytical True-GGN Matrix-Normal K-FAC + 4x4 residual GN + nullspace L_rank step."""
        args = self.args
        phi = cache[-2]
        B = phi.shape[1]
        inv_B = 1.0 / float(B)

        # Pure Huber TD loss & residual e_n = q_phi_n - y_centered_n (exact Q -> c*Q + b invariant!)
        q_phi_n = (phi * w_phi_n.unsqueeze(1)).sum(dim=-1)  # [2, B]
        e_n = q_phi_n - y_centered_n                        # [2, B]
        e_eff = W_b * e_n.clamp(-3.0, 3.0)                  # [2, B]
        W_b_sqrt = W_b.clamp_min(0.0).sqrt()                # [2, B]
        loss_td = (W_b * F.huber_loss(q_phi_n, y_centered_n, reduction="none", delta=3.0)).mean()

        use_rank = (float(args.ktd_lam_rank) > 0.0) and (float(args.crit_c_rank) > 0.0)
        if use_rank:
            loss_rk, g_phi_rank = phi_rank_loss_and_grad(phi)
            trunk_loss = loss_td + float(args.ktd_lam_rank) * loss_rk
        else:
            g_phi_rank = None
            trunk_loss = loss_td

        # ONE batched [2, 2, B, ...] analytical backward pass through KFACPreRMSNormCritic!
        a_list, j_list, J_res, d_pre_rank_list = self.critic.backward_batched(
            cache, w_phi_n, g_phi_rank, amp=amp
        )

        self.kfac_step_t.add_(1.0)
        b1 = float(args.crit_beta1)
        b2 = float(args.crit_beta2)
        bc1 = (1.0 - torch.exp(self.kfac_step_t * math.log(b1))).clamp_min(1e-8) if b1 > 0.0 else self._t_one
        inv_bc1 = 1.0 / bc1
        rho_map = float(args.crit_rho_map)

        # True-GGN factors (A_hat, G_hat) + MAP-regularized TD gradients + K-FAC preconditioning
        D_raw_list: list[torch.Tensor] = []
        g_nomap_list: list[torch.Tensor] = []
        q_list: list[torch.Tensor] = []
        e_eff_3 = e_eff.unsqueeze(-1)
        w_sqrt_3 = W_b_sqrt.unsqueeze(-1)

        for l, layer in enumerate(self._lin_layers):
            al = a_list[l]
            jl = j_list[l]
            A_hat = inv_B * torch.bmm(al.mT, al)
            jl_w = jl * w_sqrt_3
            G_hat = inv_B * torch.bmm(jl_w.mT, jl_w)
            self.A_ema[l].mul_(1.0 - b2).add_(A_hat, alpha=b2)
            self.G_ema[l].mul_(1.0 - b2).add_(G_hat, alpha=b2)

            grad_nomap = inv_B * torch.bmm((jl * e_eff_3).mT, al)
            g_nomap_list.append(grad_nomap)
            if rho_map > 0.0:
                grad_td = grad_nomap.clone()
                grad_td[:, :, :-1].add_(layer.weight.data.mT, alpha=rho_map)
            else:
                grad_td = grad_nomap

            if b1 > 0.0:
                self.m_w[l].mul_(b1).add_(grad_td, alpha=1.0 - b1)
                m_hat = self.m_w[l] * inv_bc1
            else:
                m_hat = grad_td

            D_l = torch.bmm(torch.bmm(self.B_d_inv[l], m_hat), self.A_d_inv[l])
            D_raw_list.append(D_l)
            q_list.append((m_hat * D_l).sum(dim=(1, 2)).clamp_min(0.0))

        # Exact 4x4 Gauss-Newton for residual scalars (r1, p1, r2, p2)
        J_res_w = J_res * w_sqrt_3
        H_res_hat = inv_B * torch.bmm(J_res_w.mT, J_res_w)
        self.H_res_ema.mul_(1.0 - b2).add_(H_res_hat, alpha=b2)
        grad_res = inv_B * torch.bmm(J_res.mT, e_eff_3).squeeze(-1)  # [2, 4]
        if b1 > 0.0:
            self.m_res.mul_(b1).add_(grad_res, alpha=1.0 - b1)
            m_res_hat = self.m_res * inv_bc1
        else:
            m_res_hat = grad_res
        D_res_raw = torch.bmm(self.H_res_inv, m_res_hat.unsqueeze(-1)).squeeze(-1)  # [2, 4]
        q_res = (m_res_hat * D_res_raw).sum(dim=-1).clamp_min(0.0)
        q_list.append(q_res)

        # Cauchy-Schwarz cross-layer normalization L_eff in [1, 7] & LR-free eta=1.0 trust region
        sum_q = q_list[0] + q_list[1] + q_list[2] + q_list[3] + q_list[4] + q_list[5] + q_list[6]
        sum_sqrt_q = (
            q_list[0].clamp_min(1e-18).sqrt()
            + q_list[1].clamp_min(1e-18).sqrt()
            + q_list[2].clamp_min(1e-18).sqrt()
            + q_list[3].clamp_min(1e-18).sqrt()
            + q_list[4].clamp_min(1e-18).sqrt()
            + q_list[5].clamp_min(1e-18).sqrt()
            + q_list[6].clamp_min(1e-18).sqrt()
        )
        L_eff = (sum_sqrt_q.square() / sum_q.clamp_min(1e-12)).clamp(1.0, 7.0)  # [2]
        inv_L_eff = 1.0 / L_eff
        quad_m = sum_q * inv_L_eff                                              # [2]
        active = quad_m > 1e-12
        alpha_tr = torch.sqrt((2.0 * float(args.delta_tr_crit)) / quad_m.clamp_min(1e-12)).clamp_max(1.0)
        alpha_1 = torch.where(active, alpha_tr, self._t_zero)                   # [2]

        # Nullspace-projected L_rank (zero extra Cholesky!) + relative norm cap + apply eta=1.0 step
        inv_L_3 = inv_L_eff.view(2, 1, 1)
        alpha_3 = alpha_1.view(2, 1, 1)
        lam_rk_3 = (float(args.ktd_lam_rank) * self.lam_crit).view(2, 1, 1)
        c_rank = float(args.crit_c_rank)

        d1_td = torch.zeros(2, device=self.device, dtype=torch.float32)
        drift_acc = torch.zeros(2, device=self.device, dtype=torch.float32)
        rk_ratio_acc = torch.zeros(2, device=self.device, dtype=torch.float32)

        for l, layer in enumerate(self._lin_layers):
            D_td_eff = D_raw_list[l] * inv_L_3
            d1_td = d1_td + (g_nomap_list[l] * D_td_eff).sum(dim=(1, 2))
            if use_rank and d_pre_rank_list is not None:
                grad_rk_l = torch.bmm(d_pre_rank_list[l].mT, a_list[l])
                D_rk_raw = lam_rk_3 * torch.bmm(torch.bmm(self.B_d_inv[l], grad_rk_l), self.A_d_inv[l])
                n_td = D_td_eff.flatten(1).norm(dim=1)
                n_rk = D_rk_raw.flatten(1).norm(dim=1).clamp_min(1e-12)
                rk_scale = (c_rank * n_td / n_rk).clamp_max(1.0)
                D_rk = D_rk_raw * rk_scale.view(2, 1, 1)
                D_tot = D_td_eff + D_rk
                rk_ratio_acc = rk_ratio_acc + (D_rk.flatten(1).norm(dim=1) / n_td.clamp_min(1e-12))
            else:
                D_tot = D_td_eff

            upd_w = alpha_3 * D_tot[:, :, :-1].mT
            upd_b = alpha_3 * D_tot[:, :, -1:].mT
            layer.weight.data.sub_(upd_w)
            layer.bias.data.sub_(upd_b)

            # Relative trunk parameter step strictly over the 6 linear weight matrices (/ 6.0)
            drift_acc = drift_acc + (
                upd_w.square().mean(dim=(1, 2)) / layer.weight.data.square().mean(dim=(1, 2)).clamp_min(1e-8)
            ).sqrt()

            if save_lm:
                self._lm_D_td_eff[l].copy_(D_td_eff)
                self._lm_D_total[l].copy_(D_tot)

        D_res_eff = D_res_raw * inv_L_eff.unsqueeze(-1)
        d1_td = d1_td + (grad_res * D_res_eff).sum(dim=-1)
        upd_res = alpha_1.unsqueeze(-1) * D_res_eff
        self.critic.r1.data.sub_(upd_res[:, 0].view(2, 1, 1))
        self.critic.p1.data.sub_(upd_res[:, 1].view(2, 1, 1))
        self.critic.r2.data.sub_(upd_res[:, 2].view(2, 1, 1))
        self.critic.p2.data.sub_(upd_res[:, 3].view(2, 1, 1))

        drift_val = drift_acc * (1.0 / 6.0)
        self.last_drift_f32.copy_(drift_val)
        self.last_drift.copy_(drift_val.double())
        self.last_trunk_loss.copy_(trunk_loss)

        self.crit_metrics[1].copy_(alpha_1.mean())
        self.crit_metrics[2].copy_(quad_m.clamp_min(0.0).sqrt().mean())
        self.crit_metrics[3].copy_(L_eff.mean())
        self.crit_metrics[6].copy_((rk_ratio_acc * (1.0 / 6.0)).mean())

        if save_lm:
            self._lm_w_phi_n.copy_(w_phi_n)
            self._lm_y_centered_n.copy_(y_centered_n)
            self._lm_W_b.copy_(W_b)
            self._lm_D_res_eff.copy_(D_res_eff)
            self._lm_alpha1.copy_(alpha_1)
            self._lm_d1.copy_(d1_td)
            self._lm_quad_m.copy_(quad_m)
            self._lm_active.copy_(active)

        return trunk_loss

    # ---- Once-Per-32-Step Block LM Verification & GPU Cholesky Refresh ----

    @torch.no_grad()
    def verify_trunk_block_lm(self, *, amp: bool = True) -> None:
        """Exact once-per-block LM check on pure Huber TD loss (NOT L_rank) + 1 parabolic backtrack."""
        args = self.args
        active = self._lm_active
        alpha_1 = self._lm_alpha1
        w_phi_n = self._lm_w_phi_n
        y_c_n = self._lm_y_centered_n
        W_b = self._lm_W_b

        def _eval_td_loss(alpha_vec: torch.Tensor) -> torch.Tensor:
            a3 = alpha_vec.view(2, 1, 1)
            w_cand = [self._lm_pre_w[l] - a3 * self._lm_D_total[l][:, :, :-1].mT for l in range(6)]
            b_cand = [self._lm_pre_b[l] - a3 * self._lm_D_total[l][:, :, -1:].mT for l in range(6)]
            res_cand = self._lm_pre_res - alpha_vec.unsqueeze(-1) * self._lm_D_res_eff
            phi = self.critic.forward_features_custom_weights(
                self._lm_x, self._lm_a, self._lm_fzsa, self._lm_fzs,
                w_cand, b_cand, res_cand, amp=amp,
            )
            q_phi_n = (phi * w_phi_n.unsqueeze(1)).sum(dim=-1)
            return (W_b * F.huber_loss(q_phi_n, y_c_n, reduction="none", delta=3.0)).mean(dim=-1)  # [2]

        # Pre-step loss L_0 and post-step loss L_1 (exact pure Huber TD objective)
        L_0 = _eval_td_loss(torch.zeros_like(alpha_1))
        phi_1 = self.critic.forward_features(self._lm_x, self._lm_a, self._lm_fzsa, self._lm_fzs, amp=amp, detached=True)
        q_1 = (phi_1 * w_phi_n.unsqueeze(1)).sum(dim=-1)
        L_1 = (W_b * F.huber_loss(q_1, y_c_n, reduction="none", delta=3.0)).mean(dim=-1)
        actual_dL_1 = L_0 - L_1  # [2], positive = loss decreased

        # Exact Cauchy-Schwarz undamped GGN quadratic model d2 using current bias-corrected (G_l, A_l, H_res)
        b2 = float(args.crit_beta2)
        bc2 = (1.0 - torch.exp(self.kfac_step_t.clamp_min(1.0) * math.log(1.0 - b2))).clamp_min(1e-8)
        inv_bc2 = 1.0 / bc2
        sqrt_c_sum = torch.zeros(2, device=self.device, dtype=torch.float32)
        for l in range(6):
            G_l = 0.5 * (self.G_ema[l] + self.G_ema[l].mT) * inv_bc2
            A_l = 0.5 * (self.A_ema[l] + self.A_ema[l].mT) * inv_bc2
            D_l = self._lm_D_td_eff[l]
            c_l = (D_l * torch.bmm(torch.bmm(G_l, D_l), A_l)).sum(dim=(1, 2)).clamp_min(0.0)
            sqrt_c_sum = sqrt_c_sum + c_l.clamp_min(1e-18).sqrt()
        H_res_bc = 0.5 * (self.H_res_ema + self.H_res_ema.mT) * inv_bc2
        c_res = (self._lm_D_res_eff * torch.bmm(H_res_bc, self._lm_D_res_eff.unsqueeze(-1)).squeeze(-1)).sum(dim=-1).clamp_min(0.0)
        sqrt_c_sum = sqrt_c_sum + c_res.clamp_min(1e-18).sqrt()
        d2_eff = sqrt_c_sum.square()

        d1_for_m = torch.where(self._lm_d1 > 0.0, self._lm_d1, self._lm_quad_m).clamp_min(0.0)
        pred_dL_1 = torch.maximum(
            alpha_1 * d1_for_m - 0.5 * alpha_1 * alpha_1 * d2_eff,
            0.25 * alpha_1 * d1_for_m,
        )
        rho_1 = actual_dL_1 / pred_dL_1.clamp_min(1e-8)

        # 1 exact parabolic backtrack candidate along ray D_total
        d1_pos = self._lm_d1.clamp_min(0.0)
        denom = (alpha_1 * d1_pos - actual_dL_1).clamp_min(1e-8)
        alpha_2 = torch.minimum((0.5 * alpha_1 * alpha_1 * d1_pos / denom).clamp_min(0.0), 0.5 * alpha_1)
        L_2 = _eval_td_loss(alpha_2)
        actual_dL_2 = L_0 - L_2

        use_c1 = active & (actual_dL_1 > 0.0) & (~((rho_1 < 0.25) & (actual_dL_2 > actual_dL_1)))
        use_c2 = active & (~use_c1) & (actual_dL_2 > 0.0)
        alpha_eff = torch.where(use_c1, alpha_1, torch.where(use_c2, alpha_2, self._t_zero))
        actual_dL_eff = torch.where(use_c1, actual_dL_1, torch.where(use_c2, actual_dL_2, self._t_zero))
        rejected = active & (~use_c1) & (~use_c2)

        # Commit final per-twin trunk weights (exact no-op on twin k when use_c1[k] is True)
        a_eff_3 = alpha_eff.view(2, 1, 1)
        act_3 = active.view(2, 1, 1)
        for l, layer in enumerate(self._lin_layers):
            w_fin = self._lm_pre_w[l] - a_eff_3 * self._lm_D_total[l][:, :, :-1].mT
            b_fin = self._lm_pre_b[l] - a_eff_3 * self._lm_D_total[l][:, :, -1:].mT
            layer.weight.data.copy_(torch.where(act_3, w_fin, layer.weight.data))
            layer.bias.data.copy_(torch.where(act_3, b_fin, layer.bias.data))
        res_fin = self._lm_pre_res - alpha_eff.unsqueeze(-1) * self._lm_D_res_eff
        self.critic.r1.data.copy_(torch.where(act_3, res_fin[:, 0].view(2, 1, 1), self.critic.r1.data))
        self.critic.p1.data.copy_(torch.where(act_3, res_fin[:, 1].view(2, 1, 1), self.critic.p1.data))
        self.critic.r2.data.copy_(torch.where(act_3, res_fin[:, 2].view(2, 1, 1), self.critic.r2.data))
        self.critic.p2.data.copy_(torch.where(act_3, res_fin[:, 3].view(2, 1, 1), self.critic.p2.data))

        if float(args.crit_beta1) > 0.0:
            mom_scale_3 = torch.where(rejected, self._t_half, self._t_one).view(2, 1, 1)
            for l in range(6):
                self.m_w[l].mul_(mom_scale_3)
            self.m_res.mul_(torch.where(rejected, self._t_half, self._t_one).unsqueeze(-1))

        # Trust-region-consistent 4-regime adaptive lam_crit update (per twin)
        tr_binding = self._lm_quad_m > (2.0 * float(args.delta_tr_crit))
        lam_mult_active = torch.where(
            actual_dL_1 <= 0.0,
            self._t_lam_inc_rej,
            torch.where(
                (rho_1 < 0.25) | tr_binding,
                self._t_lam_inc_low,
                torch.where((rho_1 > 0.75) & (alpha_1 >= 0.99), self._t_lam_dec_high, self._t_one),
            ),
        )
        lam_mult = torch.where(active, lam_mult_active, self._t_one)
        self.lam_crit.copy_((self.lam_crit * lam_mult).clamp(args.crit_lam_min, args.crit_lam_max))

        act_f = active.to(torch.float32).mean()
        rej_f = rejected.to(torch.float32).mean()
        self.total_lm_checks.add_(act_f)
        self.total_lm_rejects.add_(rej_f)
        self.crit_metrics[0].copy_(
            torch.where(active.any(), rho_1.clamp(-10.0, 10.0).mean(), self.crit_metrics[0])
        )
        self.crit_metrics[1].copy_(alpha_eff.mean())
        self.crit_metrics[4].copy_(
            torch.where(active.any(), 0.90 * self.crit_metrics[4] + 0.10 * rej_f, self.crit_metrics[4])
        )
        self.crit_metrics[7].copy_(actual_dL_eff.mean())
        self.crit_metrics[8].copy_(pred_dL_1.mean())

    @torch.no_grad()
    def refresh_kfac_factors(self) -> None:
        """Fast GPU Cholesky factor refresh (NO eigh on 769x769! ~0.85 ms per 32 steps)."""
        args = self.args
        b2 = float(args.crit_beta2)
        bc2 = (1.0 - torch.exp(self.kfac_step_t.clamp_min(1.0) * math.log(1.0 - b2))).clamp_min(1e-8)
        inv_bc2 = 1.0 / bc2
        lam = self.lam_crit.clamp(args.crit_lam_min, args.crit_lam_max)
        s_lam = lam.sqrt().view(2, 1, 1)

        cond_max = torch.ones((), device=self.device, dtype=torch.float32)
        for l, (nout, nin) in enumerate(self._block_shapes):
            G_l = 0.5 * (self.G_ema[l] + self.G_ema[l].mT) * inv_bc2
            A_l = 0.5 * (self.A_ema[l] + self.A_ema[l].mT) * inv_bc2
            tr_g = (G_l.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(nout)).clamp_min(1e-12)
            tr_a = (A_l.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / float(nin)).clamp_min(1e-12)
            pi_l = torch.sqrt(tr_g / tr_a).clamp(1e-4, 1e4).view(2, 1, 1)

            B_d = G_l + (pi_l * s_lam) * self._eye_b[l]
            A_d = A_l + (s_lam / pi_l) * self._eye_a[l]
            B_inv, c_b = _cholesky_inv_spd(B_d, self._eye_b[l], self.B_d_inv[l])
            A_inv, c_a = _cholesky_inv_spd(A_d, self._eye_a[l], self.A_d_inv[l])
            self.B_d_inv[l].copy_(B_inv)
            self.A_d_inv[l].copy_(A_inv)
            cond_max = torch.maximum(cond_max, torch.maximum(c_b, c_a))

        # Exact 4x4 Gauss-Newton inverse for residual scalars (r1, p1, r2, p2)
        H_res_bc = 0.5 * (self.H_res_ema + self.H_res_ema.mT) * inv_bc2
        H_res_d = H_res_bc + lam.view(2, 1, 1) * self._eye_res
        H_res_inv, c_res = _cholesky_inv_spd(H_res_d, self._eye_res, self.H_res_inv)
        self.H_res_inv.copy_(H_res_inv)
        cond_max = torch.maximum(cond_max, c_res)
        self.crit_metrics[5].copy_(cond_max)

    # ---- Convenience Full Step (Standalone / Unit Tests) ------------------

    def step(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        r_rew: torch.Tensor,
        not_done: torch.Tensor,
        x_next: torch.Tensor,
        a_next: torch.Tensor,
        zsa_next: torch.Tensor,
        zs_next: torch.Tensor,
        *,
        critic_target: KFACPreRMSNormCritic | None = None,
        gamma: float = 0.99,
        use_amp: bool | None = None,
        update_trunk: bool = True,
        use_fast_fp32: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full decomposed Zero-Adam critic step (IV-KTD readout + 1-pass analytical K-FAC trunk)."""
        args = self.args
        amp = bool(args.critic_amp_fp16) if use_amp is None else bool(use_amp)
        inv_freq = max(1, int(args.critic_inv_freq))
        is_block_end = ((self.step_count + 1) % inv_freq == 0)

        with torch.no_grad():
            phi_cur, cache = self.critic.forward_with_cache(x, a, zsa, zs, amp=amp)
            tgt_net = self.critic if (critic_target is None or args.tau_targ >= 1.0) else critic_target
            phi_nxt = tgt_net.forward_features(x_next, a_next, zsa_next, zs_next, amp=amp, detached=True)

            if use_fast_fp32 and self.step_count >= int(args.ktd_cold_start_steps):
                w_phi_n, y_centered_n, W_b, q_mean, td_abs = self.readout_step_fp32(
                    phi_cur, phi_nxt, r_rew, not_done, gamma=gamma
                )
                self.step_count += 1
            else:
                w_phi_n, y_centered_n, W_b, q_mean, td_abs = self.readout_step_fp64(
                    phi_cur, phi_nxt, r_rew, not_done, gamma=gamma
                )

            if update_trunk:
                if is_block_end:
                    self.snapshot_trunk_pre_lm(x, a, zsa, zs)
                c_loss = self.trunk_kfac_step_from_cache(
                    cache, w_phi_n, y_centered_n, W_b, amp=amp, save_lm=is_block_end
                )
                if self.step_count == 1:
                    self.refresh_kfac_factors()
                elif is_block_end:
                    self.verify_trunk_block_lm(amp=amp)
                    self.refresh_kfac_factors()
            else:
                c_loss = torch.zeros((), device=self.device, dtype=torch.float32)

            if is_block_end:
                self.refresh_ktd_fp64(from_fp32=(use_fast_fp32 and self.step_count > int(args.ktd_cold_start_steps)))

            if critic_target is not None and critic_target is not self.critic:
                tau = float(args.tau_targ)
                if tau >= 1.0:
                    for pt, p in zip(critic_target.parameters(), self.critic.parameters()):
                        pt.data.copy_(p.data)
                elif tau > 0.0:
                    for pt, p in zip(critic_target.parameters(), self.critic.parameters()):
                        pt.data.lerp_(p.data, tau)

        return c_loss, q_mean, td_abs

    @torch.no_grad()
    def diagnostics(self) -> dict[str, torch.Tensor]:
        M_v = 0.5 * (self.M_vis + self.M_vis.mT)
        ev_v = torch.linalg.eigvalsh(M_v)
        cond_vis = (ev_v[:, -1] / ev_v[:, 0].clamp_min(1e-18)).max()

        n_b = self.n_td.clamp_min(1.0)
        A_bar = self.A_td / n_b.view(2, 1, 1) + float(self.args.ktd_rho_prior) * self._reg_mat
        sv_b = torch.linalg.svdvals(A_bar)
        cond_td = (sv_b[:, 0] / sv_b[:, -1].clamp_min(1e-18)).max()

        chol_rec = torch.bmm(self.L_vis, self.L_vis.mT)
        chol_err = (chol_rec - M_v).abs().max() / M_v.abs().max().clamp_min(1e-18)
        cm = self.crit_metrics
        return {
            "ktd/nu_ema": self.nu_ema.mean().float(),
            "ktd/nu_last": self.nu_last.mean().float(),
            "ktd/alpha_vis": self.alpha_vis_last.mean().float(),
            "ktd/alpha_td": self.alpha_td_last.mean().float(),
            "ktd/R_sqrt": self.R_t.clamp_min(1e-24).sqrt().mean().float(),
            "ktd/n_td": self.n_td.mean().float(),
            "ktd/cond_vis": cond_vis.float(),
            "ktd/cond_td": cond_td.float(),
            "ktd/cond_max": torch.maximum(cond_vis, cond_td).float(),
            "ktd/chol_err": chol_err.float(),
            "ktd/chol_ok": self.last_chol_ok,
            "ktd/sigma_q": self.last_sigma_q,
            "ktd/drift": self.last_drift.mean().float(),
            "crit_kfac/lam_crit": self.lam_crit.mean(),
            "crit_kfac/rho_lm": cm[0],
            "crit_kfac/alpha_eff": cm[1],
            "crit_kfac/quad_norm": cm[2],
            "crit_kfac/l_eff": cm[3],
            "crit_kfac/reject_frac": cm[4],
            "crit_kfac/cond_max": cm[5],
            "crit_kfac/rank_ratio": cm[6],
            "crit_kfac/dL_actual": cm[7],
            "crit_kfac/dL_pred": cm[8],
        }


# ---------------------------------------------------------------------------
# Fast Single-Graph 32-Step Zero-Adam KTD + K-FAC + LR-Free Actor Agent
# ---------------------------------------------------------------------------


def _build_kfac_ktd_critic(args: Args, obs_dim: int, act_dim: int, device: torch.device) -> nn.Module:
    return KFACPreRMSNormCritic(
        obs_dim, act_dim, args.zs_dim, args.critic_hidden_dim, args.critic_situglu_dim,
        final_rms_norm=args.final_rms_norm, zero_init_head=True, q0_init_scale=args.ktd_q0_init_scale,
    ).to(device)


class BNGKFACKTDAgent(ktd_mod.KTDReadoutAgent):
    """Zero-Adam second-order continuous-control agent with ONE 32-step KTD+KFAC+Actor CUDA graph."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        orig_builder = td7._build_critic
        td7._build_critic = _build_kfac_ktd_critic
        try:
            td7.TD7CleanAgent.__init__(self, raw_obs_dim, act_dim, args, device)
        finally:
            td7._build_critic = orig_builder
        self._epi_stats = {"n": 0, "da_rms_raw": 0.0, "cap_hit": 0.0, "cos": 0.0}

    def make_host_policy(self, num_envs: int) -> LRFreeHostPolicy:
        return LRFreeHostPolicy(self, num_envs)

    def _init_engine(self, maybe_compile) -> None:
        if self.args.compile:
            torch._dynamo.config.trace_autograd_ops = True

        args, device = self.args, self.device
        B, S, A = args.batch_size, self.obs_dim, self.act_dim
        D, Z = args.critic_hidden_dim, args.zs_dim
        B_h = min(args.curv_batch_size, B)
        bs = max(1, int(args.curv_freq) * int(args.policy_freq))
        self.graph_block_size = bs
        bf = dict(device=device, dtype=torch.float16)
        f32 = dict(device=device, dtype=torch.float32)

        self._B = B
        self._DW_K = 64 if B % 64 == 0 else (32 if B % 32 == 0 else 16)
        self._S_PAD = _next_pow2_min(S, 16)
        self._A_PAD = _next_pow2_min(A, 16)
        self._OANO_DIM = 2 * S + A
        self._ZSA_IN_DIM = 256 + A

        # 1. SALE Representation Encoder (Triton FP16 when dims=256)
        custom_objs = []
        torch_opts = []
        if self.use_triton_encoder:
            self.encoder_opt = FlatMasterShadowState(self.encoder, lr=args.encoder_lr)
            custom_objs.append(self.encoder_opt)
            self._e_obs = torch.zeros(B, S, **bf)
            self._e_p1 = torch.zeros(B, 256, **bf)
            self._e_h1 = torch.zeros(2 * B, 256, **bf)
            self._e_p2 = torch.zeros(B, 256, **bf)
            self._e_h2 = torch.zeros(2 * B, 256, **bf)
            self._e_p3 = torch.zeros(B, 256, **f32)
            self._e_dinv = torch.zeros(B, **f32)
            self._e_zso = torch.zeros(B, 256, **bf)
            self._e_zain = torch.zeros(B, self._ZSA_IN_DIM, **bf)
            self._e_zsn = torch.zeros(B, 256, **f32)
            self._e_zp1 = torch.zeros(B, 256, **bf)
            self._e_zh1 = torch.zeros(B, 256, **bf)
            self._e_zp2 = torch.zeros(B, 256, **bf)
            self._e_zh2 = torch.zeros(B, 256, **bf)
            self._e_dpred = torch.zeros(B, 256, **bf)
            self._e_dzp2 = torch.zeros(B, 256, **bf)
            self._e_dzp1 = torch.zeros(B, 256, **bf)
            self._e_dp3 = torch.zeros(B, 256, **bf)
            self._e_dp2 = torch.zeros(B, 256, **bf)
            self._e_dp1 = torch.zeros(B, 256, **bf)
        else:
            self.encoder_opt = None
            self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr, fused=True)
            torch_opts.append(self.encoder_optimizer)
            self._encoder_loss_compiled = maybe_compile(self._encoder_loss_fn)

        # 2. ZERO-Adam Critic (IV-KTD + 1-Pass True-GGN K-FAC) & ZERO-Adam LR-Free LM Actor
        self.critic_opt = None
        self.actor_opt = None
        self.critic_optimizer = None
        self.actor_optimizer = None
        self.critic.requires_grad_(False)

        self.ktd = KTDKFACCriticOptimizer(self.critic, args, device)
        self.bng = FastLRFreeActorHAABNGOptimizer(self.layout, self.mu, args, device)

        # 3. Static Block & Epistemic Buffers
        tb = bs * B
        self._blk_ind = torch.zeros(tb, device=device, dtype=torch.long)
        self._blk_x = torch.zeros(tb, S, **f32)
        self._blk_a = torch.zeros(tb, A, **f32)
        self._blk_fzs = torch.zeros(tb, Z, **f32)
        self._blk_fzsa = torch.zeros(tb, Z, **f32)
        self._blk_r = torch.zeros(tb, **f32)
        self._blk_nd = torch.zeros(tb, **f32)
        self._blk_xn = torch.zeros(tb, S, **f32)
        self._blk_an = torch.zeros(tb, A, **f32)
        self._blk_fzsn = torch.zeros(tb, Z, **f32)
        self._blk_fzsan = torch.zeros(tb, Z, **f32)

        fdim = self.ktd.fdim
        self._st_L_vis_inv = self.ktd.L_vis_inv_f32.clone()
        self._st_R_t = torch.zeros(2, **f32)
        self._lm_w_norm = torch.ones(B, **f32)
        self.actor_sigma_q = torch.zeros((), **f32)
        self.actor_w_eff = torch.ones((), **f32)

        self._curv_x = torch.zeros(B, S, **f32)
        self._curv_fzs = torch.zeros(B, Z, **f32)
        self._single_actor_since_curv = 0
        self._cg_grad_a = torch.zeros(B_h, A, **f32)
        self._cg_H_aa = torch.zeros(B_h, A, A, **f32)
        self._cg_u_sub = torch.zeros(B_h, A, **f32)
        M_b = self.layout.branch_hidden
        self._cg_dg1 = torch.zeros(B_h, M_b, **f32)
        self._cg_du1 = torch.zeros(B_h, M_b, **f32)
        self._cg_dg2 = torch.zeros(B_h, M_b, **f32)
        self._cg_du2 = torch.zeros(B_h, M_b, **f32)
        self._cg_A_hats = [torch.zeros(ni, ni, **f32) for _, ni in self.bng.block_dims]
        self._cg_x_acts_sub = [torch.zeros(B_h, ni, **f32) for _, ni in self.bng.block_dims]

        # 4. Compile Hot Single-Step Kernels (fast ~5s compile, zero Python overhead inside graph!)
        self._ktd_precompute_fn_c = maybe_compile(self._ktd_precompute_fn)
        self._kfac_fp32_step_c = maybe_compile(self._kfac_fp32_step_fn)
        self._kfac_fp32_step_lm_c = maybe_compile(self._kfac_fp32_step_lm_fn)
        self._actor_step_fn_c = maybe_compile(self._fast_actor_step_fn)
        self._curv_part1_fn_c = maybe_compile(self._fast_curv_part1_fn)

        # 5. ONE Single 32-Step CUDA Graph: Precompute + 32x Enc + 32x (FP32 KTD + KFAC + LAP + Actor) + Curv1
        self._gfn_block32 = self._make_single_block_graph_fn(bs)
        if args.use_cuda_graphs:
            state_tensors = [
                self.replay.priority, self.replay.max_priority,
                self.running_max, self.running_min, self.tau_a, self.metrics,
                self._blk_ind, self._blk_x, self._blk_a, self._blk_fzs, self._blk_fzsa,
                self._blk_r, self._blk_nd, self._blk_xn, self._blk_an, self._blk_fzsn, self._blk_fzsan,
                self._st_L_vis_inv, self._st_R_t, self._lm_w_norm, self.actor_sigma_q, self.actor_w_eff,
                self._curv_x, self._curv_fzs,
                self._cg_grad_a, self._cg_H_aa, self._cg_u_sub,
                self._cg_dg1, self._cg_du1, self._cg_dg2, self._cg_du2,
                *self._cg_A_hats, *self._cg_x_acts_sub,
                *self.ktd.state_tensors(),
                *list(self.critic_target.parameters()),
                *self.bng.state_tensors(),
            ]
            self._graphs = _capture_hybrid_graphs([self._gfn_block32], custom_objs, torch_opts, state_tensors, warmup=3)
            self._replay_window = ReplayWindow(depth=2) if torch.version.hip else None
        else:
            self._graphs = None
            self._replay_window = None

    @torch.no_grad()
    def _sync_ktd_vis_inv(self) -> None:
        self._st_L_vis_inv.copy_(self.ktd.L_vis_inv_f32)
        self._st_R_t.copy_(self.ktd.R_t_f32)

    def _kfac_fp32_step_core(
        self, ind, x, a, fzs, fzsa, r_v, nd_v, xn, an, fzsn, fzsan, *, save_lm: bool
    ) -> None:
        args = self.args
        amp = bool(args.critic_amp_fp16)
        with torch.no_grad():
            if save_lm:
                self.ktd.snapshot_trunk_pre_lm(x, a, fzsa, fzs)
            phi_cur, cache = self.critic.forward_with_cache(x, a, fzsa, fzs, amp=amp)
            tgt_net = self.critic if args.tau_targ >= 1.0 else self.critic_target
            phi_nxt = tgt_net.forward_features(xn, an, fzsan, fzsn, amp=amp, detached=True)

            w_phi_n, y_centered_n, W_b, q_mean, td_abs = self.ktd.readout_step_fp32(
                phi_cur, phi_nxt, r_v, nd_v, gamma=args.gamma
            )
            c_loss = self.ktd.trunk_kfac_step_from_cache(
                cache, w_phi_n, y_centered_n, W_b, amp=amp, save_lm=save_lm
            )
            if args.tau_targ < 1.0:
                tau = float(args.tau_targ)
                for pt, p in zip(self.critic_target.parameters(), self.critic.parameters()):
                    pt.data.lerp_(p.data, tau)

            td_max = td_abs.max(dim=1).values
            priority = td_max.clamp_min(args.min_priority).pow(args.lap_alpha)
            self.replay.priority[ind] = priority
            torch.maximum(self.replay.max_priority, priority.max(), out=self.replay.max_priority)
            if save_lm:
                self.metrics[1].copy_(c_loss)
                self.metrics[2].copy_(q_mean)
                self.metrics[3].copy_(td_abs.mean())
                self.metrics[4].copy_((td_max <= args.min_priority).float().mean())

    def _kfac_fp32_step_fn(self, ind, x, a, fzs, fzsa, r_v, nd_v, xn, an, fzsn, fzsan) -> None:
        self._kfac_fp32_step_core(ind, x, a, fzs, fzsa, r_v, nd_v, xn, an, fzsn, fzsan, save_lm=False)

    def _kfac_fp32_step_lm_fn(self, ind, x, a, fzs, fzsa, r_v, nd_v, xn, an, fzsn, fzsan) -> None:
        self._kfac_fp32_step_core(ind, x, a, fzs, fzsa, r_v, nd_v, xn, an, fzsn, fzsan, save_lm=True)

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

    def _make_single_block_graph_fn(self, bs: int):
        B = self.args.batch_size
        tb = bs * B
        pf = self.args.policy_freq

        def fn():
            # 1. Batched block sample + target precompute + bs x Triton SALE encoder updates
            ind_all, batch_all = self.replay.sample_graph_safe(tb)
            s_raw, a_all, s_next_raw, r_all, nd_all, next_a_all, has_na_all = self.replay.split(batch_all)
            n1_all, n2_all = self._draw_noises(tb)
            with torch.no_grad():
                oano, x, a_c, fzs, fzsa, r_v, nd_v, xn, an, fzsn, fzsan, rmax_frac = self._ktd_precompute_fn_c(
                    s_raw, a_all, s_next_raw, r_all, nd_all, next_a_all, has_na_all, n1_all, n2_all
                )
                self._blk_ind.copy_(ind_all)
                self._blk_x.copy_(x)
                self._blk_a.copy_(a_c)
                self._blk_fzs.copy_(fzs)
                self._blk_fzsa.copy_(fzsa)
                self._blk_r.copy_(r_v)
                self._blk_nd.copy_(nd_v)
                self._blk_xn.copy_(xn)
                self._blk_an.copy_(an)
                self._blk_fzsn.copy_(fzsn)
                self._blk_fzsan.copy_(fzsan)
                self.metrics[8].copy_(rmax_frac)

            if self.use_triton_encoder:
                with torch.no_grad():
                    for i in range(bs):
                        sl = slice(i * B, (i + 1) * B)
                        self._run_enc_step_triton(oano[sl], i + 1, log_loss=(i == bs - 1))
                    self.encoder_opt.advance_step(bs)
            else:
                enc_loss = None
                for i in range(bs):
                    sl = slice(i * B, (i + 1) * B)
                    self.encoder_optimizer.zero_grad(set_to_none=False)
                    enc_loss = self._encoder_loss_compiled(self._blk_x[sl], self._blk_a[sl], self._blk_xn[sl])
                    enc_loss.backward()
                    self.encoder_optimizer.step()
                self.metrics[0].copy_(enc_loss.detach())

            # 2. bs x (FP32 IV-KTD Readout + 1-Pass Analytical K-FAC Trunk + LAP + LR-Free Actor)
            for i in range(bs):
                sl = slice(i * B, (i + 1) * B)
                is_last = (i == bs - 1)
                step_fn = self._kfac_fp32_step_lm_c if is_last else self._kfac_fp32_step_c
                step_fn(
                    self._blk_ind[sl], self._blk_x[sl], self._blk_a[sl], self._blk_fzs[sl], self._blk_fzsa[sl],
                    self._blk_r[sl], self._blk_nd[sl], self._blk_xn[sl], self._blk_an[sl],
                    self._blk_fzsn[sl], self._blk_fzsan[sl],
                )
                if (i + 1) % pf == 0:
                    with torch.no_grad():
                        self._st_R_t.copy_(self.ktd.R_t_f32)
                    act_loss, jf, wm, gr = self._actor_step_fn_c(
                        self._blk_x[sl], self._blk_a[sl], self._blk_fzs[sl], self._blk_fzsa[sl]
                    )
                    if is_last or (i + pf >= bs):
                        with torch.no_grad():
                            self.metrics[6].copy_(act_loss)
                            if self.args.nonlocal_pull:
                                self.metrics[9].copy_(jf)
                                self.metrics[10].copy_(wm)
                                self.metrics[11].copy_(gr)
                            self._curv_x.copy_(self._blk_x[sl])
                            self._curv_fzs.copy_(self._blk_fzs[sl])

            # 3. Batch-6 exact FP32 H_aa Part 1 (inside the same CUDA graph!)
            self._curv_part1_fn_c(self._curv_x, self._curv_fzs)

        return fn

    @torch.no_grad()
    def _eval_lm_probe_batch(self, a_cat: torch.Tensor) -> torch.Tensor:
        args = self.args
        B = self._curv_x.shape[0]
        n = a_cat.shape[0] // B
        x_cat = self._curv_x.repeat(n, 1)
        fzs_cat = self._curv_fzs.repeat(n, 1)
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

    def _run_exact_fp64_single_step(self, *, save_lm: bool, do_actor: bool) -> None:
        """Exact per-step FP64 KTD + analytical K-FAC trunk + LR-free actor (cold-start & tail steps)."""
        args = self.args
        B = args.batch_size
        amp = bool(args.critic_amp_fp16)
        ind, batch = self.replay.sample_graph_safe(B)
        s_raw, a, s_next_raw, r, nd, next_a, has_na = self.replay.split(batch)
        n1, n2 = self._draw_noises(B)
        with torch.no_grad():
            oano, x, a_c, fzs, fzsa, r_v, nd_v, xn, an, fzsn, fzsan, rmax_frac = self._ktd_precompute_fn_c(
                s_raw, a, s_next_raw, r, nd, next_a, has_na, n1, n2
            )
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

        with torch.no_grad():
            if save_lm:
                self.ktd.snapshot_trunk_pre_lm(x, a_c, fzsa, fzs)
            phi_cur, cache = self.critic.forward_with_cache(x, a_c, fzsa, fzs, amp=amp)
            tgt_net = self.critic if args.tau_targ >= 1.0 else self.critic_target
            phi_nxt = tgt_net.forward_features(xn, an, fzsan, fzsn, amp=amp, detached=True)
            w_phi_n, y_centered_n, W_b, q_mean, td_abs = self.ktd.readout_step_fp64(
                phi_cur, phi_nxt, r_v, nd_v, gamma=args.gamma
            )
            c_loss = self.ktd.trunk_kfac_step_from_cache(
                cache, w_phi_n, y_centered_n, W_b, amp=amp, save_lm=save_lm
            )
            if self.ktd.step_count == 1:
                self.ktd.refresh_kfac_factors()
            if args.tau_targ < 1.0:
                tau = float(args.tau_targ)
                for pt, p in zip(self.critic_target.parameters(), self.critic.parameters()):
                    pt.data.lerp_(p.data, tau)

            td_max = td_abs.max(dim=1).values
            priority = td_max.clamp_min(args.min_priority).pow(args.lap_alpha)
            self.replay.priority[ind] = priority
            torch.maximum(self.replay.max_priority, priority.max(), out=self.replay.max_priority)
            self.metrics[1].copy_(c_loss)
            self.metrics[2].copy_(q_mean)
            self.metrics[3].copy_(td_abs.mean())
            self.metrics[4].copy_((td_max <= args.min_priority).float().mean())

            if do_actor:
                # Keep actor L_vis^{-1} & R_t fresh during exact FP64 cold-start
                L_inv = torch.linalg.solve_triangular(self.ktd.L_vis, self.ktd._eye, upper=False).float()
                self._st_L_vis_inv.copy_(L_inv)
                self._st_R_t.copy_(self.ktd.R_t.float())

        if do_actor:
            if self.bng.curv_step == 0:
                self.bng.update_curvature(x, fzs, self.critic, self.fixed_encoder, init_tau_if_zero=True)
            act_loss, jf, wm, gr = self._actor_step_fn_c(x, a_c, fzs, fzsa)
            with torch.no_grad():
                self.metrics[6].copy_(act_loss)
                if args.nonlocal_pull:
                    self.metrics[9].copy_(jf)
                    self.metrics[10].copy_(wm)
                    self.metrics[11].copy_(gr)
                self._curv_x.copy_(x)
                self._curv_fzs.copy_(fzs)

    def run_updates(self, num_updates: int) -> None:
        args = self.args
        remaining = int(num_updates)
        rate = int(args.target_update_rate)
        pf = int(args.policy_freq)
        bs = self.graph_block_size
        cold_target = int(args.ktd_cold_start_steps)
        amp = bool(args.critic_amp_fp16)

        while remaining > 0:
            until_hard = rate - (self.training_steps % rate)
            use_fast_block = (
                self.ktd.step_count >= cold_target
                and bs > 1
                and remaining >= bs
                and until_hard >= bs
                and (self.training_steps % pf == 0)
            )
            if use_fast_block:
                # 1. ONE single 32-step CUDA graph replay!
                self._replay_graph(self._graphs[0]) if self._graphs is not None else self._gfn_block32()
                self.training_steps += bs
                self.ktd.step_count += bs
                remaining -= bs

                # 2. Exact post-block refresh sequence:
                #    (A) Actor LM check on exact step-32 critic snapshot
                #    (B) Trunk LM check + K-FAC Cholesky refresh
                #    (C) KTD FP64 spectral cap & inverse refresh
                #    (D) Actor curvature Part 2 finish
                self.bng.verify_block_lm(self._curv_x, self._eval_lm_probe_batch)
                self.ktd.verify_trunk_block_lm(amp=amp)
                self.ktd.refresh_kfac_factors()
                self.ktd.refresh_ktd_fp64(from_fp32=True)
                self._sync_ktd_vis_inv()
                self.bng.finish_curvature_from_precomp(
                    self._cg_grad_a, self._cg_H_aa, self._cg_u_sub,
                    self._cg_dg1, self._cg_du1, self._cg_dg2, self._cg_du2,
                    tuple(self._cg_A_hats), tuple(self._cg_x_acts_sub),
                    compute_align=(remaining <= bs),
                )
            else:
                # Exact FP64 cold-start (first 32 steps) or non-aligned tail steps
                if self.ktd.step_count < cold_target:
                    n_run = min(cold_target - self.ktd.step_count, remaining, until_hard)
                else:
                    n_run = min(remaining, until_hard)
                inv_freq = max(1, int(args.critic_inv_freq))
                for _ in range(n_run):
                    self.training_steps += 1
                    do_actor = (self.training_steps % pf == 0)
                    will_be_block_end = ((self.ktd.step_count + 1) % inv_freq == 0) or (
                        self.ktd.step_count + 1 == cold_target
                    )
                    self._run_exact_fp64_single_step(save_lm=will_be_block_end, do_actor=do_actor)
                    if do_actor:
                        self._single_actor_since_curv += 1
                    do_actor_lm = do_actor and (self._single_actor_since_curv >= args.curv_freq or will_be_block_end)
                    if do_actor_lm:
                        self.bng.verify_block_lm(self._curv_x, self._eval_lm_probe_batch)
                    if will_be_block_end:
                        self.ktd.verify_trunk_block_lm(amp=amp)
                        self.ktd.refresh_kfac_factors()
                        self.ktd.refresh_ktd_fp64(from_fp32=False)
                        self._sync_ktd_vis_inv()
                    if do_actor_lm:
                        self.bng.update_curvature(self._curv_x, self._curv_fzs, self.critic, self.fixed_encoder)
                        self._single_actor_since_curv = 0
                remaining -= n_run

            if self.training_steps % rate == 0:
                self.hard_update()

    @torch.no_grad()
    def compute_diagnostics(self, num_states: int = 512) -> dict[str, torch.Tensor]:
        n = min(num_states, max(1, self.replay.size))
        idx = torch.randint(0, max(1, self.replay.size), (n,), device=self.device)
        s_raw, a_rep, *_ = self.replay.split(self.replay.storage.index_select(0, idx))
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        zs = self.fixed_encoder.zs(x)
        out = inspect_kfac_critic_health(self.critic, x, a_rep, self.fixed_encoder.zsa(zs, a_rep), zs)
        out.update(self.ktd.diagnostics())
        return out


# ---------------------------------------------------------------------------
# Streaming Trainer (Zero-Adam Full Second-Order RL)
# ---------------------------------------------------------------------------


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for bng_kfac_ktd_v1")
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
        agent = BNGKFACKTDAgent(raw_obs_dim, act_dim, args, device)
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
                cm = agent.ktd.crit_metrics
                mt = {
                    "critic/encoder_loss": agent.metrics[0],
                    "critic/loss": agent.metrics[1],
                    "critic/q_mean": agent.metrics[2],
                    "critic/absolute_td": agent.metrics[3],
                    "critic/priority_floor_fraction": agent.metrics[4],
                    "actor/loss": agent.metrics[6],
                    "critic/prefit_ev": prefit_ev,
                    "crit_kfac/lam_crit": agent.ktd.lam_crit.mean(),
                    "crit_kfac/rho_lm": cm[0],
                    "crit_kfac/alpha_eff": cm[1],
                    "crit_kfac/quad_norm": cm[2],
                    "crit_kfac/l_eff": cm[3],
                    "crit_kfac/reject_frac": cm[4],
                    "crit_kfac/cond_max": cm[5],
                    "crit_kfac/rank_ratio": cm[6],
                    "crit_kfac/dL_actual": cm[7],
                    "crit_kfac/dL_pred": cm[8],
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
                    "bng/actor_sigma_q": agent.actor_sigma_q,
                    "bng/actor_w_eff": agent.actor_w_eff,
                }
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
                    f"[bng_kfac_ktd|{args.explore_mode}] step={global_step} "
                    f"eval_ret={em['eval/episodic_return']:.1f} overest={em['eval/q_overest_ratio']:.3f} "
                    f"SPS={int(sps)} lam_c={last_logged.get('crit_kfac/lam_crit', 0.0):.2e} "
                    f"rho_c={last_logged.get('crit_kfac/rho_lm', 0.0):.2f} "
                    f"lam_a={last_logged.get('bng/lm_lam', 0.0):.2e} "
                    f"rho_a={last_logged.get('bng/lm_rho', 0.0):.2f} "
                    f"dead1={last_logged.get('critic/dead_q1_frac', 0.0):.3f} "
                    f"rank={last_logged.get('critic/h2_eff_rank', 0.0):.1f}",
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
