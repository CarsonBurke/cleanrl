# Track 4: Weight-Space Precision-Space Square-Root Information Filter Kalman-TD (SRIF-KTD, r=64)
# + Coupled IFT Posterior Thompson Sampling.
#
# Key ideas & novelty:
#   - Pure weight-space Bayesian filtering (mu_t, Q_t, s_t) per twin over Pre-LN Residual SiTU-GLU
#     M=256 pure-Q(s, a) critic (ZERO LSTD, ZERO V(s) head, ZERO ensembles, ZERO arbitrary critic lr).
#   - Exact 1-pass layer-factored analytical Jacobians (A_l, J_l) for q0..q3; never materializes N_p x B.
#   - Layer-Split Extended KTD-Split: readout q3 uses exact Bellman-residual Jacobian
#     h_bell = h_final(s,a) - gamma * nd * h_final(s', a') for 1/(1-gamma) horizon inversion without
#     feature collapse; trunk q0..q2 uses gamma_br_trunk (default 0.0) with Polyak target trunk.
#   - Precision-space SRIF P_t = D_0^{1/2} [(I - Q_t Q_t^T) + Q_t diag(1/(1+s_t^2)) Q_t^T] D_0^{1/2}
#     updated every F_sub=16 steps via exact rank-safe CGS2 + CholQR2 + 96x96 FP64 SVD with
#     Batch-NIS adaptive forgetting and slow Myers-Tapley R_t (strictly SPD, cond(P_t) <= 1e4,
#     exact Q -> c*Q scale invariance).
#   - Calibrated 1-draw SRIF Thompson sampling pulled back through ActorHAABNGOptimizer via exact
#     dimensionless IFT + per-state epistemic actor weighting + 1-pass LCB braking.
#
# Hypothesis: Layer-split SRIF-KTD eliminates target-lag bottlenecks and arbitrary critic learning
# rates while delivering calibrated, OOD-sensitive posterior uncertainty that drives scale-invariant
# IFT Thompson exploration on MuJoCo continuous control.

from __future__ import annotations

from contextlib import ExitStack, contextmanager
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
    SALEEncoder,
    SiTUGLUActorLayout,
    TrackingPooledObsNorm,
    avg_l1_norm,
    lift_obs_np,
    lifted_obs_dim,
    save_checkpoint,
    transform_obs_torch,
)
from cleanrl.leap_bng import actor_haa_bng_v1 as bng_mod
from cleanrl.leap_bng import td7_clean_v1 as td7
from cleanrl.leap_bng.actor_haa_bng_v1 import (
    ActorBNGHostPolicy,
    ActorHAABNGOptimizer,
    _situglu_derivs,
    eval_q_bar_detached,
)
from cleanrl.leap_bng.pre_ln_situglu_v1 import (
    FastActorHAABNGOptimizer,
    PreLNSiTUGLUTwinQCritic,
    inspect_pre_ln_critic_health,
)
from cleanrl.leap_bng.td7_clean_v1 import (
    TrajectoryLAPReplayBuffer,
    compute_rollout_next_actions,
    evaluate_with_q_telemetry,
)
from cleanrl.shared.host_actor import situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Args(bng_mod.Args):
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    critic_situglu_dim: int = 256
    """Full SiTU-GLU gated width M for Pre-LN Residual SiTU-GLU critic"""
    use_ln_final: bool = True
    """Parameter-free LayerNorm(h_res) before linear readout q3"""

    # SRIF-KTD Precision-Space Filter
    srif_rank: int = 64
    """Orthonormal cross-layer information subspace rank r"""
    srif_sub_freq: int = 16
    """Amortized CholQR2 + SVD subspace refresh period F_sub"""
    srif_modes_per_step: int = 2
    """Leading K_D / R_t modes accumulated per critic step m"""
    srif_s_max: float = 99.99
    """Singular value cap guaranteeing cond(P_t) = 1 + s_max^2 <= 1e4"""
    srif_k_head: float = 100.0
    """Dimensionless prior-to-noise ratio c_head / R_t for linear readout q3"""
    srif_k_trunk: float = 0.15
    """Total dimensionless prior-to-noise ratio c_trunk / R_t split equally across trunk layers q0..q2"""
    srif_student_df: float = 5.0
    """Student-t degrees of freedom for robust innovation weighting"""
    srif_h2_ema: float = 0.02
    """EMA rate for per-layer squared Jacobian norm ema(||H_l||^2)"""
    srif_r_ema: float = 0.01
    """Slow Myers-Tapley EMA rate for observation variance R_t"""
    srif_r_floor_frac: float = 0.05
    """Minimum Myers-Tapley floor relative to weighted innovation variance"""
    srif_nu_ema: float = 0.05
    """Batch-NIS EMA rate"""
    srif_lambda_min: float = 8e-4
    """Baseline forgetting floor per subspace refresh"""
    srif_kappa_nis: float = 0.05
    """Adaptive forgetting gain on max(0, nu_ema - 1.0)"""
    srif_lambda_max: float = 0.25
    """Maximum forgetting rate per subspace refresh"""
    gamma_br_head: float = 0.99
    """Bellman-residual Jacobian discount on linear readout q3 (set < 0 to match gamma)"""
    gamma_br_trunk: float = 0.0
    """Bellman-residual Jacobian discount on trunk layers q0..q2"""
    tau_targ: float = 1.0
    """Target trunk Polyak rate (1.0 = target-free exact h_final alignment for 1/(1-gamma) inversion)"""
    beta_td: float = 0.10
    """Epistemic LCB conservatism multiplier in Q-scale units (applied as (1-gamma)*beta_td per step)"""
    twin_cons_scale: float = 1.0
    """Conservative twin-min consensus multiplier (applied as (1-gamma)*twin_cons_scale per step)"""
    lin_guard_mult: float = 2.0
    """Linearization guard multiplier on delta_h = sqrt(mean(diag(S_t)))"""

    # Coupled IFT Posterior Thompson Sampling + Epistemic Actor Control
    explore_mode: Literal["srif_ift_ts", "actor_bng", "gauss"] = "srif_ift_ts"
    """Rollout exploration mode"""
    epi_batch_size: int = 256
    """Replay states B_epi for episode-reset IFT Thompson pullback"""
    epi_eps_fd: float = 0.01
    """Central finite-difference step eps_fd for u_ep(s, a)"""
    epi_ift_denom: float = 5.0
    """IFT pullback denominator (1 / 5.0)"""
    epi_q_tr: float = 0.5
    """Quadratic trust-region budget for IFT Thompson step"""
    epi_da_cap: float = 0.20
    """RMS action-shift guard for IFT Thompson step"""
    actor_beta_lcb: float = 1.0
    """1-pass LCB braking coefficient on actor mean steps"""
    actor_epi_weight: bool = True
    """Enable per-state epistemic weighting w_b = 1 / (1 + (sigma_Q / sigma_obs)^2)"""


# ---------------------------------------------------------------------------
# Critic with Optional Parameter-Free LN_final + 1-Pass Analytical Jacobians
# ---------------------------------------------------------------------------


def _ln_fwd_stats(x: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    xc = x - x.mean(dim=-1, keepdim=True)
    inv_std = torch.rsqrt(xc.square().mean(dim=-1, keepdim=True) + eps)
    return xc * inv_std, inv_std


def _ln_bwd_unit(dz: torch.Tensor, u: torch.Tensor, inv_std: torch.Tensor) -> torch.Tensor:
    return inv_std * (dz - dz.mean(dim=-1, keepdim=True) - u * (dz * u).mean(dim=-1, keepdim=True))


def _gate_rmsnorm(g_raw: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Parameter-free Gate-RMSNorm: g = sqrt(2) * RMSNorm(g_raw) (gate half ONLY, never on up)."""
    inv_rms = torch.rsqrt(g_raw.square().mean(dim=-1, keepdim=True) + eps)
    g_unit = g_raw * inv_rms
    return math.sqrt(2.0) * g_unit, g_unit, inv_rms


def _gate_rmsnorm_bwd(dg: torch.Tensor, g_unit: torch.Tensor, inv_rms: torch.Tensor) -> torch.Tensor:
    return (math.sqrt(2.0) * inv_rms) * (dg - g_unit * (dg * g_unit).mean(dim=-1, keepdim=True))


def _avg_l1_bwd(dh: torch.Tensor, pre: torch.Tensor, h: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    m = pre.abs().mean(dim=-1, keepdim=True)
    d = m.clamp(min=eps)
    active = (m > eps).to(dh.dtype)
    return (dh - (dh * h).mean(dim=-1, keepdim=True) * torch.sign(pre) * active) / d


class SRIFPreLNSiTUGLUTwinQCritic(PreLNSiTUGLUTwinQCritic):
    """Pre-LN Residual SiTU-GLU M=256 pure-Q(s, a) critic with Gate-RMSNorm & 1-pass Jacobians.

    Applies parameter-free Gate-RMSNorm g = sqrt(2)*RMSNorm(g_raw) on the gate half ONLY in q1/q2
    (0.000% gate saturation). Freezes ln1/ln2 affine params at (1, 0) so 100% of learnable params
    live in (q0, q1, q2, q3) under LR-free SRIF-KTD filtering. Optionally applies parameter-free
    LN_final(h_res) before linear readout q3.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        zs_dim: int = 256,
        hdim: int = 256,
        m_dim: int = 256,
        *,
        use_ln_final: bool = True,
        zero_init_head: bool = True,
    ):
        super().__init__(obs_dim, act_dim, zs_dim=zs_dim, hdim=hdim, m_dim=m_dim)
        self.use_ln_final = bool(use_ln_final)
        for ln in (self.ln1, self.ln2):
            ln.weight.requires_grad_(False)
            ln.bias.requires_grad_(False)
        if zero_init_head:
            self.zero_init_head()

    @torch.no_grad()
    def zero_init_head(self) -> None:
        self.q3.weight.zero_()
        self.q3.bias.zero_()

    def _finish_h(self, h2: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(h2, (self.m_dim,), eps=1e-5) if self.use_ln_final else h2

    def forward(self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, B, -1)
        h0 = avg_l1_norm(self.q0(sa))
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, B, -1)
        x1 = self.ln1(torch.cat([h0, emb], dim=-1))
        g1_raw, u1 = self.q1(x1).chunk(2, dim=-1)
        g1, _, _ = _gate_rmsnorm(g1_raw)
        h1_n = self.ln2(situ_glu(g1, u1))
        g2_raw, u2 = self.q2(h1_n).chunk(2, dim=-1)
        g2, _, _ = _gate_rmsnorm(g2_raw)
        h_fin = self._finish_h(h1_n + situ_glu(g2, u2))
        return self.q3(h_fin).squeeze(-1).transpose(0, 1)

    def forward_amp(self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, B, -1)
        h0 = avg_l1_norm(self.q0(sa))
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, B, -1)
        x1 = self.ln1(torch.cat([h0, emb], dim=-1))
        pre1 = torch.baddbmm(self.q1.bias.half(), x1.half(), self.q1.weight.half()).float()
        g1_raw, u1 = pre1.chunk(2, dim=-1)
        g1, _, _ = _gate_rmsnorm(g1_raw)
        h1_n = self.ln2(situ_glu(g1, u1))
        pre2 = torch.baddbmm(self.q2.bias.half(), h1_n.half(), self.q2.weight.half()).float()
        g2_raw, u2 = pre2.chunk(2, dim=-1)
        g2, _, _ = _gate_rmsnorm(g2_raw)
        h_fin = self._finish_h(h1_n + situ_glu(g2, u2))
        return self.q3(h_fin).squeeze(-1).transpose(0, 1)

    def forward_detached_weights(
        self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
    ) -> torch.Tensor:
        B = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, B, -1)
        h0 = avg_l1_norm(torch.baddbmm(self.q0.bias.detach(), sa, self.q0.weight.detach()))
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, B, -1)
        x1 = self.ln1.forward_detached(torch.cat([h0, emb], dim=-1))
        g1_raw, u1 = torch.baddbmm(self.q1.bias.detach(), x1, self.q1.weight.detach()).chunk(2, dim=-1)
        g1, _, _ = _gate_rmsnorm(g1_raw)
        h1_n = self.ln2.forward_detached(situ_glu(g1, u1))
        g2_raw, u2 = torch.baddbmm(self.q2.bias.detach(), h1_n, self.q2.weight.detach()).chunk(2, dim=-1)
        g2, _, _ = _gate_rmsnorm(g2_raw)
        h_fin = self._finish_h(h1_n + situ_glu(g2, u2))
        return torch.baddbmm(self.q3.bias.detach(), h_fin, self.q3.weight.detach()).squeeze(-1).transpose(0, 1)

    def forward_perturbed_pair(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        dw_layers: tuple[torch.Tensor, ...],
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single fused [4, B] forward for (+eps, -eps) perturbed detached weights (2x fewer launches)."""
        B = x.shape[0]
        layers = (self.q0, self.q1, self.q2, self.q3)
        ws = [
            torch.cat([lay.weight.detach() + eps * dw[:, :-1, :], lay.weight.detach() - eps * dw[:, :-1, :]], dim=0)
            for lay, dw in zip(layers, dw_layers)
        ]
        bs = [
            torch.cat([lay.bias.detach() + eps * dw[:, -1:, :], lay.bias.detach() - eps * dw[:, -1:, :]], dim=0)
            for lay, dw in zip(layers, dw_layers)
        ]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(4, B, -1)
        h0 = avg_l1_norm(torch.baddbmm(bs[0], sa, ws[0]))
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(4, B, -1)
        x1 = F.layer_norm(torch.cat([h0, emb], dim=-1), (self.ln1.dim,), eps=self.ln1.eps)
        g1_raw, u1 = torch.baddbmm(bs[1], x1, ws[1]).chunk(2, dim=-1)
        g1, _, _ = _gate_rmsnorm(g1_raw)
        h1_n = F.layer_norm(situ_glu(g1, u1), (self.ln2.dim,), eps=self.ln2.eps)
        g2_raw, u2 = torch.baddbmm(bs[2], h1_n, ws[2]).chunk(2, dim=-1)
        g2, _, _ = _gate_rmsnorm(g2_raw)
        h_fin = self._finish_h(h1_n + situ_glu(g2, u2))
        q_all = torch.baddbmm(bs[3], h_fin, ws[3]).squeeze(-1)  # [4, B]
        return q_all[:2].transpose(0, 1), q_all[2:].transpose(0, 1)

    @torch.no_grad()
    def forward_with_jacobians(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        *,
        need_trunk_jac: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...], torch.Tensor]:
        """Exact 1-pass forward + analytical per-sample layer-factored Jacobians (A_l, J_l)."""
        B = x.shape[0]
        ones = torch.ones((2, B, 1), device=x.device, dtype=x.dtype)

        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, B, -1)
        pre0 = self.q0(sa)
        h0 = avg_l1_norm(pre0)
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, B, -1)
        in1 = torch.cat([h0, emb], dim=-1)
        u1_ln, is1 = _ln_fwd_stats(in1, self.ln1.eps)
        x1 = u1_ln * self.ln1.weight + self.ln1.bias

        pre1 = self.q1(x1)
        g1_raw, u1 = pre1.chunk(2, dim=-1)
        g1, g1_u, g1_ir = _gate_rmsnorm(g1_raw)
        h1 = situ_glu(g1, u1)
        u2_ln, is2 = _ln_fwd_stats(h1, self.ln2.eps)
        h1_n = u2_ln * self.ln2.weight + self.ln2.bias

        pre2 = self.q2(h1_n)
        g2_raw, u2 = pre2.chunk(2, dim=-1)
        g2, g2_u, g2_ir = _gate_rmsnorm(g2_raw)
        h2 = h1_n + situ_glu(g2, u2)
        if self.use_ln_final:
            h_fin, is_fin = _ln_fwd_stats(h2, 1e-5)
        else:
            h_fin, is_fin = h2, None

        q = self.q3(h_fin).squeeze(-1).transpose(0, 1)
        a3 = torch.cat([h_fin, ones], dim=-1)
        j3 = ones

        if not need_trunk_jac:
            z = torch.empty(0, device=x.device, dtype=x.dtype)
            return q, (z, z, z, a3), (z, z, z, j3), h_fin

        a0 = torch.cat([sa, ones], dim=-1)
        a1 = torch.cat([x1, ones], dim=-1)
        a2 = torch.cat([h1_n, ones], dim=-1)

        # Analytical backward pass for dQ_k / dpre_l (including Gate-RMSNorm!)
        dh_fin = self.q3.weight.squeeze(-1).unsqueeze(1).expand(2, B, self.m_dim)
        dh2 = _ln_bwd_unit(dh_fin, h_fin, is_fin) if self.use_ln_final else dh_fin

        dg2, du2 = _situglu_derivs(g2, u2)
        dg2_raw = _gate_rmsnorm_bwd(dh2 * dg2, g2_u, g2_ir)
        j2 = torch.cat([dg2_raw, dh2 * du2], dim=-1)
        dh1_n = dh2 + torch.bmm(j2, self.q2.weight.mT)
        dh1 = _ln_bwd_unit(dh1_n * self.ln2.weight, u2_ln, is2)

        dg1, du1 = _situglu_derivs(g1, u1)
        dg1_raw = _gate_rmsnorm_bwd(dh1 * dg1, g1_u, g1_ir)
        j1 = torch.cat([dg1_raw, dh1 * du1], dim=-1)
        dx1 = torch.bmm(j1, self.q1.weight.mT)
        din1 = _ln_bwd_unit(dx1 * self.ln1.weight, u1_ln, is1)
        dh0 = din1[..., : self.hdim]
        j0 = _avg_l1_bwd(dh0, pre0, h0)

        return q, (a0, a1, a2, a3), (j0, j1, j2, j3), h_fin


@torch.no_grad()
def inspect_srif_critic_health(
    critic: SRIFPreLNSiTUGLUTwinQCritic, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Dead-unit fractions (with Gate-RMSNorm!), h_final participation-ratio rank, and Q disagreement."""
    B = x.shape[0]
    sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, B, -1)
    emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, B, -1)
    h0 = avg_l1_norm(critic.q0(sa))
    x1 = critic.ln1(torch.cat([h0, emb], dim=-1))
    g1_raw, u1 = critic.q1(x1).chunk(2, dim=-1)
    g1, _, _ = _gate_rmsnorm(g1_raw)
    d1 = td7._situglu_grad_mag(g1, u1)
    h1_n = critic.ln2(situ_glu(g1, u1))
    g2_raw, u2 = critic.q2(h1_n).chunk(2, dim=-1)
    g2, _, _ = _gate_rmsnorm(g2_raw)
    d2 = td7._situglu_grad_mag(g2, u2)
    h_fin = critic._finish_h(h1_n + situ_glu(g2, u2))
    q = critic.q3(h_fin).squeeze(-1).transpose(0, 1)

    ranks = []
    for k in range(2):
        hc = h_fin[k] - h_fin[k].mean(dim=0, keepdim=True)
        lam = torch.linalg.svdvals(hc).square()
        ranks.append(lam.sum().square() / lam.square().sum().clamp_min(1e-12))
    return {
        "critic/dead_q1_frac": (d1 < 1e-3).float().mean(),
        "critic/dead_q2_frac": (d2 < 1e-3).float().mean(),
        "critic/h_final_eff_rank": 0.5 * (ranks[0] + ranks[1]),
        "critic/q_disagreement": (q[:, 0] - q[:, 1]).abs().mean(),
        "critic/h_final_norm": h_fin.norm(dim=-1).mean(),
    }


# ---------------------------------------------------------------------------
# Precision-Space SRIF-KTD Critic Filter (r = 64, strictly SPD, LR-free)
# ---------------------------------------------------------------------------


@contextmanager
def _ieee_fp32_matmul():
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


def _cholqr2_orthonormal(X: torch.Tensor) -> torch.Tensor:
    """2-pass IEEE FP32 CholQR2 orthonormalization for batched tall matrices [K, N, R].

    Keeps all [K, N, R] matmuls in IEEE FP32; only the tiny [K, R, R] Cholesky & inverse run in FP64.
    """
    K, _, R = X.shape
    eye = torch.eye(R, device=X.device, dtype=torch.float64).unsqueeze(0).expand(K, -1, -1)
    Q = X.float()
    with _ieee_fp32_matmul():
        for _ in range(2):
            G = torch.bmm(Q.mT, Q).double()
            G = 0.5 * (G + G.mT)
            L = torch.linalg.cholesky(G + 1e-12 * eye)
            R_inv = torch.linalg.solve_triangular(L.mT, eye, upper=True).float()
            Q = torch.bmm(Q, R_inv)
    return Q


class SRIFKTDCriticOptimizer:
    """Weight-space precision-space SRIF-KTD filter over (q0, q1, q2, q3) for Twin-Q (K=2).

    Exact posterior covariance:
        P_t = D_0^{1/2} [(I - Q_t Q_t^T) + Q_t diag(1 / (1 + s_t^2)) Q_t^T] D_0^{1/2}
    with Q_t^T Q_t = I_r and s_t in [0, s_max]^r so cond(P_t) <= 1 + s_max^2 <= 1e4.
    """

    def __init__(
        self,
        critic: SRIFPreLNSiTUGLUTwinQCritic,
        args: Args,
        device: torch.device,
        *,
        seed: int = 1,
    ):
        self.critic = critic
        self.args = args
        self.device = device
        self.layers = (critic.q0, critic.q1, critic.q2, critic.q3)
        self.layer_shapes = [(lay.weight.shape[1] + 1, lay.weight.shape[2]) for lay in self.layers]
        self.layer_sizes = [i * o for i, o in self.layer_shapes]
        self.n_params = sum(self.layer_sizes)
        self.layer_slices: list[slice] = []
        off = 0
        for sz in self.layer_sizes:
            self.layer_slices.append(slice(off, off + sz))
            off += sz

        # Contract the larger dimension first when forming Z_t = H_t^T (D_0^{1/2} Q_t)
        self._contract_i_first = [i >= o for i, o in self.layer_shapes]
        self.rank = int(args.srif_rank)
        self.sub_freq = int(args.srif_sub_freq)
        self.m_modes = int(args.srif_modes_per_step)
        self.s_max = float(args.srif_s_max)
        self.k_buf = self.sub_freq * self.m_modes

        # 4 layer prior ratios: [q0, q1, q2, q3]
        k_t = float(args.srif_k_trunk) / 3.0
        self.k_layers = torch.tensor(
            [k_t, k_t, k_t, float(args.srif_k_head)],
            device=device, dtype=torch.float32,
        )

        # Initialize orthonormal Q_t in [2, N_p, r] with s_t = 0 (prior P_0 = D_0)
        gen = torch.Generator(device=device).manual_seed(seed + 7919)
        Q_init = torch.randn(2, self.n_params, self.rank, device=device, dtype=torch.float32, generator=gen)
        self.Q = _cholqr2_orthonormal(Q_init)
        self.s = torch.zeros(2, self.rank, device=device, dtype=torch.float32)

        # Contraction-ordered FP32 cache of Q_t (rebuilt once per F_sub=16 steps; zero per-step transpose)
        self._Q_cache: list[torch.Tensor] = []
        self._rebuild_q_cache()

        # Deterministic probe basis cache for fast 3-step subspace power iteration in _accumulate_modes
        self._pow_seed = seed + 31337
        self._pow_V0_cache: dict[int, torch.Tensor] = {}

        # Streaming subspace accumulator [2, N_p, sub_freq * m_modes]
        self.X_buf = torch.zeros(2, self.n_params, self.k_buf, device=device, dtype=torch.float32)
        self.buf_ptr = 0
        self.step_count = 0
        self._trunk_active = bool(critic.q3.weight.detach().abs().max().item() > 0.0)

        # Scale-adaptive diagonal prior (4 layers: q0, q1, q2, q3) and noise/NIS trackers
        self.ema_h2 = torch.zeros(2, 4, device=device, dtype=torch.float32)
        self.d0 = torch.zeros(2, 4, device=device, dtype=torch.float32)
        self.R = torch.zeros(2, device=device, dtype=torch.float32)
        self.nu_ema = torch.ones(2, device=device, dtype=torch.float32)
        self.lambda_f = torch.full((2,), float(args.srif_lambda_min), device=device, dtype=torch.float32)

        # Diagnostics
        self.last_alpha = torch.ones(2, device=device, dtype=torch.float32)
        self.last_nu = torch.ones(2, device=device, dtype=torch.float32)
        self.last_td_abs = torch.zeros((), device=device, dtype=torch.float32)
        self.last_sigma_q = torch.zeros((), device=device, dtype=torch.float32)

    @torch.no_grad()
    def _rebuild_q_cache(self) -> None:
        """Cache contraction-ordered FP32 layer slices of Q_t once per F_sub steps."""
        r = self.rank
        cache: list[torch.Tensor] = []
        for sl, (i_dim, o_dim), i_first in zip(self.layer_slices, self.layer_shapes, self._contract_i_first):
            Ql = self.Q[:, sl, :]  # [2, I*O, r]
            if o_dim == 1:
                cache.append(Ql.view(2, i_dim, r).contiguous())
            elif i_first:
                cache.append(Ql.view(2, i_dim, o_dim * r).contiguous())
            else:
                cache.append(
                    Ql.view(2, i_dim, o_dim, r).transpose(1, 2).reshape(2, o_dim, i_dim * r).contiguous()
                )
        self._Q_cache = cache

    def _get_pow_v0(self, B: int) -> torch.Tensor:
        v0 = self._pow_V0_cache.get(B)
        if v0 is None:
            p = min(B, self.m_modes + 4)
            gen = torch.Generator(device=self.device).manual_seed(self._pow_seed + B)
            v0 = torch.randn(2, B, p, device=self.device, dtype=torch.float32, generator=gen)
            v0 = v0 / v0.norm(dim=1, keepdim=True).clamp_min(1e-8)
            self._pow_V0_cache[B] = v0
        return v0

    def _split_vec(self, v: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Split [2, N_p] into 4 views [2, I_l, O_l]."""
        return tuple(
            v[:, sl].view(2, i_dim, o_dim)
            for sl, (i_dim, o_dim) in zip(self.layer_slices, self.layer_shapes)
        )

    def _apply_sqrt_d0(self, v: torch.Tensor, sqrt_d0: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(v)
        for l, sl in enumerate(self.layer_slices):
            out[:, sl] = v[:, sl] * sqrt_d0[:, l : l + 1]
        return out

    def _compute_Z_single(
        self,
        a_list: tuple[torch.Tensor, ...],
        j_list: tuple[torch.Tensor, ...],
        sqrt_d0: torch.Tensor,
        *,
        include_trunk: bool = True,
        include_head: bool = True,
    ) -> torch.Tensor:
        """Matrix-free Z = H^T (D_0^{1/2} Q_t) of shape [2, B, r] in strict IEEE FP32 (zero cancellation)."""
        B = a_list[3].shape[1] if include_head else a_list[0].shape[1]
        r = self.rank
        Z = torch.zeros(2, B, r, device=self.device, dtype=torch.float32)
        with _ieee_fp32_matmul():
            if include_head:
                Z.add_(torch.bmm(a_list[3], self._Q_cache[3]) * sqrt_d0[:, 3].view(2, 1, 1))
            if not include_trunk:
                return Z
            for l in range(3):
                i_dim, o_dim = self.layer_shapes[l]
                Qc = self._Q_cache[l]
                Al = a_list[l]
                Jl = j_list[l]
                if self._contract_i_first[l]:
                    T = torch.bmm(Al, Qc).view(2 * B, o_dim, r)
                    zl = torch.bmm(Jl.reshape(2 * B, 1, o_dim), T).view(2, B, r)
                else:
                    T = torch.bmm(Jl, Qc).view(2 * B, i_dim, r)
                    zl = torch.bmm(Al.reshape(2 * B, 1, i_dim), T).view(2, B, r)
                Z.add_(zl * sqrt_d0[:, l].view(2, 1, 1))
        return Z

    def _compute_KD_and_Z(
        self,
        a_cur: tuple[torch.Tensor, ...],
        j_cur: tuple[torch.Tensor, ...],
        a_nxt: tuple[torch.Tensor, ...] | None,
        j_nxt: tuple[torch.Tensor, ...] | None,
        g_head: torch.Tensor,
        g_trunk: torch.Tensor | None,
        d0: torch.Tensor,
        sqrt_d0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute K_D = H_t^T D_0 H_t [2, B, B] and Z_t = H_t^T (D_0^{1/2} Q_t) [2, B, r] in IEEE FP32."""
        a3_bell = a_cur[3] - g_head * a_nxt[3] if a_nxt is not None else a_cur[3]
        a_eff = (a_cur[0], a_cur[1], a_cur[2], a3_bell)

        has_g_trunk = g_trunk is not None and a_nxt is not None and j_nxt is not None
        with _ieee_fp32_matmul():
            K_D = d0[:, 3].view(2, 1, 1) * torch.bmm(a3_bell, a3_bell.mT)
            if self._trunk_active:
                for l in range(3):
                    dl = d0[:, l].view(2, 1, 1)
                    kl = torch.bmm(a_cur[l], a_cur[l].mT) * torch.bmm(j_cur[l], j_cur[l].mT)
                    if has_g_trunk:
                        gr = g_trunk
                        gc = g_trunk.transpose(1, 2)
                        K_cn = torch.bmm(a_cur[l], a_nxt[l].mT) * torch.bmm(j_cur[l], j_nxt[l].mT)
                        K_nn = torch.bmm(a_nxt[l], a_nxt[l].mT) * torch.bmm(j_nxt[l], j_nxt[l].mT)
                        kl = kl - gc * K_cn - gr * K_cn.mT + (gr * gc) * K_nn
                    K_D.add_(dl * kl)

        include_trunk = self._trunk_active
        Z = self._compute_Z_single(a_eff, j_cur, sqrt_d0, include_trunk=include_trunk, include_head=True)
        if has_g_trunk and include_trunk:
            Z_nxt_trunk = self._compute_Z_single(a_nxt, j_nxt, sqrt_d0, include_trunk=True, include_head=False)
            Z.sub_(g_trunk * Z_nxt_trunk)
        return K_D, Z

    def _form_Ht_vec(
        self,
        c: torch.Tensor,
        a_cur: tuple[torch.Tensor, ...],
        j_cur: tuple[torch.Tensor, ...],
        a_nxt: tuple[torch.Tensor, ...] | None,
        j_nxt: tuple[torch.Tensor, ...] | None,
        g_head: torch.Tensor,
        g_trunk: torch.Tensor | None,
        include_trunk: bool,
    ) -> torch.Tensor:
        """Compute H_t @ c of shape [2, N_p, C] from c of shape [2, B, C] (fully batched, zero syncs)."""
        B, C = c.shape[1], c.shape[2]
        out = torch.zeros(2, self.n_params, C, device=self.device, dtype=torch.float32)
        a3_bell = a_cur[3] - g_head * a_nxt[3] if a_nxt is not None else a_cur[3]
        out[:, self.layer_slices[3], :] = torch.bmm(a3_bell.mT, c)

        if not include_trunk:
            return out
        has_g_trunk = g_trunk is not None and a_nxt is not None and j_nxt is not None
        c_t = c.transpose(1, 2).unsqueeze(-1)  # [2, C, B, 1]
        for l in range(3):
            sl = self.layer_slices[l]
            Al, Jl = a_cur[l], j_cur[l]
            if C == 1:
                g_l = torch.bmm(Al.mT, Jl * c)
                if has_g_trunk:
                    g_l = g_l - torch.bmm(a_nxt[l].mT, j_nxt[l] * (g_trunk * c))
                out[:, sl, 0] = g_l.reshape(2, -1)
            else:
                Al_r = Al.unsqueeze(1).expand(2, C, B, Al.shape[-1]).reshape(2 * C, B, Al.shape[-1])
                Jc = (Jl.unsqueeze(1) * c_t).reshape(2 * C, B, Jl.shape[-1])
                g_l = torch.bmm(Al_r.mT, Jc)
                if has_g_trunk:
                    An_r = a_nxt[l].unsqueeze(1).expand(2, C, B, a_nxt[l].shape[-1]).reshape(2 * C, B, a_nxt[l].shape[-1])
                    Jnc = (j_nxt[l].unsqueeze(1) * (g_trunk.unsqueeze(1) * c_t)).reshape(2 * C, B, j_nxt[l].shape[-1])
                    g_l = g_l - torch.bmm(An_r.mT, Jnc)
                out[:, sl, :] = g_l.view(2, C, -1).transpose(1, 2)
        return out

    @torch.no_grad()
    def predict_variance(
        self, a_list: tuple[torch.Tensor, ...], j_list: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Cancellation-free epistemic variance sigma_Q^2(s, a) of shape [B, 2]."""
        sqrt_d0 = self.d0.clamp_min(0.0).sqrt()
        zh2 = self.d0[:, 3:4] * a_list[3].square().sum(dim=-1)
        if self._trunk_active:
            for l in range(3):
                zh2.add_(self.d0[:, l : l + 1] * (a_list[l].square().sum(dim=-1) * j_list[l].square().sum(dim=-1)))
        Z = self._compute_Z_single(a_list, j_list, sqrt_d0, include_trunk=self._trunk_active, include_head=True)
        proj2 = Z.square().sum(dim=-1)
        inv_1ps2 = 1.0 / (1.0 + self.s.square())  # [2, r]
        v = (zh2 - proj2).clamp_min(0.0) + (Z.square() * inv_1ps2.unsqueeze(1)).sum(dim=-1)
        return v.clamp_min(0.0).transpose(0, 1)

    @torch.no_grad()
    def predict_q_and_std(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        *,
        critic: SRIFPreLNSiTUGLUTwinQCritic | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.critic if critic is None else critic
        q, a_list, j_list, _ = c.forward_with_jacobians(x, a, zsa, zs)
        var = self.predict_variance(a_list, j_list)
        return q, var.clamp_min(1e-12).sqrt()

    @torch.no_grad()
    def sample_posterior_delta(self, generator: torch.Generator | None = None) -> tuple[torch.Tensor, ...]:
        """Exact 1-draw SRIF Thompson weight perturbation dw_ep ~ N(0, P_t) split into 4 layers."""
        z = torch.randn(2, self.n_params, device=self.device, dtype=torch.float32, generator=generator)
        # Coalesced row-major GEMV: [2, 1, N_p] @ [2, N_p, r] -> [2, r]
        qtz = torch.bmm(z.unsqueeze(1), self.Q).squeeze(1)
        shrink = 1.0 - torch.rsqrt(1.0 + self.s.square())
        eta = z - torch.bmm(self.Q, (shrink * qtz).unsqueeze(-1)).squeeze(-1)
        dw_flat = self._apply_sqrt_d0(eta, self.d0.clamp_min(0.0).sqrt())
        return self._split_vec(dw_flat)

    @torch.no_grad()
    def _refresh_subspace(self) -> None:
        """Rank-safe CGS2 + CholQR2 + 96x96 FP64 SVD subspace update with adaptive forgetting."""
        args = self.args
        lam = (
            args.srif_lambda_min + args.srif_kappa_nis * (self.nu_ema - 1.0).clamp_min(0.0)
        ).clamp(args.srif_lambda_min, args.srif_lambda_max)
        self.lambda_f.copy_(lam)
        rho_sqrt = (1.0 - lam).clamp_min(1e-6).sqrt()  # [2]

        r = self.rank
        k_new = self.buf_ptr
        if k_new == 0:
            self.s.mul_(rho_sqrt.unsqueeze(-1))
            return

        X_new = self.X_buf[:, :, :k_new]  # [2, N_p, k_new]
        Q_new_list = []
        s_new_list = []
        with _ieee_fp32_matmul():
            for k in range(2):
                Qk = self.Q[k]    # [N_p, r]
                Xk = X_new[k]     # [N_p, k_new]

                # 2-pass CGS projection of X_new onto Q_k: X_k = Q_k C + E
                C1 = Qk.T @ Xk
                E1 = Xk - Qk @ C1
                C2 = Qk.T @ E1
                E = E1 - Qk @ C2
                C = C1 + C2

                # FP64 Gram eigendecomposition on residual E [N_p, k_new] to drop rank-deficient directions
                G_E = (E.T @ E).double()
                G_E = 0.5 * (G_E + G_E.T)
                evals, evecs = torch.linalg.eigh(G_E)
                scale_ref = max(float(evals.max().item()), float(self.s[k].square().max().item()), 1e-12)
                keep = evals > (1e-9 * scale_ref)
                p = int(keep.sum().item())

                if p > 0:
                    ev_p = evals[keep]
                    V_p = evecs[:, keep]
                    U_E = (E @ (V_p * ev_p.rsqrt()).float())
                    # Re-orthogonalize U_E against Qk and internally via CholQR
                    U_E = U_E - Qk @ (Qk.T @ U_E)
                    G_u = (U_E.T @ U_E).double()
                    G_u = 0.5 * (G_u + G_u.T)
                    eye_p = torch.eye(p, device=self.device, dtype=torch.float64)
                    L_u, info_u = torch.linalg.cholesky_ex(G_u + 1e-12 * eye_p, check_errors=False)
                    if int(info_u.item()) == 0:
                        L_u_inv_T = torch.linalg.solve_triangular(L_u.T, eye_p, upper=True).float()
                        U_E = U_E @ L_u_inv_T
                        R_E = (L_u.T @ (ev_p.sqrt().unsqueeze(1) * V_p.T))  # [p, k_new] FP64
                    else:
                        p = 0

                # Assemble exact (r + p) x (r + k_new) core matrix in FP64
                B_core = torch.zeros(r + p, r + k_new, device=self.device, dtype=torch.float64)
                B_core[:r, :r] = torch.diag((rho_sqrt[k] * self.s[k]).double())
                B_core[:r, r:] = C.double()
                if p > 0:
                    B_core[r:, r:] = R_E

                U_svd, S_svd, _ = torch.linalg.svd(B_core, full_matrices=False)
                U_top = U_svd[:, :r].float()  # [(r + p), r], strictly orthonormal
                s_top = S_svd[:r].float().clamp(0.0, self.s_max)

                Q_next = Qk @ U_top[:r, :]
                if p > 0:
                    Q_next = Q_next + U_E @ U_top[r:, :]
                Q_new_list.append(Q_next)
                s_new_list.append(s_top)

        # Single CholQR polish prevents secular FP32 drift over thousands of refreshes
        self.Q.copy_(_cholqr2_orthonormal(torch.stack(Q_new_list, dim=0)))
        self.s.copy_(torch.stack(s_new_list, dim=0))
        self._rebuild_q_cache()
        self.buf_ptr = 0

    @torch.no_grad()
    def _accumulate_modes(
        self,
        K_D: torch.Tensor,
        w_t: torch.Tensor,
        a_cur: tuple[torch.Tensor, ...],
        j_cur: tuple[torch.Tensor, ...],
        a_nxt: tuple[torch.Tensor, ...] | None,
        j_nxt: tuple[torch.Tensor, ...] | None,
        g_head: torch.Tensor,
        g_trunk: torch.Tensor | None,
        sqrt_d0: torch.Tensor,
    ) -> None:
        """Fast 3-step subspace power iteration + tiny Rayleigh-Ritz for top-m modes of diag(w)(K_D/R)diag(w)."""
        B = K_D.shape[1]
        m = self.m_modes
        inv_R = 1.0 / self.R.clamp_min(1e-12)
        G = (w_t.unsqueeze(-1) * K_D * w_t.unsqueeze(1)) * inv_R.view(2, 1, 1)
        G = 0.5 * (G + G.mT)

        # Rank-1-safe, c-invariant 3-step subspace power iteration (p = m + 4 <= 6, zero 256x256 eigh!)
        V = self._get_pow_v0(B)
        for _ in range(3):
            W = torch.bmm(G, V)
            Gw = torch.bmm(W.mT, W)
            Gw = 0.5 * (Gw + Gw.mT)
            ev_w, U_w = torch.linalg.eigh(Gw)
            thresh = (1e-10 * ev_w[:, -1:]).clamp_min(1e-30)
            inv_s = torch.where(ev_w > thresh, ev_w.clamp_min(1e-30).rsqrt(), torch.zeros_like(ev_w))
            V = torch.bmm(W, U_w * inv_s.unsqueeze(1))

        # Tiny p x p Rayleigh-Ritz projection
        GV = torch.bmm(G, V)
        H_rr = torch.bmm(V.mT, GV)
        H_rr = 0.5 * (H_rr + H_rr.mT)
        ev_rr, R_rr = torch.linalg.eigh(H_rr)
        evals_top = ev_rr[:, -m:]                         # [2, m]
        u_top = torch.bmm(V, R_rr[:, :, -m:])             # [2, B, m]

        # Scale by w_b / sqrt(R_t) so ||x_j||^2 = lam_j exactly!
        c_modes = (u_top * w_t.unsqueeze(-1)) * inv_R.sqrt().view(2, 1, 1)
        raw_cols = self._form_Ht_vec(
            c_modes, a_cur, j_cur, a_nxt, j_nxt, g_head, g_trunk, include_trunk=self._trunk_active
        )
        for l, sl in enumerate(self.layer_slices):
            raw_cols[:, sl, :].mul_(sqrt_d0[:, l].view(2, 1, 1))
        pos_mask = (evals_top > 0.0).to(raw_cols.dtype).unsqueeze(1)
        raw_cols.mul_(pos_mask)
        self.X_buf[:, :, self.buf_ptr : self.buf_ptr + m].copy_(raw_cols)
        self.buf_ptr += m
        if self.buf_ptr >= self.k_buf:
            self._refresh_subspace()

    @torch.no_grad()
    def step(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        r_rew: torch.Tensor,
        not_done: torch.Tensor,
        x_next: torch.Tensor | None = None,
        a_next: torch.Tensor | None = None,
        zsa_next: torch.Tensor | None = None,
        zs_next: torch.Tensor | None = None,
        *,
        critic_target: SRIFPreLNSiTUGLUTwinQCritic | None = None,
        direct_target: torch.Tensor | None = None,
        gamma: float = 0.99,
    ) -> dict[str, torch.Tensor]:
        """One matrix-free B x B Layer-Split Extended SRIF-KTD update (ZERO arbitrary critic lr).

        Supports either:
          - Full Bellman transition update (x_next/a_next/zsa_next/zs_next provided), OR
          - Direct supervised regression target (direct_target [B] or [B, 2], e.g. Gate 2 stress).
        """
        args = self.args
        B = x.shape[0]
        q_cur, a_cur, j_cur, _ = self.critic.forward_with_jacobians(x, a, zsa, zs)

        g_head_val = gamma if args.gamma_br_head < 0.0 else float(args.gamma_br_head)
        g_trunk_val = float(args.gamma_br_trunk)
        nd = not_done.reshape(B)
        g_head = (g_head_val * nd).view(1, B, 1)
        g_trunk = (g_trunk_val * nd).view(1, B, 1) if g_trunk_val > 0.0 else None

        if direct_target is not None:
            y_k = direct_target.unsqueeze(1).expand(B, 2) if direct_target.ndim == 1 else direct_target
            a_nxt, j_nxt = None, None
            g_trunk = None
            sigma_next_mean = torch.zeros((), device=self.device, dtype=torch.float32)
        else:
            assert x_next is not None and a_next is not None and zsa_next is not None and zs_next is not None
            tgt_net = self.critic if (critic_target is None or args.tau_targ >= 1.0) else critic_target
            need_nxt_trunk = (g_trunk_val > 0.0) or (args.beta_td > 0.0)
            _, a_nxt, j_nxt, h_fin_nxt = tgt_net.forward_with_jacobians(
                x_next, a_next, zsa_next, zs_next, need_trunk_jac=need_nxt_trunk
            )
            # Evaluate online readout q3_k on (Polyak target or online) features h_fin_nxt
            # so H_{3, bell} = A_3(s, a) - gamma * nd * A_3_nxt(s', a') is the EXACT derivative!
            q_nxt_online = self.critic.q3(h_fin_nxt).squeeze(-1).transpose(0, 1)  # [B, 2]
            q_nxt_min = q_nxt_online.min(dim=1, keepdim=True).values
            if args.beta_td > 0.0 and self.step_count > 0:
                # Use full Jacobian for sigma_Q(s', a') under online q3
                sig_nxt = self.predict_variance(a_nxt, j_nxt).clamp_min(1e-12).sqrt()
            else:
                sig_nxt = torch.zeros_like(q_nxt_online)
            sigma_next_mean = sig_nxt.mean()
            # (1 - gamma) scaling gives exact beta_td * sigma_Q LCB & strictly contractive twin consensus
            one_m_g = max(1.0 - gamma, 1e-4)
            twin_pen = float(args.twin_cons_scale) * one_m_g * F.relu(q_nxt_online - q_nxt_min)
            lcb_pen = float(args.beta_td) * one_m_g * sig_nxt
            q_nxt_cons = q_nxt_online - twin_pen - lcb_pen
            y_k = r_rew.reshape(B, 1) + (gamma * nd).unsqueeze(1) * q_nxt_cons

        # Innovation delta_t [2, B]
        delta_t = (y_k - q_cur).transpose(0, 1)
        a3_bell = a_cur[3] - g_head * a_nxt[3] if a_nxt is not None else a_cur[3]

        # Track per-layer 1-step squared Jacobian norms ema(||H_cur_l||^2) [2, 4] (NOT a3_bell!)
        # Guarantees Var_prior(Q(s, a)) == c_prior exactly and prevents 1000x d0[:, 3] inflation!
        h2_batch = torch.zeros(2, 4, device=self.device, dtype=torch.float32)
        h2_batch[:, 3] = a_cur[3].square().sum(dim=-1).mean(dim=-1)
        if self._trunk_active:
            for l in range(3):
                h2_batch[:, l] = (a_cur[l].square().sum(dim=-1) * j_cur[l].square().sum(dim=-1)).mean(dim=-1)

        beta_h = float(args.srif_h2_ema)
        pos_h2 = h2_batch > 1e-24
        first_h2 = (self.ema_h2 <= 0.0) & pos_h2
        self.ema_h2.copy_(
            torch.where(
                first_h2,
                h2_batch,
                torch.where(pos_h2, (1.0 - beta_h) * self.ema_h2 + beta_h * h2_batch, self.ema_h2),
            )
        )

        # Initialize R_t on first step (exact c^2 scaling!)
        if self.step_count == 0:
            r0 = delta_t.square().mean(dim=-1).clamp_min(1e-12)
            self.R.copy_(r0)

        # Layer-balanced stationary diagonal prior D_0 (exact c-scale invariance!)
        active_l = self.ema_h2 > 0.0
        c_layers = self.R.unsqueeze(-1) * self.k_layers.unsqueeze(0)  # [2, 4]
        self.d0.copy_(torch.where(active_l, c_layers / self.ema_h2.clamp_min(1e-30), torch.zeros_like(self.d0)))
        sqrt_d0 = self.d0.clamp_min(0.0).sqrt()

        # Matrix-free K_D [2, B, B] and Z_t [2, B, r] in strict IEEE FP32
        K_D, Z_t = self._compute_KD_and_Z(a_cur, j_cur, a_nxt, j_nxt, g_head, g_trunk, self.d0, sqrt_d0)

        # Innovation covariance S_t = K_D - Z_t diag(s^2/(1+s^2)) Z_t^T + R_t I_B (strict IEEE FP32)
        s2 = self.s.square()
        s_frac = s2 / (1.0 + s2)  # [2, r]
        with _ieee_fp32_matmul():
            HPH = K_D - torch.bmm(Z_t * s_frac.unsqueeze(1), Z_t.mT)
        HPH = 0.5 * (HPH + HPH.mT)
        eye_B = torch.eye(B, device=self.device, dtype=torch.float32).unsqueeze(0)
        kd_scale = K_D.diagonal(dim1=-2, dim2=-1).mean(dim=-1) + self.R
        jitter = (1e-5 * kd_scale).clamp_min(1e-12).view(2, 1, 1) * eye_B
        S_t = HPH + self.R.view(2, 1, 1) * eye_B
        L_S, info_S = torch.linalg.cholesky_ex(S_t + jitter, check_errors=False)
        if bool((info_S != 0).any().item()):
            ev_h, V_h = torch.linalg.eigh(HPH)
            HPH = torch.bmm(V_h * ev_h.clamp_min(0.0).unsqueeze(1), V_h.mT)
            S_t = HPH + self.R.view(2, 1, 1) * eye_B
            L_S = torch.linalg.cholesky(S_t + jitter)

        # Student-t robust innovation weighting (df = 5)
        df = float(args.srif_student_df)
        S_diag = S_t.diagonal(dim1=-2, dim2=-1).clamp_min(1e-24)  # [2, B]
        w_t = torch.sqrt((df + 1.0) / (df + delta_t.square() / S_diag))
        w_delta = w_t * delta_t  # [2, B]

        # Solve L_S v = w * delta_t, then L_S^T c = v  =>  c = S_t^{-1} (w * delta_t)
        v_nis = torch.linalg.solve_triangular(L_S, w_delta.unsqueeze(-1), upper=False)
        c_vec = torch.linalg.solve_triangular(L_S.mT, v_nis, upper=True)  # [2, B, 1]

        # Batch-NIS nu_t = mean((L_S^{-1}(w * delta_t))^2)
        nu_t = v_nis.squeeze(-1).square().mean(dim=-1)  # [2]
        self.last_nu.copy_(nu_t)
        b_nu = float(args.srif_nu_ema)
        self.nu_ema.mul_(1.0 - b_nu).add_(nu_t, alpha=b_nu)

        # Form g_c = H_t c and apply P_t -> delta_mu (coalesced u @ Q GEMV)
        g_c = self._form_Ht_vec(
            c_vec, a_cur, j_cur, a_nxt, j_nxt, g_head, g_trunk, include_trunk=self._trunk_active
        ).squeeze(-1)
        u = self._apply_sqrt_d0(g_c, sqrt_d0)
        proj = torch.bmm(u.unsqueeze(1), self.Q).squeeze(1)  # [2, r]
        u_post = u - torch.bmm(self.Q, (s_frac * proj).unsqueeze(-1)).squeeze(-1)
        delta_mu = self._apply_sqrt_d0(u_post, sqrt_d0)  # [2, N_p]

        # Exact linearized output shift H_t^T delta_mu = w * delta_t - R_t * c  (ZERO extra FLOPs!)
        ht_dmu = w_delta - self.R.unsqueeze(-1) * c_vec.squeeze(-1)
        rms_ht_dmu = ht_dmu.square().mean(dim=-1).clamp_min(1e-24).sqrt()
        delta_h = S_diag.mean(dim=-1).clamp_min(1e-24).sqrt()
        alpha = (float(args.lin_guard_mult) * delta_h / rms_ht_dmu).clamp_max(1.0)
        self.last_alpha.copy_(alpha)

        # Apply mu <- mu + alpha * delta_mu in-place to critic (q0..q3)
        dmu_layers = self._split_vec(delta_mu * alpha.unsqueeze(-1))
        for lay, dW in zip(self.layers, dmu_layers):
            lay.weight.data.add_(dW[:, :-1, :])
            lay.bias.data.add_(dW[:, -1:, :])

        # Accumulate top-m modes of diag(w)(K_D / R_t)diag(w) and refresh every F_sub steps
        self._accumulate_modes(K_D, w_t, a_cur, j_cur, a_nxt, j_nxt, g_head, g_trunk, sqrt_d0)

        # Slow Myers-Tapley R_t update
        w_delta_var = w_delta.square().mean(dim=-1)
        hph_diag_mean = HPH.diagonal(dim1=-2, dim2=-1).clamp_min(0.0).mean(dim=-1)
        r_floor = float(args.srif_r_floor_frac) * w_delta_var
        r_obs = (w_delta_var - hph_diag_mean).clamp_min(0.0)
        r_obs = torch.maximum(r_obs, r_floor).clamp_min(1e-12)
        b_r = float(args.srif_r_ema)
        self.R.mul_(1.0 - b_r).add_(r_obs, alpha=b_r)

        # Polyak target update
        if critic_target is not None and critic_target is not self.critic:
            tau = float(args.tau_targ)
            if tau >= 1.0:
                critic_target.load_state_dict(self.critic.state_dict())
            elif tau > 0.0:
                for p_t, p in zip(critic_target.parameters(), self.critic.parameters()):
                    p_t.data.lerp_(p.data, tau)

        self.step_count += 1
        self._trunk_active = True
        td_abs = delta_t.abs().transpose(0, 1)  # [B, 2]
        self.last_td_abs.copy_(td_abs.mean())
        self.last_sigma_q.copy_(sigma_next_mean)
        return {
            "td_abs": td_abs,
            "q_mean": q_cur.mean(),
            "nu": nu_t.mean(),
            "alpha": alpha.mean(),
            "R": self.R.mean(),
        }

    @torch.no_grad()
    def diagnostics(self) -> dict[str, torch.Tensor]:
        with _ieee_fp32_matmul():
            G_Q = torch.bmm(self.Q.mT, self.Q)
        eye = torch.eye(self.rank, device=self.device, dtype=torch.float32).unsqueeze(0)
        ortho_err = (G_Q - eye).abs().max()
        cond_P = 1.0 + self.s.square().max()
        return {
            "srif/nu_ema": self.nu_ema.mean(),
            "srif/nu_last": self.last_nu.mean(),
            "srif/lambda_f": self.lambda_f.mean(),
            "srif/R_sqrt": self.R.clamp_min(1e-12).sqrt().mean(),
            "srif/alpha": self.last_alpha.mean(),
            "srif/cond_P": cond_P,
            "srif/ortho_err": ortho_err,
            "srif/s_max": self.s.max(),
            "srif/s_mean": self.s.mean(),
        }


# ---------------------------------------------------------------------------
# Coupled IFT Thompson Sampling Helper (reusable across agent & tests)
# ---------------------------------------------------------------------------


def compute_ift_thompson_delta(
    layout: SiTUGLUActorLayout,
    mu: nn.Parameter,
    bng: ActorHAABNGOptimizer,
    critic: SRIFPreLNSiTUGLUTwinQCritic,
    srif: SRIFKTDCriticOptimizer,
    fixed_encoder: SALEEncoder,
    x: torch.Tensor,
    f_zs: torch.Tensor,
    *,
    eps_fd: float = 0.01,
    ift_denom: float = 5.0,
    q_tr: float = 0.5,
    da_cap: float = 0.20,
    dw_ep_critic: tuple[torch.Tensor, ...] | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact dimensionless IFT pullback of 1-draw SRIF posterior sample through ActorHAABNGOptimizer."""
    B = x.shape[0]
    with torch.no_grad():
        dw_c = srif.sample_posterior_delta(generator=generator) if dw_ep_critic is None else dw_ep_critic

    # Forward actor keeping pre-clamp u_pre for exact box active mask
    weights = bng.split_flat(mu)
    gu1, d1, gu2, d2, w3b = weights
    g1, u1 = F.linear(x, gu1).chunk(2, dim=-1)
    h1 = F.linear(situ_glu(g1, u1), d1)
    g2, u2 = F.linear(h1, gu2).chunk(2, dim=-1)
    h2 = F.linear(situ_glu(g2, u2), d2)
    h2_aug = torch.cat([h2, torch.ones((B, 1), device=x.device, dtype=x.dtype)], dim=-1)
    u_pre = F.linear(h2_aug, w3b)
    a_mu = u_pre.clamp(-1.0, 1.0)

    # Central finite-diff u_ep(s, a) = (Q_bar(mu + eps*dw) - Q_bar(mu - eps*dw)) / (2*eps)
    a_leaf = a_mu.detach().requires_grad_(True)
    fe = fixed_encoder
    zh = F.elu(F.linear(torch.cat([f_zs, a_leaf], dim=-1), fe.zsa1.weight.detach(), fe.zsa1.bias.detach()))
    zh = F.elu(F.linear(zh, fe.zsa2.weight.detach(), fe.zsa2.bias.detach()))
    zsa = F.linear(zh, fe.zsa3.weight.detach(), fe.zsa3.bias.detach())

    q_pos_t, q_neg_t = critic.forward_perturbed_pair(x, a_leaf, zsa, f_zs, dw_c, eps_fd)
    u_ep = (q_pos_t.mean(dim=1) - q_neg_t.mean(dim=1)) * (0.5 / eps_fd)
    (grad_a_u,) = torch.autograd.grad(u_ep.sum(), (a_leaf,))

    with torch.no_grad():
        u_det = u_pre.detach()
        active = (~(((u_det >= 1.0) & (grad_a_u > 0.0)) | ((u_det <= -1.0) & (grad_a_u < 0.0)))).to(x.dtype)
        grad_a_eff = active * grad_a_u

    (g_epi_flat,) = torch.autograd.grad(u_pre, (mu,), grad_outputs=(grad_a_eff * (1.0 / B),))

    with torch.no_grad():
        tau_a = bng.tau_a.clamp_min(1e-3)
        g_blocks = bng.split_flat(g_epi_flat)
        inv_denom = 1.0 / float(ift_denom)
        dw_blocks: list[torch.Tensor] = []
        q_ts = torch.zeros((), device=x.device, dtype=torch.float32)
        for l in range(5):
            g_norm = g_blocks[l] / tau_a
            dw_l = (bng.B_d_inv[l] @ g_norm @ bng.A_d_inv[l]) * inv_denom
            dw_blocks.append(dw_l)
            # Exact quadratic form dW^T (B_d (x) A_d) dW = (1 / ift_denom) <g_norm, dW>
            q_ts = q_ts + inv_denom * (g_norm * dw_l).sum()

        dw_raw = bng.pack_flat(dw_blocks)
        a_mu_det = a_mu.detach()
        a_ep_raw = layout.forward_single(x, mu.detach() + dw_raw, "proj_box")
        da_rms_raw = float((a_ep_raw - a_mu_det).square().mean().clamp_min(0.0).sqrt().item())
        q_ts_val = float(q_ts.clamp_min(0.0).item())

        s_tr = math.sqrt(2.0 * float(q_tr) / max(q_ts_val, 1e-12))
        s_da = float(da_cap) / max(da_rms_raw, 1e-12)
        alpha_ts = min(1.0, s_tr, s_da)
        cap_hit = float(alpha_ts < 1.0)
        dw_final = dw_raw * alpha_ts

        a_ep_fin = a_ep_raw if alpha_ts >= 1.0 else layout.forward_single(x, mu.detach() + dw_final, "proj_box")
        da_fin = a_ep_fin - a_mu_det
        cos = float(F.cosine_similarity(da_fin.reshape(-1), grad_a_eff.reshape(-1), dim=0).item())

    return dw_final, {
        "da_rms_raw": da_rms_raw,
        "da_rms_final": float(da_fin.square().mean().clamp_min(0.0).sqrt().item()),
        "q_ts": q_ts_val,
        "alpha_ts": alpha_ts,
        "cap_hit": cap_hit,
        "thompson_cos": cos,
        "grad_u_rms": float(grad_a_u.square().mean().clamp_min(0.0).sqrt().item()),
    }


# ---------------------------------------------------------------------------
# Host Rollout Policy with Episode-Reset SRIF IFT Thompson Sampling
# ---------------------------------------------------------------------------


class SRIFHostPolicy(ActorBNGHostPolicy):
    """Host rollout mirror: env 0 runs greedy mean mu; envs 1..E-1 draw coupled IFT Thompson W_ep."""

    def __init__(self, agent: SRIFKTDAgent, num_envs: int):
        super().__init__(agent, num_envs)
        self.agent = agent
        self._dw_ep_np = np.zeros((num_envs, self.layout.total_params), dtype=np.float32)

    def init_episodes(self, rng: np.random.Generator) -> None:
        self._dw_ep_np.fill(0.0)
        if self.explore_mode == "srif_ift_ts":
            self._rebuild_w_env()
        else:
            super().init_episodes(rng)

    def _rebuild_w_env(self) -> None:
        if self.explore_mode == "srif_ift_ts":
            self.w_env[0] = self.mu_np
            if self.num_envs > 1:
                self.w_env[1:] = self.mu_np[None, :] + self._dw_ep_np[1:]
        else:
            super()._rebuild_w_env()

    def on_episode_reset(self, env_idx: int, rng: np.random.Generator) -> None:
        if self.explore_mode != "srif_ift_ts":
            super().on_episode_reset(env_idx, rng)
            return
        if env_idx <= 0:
            self._dw_ep_np[0] = 0.0
            self.w_env[0] = self.mu_np
            return
        if self.agent.can_sample_ift_ts():
            dw, _ = self.agent.sample_ift_thompson_delta()
            self._dw_ep_np[env_idx] = dw.detach().cpu().numpy()
            self.w_env[env_idx] = self.mu_np + self._dw_ep_np[env_idx]
        else:
            self._dw_ep_np[env_idx] = 0.0
            self.w_env[env_idx] = self.mu_np

    def act_rollout(self, x: np.ndarray, rng: np.random.Generator, exploration_noise: float) -> np.ndarray:
        if self.explore_mode == "srif_ift_ts":
            return self.forward_per_env(x)
        return super().act_rollout(x, rng, exploration_noise)


# ---------------------------------------------------------------------------
# Track 4 Agent: SRIF-KTD Critic + Epistemic H_aa-BNG Actor + SALE Encoder
# ---------------------------------------------------------------------------


class SRIFKTDAgent:
    """Self-contained Track 4 off-policy agent (zero LSTD, zero V(s), zero critic lr)."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        self.raw_obs_dim = int(raw_obs_dim)
        self.obs_dim = lifted_obs_dim(self.raw_obs_dim, args.obs_lift)
        self.act_dim = int(act_dim)
        self.args = args
        self.device = device

        self.layout = SiTUGLUActorLayout(self.obs_dim, self.act_dim, hidden_dim=args.actor_hidden_dim)
        self.mu = nn.Parameter(self.layout.init_mu(device, args.seed))
        self.bng = FastActorHAABNGOptimizer(self.layout, self.mu, args, device)

        self.encoder = SALEEncoder(self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
        self.fixed_encoder = SALEEncoder(self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim).to(device)
        self.fixed_encoder.load_state_dict(self.encoder.state_dict())
        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr)

        self.critic = SRIFPreLNSiTUGLUTwinQCritic(
            self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim, args.critic_situglu_dim,
            use_ln_final=args.use_ln_final, zero_init_head=True,
        ).to(device)
        self.critic_target = SRIFPreLNSiTUGLUTwinQCritic(
            self.obs_dim, self.act_dim, args.zs_dim, args.critic_hidden_dim, args.critic_situglu_dim,
            use_ln_final=args.use_ln_final, zero_init_head=True,
        ).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.srif = SRIFKTDCriticOptimizer(self.critic, args, device, seed=args.seed)

        self.replay = TrajectoryLAPReplayBuffer(args.buffer_size, self.raw_obs_dim, self.act_dim, device)
        self.obs_mean = torch.zeros(self.raw_obs_dim, device=device, dtype=torch.float32)
        self.obs_inv_std = torch.ones(self.raw_obs_dim, device=device, dtype=torch.float32)

        self.training_steps = 0
        self.actor_steps = 0
        self.metrics = torch.zeros(12, device=device, dtype=torch.float32)
        self._epi_stats = {"n": 0, "da_rms_raw": 0.0, "cap_hit": 0.0, "cos": 0.0}

    def can_sample_ift_ts(self) -> bool:
        return self.replay.size >= self.args.batch_size and self.bng.curv_step > 0 and self.srif.step_count > 0

    def make_host_policy(self, num_envs: int) -> SRIFHostPolicy:
        return SRIFHostPolicy(self, num_envs)

    @torch.no_grad()
    def sync_obs_stats(self, obs_norm: TrackingPooledObsNorm) -> None:
        self.obs_mean.copy_(torch.as_tensor(obs_norm.mean, device=self.device, dtype=torch.float32))
        self.obs_inv_std.copy_(torch.as_tensor(obs_norm.inv_std, device=self.device, dtype=torch.float32))

    @torch.no_grad()
    def sync_fixed_encoder(self) -> None:
        self.fixed_encoder.load_state_dict(self.encoder.state_dict())

    @torch.no_grad()
    def actor_target_eval(self, x: torch.Tensor) -> torch.Tensor:
        return self.layout.forward_single(x, self.mu, "proj_box")

    def _encoder_step(self, x: torch.Tensor, a: torch.Tensor, x_next: torch.Tensor) -> torch.Tensor:
        self.encoder_optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            next_zs = self.encoder.zs(x_next)
        zs = self.encoder.zs(x)
        pred_zs = self.encoder.zsa(zs, a)
        loss = F.mse_loss(pred_zs, next_zs)
        loss.backward()
        self.encoder_optimizer.step()
        return loss.detach()

    def _actor_step(self, x: torch.Tensor, f_zs: torch.Tensor) -> None:
        args = self.args
        B = x.shape[0]
        a_0 = self.layout.forward_single(x, self.mu, "proj_box")
        a_leaf = a_0.detach().requires_grad_(True)
        q_bar = eval_q_bar_detached(self.critic, self.fixed_encoder, x, a_leaf, f_zs)

        # Per-state epistemic weighting w_b = 1 / (1 + (sigma_Q / sigma_obs)^2)
        if args.actor_epi_weight and self.srif.step_count > 0:
            with torch.no_grad():
                zsa_0 = self.fixed_encoder.zsa(f_zs, a_0.detach())
                _, sig_0 = self.srif.predict_q_and_std(x, a_0.detach(), zsa_0, f_zs)
                sig_mean = sig_0.mean(dim=1)
                sig_obs = torch.maximum(
                    self.srif.R.mean().clamp_min(1e-12).sqrt(),
                    sig_mean.median().clamp_min(1e-6),
                )
                w_b = 1.0 / (1.0 + (sig_mean / sig_obs).square())
                w_norm = w_b / w_b.mean().clamp_min(1e-6)
        else:
            w_norm = torch.ones(B, device=self.device, dtype=torch.float32)

        loss_q = -(w_norm * q_bar).mean()
        (da_q,) = torch.autograd.grad(loss_q, (a_leaf,))
        self.bng.update_tau_a_from_da(da_q)
        (g_flat,) = torch.autograd.grad(a_0, (self.mu,), grad_outputs=(da_q,))

        if self.actor_steps % args.curv_freq == 0 or self.bng.curv_step == 0:
            self.bng.update_curvature(x, f_zs, self.critic, self.fixed_encoder, init_tau_if_zero=True)

        # Apply natural gradient step, then 1-pass LCB braking eta*
        mu_prev = self.mu.detach().clone()
        self.bng.apply_mean_step(g_flat)
        brake_ratio = torch.ones((), device=self.device, dtype=torch.float32)

        if args.actor_beta_lcb > 0.0 and self.srif.step_count > 0 and self.actor_steps >= args.curvature_warmup_steps:
            with torch.no_grad():
                d_mu = self.mu.detach() - mu_prev
                a_1 = self.layout.forward_single(x, self.mu.detach(), "proj_box")
                zsa_0 = self.fixed_encoder.zsa(f_zs, a_0.detach())
                zsa_1 = self.fixed_encoder.zsa(f_zs, a_1)
                q0, s0 = self.srif.predict_q_and_std(x, a_0.detach(), zsa_0, f_zs)
                q1, s1 = self.srif.predict_q_and_std(x, a_1, zsa_1, f_zs)
                dq = (q1.mean(dim=1) - q0.mean(dim=1)).mean()
                dsig = (s1.mean(dim=1) - s0.mean(dim=1)).mean().clamp_min(0.0)
                brake_ratio = (dq / (dq + float(args.actor_beta_lcb) * dsig).clamp_min(1e-8)).clamp(0.0, 1.0)
                self.mu.data.copy_(mu_prev + brake_ratio * d_mu)

        self.actor_steps += 1
        self.metrics[6].copy_(loss_q.detach())
        self.metrics[7].copy_(brake_ratio)

    def run_updates(self, num_updates: int) -> None:
        args = self.args
        B = args.batch_size
        for _ in range(int(num_updates)):
            ind, batch = self.replay.sample_graph_safe(B)
            s_raw, a, s_next_raw, r_rew, term, _, _ = self.replay.split(batch)
            x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
            x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
            not_done = 1.0 - term

            enc_loss = self._encoder_step(x, a, x_next)
            with torch.no_grad():
                f_zs = self.fixed_encoder.zs(x)
                f_zsa = self.fixed_encoder.zsa(f_zs, a)
                f_zs_next = self.fixed_encoder.zs(x_next)
                a_next = self.layout.forward_single(x_next, self.mu, "proj_box")
                f_zsa_next = self.fixed_encoder.zsa(f_zs_next, a_next)

            info = self.srif.step(
                x, a, f_zsa, f_zs, r_rew, not_done,
                x_next, a_next, f_zsa_next, f_zs_next,
                critic_target=self.critic_target, gamma=args.gamma,
            )
            with torch.no_grad():
                td_max = info["td_abs"].max(dim=1).values
                priority = td_max.clamp_min(args.min_priority).pow(args.lap_alpha)
                self.replay.priority[ind] = priority
                torch.maximum(self.replay.max_priority, priority.max(), out=self.replay.max_priority)
                self.metrics[0].copy_(enc_loss)
                self.metrics[2].copy_(info["q_mean"])
                self.metrics[3].copy_(info["td_abs"].mean())

            self.training_steps += 1
            if self.training_steps % args.policy_freq == 0:
                self._actor_step(x, f_zs)
            if self.training_steps % args.target_update_rate == 0:
                self.sync_fixed_encoder()

    def sample_ift_thompson_delta(
        self, x_batch: torch.Tensor | None = None, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, dict[str, float]]:
        args = self.args
        with torch.no_grad():
            if x_batch is None:
                n = min(args.epi_batch_size, max(1, self.replay.size))
                idx = torch.randint(0, max(1, self.replay.size), (n,), device=self.device)
                s_raw = self.replay.storage.index_select(0, idx)[:, : self.raw_obs_dim]
                x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
            else:
                x = x_batch
            f_zs = self.fixed_encoder.zs(x)

        dw, st = compute_ift_thompson_delta(
            self.layout, self.mu, self.bng, self.critic, self.srif, self.fixed_encoder, x, f_zs,
            eps_fd=args.epi_eps_fd, ift_denom=args.epi_ift_denom,
            q_tr=args.epi_q_tr, da_cap=args.epi_da_cap, generator=generator,
        )
        self._epi_stats["n"] += 1
        self._epi_stats["da_rms_raw"] += st["da_rms_raw"]
        self._epi_stats["cap_hit"] += st["cap_hit"]
        self._epi_stats["cos"] += st["thompson_cos"]
        return dw, st

    def pop_epistemic_metrics(self) -> dict[str, float]:
        n = self._epi_stats["n"]
        if n == 0:
            return {}
        out = {
            "epistemic/da_rms_raw": self._epi_stats["da_rms_raw"] / n,
            "epistemic/da_cap_hit_frac": self._epi_stats["cap_hit"] / n,
            "epistemic/thompson_cos": self._epi_stats["cos"] / n,
        }
        self._epi_stats = {"n": 0, "da_rms_raw": 0.0, "cap_hit": 0.0, "cos": 0.0}
        return out

    @torch.no_grad()
    def measure_rollout_act_std(self, obs_te: torch.Tensor, actions_te: torch.Tensor) -> torch.Tensor:
        if actions_te.shape[1] <= 1:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        s_flat = obs_te[:, 1:].reshape(-1, self.raw_obs_dim)
        x = transform_obs_torch(s_flat, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        a_mu = self.layout.forward_single(x, self.mu, "proj_box")
        return (actions_te[:, 1:].reshape(-1, self.act_dim) - a_mu).square().mean().clamp_min(0.0).sqrt()

    @torch.no_grad()
    def compute_prefit_ev(
        self, s_raw: torch.Tensor, a: torch.Tensor, s_next_raw: torch.Tensor, r: torch.Tensor, term: torch.Tensor
    ) -> torch.Tensor:
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        f_zs = self.fixed_encoder.zs(x)
        f_zsa = self.fixed_encoder.zsa(f_zs, a)
        q_pred = self.critic(x, a, f_zsa, f_zs).mean(dim=1)
        f_zs_n = self.fixed_encoder.zs(x_next)
        a_n = self.layout.forward_single(x_next, self.mu, "proj_box")
        f_zsa_n = self.fixed_encoder.zsa(f_zs_n, a_n)
        q_next = self.critic_target(x_next, a_n, f_zsa_n, f_zs_n).min(dim=1).values
        y = r + self.args.gamma * (1.0 - term) * q_next
        return explained_variance(q_pred, y)

    @torch.no_grad()
    def compute_diagnostics(self, num_states: int = 512) -> dict[str, torch.Tensor]:
        n = min(num_states, max(1, self.replay.size))
        idx = torch.randint(0, max(1, self.replay.size), (n,), device=self.device)
        s_raw, a_rep, _, _, _, _, _ = self.replay.split(self.replay.storage.index_select(0, idx))
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        zs = self.fixed_encoder.zs(x)
        zsa = self.fixed_encoder.zsa(zs, a_rep)
        out = inspect_srif_critic_health(self.critic, x, a_rep, zsa, zs)
        out.update(self.srif.diagnostics())
        return out

    def checkpoint_state(self, obs_norm: TrackingPooledObsNorm, global_step: int, iteration: int) -> dict:
        return {
            "version": 1,
            "args": vars(self.args),
            "global_step": int(global_step),
            "iteration": int(iteration),
            "training_steps": int(self.training_steps),
            "mu": self.mu.detach().cpu(),
            "encoder": self.encoder.state_dict(),
            "fixed_encoder": self.fixed_encoder.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "obs_norm_mean": obs_norm.mean.copy(),
            "obs_norm_var": obs_norm.var.copy(),
            "obs_norm_count": float(obs_norm.count),
            "tau_a": float(self.bng.tau_a.item()),
        }


# ---------------------------------------------------------------------------
# Standalone Trainer
# ---------------------------------------------------------------------------


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for srif_ktd_v1")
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
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join(f"|{k}|{v}|" for k, v in vars(args).items())),
    )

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
        raw_obs_dim = int(np.prod(raw_obs_shape))
        act_dim = int(np.prod(envs.single_action_space.shape))
        act_low = np.asarray(envs.single_action_space.low, dtype=np.float32).reshape(-1)
        act_high = np.asarray(envs.single_action_space.high, dtype=np.float32).reshape(-1)
        act_mid, act_half = 0.5 * (act_low + act_high), 0.5 * (act_high - act_low)

        obs_norm = TrackingPooledObsNorm(args.num_envs, raw_obs_shape, clip=None)
        agent = SRIFKTDAgent(raw_obs_dim, act_dim, args, device)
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

        num_iterations = max(0, (args.total_timesteps - global_step) // (args.num_envs * args.num_steps))
        next_eval_step = args.eval_freq if args.eval_freq > 0 else 0
        next_ckpt_step = args.checkpoint_interval if args.checkpoint_interval > 0 else 0
        last_saved_step, last_logged = -1, {}
        train_start_time, train_start_step = time.perf_counter(), global_step
        act_std_t = torch.zeros((), device=device, dtype=torch.float32)

        for iteration in range(1, num_iterations + 1):
            if stopping["signal"] is not None:
                break
            allow_policy = agent.replay.size >= args.learning_starts
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    if allow_policy:
                        obs_in = lift_obs_np(next_obs_norm, raw_obs_curr, args.obs_lift)
                        policy_action = host_policy.act_rollout(obs_in, rng, args.exploration_noise)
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
                                    writer.add_scalar("charts/episodic_length", int(final_infos[idx_i]["episode"]["l"][0]), global_step)
                                    if idx_i == 0:
                                        writer.add_scalar("charts/env0_return", ep_r, global_step)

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

            should_log = did_update and (iteration % args.log_interval_rollouts == 0 or iteration == num_iterations)
            should_diag = did_update and (iteration % args.diag_interval_rollouts == 0 or iteration == num_iterations)
            if should_log or should_diag:
                mt = {
                    "critic/encoder_loss": agent.metrics[0],
                    "critic/q_mean": agent.metrics[2],
                    "critic/absolute_td": agent.metrics[3],
                    "actor/loss": agent.metrics[6],
                    "actor/lcb_brake": agent.metrics[7],
                    "critic/prefit_ev": prefit_ev,
                    "bng/tau_a": agent.bng.tau_a,
                    "bng/act_std": act_std_t,
                    "bng/hessian_align": agent.bng.metrics[0],
                    "bng/quad_norm": agent.bng.metrics[1],
                    "bng/tr_scale": agent.bng.metrics[2],
                    "bng/max_cond": agent.bng.compute_max_cond(),
                    **agent.srif.diagnostics(),
                }
                if should_diag:
                    mt.update(agent.compute_diagnostics())
                gathered = gather_metrics(mt)
                gathered.update(agent.pop_epistemic_metrics())
                for k, v in gathered.items():
                    if k != "critic/prefit_ev" and not math.isfinite(v):
                        raise FloatingPointError(f"nonfinite metric {k}: {v}")
                    writer.add_scalar(k, v, global_step)
                last_logged = gathered
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                writer.add_scalar("charts/SPS", sps, global_step)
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
                    f"[srif_ktd|{args.explore_mode}|ln_fin={int(args.use_ln_final)}] "
                    f"step={global_step} eval_ret={em['eval/episodic_return']:.1f} "
                    f"overest={em['eval/q_overest_ratio']:.3f} SPS={int(sps)} "
                    f"nu={last_logged.get('srif/nu_ema', 0.0):.2f} "
                    f"lam_f={last_logged.get('srif/lambda_f', 0.0):.4f} "
                    f"alpha={last_logged.get('srif/alpha', 1.0):.2f} "
                    f"act_std={last_logged.get('bng/act_std', 0.0):.3f}",
                    flush=True,
                )
                while next_eval_step <= global_step:
                    next_eval_step += args.eval_freq

            if args.save_model and ((args.checkpoint_interval > 0 and global_step >= next_ckpt_step) or stopping["signal"] is not None):
                tag = "signal" if stopping["signal"] is not None else f"step_{global_step}"
                summary["checkpoints"].append(str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, iteration), tag)))
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_ckpt_step <= global_step:
                    next_ckpt_step += args.checkpoint_interval

        if args.save_model and global_step != last_saved_step:
            tag = "signal" if stopping["signal"] is not None else "final"
            summary["checkpoints"].append(str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, num_iterations), tag)))

        summary.update(
            global_step=global_step,
            training_steps=agent.training_steps,
            replay_size=agent.replay.size,
            last_logged=last_logged,
            sps=(global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6),
        )
    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))
