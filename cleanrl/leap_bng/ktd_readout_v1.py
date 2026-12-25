# Rung 3A: Exact Online 257x257 Precision-Space Kalman-TD Readout Belief (ktd_readout_v1)
# + Pre-RMSNorm Residual SiTU-GLU Pure-Q(s, a) Trunk + Fast Actor H_aa-BNG / Coupled IFT TS.
#
# Key ideas & novelty:
#   - Pure-Q(s, a) Twin-Q (K=2) critic (`KTDPreRMSNormCritic`, D=256, M=256, `final_rms_norm=True`):
#     ZERO V(s), ZERO ensembles, ZERO learnable LN affines, ZERO WeightNorm, ZERO Gate-RMSNorm.
#     `down1`/`down2` initialized orthogonally (gain=0.5, NOT zeros) to prevent rank-1 collapse.
#   - Exact online 257x257 FP64 precision-space Instrumental-Variable Kalman-TD on augmented readout
#     features f = [rms_norm(h2), b_scale] (1.5 MB total state, ZERO LSTD, ZERO truncation):
#       * `M_vis[k]`: spectrally-capped visitation precision (cond <= 9800) for calibrated epistemic
#         uncertainty sigma_Q(s, a) = sqrt(R_t * f^T M_vis^{-1} f) and 1-draw posterior Thompson
#         sampling (never polluted by Bellman (1-gamma)^2 DC cancellation!).
#       * `A_td[k]`: online projected-Bellman Jacobian EMA((1/B) F^T W H_bell) driving innovation-
#         based MAP readout updates w <- w + (A_td + rho_prior*n_td*D)^{-1}((1/B) F^T W e - rho*M*w)
#         for instant 1/(1-gamma) horizon propagation without BRM flattening bias.
#       * Exact Q -> c*Q scale invariance (c_inv_err < 1e-5) by construction: dimensionless M_vis,
#         A_td, unbiased raw NIS nu_t, ratio variance R_t, and R_t-normalized residual-weighted FP32
#         trunk Adam with scale-invariant rank preservation L_rank (static-FP16 S=256 on trunk).
#   - Supports `--explore-mode actor_bng` (Rung 3A isolated critic-belief) and `--explore-mode
#     ktd_ift_ts` (Rung 4 exact 1-pass IFT posterior Thompson sampling) with compiled/CUDA-graphed
#     trunk, encoder, actor, and batch-6 H_aa.
#
# Hypothesis: Decoupling exact 257x257 visitation precision (`M_vis`) and online projected-Bellman
# precision (`A_td`) over a full-rank unit-RMS Pre-RMSNorm residual trunk delivers 1-step 1/(1-gamma)
# value propagation, honest OOD-calibrated uncertainty, rapid NIS gait-shift plasticity, and high SPS.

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
    SALEEncoder,
    SiTUGLUActorLayout,
    TrackingPooledObsNorm,
    lift_obs_np,
    save_checkpoint,
    transform_obs_torch,
)
from cleanrl.leap_bng import actor_haa_bng_v1 as bng_mod
from cleanrl.leap_bng import td7_clean_v1 as td7
from cleanrl.leap_bng.actor_haa_bng_v1 import ActorBNGHostPolicy, ActorHAABNGOptimizer
from cleanrl.leap_bng.pre_ln_situglu_v1 import FastActorHAABNGOptimizer
from cleanrl.leap_bng.td7_clean_v1 import (
    _capture_hybrid_graphs,
    _situglu_grad_mag,
    compute_nonlocal_pull_terms,
    compute_rollout_next_actions,
    evaluate_with_q_telemetry,
)
from cleanrl.shared.host_actor import situ_glu
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer

_RES_R_INIT = math.sqrt(1.1)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Args(bng_mod.Args):
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    critic_situglu_dim: int = 256
    """Full SiTU-GLU gated width M for Pre-RMSNorm Residual SiTU-GLU critic"""
    final_rms_norm: bool = True
    """Apply parameter-free F.rms_norm before linear readout q3 (||phi|| = sqrt(D) always)"""
    critic_amp_fp16: bool = True
    """Use static-scaled (S=256) FP16 on q_in/up1/down1/up2/down2 with FP32 q0/rms_norm/situ_glu/q3"""
    ktd_q0_init_scale: float = 0.72
    """Initial q_in input weight scale on h0([x,a]) balancing [h0, zsa, zs] OOD sensitivity"""

    # Exact 257x257 Dimensionless FP64 Precision-Space IV-Kalman-TD
    ktd_b_scale: float = 1.0
    """Augmented bias coordinate scale f = [phi, b_scale]"""
    ktd_alpha_td_min: float = 0.0005
    """Baseline stationary forgetting floor for projected-Bellman operator A_td"""
    ktd_alpha_vis_min: float = 0.003
    """Baseline stationary forgetting floor for visitation precision M_vis"""
    ktd_alpha_max: float = 0.60
    """Maximum adaptive forgetting rate during distribution / gait shift"""
    ktd_kappa_nis: float = 0.50
    """Adaptive forgetting gain on max(0, nu_ema - ktd_nis_deadzone)"""
    ktd_kappa_drift: float = 4.0
    """Feature-drift forgetting gain coupled to relative trunk parameter step"""
    ktd_nis_deadzone: float = 1.15
    """NIS deadzone above 1.0 to avoid stationary noise triggering excess forgetting"""
    ktd_nis_cap: float = 50.0
    """Mild Winsorization cap on raw z^2 for NaN/outlier safety (zero Gaussian bias)"""
    ktd_nu_ema: float = 0.30
    """Fast EMA rate for unbiased batch NIS nu_t"""
    ktd_r_ema: float = 0.02
    """Slow EMA rate for unbiased ratio observation variance R_t"""
    ktd_huber_c: float = 3.0
    """Dimensionless Huber threshold in standardized |z| units (1.0 for 99.7% of Gaussian inliers)"""
    ktd_rho_vis: float = 0.013
    """Dimensionless isotropic prior precision for visitation matrix M_vis"""
    ktd_kappa_vis: float = 6000.0
    """Effective visitation sample-to-prior ratio (steady-state M_vis = rho_vis*(I + kappa*G_vis))"""
    ktd_vis_max_cond: float = 9500.0
    """Exact spectral saturation cap guaranteeing cond(M_vis) <= 1e4 strictly on every step"""
    ktd_vis_cap_freq: int = 1
    """Period for exact spectral saturation of M_vis (1 = strict per-step bound <= 9500)"""
    ktd_rho_prior: float = 0.015
    """Dimensionless MAP prior precision on non-bias readout weights w[0:D]"""
    ktd_rho_prior_init: float = 0.0
    """Optional extra initial prior on non-bias readout coords (0.0 default; singularity guard handles step-0 safely)"""
    ktd_bellman_mode: Literal["self_cons", "twin_min"] = "self_cons"
    """Bellman Jacobian mode: self_cons (symmetric h_bell + soft twin penalty) or twin_min"""
    ktd_lam_rank: float = 0.25
    """Gentle scale-invariant covariance decorrelation / rank-preservation weight on phi"""
    ktd_trunk_plast: bool = True
    """Scale trunk Adam lr by dimensionless sqrt(R_t / (Var(y) + R_t)) to prevent post-fit feature drift"""
    tau_targ: float = 1.0
    """Target trunk Polyak rate (1.0 = target-free exact phi alignment for 1/(1-gamma) solve)"""
    beta_td: float = 0.10
    """Epistemic LCB conservatism in Q-scale units (applied as (1-gamma)*beta_td per step)"""
    twin_cons_scale: float = 1.0
    """Conservative twin-min consensus multiplier (applied as (1-gamma)*twin_cons_scale per step)"""

    # Exploration & Epistemic Actor Control
    explore_mode: Literal["actor_bng", "ktd_ift_ts", "gauss"] = "actor_bng"
    """Rollout exploration mode (actor_bng for Rung 3A, ktd_ift_ts for Rung 4)"""
    epi_batch_size: int = 256
    """Replay states B_epi for episode-reset exact IFT Thompson pullback"""
    epi_ift_denom: float = 5.0
    """IFT pullback denominator (1 / ift_denom)"""
    epi_q_tr: float = 0.5
    """Quadratic trust-region budget for IFT Thompson step"""
    epi_da_cap: float = 0.20
    """RMS action-shift guard for IFT Thompson step"""
    actor_beta_lcb: float = 0.0
    """Optional 1-pass LCB braking coefficient on actor mean steps (0.0 for Rung 3A isolation)"""
    actor_epi_weight: bool = False
    """Optional per-state epistemic weighting on actor objective (False for Rung 3A isolation)"""


# ---------------------------------------------------------------------------
# Pure-Q(s, a) Pre-RMSNorm Residual SiTU-GLU Critic (Orthogonal Down Init)
# ---------------------------------------------------------------------------


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    """Parameter-free RMSNorm (zero learnable weight or bias)."""
    return F.rms_norm(x, (x.size(-1),))


def _baddbmm_maybe(layer: EnsembleLinear, x: torch.Tensor, *, amp: bool, detached: bool) -> torch.Tensor:
    w = layer.weight.detach() if detached else layer.weight
    b = layer.bias.detach() if detached else layer.bias
    if amp:
        return torch.baddbmm(b.half(), x.half(), w.half()).float()
    return torch.baddbmm(b, x, w)


class KTDPreRMSNormCritic(nn.Module):
    """Pure-Q(s, a) Pre-RMSNorm Residual SiTU-GLU Twin-Q critic with orthogonal gain=0.5 down init."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        zs_dim: int = 256,
        hdim: int = 256,
        m_dim: int = 256,
        *,
        final_rms_norm: bool = True,
        zero_init_head: bool = True,
        q0_init_scale: float = 0.70,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.zs_dim = int(zs_dim)
        self.hdim = int(hdim)
        self.m_dim = int(m_dim)
        self.final_rms_norm = bool(final_rms_norm)
        in_dim = 2 * self.zs_dim + self.hdim

        self.q0 = EnsembleLinear(2, self.obs_dim + self.act_dim, self.hdim)
        self.q_in = EnsembleLinear(2, in_dim, self.hdim)

        self.up1 = EnsembleLinear(2, self.hdim, 2 * self.m_dim)
        self.down1 = EnsembleLinear(2, self.m_dim, self.hdim)
        self.r1 = nn.Parameter(torch.full((2, 1, 1), _RES_R_INIT))
        self.p1 = nn.Parameter(torch.ones(2, 1, 1))

        self.up2 = EnsembleLinear(2, self.hdim, 2 * self.m_dim)
        self.down2 = EnsembleLinear(2, self.m_dim, self.hdim)
        self.r2 = nn.Parameter(torch.full((2, 1, 1), _RES_R_INIT))
        self.p2 = nn.Parameter(torch.ones(2, 1, 1))

        self.q3 = EnsembleLinear(2, self.hdim, 1)

        with torch.no_grad():
            g_up = math.sqrt(2.0) * math.sqrt(max(1.0, self.m_dim / self.hdim))
            b3 = 1.0 / math.sqrt(self.hdim)
            for k in range(2):
                nn.init.orthogonal_(self.q_in.weight[k], gain=1.0)
                if q0_init_scale != 1.0:
                    self.q_in.weight[k, : self.hdim, :].mul_(float(q0_init_scale))
                self.q_in.bias[k].zero_()

                nn.init.orthogonal_(self.up1.weight[k, :, : self.m_dim], gain=g_up)
                nn.init.orthogonal_(self.up1.weight[k, :, self.m_dim :], gain=g_up)
                self.up1.bias[k].zero_()
                nn.init.orthogonal_(self.down1.weight[k], gain=0.5)
                self.down1.bias[k].zero_()

                nn.init.orthogonal_(self.up2.weight[k, :, : self.m_dim], gain=g_up)
                nn.init.orthogonal_(self.up2.weight[k, :, self.m_dim :], gain=g_up)
                self.up2.bias[k].zero_()
                nn.init.orthogonal_(self.down2.weight[k], gain=0.5)
                self.down2.bias[k].zero_()

                if zero_init_head:
                    self.q3.weight[k].zero_()
                    self.q3.bias[k].zero_()
                else:
                    self.q3.weight[k].uniform_(-b3, b3)
                    self.q3.bias[k].uniform_(-b3, b3)

    def trunk_parameters(self) -> list[nn.Parameter]:
        """All trunk parameters excluding the Kalman-TD linear readout q3."""
        return [
            self.q0.weight, self.q0.bias,
            self.q_in.weight, self.q_in.bias,
            self.up1.weight, self.up1.bias, self.down1.weight, self.down1.bias, self.r1, self.p1,
            self.up2.weight, self.up2.bias, self.down2.weight, self.down2.bias, self.r2, self.p2,
        ]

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
        """Return penultimate features phi of shape [2, B, D] (unit-RMS when final_rms_norm=True)."""
        batch = x.shape[0]
        sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
        emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)

        h0 = rms_norm(_baddbmm_maybe(self.q0, sa, amp=False, detached=detached))
        h = rms_norm(_baddbmm_maybe(self.q_in, torch.cat([h0, emb], dim=-1), amp=amp, detached=detached))

        r1 = self.r1.detach() if detached else self.r1
        p1 = self.p1.detach() if detached else self.p1
        g1, u1 = _baddbmm_maybe(self.up1, rms_norm(h), amp=amp, detached=detached).chunk(2, dim=-1)
        h = r1 * h + p1 * _baddbmm_maybe(self.down1, situ_glu(g1, u1), amp=amp, detached=detached)

        r2 = self.r2.detach() if detached else self.r2
        p2 = self.p2.detach() if detached else self.p2
        g2, u2 = _baddbmm_maybe(self.up2, rms_norm(h), amp=amp, detached=detached).chunk(2, dim=-1)
        h = r2 * h + p2 * _baddbmm_maybe(self.down2, situ_glu(g2, u2), amp=amp, detached=detached)

        return rms_norm(h) if self.final_rms_norm else h

    def readout(self, phi: torch.Tensor, *, detached: bool = False) -> torch.Tensor:
        """Linear readout Q_k(s, a) of shape [B, 2] from phi [2, B, D]."""
        return _baddbmm_maybe(self.q3, phi, amp=False, detached=detached).squeeze(-1).transpose(0, 1)

    def forward(self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        return self.readout(self.forward_features(x, a, zsa, zs, amp=False, detached=False), detached=False)

    def forward_amp(self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        return self.readout(self.forward_features(x, a, zsa, zs, amp=True, detached=False), detached=False)

    def forward_detached_weights(
        self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
    ) -> torch.Tensor:
        """Exact FP32 forward with detached weights (2nd-order differentiable w.r.t. a)."""
        return self.readout(self.forward_features(x, a, zsa, zs, amp=False, detached=True), detached=True)

    def forward_detached_amp(
        self, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
    ) -> torch.Tensor:
        return self.readout(self.forward_features(x, a, zsa, zs, amp=True, detached=True), detached=True)


@torch.no_grad()
def inspect_ktd_critic_health(
    critic: KTDPreRMSNormCritic, x: torch.Tensor, a: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Dead-unit fractions, feature participation-ratio rank, norms, and Q disagreement."""
    batch = x.shape[0]
    sa = torch.cat([x, a], dim=-1).unsqueeze(0).expand(2, batch, -1)
    emb = torch.cat([zsa, zs], dim=-1).unsqueeze(0).expand(2, batch, -1)

    h0 = rms_norm(critic.q0(sa))
    h = rms_norm(critic.q_in(torch.cat([h0, emb], dim=-1)))
    g1, u1 = critic.up1(rms_norm(h)).chunk(2, dim=-1)
    h = critic.r1 * h + critic.p1 * critic.down1(situ_glu(g1, u1))
    g2, u2 = critic.up2(rms_norm(h)).chunk(2, dim=-1)
    h2 = critic.r2 * h + critic.p2 * critic.down2(situ_glu(g2, u2))
    phi = rms_norm(h2) if critic.final_rms_norm else h2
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


def _phi_rank_loss(phi: torch.Tensor) -> torch.Tensor:
    """Strictly scale-invariant inverse participation-ratio + variance-floor loss on phi [2, B, D]."""
    B, D = phi.shape[1], phi.shape[2]
    pc = phi - phi.mean(dim=1, keepdim=True)
    C = torch.bmm(pc.mT, pc) * (1.0 / float(B))
    tr_C = C.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(1e-6)
    inv_pr = C.square().sum(dim=(-2, -1)) / tr_C.square()
    var_floor = F.relu(0.5 * float(D) - tr_C) * (1.0 / float(D))
    return (inv_pr + var_floor).mean()


# ---------------------------------------------------------------------------
# Exact Online 257x257 FP64 Precision-Space IV-Kalman-TD + Trunk Adam
# ---------------------------------------------------------------------------


class KTDReadoutCriticOptimizer:
    """Decomposed exact FP64 257x257 IV-Kalman-TD readout belief + scale-invariant FP32 trunk Adam.

    Per twin k in {0, 1}, maintains strictly dimensionless online 257x257 FP64 state (~1.5 MB):
      - M_vis[k], L_vis[k]: spectrally-capped visitation precision (cond <= 9800) -> sigma_Q^2 = R_t f^T M_vis^{-1} f
      - A_td[k], n_td[k]:   online projected-Bellman operator EMA((1/B) F^T W H_bell) for instant 1/(1-gamma) solve
      - w[k]:               exact FP64 posterior mean readout weights (synced to critic.q3)
      - R_t[k], nu_ema[k]:  exact ratio residual variance (c^2-equivariant) & unbiased Batch-NIS
    Split cleanly into `readout_step()` (pure no_grad FP64 KTD) and `trunk_step()` (100% CUDA-graphable!).
    """

    def __init__(self, critic: KTDPreRMSNormCritic, args: Args, device: torch.device):
        self.critic = critic
        self.args = args
        self.device = device
        self.hdim = critic.hdim
        self.fdim = self.hdim + 1
        self.b_scale = float(args.ktd_b_scale)
        f64 = dict(device=device, dtype=torch.float64)
        f32 = dict(device=device, dtype=torch.float32)

        eye = torch.eye(self.fdim, **f64).unsqueeze(0).expand(2, -1, -1).contiguous()
        self._eye = eye

        reg_mask = torch.ones(self.fdim, **f64)
        reg_mask[self.hdim] = 0.0  # strictly unpenalized bias/intercept in MAP score!
        self._reg_mask = reg_mask.unsqueeze(0)  # [1, d]
        self._reg_mask_mat = torch.diag_embed(self._reg_mask).contiguous()  # [1, d, d]
        # Uniform isotropic ridge on preconditioner A_reg prevents collinear-DC nullspace (cond_td <= 6500)
        self._reg_mat = eye[:1].contiguous()  # [1, d, d]
        # Deterministic 1e-5 FP64 symmetry-breaking ramp (20,000x above FP64 eps) prevents syevd error 202/246
        self._eigh_jitter = torch.diag(
            torch.linspace(0.0, 1e-5, self.fdim, device=device, dtype=torch.float64)
        ).unsqueeze(0).contiguous()

        rho_v = float(args.ktd_rho_vis)
        self.M_vis = eye * rho_v
        self.L_vis = eye * math.sqrt(rho_v)
        self.A_td = torch.zeros(2, self.fdim, self.fdim, **f64)
        self.n_td = torch.zeros(2, **f64)
        self.w = torch.zeros(2, self.fdim, **f64)
        self.R_t = torch.zeros(2, **f64)
        self.nu_ema = torch.ones(2, **f64)
        self.nu_last = torch.ones(2, **f64)
        self.alpha_vis_last = torch.full((2,), float(args.ktd_alpha_vis_min), **f64)
        self.alpha_td_last = torch.full((2,), float(args.ktd_alpha_td_min), **f64)
        self.last_drift = torch.zeros((), **f64)

        self.step_count = 0
        self.last_sigma_q = torch.zeros((), **f32)
        self.last_td_abs = torch.zeros((), **f32)
        self.last_trunk_loss = torch.zeros((), **f32)
        self.last_chol_ok = torch.ones((), **f32)

        # In-graph FP32 Adam state for trunk parameters (strictly excluding q3)
        self._trunk_params = critic.trunk_parameters()
        self._trunk_m = [torch.zeros_like(p) for p in self._trunk_params]
        self._trunk_v = [torch.zeros_like(p) for p in self._trunk_params]
        self._trunk_adam_step = torch.zeros((), **f32)

    def trunk_state_tensors(self) -> list[torch.Tensor]:
        return [
            self.critic.q3.weight, self.critic.q3.bias,
            *self._trunk_params, *self._trunk_m, *self._trunk_v, self._trunk_adam_step,
            self.last_trunk_loss, self.last_drift,
        ]

    def augment64(self, phi: torch.Tensor) -> torch.Tensor:
        """Augment phi [2, B, D] -> f = [phi, b_scale] in FP64 of shape [2, B, D+1]."""
        b_col = torch.full((2, phi.shape[1], 1), self.b_scale, device=phi.device, dtype=torch.float64)
        return torch.cat([phi.double(), b_col], dim=-1)

    @torch.no_grad()
    def _cap_vis_precision(self) -> None:
        """Degeneracy-safe FP64 spectral saturation guaranteeing cond(M_vis) <= ktd_vis_max_cond strictly."""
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
        critic: KTDPreRMSNormCritic | None = None,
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
    def _compute_bellman_targets_and_H(
        self,
        F_cur: torch.Tensor,
        F_nxt: torch.Tensor,
        w: torch.Tensor,
        r_rew: torch.Tensor,
        nd: torch.Tensor,
        sig_nxt: torch.Tensor,
        gamma: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        args = self.args
        B = F_cur.shape[1]
        q_nxt_self = torch.bmm(F_nxt, w.unsqueeze(-1)).squeeze(-1)  # [2, B]
        q_nxt_min = q_nxt_self.min(dim=0, keepdim=True).values      # [1, B]
        one_m_g = max(1.0 - gamma, 1e-4)
        lcb_pen = float(args.beta_td) * one_m_g * sig_nxt

        if args.ktd_bellman_mode == "twin_min":
            q_nxt_use = q_nxt_min.expand_as(q_nxt_self) - lcb_pen
            is_min = (q_nxt_self <= q_nxt_min + 1e-12).to(torch.float64)
            H_bell = F_cur - (gamma * nd.unsqueeze(0) * is_min).unsqueeze(-1) * F_nxt
        else:
            twin_pen = float(args.twin_cons_scale) * one_m_g * F.relu(q_nxt_self - q_nxt_min)
            q_nxt_use = q_nxt_self - twin_pen - lcb_pen
            H_bell = F_cur - (gamma * nd).view(1, B, 1) * F_nxt

        y_k = r_rew.view(1, B) + (gamma * nd).view(1, B) * q_nxt_use
        return y_k, H_bell

    @torch.no_grad()
    def readout_step_from_features(
        self,
        phi_cur: torch.Tensor,
        phi_nxt: torch.Tensor,
        r_rew: torch.Tensor,
        not_done: torch.Tensor,
        *,
        gamma: float = 0.99,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact FP64 257x257 online IV-Kalman-TD readout update (no_grad, zero .item()).

        Returns FP32 tensors needed for compiled/CUDA-graphed trunk update:
          (w_phi_n [2, D], b_n [2], y_n [2, B], W_b [2, B], lr_scale [()], q_mean [()], td_abs [B, 2]).
        """
        args = self.args
        B = phi_cur.shape[1]
        inv_B = 1.0 / float(B)
        rho_v = float(args.ktd_rho_vis)
        gamma_v = rho_v * float(args.ktd_kappa_vis) * float(args.ktd_alpha_vis_min)

        F_cur = self.augment64(phi_cur)
        F_nxt = self.augment64(phi_nxt)
        r_vec = r_rew.reshape(B).double()
        nd = not_done.reshape(B).double()
        is_first = (self.step_count == 0)

        if args.beta_td > 0.0 and not is_first:
            Y_nxt = torch.linalg.solve_triangular(self.L_vis, F_nxt.mT, upper=False)
            v_nxt = Y_nxt.square().sum(dim=1)
            sig_nxt = (self.R_t.clamp_min(1e-24).unsqueeze(-1) * v_nxt).clamp_min(1e-24).sqrt()
        else:
            sig_nxt = torch.zeros(2, B, device=self.device, dtype=torch.float64)

        q_cur = torch.bmm(F_cur, self.w.unsqueeze(-1)).squeeze(-1)  # [2, B]
        y_k, H_bell = self._compute_bellman_targets_and_H(F_cur, F_nxt, self.w, r_vec, nd, sig_nxt, gamma)
        e = y_k - q_cur  # [2, B]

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
            # 1-step epistemic variance ratio h^T (I + kappa*G_vis)^{-1} h = rho_v * h^T M_vis^{-1} h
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

        # 1. Exact 257x257 visitation precision M_vis update (drift preserves kappa; NIS boost genuinely inflates sigma_Q!)
        av3 = alpha_v.view(2, 1, 1)
        gv3 = (rho_v * float(args.ktd_kappa_vis) * alpha_v_base).expand(2).view(2, 1, 1)
        G_vis = torch.bmm((F_cur * W_b.unsqueeze(-1)).mT, F_cur) * inv_B
        self.M_vis.mul_(1.0 - av3).add_(self._eye * (av3 * rho_v)).add_(G_vis * gv3)
        if (self.step_count + 1) % max(1, int(args.ktd_vis_cap_freq)) == 0:
            self._cap_vis_precision()
            ok_v = torch.ones(2, device=self.device, dtype=torch.bool)
        else:
            L_v_new, info_v = torch.linalg.cholesky_ex(0.5 * (self.M_vis + self.M_vis.mT), check_errors=False)
            ok_v = (info_v == 0)
            self.L_vis.copy_(torch.where(ok_v.view(2, 1, 1), L_v_new, self.L_vis))

        # 2. Exact 257x257 online projected-Bellman operator A_td update + MAP innovation solve
        # Unsquared linear solve preserves full dQ/da spectrum & cond <= 1e4; fixed initial Bayesian
        # prior rho_0 stabilizes step-0 / post-forgetting low-n_td solves; exact c-equivariant M_vis
        # SPD fallback catches any off-policy near-zero eigenvalue crossing without squaring cond(A_td).
        at3 = alpha_t.view(2, 1, 1)
        G_td = torch.bmm((F_cur * W_b.unsqueeze(-1)).mT, H_bell) * inv_B
        self.n_td.mul_(1.0 - alpha_t).add_(1.0)
        self.A_td.mul_(1.0 - at3).add_(G_td)
        rho_p = float(args.ktd_rho_prior)
        rho_0 = float(getattr(args, "ktd_rho_prior_init", 0.0))
        A_reg = self.A_td + (rho_p * self.n_td).view(2, 1, 1) * self._reg_mat
        if rho_0 > 0.0:
            A_reg = A_reg + rho_0 * self._reg_mask_mat
        g_td = torch.bmm(F_cur.mT, (W_b * e).unsqueeze(-1)) * inv_B
        rhs = g_td - (rho_p * self._reg_mask * self.w).unsqueeze(-1)
        dw_sol, info_td = torch.linalg.solve_ex(A_reg, rhs, check_errors=False)
        dw = dw_sol.squeeze(-1)
        # Strictly c-equivariant singularity guard (uses max(e_rms, sqrt(R_t)) so rank-1 e->0 stays scale-invariant!)
        dq_rms = torch.bmm(F_cur, dw.unsqueeze(-1)).squeeze(-1).square().mean(dim=-1).sqrt()
        e_rms = (W_b * e.square()).mean(dim=-1).clamp_min(1e-24).sqrt()
        scale_ref = torch.maximum(e_rms, self.R_t.clamp_min(1e-24).sqrt())
        max_dq = (2.0 / max(1.0 - gamma, 1e-4)) * scale_ref
        ok_td = (info_td == 0) & torch.isfinite(dw).all(dim=-1) & (dq_rms <= max_dq)
        # Zero-sync exact NLMS fallback on singular off-policy step: ||f||^2 = fdim => |dq| <= |e| / n_td (never explodes!)
        nlms_scale = 1.0 / (float(self.fdim) * self.n_td.clamp_min(1.0))
        dw_safe = g_td.squeeze(-1) * nlms_scale.unsqueeze(-1)
        dw_safe = torch.where(torch.isfinite(dw_safe), dw_safe, torch.zeros_like(dw_safe))
        dw = torch.where(ok_td.unsqueeze(-1), dw, dw_safe)
        self.w.add_(dw)

        # Commit FP32 readout weights to critic.q3 in-place
        self.critic.q3.weight.data[:, :, 0].copy_(self.w[:, : self.hdim].float())
        self.critic.q3.bias.data[:, 0, 0].copy_((self.w[:, self.hdim] * self.b_scale).float())

        # Prepare strictly O(1), bit-exact c-invariant targets for trunk Adam step
        y_trunk, _ = self._compute_bellman_targets_and_H(F_cur, F_nxt, self.w, r_vec, nd, sig_nxt, gamma)
        inv_sqrt_R = self.R_t.clamp_min(1e-24).rsqrt()
        w_phi_n = (self.w[:, : self.hdim] * inv_sqrt_R.unsqueeze(-1)).float()
        b_n = (self.w[:, self.hdim] * self.b_scale * inv_sqrt_R).float()
        y_n = (y_trunk * inv_sqrt_R.unsqueeze(-1)).float()
        W_b_f = W_b.float()

        if args.ktd_trunk_plast:
            # Exact dimensionless unexplained-variance ratio (1 - R^2) = R_t / (Var(y) + R_t)
            y_var = y_trunk.var(dim=-1).clamp_min(1e-24)
            lr_scale = (self.R_t / (y_var + self.R_t)).mean().clamp(0.0, 1.0).float()
        else:
            lr_scale = torch.ones((), device=self.device, dtype=torch.float32)

        self.step_count += 1
        self.last_chol_ok.copy_((ok_v & ok_td).all().to(torch.float32))
        self.last_sigma_q.copy_(sig_nxt.mean().float())
        td_abs = e.abs().transpose(0, 1).float()
        self.last_td_abs.copy_(td_abs.mean())
        return w_phi_n, b_n, y_n, W_b_f, lr_scale, q_cur.mean().float(), td_abs

    def trunk_step_fn(
        self,
        x: torch.Tensor,
        a: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        w_phi_n: torch.Tensor,
        b_n: torch.Tensor,
        y_n: torch.Tensor,
        W_b: torch.Tensor,
        lr_scale: torch.Tensor,
        *,
        amp: bool = True,
    ) -> torch.Tensor:
        """100% CUDA-graphable, O(1) c-invariant FP32 trunk Adam step with L_rank preservation."""
        args = self.args
        phi_cur = self.critic.forward_features(x, a, zsa, zs, amp=amp, detached=False)
        q_n = (phi_cur * w_phi_n.unsqueeze(1)).sum(dim=-1) + b_n.unsqueeze(1)
        loss_td = (W_b * F.huber_loss(q_n, y_n, reduction="none", delta=3.0)).mean()
        lam_r = float(args.ktd_lam_rank)
        trunk_loss = loss_td + lam_r * _phi_rank_loss(phi_cur) if lam_r > 0.0 else loss_td

        scale = 256.0 if amp else 1.0
        grads = torch.autograd.grad(trunk_loss * scale, self._trunk_params)

        with torch.no_grad():
            self._trunk_adam_step.add_(1.0)
            step_f = self._trunk_adam_step
            bc1 = 1.0 - torch.exp(step_f * math.log(0.9))
            bc2 = 1.0 - torch.exp(step_f * math.log(0.999))
            step_size = (float(args.critic_lr) * lr_scale) / bc1
            inv_bc2_sqrt = bc2.rsqrt()
            inv_scale = 1.0 / scale
            drift_acc = torch.zeros((), device=self.device, dtype=torch.float32)
            for p, g, mb, vb in zip(self._trunk_params, grads, self._trunk_m, self._trunk_v):
                gg = g * inv_scale
                mb.mul_(0.9).add_(gg, alpha=0.1)
                vb.mul_(0.999).addcmul_(gg, gg, value=0.001)
                upd = (mb / vb.sqrt().mul_(inv_bc2_sqrt).add_(1e-8)) * step_size
                p.data.sub_(upd)
                if p.ndim == 3:
                    drift_acc = drift_acc + (upd.square().mean() / p.data.square().mean().clamp_min(1e-8)).sqrt()
            self.last_drift.copy_((drift_acc * (1.0 / 7.0)).double())
            loss_det = trunk_loss.detach()
            self.last_trunk_loss.copy_(loss_det)
        return loss_det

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
        critic_target: KTDPreRMSNormCritic | None = None,
        gamma: float = 0.99,
        use_amp: bool | None = None,
        update_trunk: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full decomposed critic step (readout IV-KTD + trunk Adam + optional Polyak target)."""
        args = self.args
        amp = bool(args.critic_amp_fp16) if use_amp is None else bool(use_amp)
        with torch.no_grad():
            phi_cur = self.critic.forward_features(x, a, zsa, zs, amp=amp, detached=True)
            tgt_net = self.critic if (critic_target is None or args.tau_targ >= 1.0) else critic_target
            phi_nxt = tgt_net.forward_features(x_next, a_next, zsa_next, zs_next, amp=amp, detached=True)
            w_phi_n, b_n, y_n, W_b, lr_scale, q_mean, td_abs = self.readout_step_from_features(
                phi_cur, phi_nxt, r_rew, not_done, gamma=gamma
            )

        if update_trunk:
            c_loss = self.trunk_step_fn(x, a, zsa, zs, w_phi_n, b_n, y_n, W_b, lr_scale, amp=amp)
        else:
            c_loss = torch.zeros((), device=self.device, dtype=torch.float32)

        with torch.no_grad():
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
            "ktd/drift": self.last_drift.float(),
        }


# ---------------------------------------------------------------------------
# Exact 1-Pass Coupled IFT Posterior Thompson Sampling (ZERO finite diffs!)
# ---------------------------------------------------------------------------


def compute_ift_thompson_delta(
    layout: SiTUGLUActorLayout,
    mu: nn.Parameter,
    bng: ActorHAABNGOptimizer,
    critic: KTDPreRMSNormCritic,
    ktd: KTDReadoutCriticOptimizer,
    fixed_encoder: SALEEncoder,
    x: torch.Tensor,
    f_zs: torch.Tensor,
    *,
    ift_denom: float = 5.0,
    q_tr: float = 0.5,
    da_cap: float = 0.20,
    dw_readout: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact dimensionless 1-pass IFT pullback of readout posterior sample through ActorHAABNG."""
    B = x.shape[0]
    with torch.no_grad():
        dw_c = ktd.sample_posterior_delta(generator=generator) if dw_readout is None else dw_readout
        dw_phi = dw_c[:, : critic.hdim].detach()  # [2, D]

    weights = bng.split_flat(mu)
    gu1, d1, gu2, d2, w3b = weights
    g1, u1 = F.linear(x, gu1).chunk(2, dim=-1)
    h1 = F.linear(situ_glu(g1, u1), d1)
    g2, u2 = F.linear(h1, gu2).chunk(2, dim=-1)
    h2 = F.linear(situ_glu(g2, u2), d2)
    h2_aug = torch.cat([h2, torch.ones((B, 1), device=x.device, dtype=x.dtype)], dim=-1)
    u_pre = F.linear(h2_aug, w3b)
    a_mu = u_pre.clamp(-1.0, 1.0)

    a_leaf = a_mu.detach().requires_grad_(True)
    fe = fixed_encoder
    zh = F.elu(F.linear(torch.cat([f_zs, a_leaf], dim=-1), fe.zsa1.weight.detach(), fe.zsa1.bias.detach()))
    zh = F.elu(F.linear(zh, fe.zsa2.weight.detach(), fe.zsa2.bias.detach()))
    zsa = F.linear(zh, fe.zsa3.weight.detach(), fe.zsa3.bias.detach())

    phi = critic.forward_features(x, a_leaf, zsa, f_zs, amp=False, detached=True)
    u_ep = 0.5 * (phi * dw_phi.unsqueeze(1)).sum(dim=(0, 2))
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
# Host Rollout Policy (actor_bng | ktd_ift_ts | gauss — strictly 1 fwd/step)
# ---------------------------------------------------------------------------


class KTDHostPolicy(ActorBNGHostPolicy):
    """Host mirror: env 0 runs greedy mean mu; envs 1..E-1 run actor_bng or ktd_ift_ts."""

    def __init__(self, agent: KTDReadoutAgent, num_envs: int):
        super().__init__(agent, num_envs)
        self.agent = agent
        self._dw_ep_np = np.zeros((num_envs, self.layout.total_params), dtype=np.float32)

    def init_episodes(self, rng: np.random.Generator) -> None:
        self._dw_ep_np.fill(0.0)
        if self.explore_mode == "ktd_ift_ts":
            self._rebuild_w_env()
        else:
            super().init_episodes(rng)

    def _rebuild_w_env(self) -> None:
        if self.explore_mode == "ktd_ift_ts":
            self.w_env[0] = self.mu_np
            if self.num_envs > 1:
                self.w_env[1:] = self.mu_np[None, :] + self._dw_ep_np[1:]
        else:
            super()._rebuild_w_env()

    def on_episode_reset(self, env_idx: int, rng: np.random.Generator) -> None:
        if self.explore_mode != "ktd_ift_ts":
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
        if self.explore_mode == "ktd_ift_ts":
            return self.forward_per_env(x)
        return super().act_rollout(x, rng, exploration_noise)


# ---------------------------------------------------------------------------
# Fast Split-Graph Rung 3A Agent (Exact FP64 IV-KTD + Graphed Trunk/Actor/Enc)
# ---------------------------------------------------------------------------


def _build_ktd_critic(args: Args, obs_dim: int, act_dim: int, device: torch.device) -> nn.Module:
    return KTDPreRMSNormCritic(
        obs_dim, act_dim, args.zs_dim, args.critic_hidden_dim, args.critic_situglu_dim,
        final_rms_norm=args.final_rms_norm, zero_init_head=True, q0_init_scale=args.ktd_q0_init_scale,
    ).to(device)


class KTDReadoutAgent(bng_mod.ActorHAABNGAgent):
    """Fast split-CUDA-graph agent: graphed precompute/encoder/trunk/actor/H_aa + eager 0.04ms FP64 KTD solve."""

    def __init__(self, raw_obs_dim: int, act_dim: int, args: Args, device: torch.device):
        orig_builder = td7._build_critic
        td7._build_critic = _build_ktd_critic
        try:
            super().__init__(raw_obs_dim, act_dim, args, device)
        finally:
            td7._build_critic = orig_builder
        self._epi_stats = {"n": 0, "da_rms_raw": 0.0, "cap_hit": 0.0, "cos": 0.0}

    def can_sample_ift_ts(self) -> bool:
        return self.replay.size >= self.args.batch_size and self.bng.curv_step > 0 and self.training_steps > 0

    def make_host_policy(self, num_envs: int) -> KTDHostPolicy:
        return KTDHostPolicy(self, num_envs)

    @torch.no_grad()
    def hard_update(self) -> None:
        if self.args.tau_targ >= 1.0:
            super().hard_update()
            return
        c_targ_ids = {id(p) for p in self.critic_target.parameters()}
        for dst, src in self._hard_updates:
            if not any(id(t) in c_targ_ids for t in dst):
                torch._foreach_copy_(dst, src)
        self.actor_target_w.copy_(self.mu.detach())
        self.replay.max_priority.copy_(self.replay.priority.max().clamp_min(1.0))

    def _compute_prefit_ev_fn(
        self,
        s_raw: torch.Tensor,
        actions: torch.Tensor,
        s_next_raw: torch.Tensor,
        rewards: torch.Tensor,
        terminations: torch.Tensor,
    ) -> torch.Tensor:
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        zs = self.fixed_encoder.zs(x)
        zsa = self.fixed_encoder.zsa(zs, actions)
        q_pred = self.critic(x, actions, zsa, zs).mean(dim=1)
        enc_n = self.fixed_encoder if self.args.tau_targ >= 1.0 else self.fixed_encoder_target
        crit_n = self.critic if self.args.tau_targ >= 1.0 else self.critic_target
        zs_next = enc_n.zs(x_next)
        a_next = self.actor_target_eval(x_next)
        zsa_next = enc_n.zsa(zs_next, a_next)
        q_next = crit_n(x_next, a_next, zsa_next, zs_next).min(dim=1).values
        q_targ = rewards + self.args.gamma * (1.0 - terminations) * q_next
        return td7.explained_variance(q_pred, q_targ)

    def _init_engine(self, maybe_compile) -> None:
        if self.args.compile:
            torch._dynamo.config.trace_autograd_ops = True

        want_graphs = self.args.use_cuda_graphs
        self.args.use_cuda_graphs = False
        orig_arch = self.args.critic_arch
        self.args.critic_arch = "ln_situglu"  # Triton fused encoder + PyTorch critic
        try:
            td7.TD7CleanAgent._init_engine(self, maybe_compile)
        finally:
            self.args.critic_arch = orig_arch
            self.args.use_cuda_graphs = want_graphs

        self.ktd = KTDReadoutCriticOptimizer(self.critic, self.args, self.device)
        self.bng = FastActorHAABNGOptimizer(self.layout, self.mu, self.args, self.device)

        B = self.args.batch_size
        B_h = min(self.args.curv_batch_size, B)
        A = self.act_dim
        D = self.args.critic_hidden_dim
        Z = self.args.zs_dim
        bs = max(1, int(self.args.curv_freq) * int(self.args.policy_freq))
        self.graph_block_size = bs
        f32 = dict(device=self.device, dtype=torch.float32)

        # Static block precompute + encoder buffers (100% CUDA-graphed!)
        tb = bs * B
        self._blk_ind = torch.zeros(tb, device=self.device, dtype=torch.long)
        self._blk_x = torch.zeros(tb, self.obs_dim, **f32)
        self._blk_a = torch.zeros(tb, A, **f32)
        self._blk_fzs = torch.zeros(tb, Z, **f32)
        self._blk_fzsa = torch.zeros(tb, Z, **f32)
        self._blk_r = torch.zeros(tb, **f32)
        self._blk_nd = torch.zeros(tb, **f32)
        self._blk_xn = torch.zeros(tb, self.obs_dim, **f32)
        self._blk_an = torch.zeros(tb, A, **f32)
        self._blk_fzsn = torch.zeros(tb, Z, **f32)
        self._blk_fzsan = torch.zeros(tb, Z, **f32)

        # Static per-step buffers for graphed trunk+LAP+actor & readout feature extraction
        self._st_ind = torch.zeros(B, device=self.device, dtype=torch.long)
        self._st_x = torch.zeros(B, self.obs_dim, **f32)
        self._st_a = torch.zeros(B, A, **f32)
        self._st_fzs = torch.zeros(B, Z, **f32)
        self._st_fzsa = torch.zeros(B, Z, **f32)
        self._st_xn = torch.zeros(B, self.obs_dim, **f32)
        self._st_an = torch.zeros(B, A, **f32)
        self._st_fzsn = torch.zeros(B, Z, **f32)
        self._st_fzsan = torch.zeros(B, Z, **f32)
        self._st_phi_cur = torch.zeros(2, B, D, **f32)
        self._st_phi_nxt = torch.zeros(2, B, D, **f32)
        self._st_w_phi_n = torch.zeros(2, D, **f32)
        self._st_b_n = torch.zeros(2, **f32)
        self._st_y_n = torch.zeros(2, B, **f32)
        self._st_W_b = torch.zeros(2, B, **f32)
        self._st_lr_scale = torch.ones((), **f32)
        self._st_td_abs = torch.zeros(B, 2, **f32)

        # Static curvature Part-1 buffers
        self._curv_x = torch.zeros(B, self.obs_dim, **f32)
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

        # Compile pure-GPU sub-functions
        self._ktd_precompute_fn_c = maybe_compile(self._ktd_precompute_fn)
        self._feat_pair_fn_c = maybe_compile(self._feat_pair_fn)
        self._trunk_lap_fn_c = maybe_compile(self._trunk_lap_fn)
        self._actor_step_fn_c = maybe_compile(self._fast_actor_step_fn)
        self._curv_part1_fn_c = maybe_compile(self._fast_curv_part1_fn)
        self.bng.compile_curvature_finish(maybe_compile)

        # Build CUDA-graph-capturable sub-steps (ZERO cuSOLVER getrf inside graphs!)
        self._gfn_blk_pre = self._make_blk_pre_enc_fn(bs)
        self._gfn_feat_pair = self._make_feat_pair_graph_fn()
        self._gfn_trunk_only = self._make_trunk_actor_graph_fn(update_actor=False)
        self._gfn_trunk_actor = self._make_trunk_actor_graph_fn(update_actor=True)
        self._gfn_curv1 = lambda: self._curv_part1_fn_c(self._curv_x, self._curv_fzs)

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
        else:
            self._graphs = None

    def _ktd_precompute_fn(
        self, s_raw, a, s_next_raw, r, not_done, next_a_rep, has_next_a, noise_1, noise_2
    ):
        args = self.args
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)
        x_next = transform_obs_torch(s_next_raw, self.obs_mean, self.obs_inv_std, args.obs_lift)

        with torch.autocast("cuda", dtype=torch.float16):
            f_zs = self.fixed_encoder.zs(x)
            f_zsa = self.fixed_encoder.zsa(f_zs, a)
            enc_nxt = self.fixed_encoder if args.tau_targ >= 1.0 else self.fixed_encoder_target
            f_zs_next = enc_nxt.zs(x_next)

        next_mu = self.actor_target_eval(x_next)
        eps_1 = (noise_1 * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
        a_next_mu = (next_mu + eps_1).clamp(-1.0, 1.0)
        with torch.autocast("cuda", dtype=torch.float16):
            f_zsa_next_mu = enc_nxt.zsa(f_zs_next, a_next_mu)

        if args.traj_max_backup:
            eps_2 = (noise_2 * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
            a_next_rep = (next_a_rep + eps_2).clamp(-1.0, 1.0)
            with torch.autocast("cuda", dtype=torch.float16):
                f_zsa_next_rep = enc_nxt.zsa(f_zs_next, a_next_rep)
            eval_net = self.critic if args.tau_targ >= 1.0 else self.critic_target
            use_amp = bool(args.critic_amp_fp16)
            q_mu = (
                eval_net.forward_amp(x_next, a_next_mu, f_zsa_next_mu.float(), f_zs_next.float())
                if use_amp
                else eval_net(x_next, a_next_mu, f_zsa_next_mu.float(), f_zs_next.float())
            ).min(dim=1, keepdim=True).values
            q_rep = (
                eval_net.forward_amp(x_next, a_next_rep, f_zsa_next_rep.float(), f_zs_next.float())
                if use_amp
                else eval_net(x_next, a_next_rep, f_zsa_next_rep.float(), f_zs_next.float())
            ).min(dim=1, keepdim=True).values
            valid = has_next_a > 0.5
            pick_rep = valid & (q_rep > q_mu)
            a_next = torch.where(pick_rep, a_next_rep, a_next_mu)
            f_zsa_next = torch.where(pick_rep, f_zsa_next_rep, f_zsa_next_mu)
            valid_f = valid.float()
            rmax_frac = (pick_rep.float() * valid_f).sum() / valid_f.sum().clamp_min(1.0)
        else:
            a_next = a_next_mu
            f_zsa_next = f_zsa_next_mu
            rmax_frac = torch.zeros((), device=x.device, dtype=torch.float32)

        x_bf = x.clamp(-65000.0, 65000.0).half()
        a_bf = a.clamp(-65000.0, 65000.0).half()
        xn_bf = x_next.clamp(-65000.0, 65000.0).half()
        oano = torch.cat([x_bf, a_bf, xn_bf], dim=-1)
        return (
            oano, x, a.contiguous(), f_zs.float(), f_zsa.float(),
            r.squeeze(-1), not_done.squeeze(-1),
            x_next, a_next, f_zs_next.float(), f_zsa_next.float(), rmax_frac,
        )

    def _feat_pair_fn(self, x, a, fzsa, fzs, xn, an, fzsan, fzsn):
        amp = bool(self.args.critic_amp_fp16)
        phi_cur = self.critic.forward_features(x, a, fzsa, fzs, amp=amp, detached=True)
        tgt_net = self.critic if self.args.tau_targ >= 1.0 else self.critic_target
        phi_nxt = tgt_net.forward_features(xn, an, fzsan, fzsn, amp=amp, detached=True)
        return phi_cur, phi_nxt

    def _trunk_lap_fn(self, ind, x, a, fzsa, fzs, w_phi_n, b_n, y_n, W_b, lr_scale, td_abs):
        args = self.args
        c_loss = self.ktd.trunk_step_fn(
            x, a, fzsa, fzs, w_phi_n, b_n, y_n, W_b, lr_scale, amp=bool(args.critic_amp_fp16)
        )
        with torch.no_grad():
            if args.tau_targ < 1.0:
                tau = float(args.tau_targ)
                for pt, p in zip(self.critic_target.parameters(), self.critic.parameters()):
                    pt.data.lerp_(p.data, tau)
            td_max = td_abs.max(dim=1).values
            priority = td_max.clamp_min(args.min_priority).pow(args.lap_alpha)
            self.replay.priority[ind] = priority
            torch.maximum(self.replay.max_priority, priority.max(), out=self.replay.max_priority)
            floor_frac = (td_max <= args.min_priority).float().mean()
        return c_loss, floor_frac

    def _fast_actor_step_fn(self, x, a_rep, f_zs, f_zsa):
        args = self.args
        B = x.shape[0]
        fe = self.fixed_encoder
        use_amp = bool(args.critic_amp_fp16)

        a_0 = self.layout.forward_single(x, self.mu, "proj_box")
        a_leaf = a_0.detach().requires_grad_(True)
        if use_amp:
            with torch.autocast("cuda", dtype=torch.float16):
                zh = F.elu(F.linear(torch.cat([f_zs, a_leaf], dim=-1), fe.zsa1.weight.detach(), fe.zsa1.bias.detach()))
                zh = F.elu(F.linear(zh, fe.zsa2.weight.detach(), fe.zsa2.bias.detach()))
                zsa_0 = F.linear(zh, fe.zsa3.weight.detach(), fe.zsa3.bias.detach())
            phi_0 = self.critic.forward_features(x, a_leaf, zsa_0.float(), f_zs, amp=True, detached=True)
        else:
            zh = F.elu(F.linear(torch.cat([f_zs, a_leaf], dim=-1), fe.zsa1.weight.detach(), fe.zsa1.bias.detach()))
            zh = F.elu(F.linear(zh, fe.zsa2.weight.detach(), fe.zsa2.bias.detach()))
            zsa_0 = F.linear(zh, fe.zsa3.weight.detach(), fe.zsa3.bias.detach())
            phi_0 = self.critic.forward_features(x, a_leaf, zsa_0, f_zs, amp=False, detached=True)

        q_0 = self.critic.readout(phi_0, detached=True)
        q_bar_0 = q_0.mean(dim=1)
        loss_q = -q_bar_0.mean()
        (da_sum,) = torch.autograd.grad(-q_bar_0.sum(), (a_leaf,))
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
                    q_rep.min(dim=1).values, q_bar_0.detach(), a_0.detach(), a_rep, da_q, self.tau_a,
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
        self.bng.apply_mean_step(g_flat)
        return act_loss, jf, wm, gr

    def _fast_curv_part1_fn(self, x: torch.Tensor, f_zs: torch.Tensor) -> None:
        pre = self.bng.precompute_curvature_inputs(x, f_zs, self.critic, self.fixed_encoder)
        self._cg_grad_a.copy_(pre[0])
        self._cg_H_aa.copy_(pre[1])
        self._cg_u_sub.copy_(pre[2])
        self._cg_dg1.copy_(pre[3])
        self._cg_du1.copy_(pre[4])
        self._cg_dg2.copy_(pre[5])
        self._cg_du2.copy_(pre[6])
        for l in range(5):
            self._cg_A_hats[l].copy_(pre[7 + l])
            self._cg_x_acts_sub[l].copy_(pre[12 + l])

    def _make_blk_pre_enc_fn(self, bs: int):
        B = self.args.batch_size
        tb = bs * B

        def fn():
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

        return fn

    def _make_feat_pair_graph_fn(self):
        def fn():
            with torch.no_grad():
                pc, pn = self._feat_pair_fn_c(
                    self._st_x, self._st_a, self._st_fzsa, self._st_fzs,
                    self._st_xn, self._st_an, self._st_fzsan, self._st_fzsn,
                )
                self._st_phi_cur.copy_(pc)
                self._st_phi_nxt.copy_(pn)

        return fn

    def _make_trunk_actor_graph_fn(self, *, update_actor: bool):
        def fn():
            c_loss, floor_frac = self._trunk_lap_fn_c(
                self._st_ind, self._st_x, self._st_a, self._st_fzsa, self._st_fzs,
                self._st_w_phi_n, self._st_b_n, self._st_y_n, self._st_W_b,
                self._st_lr_scale, self._st_td_abs,
            )
            self.metrics[1].copy_(c_loss)
            self.metrics[4].copy_(floor_frac)
            if update_actor:
                act_loss, jf, wm, gr = self._actor_step_fn_c(self._st_x, self._st_a, self._st_fzs, self._st_fzsa)
                self.metrics[6].copy_(act_loss)
                if self.args.nonlocal_pull:
                    self.metrics[9].copy_(jf)
                    self.metrics[10].copy_(wm)
                    self.metrics[11].copy_(gr)
                self._curv_x.copy_(self._st_x)
                self._curv_fzs.copy_(self._st_fzs)

        return fn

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

        if self._graphs is not None:
            self._replay_graph(self._graphs[3 if do_actor else 2])
        else:
            (self._gfn_trunk_actor if do_actor else self._gfn_trunk_only)()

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
            # Reuse block precompute+encoder graph whenever n_run == bs (the 99% hot path!)
            if n_run == bs:
                self._replay_graph(self._graphs[0]) if self._graphs is not None else self._gfn_blk_pre()
                for i in range(bs):
                    self.training_steps += 1
                    do_actor = (self.training_steps % pf == 0)
                    self._run_slice_step(slice(i * B, (i + 1) * B), do_actor)
                self._replay_graph(self._graphs[4]) if self._graphs is not None else self._gfn_curv1()
                self.bng.finish_curvature_from_precomp(
                    self._cg_grad_a, self._cg_H_aa, self._cg_u_sub,
                    self._cg_dg1, self._cg_du1, self._cg_dg2, self._cg_du2,
                    tuple(self._cg_A_hats), tuple(self._cg_x_acts_sub),
                    compute_align=(remaining <= bs),
                )
                remaining -= bs
            else:
                # Tail steps before target_update_rate boundary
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
                            self.bng.update_curvature(self._curv_x, self._curv_fzs, self.critic, self.fixed_encoder)
                            self._single_actor_since_curv = 0
                remaining -= n_run

            if self.training_steps % rate == 0:
                self.hard_update()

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
            self.layout, self.mu, self.bng, self.critic, self.ktd, self.fixed_encoder, x, f_zs,
            ift_denom=args.epi_ift_denom, q_tr=args.epi_q_tr, da_cap=args.epi_da_cap, generator=generator,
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
    def compute_diagnostics(self, num_states: int = 512) -> dict[str, torch.Tensor]:
        n = min(num_states, max(1, self.replay.size))
        idx = torch.randint(0, max(1, self.replay.size), (n,), device=self.device)
        s_raw, a_rep, *_ = self.replay.split(self.replay.storage.index_select(0, idx))
        x = transform_obs_torch(s_raw, self.obs_mean, self.obs_inv_std, self.args.obs_lift)
        zs = self.fixed_encoder.zs(x)
        out = inspect_ktd_critic_health(self.critic, x, a_rep, self.fixed_encoder.zsa(zs, a_rep), zs)
        out.update(self.ktd.diagnostics())
        return out


# ---------------------------------------------------------------------------
# Standalone Trainer
# ---------------------------------------------------------------------------


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for ktd_readout_v1")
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
        agent = KTDReadoutAgent(raw_obs_dim, act_dim, args, device)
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
                                    writer.add_scalar("charts/episodic_length", int(final_infos[idx_i]["episode"]["l"][0]), global_step)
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
                        probe_raw = obs_te[:32, 0].detach().cpu().numpy()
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
                mt = {
                    "critic/encoder_loss": agent.metrics[0], "critic/loss": agent.metrics[1],
                    "critic/q_mean": agent.metrics[2], "critic/absolute_td": agent.metrics[3],
                    "critic/priority_floor_fraction": agent.metrics[4], "actor/loss": agent.metrics[6],
                    "critic/prefit_ev": prefit_ev, "bng/tau_a": agent.bng.tau_a, "bng/act_std": act_std_t,
                    "bng/hessian_align": agent.bng.metrics[0], "bng/quad_norm": agent.bng.metrics[1],
                    "bng/tr_scale": agent.bng.metrics[2], "bng/max_cond": agent.bng.compute_max_cond(),
                }
                if args.traj_max_backup:
                    mt["leap/replay_max_frac"] = agent.metrics[8]
                if args.nonlocal_pull:
                    mt.update({"leap/nl_jump_frac": agent.metrics[9], "leap/nl_w_mean": agent.metrics[10], "leap/nl_grad_ratio": agent.metrics[11]})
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
                    f"[ktd_readout|{args.explore_mode}|b1={int(args.traj_max_backup)}] "
                    f"step={global_step} eval_ret={em['eval/episodic_return']:.1f} overest={em['eval/q_overest_ratio']:.3f} "
                    f"SPS={int(sps)} tau_a={last_logged.get('bng/tau_a', 0.0):.2f} "
                    f"h2_rank={last_logged.get('critic/h2_eff_rank', 0.0):.2f} "
                    f"dead=({last_logged.get('critic/dead_q1_frac', 0.0):.4f},{last_logged.get('critic/dead_q2_frac', 0.0):.4f}) "
                    f"nu={last_logged.get('ktd/nu_ema', 1.0):.2f} a_td={last_logged.get('ktd/alpha_td', 0.0):.4f} "
                    f"R_s={last_logged.get('ktd/R_sqrt', 0.0):.2f} "
                    f"cond=({last_logged.get('ktd/cond_vis', 0.0):.0f},{last_logged.get('ktd/cond_td', 0.0):.0f}) "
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

        med_upd = float(np.median(update_times_ms)) if update_times_ms else 0.0
        med_roll = float(np.median(rollout_times_ms)) if rollout_times_ms else 0.0
        summary.update(
            global_step=global_step, training_steps=agent.training_steps, replay_size=agent.replay.size,
            last_logged=last_logged, update_ms_per_rollout=med_upd, rollout_ms_per_rollout=med_roll,
            total_ms_per_rollout=med_upd + med_roll,
            sps=(global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6),
            agent=agent, host_policy=host_policy,
        )
    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))
