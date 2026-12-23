# TD7 SELVES v5b (Route 1 — Activity-Gated Reward-Orthogonal Metric-Repelling Selves):
#
# Post-mortem fixes over frozen `td7_selves_v5_repel.py` (job 45221, HalfCheetah-v4 sincos):
#   1. NaN root cause (488k): `alpha_loss = -exp(log_alpha) * (H_target - H)` with unclamped `log_alpha`
#      under a saturated `LOG_STD_MIN = -5` niche produced exponential gradient growth `g ~ 2e19` ->
#      `g^2 = 4e38 > float32_max` -> Adam `exp_avg_sq = Inf` -> `NaN` -> `linalg.eigh` crash at 600k.
#      Fix: standard SAC linear `log_alpha` loss `-(alpha_mask * log_alpha * (H_target - H))`, in-place
#      `log_alpha.clamp_(-10.0, 2.0)`, and clamped actor actions `(mu + sigma * eps).clamp(-1, 1)` so
#      convex `||z||_M` never sees impossible `|a| > 1` OOD actions that blew `sigma_niche` up to 0.83-1.0.
#   2. Static-posture lock-in (200k): 5/7 niches froze in static joint-limit poses (`pay = -600`,
#      `e_t = 0.000`). Fix: O(d)-equivariant dynamical activity gate `act_gate_t = tanh(e_t / e_0)` with
#      `e_t = ||W_delta (s' - s)||_2 / sqrt(d)` (via uncentered `OnlineSPDWhitener`, 100% CPU f64):
#        * Target `psi_u` accumulates `act_gate_t * u_phi(s')`.
#        * Target `H_act` (slot 1) accumulates `act_gate_t + not_done * gamma * H_act(s', a')`.
#        * Preserves exact Matrix PopArt `psi_u^{new} = M @ psi_u^{old} + d_shift * H_act` to 1e-7,
#          crushes frozen poses (`act_gate -> 0`, `surv_act -> 0`, `D_k -> 0`), crushes Hopper/Walker2d
#          early face-plants AND standing still, while giving 99%+ credit to active locomotion/rolling.
#   3. `intra_niche_gpi` apples-to-oranges fix: v5 compared deterministic `mu_hi` (90 deg) against noisy
#      `mu + 0.83*eps` (10 deg), overwriting `niche_5@10deg (+8.6k)` and `niche_7@10deg (+7.8k)` with
#      frozen `-600` poses. Default `intra_niche_gpi=False` (faster + clean homotopy via weight sharing),
#      and when enabled compares deterministic `mu_hi` against deterministic `mu_cur`.
#   4. Native `--obs-mode drift_fourier` support via `OnlineDriftDetector` (3-snapshot shift register).
#   5. Zero CUDA `float64` / `cuSOLVER` kernels (all small f64 linear algebra runs strictly on CPU).
from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Optional, Sequence

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.timing import PhaseTimer
from cleanrl.td7.selves.selves_core import (
    OBS_MODES,
    Encoder,
    EnsembleActor,
    EnsembleCritic,
    HierarchicalLAPBuffer,
    HostEnsemblePolicy,
    HostGPIPolicy,
    MultiStepGraphRunner,
    ObsEncoder,
    OnlineDriftDetector,
    OnlineSPDWhitener,
    PerComponentTargetBounds,
    RadialTargetBounds,
    _haar_orthogonal_rows,
    apply_matrix_popart_,
    expand_self_wants,
    make_orthogonal_matrix,
)

PITCH = 1  # Diagnostic telemetry ONLY (for measuring net torso rotations in eval logs, NEVER fed to learner).
LOG_ALPHA_MIN = -10.0  # alpha >= ~4.5e-5
LOG_ALPHA_MAX = 2.0    # alpha <= ~7.39 (normalized actor objective is O(1..10))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    save_model: bool = True
    """whether to save checkpoints into `runs/{run_name}`"""
    checkpoint_steps: str = "400000,800000"
    """comma-separated env steps at which to save intermediate checkpoints for audit_suite.py"""
    compile: bool = True
    """compile loss functions with Inductor before capturing CUDA graphs"""

    # Observation encoding & basis-invariance controls
    obs_mode: str = "drift_fourier"
    """observation lift: raw | sincos_pitch | perdim_fourier | rotinv_fourier | zca | zca_fourier | drift_fourier"""
    obs_rotation_seed: int = -1
    """if >= 0, apply a fixed Haar-random orthogonal matrix Q to raw obs before the agent sees it"""
    isotropic_init: bool = True
    """use isotropic Gaussian N(0, 1/fan_in) + zero bias on layer-0 of Encoder/Actor/Critic for O(d) init"""
    lin_dim: int = 64
    """linear-branch width for rotinv_fourier"""
    n_fourier: int = 64
    """number of learned Fourier frequencies (2*n_fourier sin/cos dims) for zca_fourier / rotinv_fourier"""
    learnable_fourier: bool = True
    """whether W_f, b_f in zca_fourier / rotinv_fourier receive critic gradients"""
    fourier_lr: float = 5e-5
    """low learning rate for obs_encoder.fourier_proj to keep periodic phase updates smooth"""
    obs_grad_clip: float = 1.0
    """max L2 grad norm for obs_encoder parameters (0 disables)"""
    obs_zca_delta_max: float = 0.05
    """trust-region log-eigenvalue clamp per flush for obs_encoder's OnlineSPDWhitener"""
    obs_zca_tau_log: float = 0.10
    """log-Euclidean EMA rate for obs_encoder's OnlineSPDWhitener"""
    drift_lag_short: int = 50
    """short lag L1 for OnlineDriftDetector Hurst ballistic SFA in drift_fourier mode"""
    drift_lag_long: int = 250
    """long lag L2 for OnlineDriftDetector Hurst ballistic SFA in drift_fourier mode"""
    drift_t_skip: int = 100
    """startup transient frames skipped before computing drift moments"""
    drift_max_modes: int = 2
    """max number of secular drift modes extracted by OnlineDriftDetector"""
    drift_ema_tau: float = 0.05
    """per-episode EMA rate for OnlineDriftDetector"""
    drift_lam_lo: float = 12.0
    """lower Hurst scaling gate threshold for OnlineDriftDetector (g=0 below)"""
    drift_lam_hi: float = 20.0
    """upper Hurst scaling gate threshold for OnlineDriftDetector (g=1 above)"""

    # Route 1: Activity-Gated Metric-Repelling Selves, OLS Orthogonalization & Matrix PopArt
    num_selves: int = 8
    """total decoupled selves K (slot 0 = pure pay, slots 1..K-1 = repelling Pareto-ray niches)"""
    theta_min_deg: float = 10.0
    """minimum Pareto angle (degrees) for niches 1..K-1; ray spans [theta_min_deg, 90]"""
    phi_delta_max: float = 0.10
    """trust-region log-eigenvalue clamp for phi OnlineSPDWhitener (PopArt)"""
    phi_tau_log: float = 0.10
    """log-Euclidean EMA rate for phi OnlineSPDWhitener"""
    mu_tau: float = 0.05
    """EMA rate for centering phi_whitener toward Self 0's occupancy mean mu_0"""
    delta_zca_delta_max: float = 0.05
    """trust-region clamp for uncentered delta_whitener on (s' - s) dynamical activity"""
    delta_zca_tau_log: float = 0.10
    """log-Euclidean EMA rate for delta_whitener"""
    activity_e0: float = 0.50
    """scale e_0 for O(d)-invariant dynamical activity gate tanh(||W_delta(s'-s)|| / (e_0 * sqrt(d)))"""
    stat_update_freq: int = 2500
    """env steps between SPD PopArt + OLS reward-projector + sequential M_{<k}^r geometry updates"""
    stat_sample_size: int = 8192
    """max replay transitions sampled per geometry/OLS update"""
    ols_ridge_rel: float = 1e-4
    """trace-scaled relative ridge for exact instantaneous-covariance OLS e_r"""
    r2_full_thresh: float = 0.10
    """R^2 threshold above which reward projection alpha_r reaches 1.0"""
    gram_ridge: float = 0.25
    """ridge lambda_g in sequential Cholesky projector M_{<k}^r"""
    delta_ema_tau: float = 0.20
    """EMA smoothing rate for niche displacement representatives Delta_k"""
    anchor_rho: float = 0.50
    """symmetry-breaking Haar-orthonormal anchor magnitude inside residual norm"""
    pay_step_share: float = 0.23
    """fraction of rollout env steps allocated to Self 0; remaining split evenly across niches"""
    theta_strata: int = 4
    """number of stratified angle buckets over [theta_min_deg, 90] for niche rollouts"""

    # Policy-Side LCB-GPI & Tier 2 Verified Ground-Truth Promotion
    gpi_kappa: float = 1.0
    """pessimism multiplier on twin critic gap |Q_1 - Q_2| in LCB-GPI"""
    gpi_margin: float = 0.05
    """relative return margin (fraction of scale_r / (1 - gamma)) required to open LCB-GPI gate"""
    gpi_bc_weight: float = 2.0
    """distillation weight for (mu, log_std) when LCB-GPI gate == 1"""
    intra_niche_gpi: bool = False
    """optional apples-to-apples deterministic LCB-GPI across a higher angle theta' > theta within each niche"""
    tier2_promote: bool = True
    """enable Tier 2 ground-truth head promotion when a niche beats pi_0 on consecutive evals"""
    promote_ratio: float = 1.03
    """required eval return ratio R_eval(best_niche) > promote_ratio * R_eval(pi_0)"""
    promote_streak: int = 2
    """consecutive evals a niche must exceed promote_ratio * R_eval(pi_0) before promotion"""
    niche_eval_eps: int = 3
    """deterministic eval episodes per niche at theta_min_deg during eval_freq checks"""

    # Standard TD7 hyperparameters
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 1000000
    """total timesteps of the experiment"""
    learning_starts: int = 25000
    """timesteps of uniform-random actions before training starts"""
    eval_freq: int = 10000
    """evaluate pay self (and Tier 2 niche check) every N env steps"""
    eval_eps: int = 5
    """number of deterministic evaluation episodes for Self 0"""
    sweep_freq: int = 100000
    """full multi-angle niche + GPI sweep logged to selves.jsonl every N env steps"""
    buffer_size: int = 1000000
    """replay buffer capacity"""
    lap_block_size: int = 1024
    """block size for the 2-level O(sqrt(N)) hierarchical LAP buffer"""
    graph_block_steps: int = 10
    """steps unrolled per multi-step CUDA graph replay (multiple of policy_freq)"""
    batch_size: int = 256
    """minibatch size"""
    gamma: float = 0.99
    """discount factor"""
    target_update_rate: int = 250
    """hard-update targets & obs_encoder 3-snapshot shift register every N training steps"""
    exploration_noise: float = 0.1
    """fixed Gaussian action noise std (used only when sd_noise=False)"""
    sd_noise: bool = True
    """use SAC-style state-dependent Gaussian noise with per-self autotuned alpha"""
    target_sigma: float = 0.1
    """target per-dim exploration std for each self's alpha autotuner"""
    alpha_lr: float = 1e-3
    """learning rate of per-self log_alpha"""
    target_policy_noise: float = 0.2
    """target policy smoothing noise std"""
    noise_clip: float = 0.5
    """target policy smoothing noise clip"""
    policy_freq: int = 2
    """delayed policy update frequency"""
    lap_alpha: float = 0.4
    """LAP prioritization exponent"""
    min_priority: float = 1.0
    """LAP minimum priority and Huber loss threshold"""
    zs_dim: int = 256
    """dimensionality of SALE embeddings"""
    hidden_dim: int = 256
    """hidden layer width of all networks"""
    encoder_lr: float = 3e-4
    """learning rate of the shared SALE encoder"""
    critic_lr: float = 3e-4
    """learning rate of the ensemble critic (and non-Fourier obs_encoder params)"""
    actor_lr: float = 3e-4
    """learning rate of the ensemble actor"""


# ---------------------------------------------------------------------------
# Pure basis-invariant mathematical primitives (100% CPU f64 for small linalg)
# ---------------------------------------------------------------------------
def radial_huber(diff: torch.Tensor, delta: float = 1.0, eps: float = 1e-12) -> torch.Tensor:
    """Exact O(d)-invariant radial Huber loss on the RMS L2 norm of the last dimension."""
    rms = torch.sqrt(diff.pow(2).mean(dim=-1) + eps)
    return torch.where(rms < delta, 0.5 * rms.pow(2), delta * (rms - 0.5 * delta))


def compute_activity_gate(
    raw_s: torch.Tensor,
    raw_s2: torch.Tensor,
    delta_whitener: OnlineSPDWhitener,
    *,
    e0: float = 0.5,
) -> torch.Tensor:
    """Exact O(d)-invariant dynamical activity gate `tanh(||W_delta(s'-s)||_2 / (e0 * sqrt(d)))` in `[0, 1]`.

    CUDA-graph safe float32 op: yields ~0.000 on static frozen joint-limit poses and ~0.95-1.00 on
    active locomotion / rolling, with zero raw coordinate-axis bias.
    """
    ds = raw_s2 - raw_s
    ds_w = delta_whitener.transform(ds)
    inv_scale = 1.0 / (max(float(e0), 1e-6) * math.sqrt(float(ds.shape[-1])))
    e_norm = torch.linalg.vector_norm(ds_w, dim=-1) * inv_scale
    return torch.tanh(e_norm)


@torch.no_grad()
def compute_ols_reward_projector(
    u_cur: torch.Tensor,
    rewards: torch.Tensor,
    *,
    ridge_rel: float = 1e-4,
    r2_full_thresh: float = 0.10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact instantaneous-covariance OLS reward projector in whitened space `u_cur` (CPU float64).

    Solves `beta_OLS = (Cov_B(u_cur) + ridge * I)^{-1} Cov_B(u_cur, r)` without assuming
    `Cov_B(u_cur) == I_d`. Strictly O(d)-equivariant. Returns `(P_r_perp, e_r, r2, beta_ols)` in float32.
    """
    out_dev = u_cur.device
    u64 = u_cur.detach().to(device="cpu", dtype=torch.float64)
    r64 = rewards.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
    n, d = u64.shape
    denom = max(n - 1, 1)

    u_c = u64 - u64.mean(dim=0, keepdim=True)
    r_c = r64 - r64.mean()
    cov_uu = (u_c.T @ u_c) / denom
    cov_uu = 0.5 * (cov_uu + cov_uu.T)
    cov_ur = (u_c.T @ r_c) / denom
    var_r = (r_c * r_c).sum() / denom

    eye = torch.eye(d, dtype=torch.float64)
    ridge = ridge_rel * (torch.trace(cov_uu) / max(d, 1) + 1e-6)
    beta_ols = torch.linalg.solve(cov_uu + ridge * eye, cov_ur)
    r2 = torch.clamp((beta_ols @ cov_ur) / (var_r + 1e-6), 0.0, 1.0)

    norm_b = torch.linalg.vector_norm(beta_ols)
    if norm_b > 1e-8:
        e_r = beta_ols / norm_b
    else:
        e_r = torch.zeros(d, dtype=torch.float64)
    alpha_r = torch.clamp(r2 / max(r2_full_thresh, 1e-6), 0.0, 1.0)
    p_r_perp = eye - alpha_r * torch.outer(e_r, e_r)
    p_r_perp = 0.5 * (p_r_perp + p_r_perp.T)
    return (
        p_r_perp.to(device=out_dev, dtype=torch.float32),
        e_r.to(device=out_dev, dtype=torch.float32),
        r2.to(device=out_dev, dtype=torch.float32),
        beta_ols.to(device=out_dev, dtype=torch.float32),
    )


@torch.no_grad()
def compute_sequential_projectors(
    deltas: torch.Tensor,
    p_r_perp: torch.Tensor,
    *,
    gram_ridge: float = 0.25,
) -> torch.Tensor:
    """Compute exact lower-triangular Cholesky log-det metric projectors `M_{<k}^r` on CPU float64."""
    out_dev = deltas.device
    n_niches, d = deltas.shape
    p_cpu = p_r_perp.detach().to(device="cpu", dtype=torch.float64)
    p64 = 0.5 * (p_cpu + p_cpu.T)
    d64 = deltas.detach().to(device="cpu", dtype=torch.float64) @ p64
    out = torch.empty((n_niches, d, d), dtype=torch.float64)
    for k in range(n_niches):
        if k == 0:
            out[k] = p64
        else:
            prev = d64[:k]
            gram = prev @ prev.T + gram_ridge * torch.eye(k, dtype=torch.float64)
            proj_prev = prev.T @ torch.linalg.solve(gram, prev)
            m_k = p64 - proj_prev
            out[k] = 0.5 * (m_k + m_k.T)
    return out.to(device=out_dev, dtype=torch.float32)


@torch.no_grad()
def project_anchors_to_metrics(
    anchors: torch.Tensor,
    m_proj: torch.Tensor,
    p_r_perp: torch.Tensor,
) -> torch.Tensor:
    """Project Haar-orthonormal anchors into `range(M_{<k}^r)` and M-unit-normalize each (CPU float64)."""
    out_dev = anchors.device
    n_niches, d = anchors.shape
    a64 = anchors.detach().to(device="cpu", dtype=torch.float64)
    m64 = m_proj.detach().to(device="cpu", dtype=torch.float64)
    p64 = p_r_perp.detach().to(device="cpu", dtype=torch.float64)
    out = torch.empty((n_niches, d), dtype=torch.float64)
    for k in range(n_niches):
        v = m64[k] @ a64[k]
        m_norm_sq = torch.dot(v, m64[k] @ v)
        if m_norm_sq < 1e-10:
            evals, evecs = torch.linalg.eigh(0.5 * (m64[k] + m64[k].T))
            v = evecs[:, -1]
            m_norm_sq = torch.dot(v, m64[k] @ v).clamp(min=1e-10)
        v = p64 @ v
        m_norm_sq = torch.dot(v, m64[k] @ v).clamp(min=1e-10)
        out[k] = v / torch.sqrt(m_norm_sq)
    return out.to(device=out_dev, dtype=torch.float32)


def compute_survival_gated_diversity(
    psi_u: torch.Tensor,
    h_vals: torch.Tensor,
    m_proj: torch.Tensor,
    e_proj: torch.Tensor,
    *,
    gamma: float,
    anchor_rho: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute O(d)-invariant activity-survival-gated pessimistic residual norm `D_k^{gated}`.

    Here `h_vals` is `H_act = E[sum gamma^t act_gate_t]`, so `surv_act = clamp((1-gamma)*min(H_1, H_2), 0, 1)`
    simultaneously crushes frozen static poses (`act_gate -> 0`), Hopper standing-still, and Hopper/Walker2d
    early face-plants while staying ~0.99 on active running/rolling.
    """
    one_m_g = 1.0 - gamma
    surv = (one_m_g * h_vals.amin(dim=-1)).clamp(0.0, 1.0)
    z = one_m_g * psi_u + anchor_rho * e_proj[:, None, None, :]
    z_mean = 0.5 * (z[:, :, 0, :] + z[:, :, 1, :])
    z_diff = z[:, :, 0, :] - z[:, :, 1, :]
    q_mean = torch.einsum("kbi,kij,kbj->kb", z_mean, m_proj, z_mean).clamp(min=0.0)
    q_diff = torch.einsum("kbi,kij,kbj->kb", z_diff, m_proj, z_diff).clamp(min=0.0)
    norm_mean = torch.sqrt(q_mean + 1e-6)
    norm_diff = torch.sqrt(q_diff + 1e-4)
    return surv * norm_mean - 0.5 * norm_diff, surv


class StepBudgetScheduler:
    """Balances env-step share across K decoupled selves with stratified Pareto angles for niches."""

    def __init__(
        self,
        num_selves: int,
        pay_step_share: float = 0.23,
        theta_min_deg: float = 10.0,
        strata: int = 4,
    ):
        if num_selves < 2:
            raise ValueError(f"num_selves must be >= 2, got {num_selves}")
        self.num_selves = int(num_selves)
        self.theta_min = math.radians(float(theta_min_deg))
        self.theta_max = 0.5 * math.pi
        self.strata = max(1, int(strata))
        niche_share = (1.0 - float(pay_step_share)) / (self.num_selves - 1)
        self.shares = np.array([float(pay_step_share)] + [niche_share] * (self.num_selves - 1), dtype=np.float64)
        self.steps_collected = np.zeros(self.num_selves, dtype=np.int64)
        self.stratum_cursor = np.zeros(self.num_selves, dtype=np.int64)

    def next_episode(self, rng: np.random.Generator) -> tuple[int, np.ndarray, float]:
        ratios = self.steps_collected / self.shares
        self_idx = int(np.argmin(ratios))
        if self_idx == 0:
            return 0, np.array([1.0, 0.0], dtype=np.float32), 0.0
        s = int(self.stratum_cursor[self_idx] % self.strata)
        self.stratum_cursor[self_idx] += 1
        span = (self.theta_max - self.theta_min) / self.strata
        lo = self.theta_min + s * span
        hi = lo + span
        theta = float(rng.uniform(lo, hi))
        cond = np.array([math.cos(theta), math.sin(theta)], dtype=np.float32)
        return self_idx, cond, theta

    def record_steps(self, self_idx: int, steps: int) -> None:
        self.steps_collected[int(self_idx)] += int(steps)


# ---------------------------------------------------------------------------
# Main Route 1b Agent
# ---------------------------------------------------------------------------
class RepelSelvesV5bAgent:
    """Fast 3-stream CUDA-graph activity-gated decoupled TD7 Selves agent (Route 1 v5b)."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        max_episode_steps: int,
        args: Args,
        device: torch.device,
        writer: Optional[SummaryWriter] = None,
        obs_rotation: Optional[np.ndarray] = None,
    ):
        if args.obs_mode not in OBS_MODES:
            raise ValueError(f"Unknown obs_mode {args.obs_mode!r}; expected {OBS_MODES}")
        if args.obs_mode == "sincos_pitch" and (obs_rotation is not None or args.obs_rotation_seed >= 0):
            raise ValueError("obs_rotation_seed is incompatible with legacy obs_mode='sincos_pitch'")
        if args.num_selves < 2:
            raise ValueError(f"num_selves must be >= 2, got {args.num_selves}")

        self.args = args
        self.device = torch.device(device)
        self.writer = writer
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.num_selves = int(args.num_selves)
        self.num_niches = self.num_selves - 1
        self.cond_dim = 2
        self.out_dim = 2 + self.obs_dim  # [Q_pay, H_act, psi_u[0..d-1]]
        self.theta_min = math.radians(float(args.theta_min_deg))
        self.h_max = 1.0 / (1.0 - float(args.gamma))
        self.obs_rotation = obs_rotation

        def _make_obs_enc() -> ObsEncoder:
            return ObsEncoder(
                obs_dim,
                mode=args.obs_mode,
                lin_dim=args.lin_dim,
                n_fourier=args.n_fourier,
                learnable_fourier=args.learnable_fourier,
                drift_max_modes=args.drift_max_modes,
                init_seed=args.seed + 777,
            ).to(self.device)

        # Live obs_encoder + exact 3-snapshot shift register (matching v4_repr_check.py):
        #   obs_snap1 <- obs_encoder (critic_target & online encoder)
        #   obs_snap2 <- obs_snap1   (fixed_encoder, online actor, HostEnsemblePolicy, checkpoints)
        #   obs_snap3 <- obs_snap2   (fixed_encoder_target & actor_target)
        self.obs_encoder = _make_obs_enc()
        self.obs_snap1 = _make_obs_enc()
        self.obs_snap2 = _make_obs_enc()
        self.obs_snap3 = _make_obs_enc()
        self.state_dim = self.obs_encoder.out_dim

        # Drift detector (for drift_fourier), obs ZCA whitener, phi PopArt whitener, and delta activity whitener.
        self.drift_detector: Optional[OnlineDriftDetector] = (
            OnlineDriftDetector(
                obs_dim,
                lag_short=args.drift_lag_short,
                lag_long=args.drift_lag_long,
                t_skip=args.drift_t_skip,
                max_modes=args.drift_max_modes,
                ema_tau=args.drift_ema_tau,
                lam_lo=args.drift_lam_lo,
                lam_hi=args.drift_lam_hi,
            )
            if self.obs_encoder.uses_drift
            else None
        )
        self.obs_whitener: Optional[OnlineSPDWhitener] = (
            OnlineSPDWhitener(
                obs_dim,
                device=self.device,
                delta_max=args.obs_zca_delta_max,
                tau_log=args.obs_zca_tau_log,
                reg=1e-4,
                center=True,
                mu_tau=args.mu_tau,
            )
            if self.obs_encoder.uses_zca
            else None
        )
        self.phi_whitener = OnlineSPDWhitener(
            obs_dim,
            device=self.device,
            delta_max=args.phi_delta_max,
            tau_log=args.phi_tau_log,
            reg=1e-4,
            center=True,
            mu_tau=args.mu_tau,
        )
        self.delta_whitener = OnlineSPDWhitener(
            obs_dim,
            device=self.device,
            delta_max=args.delta_zca_delta_max,
            tau_log=args.delta_zca_tau_log,
            reg=1e-4,
            center=False,
        )

        iso = bool(args.isotropic_init)
        self.encoder = Encoder(self.state_dim, action_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso).to(
            self.device
        )
        self.fixed_encoder = Encoder(self.state_dim, action_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso).to(
            self.device
        )
        self.fixed_encoder_target = Encoder(
            self.state_dim, action_dim, args.zs_dim, args.hidden_dim, isotropic_init=iso
        ).to(self.device)

        self.actor = EnsembleActor(
            self.num_selves,
            self.state_dim,
            action_dim,
            want_dim=self.cond_dim,
            zs_dim=args.zs_dim,
            hdim=args.hidden_dim,
            state_dependent=args.sd_noise,
            isotropic_init=iso,
        ).to(self.device)
        self.actor_target = EnsembleActor(
            self.num_selves,
            self.state_dim,
            action_dim,
            want_dim=self.cond_dim,
            zs_dim=args.zs_dim,
            hdim=args.hidden_dim,
            state_dependent=args.sd_noise,
            isotropic_init=iso,
        ).to(self.device)

        self.critic = EnsembleCritic(
            self.num_selves,
            self.state_dim,
            action_dim,
            out_dim=self.out_dim,
            want_dim=self.cond_dim,
            zs_dim=args.zs_dim,
            hdim=args.hidden_dim,
            num_critics=2,
            isotropic_init=iso,
        ).to(self.device)
        self.critic_target = EnsembleCritic(
            self.num_selves,
            self.state_dim,
            action_dim,
            out_dim=self.out_dim,
            want_dim=self.cond_dim,
            zs_dim=args.zs_dim,
            hdim=args.hidden_dim,
            num_critics=2,
            isotropic_init=iso,
        ).to(self.device)

        for target, source in (
            (self.actor_target, self.actor),
            (self.critic_target, self.critic),
            (self.fixed_encoder, self.encoder),
            (self.fixed_encoder_target, self.encoder),
            (self.obs_snap1, self.obs_encoder),
            (self.obs_snap2, self.obs_encoder),
            (self.obs_snap3, self.obs_encoder),
        ):
            target.load_state_dict(source.state_dict())
            target.requires_grad_(False)

        self.fixed_encoder.refresh_fast_cache_()
        self.fixed_encoder_target.refresh_fast_cache_()

        # 3 independent fused Adam optimizers (Fourier projection gets low LR + grad clip).
        self.enc_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr, fused=True)
        crit_groups = [{"params": list(self.critic.parameters()), "lr": args.critic_lr}]
        obs_non_f = self.obs_encoder.non_fourier_parameters()
        obs_f = self.obs_encoder.fourier_parameters()
        if obs_non_f:
            crit_groups.append({"params": obs_non_f, "lr": args.critic_lr})
        if obs_f:
            crit_groups.append({"params": obs_f, "lr": args.fourier_lr})
        self._obs_grad_params = obs_non_f + obs_f
        self.crit_optimizer = torch.optim.Adam(crit_groups, fused=True)

        aa_groups = [{"params": list(self.actor.parameters()), "lr": args.actor_lr}]
        self._actor_grad_params = list(self.actor.parameters())
        if args.sd_noise:
            self.target_entropy = action_dim * float(np.log(args.target_sigma))
            self.log_alpha = torch.full(
                (self.num_selves,), math.log(0.1), dtype=torch.float32, device=self.device, requires_grad=True
            )
            aa_groups.append({"params": [self.log_alpha], "lr": args.alpha_lr})
            self._actor_grad_params.append(self.log_alpha)
        else:
            self.log_alpha = None
        self.aa_optimizer = torch.optim.Adam(aa_groups, fused=True)

        # Hard-update copy pairs (exact TD7 + 3-snapshot shift-register order: oldest first!).
        self._hard_updates = [
            (list(self.actor_target.parameters()), list(self.actor.parameters())),
            (list(self.critic_target.parameters()), list(self.critic.parameters())),
            (list(self.fixed_encoder_target.parameters()), list(self.fixed_encoder.parameters())),
            (list(self.fixed_encoder.parameters()), list(self.encoder.parameters())),
        ]
        target_modules = [
            self.actor_target,
            self.critic_target,
            self.fixed_encoder,
            self.fixed_encoder_target,
        ]
        if self.obs_encoder.has_state:
            self._hard_updates.extend(
                [
                    (self.obs_snap3.state_tensors_for_sync(), self.obs_snap2.state_tensors_for_sync()),
                    (self.obs_snap2.state_tensors_for_sync(), self.obs_snap1.state_tensors_for_sync()),
                    (self.obs_snap1.state_tensors_for_sync(), self.obs_encoder.state_tensors_for_sync()),
                ]
            )
            target_modules.extend([self.obs_snap1, self.obs_snap2, self.obs_snap3])

        # Replay buffer + initial-state ring buffer for Delta_k evaluation.
        row_dim = 2 * self.obs_dim + self.action_dim + 2
        self.buffer = HierarchicalLAPBuffer(
            args.buffer_size,
            row_dim,
            max_episode_steps,
            device=self.device,
            block_size=args.lap_block_size,
            min_priority=args.min_priority,
            lap_alpha=args.lap_alpha,
        )
        self.init_capacity = 512
        self.init_states = torch.zeros(self.init_capacity, self.obs_dim, dtype=torch.float32, device=self.device)
        self.init_ptr = 0
        self.init_size = 0

        # Target bounds: shared scalar for Q_pay + exact O(d)-invariant per-niche RadialTargetBounds for psi_u!
        self.pay_bounds = PerComponentTargetBounds((), device=self.device)
        self.psi_bounds = RadialTargetBounds(num_selves=self.num_niches, device=self.device, init_bound=10.0)

        # Persistent geometry & orthogonalization buffers (read inside CUDA graphs, mutated in-place outside).
        f32 = dict(dtype=torch.float32, device=self.device)
        self.scale_r = torch.ones((), **f32)
        self.r2_reward = torch.zeros((), **f32)
        self.e_r = torch.zeros(self.obs_dim, **f32)
        self.P_r_perp = torch.eye(self.obs_dim, **f32)
        self.M_proj = torch.eye(self.obs_dim, **f32).unsqueeze(0).repeat(self.num_niches, 1, 1)
        self.Delta_ema = torch.zeros(self.num_niches, self.obs_dim, **f32)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(args.seed) + 1337)
        self.e_anchors = _haar_orthogonal_rows(self.num_niches, self.obs_dim, generator=gen).to(self.device)
        self.e_proj = self.e_anchors.clone()

        # Self 0's empirical discounted occupancy mean (kept on CPU float64 to avoid CUDA FP64/cuBLAS-64 RSS).
        self.mu_0_ema = torch.zeros(self.obs_dim, dtype=torch.float64, device="cpu")
        self.mu_0_episodes = 0

        # Fixed GPI probe conditions: slot 0 = [1, 0], slots 1..K-1 = [cos(theta_min), sin(theta_min)].
        cond_probe = torch.zeros(self.num_selves, self.cond_dim, **f32)
        cond_probe[0, 0] = 1.0
        cond_probe[1:, 0] = math.cos(self.theta_min)
        cond_probe[1:, 1] = math.sin(self.theta_min)
        self.cond_probe = cond_probe
        self.cond_probe_np = cond_probe.cpu().numpy()

        # Diagnostic metrics (written in-place inside CUDA graphs).
        self.metric_names = [
            "encoder_loss",
            "critic_loss",
            "pay_critic_loss",
            "psi_critic_loss",
            "q_pay_0",
            "actor_loss_0",
            "actor_loss_niches",
            "sigma_0_mean",
            "sigma_0_max",
            "sigma_niche_mean",
            "gpi_gate_0",
            "intra_gate_niche",
            "surv_niche_mean",
            "div_niche_mean",
            "act_gate_mean",
        ]
        self.metrics = torch.zeros(len(self.metric_names), **f32)

        # Tier 2 head promotion tracking.
        self.promote_streaks = np.zeros(self.num_selves, dtype=np.int64)
        self.total_promotions = 0
        self.steps_since_stat_update = 0

        maybe_compile = (
            (lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}))
            if args.compile
            else (lambda fn: fn)
        )
        self._enc_loss = maybe_compile(self._enc_loss_fn)
        self._fixed_s_fn = maybe_compile(self._fixed_s_raw_fn)
        self._crit_target = maybe_compile(self._crit_target_fn)
        self._crit_online = maybe_compile(self._crit_online_fn)
        self._aa_loss = maybe_compile(self._aa_loss_fn)

        # 3 CUDA streams (matching v4_repr_check.py for RTX 5090 overlap).
        self._s_enc = torch.cuda.Stream(device=self.device)
        self._s_fxs = torch.cuda.Stream(device=self.device)
        self._ev_fork = torch.cuda.Event()
        self._ev_fxs_done = torch.cuda.Event()
        self._ev_crit_done = torch.cuda.Event()
        self._ev_post_done = torch.cuda.Event()
        self._ev_enc_done = torch.cuda.Event()

        state_tensors = [
            *self.buffer.state_tensors(),
            *self.pay_bounds.state_tensors(),
            *self.psi_bounds.state_tensors(),
            self.metrics,
        ]
        self.runner = MultiStepGraphRunner(
            self._make_step(update_actor=False),
            self._make_step(update_actor=True),
            self._hard_update_device,
            optimizers=[self.enc_optimizer, self.crit_optimizer, self.aa_optimizer],
            state_tensors=state_tensors,
            target_modules=target_modules,
            policy_freq=args.policy_freq,
            target_update_rate=args.target_update_rate,
            block_steps=args.graph_block_steps,
        )

        # Host CPU mirrors (paired with obs_snap2 + fixed_encoder + actor/critic).
        self.host_policy = HostEnsemblePolicy(self.fixed_encoder, self.actor, obs_encoder=self.obs_snap2)
        self.host_gpi = HostGPIPolicy(
            self.fixed_encoder, self.actor, self.critic, obs_encoder=self.obs_snap2, critic_reduce="min"
        )
        self.refresh_host()

    @property
    def training_steps(self) -> int:
        return self.runner.training_steps

    def refresh_host(self) -> None:
        self.host_policy.refresh()
        self.host_gpi.refresh()

    # ---- replay & statistics ------------------------------------------------------------------
    def record_init_state(self, obs: np.ndarray) -> None:
        t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        self.init_states[self.init_ptr].copy_(t)
        self.init_ptr = (self.init_ptr + 1) % self.init_capacity
        self.init_size = min(self.init_size + 1, self.init_capacity)

    def stage(self, obs: np.ndarray, action: np.ndarray, next_obs: np.ndarray, reward: float, done: float) -> None:
        self.buffer.stage(obs, action, next_obs, reward, done)

    @torch.no_grad()
    def flush(self, *, episode_self_idx: int = -1) -> int:
        uploaded = self.buffer.flush()
        n = int(uploaded.shape[0])
        if n == 0:
            return 0
        s, a = self.obs_dim, self.action_dim
        obs_ep = uploaded[:, :s]
        next_obs_ep = uploaded[:, s + a : 2 * s + a]

        # Update Self 0's empirical discounted occupancy mean mu_0 on CPU float64.
        if episode_self_idx == 0:
            next_obs_cpu = next_obs_ep.detach().to(device="cpu", dtype=torch.float64)
            weights = torch.pow(
                torch.full((n,), float(self.args.gamma), dtype=torch.float64),
                torch.arange(n, dtype=torch.float64),
            )
            ep_mean = (next_obs_cpu * weights.unsqueeze(1)).sum(dim=0) / weights.sum().clamp(min=1e-8)
            if self.mu_0_episodes == 0:
                self.mu_0_ema.copy_(ep_mean)
            else:
                tau = 0.10 if self.training_steps < 100000 else float(self.args.mu_tau)
                self.mu_0_ema.lerp_(ep_mean, tau)
            self.mu_0_episodes += 1

        # Update ballistic drift detector (drift_fourier mode) on CPU float64.
        if self.drift_detector is not None:
            self.drift_detector.update_episode(obs_ep)
            self.obs_encoder.sync_drift_from_(self.drift_detector)

        # Initialize whiteners once learning_starts transitions are collected.
        if not self.phi_whitener.initialized and self.buffer.size >= self.args.learning_starts:
            self._initialize_whiteners_and_geometry()
        else:
            if self.obs_whitener is not None and self.obs_whitener.initialized:
                obs_for_zca = self.drift_detector.strip_drift(obs_ep) if self.drift_detector is not None else obs_ep
                self.obs_whitener.update_from_samples(obs_for_zca, update_mu=False)
                self.obs_encoder.sync_zca_from_(self.obs_whitener)
            if self.phi_whitener.initialized:
                # Keep live actor pay scale_r continuously synchronized with replay rewards (never frozen!).
                _, _, rewards_sample = self._sample_stat_batch()
                self._update_scale_r_(rewards_sample)

        self.steps_since_stat_update += n
        return n

    @torch.no_grad()
    def _sample_stat_batch(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s, a = self.obs_dim, self.action_dim
        n_avail = self.buffer.size
        n_take = min(n_avail, self.args.stat_sample_size)
        if n_take == n_avail:
            rows = self.buffer.storage[:n_avail]
        else:
            idx = torch.randint(0, n_avail, (n_take,), device=self.device)
            rows = self.buffer.storage.index_select(0, idx)
        obs = rows[:, :s]
        next_obs = rows[:, s + a : 2 * s + a]
        rewards = rows[:, -2]
        return obs, next_obs, rewards

    @torch.no_grad()
    def _update_scale_r_(self, rewards: torch.Tensor) -> None:
        r64 = rewards.detach().to(device="cpu", dtype=torch.float64)
        std_r = r64.std(unbiased=True) if r64.numel() > 1 else torch.ones((), dtype=torch.float64)
        rms_r = torch.sqrt(r64.pow(2).mean().clamp(min=0.0))
        scale = torch.maximum(std_r, 0.30 * rms_r).clamp(min=1e-3)
        self.scale_r.fill_(float(scale.item()))

    @torch.no_grad()
    def _initialize_whiteners_and_geometry(self) -> None:
        s = self.obs_dim
        obs_b, next_obs, rewards = self._sample_stat_batch()
        self.phi_whitener.init_from_samples(next_obs)
        self.delta_whitener.init_from_samples(next_obs - obs_b)
        if self.mu_0_episodes == 0:
            self.mu_0_ema.copy_(next_obs.detach().to(device="cpu", dtype=torch.float64).mean(dim=0))
        if self.obs_whitener is not None:
            obs_all = self.buffer.storage[: self.buffer.size, :s]
            if self.drift_detector is not None:
                obs_all = self.drift_detector.strip_drift(obs_all)
            self.obs_whitener.init_from_samples(obs_all)
            for mod in (self.obs_encoder, self.obs_snap1, self.obs_snap2, self.obs_snap3):
                mod.sync_zca_from_(self.obs_whitener)
                if self.drift_detector is not None:
                    mod.sync_drift_from_(self.drift_detector)
        self._update_scale_r_(rewards)
        u_cur = self.phi_whitener.transform(next_obs)
        p_r, e_r, r2, _ = compute_ols_reward_projector(
            u_cur, rewards, ridge_rel=self.args.ols_ridge_rel, r2_full_thresh=self.args.r2_full_thresh
        )
        self.P_r_perp.copy_(p_r)
        self.e_r.copy_(e_r)
        self.r2_reward.copy_(r2)
        self.M_proj.copy_(compute_sequential_projectors(self.Delta_ema, self.P_r_perp, gram_ridge=self.args.gram_ridge))
        self.e_proj.copy_(project_anchors_to_metrics(self.e_anchors, self.M_proj, self.P_r_perp))
        self.steps_since_stat_update = 0
        self.refresh_host()

    @torch.no_grad()
    def _transform_critic_q3_adam_exp_avg_(self, m_mat: torch.Tensor, d_shift: torch.Tensor) -> None:
        """Transform Adam's first moment `exp_avg` for critic.q3 alongside Matrix PopArt (in-place)."""
        vec_slice = slice(2, 2 + self.obs_dim)
        h_idx = 1
        st_w = self.crit_optimizer.state.get(self.critic.q3.weight)
        if st_w is not None and "exp_avg" in st_w:
            ea = st_w["exp_avg"]
            w_h = ea[:, :, h_idx].clone()
            ea_new = torch.matmul(ea[:, :, vec_slice], m_mat.T) + w_h.unsqueeze(2) * d_shift.view(1, 1, -1)
            ea[:, :, vec_slice].copy_(ea_new)
        st_b = self.crit_optimizer.state.get(self.critic.q3.bias)
        if st_b is not None and "exp_avg" in st_b:
            ea = st_b["exp_avg"]
            b_h = ea[:, 0, h_idx].clone()
            ea_new = torch.matmul(ea[:, 0, vec_slice], m_mat.T) + b_h.unsqueeze(1) * d_shift.view(1, -1)
            ea[:, 0, vec_slice].copy_(ea_new)

    @torch.no_grad()
    def update_geometry_and_popart(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Atomically update SPD whitener + exact Matrix PopArt (with H_act) + OLS e_r + M_{<k}^r."""
        if self.buffer.size < 4:
            return (
                torch.eye(self.obs_dim, dtype=torch.float32, device=self.device),
                torch.zeros(self.obs_dim, dtype=torch.float32, device=self.device),
            )
        obs_b, next_obs, rewards = self._sample_stat_batch()
        x64 = next_obs.detach().to(device="cpu", dtype=torch.float64)
        xc = x64 - x64.mean(dim=0, keepdim=True)
        sigma_obs = (xc.T @ xc) / max(x64.shape[0] - 1, 1)
        mu_target = self.mu_0_ema if self.mu_0_episodes > 0 else x64.mean(dim=0)

        # 1. SPD trust-region log-Euclidean geodesic updates (CPU float64 inside OnlineSPDWhitener).
        m_mat, d_shift = self.phi_whitener.update(sigma_obs, mu_obs=mu_target)
        if self.delta_whitener.initialized:
            self.delta_whitener.update_from_samples(next_obs - obs_b, update_mu=False)

        # 2. Exact atomic Matrix PopArt on BOTH online critic.q3 and critic_target.q3 using H_act (h_idx=1)!
        vec_slice = slice(2, 2 + self.obs_dim)
        apply_matrix_popart_(self.critic.q3, m_mat, d_shift, vec_slice=vec_slice, h_idx=1)
        apply_matrix_popart_(self.critic_target.q3, m_mat, d_shift, vec_slice=vec_slice, h_idx=1)
        self._transform_critic_q3_adam_exp_avg_(m_mat, d_shift)

        # Keep RadialTargetBounds consistent with the post-PopArt vector scale (CPU float64 -> zero cuSOLVER).
        m_norm = float(torch.linalg.matrix_norm(m_mat.detach().to(device="cpu", dtype=torch.float64), ord=2).item())
        d_norm = float(torch.linalg.vector_norm(d_shift.detach().to(device="cpu", dtype=torch.float64)).item()) * self.h_max
        self.psi_bounds.running_max_norm.mul_(m_norm).add_(d_norm)
        self.psi_bounds.max_norm.mul_(m_norm).add_(d_norm)

        # Carry Delta_ema into the new whitened coordinate system.
        self.Delta_ema.copy_(self.Delta_ema @ m_mat.T)

        # 3. Exact instantaneous-covariance OLS reward orthogonalization.
        self._update_scale_r_(rewards)
        u_cur = self.phi_whitener.transform(next_obs)
        p_r, e_r, r2, _ = compute_ols_reward_projector(
            u_cur, rewards, ridge_rel=self.args.ols_ridge_rel, r2_full_thresh=self.args.r2_full_thresh
        )
        self.P_r_perp.copy_(p_r)
        self.e_r.copy_(e_r)
        self.r2_reward.copy_(r2)

        # 4. Sequential Cholesky Delta_k estimation on stored initial reset states s_0 over {30, 60, 90} deg.
        if self.init_size > 0:
            n_eval = min(self.init_size, 128)
            idx0 = torch.randint(0, self.init_size, (n_eval,), device=self.device)
            s0_raw = self.init_states.index_select(0, idx0)
        else:
            n_eval = min(next_obs.shape[0], 128)
            s0_raw = next_obs[:n_eval]

        enc_s0_snap2 = self.obs_snap2(s0_raw)
        enc_s0_live = self.obs_encoder(s0_raw) if self.obs_encoder.has_state else enc_s0_snap2
        zs0 = self.fixed_encoder.zs_fast(enc_s0_snap2)
        zs0_k_flat = zs0.unsqueeze(0).expand(self.num_selves, n_eval, -1).reshape(self.num_selves * n_eval, -1)

        probe_degs = (30.0, 60.0, 90.0)
        m_grid = torch.empty((len(probe_degs), self.num_niches, self.obs_dim), dtype=torch.float32, device=self.device)
        one_m_g = 1.0 - float(self.args.gamma)
        for gi, deg in enumerate(probe_degs):
            rad = math.radians(deg)
            c_vec = torch.zeros(self.num_selves, self.cond_dim, dtype=torch.float32, device=self.device)
            c_vec[0, 0] = 1.0
            c_vec[1:, 0] = math.cos(rad)
            c_vec[1:, 1] = math.sin(rad)
            c_exp = expand_self_wants(c_vec, n_eval)
            mu0, _ = self.actor(enc_s0_snap2, zs0, c_exp)
            zsa0 = self.fixed_encoder.zsa(zs0_k_flat, mu0.reshape(self.num_selves * n_eval, -1)).view(
                self.num_selves, n_eval, -1
            )
            psi0 = self.critic(enc_s0_live, mu0, zsa0, zs0, c_exp)  # (K, n_eval, 2, 2 + d)
            mean_u = one_m_g * psi0[1:, :, :, 2:].mean(dim=(1, 2))  # (K-1, d)
            m_grid[gi] = mean_u @ self.P_r_perp.T

        # Sequentially pick smooth active-survival-safe representative Delta_k and update M_{<k}^r on CPU float64.
        p64 = self.P_r_perp.detach().to(device="cpu", dtype=torch.float64)
        p64 = 0.5 * (p64 + p64.T)
        m_grid_64 = m_grid.detach().to(device="cpu", dtype=torch.float64)
        new_deltas = self.Delta_ema.detach().to(device="cpu", dtype=torch.float64)
        m_list = torch.empty((self.num_niches, self.obs_dim, self.obs_dim), dtype=torch.float64)
        for k in range(self.num_niches):
            if k == 0:
                m_k64 = p64
            else:
                prev = new_deltas[:k] @ p64
                gram = prev @ prev.T + self.args.gram_ridge * torch.eye(k, dtype=torch.float64)
                m_k64 = p64 - prev.T @ torch.linalg.solve(gram, prev)
                m_k64 = 0.5 * (m_k64 + m_k64.T)
            m_list[k] = m_k64
            cand = m_grid_64[:, k, :]  # (3, d)
            quad = torch.einsum("gi,ij,gj->g", cand, m_k64, cand).clamp(min=0.0)
            res_norms = torch.sqrt(quad + 1e-8)
            weights_g = F.softmax(res_norms / 0.5, dim=0)
            delta_inst = (weights_g.unsqueeze(1) * cand).sum(dim=0)
            new_deltas[k] = (1.0 - self.args.delta_ema_tau) * (new_deltas[k] @ p64) + (
                self.args.delta_ema_tau * delta_inst
            )

        self.Delta_ema.copy_((new_deltas @ p64).to(device=self.device, dtype=torch.float32))
        self.M_proj.copy_(m_list.to(device=self.device, dtype=torch.float32))
        self.e_proj.copy_(project_anchors_to_metrics(self.e_anchors, self.M_proj, self.P_r_perp))
        self.steps_since_stat_update = 0
        return m_mat, d_shift

    @torch.no_grad()
    def niche_geometry_diagnostics(self) -> dict[str, object]:
        """Compute residual norms ||Delta_k||_M, total ||Delta_k||_2, and effective rank of Gram matrix (CPU f64)."""
        d64 = self.Delta_ema.detach().to(device="cpu", dtype=torch.float64)
        m64 = self.M_proj.detach().to(device="cpu", dtype=torch.float64)
        if not (torch.isfinite(d64).all() and torch.isfinite(m64).all()):
            zeros = np.zeros(self.num_niches, dtype=np.float32)
            return {
                "res_norms": zeros,
                "tot_norms": zeros,
                "eff_rank": 0.0,
                "r2_reward": float(self.r2_reward.item()),
                "scale_r": float(self.scale_r.item()),
            }
        res_sq = torch.einsum("ki,kij,kj->k", d64, m64, d64).clamp(min=0.0)
        res_norms = torch.sqrt(res_sq)
        tot_norms = torch.linalg.vector_norm(d64, dim=-1)
        gram = d64 @ d64.T
        evals = torch.linalg.eigvalsh(0.5 * (gram + gram.T)).clamp(min=0.0)
        s = evals.sum()
        if s > 1e-12:
            p = (evals / s).clamp(min=1e-12)
            eff_rank = float(torch.exp(-(p * torch.log(p)).sum()).item())
        else:
            eff_rank = 0.0
        return {
            "res_norms": res_norms.to(torch.float32).numpy(),
            "tot_norms": tot_norms.to(torch.float32).numpy(),
            "eff_rank": eff_rank,
            "r2_reward": float(self.r2_reward.item()),
            "scale_r": float(self.scale_r.item()),
        }

    # ---- Tier 2 verified ground-truth head promotion ------------------------------------------
    @torch.no_grad()
    def promote_niche_to_self0(self, src_idx: int) -> None:
        """Promote niche `src_idx` (evaluated at theta_min) into slot 0 with exact bias folding."""
        k = int(src_idx)
        if not (1 <= k < self.num_selves):
            raise ValueError(f"src_idx must be in [1, {self.num_selves - 1}], got {k}")

        delta_cond = (self.cond_probe[k] - self.cond_probe[0]).to(self.device)
        s_dim, a_dim = self.state_dim, self.action_dim
        h_dim, z_dim = self.args.hidden_dim, self.args.zs_dim

        def _copy_actor(act: EnsembleActor) -> None:
            for layer in (act.l0, act.l1, act.l2, act.l3):
                layer.weight[0].copy_(layer.weight[k])
                layer.bias[0].copy_(layer.bias[k])
            act.l0.bias[0, 0].add_(delta_cond @ act.l0.weight[k, s_dim:, :])
            act.l1.bias[0, 0].add_(delta_cond @ act.l1.weight[k, h_dim + z_dim :, :])

        def _copy_critic(crit: EnsembleCritic) -> None:
            src_c0, src_c1 = 2 * k, 2 * k + 1
            for layer in (crit.q0, crit.q1, crit.q2, crit.q3):
                layer.weight[0:2].copy_(layer.weight[src_c0 : src_c1 + 1])
                layer.bias[0:2].copy_(layer.bias[src_c0 : src_c1 + 1])
            for dst_c, src_c in ((0, src_c0), (1, src_c1)):
                crit.q0.bias[dst_c, 0].add_(delta_cond @ crit.q0.weight[src_c, s_dim + a_dim :, :])
                crit.q1.bias[dst_c, 0].add_(delta_cond @ crit.q1.weight[src_c, h_dim + 2 * z_dim :, :])

        _copy_actor(self.actor)
        _copy_actor(self.actor_target)
        _copy_critic(self.critic)
        _copy_critic(self.critic_target)

        if self.log_alpha is not None:
            self.log_alpha[0].copy_(self.log_alpha[k].clamp(LOG_ALPHA_MIN, LOG_ALPHA_MAX))

        for layer in (self.actor.l0, self.actor.l1, self.actor.l2, self.actor.l3):
            for p in (layer.weight, layer.bias):
                st = self.aa_optimizer.state.get(p)
                if st is not None:
                    if "exp_avg" in st:
                        st["exp_avg"][0].zero_()
                    if "exp_avg_sq" in st:
                        st["exp_avg_sq"][0].copy_(st["exp_avg_sq"][k])
        if self.log_alpha is not None:
            st_a = self.aa_optimizer.state.get(self.log_alpha)
            if st_a is not None:
                if "exp_avg" in st_a:
                    st_a["exp_avg"][0].zero_()
                if "exp_avg_sq" in st_a:
                    st_a["exp_avg_sq"][0].copy_(st_a["exp_avg_sq"][k])
        src_c0, src_c1 = 2 * k, 2 * k + 1
        for layer in (self.critic.q0, self.critic.q1, self.critic.q2, self.critic.q3):
            for p in (layer.weight, layer.bias):
                st = self.crit_optimizer.state.get(p)
                if st is not None:
                    if "exp_avg" in st:
                        st["exp_avg"][0:2].zero_()
                    if "exp_avg_sq" in st:
                        st["exp_avg_sq"][0:2].copy_(st["exp_avg_sq"][src_c0 : src_c1 + 1])

        self.promote_streaks[:] = 0
        self.total_promotions += 1
        self.refresh_host()

    def check_tier2_promotion(self, pay_return: float, niche_returns: np.ndarray) -> int:
        if not self.args.tier2_promote:
            return -1
        threshold = self.args.promote_ratio * float(pay_return)
        best_k = -1
        best_val = -float("inf")
        for idx in range(self.num_niches):
            k = idx + 1
            val = float(niche_returns[idx])
            if val > threshold and val > 0.0 and val > pay_return:
                self.promote_streaks[k] += 1
                if self.promote_streaks[k] >= self.args.promote_streak and val > best_val:
                    best_val = val
                    best_k = k
            else:
                self.promote_streaks[k] = 0
        if best_k >= 1:
            self.promote_niche_to_self0(best_k)
        return best_k

    # ---- compiled step components -------------------------------------------------------------
    def _draw_conds(self, batch_size: int) -> torch.Tensor:
        k = self.num_selves
        theta = self.theta_min + torch.rand(self.num_niches, batch_size, device=self.device) * (
            0.5 * math.pi - self.theta_min
        )
        cond = torch.zeros(k, batch_size, self.cond_dim, dtype=torch.float32, device=self.device)
        cond[0, :, 0] = 1.0
        cond[1:, :, 0] = theta.cos()
        cond[1:, :, 1] = theta.sin()
        return cond

    def _enc_loss_fn(self, raw_s: torch.Tensor, raw_s2: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            enc_s = self.obs_snap1(raw_s)
            enc_s2 = self.obs_snap1(raw_s2)
        zs_s, next_zs = self.encoder.zs_pair(enc_s, enc_s2)
        return F.mse_loss(self.encoder.zsa(zs_s, action), next_zs)

    def _fixed_s_raw_fn(self, fzs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.fixed_encoder.zsa(fzs, action)

    def _crit_target_fn(
        self,
        raw_s: torch.Tensor,
        raw_s2: torch.Tensor,
        enc_s2_snap1: torch.Tensor,
        enc_s2_snap3: torch.Tensor,
        zs2: torch.Tensor,
        reward: torch.Tensor,
        not_done: torch.Tensor,
        noise: torch.Tensor,
    ):
        args = self.args
        k, b, d = self.num_selves, raw_s2.shape[0], self.obs_dim
        with torch.no_grad():
            cond = self._draw_conds(b)
            n_clip = (noise * args.target_policy_noise).clamp(-args.noise_clip, args.noise_clip)
            next_mu, _ = self.actor_target(enc_s2_snap3, zs2, cond)  # (K, B, A)
            next_action = (next_mu + n_clip).clamp(-1.0, 1.0)
            zs2_k = zs2.unsqueeze(0).expand(k, b, -1)
            zsa2 = self.fixed_encoder_target.zsa(
                zs2_k.reshape(k * b, -1), next_action.reshape(k * b, -1)
            ).view(k, b, -1)
            psi2 = self.critic_target(enc_s2_snap1, next_action, zsa2, zs2_k, cond)  # (K, B, 2, 2 + d)

            # 1. Pure on-policy Q_pay target (NO become!), raw unscaled reward, shared TD7 scalar bounds.
            r_row = reward.squeeze(-1).unsqueeze(0)  # (1, B)
            nd_row = not_done.squeeze(-1).unsqueeze(0)  # (1, B)
            q2_pay = self.pay_bounds.clamp(psi2[..., 0].amin(dim=-1))  # (K, B)
            pay_target = r_row + nd_row * args.gamma * q2_pay  # (K, B)

            # 2. O(d)-invariant dynamical activity gate `act_gate_t` in [0, 1].
            act_gate = compute_activity_gate(raw_s, raw_s2, self.delta_whitener, e0=args.activity_e0)  # (B,)

            # 3. Discounted ACTIVE survival horizon H_act target for niches 1..K-1 (exact PopArt partner!).
            h2 = psi2[1:, :, :, 1].mean(dim=-1).clamp(0.0, self.h_max)
            h_target = (act_gate.unsqueeze(0) + nd_row * args.gamma * h2).clamp(0.0, self.h_max)  # (K-1, B)

            # 4. Activity-gated unclipped u_phi + O(d)-invariant twin norm min + RadialTargetBounds!
            u_act = act_gate.unsqueeze(-1) * self.phi_whitener.transform(raw_s2)  # (B, d)
            psi2_u_n = psi2[1:, :, :, 2:]  # (K-1, B, 2, d)
            z2 = (1.0 - args.gamma) * psi2_u_n + args.anchor_rho * self.e_proj[:, None, None, :]
            q2_norm = torch.einsum("kbci,kij,kbcj->kbc", z2, self.M_proj, z2)
            c_star = q2_norm.argmin(dim=-1)  # (K-1, B)
            psi2_u_sel = psi2_u_n.gather(2, c_star[:, :, None, None].expand(-1, -1, 1, d)).squeeze(2)
            psi2_u_c = self.psi_bounds.clamp(psi2_u_sel)
            psi_u_target = u_act.unsqueeze(0) + nd_row.unsqueeze(-1) * args.gamma * psi2_u_c  # (K-1, B, d)

            return cond, pay_target, h_target, psi_u_target, act_gate.mean()

    def _crit_online_fn(
        self,
        raw_s: torch.Tensor,
        action: torch.Tensor,
        fixed_zsa: torch.Tensor,
        fixed_zs: torch.Tensor,
        cond: torch.Tensor,
        pay_target: torch.Tensor,
        h_target: torch.Tensor,
        psi_u_target: torch.Tensor,
    ):
        args = self.args
        enc_s_live = self.obs_encoder(raw_s)
        psi = self.critic(enc_s_live, action, fixed_zsa, fixed_zs, cond)  # (K, B, 2, 2 + d)

        # Q_pay loss for ALL K selves (Self 0 gets 100% pure Q_pay loss with zero H_act/psi_u interference!).
        td_pay = (psi[..., 0] - pay_target.unsqueeze(-1)).abs()  # (K, B, 2)
        pay_loss_per_k = torch.where(
            td_pay < args.min_priority, 0.5 * td_pay.pow(2), args.min_priority * td_pay
        ).sum(dim=2).mean(dim=1)  # (K,)
        pay_loss_total = pay_loss_per_k.sum()

        # H_act loss for niches 1..K-1.
        td_h = (psi[1:, :, :, 1] - h_target.unsqueeze(-1)).abs()
        h_loss_total = (
            0.5
            * torch.where(td_h < args.min_priority, 0.5 * td_h.pow(2), args.min_priority * td_h)
            .sum(dim=2)
            .mean(dim=1)
            .sum()
        )

        # Exact O(d)-invariant radial Huber loss on psi_u for niches 1..K-1.
        diff_u = psi[1:, :, :, 2:] - psi_u_target.unsqueeze(2)
        psi_huber = radial_huber(diff_u, delta=1.0)
        scale_r_d = self.scale_r.detach()
        psi_loss_total = (2.0 * scale_r_d) * psi_huber.sum(dim=2).mean(dim=1).sum()

        critic_loss = pay_loss_total + h_loss_total + psi_loss_total

        td_pay_0 = td_pay[0].detach().amax(dim=-1)
        td_pay_n = td_pay[1:].detach().amax(dim=-1)
        td_psi_n = torch.sqrt(diff_u.detach().pow(2).mean(dim=-1) + 1e-12).amax(dim=-1)
        td_blend = 0.5 * td_pay_0 + 0.5 * (td_pay_n + scale_r_d * td_psi_n).mean(dim=0)
        prio = td_blend.clamp(min=args.min_priority).pow(args.lap_alpha)

        q_pay_0 = psi[0, :, :, 0].detach().mean()
        return (
            critic_loss,
            prio,
            pay_loss_per_k[0].detach(),
            psi_loss_total.detach() / self.num_niches,
            q_pay_0,
            enc_s_live.detach(),
        )

    def _aa_loss_fn(
        self,
        enc_s_snap2: torch.Tensor,
        enc_s_live: torch.Tensor,
        fixed_zs: torch.Tensor,
        cond: torch.Tensor,
        eps: torch.Tensor,
        theta_hi_u: torch.Tensor,
    ):
        args = self.args
        k, b = self.num_selves, enc_s_snap2.shape[0]
        one_m_g = 1.0 - args.gamma
        scale_r_d = self.scale_r.detach()
        zs_k = fixed_zs.unsqueeze(0).expand(k, b, -1)
        zs_k_flat = zs_k.reshape(k * b, -1)

        # ---- 1. Batched no_grad GPI probes (Self 0 LCB-GPI + optional apples-to-apples Intra-Niche GPI) ----
        cos_n = cond[1:, :, 0]  # (K-1, B)
        sin_n = cond[1:, :, 1]  # (K-1, B)
        with torch.no_grad():
            cond_p = expand_self_wants(self.cond_probe, b)  # (K, B, 2)
            if args.intra_niche_gpi:
                # Evaluate [cond_probe, cond_hi, cond_cur] deterministically (apples-to-apples!).
                theta_cur = torch.atan2(sin_n, cos_n)
                theta_hi = theta_cur + theta_hi_u * (0.5 * math.pi - theta_cur)
                cond_hi = torch.zeros_like(cond)
                cond_hi[0, :, 0] = 1.0
                cond_hi[1:, :, 0] = theta_hi.cos()
                cond_hi[1:, :, 1] = theta_hi.sin()
                cond_3 = torch.cat([cond_p, cond_hi, cond], dim=1)
                s_snap2_3 = enc_s_snap2.repeat(3, 1)
                s_live_3 = enc_s_live.repeat(3, 1)
                zs_k_3 = fixed_zs.repeat(3, 1).unsqueeze(0).expand(k, 3 * b, -1)
                mu_3, ls_3 = self.actor(s_snap2_3, zs_k_3, cond_3)
                zsa_3 = self.fixed_encoder.zsa(zs_k_3.reshape(k * 3 * b, -1), mu_3.reshape(k * 3 * b, -1)).view(
                    k, 3 * b, -1
                )
                psi_3 = self.critic(s_live_3, mu_3, zsa_3, zs_k_3, cond_3)
                mu_p, mu_hi = mu_3[:, :b], mu_3[:, b : 2 * b]
                ls_p, ls_hi = (ls_3[:, :b], ls_3[:, b : 2 * b]) if args.sd_noise else (None, None)
                psi_p, psi_hi, psi_det_cur = psi_3[:, :b], psi_3[:, b : 2 * b], psi_3[:, 2 * b :]
            else:
                mu_p, ls_p = self.actor(enc_s_snap2, zs_k, cond_p)
                zsa_p = self.fixed_encoder.zsa(zs_k_flat, mu_p.reshape(k * b, -1)).view(k, b, -1)
                psi_p = self.critic(enc_s_live, mu_p, zsa_p, zs_k, cond_p)
                mu_hi = ls_hi = psi_hi = psi_det_cur = None

            q_pay_p = psi_p[..., 0]  # (K, B, 2)
            q_ref_0 = q_pay_p[0].mean(dim=-1)  # (B,)
            q_n_mean = q_pay_p[1:].mean(dim=-1)  # (K-1, B)
            q_n_gap = (q_pay_p[1:, :, 0] - q_pay_p[1:, :, 1]).abs()  # (K-1, B)
            lcb_n = q_n_mean - args.gpi_kappa * q_n_gap  # (K-1, B)
            best_lcb, best_idx = lcb_n.max(dim=0)  # (B,)
            margin_q = args.gpi_margin * scale_r_d / one_m_g
            gate_0 = (best_lcb > q_ref_0 + margin_q).float()  # (B,)
            idx_a = best_idx.view(1, b, 1).expand(1, b, self.action_dim)
            mu_best_0 = mu_p[1:].gather(0, idx_a).squeeze(0)  # (B, A)
            ls_best_0 = ls_p[1:].gather(0, idx_a).squeeze(0) if args.sd_noise else None

        # ---- 2. Online actor evaluation (CLAMPED to valid [-1, 1] box to prevent convex-norm OOD sigma blow-up!) ----
        mu, log_std = self.actor(enc_s_snap2, zs_k, cond)  # (K, B, A)
        action = (mu + log_std.exp() * eps).clamp(-1.0, 1.0) if args.sd_noise else mu
        zsa_act = self.fixed_encoder.zsa(zs_k_flat, action.reshape(k * b, -1)).view(k, b, -1)
        psi_act = self.critic(enc_s_live, action, zsa_act, zs_k, cond)  # (K, B, 2, 2 + d)

        # ---- 3. Self 0 loss (entropy masked by 1 - gate_0; mu & log_std distilled on gate_0 == 1) ----
        q_pay_norm_0 = one_m_g * psi_act[0, :, :, 0].mean(dim=-1) / scale_r_d  # (B,)
        if args.sd_noise:
            alpha_all = self.log_alpha.detach().clamp(LOG_ALPHA_MIN, LOG_ALPHA_MAX).exp()  # (K,)
            td7_0 = -q_pay_norm_0 - alpha_all[0] * log_std[0].sum(dim=-1)
            bc_0 = 0.5 * ((mu[0] - mu_best_0).pow(2).sum(dim=-1) + (log_std[0] - ls_best_0).pow(2).sum(dim=-1))
        else:
            td7_0 = -q_pay_norm_0
            bc_0 = 0.5 * (mu[0] - mu_best_0).pow(2).sum(dim=-1)
        loss_0 = ((1.0 - gate_0) * td7_0 + gate_0 * (args.gpi_bc_weight * bc_0)).mean()

        # ---- 4. Niches 1..K-1 loss (activity-survival-gated D_k + optional apples-to-apples intra-niche GPI) ----
        q_pay_norm_n = one_m_g * psi_act[1:, :, :, 0].mean(dim=-1) / scale_r_d  # (K-1, B)
        d_gated, surv_n = compute_survival_gated_diversity(
            psi_act[1:, :, :, 2:],
            psi_act[1:, :, :, 1],
            self.M_proj,
            self.e_proj,
            gamma=args.gamma,
            anchor_rho=args.anchor_rho,
        )
        obj_n = cos_n * q_pay_norm_n + sin_n * d_gated  # (K-1, B)

        if args.intra_niche_gpi:
            with torch.no_grad():
                # Compare deterministic mu_hi vs deterministic mu_cur (apples-to-apples!).
                q_hi_pay = one_m_g * psi_hi[1:, :, :, 0] / scale_r_d
                q_hi_lcb = q_hi_pay.mean(dim=-1) - args.gpi_kappa * (q_hi_pay[:, :, 0] - q_hi_pay[:, :, 1]).abs()
                d_hi_gated, _ = compute_survival_gated_diversity(
                    psi_hi[1:, :, :, 2:],
                    psi_hi[1:, :, :, 1],
                    self.M_proj,
                    self.e_proj,
                    gamma=args.gamma,
                    anchor_rho=args.anchor_rho,
                )
                lcb_hi = cos_n * q_hi_lcb + sin_n * d_hi_gated

                q_cur_det = one_m_g * psi_det_cur[1:, :, :, 0].mean(dim=-1) / scale_r_d
                d_cur_det, _ = compute_survival_gated_diversity(
                    psi_det_cur[1:, :, :, 2:],
                    psi_det_cur[1:, :, :, 1],
                    self.M_proj,
                    self.e_proj,
                    gamma=args.gamma,
                    anchor_rho=args.anchor_rho,
                )
                ref_cur_det = cos_n * q_cur_det + sin_n * d_cur_det
                gate_n = (lcb_hi > ref_cur_det + args.gpi_margin).float()
                mu_hi_n = mu_hi[1:]
                ls_hi_n = ls_hi[1:] if args.sd_noise else None

            if args.sd_noise:
                td7_n = -obj_n - alpha_all[1:].unsqueeze(1) * log_std[1:].sum(dim=-1)
                bc_n = 0.5 * ((mu[1:] - mu_hi_n).pow(2).sum(dim=-1) + (log_std[1:] - ls_hi_n).pow(2).sum(dim=-1))
            else:
                td7_n = -obj_n
                bc_n = 0.5 * (mu[1:] - mu_hi_n).pow(2).sum(dim=-1)
            loss_niches_per_k = ((1.0 - gate_n) * td7_n + gate_n * (args.gpi_bc_weight * bc_n)).mean(dim=1)
        else:
            gate_n = torch.zeros(self.num_niches, b, device=self.device)
            if args.sd_noise:
                td7_n = -obj_n - alpha_all[1:].unsqueeze(1) * log_std[1:].sum(dim=-1)
            else:
                td7_n = -obj_n
            loss_niches_per_k = td7_n.mean(dim=1)

        loss_niches = loss_niches_per_k.sum()
        actor_loss_total = loss_0 + loss_niches

        # ---- 5. Standard SAC LINEAR log_alpha loss (eliminates exp(log_alpha)^2 > 3.4e38 NaN overflow!) ----
        if args.sd_noise:
            ent = log_std.detach().sum(dim=-1)  # (K, B)
            alpha_mask = torch.cat([(1.0 - gate_0).unsqueeze(0), 1.0 - gate_n], dim=0)  # (K, B)
            alpha_loss = -(alpha_mask * self.log_alpha.unsqueeze(1) * (self.target_entropy - ent)).mean(dim=1).sum()
            total_loss = actor_loss_total + alpha_loss
            sigma = log_std.detach().exp()
            s0_mean = sigma[0].mean()
            s0_max = sigma[0].amax()
            sn_mean = sigma[1:].mean()
        else:
            total_loss = actor_loss_total
            s0_mean = torch.zeros((), device=self.device)
            s0_max = torch.zeros((), device=self.device)
            sn_mean = torch.zeros((), device=self.device)

        return (
            total_loss,
            loss_0.detach(),
            loss_niches.detach() / self.num_niches,
            s0_mean,
            s0_max,
            sn_mean,
            gate_0.mean(),
            gate_n.mean(),
            surv_n.detach().mean(),
            d_gated.detach().mean(),
        )

    def _hard_update_device(self) -> None:
        with torch.no_grad():
            for destination, source in self._hard_updates:
                torch._foreach_copy_(destination, source)
            self.fixed_encoder.refresh_fast_cache_()
            self.fixed_encoder_target.refresh_fast_cache_()
            self.buffer.refresh_max_priority()
            self.pay_bounds.sync()
            self.psi_bounds.sync()

    def _make_step(self, update_actor: bool):
        args, device = self.args, self.device
        s_dim, a_dim = self.obs_dim, self.action_dim
        k = self.num_selves
        has_state = self.obs_encoder.has_state
        clip_obs = bool(self._obs_grad_params) and args.obs_grad_clip > 0.0

        def step():
            s0 = torch.cuda.current_stream(device)
            batch, ind = self.buffer.sample(args.batch_size)
            raw_s = batch[:, :s_dim]
            action = batch[:, s_dim : s_dim + a_dim]
            raw_s2 = batch[:, s_dim + a_dim : 2 * s_dim + a_dim]
            reward = batch[:, -2:-1]
            not_done = batch[:, -1:]
            noise = torch.randn(k, args.batch_size, a_dim, device=device)

            self._ev_fork.record(s0)
            self._s_enc.wait_event(self._ev_fork)
            self._s_fxs.wait_event(self._ev_fork)

            # Branch 1 (s_enc): SALE encoder on obs_snap1.
            with torch.cuda.stream(self._s_enc):
                self.enc_optimizer.zero_grad(set_to_none=False)
                enc_loss = self._enc_loss(raw_s, raw_s2, action)
                enc_loss.backward()
                self.enc_optimizer.step()
                with torch.no_grad():
                    self.metrics[0].copy_(enc_loss.detach())
                self._ev_enc_done.record(self._s_enc)

            # Branch 2 (s_fxs): fixed_encoder on obs_snap2 (matching online actor & HostEnsemblePolicy).
            with torch.cuda.stream(self._s_fxs):
                with torch.no_grad():
                    enc_s_snap2 = self.obs_snap2(raw_s)
                    fixed_zs = self.fixed_encoder.zs_fast(enc_s_snap2)
                fixed_zsa = self._fixed_s_fn(fixed_zs, action)
                self._ev_fxs_done.record(self._s_fxs)

            # Main stream (s0): target evaluation.
            with torch.no_grad():
                enc_s2_snap3 = self.obs_snap3(raw_s2)
                enc_s2_snap1 = self.obs_snap1(raw_s2) if has_state else enc_s2_snap3
                zs2 = self.fixed_encoder_target.zs_fast(enc_s2_snap3)
            cond, pay_target, h_target, psi_u_target, act_gate_m = self._crit_target(
                raw_s, raw_s2, enc_s2_snap1, enc_s2_snap3, zs2, reward, not_done, noise
            )

            s0.wait_event(self._ev_fxs_done)
            self.crit_optimizer.zero_grad(set_to_none=False)
            crit_loss, prio, pay_l0, psi_ln, q0_mean, enc_s_live = self._crit_online(
                raw_s, action, fixed_zsa, fixed_zs, cond, pay_target, h_target, psi_u_target
            )
            crit_loss.backward()
            if clip_obs:
                torch.nn.utils.clip_grad_norm_(self._obs_grad_params, args.obs_grad_clip)
            self.crit_optimizer.step()

            # Offload LAP + bounds + metrics onto s_fxs (overlaps with actor!).
            self._ev_crit_done.record(s0)
            self._s_fxs.wait_event(self._ev_crit_done)
            with torch.cuda.stream(self._s_fxs):
                with torch.no_grad():
                    self.pay_bounds.update(pay_target, reduce_dims=(0, 1))
                    self.psi_bounds.update(psi_u_target)
                    self.buffer.update_priorities(ind, prio)
                    self.metrics[1].copy_(crit_loss.detach())
                    self.metrics[2].copy_(pay_l0)
                    self.metrics[3].copy_(psi_ln)
                    self.metrics[4].copy_(q0_mean)
                    self.metrics[14].copy_(act_gate_m)
                self._ev_post_done.record(self._s_fxs)

            if update_actor:
                eps = torch.randn(k, args.batch_size, a_dim, device=device)
                theta_hi_u = torch.rand(self.num_niches, args.batch_size, device=device)
                enc_s_for_crit = self.obs_encoder(raw_s).detach() if self.obs_encoder.has_params else enc_s_live
                self.aa_optimizer.zero_grad(set_to_none=False)
                (
                    total_aa_loss,
                    act_l0,
                    act_ln,
                    s0_mean,
                    s0_max,
                    sn_mean,
                    g0,
                    gn,
                    surv_m,
                    div_m,
                ) = self._aa_loss(enc_s_snap2, enc_s_for_crit, fixed_zs, cond, eps, theta_hi_u)
                total_aa_loss.backward(inputs=self._actor_grad_params)
                self.aa_optimizer.step()
                with torch.no_grad():
                    if self.log_alpha is not None:
                        self.log_alpha.clamp_(LOG_ALPHA_MIN, LOG_ALPHA_MAX)
                    self.metrics[5].copy_(act_l0)
                    self.metrics[6].copy_(act_ln)
                    self.metrics[7].copy_(s0_mean)
                    self.metrics[8].copy_(s0_max)
                    self.metrics[9].copy_(sn_mean)
                    self.metrics[10].copy_(g0)
                    self.metrics[11].copy_(gn)
                    self.metrics[12].copy_(surv_m)
                    self.metrics[13].copy_(div_m)

            s0.wait_event(self._ev_post_done)
            s0.wait_event(self._ev_enc_done)

        return step

    # ---- acting & burst training --------------------------------------------------------------
    def select_action(
        self,
        obs: np.ndarray,
        self_idx: int,
        cond: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        mu, log_std = self.host_policy.act_self(obs, self_idx, want=cond, raw=True)
        sigma = np.exp(log_std) if self.args.sd_noise else self.args.exploration_noise
        return np.clip(mu + sigma * rng.standard_normal(mu.shape, dtype=np.float32), -1.0, 1.0)

    def train_burst(self, steps: int) -> None:
        self.runner.run_burst(steps)
        if self.steps_since_stat_update >= self.args.stat_update_freq and self.phi_whitener.initialized:
            self.update_geometry_and_popart()
        self.refresh_host()
        if self.writer is not None:
            t = self.training_steps
            vals = dict(zip(self.metric_names, self.metrics.tolist()))
            for name in (
                "encoder_loss",
                "critic_loss",
                "pay_critic_loss",
                "psi_critic_loss",
                "q_pay_0",
                "actor_loss_0",
                "actor_loss_niches",
                "gpi_gate_0",
                "intra_gate_niche",
                "surv_niche_mean",
                "div_niche_mean",
                "act_gate_mean",
            ):
                self.writer.add_scalar(f"losses/{name}", vals[name], t)
            self.writer.add_scalar("charts/pay_max_target", float(self.pay_bounds.max_target.item()), t)
            self.writer.add_scalar("charts/pay_min_target", float(self.pay_bounds.min_target.item()), t)
            self.writer.add_scalar("charts/psi_max_norm_mean", float(self.psi_bounds.max_norm.mean().item()), t)
            self.writer.add_scalar("geom/r2_reward", float(self.r2_reward.item()), t)
            self.writer.add_scalar("geom/scale_r", float(self.scale_r.item()), t)
            if self.drift_detector is not None:
                self.writer.add_scalar("charts/drift_lam0", self.drift_detector.lam0, t)
                self.writer.add_scalar("charts/drift_g0", self.drift_detector.g0, t)
                if self.drift_detector.max_modes >= 2:
                    self.writer.add_scalar("charts/drift_lam1", float(self.drift_detector.lambdas[1]), t)
                    self.writer.add_scalar("charts/drift_g1", float(self.drift_detector.g[1].item()), t)
            if self.args.sd_noise:
                self.writer.add_scalar("charts/sigma_0_mean", vals["sigma_0_mean"], t)
                self.writer.add_scalar("charts/sigma_0_max", vals["sigma_0_max"], t)
                self.writer.add_scalar("charts/sigma_niche_mean", vals["sigma_niche_mean"], t)
                alphas = self.log_alpha.detach().exp().tolist()
                self.writer.add_scalar("losses/alpha_0", alphas[0], t)
                self.writer.add_scalar("losses/alpha_niche_mean", float(np.mean(alphas[1:])), t)

    def checkpoint_dict(self, global_step: int) -> dict:
        self_names = ["pay"] + [f"niche_{k}" for k in range(1, self.num_selves)]
        return {
            # Keys consumed natively by benchmarks/td7_selves/audit_suite.py (Path B: selves_core_ensemble)
            "actor": self.actor.state_dict(),
            "ensemble_actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "ensemble_critic": self.critic.state_dict(),
            "encoder": self.encoder.state_dict(),
            "fixed_encoder": self.fixed_encoder.state_dict(),
            "obs_encoder": self.obs_encoder.state_dict(),
            "obs_snap1": self.obs_snap1.state_dict(),
            "obs_snap2": self.obs_snap2.state_dict(),
            "obs_snap3": self.obs_snap3.state_dict(),
            "fixed_obs_encoder": self.obs_snap2.state_dict(),
            "obs_encoder_config": self.obs_encoder.config_dict(),
            "obs_mode": self.args.obs_mode,
            "obs_rotation_seed": self.args.obs_rotation_seed,
            "obs_rotation": self.obs_rotation,
            "actor_wants": self.cond_probe_np[:, None, :].copy(),
            "critic_wants": self.cond_probe_np[:, None, :].copy(),
            "self_names": self_names,
            "pay_index": 0,
            "env_id": self.args.env_id,
            # Route 1b geometry & diagnostics state
            "phi_whitener": self.phi_whitener.state_dict_tensors(),
            "delta_whitener": self.delta_whitener.state_dict_tensors(),
            "P_r_perp": self.P_r_perp.cpu(),
            "M_proj": self.M_proj.cpu(),
            "Delta_ema": self.Delta_ema.cpu(),
            "e_anchors": self.e_anchors.cpu(),
            "e_proj": self.e_proj.cpu(),
            "e_r": self.e_r.cpu(),
            "r2_reward": self.r2_reward.cpu(),
            "scale_r": self.scale_r.cpu(),
            "pay_min_target": self.pay_bounds.min_target.cpu(),
            "pay_max_target": self.pay_bounds.max_target.cpu(),
            "psi_max_norm": self.psi_bounds.max_norm.cpu(),
            "total_promotions": int(self.total_promotions),
            "obs_dim": self.obs_dim,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "num_selves": self.num_selves,
            "zs_dim": self.args.zs_dim,
            "hidden_dim": self.args.hidden_dim,
            "sd_noise": self.args.sd_noise,
            "global_step": int(global_step),
            "args": vars(self.args),
        }


# ---------------------------------------------------------------------------
# Evaluation helpers (pure CPU lockstep rollouts via HostEnsemblePolicy / HostGPIPolicy)
# ---------------------------------------------------------------------------
def evaluate_specs(
    host_policy: HostEnsemblePolicy,
    eval_envs: list,
    specs: Sequence[tuple[int, np.ndarray]],
    max_action: float,
    obs_rotation: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a list of `(self_idx, cond)` pairs in lockstep on CPU."""
    n = len(specs)
    raw = np.stack([env.reset()[0] for env in eval_envs[:n]]).astype(np.float32)
    start = raw[:, PITCH].copy()
    pitch = raw[:, PITCH].copy()
    returns = np.zeros(n, dtype=np.float64)
    speeds = np.zeros(n, dtype=np.float64)
    lengths = np.zeros(n, dtype=np.int64)
    active = np.ones(n, dtype=bool)
    while active.any():
        idxs = np.flatnonzero(active)
        obs_in = raw[idxs] @ obs_rotation.T if obs_rotation is not None else raw[idxs]
        actions = np.empty((len(idxs), host_policy.action_dim), dtype=np.float32)
        by_self: dict[int, list[int]] = {}
        for pos, env_i in enumerate(idxs):
            k_i = specs[env_i][0]
            by_self.setdefault(k_i, []).append(pos)
        for k_i, pos_list in by_self.items():
            pos_arr = np.asarray(pos_list, dtype=np.int64)
            cond_arr = np.stack([specs[idxs[p]][1] for p in pos_list], axis=0)
            mu_k, _ = host_policy.act_self(obs_in[pos_arr], k_i, want=cond_arr, raw=True)
            actions[pos_arr] = mu_k
        for pos, i in enumerate(idxs):
            raw[i], reward, terminated, truncated, _ = eval_envs[i].step(actions[pos] * max_action)
            returns[i] += float(reward)
            lengths[i] += 1
            pitch[i] = raw[i, PITCH]
            speeds[i] = max(speeds[i], float(np.abs(eval_envs[i].unwrapped.data.qvel[3:]).max()))
            active[i] = not (terminated or truncated)
    return returns, (pitch - start) / (2.0 * np.pi), speeds, lengths


def evaluate_gpi(
    host_gpi: HostGPIPolicy,
    eval_envs: list,
    cond_probe: np.ndarray,
    max_action: float,
    obs_rotation: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Deterministic Policy-Side GPI evaluation across all K selves (at `cond_probe`)."""
    n = len(eval_envs)
    raw = np.stack([env.reset()[0] for env in eval_envs]).astype(np.float32)
    start = raw[:, PITCH].copy()
    pitch = raw[:, PITCH].copy()
    returns = np.zeros(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)
    non_pay_steps = 0
    total_steps = 0
    while active.any():
        idxs = np.flatnonzero(active)
        obs_in = raw[idxs] @ obs_rotation.T if obs_rotation is not None else raw[idxs]
        w_exp = np.broadcast_to(cond_probe[:, None, :], (cond_probe.shape[0], len(idxs), cond_probe.shape[1]))
        actions, best_k, _ = host_gpi(obs_in, actor_wants=w_exp, critic_wants=w_exp, raw=True)
        non_pay_steps += int((best_k != 0).sum())
        total_steps += len(idxs)
        for pos, i in enumerate(idxs):
            raw[i], reward, terminated, truncated, _ = eval_envs[i].step(actions[pos] * max_action)
            returns[i] += float(reward)
            pitch[i] = raw[i, PITCH]
            active[i] = not (terminated or truncated)
    return returns, (pitch - start) / (2.0 * np.pi), non_pay_steps / max(total_steps, 1)


def _build_sweep_specs(num_selves: int, theta_min_deg: float) -> tuple[list[tuple[int, np.ndarray]], list[str]]:
    specs: list[tuple[int, np.ndarray]] = [(0, np.array([1.0, 0.0], dtype=np.float32))]
    names: list[str] = ["pay"]
    sweep_degs = (int(round(theta_min_deg)), 30, 60, 90)
    for k in range(1, num_selves):
        for deg in sweep_degs:
            rad = math.radians(float(deg))
            specs.append((k, np.array([math.cos(rad), math.sin(rad)], dtype=np.float32)))
            names.append(f"niche_{k}@{deg}")
    return specs, names


def _parse_checkpoint_steps(spec: str) -> set[int]:
    if not spec.strip():
        return set()
    return {int(tok.strip()) for tok in spec.split(",") if tok.strip()}


if __name__ == "__main__":
    args = tyro.cli(Args)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    configure_runtime()
    assert torch.cuda.is_available(), "CUDA is required"
    device = torch.device("cuda")

    env = gym.make(args.env_id)
    env.action_space.seed(args.seed)
    assert isinstance(env.action_space, gym.spaces.Box), "only continuous action space is supported"
    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(np.prod(env.action_space.shape))
    max_action = float(env.action_space.high[0])

    obs_rotation = (
        make_orthogonal_matrix(obs_dim, args.obs_rotation_seed) if args.obs_rotation_seed >= 0 else None
    )
    if args.obs_rotation_seed >= 0:
        writer.add_scalar("audit/ortho_seed", args.obs_rotation_seed, 0)

    agent = RepelSelvesV5bAgent(obs_dim, action_dim, env.spec.max_episode_steps, args, device, writer, obs_rotation)
    scheduler = StepBudgetScheduler(
        args.num_selves,
        pay_step_share=args.pay_step_share,
        theta_min_deg=args.theta_min_deg,
        strata=args.theta_strata,
    )

    sweep_specs, sweep_names = _build_sweep_specs(args.num_selves, args.theta_min_deg)
    niche_eval_specs = [
        (k, agent.cond_probe_np[k]) for k in range(1, args.num_selves) for _ in range(args.niche_eval_eps)
    ]
    pay_eval_specs = [(0, agent.cond_probe_np[0]) for _ in range(args.eval_eps)]
    n_eval_envs = max(len(pay_eval_specs), len(niche_eval_specs), len(sweep_specs))
    eval_envs = [gym.make(args.env_id) for _ in range(n_eval_envs)]
    for i, eval_env in enumerate(eval_envs):
        eval_env.reset(seed=args.seed + 100 + i)

    print(
        f"[v5b_repel] env={args.env_id} K={args.num_selves} obs_mode={args.obs_mode} obs_dim={obs_dim} "
        f"enc_dim={agent.state_dim} rot_seed={args.obs_rotation_seed} iso_init={args.isotropic_init} "
        f"activity_e0={args.activity_e0} intra_gpi={args.intra_niche_gpi} tier2={args.tier2_promote}",
        flush=True,
    )

    def maybe_transform_obs(raw_obs: np.ndarray) -> np.ndarray:
        x = np.asarray(raw_obs, dtype=np.float32)
        return x @ obs_rotation.T if obs_rotation is not None else x

    timer = PhaseTimer()
    ckpt_steps = sorted(_parse_checkpoint_steps(args.checkpoint_steps))
    saved_ckpts: set[int] = set()

    start_time = time.time()
    allow_train = False
    cur_self, cur_cond, cur_theta = scheduler.next_episode(rng)
    raw_obs, _ = env.reset(seed=args.seed)
    obs = maybe_transform_obs(raw_obs)
    agent.record_init_state(obs)
    ep_return, ep_length = 0.0, 0
    next_timing_log = 10000

    for global_step in range(args.total_timesteps + 1):
        if global_step % args.eval_freq == 0:
            with timer.span("eval", use_cuda=False):
                pay_rets, pay_turns, _, pay_lens = evaluate_specs(
                    agent.host_policy, eval_envs, pay_eval_specs, max_action, obs_rotation
                )
                eval_return = float(pay_rets.mean())
                niche_mean_rets = None
                if allow_train and args.tier2_promote:
                    nr_all, _, _, _ = evaluate_specs(
                        agent.host_policy, eval_envs, niche_eval_specs, max_action, obs_rotation
                    )
                    niche_mean_rets = nr_all.reshape(agent.num_niches, args.niche_eval_eps).mean(axis=1)
                    promoted = agent.check_tier2_promotion(eval_return, niche_mean_rets)
                    if promoted >= 1:
                        print(
                            f"  [tier2] promoted niche_{promoted} (eval={niche_mean_rets[promoted - 1]:.1f}) "
                            f"-> pay_self (was {eval_return:.1f}) at step {global_step}",
                            flush=True,
                        )
                        writer.add_scalar("selves/promoted_from", promoted, global_step)
                        writer.add_scalar("selves/promotions", agent.total_promotions, global_step)
                        pay_rets, pay_turns, _, pay_lens = evaluate_specs(
                            agent.host_policy, eval_envs, pay_eval_specs, max_action, obs_rotation
                        )
                        eval_return = float(pay_rets.mean())
            writer.add_scalar("charts/episodic_return", eval_return, global_step)
            writer.add_scalar("charts/eval_turns", float(np.abs(pay_turns).mean()), global_step)
            writer.add_scalar("charts/eval_ep_len", float(pay_lens.mean()), global_step)
            extra = (
                f", best_niche={float(niche_mean_rets.max()):.1f}"
                if niche_mean_rets is not None
                else ""
            )
            print(f"global_step={global_step}, pay_self={eval_return:.1f}{extra}", flush=True)

        if global_step and global_step % args.sweep_freq == 0:
            with timer.span("eval", use_cuda=False):
                pays, turns, speeds, lengths = evaluate_specs(
                    agent.host_policy, eval_envs, sweep_specs, max_action, obs_rotation
                )
                gpi_rets, gpi_turns, gpi_non_pay = evaluate_gpi(
                    agent.host_gpi, eval_envs[: args.eval_eps], agent.cond_probe_np, max_action, obs_rotation
                )
            diag = agent.niche_geometry_diagnostics()
            rotating = np.abs(turns) > 10.0
            best = int(pays[1:].argmax()) + 1
            most = int(np.abs(turns).argmax())
            best_rotating = float(pays[rotating].max()) if rotating.any() else 0.0
            gpi_mean = float(gpi_rets.mean())
            for name, x in (
                ("best_other_pay", float(pays[best])),
                ("max_rotations", float(abs(turns[most]))),
                ("count_rotating", int(rotating.sum())),
                ("best_rotating_pay", best_rotating),
                ("gpi_return", gpi_mean),
                ("gpi_non_pay_frac", gpi_non_pay),
                ("eff_rank_G", diag["eff_rank"]),
            ):
                writer.add_scalar(f"selves/{name}", x, global_step)
            print(
                f"  sweep@{global_step}: pay={pays[0]:.0f} gpi={gpi_mean:.0f} ({gpi_non_pay:.0%} non-pay) | "
                f"best {sweep_names[best]}={pays[best]:.0f} | rot={int(rotating.sum())} "
                f"most={sweep_names[most]}({turns[most]:.1f}t, {pays[most]:.0f}) | "
                f"R2_r={diag['r2_reward']:.2f} eff_rank={diag['eff_rank']:.2f}",
                flush=True,
            )
            with open(f"runs/{run_name}/selves.jsonl", "a") as f:
                rec = {
                    "step": global_step,
                    "names": sweep_names,
                    "pay": np.round(pays, 1).tolist(),
                    "turns": np.round(turns, 2).tolist(),
                    "joint_speed": np.round(speeds, 1).tolist(),
                    "ep_len": lengths.tolist(),
                    "gpi_return": round(gpi_mean, 1),
                    "gpi_turns": round(float(np.abs(gpi_turns).mean()), 2),
                    "gpi_non_pay_frac": round(gpi_non_pay, 4),
                    "niche_res_dist": np.round(diag["res_norms"], 3).tolist(),
                    "niche_tot_dist": np.round(diag["tot_norms"], 3).tolist(),
                    "eff_rank_G": round(diag["eff_rank"], 3),
                    "r2_reward": round(diag["r2_reward"], 4),
                    "scale_r": round(diag["scale_r"], 4),
                    "obs_mode": args.obs_mode,
                    "rotated": args.obs_rotation_seed >= 0,
                    "ortho_seed": args.obs_rotation_seed,
                }
                f.write(json.dumps(rec) + "\n")

        if args.save_model:
            for cs in ckpt_steps:
                if global_step >= cs and cs not in saved_ckpts:
                    ckpt_path = f"runs/{run_name}/{args.exp_name}_step{cs}.cleanrl_model"
                    torch.save(agent.checkpoint_dict(global_step), ckpt_path)
                    saved_ckpts.add(cs)
                    print(f"checkpoint saved to {ckpt_path}", flush=True)

        if global_step == args.total_timesteps:
            break

        with timer.span("rollout", use_cuda=False):
            if allow_train:
                action = agent.select_action(obs, cur_self, cur_cond, rng)
            else:
                action = (env.action_space.sample() / max_action).astype(np.float32)

        with timer.span("env", use_cuda=False):
            next_raw, reward, terminated, truncated, _ = env.step(action * max_action)
        next_obs = maybe_transform_obs(next_raw)
        agent.stage(obs, action, next_obs, float(reward), float(terminated and not truncated))
        obs = next_obs
        ep_return += float(reward)
        ep_length += 1

        if terminated or truncated:
            scheduler.record_steps(cur_self, ep_length)
            writer.add_scalar("life/mixed_return", ep_return, global_step)
            writer.add_scalar("charts/episodic_length", ep_length, global_step)
            writer.add_scalar("charts/SPS", int(global_step / max(time.time() - start_time, 1e-6)), global_step)
            with timer.span("update"):
                agent.flush(episode_self_idx=(cur_self if allow_train else -1))
                if allow_train:
                    agent.train_burst(ep_length)
            if global_step >= args.learning_starts:
                allow_train = True
            if global_step >= next_timing_log:
                next_timing_log += 10000
                for name, stats in timer.summary().items():
                    writer.add_scalar(f"time/{name}_s", stats["total_s"], global_step)
                timer.reset()
            cur_self, cur_cond, cur_theta = scheduler.next_episode(rng)
            raw_obs, _ = env.reset()
            obs = maybe_transform_obs(raw_obs)
            agent.record_init_state(obs)
            ep_return, ep_length = 0.0, 0

    if args.save_model:
        model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
        torch.save(agent.checkpoint_dict(args.total_timesteps), model_path)
        print(f"model saved to {model_path}", flush=True)

    env.close()
    for eval_env in eval_envs:
        eval_env.close()
    writer.close()
