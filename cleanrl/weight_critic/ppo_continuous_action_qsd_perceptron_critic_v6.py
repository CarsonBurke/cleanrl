# QSD Per-Perceptron Activation-Predictive Critic v6:
# Exact Induced Action-Space Fisher PCG + Weight-Space Posterior Ensemble (Zero Action Noise).
#
# Key breakthroughs from v5 (10,462 bp_rho85 / 9,994 bp_rho00 / 7,950 zero-backprop local) -> v6:
# 1. Exact Induced Action-Space Fisher PCG for mu (5.69x higher CRN Q-gain per unit KL on v5 ckpt):
#    Under pure weight sampling theta ~ N(mu, diag(sigma^2)), local reparameterization induces
#      u_3(x) ~ N(u_bar_3(x; mu), Sigma_{u3}(x; mu, sigma)),  a = tanh(u_3),
#      Sigma_{u3}(x) = J_s(x) J_s(x)^T,  J_s = [J_{31}*s_1, J_{32}*s_2, I_{d_a}*s_3].
#    - Mean-action gradient g_mu = E_x[ E_eps[dQ_bar/du_3]^T J_{u3, mu}(x) ] lies 100% in the row
#      space of J_{u3, mu} (blocks the dSigma/dmu nullspace variance-crushing exploit).
#    - K-FAC Preconditioned CG (exact IEEE FP32 matmuls + FP64 recurrence, Martens-Grosse factored
#      damping) solves (F_act + damp*I) d_mu = g_mu in ~35 iters, eliminating v5's 68-91% hidden
#      nullspace waste and s3^2 shackling of L3.
# 2. Exact Induced Action-Space Fisher for log_sigma (with DPI damping + Active-Set KKT):
#    - Exact Hadamard Fisher F_{ls} = 2 * E_x[(U^T U).square()] (U = L_Sig^{-1} J_s, 1^T F_{ls} 1 = 2*d_a),
#      regularized by the Data-Processing-Inequality upper bound c_act * (2*I) to prevent O(1/s^2)
#      blowup on low-variance hidden units while preserving O(1/sqrt(t)) self-braking.
#    - Active-set KKT projection prevents boundary-clamped neurons from stealing KL budget from mu.
#    - Joint (mu, log_sigma) step verified by exact FP64 diffeomorphism-invariant Gaussian KL line
#      search + CRN Q_bar gain check.
# 3. Weight-Space Posterior Exploration (K=8 weight particles, ZERO IndexHead, ZERO action noise):
#    - Each env holds an episode-persistent posterior head index k_e in {0..K-1} (redrawn on reset)
#      and samples weights around mu_{k_e}.
#    - Supports `none` (mean mu only), `anchored` (shared-operator Block-CG from mu along Q_k^{cal},
#      bisected to calibrated behavior KL -> zero drift, zero OOD traps), and `persistent` (KL-tethered
#      persistent particles mu_0..mu_{K-1} with exact FP64 KL ball to mu).
# 4. Real QSD Kalman HindsightTrust + Unbiased TD(0) Default + Bilinear Unit-RMS Ensemble Prior:
#    - Ports exact probe_trust_step Kalman/EM + c_cal + beta_pess (applied ONLY in critic target V(s'),
#      never double-counted in actor Q_bar) and defaults trace_lambda=0.0 (avoiding Peng off-policy
#      bias & td_ms prior inflation under episode-persistent particles; configurable via CLI).
# 5. Zero-Backprop `local` Mode Fixes:
#    - Fixes v5's post-cap hidden KL share bug (L1/L2 truly capped at cap of final total so L3 >= 50%),
#      adds active-set KKT on sigma, and supports anchored local posterior particles in mu's frame.
#
# Hypothesis: replacing layer-independent K-FAC with exact induced Action-Space Fisher PCG + calibrated
# pure weight-space posterior exploration lifts 64x64 HalfCheetah-v4 from ~10.5k into the 14k-17k QSD regime.
import copy
import hashlib
import math
import os
import random
import signal
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from scipy.special import erfcx
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.graph_step import ReplayWindow, capture_steps
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer

from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v3 import (
    ActivationSALEEncoder,
    ActorLayoutV3,
    TrackingPooledObsNorm,
    avg_l1_norm,
    compute_mc_returns_np,
    lap_huber_per_sample,
    make_training_env,
    raw_transition_observations,
    solve_backward,
)

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

# Exact QSD probe-space Kalman filter constants (qsd_fast_ens_speed_v1.py)
_PROBE_MU0 = (1.0, 0.5)
_PROBE_P0 = ((1.0, 0.0), (0.0, 1.0))
_PROBE_Q0 = (0.01, 0.01)
_PROBE_R0 = ((0.05, 0.04), (0.04, 0.05))


@contextmanager
def exact_fp32_matmul():
    """Force full IEEE-754 FP32 matmuls (24-bit mantissa) during CG so TF32 never breaks symmetry."""
    prev_cuda = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_cuda
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def inverse_mills_ratio(z: float) -> float:
    z = float(z)
    if z <= 0.0:
        return math.sqrt(2.0 / math.pi) / float(erfcx(-z / math.sqrt(2.0)))
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return phi / (0.5 * math.erfc(-z / math.sqrt(2.0)))


def _probe_matrix(r1: float, rh: float) -> np.ndarray:
    return np.array([[1.0, -r1], [1.0, -rh]], dtype=np.float64)


def _symmetric(m: np.ndarray) -> np.ndarray:
    return 0.5 * (m + m.T)


def probe_kalman_rts(z1, z2, r1, rh, Q, R, mu0, P0):
    z = np.stack([np.asarray(z1, np.float64), np.asarray(z2, np.float64)], -1)
    r1, rh = np.asarray(r1, np.float64), np.asarray(rh, np.float64)
    Q, R = np.asarray(Q, np.float64), np.asarray(R, np.float64)
    T, eye = len(z), np.eye(2)
    mu_pred, P_pred = np.empty((T, 2)), np.empty((T, 2, 2))
    mu_filt, P_filt = np.empty((T, 2)), np.empty((T, 2, 2))
    nis = np.empty(T)
    loglik = 0.0
    mu, P = np.asarray(mu0, np.float64).copy(), np.asarray(P0, np.float64).copy()
    for t in range(T):
        if t:
            mu, P = mu_filt[t - 1], P_filt[t - 1] + Q
        mu_pred[t], P_pred[t] = mu, P
        H = _probe_matrix(r1[t], rh[t])
        e = z[t] - H @ mu
        PH = P @ H.T
        S = _symmetric(H @ PH + R)
        L = np.linalg.cholesky(S)
        w = np.linalg.solve(L, e)
        nis[t] = w @ w
        loglik -= math.log(2.0 * math.pi) + math.log(L[0, 0] * L[1, 1]) + 0.5 * nis[t]
        K = np.linalg.solve(S, PH.T).T
        IKH = eye - K @ H
        mu_filt[t] = mu + K @ e
        P_filt[t] = _symmetric(IKH @ P @ IKH.T + K @ R @ K.T)
    mu_s, P_s, P_c = mu_filt.copy(), P_filt.copy(), np.zeros((T, 2, 2))
    for t in range(T - 2, -1, -1):
        J = np.linalg.solve(P_pred[t + 1], P_filt[t]).T
        mu_s[t] = mu_filt[t] + J @ (mu_s[t + 1] - mu_pred[t + 1])
        P_s[t] = _symmetric(P_filt[t] + J @ (P_s[t + 1] - P_pred[t + 1]) @ J.T)
        P_c[t + 1] = P_s[t + 1] @ J.T
    return {
        "mu_pred": mu_pred,
        "P_pred": P_pred,
        "mu_filt": mu_filt,
        "P_filt": P_filt,
        "mu_smooth": mu_s,
        "P_smooth": P_s,
        "P_cross": P_c,
        "loglik": float(loglik),
        "nis": nis,
    }


def probe_em_step(z1, z2, r1, rh, Q, R, mu0, P0, *, floor=1e-6):
    out = probe_kalman_rts(z1, z2, r1, rh, Q, R, mu0, P0)
    mu_s, P_s, P_c = out["mu_smooth"], out["P_smooth"], out["P_cross"]
    z = np.stack([np.asarray(z1, np.float64), np.asarray(z2, np.float64)], -1)
    H = np.zeros((len(z), 2, 2))
    H[:, :, 0] = 1.0
    H[:, 0, 1], H[:, 1, 1] = -np.asarray(r1, np.float64), -np.asarray(rh, np.float64)
    residual = z - np.einsum("tij,tj->ti", H, mu_s)
    R_new = np.einsum("ti,tj->ij", residual, residual) + np.einsum("tij,tjk,tlk->il", H, P_s, H)
    R_new = _symmetric(R_new / len(z)) + floor * np.eye(2)
    if len(z) > 1:
        dx = mu_s[1:] - mu_s[:-1]
        q = (dx * dx + np.einsum("tii->ti", P_s[1:] + P_s[:-1] - 2.0 * P_c[1:])).mean(0)
        Q_new = np.diag(np.maximum(q, floor))
    else:
        Q_new = np.asarray(Q, np.float64).copy()
    return Q_new, R_new, out["loglik"]


def bayes_trust_radius(mu, P, eps_min=0.005, eps_max=0.5):
    s_b = math.sqrt(max(float(P[1, 1]), 1e-18))
    lam = inverse_mills_ratio(float(mu[1]) / s_b)
    b_pos = max(float(mu[1]) + s_b * lam, 1e-12)
    a_cond = float(mu[0]) + float(P[0, 1]) / s_b * lam
    r_star = max(0.0, a_cond) / (2.0 * b_pos)
    return min(max(r_star * r_star, eps_min), eps_max), a_cond, b_pos


def probe_trust_step(
    z1,
    z2,
    r1,
    rh,
    state=None,
    *,
    eps_min=0.005,
    eps_max=0.5,
    growth=2.0,
    em_iters=3,
    warmup=3,
    eps_init=0.03,
):
    state = {} if state is None else dict(state)
    Q = np.asarray(state.get("Q", np.diag(_PROBE_Q0)), np.float64)
    R = np.asarray(state.get("R", _PROBE_R0), np.float64)
    mu0 = np.asarray(state.get("mu0", _PROBE_MU0), np.float64)
    P0 = np.asarray(state.get("P0", _PROBE_P0), np.float64)
    prev = float(state.get("eps", eps_init))
    if len(z1) > warmup:
        for _ in range(em_iters):
            Q, R, _ = probe_em_step(z1, z2, r1, rh, Q, R, mu0, P0)
    out = probe_kalman_rts(z1, z2, r1, rh, Q, R, mu0, P0)
    mu, P = out["mu_filt"][-1], out["P_filt"][-1]
    raw, a_cond, b_pos = bayes_trust_radius(mu, P, eps_min, eps_max)
    eps = min(max(min(max(raw, prev / growth), prev * growth), eps_min), eps_max)
    state.update(
        Q=Q,
        R=R,
        mu0=mu0,
        P0=P0,
        eps=eps,
        raw_eps=raw,
        mu=mu,
        P=P,
        a_cond=a_cond,
        b_pos=b_pos,
        loglik=out["loglik"],
        nis=float(out["nis"][-1]),
    )
    return eps, state


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = False
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    num_envs: int = 16
    num_steps: int = 512
    gamma: float = 0.99

    # Pure weight-space exploration (ZERO action noise, 64x64 deterministic MLP)
    rho: float = 0.0
    """OU weight correlation in [0, 1); 0.0 uses exact CPU Local Reparam"""
    actor_hidden_dim: int = 64
    init_w3_gain: float = 0.45
    init_sigma_hidden: float = 0.60
    init_sigma_out: float = 0.35
    sigma_mode: Literal["per_perceptron", "per_layer", "pooled8", "fixed"] = "per_perceptron"
    """per_perceptron (134), pooled8 (ls1, ls2, ls3_0..5), per_layer (3), or fixed"""
    sigma_min_ratio: float = 0.10
    sigma_max_ratio: float = 2.0

    # Weight-Space Posterior Exploration (K=8 weight particles, ZERO IndexHead)
    particle_mode: Literal["none", "anchored", "persistent"] = "anchored"
    """none: mean mu only; anchored: shared-F Block-CG 1-step from mu; persistent: KL-tethered mu_0..mu_{K-1}"""
    kl_beh_target: float = 3.0
    """target/max behavior KL(pi(mu) || pi(mu_k)) in nats (fast_ens_v7 operates in 2.3-4.3)"""
    kl_beh_scale_by_ccal: bool = True
    """in anchored mode, scale particle step target by min(kl_beh_target, 1.5 * c_cal^2) or direct bisection"""
    particle_grad_states: int = 1024
    """states per persistent particle (8 x 1024 = 8192 total)"""
    particle_cg_iters: int = 25
    particle_anchored_steps: int = 2
    """mini-steps from mu in anchored mode so nonlinear tanh propagation stays accurate"""
    ccal_warmup_updates: int = 2
    ccal_max: float = 4.0

    # Credit mode & QSD Activation-Predictive Critic
    credit_mode: Literal["backprop", "local"] = "backprop"
    ensemble_heads: int = 8
    prior_coef: float = 0.1
    prior_width: int = 64
    hidden_dim: int = 256
    zs_dim: int = 256
    act_pred_coef: float = 0.25
    encoder_lr: float = 3e-4
    critic_lr: float = 3e-4
    critic_batch_size: int = 256
    num_rounds: int = 2
    critic_updates_per_rollout: int = 512
    critic_graph_block_size: int = 8
    target_update_samples: int = 65536
    trace_lambda: float = 0.0
    """0.0 = TD(0) (unbiased under persistent particles, matches 17.3k fast_ens_v7); 0.90 = Peng Q(lambda)"""
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4
    history_span: int = 8
    history_decay: float = 0.70710678
    next_policy_samples: int = 2

    # Exact Action-Space Fisher PCG + Joint F_ls + Real QSD Kalman HindsightTrust
    actor_warmup_rollouts: int = 2
    actor_grad_states: int = 4096
    actor_grad_pairs: int = 2
    actor_val_states: int = 4096
    actor_val_pairs: int = 2
    pcg_iters: int = 35
    pcg_tol: float = 1e-4
    fisher_rel_damp: float = 1e-3
    """scale-invariant damping: damp = fisher_rel_damp * (tr_F / P)"""
    sigma_dpi_damp: float = 0.25
    """DPI regularization F_ls_reg = F_ls + sigma_dpi_damp * (2 * I) preventing O(1/s^2) blowup"""
    max_dls_step: float = 0.05
    ent_coef: float = 0.0
    actor_kl_target: float = 0.04
    """initial induced action-space KL trust radius"""
    trust_adapt: bool = True
    trust_min_kl: float = 0.005
    trust_max_kl: float = 0.50
    trust_growth: float = 2.0
    trust_ema: float = 0.90
    pess_beta_max: float = 2.5
    actor_gain_se_mu: float = 1.0
    kl_jitter: float = 1e-6

    # Local-mode zero-backprop settings
    kfac_damp: float = 0.05
    local_layer_balance: bool = True
    local_hidden_kl_cap: float = 0.25
    """exact post-cap KL share bound for each of L1 and L2 (e.g. 0.25 -> L1<=25%, L2<=25%, L3>=50%)"""

    # Environment & runtime
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "default"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    capture_video: bool = False
    checkpoint_interval: int = 2000000
    save_model: bool = True
    batch_size: int = 0
    num_iterations: int = 0


class BilinearEnsemblePriorV6(nn.Module):
    """Exact unit-RMS zero-sum bilinear state-action prior matching qsd_fast_ens_speed_v1."""

    def __init__(self, heads: int, state_dim: int, ctrl_dim: int, width: int = 64, seed: int = 1):
        super().__init__()
        self.heads = int(heads)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.random.default_generator.manual_seed(seed + 100043)
            prior_s = torch.randn(width, state_dim) / math.sqrt(float(state_dim))
            prior_c = torch.randn(width, ctrl_dim) / math.sqrt(float(ctrl_dim))
            prior_ms = torch.randn(width, state_dim) / math.sqrt(float(state_dim))
            prior_mc = torch.randn(width, ctrl_dim) / math.sqrt(float(ctrl_dim))
            readout = torch.randn(heads, width)
            readout -= readout.mean(dim=0, keepdim=True)
            self.register_buffer("prior_s", prior_s)
            self.register_buffer("prior_c", prior_c)
            self.register_buffer("prior_ms", prior_ms)
            self.register_buffer("prior_mc", prior_mc)
            self.register_buffer("prior_readout", readout)
            probe_s = torch.randn(4096, state_dim)
            probe_c = 2.0 * torch.rand(4096, ctrl_dim) - 1.0
            probe = self.forward(probe_s, probe_c)
            self.prior_readout.div_(probe.square().mean().sqrt().clamp_min(1e-12))

    def forward(self, x: torch.Tensor, ctrl: torch.Tensor) -> torch.Tensor:
        """Returns shape (K, N), exact zero-sum across K."""
        mixed = (x @ self.prior_s.T + ctrl @ self.prior_c.T) * (2.0**-0.5) + (x @ self.prior_ms.T) * (
            ctrl @ self.prior_mc.T
        )
        p = torch.tanh(mixed) @ self.prior_readout.T  # (N, K)
        p = p - p.mean(dim=-1, keepdim=True)
        return p.T  # (K, N)


class PackedEnsembleCriticV6(nn.Module):
    """K-head packed TD7 critic supporting fast precomputed state terms for actor/particle evaluation."""

    def __init__(
        self,
        heads: int,
        state_dim: int,
        ctrl_dim: int,
        zs_dim: int = 256,
        hdim: int = 256,
        prior_coef: float = 0.1,
        prior_width: int = 64,
        seed: int = 1,
    ):
        super().__init__()
        self.heads = int(heads)
        self.state_dim = int(state_dim)
        self.ctrl_dim = int(ctrl_dim)
        self.zs_dim = int(zs_dim)
        self.prior_coef = float(prior_coef)
        in0 = state_dim + ctrl_dim
        in1 = 2 * zs_dim + hdim
        self.q0_w = nn.Parameter(torch.empty(heads, in0, hdim))
        self.q0_b = nn.Parameter(torch.empty(heads, 1, hdim))
        self.q1_w = nn.Parameter(torch.empty(heads, in1, hdim))
        self.q1_b = nn.Parameter(torch.empty(heads, 1, hdim))
        self.q2_w = nn.Parameter(torch.empty(heads, hdim, hdim))
        self.q2_b = nn.Parameter(torch.empty(heads, 1, hdim))
        self.q3_w = nn.Parameter(torch.empty(heads, hdim, 1))
        self.q3_b = nn.Parameter(torch.empty(heads, 1, 1))
        for w, b in (
            (self.q0_w, self.q0_b),
            (self.q1_w, self.q1_b),
            (self.q2_w, self.q2_b),
            (self.q3_w, self.q3_b),
        ):
            bound = 1.0 / math.sqrt(float(w.shape[1]))
            with torch.no_grad():
                w.uniform_(-bound, bound)
                b.uniform_(-bound, bound)
        self.prior = BilinearEnsemblePriorV6(heads, state_dim, ctrl_dim, width=prior_width, seed=seed)
        self.register_buffer("td_ms", torch.ones((), dtype=torch.float32))

    def prior_scale(self) -> torch.Tensor:
        return self.prior_coef * self.td_ms.clamp_min(1e-6).sqrt()

    def forward(
        self,
        x: torch.Tensor,
        ctrl: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        *,
        prior_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        xc = torch.cat((x, ctrl), dim=-1).unsqueeze(0).expand(self.heads, -1, -1)
        emb = torch.cat((zsa, zs), dim=-1).unsqueeze(0).expand(self.heads, -1, -1)
        h0 = avg_l1_norm(torch.bmm(xc, self.q0_w) + self.q0_b)
        h1 = F.elu(torch.bmm(torch.cat((h0, emb), dim=-1), self.q1_w) + self.q1_b)
        h2 = F.elu(torch.bmm(h1, self.q2_w) + self.q2_b)
        q = (torch.bmm(h2, self.q3_w) + self.q3_b).squeeze(-1)
        if self.prior_coef > 0.0:
            p = self.prior(x, ctrl) if prior_override is None else prior_override
            q = q + self.prior_scale() * p
        return q

    @torch.no_grad()
    def precompute_state_terms(self, encoder: ActivationSALEEncoder, x: torch.Tensor):
        """Cache state-only projections (zs, zsa1_s, q0_s, q1_zs) reused across draws/alphas/particles."""
        zs = encoder.zs(x)
        zsa1_s = F.linear(zs, encoder.zsa1.weight[:, : self.zs_dim], encoder.zsa1.bias)
        x_k = x.unsqueeze(0).expand(self.heads, -1, -1)
        zs_k = zs.unsqueeze(0).expand(self.heads, -1, -1)
        hdim = self.q0_w.shape[2]
        q0_s = torch.bmm(x_k, self.q0_w[:, : self.state_dim, :]) + self.q0_b
        q1_zs = torch.bmm(zs_k, self.q1_w[:, hdim + self.zs_dim :, :]) + self.q1_b
        return zs, zsa1_s, q0_s, q1_zs

    def forward_from_terms(
        self,
        encoder: ActivationSALEEncoder,
        x: torch.Tensor,
        ctrl: torch.Tensor,
        terms: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        _, zsa1_s, q0_s, q1_zs = terms
        z1 = F.elu(zsa1_s + F.linear(ctrl, encoder.zsa1.weight[:, self.zs_dim :]))
        zsa = encoder.zsa3(F.elu(encoder.zsa2(z1)))
        c_k = ctrl.unsqueeze(0).expand(self.heads, -1, -1)
        zsa_k = zsa.unsqueeze(0).expand(self.heads, -1, -1)
        h0 = avg_l1_norm(q0_s + torch.bmm(c_k, self.q0_w[:, self.state_dim :, :]))
        h1 = F.elu(
            q1_zs
            + torch.bmm(h0, self.q1_w[:, : self.q0_w.shape[2], :])
            + torch.bmm(zsa_k, self.q1_w[:, self.q0_w.shape[2] : self.q0_w.shape[2] + self.zs_dim, :])
        )
        h2 = F.elu(torch.bmm(h1, self.q2_w) + self.q2_b)
        q = (torch.bmm(h2, self.q3_w) + self.q3_b).squeeze(-1)
        if self.prior_coef > 0.0:
            q = q + self.prior_scale() * self.prior(x, ctrl)
        return q


class PerceptronAgentV6(nn.Module):
    """64x64 pure weight-sampled actor with mean mu, K posterior weight particles mu_k, and factored sigma."""

    def __init__(self, envs, args: Args, device: torch.device):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("PerceptronAgentV6 requires a Box action space")
        low = np.asarray(space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(space.high, dtype=np.float32).reshape(-1)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("action bounds must be finite and strictly ordered")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.state_dim = int(np.prod(envs.single_observation_space.shape))
        self.sigma_mode = args.sigma_mode
        self.ensemble_heads = int(args.ensemble_heads)
        self.layout = ActorLayoutV3(self.state_dim, args.actor_hidden_dim, self.action_dim, device)
        self.ctrl_dim = self.action_dim if args.credit_mode == "backprop" else self.layout.act_total_dim

        self.register_buffer("action_low", torch.as_tensor(low.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_high", torch.as_tensor(high.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_mid", 0.5 * (self.action_low + self.action_high))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))

        mu_init, sig_node_init, sig_layer_init = self.layout.init_mu_and_sigma_node(args, device)
        self.register_buffer("mu", mu_init)
        # K posterior weight particles initialized identically at mu
        self.register_buffer("mu_particles", mu_init.unsqueeze(0).repeat(self.ensemble_heads, 1).clone())

        # Mapping from log_sigma_param -> (134,) per-perceptron node indices
        if args.sigma_mode == "per_perceptron":
            p_init = sig_node_init
            param_to_node = torch.arange(self.layout.act_total_dim, dtype=torch.long, device=device)
        elif args.sigma_mode == "pooled8":
            p_init = torch.cat((sig_layer_init[:2], sig_node_init[self.layout.u3_sl]), dim=0)
            param_to_node = torch.tensor(
                [0] * self.layout.hidden_dim
                + [1] * self.layout.hidden_dim
                + [2 + i for i in range(self.action_dim)],
                dtype=torch.long,
                device=device,
            )
        else:
            p_init = sig_layer_init
            param_to_node = self.layout.node_to_layer.clone()

        self.register_buffer("sigma_param_index", param_to_node)
        self.register_buffer("log_sigma_param", p_init.log())
        self.register_buffer("log_sigma_min", (p_init * args.sigma_min_ratio).log())
        self.register_buffer("log_sigma_max", (p_init * args.sigma_max_ratio).log())
        self.register_buffer("sigma_node", sig_node_init.clone())
        self.register_buffer("sigma_full", self.layout.expand_sigma_to_params(sig_node_init).clone())

        self.encoder = ActivationSALEEncoder(
            self.state_dim, self.ctrl_dim, self.layout.act_total_dim, args.zs_dim, args.hidden_dim
        ).to(device)
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(self.encoder).requires_grad_(False)

        self.critic = PackedEnsembleCriticV6(
            args.ensemble_heads,
            self.state_dim,
            self.ctrl_dim,
            args.zs_dim,
            args.hidden_dim,
            args.prior_coef,
            args.prior_width,
            args.seed,
        ).to(device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)

    def expand_log_sigma_to_node(self, lp: torch.Tensor) -> torch.Tensor:
        return lp.exp()[self.sigma_param_index]

    @torch.no_grad()
    def sync_sigma(self):
        self.sigma_node.copy_(self.expand_log_sigma_to_node(self.log_sigma_param))
        self.sigma_full.copy_(self.layout.expand_sigma_to_params(self.sigma_node))

    def q_values(self, x: torch.Tensor, ctrl: torch.Tensor, *, target: bool = False) -> torch.Tensor:
        enc = self.fixed_encoder_target if target else self.fixed_encoder
        crit = self.critic_target if target else self.critic
        zs = enc.zs(x)
        zsa = enc.zsa(zs, ctrl)
        return crit(x, ctrl, zsa, zs)


class PosteriorZeroSyncRolloutEngineV6:
    """Zero-GPU-sync CPU rollout engine supporting episode-persistent weight particles mu_{k_e}."""

    def __init__(self, agent: PerceptronAgentV6, args: Args, device: torch.device):
        self.agent = agent
        self.layout = agent.layout
        self.args = args
        self.device = device
        self.num_envs = args.num_envs
        self.num_steps = args.num_steps
        self.num_heads = agent.ensemble_heads
        self.use_particles = args.particle_mode != "none"
        self.rho = float(args.rho)
        self.innov_scale = math.sqrt(max(0.0, 1.0 - self.rho * self.rho))
        self.rng = np.random.default_rng(args.seed + 101)

        self.obs_mean_np = np.zeros(agent.state_dim, dtype=np.float32)
        self.obs_std_np = np.ones(agent.state_dim, dtype=np.float32)
        self.act_mid_np = agent.action_mid.detach().cpu().numpy()
        self.act_half_np = agent.action_half.detach().cpu().numpy()

        hdim, sdim, adim = self.layout.hidden_dim, agent.state_dim, agent.action_dim
        self.inv_d1 = 1.0 / float(sdim + 1)
        self.inv_d2 = 1.0 / float(hdim + 1)
        self.inv_d3 = 1.0 / float(hdim + 1)

        # Host weight bank of shape (K, ...) for particles (or (1, ...) for mean-only)
        bank_k = self.num_heads if self.use_particles else 1
        self.w1_bank = np.empty((bank_k, hdim, sdim), dtype=np.float32)
        self.b1_bank = np.empty((bank_k, hdim), dtype=np.float32)
        self.w2_bank = np.empty((bank_k, hdim, hdim), dtype=np.float32)
        self.b2_bank = np.empty((bank_k, hdim), dtype=np.float32)
        self.w3_bank = np.empty((bank_k, adim, hdim), dtype=np.float32)
        self.b3_bank = np.empty((bank_k, adim), dtype=np.float32)
        self.sig1_np = np.empty((1, hdim), dtype=np.float32)
        self.sig2_np = np.empty((1, hdim), dtype=np.float32)
        self.sig3_np = np.empty((1, adim), dtype=np.float32)

        # Episode-persistent particle assignment per environment (balanced init, redrawn on episode done)
        if self.use_particles:
            self.env_head = np.arange(self.num_envs, dtype=np.int64) % self.num_heads
        else:
            self.env_head = np.zeros(self.num_envs, dtype=np.int64)

        self._u_host = torch.empty(
            self.num_steps, self.num_envs, self.layout.act_total_dim, dtype=torch.float32, pin_memory=True
        )
        self._a_host = torch.empty(
            self.num_steps, self.num_envs, adim, dtype=torch.float32, pin_memory=True
        )
        self._u_np = self._u_host.numpy()
        self._a_np = self._a_host.numpy()
        self.rollout_u_exec = torch.empty(
            self.num_steps, self.num_envs, self.layout.act_total_dim, dtype=torch.float32, device=device
        )
        self.rollout_a_unit = torch.empty(
            self.num_steps, self.num_envs, adim, dtype=torch.float32, device=device
        )

        # Optional OU state when rho > 0 (on CPU, clean vectorized for 16 envs)
        self.z_env_np = None
        if self.rho > 0.0:
            self.z_env_np = self.rng.standard_normal((self.num_envs, self.layout.param_dim)).astype(np.float32)
            self.mu_bank_flat = np.empty((bank_k, self.layout.param_dim), dtype=np.float32)
            self.sig_full_np = np.empty((self.layout.param_dim,), dtype=np.float32)

        self.refresh_policy_host()

    @torch.no_grad()
    def set_obs_frame(self, mean: np.ndarray, std: np.ndarray):
        self.obs_mean_np[...] = mean
        self.obs_std_np[...] = std

    @torch.no_grad()
    def refresh_policy_host(self):
        mus = self.agent.mu_particles if self.use_particles else self.agent.mu.unsqueeze(0)
        mus_np = mus.detach().cpu().numpy()
        lay = self.layout
        for k in range(mus_np.shape[0]):
            m = mus_np[k]
            self.w1_bank[k] = m[lay.w1_sl].reshape(lay.hidden_dim, lay.state_dim)
            self.b1_bank[k] = m[lay.b1_sl]
            self.w2_bank[k] = m[lay.w2_sl].reshape(lay.hidden_dim, lay.hidden_dim)
            self.b2_bank[k] = m[lay.b2_sl]
            self.w3_bank[k] = m[lay.w3_sl].reshape(lay.action_dim, lay.hidden_dim)
            self.b3_bank[k] = m[lay.b3_sl]
        sn = self.agent.sigma_node.detach().cpu().numpy()
        self.sig1_np[0] = sn[lay.u1_sl]
        self.sig2_np[0] = sn[lay.u2_sl]
        self.sig3_np[0] = sn[lay.u3_sl]
        if self.rho > 0.0:
            self.mu_bank_flat[...] = mus_np
            self.sig_full_np[...] = self.agent.sigma_full.detach().cpu().numpy()

    @torch.no_grad()
    def begin_rollout(self):
        self.refresh_policy_host()

    def _forward_numpy(self, x: np.ndarray, heads: np.ndarray):
        if self.rho == 0.0:
            r1 = np.sqrt((np.sum(x * x, axis=-1, keepdims=True) + 1.0) * self.inv_d1)
            e1 = self.rng.standard_normal((x.shape[0], self.layout.hidden_dim), dtype=np.float32)
            if self.use_particles:
                u1 = np.einsum("eij,ej->ei", self.w1_bank[heads], x) + self.b1_bank[heads] + (self.sig1_np * r1) * e1
            else:
                u1 = x @ self.w1_bank[0].T + self.b1_bank[0] + (self.sig1_np * r1) * e1
            h1 = np.tanh(u1)

            r2 = np.sqrt((np.sum(h1 * h1, axis=-1, keepdims=True) + 1.0) * self.inv_d2)
            e2 = self.rng.standard_normal((x.shape[0], self.layout.hidden_dim), dtype=np.float32)
            if self.use_particles:
                u2 = np.einsum("eij,ej->ei", self.w2_bank[heads], h1) + self.b2_bank[heads] + (self.sig2_np * r2) * e2
            else:
                u2 = h1 @ self.w2_bank[0].T + self.b2_bank[0] + (self.sig2_np * r2) * e2
            h2 = np.tanh(u2)

            r3 = np.sqrt((np.sum(h2 * h2, axis=-1, keepdims=True) + 1.0) * self.inv_d3)
            e3 = self.rng.standard_normal((x.shape[0], self.layout.action_dim), dtype=np.float32)
            if self.use_particles:
                u3 = np.einsum("eij,ej->ei", self.w3_bank[heads], h2) + self.b3_bank[heads] + (self.sig3_np * r3) * e3
            else:
                u3 = h2 @ self.w3_bank[0].T + self.b3_bank[0] + (self.sig3_np * r3) * e3
        else:
            eps = self.rng.standard_normal(self.z_env_np.shape, dtype=np.float32)
            self.z_env_np = self.rho * self.z_env_np + self.innov_scale * eps
            theta = self.mu_bank_flat[heads] + self.sig_full_np[None, :] * self.z_env_np
            lay = self.layout
            n = x.shape[0]
            w1 = theta[:, lay.w1_sl].reshape(n, lay.hidden_dim, lay.state_dim)
            b1 = theta[:, lay.b1_sl]
            w2 = theta[:, lay.w2_sl].reshape(n, lay.hidden_dim, lay.hidden_dim)
            b2 = theta[:, lay.b2_sl]
            w3 = theta[:, lay.w3_sl].reshape(n, lay.action_dim, lay.hidden_dim)
            b3 = theta[:, lay.b3_sl]
            u1 = np.einsum("eij,ej->ei", w1, x) + b1
            h1 = np.tanh(u1)
            u2 = np.einsum("eij,ej->ei", w2, h1) + b2
            h2 = np.tanh(u2)
            u3 = np.einsum("eij,ej->ei", w3, h2) + b3
        a_unit = np.tanh(u3)
        return u1, u2, u3, a_unit

    def step_act(self, step: int, raw_obs_np: np.ndarray, prev_done_np: np.ndarray) -> np.ndarray:
        # Redraw episode-persistent posterior head index & OU state on ANY episode boundary (term or trunc)
        done_idx = np.flatnonzero(prev_done_np > 0.5)
        if done_idx.size > 0:
            if self.use_particles:
                self.env_head[done_idx] = self.rng.integers(0, self.num_heads, size=done_idx.size)
            if self.rho > 0.0:
                self.z_env_np[done_idx] = self.rng.standard_normal(
                    (done_idx.size, self.layout.param_dim), dtype=np.float32
                )
        x = np.clip((raw_obs_np - self.obs_mean_np) / self.obs_std_np, -10.0, 10.0).astype(np.float32, copy=False)
        u1, u2, u3, a_unit = self._forward_numpy(x, self.env_head)
        lay = self.layout
        self._u_np[step, :, lay.u1_sl] = u1
        self._u_np[step, :, lay.u2_sl] = u2
        self._u_np[step, :, lay.u3_sl] = u3
        self._a_np[step] = a_unit
        a_env = self.act_mid_np + self.act_half_np * a_unit
        if not np.isfinite(a_env).all():
            raise FloatingPointError("weight-sampled actor produced nonfinite actions")
        return a_env.reshape((self.num_envs,) + self.agent.action_shape).copy()

    def act_warmup(self, norm_obs_np: np.ndarray) -> np.ndarray:
        x = np.asarray(norm_obs_np, dtype=np.float32)
        _, _, _, a_unit = self._forward_numpy(x, self.env_head)
        a_env = self.act_mid_np + self.act_half_np * a_unit
        if not np.isfinite(a_env).all():
            raise FloatingPointError("warmup actor produced nonfinite actions")
        return a_env.reshape((self.num_envs,) + self.agent.action_shape)

    @torch.no_grad()
    def upload_rollout(self):
        self.rollout_u_exec.copy_(self._u_host, non_blocking=self.args.non_blocking_transfers)
        self.rollout_a_unit.copy_(self._a_host, non_blocking=self.args.non_blocking_transfers)


class RobustRecencyLAPBufferV6:
    """Short-window on-policy batch-history GPU buffer with robust k=0 priority init (q_sale_hist_v1)."""

    def __init__(
        self,
        history_span: int,
        num_steps: int,
        num_envs: int,
        history_decay: float,
        state_dim: int,
        act_total_dim: int,
        action_dim: int,
        device: torch.device,
    ):
        self.history_span = int(history_span)
        self.num_steps = int(num_steps)
        self.num_envs = int(num_envs)
        self.batch_size = self.num_steps * self.num_envs
        self.history_decay = float(history_decay)
        self.capacity = self.history_span * self.batch_size
        self.device = device

        self.raw_obs = torch.zeros(self.capacity, state_dim, dtype=torch.float32, device=device)
        self.raw_next = torch.zeros(self.capacity, state_dim, dtype=torch.float32, device=device)
        self.u_exec = torch.zeros(self.capacity, act_total_dim, dtype=torch.float32, device=device)
        self.a_unit = torch.zeros(self.capacity, action_dim, dtype=torch.float32, device=device)
        self.raw_rew = torch.zeros(self.capacity, 1, dtype=torch.float32, device=device)
        self.term = torch.zeros(self.capacity, 1, dtype=torch.float32, device=device)
        self.trunc = torch.zeros(self.capacity, 1, dtype=torch.float32, device=device)

        self.raw_priority = torch.zeros(self.capacity, dtype=torch.float32, device=device)
        self.recency_weight = torch.zeros(self.capacity, dtype=torch.float32, device=device)
        self.eff_priority = torch.zeros(self.capacity, dtype=torch.float32, device=device)
        self.last = torch.zeros((), dtype=torch.long, device=device)

        self.slot_ptr = 0
        self.last_slot_start = 0
        self.valid_slots = 0
        self.size = 0

    @torch.no_grad()
    def add_rollout(
        self,
        raw_obs: torch.Tensor,
        raw_next: torch.Tensor,
        u_exec: torch.Tensor,
        a_unit: torch.Tensor,
        raw_rew: torch.Tensor,
        term: torch.Tensor,
        trunc: torch.Tensor,
    ):
        slot = self.slot_ptr
        s0 = slot * self.batch_size
        s1 = s0 + self.batch_size
        self.raw_obs[s0:s1].copy_(raw_obs.reshape(self.batch_size, -1))
        self.raw_next[s0:s1].copy_(raw_next.reshape(self.batch_size, -1))
        self.u_exec[s0:s1].copy_(u_exec.reshape(self.batch_size, -1))
        self.a_unit[s0:s1].copy_(a_unit.reshape(self.batch_size, -1))
        self.raw_rew[s0:s1].copy_(raw_rew.reshape(self.batch_size, 1))
        self.term[s0:s1].copy_(term.reshape(self.batch_size, 1))
        self.trunc[s0:s1].copy_(trunc.reshape(self.batch_size, 1))

        if self.size > 0:
            prev_p = self.raw_priority[self.last_slot_start : self.last_slot_start + self.batch_size]
            init_p = torch.minimum(prev_p.max(), 2.5 * prev_p.mean()).clamp_min(1.0)
            self.recency_weight[: self.size].mul_(self.history_decay)
        else:
            init_p = torch.ones((), dtype=torch.float32, device=self.device)
        self.raw_priority[s0:s1].fill_(init_p)
        self.recency_weight[s0:s1].fill_(1.0)

        self.last_slot_start = s0
        self.slot_ptr = (self.slot_ptr + 1) % self.history_span
        self.valid_slots = min(self.valid_slots + 1, self.history_span)
        self.size = self.valid_slots * self.batch_size
        self.eff_priority[: self.size].copy_(self.raw_priority[: self.size] * self.recency_weight[: self.size])
        if self.size < self.capacity:
            self.eff_priority[self.size :].zero_()
        self.last.fill_(self.size - 1)

    def sample(self, count: int) -> torch.Tensor:
        cumulative = self.eff_priority.cumsum(0)
        total = cumulative.gather(0, self.last.unsqueeze(0)).squeeze(0).clamp_min(1e-12)
        indices = torch.searchsorted(cumulative, torch.rand(count, device=self.device) * total, right=True)
        return torch.minimum(indices, self.last)

    def update_priorities(self, indices: torch.Tensor, raw_priorities: torch.Tensor):
        self.raw_priority.scatter_reduce_(0, indices, raw_priorities, reduce="amax", include_self=False)
        eff = self.raw_priority.index_select(0, indices) * self.recency_weight.index_select(0, indices)
        self.eff_priority.index_copy_(0, indices, eff)


# =============================================================================
# Induced Action-Space Geometry: u_3(x) ~ N(u_bar_3(x; mu), Sigma_{u3}(x; mu, sigma))
# =============================================================================
def compute_induced_action_law(
    layout: ActorLayoutV3,
    x: torch.Tensor,
    mu: torch.Tensor,
    sigma_node: torch.Tensor,
    *,
    kl_jitter: float = 1e-6,
    need_factors: bool = False,
):
    """Compute exact linearized induced Gaussian (u3_mean, Sigma_u3) in FP32 with optional Jacobians."""
    w1, b1, w2, b2, w3, b3 = layout.split_mu(mu)
    u1 = F.linear(x, w1, b1)
    h1 = torch.tanh(u1)
    u2 = F.linear(h1, w2, b2)
    h2 = torch.tanh(u2)
    u3 = F.linear(h2, w3, b3)

    dh1 = 1.0 - h1.square()
    dh2 = 1.0 - h2.square()
    r1 = layout.r_scale(x, 0)
    r2 = layout.r_scale(h1, 1)
    r3 = layout.r_scale(h2, 2)

    n = x.shape[0]
    adim = layout.action_dim
    j32 = w3.unsqueeze(0) * dh2.unsqueeze(1)  # (N, d_a, H)
    j31 = torch.bmm(j32, w2.unsqueeze(0).expand(n, -1, -1)) * dh1.unsqueeze(1)  # (N, d_a, H)
    s1 = (sigma_node[layout.u1_sl].unsqueeze(0) * r1).unsqueeze(1)  # (N, 1, H)
    s2 = (sigma_node[layout.u2_sl].unsqueeze(0) * r2).unsqueeze(1)  # (N, 1, H)
    v3 = (sigma_node[layout.u3_sl].unsqueeze(0) * r3).square()  # (N, d_a)

    j1_s = j31 * s1
    j2_s = j32 * s2
    sig = torch.bmm(j1_s, j1_s.transpose(1, 2)) + torch.bmm(j2_s, j2_s.transpose(1, 2)) + torch.diag_embed(v3)
    if kl_jitter > 0.0:
        sig = sig + kl_jitter * torch.eye(adim, dtype=sig.dtype, device=sig.device).unsqueeze(0)
    if not need_factors:
        return u3, sig
    j3_s = torch.diag_embed(sigma_node[layout.u3_sl].unsqueeze(0) * r3)
    J_s = torch.cat((j1_s, j2_s, j3_s), dim=-1)  # (N, d_a, 134)
    return u3, sig, (h1, h2, dh1, dh2, j31, j32, J_s)


def exact_gaussian_kl_fp64(
    u_old: torch.Tensor,
    sig_old: torch.Tensor,
    u_new: torch.Tensor,
    sig_new: torch.Tensor,
    *,
    jitter: float = 1e-6,
) -> torch.Tensor:
    """Exact diffeomorphism-invariant KL(N(u_old, sig_old) || N(u_new, sig_new)) in FP64 (zero cancellation)."""
    d = u_old.shape[-1]
    eye = torch.eye(d, dtype=torch.float64, device=u_old.device).unsqueeze(0)
    s_o = sig_old.double() + jitter * eye
    s_n = sig_new.double() + jitter * eye
    du = (u_new - u_old).double()
    L_o = torch.linalg.cholesky(s_o)
    L_n = torch.linalg.cholesky(s_n)
    # mean term: du^T S_n^{-1} du = ||L_n^{-1} du||^2
    w_mean = torch.linalg.solve_triangular(L_n, du.unsqueeze(-1), upper=False).squeeze(-1)
    term_mean = w_mean.square().sum(dim=-1)
    # trace term: Tr(S_n^{-1} S_o) = ||L_n^{-1} L_o||_F^2
    W_cov = torch.linalg.solve_triangular(L_n, L_o, upper=False)
    term_tr = W_cov.square().sum(dim=(-2, -1))
    # logdet term: 2 * sum(log diag(L_n) - log diag(L_o))
    logdet_diff = 2.0 * (
        torch.diagonal(L_n, dim1=-2, dim2=-1).log().sum(dim=-1)
        - torch.diagonal(L_o, dim1=-2, dim2=-1).log().sum(dim=-1)
    )
    kl = 0.5 * (term_mean + term_tr - float(d) + logdet_diff)
    return kl.clamp_min(0.0).mean()


class KalmanHindsightTrustV6:
    """Real QSD Kalman/EM hindsight trust radius + ens_pess beta + calibrated posterior span c_cal."""

    def __init__(self, args: Args):
        self.args = args
        self.adapt = bool(args.trust_adapt)
        self.delta_kl = float(args.actor_kl_target)
        self.probes = ([], [], [], [])  # z1, z2, r1, rh
        self.kf_state = None
        self.pending = None
        self.ratio_ema = 0.0
        self.ratio_weight = 0.0
        self.a2_ema = 0.0
        self.a2_weight = 0.0
        self.slope = 1.0
        self.pess_updates = 0
        self.ccal_num = 0.0
        self.ccal_den = 0.0
        self.ccal_raw = 1.0
        self.last_z1 = 1.0
        self.last_a = 1.0
        self.last_g_real = 0.0
        self.last_g_hat = 0.0

    @property
    def c_cal(self) -> float:
        if self.pess_updates < self.args.ccal_warmup_updates:
            return 1.0
        return min(max(self.ccal_raw, 0.0), self.args.ccal_max)

    def pessimism(self) -> tuple[float, float]:
        if self.pess_updates < 2 or self.ratio_weight <= 0.0:
            return 0.0, 0.0
        ratio = self.ratio_ema / self.ratio_weight
        beta = max(0.0, 1.0 - self.slope) / max(ratio, 1e-6) if ratio > 0.0 else 0.0
        return min(beta, self.args.pess_beta_max), 1.0

    @torch.no_grad()
    def record(
        self,
        raw_obs: torch.Tensor,
        mu_old: torch.Tensor,
        mu_half: torch.Tensor,
        mu_new: torch.Tensor,
        sig_old: torch.Tensor,
        sig_half: torch.Tensor,
        sig_new: torch.Tensor,
        e_half: float,
        e_full: float,
        g_hat: float,
        eps_probe: torch.Tensor,
        predicted_heads: torch.Tensor,
    ):
        """predicted_heads: (K, N) step-time per-head CRN gains of the accepted mean move."""
        if not (math.isfinite(g_hat) and g_hat > 0.0 and math.isfinite(e_full) and e_full > 1.5 * e_half > 0.0):
            return
        self.pending = (
            raw_obs.detach().clone(),
            mu_old.detach().clone(),
            mu_half.detach().clone(),
            mu_new.detach().clone(),
            sig_old.detach().clone(),
            sig_half.detach().clone(),
            sig_new.detach().clone(),
            float(e_half),
            float(e_full),
            float(g_hat),
            eps_probe.detach().clone(),
            predicted_heads.detach().clone(),
        )

    @torch.no_grad()
    def update(self, eval_heads_fn, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        if self.pending is None:
            return
        (
            raw_obs,
            mu_old,
            mu_half,
            mu_new,
            sig_old,
            sig_half,
            sig_new,
            e_half,
            e_full,
            g_hat,
            eps_probe,
            predicted_heads,
        ) = self.pending
        self.pending = None

        x = ((raw_obs - obs_mean) / obs_std).clamp(-10.0, 10.0)
        q_old = eval_heads_fn(x, mu_old, sig_old, eps_probe)
        q_half = eval_heads_fn(x, mu_half, sig_half, eps_probe)
        q_new = eval_heads_fn(x, mu_new, sig_new, eps_probe)

        d_half = q_half - q_old  # (K, N)
        d_full = q_new - q_old  # (K, N)
        g_half = float(d_half.mean())
        g_full = float(d_full.mean())
        sigma_delta = float(d_full.double().var(dim=0, unbiased=True).mean().sqrt())

        delta = predicted_heads.double().mean(dim=0) - d_full.double().mean(dim=0)
        ccal_num = float((delta - delta.mean()).square().mean().sqrt())
        ccal_den = float(predicted_heads.double().var(dim=0, unbiased=True).mean().sqrt())

        if not (math.isfinite(g_half) and math.isfinite(g_full) and math.isfinite(sigma_delta)):
            return

        r1, rh = math.sqrt(e_full), math.sqrt(e_half)
        z1 = g_full / g_hat
        z2 = (r1 / rh) * (g_half / g_hat)
        # Guard extreme noise outliers before entering Kalman EM
        z1_c = max(-2.0, min(4.0, z1))
        z2_c = max(-2.0, min(4.0, z2))
        for hist, val in zip(self.probes, (z1_c, z2_c, r1, rh)):
            hist.append(val)

        state = {} if self.kf_state is None else self.kf_state
        state["eps"] = self.delta_kl
        target, self.kf_state = probe_trust_step(
            *map(np.asarray, self.probes),
            state,
            eps_min=self.args.trust_min_kl,
            eps_max=self.args.trust_max_kl,
            growth=self.args.trust_growth,
            eps_init=self.args.actor_kl_target,
        )
        if self.adapt:
            self.delta_kl = float(target)

        decay = self.args.trust_ema
        a_t = g_hat / max(r1, 1e-8)
        if math.isfinite(ccal_num) and math.isfinite(ccal_den) and a_t > 1e-8:
            self.ccal_num = decay * self.ccal_num + (1.0 - decay) * (ccal_num / a_t)
            self.ccal_den = decay * self.ccal_den + (1.0 - decay) * (ccal_den / a_t)
            if self.ccal_den > 1e-12:
                self.ccal_raw = self.ccal_num / self.ccal_den

        a_two_point = (r1 * z2_c - rh * z1_c) / max(r1 - rh, 1e-8)
        self.a2_ema = decay * self.a2_ema + (1.0 - decay) * a_two_point
        self.a2_weight = decay * self.a2_weight + (1.0 - decay)
        self.slope = float(self.kf_state["mu"][0]) if self.adapt else (self.a2_ema / self.a2_weight)

        ratio = sigma_delta / g_hat
        if math.isfinite(ratio):
            self.ratio_ema = decay * self.ratio_ema + (1.0 - decay) * ratio
            self.ratio_weight = decay * self.ratio_weight + (1.0 - decay)

        self.pess_updates += 1
        self.last_z1 = z1_c
        self.last_a = self.slope
        self.last_g_real = g_full
        self.last_g_hat = g_hat


class QSDPerceptronCriticTrainerV6:
    """Captured K=8 QSD + ActivationSALE critic (TD(0) default, optional Peng Q(lambda))."""

    metric_names = (
        "encoder_loss",
        "sale_loss",
        "act_pred_loss",
        "critic_loss",
        "q_mean",
        "q_std",
        "ens_sigma",
        "target_mean",
        "absolute_td",
        "priority_floor_fraction",
        "target_clip_fraction",
        "td_ms",
    )

    def __init__(self, agent: PerceptronAgentV6, buffer: RobustRecencyLAPBufferV6, args: Args, device: torch.device):
        self.agent = agent
        self.buffer = buffer
        self.args = args
        self.device = device
        self.cap = buffer.capacity

        self.enc_optimizer = torch.optim.Adam(agent.encoder.parameters(), lr=args.encoder_lr, eps=1e-8, fused=True)
        self.crit_optimizer = torch.optim.Adam(agent.critic.parameters(), lr=args.critic_lr, eps=1e-8, fused=True)

        self.obs_mean = torch.zeros(agent.state_dim, dtype=torch.float32, device=device)
        self.obs_std = torch.ones(agent.state_dim, dtype=torch.float32, device=device)
        self.min_target = torch.zeros((), dtype=torch.float32, device=device)
        self.max_target = torch.zeros((), dtype=torch.float32, device=device)
        self.running_min = torch.full((), 1e8, dtype=torch.float32, device=device)
        self.running_max = torch.full((), -1e8, dtype=torch.float32, device=device)

        self.cached_x = torch.zeros(self.cap, agent.state_dim, dtype=torch.float32, device=device)
        self.cached_x_next = torch.zeros(self.cap, agent.state_dim, dtype=torch.float32, device=device)
        self.cached_ctrl = torch.zeros(self.cap, agent.ctrl_dim, dtype=torch.float32, device=device)
        self.cached_u_bar = torch.zeros(self.cap, agent.layout.act_total_dim, dtype=torch.float32, device=device)
        self.cached_u_bar_next = torch.zeros(self.cap, agent.layout.act_total_dim, dtype=torch.float32, device=device)
        self.cached_zs = torch.zeros(self.cap, args.zs_dim, dtype=torch.float32, device=device)
        self.cached_zsa = torch.zeros(self.cap, args.zs_dim, dtype=torch.float32, device=device)
        self.cached_prior = torch.zeros(args.ensemble_heads, self.cap, dtype=torch.float32, device=device)
        self.cached_targets = torch.zeros(self.cap, dtype=torch.float32, device=device)
        self.cached_clip_frac = torch.zeros((), dtype=torch.float32, device=device)
        self.cached_trace_mean = torch.zeros((), dtype=torch.float32, device=device)

        self.block_metrics = torch.zeros(len(self.metric_names), dtype=torch.float32, device=device)
        self.pess_beta = 0.0
        self.pess_gate = 0.0
        self.updates = 0
        self.sampled_examples = 0
        self.target_version = 0
        self.block_graph = None
        self.replay_window = ReplayWindow(depth=2)
        self.enc_loss_fn = graph_compile(self._encoder_loss) if args.compile else self._encoder_loss
        self.crit_loss_fn = graph_compile(self._critic_loss) if args.compile else self._critic_loss

    @torch.no_grad()
    def set_obs_frame(self, mean: np.ndarray, std: np.ndarray):
        self.obs_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.device))
        self.obs_std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.device))

    @torch.no_grad()
    def set_pessimism(self, beta: float, gate: float):
        self.pess_beta = float(beta)
        self.pess_gate = float(gate)

    @torch.no_grad()
    def hard_update(self):
        self.agent.critic_target.load_state_dict(self.agent.critic.state_dict())
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.agent.fixed_encoder.load_state_dict(self.agent.encoder.state_dict())
        if float(self.running_min) < float(self.running_max):
            self.min_target.copy_(self.running_min)
            self.max_target.copy_(self.running_max)
        self.target_version += 1

    @torch.no_grad()
    def refresh_cache_and_targets(self):
        buf = self.buffer
        agent = self.agent
        args = self.args
        size = buf.size
        chunk = buf.batch_size

        one_step_targets = torch.empty(size, dtype=torch.float32, device=self.device)
        next_values = torch.empty(size, dtype=torch.float32, device=self.device)
        clip_acc = 0.0
        num_chunks = 0

        for s0 in range(0, size, chunk):
            s1 = min(s0 + chunk, size)
            n = s1 - s0
            x = ((buf.raw_obs[s0:s1] - self.obs_mean) / self.obs_std).clamp(-10.0, 10.0)
            x_next = ((buf.raw_next[s0:s1] - self.obs_mean) / self.obs_std).clamp(-10.0, 10.0)
            self.cached_x[s0:s1].copy_(x)
            self.cached_x_next[s0:s1].copy_(x_next)

            u_bar, _, _, _ = agent.layout.forward_mean_preacts(x, agent.mu)
            u_bar_next, _, _, _ = agent.layout.forward_mean_preacts(x_next, agent.mu)
            self.cached_u_bar[s0:s1].copy_(u_bar)
            self.cached_u_bar_next[s0:s1].copy_(u_bar_next)

            if args.credit_mode == "backprop":
                ctrl = buf.a_unit[s0:s1]
            else:
                ctrl = agent.layout.reconstruct_e_node(x, buf.u_exec[s0:s1], agent.mu, agent.sigma_node)
            self.cached_ctrl[s0:s1].copy_(ctrl)

            zs_f = agent.fixed_encoder.zs(x)
            zsa_f = agent.fixed_encoder.zsa(zs_f, ctrl)
            self.cached_zs[s0:s1].copy_(zs_f)
            self.cached_zsa[s0:s1].copy_(zsa_f)
            self.cached_prior[:, s0:s1].copy_(agent.critic.prior(x, ctrl))

            # Bootstrap target V(s') under the MEAN policy mu using precomputed target state terms
            t_terms = agent.critic_target.precompute_state_terms(agent.fixed_encoder_target, x_next)
            n_pairs = max(1, args.next_policy_samples // 2)
            v_sum = torch.zeros(n, dtype=torch.float32, device=self.device)
            for _ in range(n_pairs):
                eps = torch.randn(n, agent.layout.act_total_dim, dtype=torch.float32, device=self.device)
                for sign in (1.0, -1.0):
                    e_cur = sign * eps
                    if args.credit_mode == "backprop":
                        a_next, _, _, _ = agent.layout.forward_local_reparam(x_next, agent.mu, agent.sigma_node, e_cur)
                        c_next = a_next
                    else:
                        c_next = e_cur
                    q_next = agent.critic_target.forward_from_terms(agent.fixed_encoder_target, x_next, c_next, t_terms)
                    twin_min = q_next[:2].amin(dim=0)
                    ens_val = q_next.mean(dim=0) - self.pess_beta * q_next.std(dim=0, unbiased=True)
                    v_sum.add_(torch.lerp(twin_min, ens_val, self.pess_gate))
            v_next = v_sum / float(2 * n_pairs)

            if args.target_range:
                clipped = v_next.clamp(self.min_target, self.max_target)
                clip_acc += float((clipped != v_next).float().mean())
            else:
                clipped = v_next
            num_chunks += 1
            rew = buf.raw_rew[s0:s1, 0]
            alive = 1.0 - buf.term[s0:s1, 0]
            one_step_targets[s0:s1].copy_(rew + args.gamma * alive * clipped)
            next_values[s0:s1].copy_(clipped)

        self.cached_clip_frac.fill_(clip_acc / max(1, num_chunks))

        if args.trace_lambda > 0.0:
            n_slots = size // buf.batch_size
            t_len, n_envs = args.num_steps, args.num_envs
            term_3d = buf.term[:size].view(n_slots, t_len, n_envs)
            trunc_3d = buf.trunc[:size].view(n_slots, t_len, n_envs)
            cont = 1.0 - torch.maximum(term_3d, trunc_3d)
            cont[:, -1, :] = 0.0
            trace_w = args.trace_lambda * cont
            self.cached_trace_mean.copy_(trace_w.mean())

            lanes = lambda t: t.view(n_slots, t_len, n_envs).transpose(0, 1).reshape(t_len, n_slots * n_envs)  # noqa: E731
            t_one = lanes(one_step_targets)
            v_next_l = lanes(next_values)
            w_l = args.gamma * lanes(trace_w)
            delta_corr = w_l * (t_one.roll(-1, dims=0) - v_next_l)
            correction = solve_backward(delta_corr, w_l)
            corr_flat = correction.view(t_len, n_slots, n_envs).transpose(0, 1).reshape(size)
            targets = one_step_targets + corr_flat
        else:
            self.cached_trace_mean.zero_()
            targets = one_step_targets

        self.cached_targets[:size].copy_(targets)
        torch.minimum(self.running_min, targets.min(), out=self.running_min)
        torch.maximum(self.running_max, targets.max(), out=self.running_max)

    def _encoder_loss(self, x, ctrl, x_next, u_bar, u_bar_next):
        with torch.no_grad():
            target_zs = self.agent.encoder.zs(x_next)
        zs = self.agent.encoder.zs(x)
        zsa = self.agent.encoder.zsa(zs, ctrl)
        sale_loss = F.mse_loss(zsa, target_zs)
        if self.args.act_pred_coef > 0.0:
            pred_u = u_bar + self.agent.encoder.pred_du(zsa)
            act_loss = F.mse_loss(pred_u, u_bar_next)
            total = sale_loss + self.args.act_pred_coef * act_loss
        else:
            act_loss = torch.zeros((), dtype=torch.float32, device=x.device)
            total = sale_loss
        return total, sale_loss.detach(), act_loss.detach()

    def _critic_loss(self, x, ctrl, zsa, zs, prior, targets):
        q = self.agent.critic(x, ctrl, zsa, zs, prior_override=prior)
        td = (q - targets.unsqueeze(0)).abs()
        loss = lap_huber_per_sample(td, self.args.min_priority)
        return loss, td.detach(), q.detach()

    def _single_step(self):
        idx = self.buffer.sample(self.args.critic_batch_size)
        x = self.cached_x.index_select(0, idx)
        x_next = self.cached_x_next.index_select(0, idx)
        ctrl = self.cached_ctrl.index_select(0, idx)
        u_bar = self.cached_u_bar.index_select(0, idx)
        u_bar_next = self.cached_u_bar_next.index_select(0, idx)
        zs = self.cached_zs.index_select(0, idx)
        zsa = self.cached_zsa.index_select(0, idx)
        prior = self.cached_prior.index_select(1, idx)
        targets = self.cached_targets.index_select(0, idx)

        self.enc_optimizer.zero_grad(set_to_none=False)
        enc_loss, sale_loss, act_loss = self.enc_loss_fn(x, ctrl, x_next, u_bar, u_bar_next)
        enc_loss.backward()
        self.enc_optimizer.step()

        self.crit_optimizer.zero_grad(set_to_none=False)
        crit_loss, td, q = self.crit_loss_fn(x, ctrl, zsa, zs, prior, targets)
        crit_loss.backward()
        self.crit_optimizer.step()

        with torch.no_grad():
            abs_td_twin = td[:2].amax(dim=0)
            raw_p = abs_td_twin.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
            self.buffer.update_priorities(idx, raw_p)
            self.agent.critic.td_ms.mul_(0.995).add_(td.square().mean(), alpha=0.005)
            q_bar = q.mean(dim=0)
            step_m = torch.stack(
                (
                    enc_loss.detach(),
                    sale_loss,
                    act_loss,
                    crit_loss.detach(),
                    q_bar.mean(),
                    q_bar.std(unbiased=False),
                    q.std(dim=0, unbiased=True).mean(),
                    targets.mean(),
                    td.mean(),
                    (abs_td_twin <= self.args.min_priority).float().mean(),
                    self.cached_clip_frac,
                    self.agent.critic.td_ms,
                )
            )
            self.block_metrics.add_(step_m)

    def _block_step(self):
        self.block_metrics.zero_()
        for _ in range(self.args.critic_graph_block_size):
            self._single_step()
        self.block_metrics.div_(float(self.args.critic_graph_block_size))

    def capture(self):
        self.block_graph = capture_steps(
            [self._block_step],
            optimizers=[self.enc_optimizer, self.crit_optimizer],
            state_tensors=[
                self.buffer.raw_priority,
                self.buffer.eff_priority,
                self.agent.critic.td_ms,
                self.block_metrics,
            ],
        )[0]

    def train_round(self, round_updates: int) -> tuple[torch.Tensor, int]:
        blk = self.args.critic_graph_block_size
        seg_updates = max(blk, self.args.target_update_samples // self.args.critic_batch_size)
        num_segments = max(1, round_updates // seg_updates)
        blocks_per_seg = max(1, (round_updates // num_segments) // blk)

        metrics_acc = torch.zeros_like(self.block_metrics)
        total_blocks = 0
        for _ in range(num_segments):
            if self.updates > 0:
                self.hard_update()
            self.refresh_cache_and_targets()
            if self.block_graph is None:
                self.capture()
            for _ in range(blocks_per_seg):
                self.replay_window.replay(self.block_graph)
                metrics_acc.add_(self.block_metrics)
                self.updates += blk
                self.sampled_examples += blk * self.args.critic_batch_size
                total_blocks += 1
        return metrics_acc / float(max(1, total_blocks)), total_blocks * blk


class ActionFisherOperatorV6:
    """Exact Induced Action-Space Fisher F_act(mu) + Martens-Grosse K-FAC Preconditioner (IEEE FP32 + FP64 CG)."""

    def __init__(
        self,
        layout: ActorLayoutV3,
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma_node: torch.Tensor,
        *,
        rel_damp: float = 1e-3,
        kl_jitter: float = 1e-6,
    ):
        self.layout = layout
        self.x = x
        self.n = x.shape[0]
        self.device = x.device
        with torch.no_grad(), exact_fp32_matmul():
            w1, b1, w2, b2, w3, b3 = layout.split_mu(mu)
            self.w2 = w2
            self.w3 = w3
            u3, sig, (h1, h2, dh1, dh2, j31, j32, J_s) = compute_induced_action_law(
                layout, x, mu, sigma_node, kl_jitter=kl_jitter, need_factors=True
            )
            self.u3 = u3
            self.sig = sig
            self.h1 = h1
            self.h2 = h2
            self.dh1 = dh1
            self.dh2 = dh2
            self.J_s = J_s

            # Exact FP64 Cholesky inverse of Sigma_{u3}(x) -> cast to exact FP32 for fast FVP
            L_sig64 = torch.linalg.cholesky(sig.double())
            eye_a = torch.eye(layout.action_dim, dtype=torch.float64, device=self.device).unsqueeze(0).expand(self.n, -1, -1)
            self.sig_inv = torch.cholesky_solve(eye_a, L_sig64).float()
            self.L_sig32 = L_sig64.float()

            # Build K-FAC preconditioner M_l = (b_l + sqrt(d)*pi_l) (x) (A_l + sqrt(d)/pi_l * I)
            ones = torch.ones(self.n, 1, dtype=torch.float32, device=self.device)
            A_mats = []
            for h in (x, h1, h2):
                h_aug = torch.cat((h, ones), dim=-1)
                A_mats.append((h_aug.T @ h_aug) / float(self.n))
            # Exact per-neuron output metric diagonal b_{l,i} = E_x[ j_{l,i}^T Sigma^{-1} j_{l,i} ]
            b3 = torch.diagonal(self.sig_inv, dim1=1, dim2=2).mean(dim=0)  # (d_a,)
            j32_t = j32.transpose(1, 2)  # (N, H, d_a)
            b2 = (torch.bmm(j32_t, self.sig_inv) * j32_t).sum(dim=-1).mean(dim=0)
            j31_t = j31.transpose(1, 2)
            b1 = (torch.bmm(j31_t, self.sig_inv) * j31_t).sum(dim=-1).mean(dim=0)
            b_diags = (b1, b2, b3)

            # Exact trace estimate of F_act for scale-invariant damping: tr_F = sum_l tr(G_l) * tr(A_l) / d_out?
            # Actually exact trace of F_act = sum_l E_x[ ||h_aug||^2 * sum_i (j_{l,i}^T Sig^{-1} j_{l,i}) ]!
            tr_F = sum(float(b.sum()) * float(A.trace()) for b, A in zip(b_diags, A_mats))
            self.damp = max(1e-6, rel_damp * (tr_F / float(layout.param_dim)))

            self.A_chols = []
            self.b_reg = []
            sqrt_d = math.sqrt(self.damp)
            for A, b in zip(A_mats, b_diags):
                mean_a = float(A.trace()) / float(A.shape[0])
                mean_b = float(b.mean())
                pi_l = math.sqrt(max(mean_b, 1e-12) / max(mean_a, 1e-12))
                d_a_reg = sqrt_d / max(pi_l, 1e-6)
                d_b_reg = sqrt_d * pi_l
                A_reg = A.double() + d_a_reg * torch.eye(A.shape[0], dtype=torch.float64, device=self.device)
                self.A_chols.append(torch.linalg.cholesky(A_reg))
                self.b_reg.append(b.double() + d_b_reg)

    @torch.no_grad()
    def fvp_batch(self, V: torch.Tensor, *, include_damp: bool = True) -> torch.Tensor:
        """Batched Fisher-vector product for V of shape (P, M) in FP64 using exact non-TF32 FP32 matmuls."""
        M = V.shape[1]
        lay = self.layout
        # Scale each column by max|v| for full FP32 dynamic range
        scales = V.abs().amax(dim=0, keepdim=True).clamp_min(1e-30)
        U32 = (V / scales).float()
        out = torch.empty_like(V)
        inv_n = 1.0 / float(self.n)
        with exact_fp32_matmul():
            # Vectorize across M columns using batched einsum/matmul
            hdim, sdim, adim = lay.hidden_dim, lay.state_dim, lay.action_dim
            vw1 = U32[lay.w1_sl].T.view(M, hdim, sdim)
            vb1 = U32[lay.b1_sl].T.view(M, 1, hdim)
            vw2 = U32[lay.w2_sl].T.view(M, hdim, hdim)
            vb2 = U32[lay.b2_sl].T.view(M, 1, hdim)
            vw3 = U32[lay.w3_sl].T.view(M, adim, hdim)
            vb3 = U32[lay.b3_sl].T.view(M, 1, adim)

            # Forward JVP: (M, N, *)
            du1 = torch.einsum("nd,mhd->mnh", self.x, vw1) + vb1
            dh1_v = du1 * self.dh1.unsqueeze(0)
            du2 = torch.einsum("nh,mkh->mnk", self.h1, vw2) + vb2 + F.linear(dh1_v, self.w2)
            dh2_v = du2 * self.dh2.unsqueeze(0)
            du3 = torch.einsum("nh,mah->mna", self.h2, vw3) + vb3 + F.linear(dh2_v, self.w3)

            # Action-space metric multiply: g3[m, n, :] = Sig_inv[n] @ du3[m, n, :] / N
            g3 = torch.einsum("nab,mnb->mna", self.sig_inv, du3) * inv_n

            # Reverse VJP with chunked FP64 accumulation (matching qsd_fast_ens_speed_v1 precision!)
            n_chunks = 8 if (self.n >= 64 and self.n % 8 == 0) else 1
            cs = self.n // n_chunks
            g3_c = g3.view(M, n_chunks, cs, adim)
            h2_c = self.h2.view(1, n_chunks, cs, hdim)
            gw3 = torch.einsum("mcna,mcnh->mcah", g3_c, h2_c).double().sum(dim=1)
            gb3 = g3_c.double().sum(dim=(1, 2))
            g2 = F.linear(g3, self.w3.T) * self.dh2.unsqueeze(0)
            g2_c = g2.view(M, n_chunks, cs, hdim)
            h1_c = self.h1.view(1, n_chunks, cs, hdim)
            gw2 = torch.einsum("mcnk,mcnh->mckh", g2_c, h1_c).double().sum(dim=1)
            gb2 = g2_c.double().sum(dim=(1, 2))
            g1 = F.linear(g2, self.w2.T) * self.dh1.unsqueeze(0)
            g1_c = g1.view(M, n_chunks, cs, hdim)
            x_c = self.x.view(1, n_chunks, cs, sdim)
            gw1 = torch.einsum("mcnh,mcnd->mchd", g1_c, x_c).double().sum(dim=1)
            gb1 = g1_c.double().sum(dim=(1, 2))

            parts = (
                gw1.reshape(M, -1),
                gb1,
                gw2.reshape(M, -1),
                gb2,
                gw3.reshape(M, -1),
                gb3,
            )
            out.copy_(torch.cat(parts, dim=1).T * scales)
        if include_damp:
            out.add_(V, alpha=self.damp)
        return out

    @torch.no_grad()
    def precond_batch(self, R: torch.Tensor) -> torch.Tensor:
        """Apply Martens-Grosse K-FAC preconditioner M^{-1} to R of shape (P, M) in FP64."""
        M = R.shape[1]
        lay = self.layout
        hdim, sdim, adim = lay.hidden_dim, lay.state_dim, lay.action_dim
        specs = (
            (lay.w1_sl, lay.b1_sl, hdim, sdim, self.A_chols[0], self.b_reg[0]),
            (lay.w2_sl, lay.b2_sl, hdim, hdim, self.A_chols[1], self.b_reg[1]),
            (lay.w3_sl, lay.b3_sl, adim, hdim, self.A_chols[2], self.b_reg[2]),
        )
        out_parts = []
        for w_sl, b_sl, d_out, d_in, L, b_r in specs:
            rw = R[w_sl].T.view(M, d_out, d_in)
            rb = R[b_sl].T.view(M, d_out, 1)
            R_mat = torch.cat((rw, rb), dim=-1)  # (M, d_out, d_in+1)
            # Solve R_mat @ A_reg^{-1}: cholesky_solve expects (..., d_in+1, d_out)
            Y = torch.cholesky_solve(R_mat.transpose(-1, -2), L.unsqueeze(0)).transpose(-1, -2)
            Y = Y / b_r.view(1, d_out, 1)
            out_parts.append(Y[:, :, :-1].reshape(M, -1))
            out_parts.append(Y[:, :, -1])
        return torch.cat(out_parts, dim=1).T

    @torch.no_grad()
    def solve_pcg_batch(self, B: torch.Tensor, *, max_iters: int = 35, tol: float = 1e-4) -> tuple[torch.Tensor, int, float]:
        """Independent column-wise K-FAC Preconditioned CG for B of shape (P, M) in FP64."""
        B64 = B.double()
        b_norms = B64.norm(dim=0).clamp_min(1e-30)
        X = torch.zeros_like(B64)
        R = B64.clone()
        Z = self.precond_batch(R)
        P_dir = Z.clone()
        rz = (R * Z).sum(dim=0)
        active = b_norms > 1e-24
        iters_used = 0
        for it in range(1, max_iters + 1):
            iters_used = it
            AP = self.fvp_batch(P_dir, include_damp=True)
            pAp = (P_dir * AP).sum(dim=0)
            valid = active & (pAp > 1e-30)
            if not bool(valid.any()):
                break
            alpha = torch.where(valid, rz / pAp.clamp_min(1e-30), torch.zeros_like(rz))
            X.add_(P_dir * alpha.unsqueeze(0))
            R.sub_(AP * alpha.unsqueeze(0))
            rel = R.norm(dim=0) / b_norms
            active = valid & (rel > tol)
            if not bool(active.any()):
                break
            Z = self.precond_batch(R)
            rz_new = (R * Z).sum(dim=0)
            beta = torch.where(active, rz_new / rz.clamp_min(1e-30), torch.zeros_like(rz))
            P_dir = torch.where(active.unsqueeze(0), Z + P_dir * beta.unsqueeze(0), torch.zeros_like(P_dir))
            rz = torch.where(active, rz_new, rz)
        rel_res = float((R.norm(dim=0) / b_norms).mean())
        return X, iters_used, rel_res

    @torch.no_grad()
    def build_log_sigma_fisher(self, sigma_param_index: torch.Tensor, num_sigma_params: int) -> torch.Tensor:
        """Exact Hadamard Action-Space Fisher F_ls = 2 * E_x[(U^T U).square()] pooled to sigma params (FP64)."""
        # Chunked over N so memory stays < 40 MB
        chunk = 512
        F_node = torch.zeros(
            self.layout.act_total_dim, self.layout.act_total_dim, dtype=torch.float64, device=self.device
        )
        with exact_fp32_matmul():
            for s0 in range(0, self.n, chunk):
                s1 = min(s0 + chunk, self.n)
                U = torch.linalg.solve_triangular(self.L_sig32[s0:s1], self.J_s[s0:s1], upper=False)  # (B, d_a, 134)
                G = torch.bmm(U.transpose(1, 2), U)  # (B, 134, 134)
                F_node.add_(G.square().sum(dim=0).double())
        F_node.mul_(2.0 / float(self.n))
        if num_sigma_params == self.layout.act_total_dim:
            return F_node
        # Pool F_node via indicator matrix M_pool (num_sigma_params, 134) -> M F_node M^T
        M_pool = torch.zeros(num_sigma_params, self.layout.act_total_dim, dtype=torch.float64, device=self.device)
        M_pool.scatter_(0, sigma_param_index.unsqueeze(0), 1.0)
        return M_pool @ F_node @ M_pool.T


def solve_active_set_log_sigma(
    F_ls: torch.Tensor,
    g_ls: torch.Tensor,
    ls_old: torch.Tensor,
    ls_min: torch.Tensor,
    ls_max: torch.Tensor,
    *,
    dpi_damp: float,
    param_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve (F_ls + dpi_damp * 2 * diag(counts)) d_ls = g_ls on active free set (KKT projection)."""
    # DPI upper bound for pooled params is 2 * diag(param_counts)
    F_reg = F_ls + (2.0 * dpi_damp) * torch.diag(param_counts.double())
    g64 = g_ls.double()
    at_low = ls_old <= (ls_min + 1e-6)
    at_high = ls_old >= (ls_max - 1e-6)
    free = ~((at_low & (g_ls < 0.0)) | (at_high & (g_ls > 0.0)))
    d_ls = torch.zeros_like(g64)
    for _ in range(3):
        idx = torch.nonzero(free, as_tuple=False).squeeze(-1)
        d_ls.zero_()
        if idx.numel() == 0:
            break
        F_sub = F_reg.index_select(0, idx).index_select(1, idx)
        g_sub = g64.index_select(0, idx)
        d_sub = torch.linalg.solve(F_sub, g_sub)
        d_ls.index_copy_(0, idx, d_sub)
        violated = (at_low & (d_ls < 0.0)) | (at_high & (d_ls > 0.0))
        if not bool(violated.any()):
            break
        free = free & (~violated)
    kl_true = 0.5 * (d_ls @ (F_ls @ d_ls)).clamp_min(0.0)
    kl_reg = 0.5 * (d_ls @ (F_reg @ d_ls)).clamp_min(0.0)
    return d_ls, kl_true, kl_reg


class ActionFisherActorTrainerV6:
    """Exact Action-Space Fisher PCG + Joint F_ls + Weight-Space Posterior Particles (and fixed local mode)."""

    def __init__(self, agent: PerceptronAgentV6, args: Args, device: torch.device):
        self.agent = agent
        self.args = args
        self.device = device
        self.layout = agent.layout
        num_sp = agent.log_sigma_param.numel()
        self.sigma_param_counts = torch.bincount(agent.sigma_param_index, minlength=num_sp).to(
            dtype=torch.float32, device=device
        )

    @torch.no_grad()
    def sample_actor_states(
        self, buffer: RobustRecencyLAPBufferV6, count: int, obs_mean: torch.Tensor, obs_std: torch.Tensor
    ):
        idx = torch.randint(0, buffer.size, (count,), device=self.device)
        raw = buffer.raw_obs.index_select(0, idx)
        x = ((raw - obs_mean) / obs_std).clamp(-10.0, 10.0)
        return raw, x

    @torch.no_grad()
    def _eval_heads_for_policy(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma_node: torch.Tensor,
        eps_pairs: torch.Tensor,
        *,
        terms: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        p_pairs, n, _ = eps_pairs.shape
        agent = self.agent
        if terms is None:
            terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
        q_acc = torch.zeros(agent.critic.heads, n, dtype=torch.float32, device=self.device)
        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            for sign in (1.0, -1.0):
                e_cur = sign * e_base
                if self.args.credit_mode == "backprop":
                    a_unit, _, _, _ = self.layout.forward_local_reparam(x, mu, sigma_node, e_cur)
                    ctrl = a_unit
                else:
                    _, (u1, u2, u3), _, _ = self.layout.forward_local_reparam(x, mu, sigma_node, e_cur)
                    u_cand = torch.cat((u1, u2, u3), dim=-1)
                    ctrl = self.layout.reconstruct_e_node(x, u_cand, agent.mu, agent.sigma_node)
                q_acc.add_(agent.critic.forward_from_terms(agent.fixed_encoder, x, ctrl, terms))
        return q_acc / float(2 * p_pairs)

    def _compute_mean_action_grads(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        log_sigma: torch.Tensor,
        eps_pairs: torch.Tensor,
        terms: tuple[torch.Tensor, ...],
        *,
        need_per_head: bool = False,
        need_sigma: bool = True,
        head_weights: torch.Tensor | None = None,
    ):
        """Compute clean row-space mean-action gradients g_mu (and optional per-head G_heads & g_ls).

        Backpropagates E_eps[dQ/du_3] ONCE through deterministic u_bar_3(x; mu), eliminating
        the dSigma/dmu nullspace variance-crushing leak!
        """
        agent = self.agent
        layout = self.layout
        p_pairs, n, _ = eps_pairs.shape
        total_draws = float(2 * p_pairs)
        K = agent.critic.heads
        adim = layout.action_dim

        g_u3_heads = torch.zeros(K if need_per_head else 1, n, adim, dtype=torch.float32, device=self.device)
        g_ls_acc = torch.zeros_like(log_sigma)
        u3_mc_acc = torch.zeros(n, adim, dtype=torch.float32, device=self.device)
        u3_mc_sq_acc = torch.zeros(n, adim, dtype=torch.float32, device=self.device)

        sigma_node_det = agent.expand_log_sigma_to_node(log_sigma).detach()

        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            for sign in (1.0, -1.0):
                e_cur = sign * e_base
                if need_sigma and self.args.sigma_mode != "fixed":
                    ls_var = log_sigma.detach().clone().requires_grad_(True)
                    sig_var = agent.expand_log_sigma_to_node(ls_var)
                    _, (_, _, u3_var), _, _ = layout.forward_local_reparam(x, mu, sig_var, e_cur)
                else:
                    with torch.no_grad():
                        _, (_, _, u3_raw), _, _ = layout.forward_local_reparam(x, mu, sigma_node_det, e_cur)
                    u3_var = u3_raw.detach().requires_grad_(True)
                    ls_var = None

                with torch.no_grad():
                    u3_d = u3_var.detach()
                    u3_mc_acc.add_(u3_d)
                    u3_mc_sq_acc.add_(u3_d.square())

                a_unit = torch.tanh(u3_var)
                q_heads = agent.critic.forward_from_terms(agent.fixed_encoder, x, a_unit, terms)  # (K, N)

                if need_per_head:
                    for k in range(K):
                        retain = (k < K - 1) or (ls_var is not None)
                        gk_u3 = torch.autograd.grad(q_heads[k].sum(), u3_var, retain_graph=retain)[0]
                        g_u3_heads[k].add_(gk_u3 / float(n * total_draws))
                    if ls_var is not None:
                        q_bar = q_heads.mean(dim=0)
                        g_ls_draw = torch.autograd.grad(q_bar.sum(), ls_var)[0]
                        g_ls_acc.add_(g_ls_draw / float(n * total_draws))
                else:
                    if head_weights is not None:
                        q_obj = (head_weights.unsqueeze(1) * q_heads).sum(dim=0)
                    else:
                        q_obj = q_heads.mean(dim=0)
                    if ls_var is not None:
                        g_u3_bar, g_ls_draw = torch.autograd.grad(q_obj.sum(), (u3_var, ls_var))
                        g_u3_heads[0].add_(g_u3_bar / float(n * total_draws))
                        g_ls_acc.add_(g_ls_draw / float(n * total_draws))
                    else:
                        g_u3_bar = torch.autograd.grad(q_obj.sum(), u3_var)[0]
                        g_u3_heads[0].add_(g_u3_bar / float(n * total_draws))

        # Backprop mean-action cotangent(s) through deterministic u_bar_3(x; mu) -> 100% row-space of J_{u3, mu}!
        with torch.no_grad(), exact_fp32_matmul():
            w1, b1, w2, b2, w3, b3 = layout.split_mu(mu)
            u1 = F.linear(x, w1, b1)
            h1 = torch.tanh(u1)
            u2 = F.linear(h1, w2, b2)
            h2 = torch.tanh(u2)
            dh1 = 1.0 - h1.square()
            dh2 = 1.0 - h2.square()

            def pullback_u3(G3_batch: torch.Tensor) -> torch.Tensor:
                # G3_batch: (M, N, d_a) -> (P, M)
                M = G3_batch.shape[0]
                gw3 = torch.einsum("mna,nh->mah", G3_batch, h2)
                gb3 = G3_batch.sum(dim=1)
                g2 = F.linear(G3_batch, w3.T) * dh2.unsqueeze(0)
                gw2 = torch.einsum("mnk,nh->mkh", g2, h1)
                gb2 = g2.sum(dim=1)
                g1 = F.linear(g2, w2.T) * dh1.unsqueeze(0)
                gw1 = torch.einsum("mnh,nd->mhd", g1, x)
                gb1 = g1.sum(dim=1)
                return torch.cat(
                    (gw1.reshape(M, -1), gb1, gw2.reshape(M, -1), gb2, gw3.reshape(M, -1), gb3), dim=1
                ).T

            if need_per_head:
                G_heads = pullback_u3(g_u3_heads)  # (P, K)
                g_mu = G_heads.mean(dim=1)
            else:
                G_heads = None
                g_mu = pullback_u3(g_u3_heads[:1]).squeeze(1)

            u3_mean_mc = u3_mc_acc / total_draws
            mc_var_tr = ((u3_mc_sq_acc / total_draws) - u3_mean_mc.square()).clamp_min(0.0).sum(dim=-1).mean()

        return g_mu, G_heads, g_ls_acc, mc_var_tr

    def _update_backprop(
        self,
        buffer: RobustRecencyLAPBufferV6,
        critic_trainer: QSDPerceptronCriticTrainerV6,
        hindsight: KalmanHindsightTrustV6,
        *,
        run_hindsight: bool,
        record_hindsight: bool,
        update_particles: bool,
    ) -> dict[str, torch.Tensor]:
        args = self.args
        agent = self.agent
        layout = self.layout
        obs_mean, obs_std = critic_trainer.obs_mean, critic_trainer.obs_std

        if run_hindsight:
            hindsight.update(self._eval_heads_for_policy, obs_mean, obs_std)
        beta_pess, pess_gate = hindsight.pessimism()
        critic_trainer.set_pessimism(beta_pess, pess_gate)
        delta_kl_target = hindsight.delta_kl
        c_cal = hindsight.c_cal

        _, x = self.sample_actor_states(buffer, args.actor_grad_states, obs_mean, obs_std)
        n = x.shape[0]
        mu_old = agent.mu.clone()
        sigma_node_old = agent.sigma_node.clone()
        log_sigma_old = agent.log_sigma_param.clone()
        eps_grad = torch.randn(args.actor_grad_pairs, n, layout.act_total_dim, dtype=torch.float32, device=self.device)

        frozen_params = list(agent.critic.parameters()) + list(agent.fixed_encoder.parameters())
        prev_req = [p.requires_grad for p in frozen_params]
        for p in frozen_params:
            p.requires_grad_(False)

        try:
            terms_grad = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
            g_mu, _, g_ls, mc_var_tr = self._compute_mean_action_grads(
                x,
                mu_old,
                log_sigma_old,
                eps_grad,
                terms_grad,
                need_per_head=False,
                need_sigma=(args.sigma_mode != "fixed"),
            )

            # Build exact induced Action-Space Fisher operator F_act(mu_old) + K-FAC preconditioner
            op = ActionFisherOperatorV6(
                layout, x, mu_old, sigma_node_old, rel_damp=args.fisher_rel_damp, kl_jitter=args.kl_jitter
            )
            sig_lin_tr = torch.diagonal(op.sig, dim1=1, dim2=2).sum(dim=-1).mean()
            sigma_lin_ratio = mc_var_tr / sig_lin_tr.clamp_min(1e-12)

            d_mu64_mat, pcg_iters, pcg_res = op.solve_pcg_batch(
                g_mu.unsqueeze(1), max_iters=args.pcg_iters, tol=args.pcg_tol
            )
            d_mu64 = d_mu64_mat[:, 0]
            kl_mu_raw = 0.5 * float((d_mu64 * op.fvp_batch(d_mu64.unsqueeze(1), include_damp=False)[:, 0]).sum())
            kl_mu_raw = max(0.0, kl_mu_raw)

            if args.sigma_mode != "fixed":
                F_ls = op.build_log_sigma_fisher(agent.sigma_param_index, log_sigma_old.numel())
                g_ls_ent = g_ls + args.ent_coef * self.sigma_param_counts
                d_ls64, kl_sig_true, kl_sig_reg = solve_active_set_log_sigma(
                    F_ls,
                    g_ls_ent,
                    log_sigma_old,
                    agent.log_sigma_min,
                    agent.log_sigma_max,
                    dpi_damp=args.sigma_dpi_damp,
                    param_counts=self.sigma_param_counts,
                )
                kl_sig_raw = float(kl_sig_reg)
            else:
                d_ls64 = torch.zeros_like(log_sigma_old, dtype=torch.float64)
                kl_sig_raw = 0.0

            total_joint_kl_raw = max(1e-24, kl_mu_raw + kl_sig_raw)
            sigma_kl_share = kl_sig_raw / total_joint_kl_raw
            eta_quad = math.sqrt(delta_kl_target / total_joint_kl_raw) if total_joint_kl_raw > 1e-18 else 0.0
            d_mu = d_mu64.float()
            d_ls = d_ls64.float()

            # Exact FP64 Gaussian KL calibration + CRN line search on validation states
            with torch.no_grad():
                raw_val, x_val = self.sample_actor_states(buffer, args.actor_val_states, obs_mean, obs_std)
                terms_val = agent.critic.precompute_state_terms(agent.fixed_encoder, x_val)
                u3_val_old, sig_val_old = compute_induced_action_law(
                    layout, x_val, mu_old, sigma_node_old, kl_jitter=args.kl_jitter
                )

                # Bisect exact eta_max so exact FP64 Gaussian KL(old || new) <= delta_kl_target
                def eval_cand_kl(eta_val: float):
                    mu_c = mu_old + eta_val * d_mu
                    ls_step = (eta_val * d_ls).clamp(-args.max_dls_step, args.max_dls_step)
                    ls_c = (log_sigma_old + ls_step).clamp(agent.log_sigma_min, agent.log_sigma_max)
                    sig_c = agent.expand_log_sigma_to_node(ls_c)
                    u3_c, s_c = compute_induced_action_law(layout, x_val, mu_c, sig_c, kl_jitter=args.kl_jitter)
                    kl_c = float(exact_gaussian_kl_fp64(u3_val_old, sig_val_old, u3_c, s_c, jitter=args.kl_jitter))
                    return mu_c, ls_c, sig_c, kl_c

                eta_max = eta_quad
                kl_at_max = 0.0
                if eta_max > 0.0:
                    _, _, _, kl_at_max = eval_cand_kl(eta_max)
                    # Backtrack if nonlinear KL exceeds target
                    for _ in range(10):
                        if kl_at_max <= delta_kl_target * 1.02 or eta_max < 1e-9:
                            break
                        eta_max *= 0.5
                        _, _, _, kl_at_max = eval_cand_kl(eta_max)
                    # Expand slightly if KL is well below target
                    if kl_at_max > 1e-12 and kl_at_max < 0.75 * delta_kl_target:
                        lo, hi = eta_max, min(eta_max * 2.0, eta_max * math.sqrt(delta_kl_target / kl_at_max) * 1.15)
                        _, _, _, kl_hi = eval_cand_kl(hi)
                        if kl_hi <= delta_kl_target:
                            eta_max, kl_at_max = hi, kl_hi
                        else:
                            for _ in range(6):
                                mid = 0.5 * (lo + hi)
                                _, _, _, kl_m = eval_cand_kl(mid)
                                if kl_m <= delta_kl_target:
                                    lo, kl_at_max = mid, kl_m
                                else:
                                    hi = mid
                            eta_max = lo

                eps_val = torch.randn(
                    args.actor_val_pairs, x_val.shape[0], layout.act_total_dim, dtype=torch.float32, device=self.device
                )
                q_base_heads = self._eval_heads_for_policy(x_val, mu_old, sigma_node_old, eps_val, terms=terms_val)
                qbar_base = q_base_heads.mean(dim=0)

                best_alpha = 0.0
                best_gain = 0.0
                best_mu = mu_old
                best_ls = log_sigma_old
                best_sig = sigma_node_old
                best_kl = 0.0
                best_diff_heads = None

                if eta_max > 0.0:
                    for alpha in (1.0, 0.5, 0.25, 0.125):
                        mu_c, ls_c, sig_c, kl_c = eval_cand_kl(alpha * eta_max)
                        q_cand_heads = self._eval_heads_for_policy(x_val, mu_c, sig_c, eps_val, terms=terms_val)
                        diff_heads = q_cand_heads - q_base_heads
                        diff_qbar = diff_heads.mean(dim=0)
                        ent_gain = args.ent_coef * float((sig_c.log() - sigma_node_old.log()).sum())
                        mean_qbar = float(diff_qbar.mean()) + ent_gain
                        se_qbar = float(diff_qbar.std(unbiased=True)) / math.sqrt(float(diff_qbar.numel()))
                        if (mean_qbar > args.actor_gain_se_mu * se_qbar) and (mean_qbar > best_gain):
                            best_alpha = alpha
                            best_gain = mean_qbar
                            best_mu = mu_c
                            best_ls = ls_c
                            best_sig = sig_c
                            best_kl = kl_c
                            best_diff_heads = diff_heads

                agent.mu.copy_(best_mu)
                agent.log_sigma_param.copy_(best_ls)
                agent.sync_sigma()

                if record_hindsight and best_alpha > 0.0 and best_diff_heads is not None:
                    mu_half = 0.5 * (mu_old + best_mu)
                    sig_half = agent.expand_log_sigma_to_node(0.5 * (log_sigma_old + best_ls))
                    u3_h, s_h = compute_induced_action_law(layout, x_val, mu_half, sig_half, kl_jitter=args.kl_jitter)
                    e_half = float(exact_gaussian_kl_fp64(u3_val_old, sig_val_old, u3_h, s_h, jitter=args.kl_jitter))
                    hindsight.record(
                        raw_val,
                        mu_old,
                        mu_half,
                        best_mu,
                        sigma_node_old,
                        sig_half,
                        best_sig,
                        e_half,
                        best_kl,
                        best_gain,
                        eps_val,
                        best_diff_heads,
                    )

                mean_dls_applied = (agent.sigma_node.log() - sigma_node_old.log()).mean()
                a_p, _, _, _ = layout.forward_local_reparam(x_val, agent.mu, agent.sigma_node, eps_val[0])
                a_m, _, _, _ = layout.forward_local_reparam(x_val, agent.mu, agent.sigma_node, -eps_val[0])
                action_std_induced = (0.5 * (a_p - a_m).square().mean()).sqrt()
                a_old_0, _, _, _ = layout.forward_local_reparam(x_val, mu_old, sigma_node_old, eps_val[0])
                da_rms = (a_p - a_old_0).square().mean().sqrt()

            # Update K=8 Weight-Space Posterior Particles (once per rollout on final round!)
            beh_kl_mean = 0.0
            beh_kl_max = 0.0
            particle_reseeds = 0.0
            if update_particles and args.particle_mode != "none":
                beh_kl_mean, beh_kl_max, particle_reseeds = self._update_posterior_particles_backprop(
                    buffer, obs_mean, obs_std, c_cal, delta_kl_target
                )
            elif args.particle_mode == "none":
                agent.mu_particles.copy_(agent.mu.unsqueeze(0).expand(agent.ensemble_heads, -1))
        finally:
            for p, r in zip(frozen_params, prev_req):
                p.requires_grad_(r)

        return {
            "actor/kl_true": torch.tensor(best_kl, dtype=torch.float32, device=self.device),
            "actor/delta_kl_target": torch.tensor(delta_kl_target, dtype=torch.float32, device=self.device),
            "actor/sigma_kl_share": torch.tensor(sigma_kl_share, dtype=torch.float32, device=self.device),
            "actor/mean_dls": mean_dls_applied,
            "actor/alpha_joint": torch.tensor(best_alpha, dtype=torch.float32, device=self.device),
            "actor/val_gain_qbar": torch.tensor(best_gain, dtype=torch.float32, device=self.device),
            "actor/da_rms": da_rms,
            "actor/pcg_iters": torch.tensor(float(pcg_iters), dtype=torch.float32, device=self.device),
            "actor/pcg_res": torch.tensor(pcg_res, dtype=torch.float32, device=self.device),
            "actor/sigma_lin_ratio": sigma_lin_ratio,
            "actor/action_std_induced": action_std_induced,
            "policy/behavior_kl_from_mean": torch.tensor(beh_kl_mean, dtype=torch.float32, device=self.device),
            "policy/behavior_kl_max": torch.tensor(beh_kl_max, dtype=torch.float32, device=self.device),
            "policy/particle_reseeds": torch.tensor(particle_reseeds, dtype=torch.float32, device=self.device),
            "hindsight/a_last": torch.tensor(hindsight.last_a, dtype=torch.float32, device=self.device),
            "hindsight/z1_last": torch.tensor(hindsight.last_z1, dtype=torch.float32, device=self.device),
            "hindsight/g_real": torch.tensor(hindsight.last_g_real, dtype=torch.float32, device=self.device),
            "hindsight/g_hat": torch.tensor(hindsight.last_g_hat, dtype=torch.float32, device=self.device),
            "hindsight/pess_beta": torch.tensor(beta_pess, dtype=torch.float32, device=self.device),
            "hindsight/c_cal": torch.tensor(c_cal, dtype=torch.float32, device=self.device),
        }

    def _update_posterior_particles_backprop(
        self,
        buffer: RobustRecencyLAPBufferV6,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
        c_cal: float,
        delta_kl_step: float,
    ) -> tuple[float, float, float]:
        """Update K=8 pure weight-space posterior particles mu_0..mu_{K-1} maximizing Q_k^{cal}."""
        args = self.args
        agent = self.agent
        layout = self.layout
        K = agent.ensemble_heads
        mu_center = agent.mu.clone()
        sig_node = agent.sigma_node.clone()
        ls_cur = agent.log_sigma_param.clone()

        _, x_p = self.sample_actor_states(buffer, args.particle_grad_states, obs_mean, obs_std)
        terms_p = agent.critic.precompute_state_terms(agent.fixed_encoder, x_p)
        eps_p = torch.randn(1, x_p.shape[0], layout.act_total_dim, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            u3_center, sig_center = compute_induced_action_law(
                layout, x_p, mu_center, sig_node, kl_jitter=args.kl_jitter
            )
            q_center_heads = self._eval_heads_for_policy(x_p, mu_center, sig_node, eps_p, terms=terms_p)
            q_center_bar = q_center_heads.mean(dim=0)

        def q_cal_score(q_h: torch.Tensor, k: int) -> torch.Tensor:
            q_b = q_h.mean(dim=0)
            return q_b + c_cal * (q_h[k] - q_b)

        reseeds = 0
        beh_kls = []

        if args.particle_mode == "anchored":
            # Anchored multi-mini-step Block-CG from mu_center -> exact behavior KL control, zero drift!
            kl_goal = args.kl_beh_target
            if args.kl_beh_scale_by_ccal:
                kl_goal = min(args.kl_beh_target, max(0.5, 1.5 * c_cal * c_cal))
            n_steps = max(1, args.particle_anchored_steps)
            step_kl_goal = kl_goal / float(n_steps * n_steps) if n_steps > 1 else kl_goal

            # Step 1: shared operator at mu_center for ALL K heads in ONE Block-CG call!
            g_bar, G_heads, _, _ = self._compute_mean_action_grads(
                x_p, mu_center, ls_cur, eps_p, terms_p, need_per_head=True, need_sigma=False
            )
            G_cal = g_bar.unsqueeze(1) + c_cal * (G_heads - g_bar.unsqueeze(1))  # (P, K)
            op_center = ActionFisherOperatorV6(
                layout, x_p, mu_center, sig_node, rel_damp=args.fisher_rel_damp, kl_jitter=args.kl_jitter
            )
            D_mat64, _, _ = op_center.solve_pcg_batch(G_cal, max_iters=args.particle_cg_iters, tol=args.pcg_tol)
            FD_mat64 = op_center.fvp_batch(D_mat64, include_damp=False)
            kl_raws = 0.5 * (D_mat64 * FD_mat64).sum(dim=0).clamp_min(1e-24)

            with torch.no_grad():
                for k in range(K):
                    d_k = D_mat64[:, k].float()
                    eta0 = math.sqrt(kl_goal / float(kl_raws[k]))
                    # Exact FP64 Gaussian KL bisection + CRN check on Q_k^{cal}
                    q_base_k = q_cal_score(q_center_heads, k)
                    mu_best_k = mu_center
                    kl_best_k = 0.0
                    gain_best_k = 0.0

                    # Find exact eta hitting <= kl_goal
                    lo, hi = 0.0, eta0
                    u3_hi, s_hi = compute_induced_action_law(
                        layout, x_p, mu_center + hi * d_k, sig_node, kl_jitter=args.kl_jitter
                    )
                    kl_hi = float(exact_gaussian_kl_fp64(u3_center, sig_center, u3_hi, s_hi, jitter=args.kl_jitter))
                    if kl_hi > kl_goal * 1.05:
                        for _ in range(8):
                            mid = 0.5 * (lo + hi)
                            u3_m, s_m = compute_induced_action_law(
                                layout, x_p, mu_center + mid * d_k, sig_node, kl_jitter=args.kl_jitter
                            )
                            kl_m = float(
                                exact_gaussian_kl_fp64(u3_center, sig_center, u3_m, s_m, jitter=args.kl_jitter)
                            )
                            if kl_m <= kl_goal:
                                lo = mid
                            else:
                                hi = mid
                        eta_cap = lo
                    else:
                        eta_cap = hi

                    # Pick largest gain in (1.0, 0.5, 0.25) * eta_cap
                    for frac in (1.0, 0.5, 0.25):
                        mu_c = mu_center + (frac * eta_cap) * d_k
                        q_c = self._eval_heads_for_policy(x_p, mu_c, sig_node, eps_p, terms=terms_p)
                        gain_k = float((q_cal_score(q_c, k) - q_base_k).mean())
                        if gain_k > gain_best_k:
                            u3_c, s_c = compute_induced_action_law(layout, x_p, mu_c, sig_node, kl_jitter=args.kl_jitter)
                            kl_c = float(
                                exact_gaussian_kl_fp64(u3_center, sig_center, u3_c, s_c, jitter=args.kl_jitter)
                            )
                            if kl_c <= kl_goal * 1.05:
                                gain_best_k = gain_k
                                mu_best_k = mu_c
                                kl_best_k = kl_c
                    agent.mu_particles[k].copy_(mu_best_k)
                    beh_kls.append(kl_best_k)

            # Optional 2nd nonlinear refinement mini-step from each particle (1 single weighted backward per k!)
            if n_steps >= 2:
                beh_kls = []
                for k in range(K):
                    mu_k = agent.mu_particles[k].clone()
                    w_k = torch.full((K,), (1.0 - c_cal) / float(K), dtype=torch.float32, device=self.device)
                    w_k[k] += c_cal
                    g_cal_k, _, _, _ = self._compute_mean_action_grads(
                        x_p, mu_k, ls_cur, eps_p, terms_p, need_per_head=False, need_sigma=False, head_weights=w_k
                    )
                    op_k = ActionFisherOperatorV6(
                        layout, x_p, mu_k, sig_node, rel_damp=args.fisher_rel_damp, kl_jitter=args.kl_jitter
                    )
                    d_k64 = op_k.solve_pcg_batch(g_cal_k.unsqueeze(1), max_iters=15, tol=args.pcg_tol)[0][:, 0]
                    kl_rk = max(1e-24, 0.5 * float((d_k64 * op_k.fvp_batch(d_k64.unsqueeze(1), include_damp=False)[:, 0]).sum()))
                    eta_s = math.sqrt(max(step_kl_goal, 0.25 * kl_goal) / kl_rk)
                    d_kf = d_k64.float()
                    with torch.no_grad():
                        q_cur_k = q_cal_score(self._eval_heads_for_policy(x_p, mu_k, sig_node, eps_p, terms=terms_p), k)
                        u3_k, s_k = compute_induced_action_law(layout, x_p, mu_k, sig_node, kl_jitter=args.kl_jitter)
                        kl_cur = float(exact_gaussian_kl_fp64(u3_center, sig_center, u3_k, s_k, jitter=args.kl_jitter))
                        best_mu_k, best_kl_k, best_g = mu_k, kl_cur, 0.0
                        for frac in (1.0, 0.5, 0.25):
                            mu_c = mu_k + (frac * eta_s) * d_kf
                            u3_c, s_c = compute_induced_action_law(layout, x_p, mu_c, sig_node, kl_jitter=args.kl_jitter)
                            kl_c = float(exact_gaussian_kl_fp64(u3_center, sig_center, u3_c, s_c, jitter=args.kl_jitter))
                            if kl_c > kl_goal * 1.05:
                                continue
                            q_c = self._eval_heads_for_policy(x_p, mu_c, sig_node, eps_p, terms=terms_p)
                            g_val = float((q_cal_score(q_c, k) - q_cur_k).mean())
                            if g_val > best_g:
                                best_g = g_val
                                best_mu_k = mu_c
                                best_kl_k = kl_c
                        agent.mu_particles[k].copy_(best_mu_k)
                        beh_kls.append(best_kl_k)

        else:
            # Persistent KL-tethered particles mu_0..mu_{K-1} with exact FP64 KL ball to mu_center
            kl_beh_max = args.kl_beh_target
            for k in range(K):
                mu_k = agent.mu_particles[k].clone()
                with torch.no_grad():
                    u3_k, s_k = compute_induced_action_law(layout, x_p, mu_k, sig_node, kl_jitter=args.kl_jitter)
                    kl_from_mean = float(exact_gaussian_kl_fp64(u3_center, sig_center, u3_k, s_k, jitter=args.kl_jitter))
                    q_k_cur = self._eval_heads_for_policy(x_p, mu_k, sig_node, eps_p, terms=terms_p)
                    j_k_cur = float(q_cal_score(q_k_cur, k).mean())
                    j_k_mean = float(q_cal_score(q_center_heads, k).mean())
                    if (kl_from_mean > kl_beh_max * 1.15) or (j_k_mean > j_k_cur):
                        mu_k = mu_center.clone()
                        u3_k, s_k = u3_center, sig_center
                        kl_from_mean = 0.0
                        q_k_cur = q_center_heads
                        reseeds += 1

                # Compute calibrated head gradient g_k^{cal} at mu_k in ONE weighted backward pass!
                w_k = torch.full((K,), (1.0 - c_cal) / float(K), dtype=torch.float32, device=self.device)
                w_k[k] += c_cal
                g_cal_k, _, _, _ = self._compute_mean_action_grads(
                    x_p, mu_k, ls_cur, eps_p, terms_p, need_per_head=False, need_sigma=False, head_weights=w_k
                )
                op_k = ActionFisherOperatorV6(
                    layout, x_p, mu_k, sig_node, rel_damp=args.fisher_rel_damp, kl_jitter=args.kl_jitter
                )
                d_k64 = op_k.solve_pcg_batch(g_cal_k.unsqueeze(1), max_iters=args.particle_cg_iters, tol=args.pcg_tol)[0][:, 0]
                kl_rk = max(1e-24, 0.5 * float((d_k64 * op_k.fvp_batch(d_k64.unsqueeze(1), include_damp=False)[:, 0]).sum()))
                eta_step = math.sqrt(max(delta_kl_step, 0.05) / kl_rk)
                d_kf = d_k64.float()

                with torch.no_grad():
                    j_base = q_cal_score(q_k_cur, k)
                    best_mu_k = mu_k
                    best_kl_m = kl_from_mean
                    best_gain = 0.0
                    for frac in (1.0, 0.5, 0.25):
                        mu_c = mu_k + (frac * eta_step) * d_kf
                        u3_c, s_c = compute_induced_action_law(layout, x_p, mu_c, sig_node, kl_jitter=args.kl_jitter)
                        kl_m = float(exact_gaussian_kl_fp64(u3_center, sig_center, u3_c, s_c, jitter=args.kl_jitter))
                        if kl_m > kl_beh_max:
                            continue
                        kl_step_c = float(exact_gaussian_kl_fp64(u3_k, s_k, u3_c, s_c, jitter=args.kl_jitter))
                        if kl_step_c > max(delta_kl_step, 0.05) * 1.5:
                            continue
                        q_c = self._eval_heads_for_policy(x_p, mu_c, sig_node, eps_p, terms=terms_p)
                        gain_k = float((q_cal_score(q_c, k) - j_base).mean())
                        if gain_k > best_gain:
                            best_gain = gain_k
                            best_mu_k = mu_c
                            best_kl_m = kl_m
                    agent.mu_particles[k].copy_(best_mu_k)
                    beh_kls.append(best_kl_m)

        return float(np.mean(beh_kls)), float(np.max(beh_kls)), float(reseeds)

    def _update_local(
        self,
        buffer: RobustRecencyLAPBufferV6,
        critic_trainer: QSDPerceptronCriticTrainerV6,
        hindsight: KalmanHindsightTrustV6,
        *,
        run_hindsight: bool,
        record_hindsight: bool,
        update_particles: bool,
    ) -> dict[str, torch.Tensor]:
        """100% Zero-Actor-Backprop local per-perceptron K-FAC with fixed post-cap L1/L2 bound & KKT sigma."""
        args = self.args
        agent = self.agent
        layout = self.layout
        obs_mean, obs_std = critic_trainer.obs_mean, critic_trainer.obs_std

        if run_hindsight:
            hindsight.update(self._eval_heads_for_policy, obs_mean, obs_std)
        beta_pess, pess_gate = hindsight.pessimism()
        critic_trainer.set_pessimism(beta_pess, pess_gate)
        delta_kl_target = hindsight.delta_kl
        c_cal = hindsight.c_cal

        _, x = self.sample_actor_states(buffer, args.actor_grad_states, obs_mean, obs_std)
        n = x.shape[0]
        p_pairs = args.actor_grad_pairs
        mu_old = agent.mu.clone()
        sigma_node_old = agent.sigma_node.clone()
        log_sigma_old = agent.log_sigma_param.clone()

        frozen_params = list(agent.critic.parameters()) + list(agent.fixed_encoder.parameters())
        prev_req = [p.requires_grad for p in frozen_params]
        for p in frozen_params:
            p.requires_grad_(False)

        G_acc = [
            torch.zeros(layout.hidden_dim, layout.state_dim + 1, dtype=torch.float32, device=self.device),
            torch.zeros(layout.hidden_dim, layout.hidden_dim + 1, dtype=torch.float32, device=self.device),
            torch.zeros(layout.action_dim, layout.hidden_dim + 1, dtype=torch.float32, device=self.device),
        ]
        A_acc = [
            torch.zeros(layout.state_dim + 1, layout.state_dim + 1, dtype=torch.float32, device=self.device),
            torch.zeros(layout.hidden_dim + 1, layout.hidden_dim + 1, dtype=torch.float32, device=self.device),
            torch.zeros(layout.hidden_dim + 1, layout.hidden_dim + 1, dtype=torch.float32, device=self.device),
        ]
        g_ls_acc = torch.zeros_like(log_sigma_old)
        local_bp_cos = [torch.ones((), dtype=torch.float32, device=self.device) for _ in range(2)]
        total_draws = 2 * p_pairs
        ones_col = torch.ones(n, 1, dtype=torch.float32, device=self.device)

        try:
            terms_g = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
            for p_idx in range(p_pairs):
                eps = torch.randn(n, layout.act_total_dim, dtype=torch.float32, device=self.device)
                for sign in (1.0, -1.0):
                    e_cur = sign * eps
                    with torch.no_grad():
                        _, _, (h0_d, h1_d, h2_d), (r1_d, r2_d, r3_d) = layout.forward_local_reparam(
                            x, mu_old, sigma_node_old, e_cur
                        )
                    e_var = e_cur.detach().clone().requires_grad_(True)
                    q_heads = agent.critic.forward_from_terms(agent.fixed_encoder, x, e_var, terms_g)
                    q_bar = q_heads.mean(dim=0)
                    g_e = torch.autograd.grad(q_bar.sum(), e_var)[0]
                    d1 = g_e[:, layout.u1_sl] / (sigma_node_old[layout.u1_sl].unsqueeze(0) * r1_d)
                    d2 = g_e[:, layout.u2_sl] / (sigma_node_old[layout.u2_sl].unsqueeze(0) * r2_d)
                    d3 = g_e[:, layout.u3_sl] / (sigma_node_old[layout.u3_sl].unsqueeze(0) * r3_d)
                    deltas = (d1, d2, d3)
                    if p_idx == 0 and sign > 0:
                        with torch.no_grad():
                            _, _, w2_m, _, w3_m, _ = layout.split_mu(mu_old)
                            d2_bp = (1.0 - h2_d.square()) * (d3 @ w3_m)
                            d1_bp = (1.0 - h1_d.square()) * (d2_bp @ w2_m)
                            local_bp_cos[1] = F.cosine_similarity(d2.flatten()[None], d2_bp.flatten()[None], eps=1e-12).squeeze(0)
                            local_bp_cos[0] = F.cosine_similarity(d1.flatten()[None], d1_bp.flatten()[None], eps=1e-12).squeeze(0)
                    if args.sigma_mode != "fixed":
                        g_node = (g_e * e_cur).mean(dim=0)
                        g_p = torch.zeros_like(log_sigma_old)
                        g_p.scatter_add_(0, agent.sigma_param_index, g_node)
                        g_ls_acc.add_(g_p)
                    with torch.no_grad():
                        for li, (h_l, r_l) in enumerate(zip((h0_d, h1_d, h2_d), (r1_d, r2_d, r3_d))):
                            h_aug = torch.cat((h_l, ones_col), dim=-1)
                            G_acc[li].add_(deltas[li].T @ h_aug, alpha=1.0 / float(n * total_draws))
                            h_norm = h_aug / r_l
                            A_acc[li].add_(h_norm.T @ h_norm, alpha=1.0 / float(n * total_draws))

            g_ls = g_ls_acc / float(total_draws)
            D_layers, layer_kls = [], []
            with torch.no_grad():
                for li, sl_u in enumerate(layout.u_slices):
                    d_aug = A_acc[li].shape[0]
                    A_reg = A_acc[li] + args.kfac_damp * torch.eye(d_aug, dtype=torch.float32, device=self.device)
                    L = torch.linalg.cholesky(A_reg)
                    sig_l = sigma_node_old[sl_u]
                    inv_G = torch.cholesky_solve(G_acc[li].T, L).T
                    D_l = sig_l.square().unsqueeze(1) * inv_G
                    kl_l = 0.5 * ((D_l / sig_l.square().unsqueeze(1)) * (D_l @ A_reg)).sum().clamp_min(0.0)
                    D_layers.append(D_l)
                    layer_kls.append(kl_l)

                # EXACT post-cap hidden KL share bound: kl_i <= (cap / (1 - 2*cap)) * kl_2 -> L1<=cap, L2<=cap, L3>=1-2*cap
                if args.local_layer_balance and 0.0 < args.local_hidden_kl_cap < 0.49:
                    cap = args.local_hidden_kl_cap
                    kl_max_hidden = (cap / (1.0 - 2.0 * cap)) * float(layer_kls[2].clamp_min(1e-24))
                    for li in (0, 1):
                        cur = float(layer_kls[li])
                        if cur > kl_max_hidden:
                            scale = math.sqrt(kl_max_hidden / cur)
                            D_layers[li].mul_(scale)
                            layer_kls[li] = layer_kls[li] * (scale * scale)

                kl_mu_raw = sum(layer_kls).clamp_min(0.0)
                if args.sigma_mode != "fixed":
                    F_ls_diag = 2.0 * torch.diag(self.sigma_param_counts.double())
                    d_ls64, kl_sig_t, _ = solve_active_set_log_sigma(
                        F_ls_diag,
                        g_ls + args.ent_coef * self.sigma_param_counts,
                        log_sigma_old,
                        agent.log_sigma_min,
                        agent.log_sigma_max,
                        dpi_damp=0.0,
                        param_counts=self.sigma_param_counts,
                    )
                    d_ls = d_ls64.float()
                    kl_sig_raw = float(kl_sig_t)
                else:
                    d_ls = torch.zeros_like(log_sigma_old)
                    kl_sig_raw = 0.0

                total_joint_kl_raw = max(1e-24, float(kl_mu_raw) + kl_sig_raw)
                sigma_kl_share = kl_sig_raw / total_joint_kl_raw
                d_flat = torch.cat([torch.cat((D[:, :-1].reshape(-1), D[:, -1].reshape(-1))) for D in D_layers])
                eta_full = math.sqrt(delta_kl_target / total_joint_kl_raw) if total_joint_kl_raw > 1e-18 else 0.0
                step_mu_full = eta_full * d_flat
                step_ls_full = (eta_full * d_ls).clamp(-args.max_dls_step, args.max_dls_step)

                raw_val, x_val = self.sample_actor_states(buffer, args.actor_val_states, obs_mean, obs_std)
                terms_val = agent.critic.precompute_state_terms(agent.fixed_encoder, x_val)
                u3_val_old, sig_val_old = compute_induced_action_law(
                    layout, x_val, mu_old, sigma_node_old, kl_jitter=args.kl_jitter
                )
                eps_val = torch.randn(
                    args.actor_val_pairs, x_val.shape[0], layout.act_total_dim, dtype=torch.float32, device=self.device
                )
                q_base_heads = self._eval_heads_for_policy(x_val, mu_old, sigma_node_old, eps_val, terms=terms_val)

                best_alpha, best_gain = 0.0, 0.0
                best_mu, best_ls, best_sig = mu_old, log_sigma_old, sigma_node_old
                best_diff_heads = None
                if eta_full > 0.0:
                    for alpha in (1.0, 0.5, 0.25, 0.125):
                        mu_c = mu_old + alpha * step_mu_full
                        ls_c = (log_sigma_old + alpha * step_ls_full).clamp(agent.log_sigma_min, agent.log_sigma_max)
                        sig_c = agent.expand_log_sigma_to_node(ls_c)
                        q_cand = self._eval_heads_for_policy(x_val, mu_c, sig_c, eps_val, terms=terms_val)
                        diff_h = q_cand - q_base_heads
                        diff_qb = diff_h.mean(dim=0)
                        mean_qb = float(diff_qb.mean()) + args.ent_coef * float((sig_c.log() - sigma_node_old.log()).sum())
                        se_qb = float(diff_qb.std(unbiased=True)) / math.sqrt(float(diff_qb.numel()))
                        if (mean_qb > args.actor_gain_se_mu * se_qb) and (mean_qb > best_gain):
                            best_alpha, best_gain = alpha, mean_qb
                            best_mu, best_ls, best_sig = mu_c, ls_c, sig_c
                            best_diff_heads = diff_h

                agent.mu.copy_(best_mu)
                agent.log_sigma_param.copy_(best_ls)
                agent.sync_sigma()
                agent.mu_particles.copy_(agent.mu.unsqueeze(0).expand(agent.ensemble_heads, -1))

                u3_new, s_new = compute_induced_action_law(layout, x_val, best_mu, best_sig, kl_jitter=args.kl_jitter)
                best_kl = float(exact_gaussian_kl_fp64(u3_val_old, sig_val_old, u3_new, s_new, jitter=args.kl_jitter))
                if record_hindsight and best_alpha > 0.0 and best_diff_heads is not None:
                    mu_half = 0.5 * (mu_old + best_mu)
                    sig_half = agent.expand_log_sigma_to_node(0.5 * (log_sigma_old + best_ls))
                    u3_h, s_h = compute_induced_action_law(layout, x_val, mu_half, sig_half, kl_jitter=args.kl_jitter)
                    e_half = float(exact_gaussian_kl_fp64(u3_val_old, sig_val_old, u3_h, s_h, jitter=args.kl_jitter))
                    hindsight.record(
                        raw_val, mu_old, mu_half, best_mu, sigma_node_old, sig_half, best_sig,
                        e_half, best_kl, best_gain, eps_val, best_diff_heads
                    )

                mean_dls_applied = (agent.sigma_node.log() - sigma_node_old.log()).mean()
                a_p, _, _, _ = layout.forward_local_reparam(x_val, agent.mu, agent.sigma_node, eps_val[0])
                a_m, _, _, _ = layout.forward_local_reparam(x_val, agent.mu, agent.sigma_node, -eps_val[0])
                action_std_induced = (0.5 * (a_p - a_m).square().mean()).sqrt()
                a_old_0, _, _, _ = layout.forward_local_reparam(x_val, mu_old, sigma_node_old, eps_val[0])
                da_rms = (a_p - a_old_0).square().mean().sqrt()
                kl_shares = [kl / kl_mu_raw.clamp_min(1e-24) for kl in layer_kls]
        finally:
            for p, r in zip(frozen_params, prev_req):
                p.requires_grad_(r)

        return {
            "actor/kl_true": torch.tensor(best_kl, dtype=torch.float32, device=self.device),
            "actor/delta_kl_target": torch.tensor(delta_kl_target, dtype=torch.float32, device=self.device),
            "actor/sigma_kl_share": torch.tensor(sigma_kl_share, dtype=torch.float32, device=self.device),
            "actor/mean_dls": mean_dls_applied,
            "actor/alpha_joint": torch.tensor(best_alpha, dtype=torch.float32, device=self.device),
            "actor/val_gain_qbar": torch.tensor(best_gain, dtype=torch.float32, device=self.device),
            "actor/da_rms": da_rms,
            "actor/kfac_kl_share_1": kl_shares[0],
            "actor/kfac_kl_share_2": kl_shares[1],
            "actor/kfac_kl_share_3": kl_shares[2],
            "actor/local_bp_cos_1": local_bp_cos[0],
            "actor/local_bp_cos_2": local_bp_cos[1],
            "actor/action_std_induced": action_std_induced,
            "policy/behavior_kl_from_mean": torch.zeros((), dtype=torch.float32, device=self.device),
            "hindsight/a_last": torch.tensor(hindsight.last_a, dtype=torch.float32, device=self.device),
            "hindsight/z1_last": torch.tensor(hindsight.last_z1, dtype=torch.float32, device=self.device),
            "hindsight/g_real": torch.tensor(hindsight.last_g_real, dtype=torch.float32, device=self.device),
            "hindsight/g_hat": torch.tensor(hindsight.last_g_hat, dtype=torch.float32, device=self.device),
            "hindsight/pess_beta": torch.tensor(beta_pess, dtype=torch.float32, device=self.device),
            "hindsight/c_cal": torch.tensor(c_cal, dtype=torch.float32, device=self.device),
        }

    def update(
        self,
        buffer: RobustRecencyLAPBufferV6,
        critic_trainer: QSDPerceptronCriticTrainerV6,
        hindsight: KalmanHindsightTrustV6,
        *,
        run_hindsight: bool,
        record_hindsight: bool,
        update_particles: bool,
    ) -> dict[str, torch.Tensor]:
        if self.args.credit_mode == "backprop":
            return self._update_backprop(
                buffer,
                critic_trainer,
                hindsight,
                run_hindsight=run_hindsight,
                record_hindsight=record_hindsight,
                update_particles=update_particles,
            )
        return self._update_local(
            buffer,
            critic_trainer,
            hindsight,
            run_hindsight=run_hindsight,
            record_hindsight=record_hindsight,
            update_particles=update_particles,
        )


def save_checkpoint(
    path: Path,
    args: Args,
    global_step: int,
    iteration: int,
    agent: PerceptronAgentV6,
    obs_norm: TrackingPooledObsNorm,
    reason: str,
):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "version": 6,
            "implementation_sha256": IMPLEMENTATION_SHA256,
            "args": vars(args),
            "global_step": int(global_step),
            "iteration": int(iteration),
            "agent": agent.state_dict(),
            "obs_norm": {
                "means": obs_norm.means.copy(),
                "variances": obs_norm.variances.copy(),
                "counts": obs_norm.counts.copy(),
            },
            "checkpoint_reason": reason,
        },
        tmp,
    )
    os.replace(tmp, path)


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("qsd_perceptron_critic_v6 requires CUDA")
    if not (0.0 <= args.rho < 1.0):
        raise ValueError("rho must lie in [0, 1)")
    if not (0.0 <= args.trace_lambda <= 1.0):
        raise ValueError("trace_lambda must lie in [0, 1]")
    if args.env_backend not in {"auto", "native", "threaded", "sync"}:
        raise ValueError("invalid env_backend")
    if args.ensemble_heads < 2:
        raise ValueError("ensemble_heads must be >= 2")
    if args.num_rounds < 1 or args.critic_updates_per_rollout % args.num_rounds != 0:
        raise ValueError("critic_updates_per_rollout must be divisible by num_rounds")
    round_upd = args.critic_updates_per_rollout // args.num_rounds
    if round_upd % args.critic_graph_block_size != 0:
        raise ValueError("per-round critic updates must be divisible by critic_graph_block_size")
    if args.next_policy_samples < 2 or args.next_policy_samples % 2 != 0:
        raise ValueError("next_policy_samples must be an even integer >= 2")
    if args.actor_val_states < 2:
        raise ValueError("actor_val_states must be >= 2")
    args.batch_size = args.num_envs * args.num_steps
    return args


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="highest" if args.torch_deterministic else "high",
        allow_tf32=not args.torch_deterministic,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover warmup and at least one rollout")

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path("runs") / run_name
    stopping = {"signal": None}

    def request_stop(number, _frame):
        stopping["signal"] = number

    previous_handlers = {num: signal.signal(num, request_stop) for num in (signal.SIGTERM, signal.SIGINT)}
    with ExitStack() as resources:
        for num, handler in previous_handlers.items():
            resources.callback(signal.signal, num, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()),
        )

        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        obs_shape = envs.single_observation_space.shape
        if len(obs_shape) != 1:
            raise ValueError("qsd_perceptron_critic_v6 expects flat observations")

        agent = PerceptronAgentV6(envs, args, device)
        rollout_engine = PosteriorZeroSyncRolloutEngineV6(agent, args, device)
        buffer = RobustRecencyLAPBufferV6(
            args.history_span,
            args.num_steps,
            args.num_envs,
            args.history_decay,
            agent.state_dim,
            agent.layout.act_total_dim,
            agent.action_dim,
            device,
        )
        critic_trainer = QSDPerceptronCriticTrainerV6(agent, buffer, args, device)
        actor_trainer = ActionFisherActorTrainerV6(agent, args, device)
        hindsight = KalmanHindsightTrustV6(args)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            store_transition_observations=False,
            non_blocking=args.non_blocking_transfers,
            fields={"raw_obs": obs_shape, "raw_next": obs_shape},
        )
        resources.callback(transfer.close)

        obs_norm = TrackingPooledObsNorm(args.num_envs, obs_shape)
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=None,
                act_fn=rollout_engine.act_warmup,
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
            )
            global_step, suppress = warm.transitions, warm.suppress_mask
            raw_obs_np = obs_norm.raw.copy()
        else:
            raw, _ = envs.reset(seed=args.seed)
            raw_obs_np = np.asarray(raw, dtype=np.float32).copy()
            obs_norm.normalize(raw_obs_np)
            global_step = 0

        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        print(
            f"initialized QSD PerceptronCritic v6 (Action-Fisher PCG): P={agent.layout.param_dim}, "
            f"credit={args.credit_mode}, particles={args.particle_mode}, trace_lambda={args.trace_lambda}, "
            f"rho={args.rho}, sigma_mode={args.sigma_mode}, steps={args.num_steps}, rounds={args.num_rounds}",
            flush=True,
        )

        frame_mean = obs_norm.means[0].astype(np.float32).copy()
        frame_std = np.sqrt(obs_norm.variances[0] + obs_norm.epsilon).astype(np.float32).copy()
        rollout_engine.set_obs_frame(frame_mean, frame_std)
        critic_trainer.set_obs_frame(frame_mean, frame_std)

        prev_done_np = np.zeros(args.num_envs, dtype=np.float32)
        rew_cpu = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
        term_cpu = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
        trunc_cpu = np.empty((args.num_steps, args.num_envs), dtype=np.float32)
        round_updates = args.critic_updates_per_rollout // args.num_rounds
        next_checkpoint = args.checkpoint_interval
        interval_start, interval_step = time.perf_counter(), global_step
        last_saved_step = -1

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break

            with timer.span("rollout", use_cuda=False):
                rollout_engine.begin_rollout()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    cur_raw_obs = raw_obs_np
                    actions = rollout_engine.step_act(step, cur_raw_obs, prev_done_np)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                with timer.span("normalize_transfer", use_cuda=False):
                    raw_trans = raw_transition_observations(raw_next, terminated, truncated, infos)
                    obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    rew_f = np.asarray(raw_rewards, dtype=np.float32)
                    term_f = np.asarray(terminated, dtype=np.float32)
                    trunc_f = np.asarray(truncated, dtype=np.float32)
                    rew_cpu[step] = rew_f
                    term_cpu[step] = term_f
                    trunc_cpu[step] = trunc_f
                    transfer.push(step, rew_f, term_f, trunc_f, raw_obs=cur_raw_obs, raw_next=raw_trans)
                    raw_obs_np = np.asarray(raw_next, dtype=np.float32)
                    prev_done_np = np.maximum(term_f, trunc_f)
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        val = float(info["episode"]["r"])
                        writer.add_scalar("charts/episodic_return", val, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        print(f"global_step={global_step}, episodic_return={val}", flush=True)

            with timer.span("targets"), torch.no_grad():
                rollout_engine.upload_rollout()
                batch = transfer.upload()
                b_x = ((batch.fields["raw_obs"].flatten(0, 1) - critic_trainer.obs_mean) / critic_trainer.obs_std).clamp(
                    -10.0, 10.0
                )
                if args.credit_mode == "backprop":
                    b_ctrl = rollout_engine.rollout_a_unit.reshape(args.batch_size, -1)
                else:
                    b_ctrl = agent.layout.reconstruct_e_node(
                        b_x, rollout_engine.rollout_u_exec.reshape(args.batch_size, -1), agent.mu, agent.sigma_node
                    )
                prefit_chunks = []
                for s0 in range(0, args.batch_size, 1024):
                    q_out = agent.q_values(b_x[s0 : s0 + 1024], b_ctrl[s0 : s0 + 1024], target=False)
                    prefit_chunks.append(q_out.mean(dim=0))
                prefit_v_np = torch.cat(prefit_chunks, dim=0).view(args.num_steps, args.num_envs).cpu().numpy()
                boot_np = np.concatenate((prefit_v_np[1:], prefit_v_np[-1:]), axis=0)
                mc_ret_np = compute_mc_returns_np(rew_cpu, term_cpu, trunc_cpu, boot_np, args.gamma)
                prefit_ev = explained_variance(
                    torch.as_tensor(prefit_v_np.reshape(-1), device=device),
                    torch.as_tensor(mc_ret_np.reshape(-1), device=device),
                )

                frame_mean = obs_norm.means[0].astype(np.float32).copy()
                frame_std = np.sqrt(obs_norm.variances[0] + obs_norm.epsilon).astype(np.float32).copy()
                rollout_engine.set_obs_frame(frame_mean, frame_std)
                critic_trainer.set_obs_frame(frame_mean, frame_std)

                buffer.add_rollout(
                    batch.fields["raw_obs"],
                    batch.fields["raw_next"],
                    rollout_engine.rollout_u_exec,
                    rollout_engine.rollout_a_unit,
                    batch.rewards,
                    batch.terminations,
                    batch.truncations,
                )

            if stopping["signal"] is not None:
                break

            critic_metrics_acc = torch.zeros_like(critic_trainer.block_metrics)
            critic_updates_iter = 0
            actor_metrics = {}
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    cm_rnd, n_upd = critic_trainer.train_round(round_updates)
                    critic_metrics_acc.add_(cm_rnd / float(args.num_rounds))
                    critic_updates_iter += n_upd
                with timer.span("update"):
                    if iteration >= args.actor_warmup_rollouts:
                        is_last = rnd == args.num_rounds - 1
                        actor_metrics = actor_trainer.update(
                            buffer,
                            critic_trainer,
                            hindsight,
                            run_hindsight=(rnd == 0),
                            record_hindsight=is_last,
                            update_particles=is_last,
                        )

            with timer.span("diagnostics"), torch.no_grad():
                sn = agent.sigma_node
                layout = agent.layout
                diag = {
                    **{f"critic/{name}": val for name, val in zip(critic_trainer.metric_names, critic_metrics_acc)},
                    "critic/prefit_ev": prefit_ev,
                    "critic/trace_mean": critic_trainer.cached_trace_mean,
                    "sigma/l1_mean": sn[layout.u1_sl].mean(),
                    "sigma/l2_mean": sn[layout.u2_sl].mean(),
                    "sigma/l3_mean": sn[layout.u3_sl].mean(),
                    "sigma/l1_min": sn[layout.u1_sl].min(),
                    "sigma/l2_min": sn[layout.u2_sl].min(),
                    "sigma/l3_min": sn[layout.u3_sl].min(),
                    "sigma/l1_max": sn[layout.u1_sl].max(),
                    "sigma/l2_max": sn[layout.u2_sl].max(),
                    "sigma/l3_max": sn[layout.u3_sl].max(),
                    "policy/mu_norm": agent.mu.norm(),
                    **actor_metrics,
                }
                scalars = gather_metrics(diag)

            now = time.perf_counter()
            sps = int((global_step - interval_step) / max(now - interval_start, 1e-6))
            interval_start, interval_step = now, global_step
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("training/critic_updates", critic_trainer.updates, global_step)
            writer.add_scalar("training/target_version", critic_trainer.target_version, global_step)
            for tag, val in scalars.items():
                writer.add_scalar(tag, val, global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()

            if iteration <= 5 or iteration % 15 == 0:
                print(
                    f"iter={iteration} step={global_step} sps={sps} "
                    f"kl={scalars.get('actor/kl_true', 0.0):.4f}/{scalars.get('actor/delta_kl_target', 0.0):.3f} "
                    f"beh_kl={scalars.get('policy/behavior_kl_from_mean', 0.0):.2f} "
                    f"ssh={scalars.get('actor/sigma_kl_share', 0.0):.3f} "
                    f"pcg={scalars.get('actor/pcg_iters', 0.0):.0f}({scalars.get('actor/pcg_res', 0.0):.1e}) "
                    f"s1={scalars['sigma/l1_mean']:.3f} s2={scalars['sigma/l2_mean']:.3f} s3={scalars['sigma/l3_mean']:.3f} "
                    f"astd={scalars.get('actor/action_std_induced', 0.0):.3f} "
                    f"da={scalars.get('actor/da_rms', 0.0):.4f} "
                    f"td={scalars['critic/absolute_td']:.2f} ev={scalars['critic/prefit_ev']:.2f} "
                    f"beta={scalars.get('hindsight/pess_beta', 0.0):.2f} ccal={scalars.get('hindsight/c_cal', 1.0):.2f}",
                    flush=True,
                )

            if args.save_model and args.checkpoint_interval > 0 and global_step >= next_checkpoint:
                save_checkpoint(run_dir / f"checkpoint_{global_step}.pt", args, global_step, iteration, agent, obs_norm, "periodic")
                last_saved_step = global_step
                next_checkpoint += args.checkpoint_interval

        if args.save_model and global_step > 0:
            reason = "signal" if stopping["signal"] is not None else "final"
            if last_saved_step != global_step:
                save_checkpoint(run_dir / f"checkpoint_{global_step}.pt", args, global_step, iteration, agent, obs_norm, reason)
            save_checkpoint(run_dir / "checkpoint.pt", args, global_step, iteration, agent, obs_norm, reason)
            print(f"saved final checkpoint ({reason}) at global_step={global_step}", flush=True)


if __name__ == "__main__":
    main()
