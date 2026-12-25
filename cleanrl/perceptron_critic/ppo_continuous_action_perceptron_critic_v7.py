"""Perceptron Critic v7: Pure Twin-Q SALE + Row-Space Detached PC Credit + Action-Space Fisher PCG + Perron-Frobenius Precision Majorizer.

Key ideas & novelty:
1. Pure Twin-Q (K=2) TD7 SALE critic on raw actions a = tanh(u3) (zero 134D du critic, zero 8-head
   ensemble/prior) with recency-weighted LAP ring buffer, start-of-segment hard target updates,
   canonical GPU obs/reward re-normalization, and block-captured CUDA-graph updates.
2. Per-trajectory CPU weight-sampled exploration (zero action noise, zero per-step GPU syncs) with
   static antithetic pairing (2e, 2e+1) and paired staggered episode phases.
3. Precision-linear per-perceptron variance sigma_i = sqrt(v0_i / (1 + softplus(theta_i))) with exact
   zero readout mean init (W3=0, b3=0 -> zero iter-1 trunk shock), zero box clamps, and zero entropy
   bonus.
4. Zero-actor-autograd detached per-perceptron credit:
   - Row-space mean-pass local PC sweep (pc_mean) kills the dSigma/dmu nullspace KL-overshoot exploit.
   - Local noisy settling (pc_noisy) or Haar-orthogonal 6D Stein curvature contraction (stein6d) gives
     zero-autograd per-perceptron precision credit g_theta = c * g_ls (with exact autograd controls).
5. Exact induced 6x6 Action-Space Fisher PCG (full 64x64 PSD K-FAC preconditioner + sigma_act-scaled
   trunk damping) paired with exact Perron-Frobenius diagonal majorizer F_maj_theta = 2 c^2 p_node
   (guaranteed PSD Loewner upper bound -> zero sign flips in d_theta), exact FP64 KL_act bisection,
   CRN paired-MC validation, and optional guarded Kalman HindsightTrust.

Hypothesis:
Combining a clean Twin-Q SALE action critic with row-space detached per-perceptron credit, exact
action-space Fisher geometry, and Perron-Frobenius precision majorization preserves pure weight-space
exploration without nullspace KL overshoot, sigma sign-flips, or high-dimensional du-critic dilution.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import random
import signal
import threading
import time
from collections import deque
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
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm, PooledRewardNorm, make_raw_continuous_env, ufunc_clip

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))

# Probe-space Kalman filter priors (self-contained)
_PROBE_MU0 = (1.0, 0.5)
_PROBE_P0 = ((1.0, 0.0), (0.0, 1.0))
_PROBE_Q0 = (0.01, 0.01)
_PROBE_R0 = ((0.05, 0.04), (0.04, 0.05))


@contextmanager
def exact_fp32_matmul():
    """Force exact IEEE-754 FP32 matmuls (24-bit mantissa) so TF32 never breaks Fisher symmetry."""
    prev_cuda = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_cuda
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def avg_l1_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """TD7 / SALE AvgL1Norm: scale each row to unit mean absolute value."""
    return x / x.abs().mean(dim=-1, keepdim=True).clamp_min(eps)


def lap_huber_sum_heads(td_loss: torch.Tensor, min_priority: float = 1.0) -> torch.Tensor:
    """Exact TD7 LAP Huber loss summed across K=2 heads and averaged over batch."""
    h = torch.where(td_loss < min_priority, 0.5 * td_loss.square(), min_priority * td_loss)
    return h.sum(dim=0).mean()


def raw_transition_observations(
    raw_next: np.ndarray,
    terminations: np.ndarray,
    truncations: np.ndarray,
    infos: dict,
) -> np.ndarray:
    """Extract true pre-reset transition observations on completed episodes."""
    if not (np.count_nonzero(terminations) or np.count_nonzero(truncations)):
        return raw_next
    transition = np.array(raw_next, copy=True)
    finals, masks = infos.get("final_observation"), infos.get("_final_observation")
    if finals is None:
        raise RuntimeError("completed transition missing final_observation")
    for idx in np.flatnonzero(np.logical_or(terminations, truncations)):
        if (masks is not None and not masks[idx]) or finals[idx] is None:
            raise RuntimeError(f"completed environment {idx} missing final observation")
        transition[idx] = finals[idx]
    return transition


def compute_paired_phase_offsets(num_envs: int, horizon: int, seed: int, antithetic_episodes: bool) -> np.ndarray:
    """Compute staggered episode phases; pairs (2e, 2e+1) synchronously when antithetic_episodes is enabled."""
    if antithetic_episodes and num_envs >= 2 and num_envs % 2 == 0:
        half_offsets = compute_phase_offsets(num_envs // 2, horizon, seed)
        return np.repeat(half_offsets, 2)
    return compute_phase_offsets(num_envs, horizon, seed)


# =============================================================================
# Self-Contained Kalman / EM Probe-Space Hindsight Trust Solver
# =============================================================================
def inverse_mills_ratio(z: float) -> float:
    z = float(z)
    if z <= 0.0:
        return math.sqrt(2.0 / math.pi) / float(erfcx(-z / math.sqrt(2.0)))
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return phi / (0.5 * math.erfc(-z / math.sqrt(2.0)))


def _probe_matrix(r1: float, rh: float) -> np.ndarray:
    return np.array([[1.0, -r1], [1.0, -rh]], dtype=np.float64)


def _symmetric_np(m: np.ndarray) -> np.ndarray:
    return 0.5 * (m + m.T)


def probe_kalman_rts(z1, z2, r1, rh, Q, R, mu0, P0):
    z = np.stack([np.asarray(z1, np.float64), np.asarray(z2, np.float64)], -1)
    r1, rh = np.asarray(r1, np.float64), np.asarray(rh, np.float64)
    Q, R = np.asarray(Q, np.float64), np.asarray(R, np.float64)
    t_len, eye = len(z), np.eye(2)
    mu_pred, P_pred = np.empty((t_len, 2)), np.empty((t_len, 2, 2))
    mu_filt, P_filt = np.empty((t_len, 2)), np.empty((t_len, 2, 2))
    nis = np.empty(t_len)
    loglik = 0.0
    mu, P = np.asarray(mu0, np.float64).copy(), np.asarray(P0, np.float64).copy()
    for t in range(t_len):
        if t:
            mu, P = mu_filt[t - 1], P_filt[t - 1] + Q
        mu_pred[t], P_pred[t] = mu, P
        H = _probe_matrix(r1[t], rh[t])
        err = z[t] - H @ mu
        PH = P @ H.T
        S = _symmetric_np(H @ PH + R)
        L = np.linalg.cholesky(S)
        w = np.linalg.solve(L, err)
        nis[t] = w @ w
        loglik -= math.log(2.0 * math.pi) + math.log(L[0, 0] * L[1, 1]) + 0.5 * nis[t]
        K = np.linalg.solve(S, PH.T).T
        IKH = eye - K @ H
        mu_filt[t] = mu + K @ err
        P_filt[t] = _symmetric_np(IKH @ P @ IKH.T + K @ R @ K.T)
    mu_s, P_s, P_c = mu_filt.copy(), P_filt.copy(), np.zeros((t_len, 2, 2))
    for t in range(t_len - 2, -1, -1):
        J = np.linalg.solve(P_pred[t + 1], P_filt[t]).T
        mu_s[t] = mu_filt[t] + J @ (mu_s[t + 1] - mu_pred[t + 1])
        P_s[t] = _symmetric_np(P_filt[t] + J @ (P_s[t + 1] - P_pred[t + 1]) @ J.T)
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
    R_new = _symmetric_np(R_new / len(z)) + floor * np.eye(2)
    if len(z) > 1:
        dx = mu_s[1:] - mu_s[:-1]
        q = (dx * dx + np.einsum("tii->ti", P_s[1:] + P_s[:-1] - 2.0 * P_c[1:])).mean(0)
        Q_new = np.diag(np.maximum(q, floor))
    else:
        Q_new = np.asarray(Q, np.float64).copy()
    return Q_new, R_new, out["loglik"]


def bayes_trust_radius(mu, P, eps_min=0.005, eps_max=0.12):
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
    eps_max=0.12,
    growth=1.5,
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


# =============================================================================
# CLI Arguments
# =============================================================================
@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = False
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8_000_000
    num_envs: int = 16
    num_steps: int = 1024
    gamma: float = 0.99
    obs_clip: float = 10.0
    use_reward_norm: bool = True
    reward_clip: float = 10.0

    # Actor: 3-Layer Dense Tanh MLP with Precision-Linear Per-Perceptron Weight Variance
    actor_hidden_dim: int = 64
    init_sigma_hidden: float = 0.10
    init_sigma_out: float = 0.75
    antithetic_episodes: bool = True

    # Detached Per-Perceptron Credit Modes
    credit_mode: Literal["pc_mean", "exact"] = "pc_mean"
    sigma_credit: Literal["pc_noisy", "stein6d", "exact"] = "pc_noisy"
    actor_grad_pairs: int = 2
    stein_pairs: int = 3
    actor_grad_chunk_size: int = 4096
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5

    # Pure Twin-Q (K=2) TD7 SALE Critic & Recency-Weighted LAP Ring Buffer
    hidden_dim: int = 256
    zs_dim: int = 256
    encoder_lr: float = 3e-4
    critic_lr: float = 3e-4
    critic_batch_size: int = 256
    num_rounds: int = 2
    critic_updates_per_rollout: int = 1024
    critic_graph_block_size: int = 16
    target_update_samples: int = 65536
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4
    history_span: int = 4
    history_decay: float = 0.50
    next_policy_samples: int = 4

    # Exact Action-Space Fisher PCG + Perron-Frobenius Precision Majorizer + Optional Guarded Trust
    actor_fisher_damping: float = 1e-3
    trunk_damp_scale: bool = True
    trunk_damp_mult: float = 1.0
    damp_ref_sigma: float = 0.50
    tp_damp: float = 2e-5
    pcg_iters: int = 80
    pcg_tol: float = 1e-4
    pcg_check_interval: int = 8
    kl_jitter: float = 1e-6
    actor_kl_target: float = 0.03
    actor_kl_margin: float = 1e-6
    actor_val_states: int = 4096
    actor_val_pairs: int = 4
    actor_gain_se_mult: float = 2.0
    trust_adapt: bool = False
    trust_min_kl: float = 0.005
    trust_max_kl: float = 0.12
    trust_growth: float = 1.5
    trust_min_g_se: float = 2.0
    trust_z_max: float = 5.0

    # Environment, compilation & checkpointing
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    capture_video: bool = False
    save_model: bool = True
    checkpoint_interval: int = 2_000_000
    log_interval: int = 10

    # Runtime-derived fields
    batch_size: int = 0
    num_iterations: int = 0


# =============================================================================
# Pooled Observation Tracking Normalizer
# =============================================================================
class TrackingPooledObsNorm(PooledObsNorm):
    """Lossless pooled obs normalizer capturing latest post-reset raw observations for warmup parity."""

    def __init__(self, num_envs: int, obs_shape: tuple[int, ...], epsilon: float = 1e-8, clip: float = 10.0):
        super().__init__(num_envs, obs_shape, epsilon=epsilon, clip=clip)
        self.obs_shape = tuple(obs_shape)
        self.raw = np.zeros((num_envs,) + self.obs_shape, dtype=np.float32)

    def normalize(self, obs, rows=None, out_dtype=np.float32):
        obs_arr = np.asarray(obs, dtype=np.float32)
        if rows is None:
            self.raw[...] = obs_arr
        else:
            self.raw[rows] = obs_arr
        return super().normalize(obs, rows=rows, out_dtype=out_dtype)

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        mean = self.means[0].astype(np.float32, copy=True)
        std = np.sqrt(self.variances[0] + self.epsilon).astype(np.float32, copy=True)
        return mean, std

    def state_dict_np(self) -> dict[str, np.ndarray]:
        return {
            "means": self.means.copy(),
            "variances": self.variances.copy(),
            "counts": self.counts.copy(),
        }

    def load_state_dict_np(self, state: dict[str, np.ndarray | torch.Tensor]) -> None:
        for key in ("means", "variances", "counts"):
            val = state[key]
            arr = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
            target = getattr(self, key)
            if arr.shape == target.shape:
                target[...] = arr
            elif arr.ndim >= 1 and arr.shape[1:] == target.shape[1:]:
                target[...] = arr[0]
            else:
                raise ValueError(f"incompatible shape for obs_norm.{key}: {arr.shape} vs {target.shape}")


def rew_norm_state_dict_np(rew_norm: PooledRewardNorm | None) -> dict[str, np.ndarray] | None:
    if rew_norm is None:
        return None
    return {
        "returns": rew_norm.returns.copy(),
        "means": rew_norm.means.copy(),
        "variances": rew_norm.variances.copy(),
        "counts": rew_norm.counts.copy(),
    }


def load_rew_norm_state_dict_np(
    rew_norm: PooledRewardNorm | None, state: dict[str, np.ndarray | torch.Tensor] | None
) -> None:
    if rew_norm is None or state is None:
        return
    for key in ("returns", "means", "variances", "counts"):
        val = state[key]
        arr = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
        target = getattr(rew_norm, key)
        if arr.shape == target.shape:
            target[...] = arr
        elif arr.ndim >= 1 and arr.shape[1:] == target.shape[1:]:
            target[...] = arr[0]
        else:
            raise ValueError(f"incompatible shape for rew_norm.{key}: {arr.shape} vs {target.shape}")


# =============================================================================
# Actor: Dense 3-Layer Tanh MLP with Precision-Linear Per-Perceptron Variance
# =============================================================================
class PerceptronActorV7(nn.Module):
    """Dense 3-layer S -> H -> H -> A Tanh MLP with flat mean mu and precision-linear theta."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        init_sigma_hidden: float = 0.10,
        init_sigma_out: float = 0.75,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        obs_clip: float = 10.0,
    ):
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_dim = int(action_dim)
        self.num_perceptrons = 2 * self.hidden_dim + self.action_dim
        self.obs_clip = float(obs_clip)
        self.init_sigma_hidden = float(init_sigma_hidden)
        self.init_sigma_out = float(init_sigma_out)

        h, s, a = self.hidden_dim, self.state_dim, self.action_dim
        self.u1_sl = slice(0, h)
        self.u2_sl = slice(h, 2 * h)
        self.u3_sl = slice(2 * h, self.num_perceptrons)
        self.u_slices = (self.u1_sl, self.u2_sl, self.u3_sl)

        specs = (
            ("w1", (h, s)),
            ("b1", (h,)),
            ("w2", (h, h)),
            ("b2", (h,)),
            ("w3", (a, h)),
            ("b3", (a,)),
        )
        self.param_names = tuple(k for k, _ in specs)
        self.param_shapes = tuple(sh for _, sh in specs)
        slices = []
        off = 0
        for _, sh in specs:
            sz = int(math.prod(sh))
            slices.append(slice(off, off + sz))
            off += sz
        self.param_slices = tuple(slices)
        self.w1_sl, self.b1_sl, self.w2_sl, self.b2_sl, self.w3_sl, self.b3_sl = self.param_slices
        self.param_dim = off

        # Exact init: orthogonal(sqrt(2)) trunk, ZERO readout mean (W3=0, b3=0 -> zero iter-1 trunk shock!)
        w1 = torch.empty((h, s), dtype=torch.float32)
        nn.init.orthogonal_(w1, gain=math.sqrt(2.0))
        b1 = torch.zeros((h,), dtype=torch.float32)
        w2 = torch.empty((h, h), dtype=torch.float32)
        nn.init.orthogonal_(w2, gain=math.sqrt(2.0))
        b2 = torch.zeros((h,), dtype=torch.float32)
        w3 = torch.zeros((a, h), dtype=torch.float32)
        b3 = torch.zeros((a,), dtype=torch.float32)
        self.register_buffer("mu", self.pack_mu(w1, b1, w2, b2, w3, b3))

        # Per-perceptron precision parameter theta (M,), initialized to 0.0 -> nu(0) = 1 + ln(2)
        nu0 = 1.0 + math.log(2.0)
        v0 = torch.empty((self.num_perceptrons,), dtype=torch.float32)
        v0[: 2 * h].fill_((self.init_sigma_hidden**2) * nu0)
        v0[2 * h :].fill_((self.init_sigma_out**2) * nu0)
        self.register_buffer("v0", v0)
        self.register_buffer("theta", torch.zeros((self.num_perceptrons,), dtype=torch.float32))

        low = (
            np.full(a, -1.0, dtype=np.float32)
            if action_low is None
            else np.asarray(action_low, dtype=np.float32).reshape(-1)
        )
        high = (
            np.full(a, 1.0, dtype=np.float32)
            if action_high is None
            else np.asarray(action_high, dtype=np.float32).reshape(-1)
        )
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("action bounds must be finite and strictly ordered")
        self.register_buffer("action_low", torch.as_tensor(low.copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.copy(), dtype=torch.float32))
        self.register_buffer("action_mid", 0.5 * (self.action_low + self.action_high))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))

    def split_mu(self, mu: torch.Tensor | None = None):
        p = self.mu if mu is None else mu
        h, s, a = self.hidden_dim, self.state_dim, self.action_dim
        w1 = p[self.w1_sl].view(h, s)
        b1 = p[self.b1_sl]
        w2 = p[self.w2_sl].view(h, h)
        b2 = p[self.b2_sl]
        w3 = p[self.w3_sl].view(a, h)
        b3 = p[self.b3_sl]
        return w1, b1, w2, b2, w3, b3

    @staticmethod
    def pack_mu(w1, b1, w2, b2, w3, b3) -> torch.Tensor:
        return torch.cat(
            (w1.reshape(-1), b1.reshape(-1), w2.reshape(-1), b2.reshape(-1), w3.reshape(-1), b3.reshape(-1)),
            dim=0,
        )

    @staticmethod
    def r_scale(h_aug: torch.Tensor) -> torch.Tensor:
        return h_aug.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

    def sigma_and_c(self, theta: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (sigma, c = d(log sigma)/d(theta)) with nu = 1 + softplus(theta), zero clamps."""
        th = self.theta if theta is None else theta
        nu = 1.0 + F.softplus(th)
        v0 = self.v0.to(dtype=th.dtype)
        sigma = (v0 / nu).sqrt()
        c = -0.5 * torch.sigmoid(th) / nu
        return sigma, c

    def forward_mean_pass(self, x: torch.Tensor, mu: torch.Tensor | None = None):
        """Deterministic mean forward pass returning (u3, (h1, dh1, h2, dh2))."""
        w1, b1, w2, b2, w3, b3 = self.split_mu(mu)
        u1 = F.linear(x, w1, b1)
        h1 = torch.tanh(u1)
        dh1 = 1.0 - h1.square()
        u2 = F.linear(h1, w2, b2)
        h2 = torch.tanh(u2)
        dh2 = 1.0 - h2.square()
        u3 = F.linear(h2, w3, b3)
        return u3, (h1, dh1, h2, dh2)

    @torch.no_grad()
    def act_unit_mean(self, x: torch.Tensor, mu: torch.Tensor | None = None) -> torch.Tensor:
        u3, _ = self.forward_mean_pass(x, mu)
        return torch.tanh(u3)

    @torch.no_grad()
    def act_mean(
        self, raw_obs: torch.Tensor, obs_mean: torch.Tensor, obs_std: torch.Tensor
    ) -> torch.Tensor:
        x = ((raw_obs - obs_mean) / obs_std).clamp(-self.obs_clip, self.obs_clip)
        return self.act_unit_mean(x) * self.action_half + self.action_mid

    def forward_local_reparam(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        xi: torch.Tensor,
    ):
        """Exact 3-layer marginal of independent Gaussian weight draws dW_{l,i,j} ~ N(0, sigma_{l,i}^2 / d_in)."""
        w1, b1, w2, b2, w3, b3 = self.split_mu(mu)
        n = x.shape[0]
        ones = torch.ones((n, 1), dtype=x.dtype, device=x.device)

        sig1 = sigma[self.u1_sl].unsqueeze(0)
        sig2 = sigma[self.u2_sl].unsqueeze(0)
        sig3 = sigma[self.u3_sl].unsqueeze(0)
        xi1 = xi[:, self.u1_sl]
        xi2 = xi[:, self.u2_sl]
        xi3 = xi[:, self.u3_sl]

        h0 = torch.cat((x, ones), dim=-1)
        r1 = self.r_scale(h0)
        du1 = (sig1 * r1) * xi1
        u1 = F.linear(x, w1, b1) + du1
        h1 = torch.tanh(u1)

        h1_aug = torch.cat((h1, ones), dim=-1)
        r2 = self.r_scale(h1_aug)
        du2 = (sig2 * r2) * xi2
        u2 = F.linear(h1, w2, b2) + du2
        h2 = torch.tanh(u2)

        h2_aug = torch.cat((h2, ones), dim=-1)
        r3 = self.r_scale(h2_aug)
        du3 = (sig3 * r3) * xi3
        u3 = F.linear(h2, w3, b3) + du3
        a = torch.tanh(u3)
        return a, (u1, u2, u3), (h1, h2), (du1, du2, du3)

    def compute_induced_action_law(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        *,
        kl_jitter: float = 1e-6,
    ):
        """Exact linearized induced action Gaussian (u3, Sigma, (h1, dh1, h2, dh2, J_s)) under IEEE FP32."""
        with exact_fp32_matmul():
            w1, b1, w2, b2, w3, b3 = self.split_mu(mu)
            n = x.shape[0]
            h, a = self.hidden_dim, self.action_dim
            ones = torch.ones((n, 1), dtype=x.dtype, device=x.device)

            h0 = torch.cat((x, ones), dim=-1)
            r1 = self.r_scale(h0)
            u1 = F.linear(x, w1, b1)
            h1 = torch.tanh(u1)
            dh1 = 1.0 - h1.square()

            h1_aug = torch.cat((h1, ones), dim=-1)
            r2 = self.r_scale(h1_aug)
            u2 = F.linear(h1, w2, b2)
            h2 = torch.tanh(u2)
            dh2 = 1.0 - h2.square()

            h2_aug = torch.cat((h2, ones), dim=-1)
            r3 = self.r_scale(h2_aug)
            u3 = F.linear(h2, w3, b3)

            j32 = w3.unsqueeze(0) * dh2.unsqueeze(1)  # (N, A, H)
            j31 = torch.matmul(j32, w2) * dh1.unsqueeze(1)  # (N, A, H)

            sig1 = sigma[self.u1_sl]
            sig2 = sigma[self.u2_sl]
            sig3 = sigma[self.u3_sl]

            js1 = j31 * (sig1.view(1, 1, h) * r1.unsqueeze(-1))  # (N, A, H)
            js2 = j32 * (sig2.view(1, 1, h) * r2.unsqueeze(-1))  # (N, A, H)
            js3 = torch.diag_embed(sig3.unsqueeze(0) * r3)  # (N, A, A)
            j_s = torch.cat((js1, js2, js3), dim=-1)  # (N, A, M)

            eye_a = torch.eye(a, dtype=j_s.dtype, device=j_s.device).unsqueeze(0)
            sigma_mat = torch.bmm(j_s, j_s.transpose(1, 2))
            if kl_jitter > 0.0:
                sigma_mat = sigma_mat + float(kl_jitter) * eye_a
            sigma_mat = 0.5 * (sigma_mat + sigma_mat.transpose(1, 2))
            return u3, sigma_mat, (h1, dh1, h2, dh2, j_s)


@torch.no_grad()
def exact_gaussian_kl_fp64(
    m_old: torch.Tensor,
    sig_old: torch.Tensor,
    m_new: torch.Tensor,
    sig_new: torch.Tensor,
    *,
    jitter: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact diffeomorphism-invariant FP64 KL(N(m_old, sig_old) || N(m_new, sig_new)) -> (total, mean, cov)."""
    d = m_old.shape[-1]
    s_o = 0.5 * (sig_old.double() + sig_old.double().transpose(-1, -2))
    s_n = 0.5 * (sig_new.double() + sig_new.double().transpose(-1, -2))
    if jitter > 0.0:
        eye = torch.eye(d, dtype=torch.float64, device=m_old.device).unsqueeze(0)
        s_o = s_o + float(jitter) * eye
        s_n = s_n + float(jitter) * eye
    du = (m_new - m_old).double()
    L_o = torch.linalg.cholesky(s_o)
    L_n = torch.linalg.cholesky(s_n)
    w_mean = torch.linalg.solve_triangular(L_n, du.unsqueeze(-1), upper=False).squeeze(-1)
    term_mean = w_mean.square().sum(dim=-1)
    W_cov = torch.linalg.solve_triangular(L_n, L_o, upper=False)
    term_tr = W_cov.square().sum(dim=(-2, -1))
    logdet_diff = 2.0 * (
        torch.diagonal(L_n, dim1=-2, dim2=-1).log().sum(dim=-1)
        - torch.diagonal(L_o, dim1=-2, dim2=-1).log().sum(dim=-1)
    )
    kl_mean = (0.5 * term_mean).clamp_min(0.0).mean()
    kl_cov = (0.5 * (term_tr - float(d) + logdet_diff)).clamp_min(0.0).mean()
    kl_total = (0.5 * (term_mean + term_tr - float(d) + logdet_diff)).clamp_min(0.0).mean()
    return kl_total, kl_mean, kl_cov


# =============================================================================
# Per-Trajectory Weight-Sampled CPU Rollout Engine (Static Antithetic Pairing)
# =============================================================================
class TrajectoryWeightRolloutEngineV7:
    """Zero-GPU-sync CPU dense 3-layer weight-sampled rollout engine with static (2e, 2e+1) antithetic pairing."""

    def __init__(
        self,
        actor: PerceptronActorV7,
        num_envs: int,
        num_steps: int,
        device: torch.device,
        *,
        action_shape: tuple[int, ...] | None = None,
        seed: int = 1,
        antithetic_episodes: bool = True,
        obs_clip: float = 10.0,
        non_blocking_transfers: bool = False,
    ):
        self.actor = actor
        self.num_envs = int(num_envs)
        self.num_steps = int(num_steps)
        self.device = device
        self.state_dim = actor.state_dim
        self.hidden_dim = actor.hidden_dim
        self.action_dim = actor.action_dim
        self.action_shape = (self.action_dim,) if action_shape is None else tuple(action_shape)
        self.antithetic_episodes = bool(antithetic_episodes) and (self.num_envs % 2 == 0)
        self.obs_clip = float(obs_clip)
        self.non_blocking_transfers = bool(non_blocking_transfers)
        self.rng = np.random.default_rng(int(seed) + 10_007)

        self._aug_shapes = (
            (self.hidden_dim, self.state_dim + 1),
            (self.hidden_dim, self.hidden_dim + 1),
            (self.action_dim, self.hidden_dim + 1),
        )
        self._inv_sqrt_in = (
            np.float32(1.0 / math.sqrt(float(self.state_dim + 1))),
            np.float32(1.0 / math.sqrt(float(self.hidden_dim + 1))),
            np.float32(1.0 / math.sqrt(float(self.hidden_dim + 1))),
        )
        self.mu_aug = [np.zeros(sh, dtype=np.float32) for sh in self._aug_shapes]
        self.sigma = [
            np.ones(self.hidden_dim, dtype=np.float32),
            np.ones(self.hidden_dim, dtype=np.float32),
            np.ones(self.action_dim, dtype=np.float32),
        ]
        self.eps_w = [np.zeros((self.num_envs,) + sh, dtype=np.float32) for sh in self._aug_shapes]
        self.W = [np.zeros((self.num_envs,) + sh, dtype=np.float32) for sh in self._aug_shapes]

        self.obs_mean = np.zeros(self.state_dim, dtype=np.float32)
        self.obs_std = np.ones(self.state_dim, dtype=np.float32)
        self.act_mid = actor.action_mid.detach().cpu().numpy().astype(np.float32, copy=True)
        self.act_half = actor.action_half.detach().cpu().numpy().astype(np.float32, copy=True)

        # Preallocated scratch arrays for zero-allocation stepping
        self._x_scratch = np.empty((self.num_envs, self.state_dim), dtype=np.float32)
        self._h0_aug = np.ones((self.num_envs, self.state_dim + 1), dtype=np.float32)
        self._h1_aug = np.ones((self.num_envs, self.hidden_dim + 1), dtype=np.float32)
        self._h2_aug = np.ones((self.num_envs, self.hidden_dim + 1), dtype=np.float32)
        self._u1 = np.empty((self.num_envs, self.hidden_dim, 1), dtype=np.float32)
        self._u2 = np.empty((self.num_envs, self.hidden_dim, 1), dtype=np.float32)
        self._u3 = np.empty((self.num_envs, self.action_dim, 1), dtype=np.float32)
        self._a_unit_step = np.empty((self.num_envs, self.action_dim), dtype=np.float32)

        # Pinned host action buffer uploaded once per rollout
        self._a_host = torch.empty(
            (self.num_steps, self.num_envs, self.action_dim), dtype=torch.float32, pin_memory=True
        )
        self._a_np = self._a_host.numpy()
        self.rollout_a_unit = torch.empty(
            (self.num_steps, self.num_envs, self.action_dim), dtype=torch.float32, device=device
        )

        self.sync_from_actor(actor, recompute_weights=False)
        self.reset_all_weights()

    def set_obs_frame(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.obs_mean[...] = np.asarray(mean, dtype=np.float32)
        self.obs_std[...] = np.asarray(std, dtype=np.float32)

    @torch.no_grad()
    def sync_from_actor(self, actor: PerceptronActorV7 | None = None, *, recompute_weights: bool = True) -> None:
        act = self.actor if actor is None else actor
        w1, b1, w2, b2, w3, b3 = act.split_mu()
        self.mu_aug[0][:, :-1] = w1.detach().cpu().numpy()
        self.mu_aug[0][:, -1] = b1.detach().cpu().numpy()
        self.mu_aug[1][:, :-1] = w2.detach().cpu().numpy()
        self.mu_aug[1][:, -1] = b2.detach().cpu().numpy()
        self.mu_aug[2][:, :-1] = w3.detach().cpu().numpy()
        self.mu_aug[2][:, -1] = b3.detach().cpu().numpy()
        sig, _ = act.sigma_and_c()
        sig_np = sig.detach().cpu().numpy()
        for l, sl in enumerate(act.u_slices):
            self.sigma[l][...] = sig_np[sl]
        if recompute_weights:
            self._recompute_all_weights()

    def _recompute_all_weights(self) -> None:
        for l in range(3):
            scale = (self.sigma[l] * self._inv_sqrt_in[l])[None, :, None]
            np.multiply(self.eps_w[l], scale, out=self.W[l])
            self.W[l] += self.mu_aug[l][None, :, :]

    def _recompute_env_weight(self, env_idx: int) -> None:
        for l in range(3):
            scale = (self.sigma[l] * self._inv_sqrt_in[l])[:, None]
            self.W[l][env_idx] = self.mu_aug[l] + scale * self.eps_w[l][env_idx]

    def _draw_fresh_eps(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.rng.standard_normal(self._aug_shapes[0]).astype(np.float32),
            self.rng.standard_normal(self._aug_shapes[1]).astype(np.float32),
            self.rng.standard_normal(self._aug_shapes[2]).astype(np.float32),
        )

    def reset_all_weights(self) -> None:
        """Draw fresh episode weight perturbations across all envs (statically paired when antithetic)."""
        if self.antithetic_episodes:
            for p in range(self.num_envs // 2):
                i0, i1 = 2 * p, 2 * p + 1
                e0, e1, e2 = self._draw_fresh_eps()
                for l, arr in enumerate((e0, e1, e2)):
                    self.eps_w[l][i0] = arr
                    self.eps_w[l][i1] = -arr
        else:
            for i in range(self.num_envs):
                e0, e1, e2 = self._draw_fresh_eps()
                for l, arr in enumerate((e0, e1, e2)):
                    self.eps_w[l][i] = arr
        self._recompute_all_weights()

    def redraw_envs(self, done_mask: np.ndarray) -> None:
        """Redraw weight perturbations strictly for done envs; pairs (2e, 2e+1) when both reset together."""
        mask = np.asarray(done_mask, dtype=bool)
        if not np.any(mask):
            return
        if self.antithetic_episodes:
            for p in range(self.num_envs // 2):
                i0, i1 = 2 * p, 2 * p + 1
                d0, d1 = bool(mask[i0]), bool(mask[i1])
                if d0 and d1:
                    e0, e1, e2 = self._draw_fresh_eps()
                    for l, arr in enumerate((e0, e1, e2)):
                        self.eps_w[l][i0] = arr
                        self.eps_w[l][i1] = -arr
                    self._recompute_env_weight(i0)
                    self._recompute_env_weight(i1)
                elif d0:
                    e0, e1, e2 = self._draw_fresh_eps()
                    for l, arr in enumerate((e0, e1, e2)):
                        self.eps_w[l][i0] = arr
                    self._recompute_env_weight(i0)
                elif d1:
                    e0, e1, e2 = self._draw_fresh_eps()
                    for l, arr in enumerate((e0, e1, e2)):
                        self.eps_w[l][i1] = arr
                    self._recompute_env_weight(i1)
        else:
            for idx in np.flatnonzero(mask):
                i = int(idx)
                e0, e1, e2 = self._draw_fresh_eps()
                for l, arr in enumerate((e0, e1, e2)):
                    self.eps_w[l][i] = arr
                self._recompute_env_weight(i)

    def begin_rollout(self) -> None:
        self.sync_from_actor(self.actor, recompute_weights=True)

    def _forward_h0(self) -> np.ndarray:
        np.matmul(self.W[0], self._h0_aug[:, :, None], out=self._u1)
        np.tanh(self._u1[:, :, 0], out=self._h1_aug[:, :-1])
        np.matmul(self.W[1], self._h1_aug[:, :, None], out=self._u2)
        np.tanh(self._u2[:, :, 0], out=self._h2_aug[:, :-1])
        np.matmul(self.W[2], self._h2_aug[:, :, None], out=self._u3)
        np.tanh(self._u3[:, :, 0], out=self._a_unit_step)
        return self._a_unit_step

    def forward_normalized_u3_and_action(self, x_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Forward pass on already-normalized observations returning copies of (u3, a_unit)."""
        self._h0_aug[:, :-1] = np.asarray(x_norm, dtype=np.float32)
        a_unit = self._forward_h0()
        return self._u3[:, :, 0].copy(), a_unit.copy()

    def step_act(self, step: int, raw_obs_np: np.ndarray, prev_done_np: np.ndarray) -> np.ndarray:
        if np.any(prev_done_np > 0.5):
            self.redraw_envs(prev_done_np > 0.5)
        raw_f32 = np.asarray(raw_obs_np, dtype=np.float32)
        np.subtract(raw_f32, self.obs_mean, out=self._x_scratch)
        np.divide(self._x_scratch, self.obs_std, out=self._x_scratch)
        ufunc_clip(self._x_scratch, -self.obs_clip, self.obs_clip, out=self._h0_aug[:, :-1])
        a_unit = self._forward_h0()
        self._a_np[step] = a_unit
        a_env = self.act_mid + self.act_half * a_unit
        if not np.isfinite(a_env).all():
            raise FloatingPointError("weight-sampled actor produced nonfinite actions")
        return a_env.reshape((self.num_envs,) + self.action_shape).copy()

    def act_warmup(self, norm_obs_np: np.ndarray) -> np.ndarray:
        self._h0_aug[:, :-1] = np.asarray(norm_obs_np, dtype=np.float32)
        a_unit = self._forward_h0()
        a_env = self.act_mid + self.act_half * a_unit
        if not np.isfinite(a_env).all():
            raise FloatingPointError("warmup weight-sampled actor produced nonfinite actions")
        return a_env.reshape((self.num_envs,) + self.action_shape).copy()

    @torch.no_grad()
    def upload_rollout(self) -> None:
        self.rollout_a_unit.copy_(self._a_host, non_blocking=self.non_blocking_transfers)


# =============================================================================
# Pure Twin-Q (K=2) TD7 SALE Critic & Recency-Weighted LAP Ring Buffer
# =============================================================================
class SALEEncoderV7(nn.Module):
    """Exact TD7 SALE state/state-action encoder (no TD grad, no act_pred, no du)."""

    def __init__(self, state_dim: int, action_dim: int, zs_dim: int = 256, hdim: int = 256):
        super().__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.zs_dim = int(zs_dim)
        self.hdim = int(hdim)
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

    def zs(self, x: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.zs1(x))
        z = F.elu(self.zs2(z))
        return avg_l1_norm(self.zs3(z))

    def zsa(self, zs: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        z = F.elu(self.zsa1(torch.cat((zs, a), dim=-1)))
        z = F.elu(self.zsa2(z))
        return self.zsa3(z)


class TwinQCriticV7(nn.Module):
    """Packed K=2 TD7 critic (no 8-head ensemble, no bilinear random prior) with fast state-term caching."""

    def __init__(self, state_dim: int, action_dim: int, zs_dim: int = 256, hdim: int = 256):
        super().__init__()
        self.heads = 2
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.zs_dim = int(zs_dim)
        self.hdim = int(hdim)
        in0 = state_dim + action_dim
        in1 = 2 * zs_dim + hdim
        self.q0_w = nn.Parameter(torch.empty(2, in0, hdim))
        self.q0_b = nn.Parameter(torch.empty(2, 1, hdim))
        self.q1_w = nn.Parameter(torch.empty(2, in1, hdim))
        self.q1_b = nn.Parameter(torch.empty(2, 1, hdim))
        self.q2_w = nn.Parameter(torch.empty(2, hdim, hdim))
        self.q2_b = nn.Parameter(torch.empty(2, 1, hdim))
        self.q3_w = nn.Parameter(torch.empty(2, hdim, 1))
        self.q3_b = nn.Parameter(torch.empty(2, 1, 1))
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

    def forward(self, x: torch.Tensor, a_unit: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        xa = torch.cat((x, a_unit), dim=-1).unsqueeze(0).expand(2, -1, -1)
        emb = torch.cat((zsa, zs), dim=-1).unsqueeze(0).expand(2, -1, -1)
        h0 = avg_l1_norm(torch.bmm(xa, self.q0_w) + self.q0_b)
        h1 = F.elu(torch.bmm(torch.cat((h0, emb), dim=-1), self.q1_w) + self.q1_b)
        h2 = F.elu(torch.bmm(h1, self.q2_w) + self.q2_b)
        return (torch.bmm(h2, self.q3_w) + self.q3_b).squeeze(-1)  # (2, N)

    @torch.no_grad()
    def precompute_state_terms(self, fixed_encoder: SALEEncoderV7, x: torch.Tensor):
        """Precompute state-only projections (zs, zsa1_s, x_proj, q1_zs) reused across action evaluations."""
        zs = fixed_encoder.zs(x)
        zsa1_s = F.linear(zs, fixed_encoder.zsa1.weight[:, : self.zs_dim], fixed_encoder.zsa1.bias)
        x_k = x.unsqueeze(0).expand(2, -1, -1)
        zs_k = zs.unsqueeze(0).expand(2, -1, -1)
        x_proj = torch.bmm(x_k, self.q0_w[:, : self.state_dim, :]) + self.q0_b
        q1_zs = torch.bmm(zs_k, self.q1_w[:, self.hdim + self.zs_dim :, :]) + self.q1_b
        return zs, zsa1_s, x_proj, q1_zs

    def forward_from_terms(
        self,
        fixed_encoder: SALEEncoderV7,
        x: torch.Tensor,
        a_unit: torch.Tensor,
        terms: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        _, zsa1_s, x_proj, q1_zs = terms
        z1 = F.elu(zsa1_s + F.linear(a_unit, fixed_encoder.zsa1.weight[:, self.zs_dim :]))
        zsa = fixed_encoder.zsa3(F.elu(fixed_encoder.zsa2(z1)))
        a_k = a_unit.unsqueeze(0).expand(2, -1, -1)
        zsa_k = zsa.unsqueeze(0).expand(2, -1, -1)
        h0 = avg_l1_norm(x_proj + torch.bmm(a_k, self.q0_w[:, self.state_dim :, :]))
        h1 = F.elu(
            q1_zs
            + torch.bmm(h0, self.q1_w[:, : self.hdim, :])
            + torch.bmm(zsa_k, self.q1_w[:, self.hdim : self.hdim + self.zs_dim, :])
        )
        h2 = F.elu(torch.bmm(h1, self.q2_w) + self.q2_b)
        return (torch.bmm(h2, self.q3_w) + self.q3_b).squeeze(-1)  # (2, N)


class RecencyLAPBufferV7:
    """Short-window on-policy batch-history GPU ring buffer with decoupled raw/recency/effective LAP priorities."""

    def __init__(
        self,
        history_span: int,
        num_steps: int,
        num_envs: int,
        history_decay: float,
        state_dim: int,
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
        a_unit: torch.Tensor,
        raw_rew: torch.Tensor,
        term: torch.Tensor,
        trunc: torch.Tensor,
    ) -> None:
        slot = self.slot_ptr
        s0 = slot * self.batch_size
        s1 = s0 + self.batch_size
        self.raw_obs[s0:s1].copy_(raw_obs.reshape(self.batch_size, -1))
        self.raw_next[s0:s1].copy_(raw_next.reshape(self.batch_size, -1))
        self.a_unit[s0:s1].copy_(a_unit.reshape(self.batch_size, -1))
        self.raw_rew[s0:s1].copy_(raw_rew.reshape(self.batch_size, 1))
        self.term[s0:s1].copy_(term.reshape(self.batch_size, 1))
        self.trunc[s0:s1].copy_(trunc.reshape(self.batch_size, 1))

        if self.history_span == 1:
            init_p = torch.ones((), dtype=torch.float32, device=self.device)
            self.raw_priority.zero_()
            self.recency_weight.zero_()
            self.eff_priority.zero_()
        elif self.size > 0:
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

    def current_rollout_raw_obs(self) -> torch.Tensor:
        return self.raw_obs[self.last_slot_start : self.last_slot_start + self.batch_size]

    def sample(self, count: int) -> torch.Tensor:
        cumulative = self.eff_priority.cumsum(0)
        total = cumulative.gather(0, self.last.unsqueeze(0)).squeeze(0).clamp_min(1e-12)
        indices = torch.searchsorted(cumulative, torch.rand(count, device=self.device) * total, right=True)
        return torch.minimum(indices, self.last)

    def update_priorities(self, indices: torch.Tensor, raw_priorities: torch.Tensor) -> None:
        self.raw_priority.scatter_reduce_(0, indices, raw_priorities, reduce="amax", include_self=False)
        eff = self.raw_priority.index_select(0, indices) * self.recency_weight.index_select(0, indices)
        self.eff_priority.index_copy_(0, indices, eff)

    def k0_mass_fraction(self) -> torch.Tensor:
        if self.size == 0:
            return torch.ones((), dtype=torch.float32, device=self.device)
        k0_sum = self.eff_priority[self.last_slot_start : self.last_slot_start + self.batch_size].sum()
        tot_sum = self.eff_priority[: self.size].sum().clamp_min(1e-12)
        return k0_sum / tot_sum


class TwinQSALECriticTrainerV7:
    """Captured block-step Twin-Q SALE trainer with start-of-segment hard updates and canonical GPU normalization."""

    metric_names = (
        "encoder_loss",
        "critic_loss",
        "q_mean",
        "q_std",
        "twin_gap",
        "target_mean",
        "absolute_td",
        "priority_floor_fraction",
        "target_clip_fraction",
    )

    def __init__(
        self,
        actor: PerceptronActorV7,
        encoder: SALEEncoderV7,
        critic: TwinQCriticV7,
        buffer: RecencyLAPBufferV7,
        args: Args,
        device: torch.device,
    ):
        self.actor = actor
        self.encoder = encoder
        self.fixed_encoder = copy.deepcopy(encoder).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(encoder).requires_grad_(False)
        self.critic = critic
        self.critic_target = copy.deepcopy(critic).requires_grad_(False)
        self.buffer = buffer
        self.args = args
        self.device = device
        self.cap = buffer.capacity

        self.encoder_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.encoder_lr, eps=1e-8, fused=True)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=args.critic_lr, eps=1e-8, fused=True)

        self.obs_mean = torch.zeros(actor.state_dim, dtype=torch.float32, device=device)
        self.obs_std = torch.ones(actor.state_dim, dtype=torch.float32, device=device)
        self.reward_scale = torch.ones((), dtype=torch.float32, device=device)

        self.min_target = torch.zeros((), dtype=torch.float32, device=device)
        self.max_target = torch.zeros((), dtype=torch.float32, device=device)
        self.running_min = torch.full((), 1e8, dtype=torch.float32, device=device)
        self.running_max = torch.full((), -1e8, dtype=torch.float32, device=device)

        self.cached_x = torch.zeros(self.cap, actor.state_dim, dtype=torch.float32, device=device)
        self.cached_x_next = torch.zeros(self.cap, actor.state_dim, dtype=torch.float32, device=device)
        self.cached_act = torch.zeros(self.cap, actor.action_dim, dtype=torch.float32, device=device)
        self.cached_zs = torch.zeros(self.cap, args.zs_dim, dtype=torch.float32, device=device)
        self.cached_zsa = torch.zeros(self.cap, args.zs_dim, dtype=torch.float32, device=device)
        self.cached_targets = torch.zeros(self.cap, dtype=torch.float32, device=device)
        self.cached_clip_frac = torch.zeros((), dtype=torch.float32, device=device)

        self.block_metrics = torch.zeros(len(self.metric_names), dtype=torch.float32, device=device)
        self.updates = 0
        self.sampled_examples = 0
        self.target_version = 0
        self.block_graph = None
        self.replay_window = ReplayWindow(depth=2)
        self.enc_loss_fn = graph_compile(self._encoder_loss) if args.compile else self._encoder_loss
        self.crit_loss_fn = graph_compile(self._critic_loss) if args.compile else self._critic_loss

    @torch.no_grad()
    def set_norm_frame(self, mean: np.ndarray, std: np.ndarray, reward_scale: float = 1.0) -> None:
        self.obs_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.device))
        self.obs_std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.device))
        self.reward_scale.fill_(max(float(reward_scale), 1e-8))

    @torch.no_grad()
    def q_mean(self, x: torch.Tensor, a_unit: torch.Tensor, *, target: bool = False) -> torch.Tensor:
        enc = self.fixed_encoder_target if target else self.fixed_encoder
        crit = self.critic_target if target else self.critic
        zs = enc.zs(x)
        zsa = enc.zsa(zs, a_unit)
        return crit(x, a_unit, zsa, zs).mean(dim=0)

    @torch.no_grad()
    def hard_update(self) -> None:
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.fixed_encoder_target.load_state_dict(self.fixed_encoder.state_dict())
        self.fixed_encoder.load_state_dict(self.encoder.state_dict())
        if float(self.running_min) < float(self.running_max):
            self.min_target.copy_(self.running_min)
            self.max_target.copy_(self.running_max)
        self.target_version += 1

    @torch.no_grad()
    def refresh_cache_and_targets(self) -> None:
        buf = self.buffer
        args = self.args
        size = buf.size
        chunk = buf.batch_size
        sigma_live, _ = self.actor.sigma_and_c()
        mu_live = self.actor.mu
        n_pairs = max(1, args.next_policy_samples // 2)
        m_dim = self.actor.num_perceptrons
        clip_acc = 0.0
        num_chunks = 0

        for s0 in range(0, size, chunk):
            s1 = min(s0 + chunk, size)
            n = s1 - s0
            x = ((buf.raw_obs[s0:s1] - self.obs_mean) / self.obs_std).clamp(-args.obs_clip, args.obs_clip)
            x_next = ((buf.raw_next[s0:s1] - self.obs_mean) / self.obs_std).clamp(-args.obs_clip, args.obs_clip)
            act = buf.a_unit[s0:s1]
            self.cached_x[s0:s1].copy_(x)
            self.cached_x_next[s0:s1].copy_(x_next)
            self.cached_act[s0:s1].copy_(act)

            zs_f = self.fixed_encoder.zs(x)
            zsa_f = self.fixed_encoder.zsa(zs_f, act)
            self.cached_zs[s0:s1].copy_(zs_f)
            self.cached_zsa[s0:s1].copy_(zsa_f)

            t_terms = self.critic_target.precompute_state_terms(self.fixed_encoder_target, x_next)
            v_sum = torch.zeros(n, dtype=torch.float32, device=self.device)
            for _ in range(n_pairs):
                xi = torch.randn(n, m_dim, dtype=torch.float32, device=self.device)
                for sign in (1.0, -1.0):
                    a_next, _, _, _ = self.actor.forward_local_reparam(x_next, mu_live, sigma_live, sign * xi)
                    q_next = self.critic_target.forward_from_terms(self.fixed_encoder_target, x_next, a_next, t_terms)
                    v_sum.add_(q_next.amin(dim=0))
            v_next = v_sum / float(2 * n_pairs)

            if args.target_range:
                clipped = v_next.clamp(self.min_target, self.max_target)
                clip_acc += float((clipped != v_next).float().mean())
            else:
                clipped = v_next
            num_chunks += 1

            raw_rew = buf.raw_rew[s0:s1, 0]
            if args.use_reward_norm:
                rew = (raw_rew / self.reward_scale).clamp(-args.reward_clip, args.reward_clip)
            else:
                rew = raw_rew
            alive = 1.0 - buf.term[s0:s1, 0]
            targets = rew + args.gamma * alive * clipped
            self.cached_targets[s0:s1].copy_(targets)

        self.cached_clip_frac.fill_(clip_acc / max(1, num_chunks))
        valid_targets = self.cached_targets[:size]
        torch.minimum(self.running_min, valid_targets.min(), out=self.running_min)
        torch.maximum(self.running_max, valid_targets.max(), out=self.running_max)

    def _encoder_loss(self, x: torch.Tensor, act: torch.Tensor, x_next: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            target_zs = self.encoder.zs(x_next)
        zs = self.encoder.zs(x)
        zsa = self.encoder.zsa(zs, act)
        return F.mse_loss(zsa, target_zs)

    def _critic_loss(
        self,
        x: torch.Tensor,
        act: torch.Tensor,
        zsa: torch.Tensor,
        zs: torch.Tensor,
        targets: torch.Tensor,
    ):
        q = self.critic(x, act, zsa, zs)
        td = (q - targets.unsqueeze(0)).abs()
        loss = lap_huber_sum_heads(td, self.args.min_priority)
        return loss, td.detach(), q.detach()

    def _single_step(self) -> None:
        idx = self.buffer.sample(self.args.critic_batch_size)
        x = self.cached_x.index_select(0, idx)
        x_next = self.cached_x_next.index_select(0, idx)
        act = self.cached_act.index_select(0, idx)
        zs = self.cached_zs.index_select(0, idx)
        zsa = self.cached_zsa.index_select(0, idx)
        targets = self.cached_targets.index_select(0, idx)

        self.encoder_optimizer.zero_grad(set_to_none=False)
        enc_loss = self.enc_loss_fn(x, act, x_next)
        enc_loss.backward()
        self.encoder_optimizer.step()

        self.critic_optimizer.zero_grad(set_to_none=False)
        crit_loss, td, q = self.crit_loss_fn(x, act, zsa, zs, targets)
        crit_loss.backward()
        self.critic_optimizer.step()

        with torch.no_grad():
            abs_td = td.amax(dim=0)
            raw_p = abs_td.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
            self.buffer.update_priorities(idx, raw_p)
            q_bar = q.mean(dim=0)
            step_m = torch.stack(
                (
                    enc_loss.detach(),
                    crit_loss.detach(),
                    q_bar.mean(),
                    q_bar.std(unbiased=False),
                    (q[0] - q[1]).abs().mean(),
                    targets.mean(),
                    td.mean(),
                    (abs_td <= self.args.min_priority).float().mean(),
                    self.cached_clip_frac,
                )
            )
            self.block_metrics.add_(step_m)

    def _block_step(self) -> None:
        self.block_metrics.zero_()
        for _ in range(self.args.critic_graph_block_size):
            self._single_step()
        self.block_metrics.div_(float(self.args.critic_graph_block_size))

    def capture(self) -> None:
        self.block_graph = capture_steps(
            [self._block_step],
            optimizers=[self.encoder_optimizer, self.critic_optimizer],
            state_tensors=[
                self.buffer.raw_priority,
                self.buffer.eff_priority,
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

    def tracker_state(self) -> dict[str, torch.Tensor | int]:
        return {
            "min_target": self.min_target.detach().clone(),
            "max_target": self.max_target.detach().clone(),
            "running_min": self.running_min.detach().clone(),
            "running_max": self.running_max.detach().clone(),
            "updates": int(self.updates),
            "sampled_examples": int(self.sampled_examples),
            "target_version": int(self.target_version),
        }

    def load_tracker_state(self, state: dict) -> None:
        self.min_target.copy_(state["min_target"].to(self.device))
        self.max_target.copy_(state["max_target"].to(self.device))
        self.running_min.copy_(state["running_min"].to(self.device))
        self.running_max.copy_(state["running_max"].to(self.device))
        self.updates = int(state["updates"])
        self.sampled_examples = int(state["sampled_examples"])
        self.target_version = int(state["target_version"])


# =============================================================================
# Action-Space Fisher Operator + Full PSD K-FAC + Perron-Frobenius Majorizer
# =============================================================================
def _fvp_act_core_v7(
    v: torch.Tensor,
    x: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    h1: torch.Tensor,
    dh1: torch.Tensor,
    h2: torch.Tensor,
    dh2: torch.Tensor,
    sig_inv: torch.Tensor,
    *,
    w1_sl: slice,
    b1_sl: slice,
    w2_sl: slice,
    b2_sl: slice,
    w3_sl: slice,
    b3_sl: slice,
    hidden_dim: int,
    state_dim: int,
    action_dim: int,
    n_chunks: int,
) -> torch.Tensor:
    """Zero-autograd, zero-host-sync exact F_act @ v in FP64 (trace & call under exact_fp32_matmul())."""
    n = x.shape[0]
    inv_n = 1.0 / float(n)
    cs = n // n_chunks
    h, s, a = hidden_dim, state_dim, action_dim

    scale = v.abs().amax().clamp_min(1e-30)
    u32 = (v / scale).float()
    vw1 = u32[w1_sl].view(h, s)
    vb1 = u32[b1_sl]
    vw2 = u32[w2_sl].view(h, h)
    vb2 = u32[b2_sl]
    vw3 = u32[w3_sl].view(a, h)
    vb3 = u32[b3_sl]

    gw1 = torch.zeros((h, s), dtype=torch.float64, device=v.device)
    gb1 = torch.zeros((h,), dtype=torch.float64, device=v.device)
    gw2 = torch.zeros((h, h), dtype=torch.float64, device=v.device)
    gb2 = torch.zeros((h,), dtype=torch.float64, device=v.device)
    gw3 = torch.zeros((a, h), dtype=torch.float64, device=v.device)
    gb3 = torch.zeros((a,), dtype=torch.float64, device=v.device)

    for c in range(n_chunks):
        s0 = c * cs
        s1 = s0 + cs
        xc = x[s0:s1]
        h1c = h1[s0:s1]
        dh1c = dh1[s0:s1]
        h2c = h2[s0:s1]
        dh2c = dh2[s0:s1]
        sig_invc = sig_inv[s0:s1]

        du1 = F.linear(xc, vw1, vb1)
        dh1_v = dh1c * du1
        du2 = F.linear(h1c, vw2, vb2) + F.linear(dh1_v, w2)
        dh2_v = dh2c * du2
        du3 = F.linear(h2c, vw3, vb3) + F.linear(dh2_v, w3)

        g3 = torch.bmm(sig_invc, du3.unsqueeze(-1)).squeeze(-1) * inv_n

        gw3 = gw3 + (g3.T @ h2c).double()
        gb3 = gb3 + g3.double().sum(dim=0)
        g2 = F.linear(g3, w3.T) * dh2c
        gw2 = gw2 + (g2.T @ h1c).double()
        gb2 = gb2 + g2.double().sum(dim=0)
        g1 = F.linear(g2, w2.T) * dh1c
        gw1 = gw1 + (g1.T @ xc).double()
        gb1 = gb1 + g1.double().sum(dim=0)

    out = torch.cat((gw1.reshape(-1), gb1, gw2.reshape(-1), gb2, gw3.reshape(-1), gb3), dim=0)
    return out * scale


def make_full_kfac_chol(A_m: torch.Tensor, B_m: torch.Tensor, d_val: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Factored Martens-Grosse PSD K-FAC Cholesky factors (safe when B_m == 0 at W3 == 0)."""
    sd = math.sqrt(max(float(d_val), 1e-30))
    ma = float(A_m.trace()) / float(A_m.shape[0])
    mb = float(B_m.trace()) / float(B_m.shape[0])
    pi_l = math.sqrt(max(mb, 1e-12) / max(ma, 1e-12))
    pi_l = min(max(pi_l, 1e-3), 1e3)
    eye_a = torch.eye(A_m.shape[0], dtype=torch.float64, device=A_m.device)
    eye_b = torch.eye(B_m.shape[0], dtype=torch.float64, device=B_m.device)
    L_a = torch.linalg.cholesky(0.5 * (A_m + A_m.T) + (sd / pi_l) * eye_a)
    L_b = torch.linalg.cholesky(0.5 * (B_m + B_m.T) + (sd * pi_l) * eye_b)
    return L_a, L_b


class ActionSpaceFisherOperatorV7:
    """Exact 6x6 Action-Space Fisher F_act(mu) + Full PSD K-FAC + Perron-Frobenius Precision Majorizer."""

    def __init__(
        self,
        actor: PerceptronActorV7,
        x: torch.Tensor,
        mu: torch.Tensor,
        theta: torch.Tensor,
        *,
        actor_fisher_damping: float = 1e-3,
        trunk_damp_scale: bool = True,
        trunk_damp_mult: float = 1.0,
        damp_ref_sigma: float = 0.50,
        tp_damp: float = 2e-5,
        kl_jitter: float = 1e-6,
        fvp_fn=None,
    ):
        self.actor = actor
        self.x = x
        self.n = int(x.shape[0])
        self.device = x.device
        self.n_chunks = 8 if (self.n >= 64 and self.n % 8 == 0) else 1
        self._fvp_fn = _fvp_act_core_v7 if fvp_fn is None else fvp_fn

        with torch.no_grad(), exact_fp32_matmul():
            w1, b1, w2, b2, w3, b3 = actor.split_mu(mu)
            self.w2 = w2
            self.w3 = w3
            sigma, c = actor.sigma_and_c(theta)
            self.sigma = sigma
            self.c = c
            self.c64 = c.double()

            u3, sig_mat, (h1, dh1, h2, dh2, j_s) = actor.compute_induced_action_law(
                x, mu, sigma, kl_jitter=kl_jitter
            )
            self.u3 = u3
            self.Sigma = sig_mat
            self.h1 = h1
            self.dh1 = dh1
            self.h2 = h2
            self.dh2 = dh2
            self.J_s = j_s

            h, s, a, m = actor.hidden_dim, actor.state_dim, actor.action_dim, actor.num_perceptrons
            inv_n = 1.0 / float(self.n)

            # Exact FP64 Cholesky & inverse of 6x6 induced action covariance
            L_sig64 = torch.linalg.cholesky(sig_mat.double())
            eye_a64 = torch.eye(a, dtype=torch.float64, device=self.device).unsqueeze(0).expand(self.n, -1, -1)
            sig_inv = torch.cholesky_solve(eye_a64, L_sig64).float()
            self.sig_inv = 0.5 * (sig_inv + sig_inv.transpose(1, 2))
            self.L_sig32 = L_sig64.float()

            # sigma_act-scaled trunk & W3 damping (suppresses A2 near-nullspace explosion as sigma shrinks)
            self.sigma_act = sig_mat.diagonal(dim1=1, dim2=2).mean(dim=0).double().clamp_min(1e-12).sqrt()
            if trunk_damp_scale:
                scales = (float(damp_ref_sigma) / self.sigma_act).square().clamp_min(1.0)
                d_w3_vec = (float(actor_fisher_damping) * float(trunk_damp_mult)) * scales
                d_trunk = float(d_w3_vec.mean())
            else:
                d_w3_vec = torch.full((a,), float(actor_fisher_damping), dtype=torch.float64, device=self.device)
                d_trunk = float(actor_fisher_damping)
            self.d_w3_vec = d_w3_vec
            self.d_trunk = d_trunk

            damp_vec = torch.full((actor.param_dim,), d_trunk, dtype=torch.float64, device=self.device)
            damp_vec[actor.w3_sl].copy_(d_w3_vec.unsqueeze(-1).expand(a, h).reshape(-1))
            damp_vec[actor.b3_sl].copy_(d_w3_vec)
            self.damp_vec = damp_vec

            # Full PSD K-FAC input covariances A1, A2, A3 in FP64
            ones = torch.ones((self.n, 1), dtype=torch.float32, device=self.device)
            h0 = torch.cat((x, ones), dim=-1)
            h1_aug = torch.cat((h1, ones), dim=-1)
            h2_aug = torch.cat((h2, ones), dim=-1)
            A1 = (h0.T @ h0).double() * inv_n
            A2 = (h1_aug.T @ h1_aug).double() * inv_n
            A3 = (h2_aug.T @ h2_aug).double() * inv_n
            A1 = 0.5 * (A1 + A1.T)
            A2 = 0.5 * (A2 + A2.T)
            A3 = 0.5 * (A3 + A3.T)

            # Full PSD K-FAC output covariances B3, B2, B1 AND Perron-Frobenius leverage p_node in one chunked pass
            B1 = torch.zeros((h, h), dtype=torch.float64, device=self.device)
            B2 = torch.zeros((h, h), dtype=torch.float64, device=self.device)
            B3 = torch.zeros((a, a), dtype=torch.float64, device=self.device)
            p_node_acc = torch.zeros((m,), dtype=torch.float64, device=self.device)

            chunk = 2048
            eye_a32 = torch.eye(a, dtype=torch.float32, device=self.device)
            for s0 in range(0, self.n, chunk):
                s1 = min(s0 + chunk, self.n)
                cn = s1 - s0
                L_c = self.L_sig32[s0:s1]
                M3_c = torch.linalg.solve_triangular(L_c, eye_a32.unsqueeze(0).expand(cn, -1, -1), upper=False)
                M3_flat = M3_c.reshape(cn * a, a)
                B3.add_((M3_flat.T @ M3_flat).double())

                M2_c = torch.matmul(M3_c, w3) * dh2[s0:s1].unsqueeze(1)  # (cn, A, H)
                M2_flat = M2_c.reshape(cn * a, h)
                B2.add_((M2_flat.T @ M2_flat).double())

                M1_c = torch.matmul(M2_c, w2) * dh1[s0:s1].unsqueeze(1)  # (cn, A, H)
                M1_flat = M1_c.reshape(cn * a, h)
                B1.add_((M1_flat.T @ M1_flat).double())

                U_c = torch.linalg.solve_triangular(L_c, j_s[s0:s1], upper=False)  # (cn, A, M)
                p_node_acc.add_(U_c.square().sum(dim=(0, 1)).double())

            B1 = 0.5 * (B1 + B1.T) * inv_n
            B2 = 0.5 * (B2 + B2.T) * inv_n
            B3 = 0.5 * (B3 + B3.T) * inv_n
            self.A1, self.A2, self.A3 = A1, A2, A3
            self.B1, self.B2, self.B3 = B1, B2, B3
            self.L_a1, self.L_b1 = make_full_kfac_chol(A1, B1, d_trunk)
            self.L_a2, self.L_b2 = make_full_kfac_chol(A2, B2, d_trunk)
            self.L_a3, self.L_b3 = make_full_kfac_chol(A3, B3, d_trunk)

            # Perron-Frobenius exact diagonal majorizer for d_theta: D_maj >= F_node in Loewner PSD order!
            self.p_node = p_node_acc * inv_n  # (M,) FP64, sum(p_node) == A (up to kl_jitter)
            d_var = torch.empty((m,), dtype=torch.float64, device=self.device)
            d_var[actor.u1_sl].fill_(float(tp_damp) * (float(a) / float(h)))
            d_var[actor.u2_sl].fill_(float(tp_damp) * (float(a) / float(h)))
            d_var[actor.u3_sl].fill_(float(tp_damp))
            self.d_var = d_var
            self.F_maj_theta = 2.0 * self.c64.square() * self.p_node

    @torch.no_grad()
    def fvp_act(self, v: torch.Tensor, *, include_damp: bool = True) -> torch.Tensor:
        act = self.actor
        with exact_fp32_matmul():
            out = self._fvp_fn(
                v,
                self.x,
                self.w2,
                self.w3,
                self.h1,
                self.dh1,
                self.h2,
                self.dh2,
                self.sig_inv,
                w1_sl=act.w1_sl,
                b1_sl=act.b1_sl,
                w2_sl=act.w2_sl,
                b2_sl=act.b2_sl,
                w3_sl=act.w3_sl,
                b3_sl=act.b3_sl,
                hidden_dim=act.hidden_dim,
                state_dim=act.state_dim,
                action_dim=act.action_dim,
                n_chunks=self.n_chunks,
            )
        if include_damp:
            out = out + self.damp_vec * v
        return out

    @torch.no_grad()
    def precond(self, r: torch.Tensor) -> torch.Tensor:
        act = self.actor
        rw1, rb1, rw2, rb2, rw3, rb3 = act.split_mu(r)
        R1 = torch.cat((rw1, rb1.unsqueeze(-1)), dim=-1)
        Y1 = torch.cholesky_solve(torch.cholesky_solve(R1, self.L_b1).T, self.L_a1).T
        R2 = torch.cat((rw2, rb2.unsqueeze(-1)), dim=-1)
        Y2 = torch.cholesky_solve(torch.cholesky_solve(R2, self.L_b2).T, self.L_a2).T
        R3 = torch.cat((rw3, rb3.unsqueeze(-1)), dim=-1)
        Y3 = torch.cholesky_solve(torch.cholesky_solve(R3, self.L_b3).T, self.L_a3).T
        return act.pack_mu(Y1[:, :-1], Y1[:, -1], Y2[:, :-1], Y2[:, -1], Y3[:, :-1], Y3[:, -1])

    @torch.no_grad()
    def solve_pcg(
        self,
        b: torch.Tensor,
        *,
        max_iters: int = 80,
        tol: float = 1e-4,
        check_interval: int = 8,
    ) -> tuple[torch.Tensor, int, float]:
        b64 = b.double().clone()
        bn = float(b64.norm())
        if bn < 1e-24:
            return torch.zeros_like(b64), 0, 0.0
        tol_sq = (tol * bn) ** 2
        x_cg = torch.zeros_like(b64)
        r = b64.clone()
        z = self.precond(r)
        p = z.clone()
        rz = torch.dot(r, z)
        iters = 0
        with exact_fp32_matmul():
            for it in range(1, max_iters + 1):
                iters = it
                Ap = self.fvp_act(p, include_damp=True)
                pAp = torch.dot(p, Ap)
                valid = (pAp > 1e-30) & torch.isfinite(pAp)
                alpha = torch.where(valid, rz / pAp.clamp_min(1e-30), torch.zeros_like(pAp))
                x_cg.add_(p * alpha)
                r.sub_(Ap * alpha)
                z = self.precond(r)
                rz_new = torch.dot(r, z)
                beta = torch.where(valid, rz_new / rz.clamp_min(1e-30), torch.zeros_like(rz))
                p = z + beta * p
                rz = rz_new
                if it % check_interval == 0 or it == max_iters:
                    r_sq = float(torch.dot(r, r))
                    if (not math.isfinite(r_sq)) or r_sq <= tol_sq or (not bool(valid)):
                        break
        rel_res = float(r.norm()) / bn
        return x_cg, iters, rel_res

    @torch.no_grad()
    def solve_theta(self, g_theta: torch.Tensor) -> tuple[torch.Tensor, float]:
        g64 = g_theta.double()
        d_theta64 = g64 / (self.F_maj_theta + self.d_var)
        kl_quad_theta = max(0.0, 0.5 * float(torch.dot(d_theta64, self.F_maj_theta * d_theta64)))
        return d_theta64, kl_quad_theta

    @torch.no_grad()
    def exact_node_fisher_fp64(self) -> torch.Tensor:
        """Diagnostic helper: exact Hadamard action-space Fisher F_node = 2 * E_x[(U^T U)^2] in FP64."""
        m = self.actor.num_perceptrons
        F_node = torch.zeros((m, m), dtype=torch.float64, device=self.device)
        chunk = 512
        with exact_fp32_matmul():
            for s0 in range(0, self.n, chunk):
                s1 = min(s0 + chunk, self.n)
                U_c = torch.linalg.solve_triangular(self.L_sig32[s0:s1], self.J_s[s0:s1], upper=False)
                G = torch.bmm(U_c.transpose(1, 2), U_c)
                F_node.add_(G.square().sum(dim=0).double())
        return F_node * (2.0 / float(self.n))


# =============================================================================
# Optional Guarded Kalman HindsightTrust
# =============================================================================
class HindsightTrustV7:
    """Guarded Kalman/EM hindsight trust radius over CRN twin-Q probes (opt-in via --trust-adapt)."""

    def __init__(self, args: Args):
        self.args = args
        self.adapt = bool(args.trust_adapt)
        self.radius = float(args.actor_kl_target)
        self.probes = ([], [], [], [])  # z1, z2, r1, rh
        self.kf_state = None
        self.pending = None
        self.dropped_probes = 0
        self.accepted_probes = 0
        self.last_z1 = 1.0
        self.last_z2 = 1.0
        self.last_a = 1.0
        self.last_b = 0.5
        self.last_g_real = 0.0
        self.last_g_half = 0.0
        self.last_g_hat = 0.0
        self.last_e_full = 0.0
        self.last_e_half = 0.0
        self.last_kl_ratio = 4.0

    @torch.no_grad()
    def record(
        self,
        raw_obs_val: torch.Tensor,
        mu_old: torch.Tensor,
        theta_old: torch.Tensor,
        mu_half: torch.Tensor,
        theta_half: torch.Tensor,
        mu_new: torch.Tensor,
        theta_new: torch.Tensor,
        e_half: float,
        e_full: float,
        g_hat: float,
        val_sem: float,
        xi_val: torch.Tensor,
    ) -> None:
        if math.isfinite(e_full) and math.isfinite(e_half) and e_half > 1e-30:
            self.last_e_full = float(e_full)
            self.last_e_half = float(e_half)
            self.last_kl_ratio = float(e_full) / float(e_half)
        if not self.adapt:
            return
        if not (
            math.isfinite(g_hat)
            and math.isfinite(val_sem)
            and g_hat > self.args.trust_min_g_se * val_sem
            and math.isfinite(e_full)
            and math.isfinite(e_half)
            and e_full > 1.5 * e_half > 0.0
        ):
            self.dropped_probes += 1
            return
        self.pending = (
            raw_obs_val.detach().clone(),
            mu_old.detach().clone(),
            theta_old.detach().clone(),
            mu_half.detach().clone(),
            theta_half.detach().clone(),
            mu_new.detach().clone(),
            theta_new.detach().clone(),
            float(e_half),
            float(e_full),
            float(g_hat),
            xi_val.detach().clone(),
        )

    @torch.no_grad()
    def update(
        self,
        eval_qbar_fn,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
        obs_clip: float,
    ) -> None:
        if not self.adapt or self.pending is None:
            self.pending = None
            return
        (
            raw_obs_val,
            mu_old,
            theta_old,
            mu_half,
            theta_half,
            mu_new,
            theta_new,
            e_half,
            e_full,
            g_hat,
            xi_val,
        ) = self.pending
        self.pending = None

        x = ((raw_obs_val - obs_mean) / obs_std).clamp(-obs_clip, obs_clip)
        q_old, q_half, q_new = eval_qbar_fn(x, (mu_old, theta_old), (mu_half, theta_half), (mu_new, theta_new), xi_val)
        g_half = float((q_half - q_old).mean())
        g_full = float((q_new - q_old).mean())
        if not (math.isfinite(g_half) and math.isfinite(g_full)):
            self.dropped_probes += 1
            return

        r1, rh = math.sqrt(e_full), math.sqrt(e_half)
        z1 = g_full / g_hat
        z2 = (r1 / rh) * (g_half / g_hat)
        if not (math.isfinite(z1) and math.isfinite(z2)) or abs(z1) > self.args.trust_z_max or abs(z2) > self.args.trust_z_max:
            self.dropped_probes += 1
            return

        for hist, val in zip(self.probes, (z1, z2, r1, rh)):
            hist.append(val)
        state = {} if self.kf_state is None else self.kf_state
        state["eps"] = self.radius
        target, self.kf_state = probe_trust_step(
            *map(np.asarray, self.probes),
            state,
            eps_min=self.args.trust_min_kl,
            eps_max=self.args.trust_max_kl,
            growth=self.args.trust_growth,
            eps_init=self.args.actor_kl_target,
        )
        self.radius = float(target)
        self.accepted_probes += 1
        self.last_z1 = z1
        self.last_z2 = z2
        self.last_a = float(self.kf_state["mu"][0])
        self.last_b = float(self.kf_state["mu"][1])
        self.last_g_real = g_full
        self.last_g_half = g_half
        self.last_g_hat = g_hat


# =============================================================================
# Detached Per-Perceptron Actor Trainer
# =============================================================================
class PerceptronActorTrainerV7:
    """Detached per-perceptron credit (pc_mean/exact x pc_noisy/stein6d/exact) + Action-Space Fisher PCG + CRN."""

    def __init__(
        self,
        actor: PerceptronActorV7,
        critic_trainer: TwinQSALECriticTrainerV7,
        args: Args,
        device: torch.device,
    ):
        self.actor = actor
        self.critic_trainer = critic_trainer
        self.args = args
        self.device = device
        self._compiled_fvp = graph_compile(_fvp_act_core_v7) if args.compile else _fvp_act_core_v7

    @torch.no_grad()
    def _eval_policy_pair_means(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        xi_pairs: torch.Tensor,
        terms: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        p_pairs, n, _ = xi_pairs.shape
        ct = self.critic_trainer
        pair_qbar = torch.empty((p_pairs, n), dtype=torch.float32, device=self.device)
        for p_idx in range(p_pairs):
            xi = xi_pairs[p_idx]
            a_p, _, _, _ = self.actor.forward_local_reparam(x, mu, sigma, xi)
            a_m, _, _, _ = self.actor.forward_local_reparam(x, mu, sigma, -xi)
            q_p = ct.critic.forward_from_terms(ct.fixed_encoder, x, a_p, terms).mean(dim=0)
            q_m = ct.critic.forward_from_terms(ct.fixed_encoder, x, a_m, terms).mean(dim=0)
            pair_qbar[p_idx].copy_(0.5 * (q_p + q_m))
        return pair_qbar

    @torch.no_grad()
    def eval_hindsight_triple(
        self,
        x: torch.Tensor,
        old_pair: tuple[torch.Tensor, torch.Tensor],
        half_pair: tuple[torch.Tensor, torch.Tensor],
        new_pair: tuple[torch.Tensor, torch.Tensor],
        xi_pairs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ct = self.critic_trainer
        terms = ct.critic.precompute_state_terms(ct.fixed_encoder, x)
        out = []
        for mu_k, theta_k in (old_pair, half_pair, new_pair):
            sig_k, _ = self.actor.sigma_and_c(theta_k)
            q_pairs = self._eval_policy_pair_means(x, mu_k, sig_k, xi_pairs, terms)
            out.append(q_pairs.mean(dim=0))
        return out[0], out[1], out[2]

    def _critic_action_grad(
        self,
        xc: torch.Tensor,
        a: torch.Tensor,
        c_terms: tuple[torch.Tensor, ...],
        q_fn=None,
    ) -> torch.Tensor:
        """Differentiate ONLY the critic Q_bar(x, a) w.r.t. 6D action leaf a (ZERO actor autograd)."""
        a_leaf = a.detach().requires_grad_(True)
        if q_fn is None:
            ct = self.critic_trainer
            q_bar = ct.critic.forward_from_terms(ct.fixed_encoder, xc, a_leaf, c_terms).mean(dim=0)
        else:
            q_bar = q_fn(xc, a_leaf)
        return torch.autograd.grad(q_bar.sum(), a_leaf)[0].detach()

    @torch.no_grad()
    def _mean_pass_pc_sweep(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        h1_bar: torch.Tensor,
        dh1_bar: torch.Tensor,
        h2_bar: torch.Tensor,
        dh2_bar: torch.Tensor,
        f3_bar: torch.Tensor,
    ) -> torch.Tensor:
        """Row-space mean-pass local PC sweep (ZERO actor autograd, mathematically exact J_{u3,mu}^T (f3_bar/N))."""
        with exact_fp32_matmul():
            _, _, w2, _, w3, _ = self.actor.split_mu(mu)
            inv_n = 1.0 / float(x.shape[0])
            e3_bar = f3_bar * inv_n
            e2_bar = dh2_bar * (e3_bar @ w3)
            e1_bar = dh1_bar * (e2_bar @ w2)
            g_w1 = e1_bar.T @ x
            g_b1 = e1_bar.sum(dim=0)
            g_w2 = e2_bar.T @ h1_bar
            g_b2 = e2_bar.sum(dim=0)
            g_w3 = e3_bar.T @ h2_bar
            g_b3 = e3_bar.sum(dim=0)
            return self.actor.pack_mu(g_w1, g_b1, g_w2, g_b2, g_w3, g_b3)

    def _exact_row_space_mu_grad(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        f3_bar: torch.Tensor,
    ) -> torch.Tensor:
        """Exact row-space autograd control: J_{u3_mean, mu}^T (f3_bar / N)."""
        with exact_fp32_matmul():
            mu_var = mu.detach().clone().requires_grad_(True)
            u3_mean, _ = self.actor.forward_mean_pass(x, mu_var)
            return torch.autograd.grad(u3_mean, mu_var, f3_bar / float(x.shape[0]))[0].detach()

    def compute_credit(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        theta: torch.Tensor,
        op: ActionSpaceFisherOperatorV7,
        terms: tuple[torch.Tensor, ...] | None,
        *,
        credit_mode: str | None = None,
        sigma_credit: str | None = None,
        q_fn=None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (g_mu, g_theta) for any (credit_mode, sigma_credit) pair.

        ``q_fn(xc, a_leaf) -> (cn,)`` may be supplied in tests to substitute an analytic critic
        without altering any credit logic.
        """
        args = self.args
        actor = self.actor
        c_mode = args.credit_mode if credit_mode is None else credit_mode
        s_mode = args.sigma_credit if sigma_credit is None else sigma_credit
        n = int(x.shape[0])
        a_dim = actor.action_dim
        m_dim = actor.num_perceptrons
        chunk_sz = max(1, min(n, args.actor_grad_chunk_size))
        _, _, w2, _, w3, _ = actor.split_mu(mu)
        sigma = op.sigma
        c_vec = op.c

        f3_bar = torch.zeros((n, a_dim), dtype=torch.float32, device=self.device)

        if s_mode == "stein6d":
            # Case B: Haar-orthogonal 6D Stein probes (100% ZERO actor autograd, ZERO 134D cross-talk!)
            g_ls_acc = torch.zeros((m_dim,), dtype=torch.float64, device=self.device)
            n_stein = max(1, int(args.stein_pairs))
            inv_stein = 1.0 / float(n_stein)
            for s0 in range(0, n, chunk_sz):
                s1 = min(s0 + chunk_sz, n)
                cn = s1 - s0
                xc = x[s0:s1]
                c_terms = None if terms is None else tuple(t.narrow(t.dim() - 2, s0, cn) for t in terms)
                m_c = op.u3[s0:s1]
                L_c = op.L_sig32[s0:s1]
                J_s_c = op.J_s[s0:s1]

                S_w = torch.zeros((cn, a_dim, a_dim), dtype=torch.float32, device=self.device)
                done_k = 0
                while done_k < n_stein:
                    blk_k = min(a_dim, n_stein - done_k)
                    Z = torch.randn((cn, a_dim, a_dim), dtype=torch.float32, device=self.device, generator=generator)
                    Q_mat, R_mat = torch.linalg.qr(Z)
                    diag_r = torch.diagonal(R_mat, dim1=-2, dim2=-1)
                    signs = torch.where(diag_r >= 0.0, torch.ones_like(diag_r), -torch.ones_like(diag_r))
                    O_mat = Q_mat * signs.unsqueeze(-2)  # exact Haar-uniform O(A)
                    radii = torch.randn(
                        (cn, blk_k, a_dim), dtype=torch.float32, device=self.device, generator=generator
                    ).norm(dim=-1)  # exact chi_A
                    for k in range(blk_k):
                        q_k = O_mat[:, :, k] * radii[:, k : k + 1]  # exact marginal N(0, I_A)
                        dq = torch.bmm(L_c, q_k.unsqueeze(-1)).squeeze(-1)
                        a_pos = torch.tanh(m_c + dq)
                        a_neg = torch.tanh(m_c - dq)
                        ga_pos = self._critic_action_grad(xc, a_pos, c_terms, q_fn=q_fn)
                        ga_neg = self._critic_action_grad(xc, a_neg, c_terms, q_fn=q_fn)
                        f3_pos = (1.0 - a_pos.square()) * ga_pos
                        f3_neg = (1.0 - a_neg.square()) * ga_neg
                        f3_bar[s0:s1].add_(0.5 * (f3_pos + f3_neg), alpha=inv_stein)
                        df = 0.5 * (f3_pos - f3_neg)  # (cn, A)
                        lt_df = torch.bmm(L_c.transpose(1, 2), df.unsqueeze(-1))  # (cn, A, 1)
                        S_w.add_(lt_df * q_k.unsqueeze(-2), alpha=inv_stein)
                    done_k += blk_k

                with torch.no_grad(), exact_fp32_matmul():
                    S_w = 0.5 * (S_w + S_w.transpose(1, 2))
                    U_c = torch.linalg.solve_triangular(L_c, J_s_c, upper=False)  # (cn, A, M)
                    g_ls_acc.add_(torch.einsum("nai,nab,nbi->i", U_c, S_w, U_c).double(), alpha=1.0 / float(n))

            if args.ent_coef != 0.0:
                g_ls_acc.add_(op.p_node, alpha=float(args.ent_coef))
            g_theta = (c_vec.double() * g_ls_acc).float()

        elif s_mode == "pc_noisy":
            # Case A: Local per-draw per-perceptron settling (100% ZERO actor autograd!)
            n_pairs = max(1, int(args.actor_grad_pairs))
            total_draws = 2 * n_pairs
            inv_draws = 1.0 / float(total_draws)
            inv_nd = 1.0 / float(n * total_draws)
            g_ls_acc = torch.zeros((m_dim,), dtype=torch.float64, device=self.device)
            for s0 in range(0, n, chunk_sz):
                s1 = min(s0 + chunk_sz, n)
                cn = s1 - s0
                xc = x[s0:s1]
                c_terms = None if terms is None else tuple(t.narrow(t.dim() - 2, s0, cn) for t in terms)
                for _ in range(n_pairs):
                    xi = torch.randn((cn, m_dim), dtype=torch.float32, device=self.device, generator=generator)
                    for sign in (1.0, -1.0):
                        with torch.no_grad():
                            a, _, (h1_d, h2_d), (du1, du2, du3) = actor.forward_local_reparam(xc, mu, sigma, sign * xi)
                        g_a = self._critic_action_grad(xc, a, c_terms, q_fn=q_fn)
                        with torch.no_grad():
                            f3 = (1.0 - a.square()) * g_a
                            f3_bar[s0:s1].add_(f3, alpha=inv_draws)
                            e3 = f3
                            e2 = (1.0 - h2_d.square()) * (e3 @ w3)
                            e1 = (1.0 - h1_d.square()) * (e2 @ w2)
                            g_draw = torch.cat(
                                (
                                    (e1 * du1).double().sum(dim=0),
                                    (e2 * du2).double().sum(dim=0),
                                    (e3 * du3).double().sum(dim=0),
                                ),
                                dim=0,
                            )
                            g_ls_acc.add_(g_draw, alpha=inv_nd)

            if args.ent_coef != 0.0:
                g_ls_acc.add_(op.p_node, alpha=float(args.ent_coef))
            g_theta = (c_vec.double() * g_ls_acc).float()

        elif s_mode == "exact":
            # Case C: Exact autograd through forward_local_reparam w.r.t. theta_var
            n_pairs = max(1, int(args.actor_grad_pairs))
            total_draws = 2 * n_pairs
            inv_draws = 1.0 / float(total_draws)
            inv_nd = 1.0 / float(n * total_draws)
            g_theta_acc = torch.zeros((m_dim,), dtype=torch.float64, device=self.device)
            mu_det = mu.detach()
            for s0 in range(0, n, chunk_sz):
                s1 = min(s0 + chunk_sz, n)
                cn = s1 - s0
                xc = x[s0:s1]
                c_terms = None if terms is None else tuple(t.narrow(t.dim() - 2, s0, cn) for t in terms)
                for _ in range(n_pairs):
                    xi = torch.randn((cn, m_dim), dtype=torch.float32, device=self.device, generator=generator)
                    for sign in (1.0, -1.0):
                        theta_var = theta.detach().clone().requires_grad_(True)
                        sigma_var, _ = actor.sigma_and_c(theta_var)
                        a, _, _, _ = actor.forward_local_reparam(xc, mu_det, sigma_var, sign * xi)
                        g_a = self._critic_action_grad(xc, a, c_terms, q_fn=q_fn)
                        with torch.no_grad():
                            f3 = (1.0 - a.detach().square()) * g_a
                            f3_bar[s0:s1].add_(f3, alpha=inv_draws)
                        g_th_draw = torch.autograd.grad(a, theta_var, g_a)[0].detach()
                        g_theta_acc.add_(g_th_draw.double(), alpha=inv_nd)

            if args.ent_coef != 0.0:
                g_theta_acc.add_(c_vec.double() * op.p_node, alpha=float(args.ent_coef))
            g_theta = g_theta_acc.float()
        else:
            raise ValueError(f"unknown sigma_credit={s_mode!r}")

        if c_mode == "pc_mean":
            g_mu = self._mean_pass_pc_sweep(x, mu, op.h1, op.dh1, op.h2, op.dh2, f3_bar)
        elif c_mode == "exact":
            g_mu = self._exact_row_space_mu_grad(x, mu, f3_bar)
        else:
            raise ValueError(f"unknown credit_mode={c_mode!r}")

        return g_mu, g_theta

    def update(
        self,
        buffer: RecencyLAPBufferV7,
        hindsight: HindsightTrustV7,
        *,
        record_hindsight: bool,
    ) -> dict[str, torch.Tensor]:
        args = self.args
        actor = self.actor
        ct = self.critic_trainer
        obs_mean, obs_std = ct.obs_mean, ct.obs_std

        kl_budget = hindsight.radius
        kl_limit = max(1e-8, kl_budget - args.actor_kl_margin)

        raw_obs = buffer.current_rollout_raw_obs()
        n0 = int(raw_obs.shape[0])
        x = ((raw_obs - obs_mean) / obs_std).clamp(-args.obs_clip, args.obs_clip)
        mu_old = actor.mu.detach().clone()
        theta_old = actor.theta.detach().clone()

        val_n = min(n0, args.actor_val_states)
        stride = max(1, n0 // val_n)
        val_idx = torch.arange(0, n0, stride, device=self.device)[:val_n]
        x_val = x.index_select(0, val_idx)
        raw_obs_val = raw_obs.index_select(0, val_idx)

        frozen_params = list(ct.critic.parameters()) + list(ct.fixed_encoder.parameters())
        prev_req = [p.requires_grad for p in frozen_params]
        for p in frozen_params:
            p.requires_grad_(False)

        try:
            terms = ct.critic.precompute_state_terms(ct.fixed_encoder, x)
            val_terms = tuple(t.index_select(t.dim() - 2, val_idx).contiguous() for t in terms)

            op = ActionSpaceFisherOperatorV7(
                actor,
                x,
                mu_old,
                theta_old,
                actor_fisher_damping=args.actor_fisher_damping,
                trunk_damp_scale=args.trunk_damp_scale,
                trunk_damp_mult=args.trunk_damp_mult,
                damp_ref_sigma=args.damp_ref_sigma,
                tp_damp=args.tp_damp,
                kl_jitter=args.kl_jitter,
                fvp_fn=self._compiled_fvp,
            )

            g_mu, g_theta = self.compute_credit(x, mu_old, theta_old, op, terms)
            raw_grad_norm = math.sqrt(float(g_mu.double().square().sum() + g_theta.double().square().sum()))
            if args.max_grad_norm > 0.0 and raw_grad_norm > args.max_grad_norm:
                clip_scale = args.max_grad_norm / (raw_grad_norm + 1e-6)
                g_mu = g_mu * clip_scale
                g_theta = g_theta * clip_scale

            d_mu64, pcg_iters, pcg_res = op.solve_pcg(
                g_mu, max_iters=args.pcg_iters, tol=args.pcg_tol, check_interval=args.pcg_check_interval
            )
            d_theta64, kl_quad_theta = op.solve_theta(g_theta)

            with torch.no_grad():
                F_d_mu64 = op.fvp_act(d_mu64, include_damp=False)
                kl_quad_mu = max(0.0, 0.5 * float(torch.dot(d_mu64, F_d_mu64)))
                kl_quad = kl_quad_mu + kl_quad_theta
                lin_gain = float(torch.dot(g_mu.double(), d_mu64) + torch.dot(g_theta.double(), d_theta64))
                eta_quad = math.sqrt(kl_limit / kl_quad) if (kl_quad > 1e-18 and lin_gain > 0.0) else 0.0

                d_mu = d_mu64.float()
                d_theta = d_theta64.float()
                u3_old, sig_old = op.u3, op.Sigma
                sigma_old = op.sigma

                def eval_cand_kl(eta_val: float):
                    mu_c = mu_old + eta_val * d_mu
                    theta_c = theta_old + eta_val * d_theta
                    sigma_c, _ = actor.sigma_and_c(theta_c)
                    u3_c, sig_c, _ = actor.compute_induced_action_law(x, mu_c, sigma_c, kl_jitter=args.kl_jitter)
                    kl_tot, kl_m, kl_cov = exact_gaussian_kl_fp64(u3_old, sig_old, u3_c, sig_c)
                    return mu_c, theta_c, sigma_c, u3_c, sig_c, float(kl_tot), float(kl_m), float(kl_cov)

                feasible = None
                upper = None
                kl_quad_ratio = 1.0
                if eta_quad > 0.0:
                    proposed = eta_quad
                    for step_idx in range(12):
                        _, _, _, _, _, kl_p, _, _ = eval_cand_kl(proposed)
                        if step_idx == 0 and math.isfinite(kl_p):
                            kl_quad_ratio = kl_p / max(kl_limit, 1e-18)
                        if math.isfinite(kl_p) and kl_p <= kl_limit:
                            feasible = proposed
                            break
                        upper = proposed
                        if math.isfinite(kl_p) and kl_p > 0.0:
                            proposed *= min(0.9, math.sqrt(kl_limit / kl_p))
                        else:
                            proposed *= 0.5
                    if feasible is not None and upper is None:
                        for _ in range(4):
                            proposed = feasible * 2.0
                            _, _, _, _, _, kl_p, _, _ = eval_cand_kl(proposed)
                            if not math.isfinite(kl_p) or kl_p > kl_limit:
                                upper = proposed
                                break
                            feasible = proposed
                    if feasible is not None and upper is not None:
                        lo, hi = feasible, upper
                        for _ in range(8):
                            mid = 0.5 * (lo + hi)
                            _, _, _, _, _, kl_mid, _, _ = eval_cand_kl(mid)
                            if math.isfinite(kl_mid) and kl_mid <= kl_limit:
                                lo = mid
                            else:
                                hi = mid
                        feasible = lo

                xi_val = torch.randn(
                    (args.actor_val_pairs, val_n, actor.num_perceptrons), dtype=torch.float32, device=self.device
                )
                base_pairs = self._eval_policy_pair_means(x_val, mu_old, sigma_old, xi_val, val_terms)

                accepted_alpha = 0.0
                accepted_gain = 0.0
                accepted_sem = 0.0
                best_mu, best_theta, best_sigma = mu_old, theta_old, sigma_old
                best_u3, best_sig = u3_old, sig_old
                best_kl_tot, best_kl_m, best_kl_cov = 0.0, 0.0, 0.0

                if feasible is not None and feasible > 0.0:
                    for alpha in (1.0, 0.5, 0.25, 0.125):
                        mu_c, theta_c, sigma_c, u3_c, sig_c, kl_tot, kl_m, kl_cov = eval_cand_kl(alpha * feasible)
                        if not (math.isfinite(kl_tot) and kl_tot <= kl_budget * 1.005):
                            continue
                        cand_pairs = self._eval_policy_pair_means(x_val, mu_c, sigma_c, xi_val, val_terms)
                        pair_diff = cand_pairs - base_pairs
                        gain_val = float(pair_diff.mean())
                        sem_val = float(
                            (pair_diff.double().var(dim=0, unbiased=True).sum() / float(args.actor_val_pairs)).sqrt()
                        ) / float(val_n)
                        if (
                            math.isfinite(gain_val)
                            and math.isfinite(sem_val)
                            and gain_val >= -args.actor_gain_se_mult * sem_val
                        ):
                            accepted_alpha = alpha
                            accepted_gain = gain_val
                            accepted_sem = sem_val
                            best_mu, best_theta, best_sigma = mu_c, theta_c, sigma_c
                            best_u3, best_sig = u3_c, sig_c
                            best_kl_tot, best_kl_m, best_kl_cov = kl_tot, kl_m, kl_cov
                            break

                actor.mu.copy_(best_mu)
                actor.theta.copy_(best_theta)

                if record_hindsight and accepted_alpha > 0.0:
                    mu_half = 0.5 * (mu_old + best_mu)
                    theta_half = 0.5 * (theta_old + best_theta)
                    sigma_half, _ = actor.sigma_and_c(theta_half)
                    u3_h_val, sig_h_val, _ = actor.compute_induced_action_law(
                        x_val, mu_half, sigma_half, kl_jitter=args.kl_jitter
                    )
                    u3_old_val = u3_old.index_select(0, val_idx)
                    sig_old_val = sig_old.index_select(0, val_idx)
                    u3_new_val = best_u3.index_select(0, val_idx)
                    sig_new_val = best_sig.index_select(0, val_idx)
                    e_half_t, _, _ = exact_gaussian_kl_fp64(u3_old_val, sig_old_val, u3_h_val, sig_h_val)
                    e_full_t, _, _ = exact_gaussian_kl_fp64(u3_old_val, sig_old_val, u3_new_val, sig_new_val)
                    hindsight.record(
                        raw_obs_val,
                        mu_old,
                        theta_old,
                        mu_half,
                        theta_half,
                        best_mu,
                        best_theta,
                        float(e_half_t),
                        float(e_full_t),
                        accepted_gain,
                        accepted_sem,
                        xi_val,
                    )

                # Diagnostics
                a_p, _, _, _ = actor.forward_local_reparam(x_val, best_mu, best_sigma, xi_val[0])
                a_m, _, _, _ = actor.forward_local_reparam(x_val, best_mu, best_sigma, -xi_val[0])
                action_std_induced = (0.5 * (a_p - a_m).square().mean()).sqrt()
                a_old_0, _, _, _ = actor.forward_local_reparam(x_val, mu_old, sigma_old, xi_val[0])
                da_rms = (a_p - a_old_0).square().mean().sqrt()

                w1_n, _, w2_n, _, w3_n, _ = actor.split_mu(best_mu)
                sig_l1 = best_sigma[actor.u1_sl]
                sig_l2 = best_sigma[actor.u2_sl]
                sig_l3 = best_sigma[actor.u3_sl]
                p_l1 = op.p_node[actor.u1_sl].sum()
                p_l2 = op.p_node[actor.u2_sl].sum()
                p_l3 = op.p_node[actor.u3_sl].sum()
                sig_act_mean = best_sig.diagonal(dim1=1, dim2=2).clamp_min(1e-12).sqrt().mean()
        finally:
            for p, r in zip(frozen_params, prev_req):
                p.requires_grad_(r)

        def _t(val: float) -> torch.Tensor:
            return torch.tensor(val, dtype=torch.float32, device=self.device)

        return {
            "actor/kl_total": _t(best_kl_tot),
            "actor/kl_mean": _t(best_kl_m),
            "actor/kl_cov": _t(best_kl_cov),
            "actor/kl_radius": _t(kl_budget),
            "actor/kl_quad_ratio": _t(kl_quad_ratio),
            "actor/alpha": _t(accepted_alpha),
            "actor/val_gain_qbar": _t(accepted_gain),
            "actor/val_sem": _t(accepted_sem),
            "actor/raw_grad_norm": _t(raw_grad_norm),
            "actor/d_trunk": _t(op.d_trunk),
            "actor/da_rms": da_rms,
            "actor/pcg_iters": _t(float(pcg_iters)),
            "actor/pcg_res": _t(pcg_res),
            "actor/action_std_induced": action_std_induced,
            "policy/sigma_mean_l1": sig_l1.mean(),
            "policy/sigma_mean_l2": sig_l2.mean(),
            "policy/sigma_mean_l3": sig_l3.mean(),
            "policy/sigma_cv_l1": sig_l1.std(unbiased=False) / sig_l1.mean().clamp_min(1e-8),
            "policy/sigma_cv_l2": sig_l2.std(unbiased=False) / sig_l2.mean().clamp_min(1e-8),
            "policy/sigma_cv_l3": sig_l3.std(unbiased=False) / sig_l3.mean().clamp_min(1e-8),
            "policy/sigma_act_mean": sig_act_mean,
            "policy/p_node_l1": p_l1.float(),
            "policy/p_node_l2": p_l2.float(),
            "policy/p_node_l3": p_l3.float(),
            "policy/w1_norm": w1_n.norm(),
            "policy/w2_norm": w2_n.norm(),
            "policy/w3_norm": w3_n.norm(),
            "hindsight/kl_ratio": _t(hindsight.last_kl_ratio),
            "hindsight/z1_last": _t(hindsight.last_z1),
            "hindsight/z2_last": _t(hindsight.last_z2),
            "hindsight/a_last": _t(hindsight.last_a),
            "hindsight/b_last": _t(hindsight.last_b),
            "hindsight/dropped_probes": _t(float(hindsight.dropped_probes)),
        }


# =============================================================================
# Checkpointing, Env Construction, Argument Validation, Training Loop
# =============================================================================
def _portable_opt_state(optimizer: torch.optim.Optimizer) -> dict:
    opt_state = copy.deepcopy(optimizer.state_dict())
    for group in opt_state.get("param_groups", ()):
        if isinstance(group.get("lr"), torch.Tensor):
            group["lr"] = float(group["lr"].item())
        group["capturable"] = False
    return opt_state


def save_checkpoint(
    path: Path | str,
    args: Args,
    global_step: int,
    iteration: int,
    actor: PerceptronActorV7,
    critic_trainer: TwinQSALECriticTrainerV7,
    obs_norm: TrackingPooledObsNorm,
    rew_norm: PooledRewardNorm | None,
    reason: str = "manual",
) -> None:
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "version": 7,
            "implementation_sha256": IMPLEMENTATION_SHA256,
            "args": vars(args),
            "global_step": int(global_step),
            "iteration": int(iteration),
            "actor": actor.state_dict(),
            "encoder": critic_trainer.encoder.state_dict(),
            "fixed_encoder": critic_trainer.fixed_encoder.state_dict(),
            "fixed_encoder_target": critic_trainer.fixed_encoder_target.state_dict(),
            "critic": critic_trainer.critic.state_dict(),
            "critic_target": critic_trainer.critic_target.state_dict(),
            "encoder_optimizer": _portable_opt_state(critic_trainer.encoder_optimizer),
            "critic_optimizer": _portable_opt_state(critic_trainer.critic_optimizer),
            "critic_tracker": critic_trainer.tracker_state(),
            "obs_norm": obs_norm.state_dict_np(),
            "rew_norm": rew_norm_state_dict_np(rew_norm),
            "checkpoint_reason": str(reason),
        },
        tmp,
    )
    os.replace(tmp, ckpt_path)


def load_checkpoint(
    path: Path | str,
    actor: PerceptronActorV7,
    critic_trainer: TwinQSALECriticTrainerV7,
    obs_norm: TrackingPooledObsNorm,
    rew_norm: PooledRewardNorm | None,
    device: torch.device,
) -> tuple[int, int]:
    payload = torch.load(path, map_location=device, weights_only=False)
    actor.load_state_dict(payload["actor"])
    critic_trainer.encoder.load_state_dict(payload["encoder"])
    critic_trainer.fixed_encoder.load_state_dict(payload["fixed_encoder"])
    critic_trainer.fixed_encoder_target.load_state_dict(payload["fixed_encoder_target"])
    critic_trainer.critic.load_state_dict(payload["critic"])
    critic_trainer.critic_target.load_state_dict(payload["critic_target"])
    critic_trainer.block_graph = None
    critic_trainer.encoder_optimizer.load_state_dict(payload["encoder_optimizer"])
    critic_trainer.critic_optimizer.load_state_dict(payload["critic_optimizer"])
    for opt in (critic_trainer.encoder_optimizer, critic_trainer.critic_optimizer):
        for group in opt.param_groups:
            if isinstance(group.get("lr"), torch.Tensor):
                group["lr"] = float(group["lr"].item())
    critic_trainer.load_tracker_state(payload["critic_tracker"])
    obs_norm.load_state_dict_np(payload["obs_norm"])
    load_rew_norm_state_dict_np(rew_norm, payload.get("rew_norm"))
    obs_mean, obs_std = obs_norm.snapshot()
    rew_scale = (
        float(np.sqrt(rew_norm.variances[0] + rew_norm.epsilon))
        if rew_norm is not None
        else 1.0
    )
    critic_trainer.set_norm_frame(obs_mean, obs_std, rew_scale)
    return int(payload["global_step"]), int(payload["iteration"])


def _save_run_checkpoint(
    run_dir: Path,
    args: Args,
    global_step: int,
    iteration: int,
    actor: PerceptronActorV7,
    critic_trainer: TwinQSALECriticTrainerV7,
    obs_norm: TrackingPooledObsNorm,
    rew_norm: PooledRewardNorm | None,
    reason: str,
) -> Path:
    ckpt_path = run_dir / "checkpoint.pt"
    save_checkpoint(ckpt_path, args, global_step, iteration, actor, critic_trainer, obs_norm, rew_norm, reason=reason)
    archive_path = run_dir / f"checkpoint_{int(global_step)}.pt"
    if not archive_path.exists():
        try:
            os.link(ckpt_path, archive_path)
        except OSError:
            pass
    print(f"checkpoint saved: {ckpt_path} ({reason}, step={global_step})", flush=True)
    return ckpt_path


def make_training_env(args: Args, run_name: str):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if (args.env_id in NATIVE_TASKS and not args.capture_video) else "sync"
    if backend == "sync":
        return gym.vector.SyncVectorEnv(
            [make_raw_continuous_env(args.env_id, i, args.capture_video, run_name) for i in range(args.num_envs)]
        )
    return make_mujoco_vector_env(
        args.env_id,
        args.num_envs,
        backend=backend,
        num_threads=min(args.env_threads, args.num_envs),
        capture_video=args.capture_video,
        run_name=run_name,
    )


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("perceptron_critic_v7 requires CUDA")
    if args.env_backend not in {"auto", "native", "threaded", "sync"}:
        raise ValueError(f"invalid env_backend={args.env_backend!r}")
    if args.num_rounds < 1 or args.critic_updates_per_rollout % args.num_rounds != 0:
        raise ValueError("critic_updates_per_rollout must be divisible by num_rounds")
    round_upd = args.critic_updates_per_rollout // args.num_rounds
    if round_upd % args.critic_graph_block_size != 0:
        raise ValueError("per-round critic updates must be divisible by critic_graph_block_size")
    if args.next_policy_samples < 2 or args.next_policy_samples % 2 != 0:
        raise ValueError("next_policy_samples must be an even integer >= 2")
    if args.actor_val_pairs < 2:
        raise ValueError("actor_val_pairs must be >= 2 for paired-MC SE")
    if args.init_sigma_hidden <= 0.0 or args.init_sigma_out <= 0.0:
        raise ValueError("initial sigmas must be positive")
    if args.history_span < 1 or not (0.0 < args.history_decay <= 1.0):
        raise ValueError("history_span must be >= 1 and history_decay in (0, 1]")
    args.batch_size = int(args.num_envs * args.num_steps)
    return args


def run_training(args: Args, *, run_dir: Path | str | None = None) -> dict[str, object]:
    args = validate_args(args)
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
    out_dir = Path("runs") / run_name if run_dir is None else Path(run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stopping: dict[str, int | None] = {"signal": None}

    def _request_stop(signum, _frame):
        stopping["signal"] = int(signum)

    history: list[dict[str, float]] = []
    actor_updates_performed = 0
    iter1_actor_skipped = False

    with ExitStack() as resources:
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGINT):
                previous = signal.signal(signum, _request_stop)
                resources.callback(signal.signal, signum, previous)

        writer = SummaryWriter(str(out_dir))
        resources.callback(writer.close)
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()),
        )

        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        if not isinstance(envs.single_action_space, gym.spaces.Box):
            raise TypeError("perceptron_critic_v7 requires a Box action space")
        obs_shape = tuple(envs.single_observation_space.shape)
        if len(obs_shape) != 1:
            raise ValueError("perceptron_critic_v7 expects flat 1D observations")
        state_dim = int(obs_shape[0])
        act_shape = tuple(envs.single_action_space.shape)
        action_dim = int(np.prod(act_shape))

        actor = PerceptronActorV7(
            state_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=args.actor_hidden_dim,
            init_sigma_hidden=args.init_sigma_hidden,
            init_sigma_out=args.init_sigma_out,
            action_low=envs.single_action_space.low,
            action_high=envs.single_action_space.high,
            obs_clip=args.obs_clip,
        ).to(device)
        encoder = SALEEncoderV7(state_dim, action_dim, args.zs_dim, args.hidden_dim).to(device)
        critic = TwinQCriticV7(state_dim, action_dim, args.zs_dim, args.hidden_dim).to(device)

        rollout_engine = TrajectoryWeightRolloutEngineV7(
            actor,
            num_envs=args.num_envs,
            num_steps=args.num_steps,
            device=device,
            action_shape=act_shape,
            seed=args.seed,
            antithetic_episodes=args.antithetic_episodes,
            obs_clip=args.obs_clip,
            non_blocking_transfers=args.non_blocking_transfers,
        )
        buffer = RecencyLAPBufferV7(
            args.history_span,
            args.num_steps,
            args.num_envs,
            args.history_decay,
            state_dim,
            action_dim,
            device,
        )
        critic_trainer = TwinQSALECriticTrainerV7(actor, encoder, critic, buffer, args, device)
        actor_trainer = PerceptronActorTrainerV7(actor, critic_trainer, args, device)
        hindsight = HindsightTrustV7(args)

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

        env_step = make_rollout_step(envs)
        gae_fn = get_gae_fn(compiled=False, explicit_next_values=True)
        obs_norm = TrackingPooledObsNorm(args.num_envs, obs_shape, clip=args.obs_clip)
        rew_norm = (
            PooledRewardNorm(args.num_envs, gamma=args.gamma, clip=args.reward_clip)
            if args.use_reward_norm
            else None
        )
        timer = PhaseTimer()
        recent_returns: deque[float] = deque(maxlen=20)
        start_time = time.perf_counter()

        if horizon > 0:
            phases = compute_paired_phase_offsets(args.num_envs, horizon, args.seed, args.antithetic_episodes)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                rew_norm=rew_norm,
                act_fn=rollout_engine.act_warmup,
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
            )
            global_step = warm.transitions
            suppress = warm.suppress_mask.copy()
            raw_obs_np = obs_norm.raw.copy()
            rollout_engine.reset_all_weights()
        else:
            raw_init, _ = envs.reset(seed=args.seed)
            raw_obs_np = np.asarray(raw_init, dtype=np.float32).copy()
            obs_norm.normalize(raw_obs_np)
            global_step = 0
            suppress = np.zeros(args.num_envs, dtype=bool)

        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        print(
            f"initialized PerceptronCritic v7: P={actor.param_dim}, M={actor.num_perceptrons}, "
            f"credit={args.credit_mode}/{args.sigma_credit}, sh={args.init_sigma_hidden}, so={args.init_sigma_out}, "
            f"num_steps={args.num_steps}, hist={args.history_span}(decay={args.history_decay}), "
            f"critic_upd={args.critic_updates_per_rollout}, rew_norm={args.use_reward_norm}, "
            f"trust_adapt={args.trust_adapt}",
            flush=True,
        )

        frame_mean, frame_std = obs_norm.snapshot()
        rew_scale = float(np.sqrt(rew_norm.variances[0] + rew_norm.epsilon)) if rew_norm is not None else 1.0
        rollout_engine.set_obs_frame(frame_mean, frame_std)
        critic_trainer.set_norm_frame(frame_mean, frame_std, rew_scale)

        prev_done_np = np.zeros(args.num_envs, dtype=np.float32)
        round_updates = args.critic_updates_per_rollout // args.num_rounds
        next_checkpoint = args.checkpoint_interval
        interval_start, interval_step = time.perf_counter(), global_step
        last_saved_step = -1
        iteration = 0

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
                    raw_next, raw_rewards, terminated, truncated, infos = env_step(actions)
                with timer.span("rollout", use_cuda=False):
                    raw_next_f32 = np.array(raw_next, dtype=np.float32, copy=True)
                    rew_f = np.asarray(raw_rewards, dtype=np.float32)
                    term_f = np.asarray(terminated, dtype=np.float32)
                    trunc_f = np.asarray(truncated, dtype=np.float32)
                    raw_trans = raw_transition_observations(raw_next_f32, terminated, truncated, infos)
                    obs_norm.normalize_step(raw_next_f32, terminated, truncated, infos)
                    if rew_norm is not None:
                        rew_norm.normalize(rew_f, term_f)
                    transfer.push(step, rew_f, term_f, trunc_f, raw_obs=cur_raw_obs, raw_next=raw_trans)
                    raw_obs_np = raw_next_f32
                    prev_done_np = np.maximum(term_f, trunc_f)

                global_step += args.num_envs
                final_infos = infos.get("final_info")
                if final_infos is not None:
                    info_mask = infos.get("_final_info")
                    for index, info in enumerate(final_infos):
                        if info_mask is not None and not info_mask[index]:
                            continue
                        if info and "episode" in info:
                            if suppress[index]:
                                suppress[index] = False
                                continue
                            ep_ret = float(np.asarray(info["episode"]["r"]).item())
                            ep_len = float(np.asarray(info["episode"]["l"]).item())
                            writer.add_scalar("charts/episodic_return", ep_ret, global_step)
                            writer.add_scalar("charts/episodic_length", ep_len, global_step)
                            recent_returns.append(ep_ret)
                            print(f"global_step={global_step}, episodic_return={ep_ret}", flush=True)

            with timer.span("diagnostics"), torch.no_grad():
                rollout_engine.upload_rollout()
                batch = transfer.upload()
                obs_m, obs_s = critic_trainer.obs_mean, critic_trainer.obs_std
                b_raw_obs = batch.fields["raw_obs"].reshape(args.batch_size, state_dim)
                b_raw_next = batch.fields["raw_next"].reshape(args.batch_size, state_dim)
                b_x = ((b_raw_obs - obs_m) / obs_s).clamp(-args.obs_clip, args.obs_clip)
                b_x_next = ((b_raw_next - obs_m) / obs_s).clamp(-args.obs_clip, args.obs_clip)
                b_act = rollout_engine.rollout_a_unit.reshape(args.batch_size, action_dim)

                q_cur_chunks = []
                q_nxt_chunks = []
                for s0 in range(0, args.batch_size, 2048):
                    s1 = min(s0 + 2048, args.batch_size)
                    q_cur_chunks.append(critic_trainer.q_mean(b_x[s0:s1], b_act[s0:s1]))
                    a_nxt_mean = actor.act_unit_mean(b_x_next[s0:s1])
                    q_nxt_chunks.append(critic_trainer.q_mean(b_x_next[s0:s1], a_nxt_mean))
                q_cur = torch.cat(q_cur_chunks, dim=0).view(args.num_steps, args.num_envs)
                q_nxt = torch.cat(q_nxt_chunks, dim=0).view(args.num_steps, args.num_envs)
                rew_ev = (
                    (batch.rewards / critic_trainer.reward_scale).clamp(-args.reward_clip, args.reward_clip)
                    if args.use_reward_norm
                    else batch.rewards
                )
                _, returns_ev = gae_fn(
                    rew_ev, q_cur, batch.terminations, batch.truncations, q_nxt, args.gamma, 0.95
                )
                prefit_ev = explained_variance(q_cur.reshape(-1), returns_ev.reshape(-1))
                exec_action_std = b_act.std(dim=0, unbiased=False).mean()

                # Refresh frozen canonical normalization frame BEFORE critic training & buffer insertion
                frame_mean, frame_std = obs_norm.snapshot()
                rew_scale = (
                    float(np.sqrt(rew_norm.variances[0] + rew_norm.epsilon)) if rew_norm is not None else 1.0
                )
                rollout_engine.set_obs_frame(frame_mean, frame_std)
                critic_trainer.set_norm_frame(frame_mean, frame_std, rew_scale)

                buffer.add_rollout(
                    batch.fields["raw_obs"],
                    batch.fields["raw_next"],
                    rollout_engine.rollout_a_unit,
                    batch.rewards,
                    batch.terminations,
                    batch.truncations,
                )

            if stopping["signal"] is not None:
                break

            # Exact iter-1 warmup gate: critic warms up for full rollout before actor starts on iter 2!
            actor_ready = critic_trainer.updates > 0
            if iteration == 1 and not actor_ready:
                iter1_actor_skipped = True

            critic_metrics_acc = torch.zeros_like(critic_trainer.block_metrics)
            actor_metrics: dict[str, torch.Tensor] = {}
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    cm_rnd, _ = critic_trainer.train_round(round_updates)
                    critic_metrics_acc.add_(cm_rnd / float(args.num_rounds))
                with timer.span("update"):
                    last_round = rnd == (args.num_rounds - 1)
                    if last_round and hindsight.adapt:
                        hindsight.update(
                            actor_trainer.eval_hindsight_triple,
                            critic_trainer.obs_mean,
                            critic_trainer.obs_std,
                            args.obs_clip,
                        )
                    if actor_ready:
                        actor_metrics = actor_trainer.update(
                            buffer,
                            hindsight,
                            record_hindsight=last_round,
                        )
                        actor_updates_performed += 1

            with timer.span("diagnostics"), torch.no_grad():
                diag = {
                    **{f"critic/{name}": val for name, val in zip(critic_trainer.metric_names, critic_metrics_acc)},
                    "critic/prefit_ev": prefit_ev,
                    "critic/k0_mass_frac": buffer.k0_mass_fraction(),
                    "critic/reward_scale": critic_trainer.reward_scale,
                    "policy/exec_action_std": exec_action_std,
                    **actor_metrics,
                }
                scalars = gather_metrics(diag)

            nonfinite = [k for k, v in scalars.items() if k != "critic/prefit_ev" and not math.isfinite(v)]
            if nonfinite:
                raise FloatingPointError(f"nonfinite metrics at iter {iteration}: {nonfinite}")
            history.append(scalars)

            now = time.perf_counter()
            sps = int((global_step - interval_step) / max(now - interval_start, 1e-6))
            interval_start, interval_step = now, global_step
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("training/critic_updates", critic_trainer.updates, global_step)
            writer.add_scalar("training/target_version", critic_trainer.target_version, global_step)
            for tag, val in scalars.items():
                writer.add_scalar(tag, val, global_step)
            timing_summary = timer.summary()
            for phase in ("env", "rollout", "critic", "update", "diagnostics"):
                writer.add_scalar(f"timing/{phase}_s", timing_summary.get(phase, {}).get("total_s", 0.0), global_step)
            timer.reset()

            if iteration <= 6 or iteration % args.log_interval == 0 or iteration == args.num_iterations:
                ret_str = f"{np.mean(recent_returns):7.1f}" if recent_returns else "    n/a"
                print(
                    f"iter={iteration:4d} step={global_step:8d} sps={sps:6d} ret20={ret_str} "
                    f"kl={scalars.get('actor/kl_total', 0.0):.4f}"
                    f"(m={scalars.get('actor/kl_mean', 0.0):.3f},c={scalars.get('actor/kl_cov', 0.0):.3f})"
                    f"/{scalars.get('actor/kl_radius', args.actor_kl_target):.3f} "
                    f"kr={scalars.get('actor/kl_quad_ratio', 1.0):.2f} "
                    f"ef/eh={scalars.get('hindsight/kl_ratio', 4.0):.2f} "
                    f"pcg={scalars.get('actor/pcg_iters', 0.0):.0f}({scalars.get('actor/pcg_res', 0.0):.1e}) "
                    f"sig=({scalars.get('policy/sigma_mean_l1', args.init_sigma_hidden):.3f},"
                    f"{scalars.get('policy/sigma_mean_l2', args.init_sigma_hidden):.3f},"
                    f"{scalars.get('policy/sigma_mean_l3', args.init_sigma_out):.3f}) "
                    f"w=({scalars.get('policy/w1_norm', 0.0):.1f},{scalars.get('policy/w2_norm', 0.0):.1f},"
                    f"{scalars.get('policy/w3_norm', 0.0):.1f}) "
                    f"td={scalars['critic/absolute_td']:.2f} ev={scalars['critic/prefit_ev']:.2f} "
                    f"a={scalars.get('actor/alpha', 0.0):.2f} dq={scalars.get('actor/val_gain_qbar', 0.0):+.3f}",
                    flush=True,
                )

            if args.save_model and args.checkpoint_interval > 0 and global_step >= next_checkpoint:
                writer.flush()
                _save_run_checkpoint(
                    out_dir, args, global_step, iteration, actor, critic_trainer, obs_norm, rew_norm, "periodic"
                )
                last_saved_step = global_step
                while next_checkpoint <= global_step:
                    next_checkpoint += args.checkpoint_interval

        final_ckpt_path = None
        if args.save_model and global_step > 0:
            reason = "signal" if stopping["signal"] is not None else "final"
            writer.flush()
            if last_saved_step != global_step:
                final_ckpt_path = _save_run_checkpoint(
                    out_dir, args, global_step, iteration, actor, critic_trainer, obs_norm, rew_norm, reason
                )
            else:
                final_ckpt_path = out_dir / "checkpoint.pt"

    return {
        "global_step": global_step,
        "iterations": iteration,
        "history": history,
        "actor_updates_performed": actor_updates_performed,
        "iter1_actor_skipped": iter1_actor_skipped,
        "critic_updates": critic_trainer.updates,
        "target_version": critic_trainer.target_version,
        "checkpoint_path": final_ckpt_path,
        "actor": actor,
        "critic_trainer": critic_trainer,
        "obs_norm": obs_norm,
        "rew_norm": rew_norm,
    }


def main():
    run_training(tyro.cli(Args))


if __name__ == "__main__":
    main()
