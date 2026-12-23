# QSD Bayesian Per-Weight Readout v8:
# Pure Weight-Sampled Bayesian Linear Readout (W_3, b_3) ~ N(M_0 + z@Delta, diag(w)) +
# Exact Joint Action-Space Block-PCG + Odd-in-z Helmert Posterior Weight Bank (Zero Action Noise).
#
# Architectural breakthrough escaping v2..v7's 8.5k-10.5k ceiling toward 14.7k-17.3k Q-SALE/QSD SOTA:
# 1. Per-Weight Bayesian Readout with Linear Variance Parameterization w = sigma^2 (390 weights):
#    - Deterministic 64x64 trunk produces bounded features h_2(x); every readout weight (W_3, b_3)
#      has its own mean M_{0, j, k} and variance w_{j, k} = sigma_{j, k}^2 (sampled every step via
#      exact Local Reparameterization -> ZERO action noise, 100% pure weight sampling!).
#    - Exact induced action law: u_{3, j}(x) ~ N(m_j(x), v_j(x)), a_j = tanh(u_{3, j}), where
#        v_j(x) = w_{b3, j} + sum_{k=1}^{64} w_{W3, j, k} * h_{2, k}(x)^2.
#    - Eliminates v6/v7's L1 correlated noise pollution (94% Var(u3), 0.42 cross-joint corr) and
#      ||W2||^2 ||W3||^2 explosion loop, while unlocking 65-feature state-dependent precision per joint!
#    - Affine variance w = sigma^2 eliminates log_sigma's 10,000x Fisher mismatch & exp(2*dL) overshoot;
#      individual feature variances cleanly reach exact 0.0 and wake back up smoothly (w_{b3} >= 9e-4).
# 2. Odd-in-z Helmert (K-1) Weight-Space Posterior Bank Delta_orth (ZERO IndexHead MLP!):
#    - Parameterizes zero-mean posterior readout perturbations via orthonormal Helmert basis Q in R^{Kx(K-1)}:
#        M(z_orth) = M_0 + (1/sqrt(K-1)) * sum_{r=0}^{K-2} z_{orth, r} Delta_{orth, r},  ||z_orth|| = sqrt(K-1).
#    - Strictly odd in z (cancels OOD bias just like qsd_fast_ens_v7's IndexHead), shares trunk with z=0,
#      zero CG nullspace, and gives EXACT closed-form expectation over the z-sphere in BOTH F_joint and
#      FP64 KL_joint = KL_mean + KL_delta (zero z-sampling variance in Fisher/KL, F_{M0, Delta} === 0)!
#    - Double-antithetic (+-z, +-eps) with shared +-eps cancels cross-head gradient noise to machine precision.
# 3. Exact Joint Action-Space Fisher Block-Cholesky/K-FAC PCG on ALL 5 Parameter Blocks:
#    - Exact IEEE FP32 JVP/VJP + chunked FP64 accumulation (including exact dv/dW1, dv/dW2, dd/dW1, dd/dW2)
#      + block-scaled damping + active-set box mask on w -> converges to <1e-5 in ~15-25 iters!
# 4. Exact qsd_fast_ens_v7 Critic & Trust Parity:
#    - Pure SALE encoder (act_pred_coef=0.0, fixing v6/v7's 100x unnormalized act_pred hijacking of zsa),
#      TD(0) default (trace_lambda=0.0), K=8 bilinear-prior critic, on-policy N0=8192 actor states,
#      paired-MC SE validation gate (gain >= -2.0 * sem, first-pass accept), and real Kalman HindsightTrust
#      with cached (m, v) probe laws and share_ema radius inflation.
#
# Hypothesis: giving pure weight-sampled 64x64 policies exact heteroscedastic readout variance + exact
# joint action-space Fisher + odd-in-z linear weight posterior exploration lifts HalfCheetah-v4 from
# 10.5k into the 14k-17k Q-SALE / QSD regime at ~8k-12k SPS.
import copy
import hashlib
import math
import os
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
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
    TrackingPooledObsNorm,
    compute_mc_returns_np,
    lap_huber_per_sample,
    make_training_env,
    raw_transition_observations,
    solve_backward,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import (
    PackedEnsembleCriticV6,
    exact_fp32_matmul,
    probe_trust_step,
)

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def helmert_basis(k: int, device: torch.device) -> torch.Tensor:
    """Orthonormal Helmert matrix Q in R^{K x (K-1)}: Q^T Q = I_{K-1}, Q Q^T = I_K - 11^T/K, 1^T Q = 0."""
    Q = torch.zeros(k, k - 1, dtype=torch.float32, device=device)
    for r in range(k - 1):
        m = r + 1
        scale = 1.0 / math.sqrt(float(m * (m + 1)))
        Q[:m, r] = scale
        Q[m, r] = -float(m) * scale
    return Q


def apply_h2_act(u2: torch.Tensor, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    if kind == "tanh":
        h = torch.tanh(u2)
        return h, 1.0 - h.square()
    if kind == "sigmoid":
        # sigmoid(2*u2) in (0, 1): strictly bounded AND asymmetric (h^2 -> 0 on negative half-space!)
        # E[h^2] ~ 0.34 at init matching tanh, with derivative 2*h*(1-h) = 0.5 at 0.
        h = torch.sigmoid(2.0 * u2)
        return h, 2.0 * h * (1.0 - h)
    if kind == "silu":
        s = torch.sigmoid(u2)
        h = u2 * s
        return h, s * (1.0 + u2 * (1.0 - s))
    raise ValueError(f"unknown h2_act={kind}")


def apply_h2_act_np(u2: np.ndarray, kind: str) -> np.ndarray:
    if kind == "tanh":
        return np.tanh(u2)
    if kind == "sigmoid":
        x = np.clip(2.0 * u2, -40.0, 40.0)
        return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)
    if kind == "silu":
        x = np.clip(u2, -40.0, 40.0)
        return (u2 / (1.0 + np.exp(-x))).astype(np.float32)
    raise ValueError(f"unknown h2_act={kind}")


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

    # Pure Weight-Sampled Bayesian Readout Actor (ZERO action noise, 64x64 MLP)
    actor_hidden_dim: int = 64
    h2_act: Literal["tanh", "sigmoid", "silu"] = "tanh"
    init_w3_gain: float = 0.01
    """near-zero initial mean action with nonzero step-1 trunk Jacobian"""
    init_v_total: float = 0.25
    """initial induced pre-tanh variance v_j ~ 0.25 (std(u3)~0.50, astd~0.42)"""
    init_v_bias_frac: float = 0.20
    """fraction of initial v_j on bias weight w_{b3} (20% -> 0.05) vs 64 feature weights w_{W3} (80%)"""
    w_w3_min: float = 0.0
    w_w3_max: float = 0.25
    w_b3_min: float = 9e-4
    """sqrt(9e-4) = 0.03 min pre-tanh std -> smooth C^inf everywhere"""
    w_b3_max: float = 2.25
    indexed: bool = True
    """odd-in-z Helmert (K-1) linear readout weight bank Delta_orth (ZERO IndexHead MLP)"""
    var_grad_source: Literal["joint", "mean_only"] = "joint"
    """joint: scalar objective (0.5, 0.25, 0.25) into all params; mean_only: w sees z=0 Q_bar only"""

    # QSD K=8 Ensemble Critic + Pure SALE (act_pred_coef=0.0!)
    ensemble_heads: int = 8
    prior_coef: float = 0.1
    prior_width: int = 64
    hidden_dim: int = 256
    zs_dim: int = 256
    act_pred_coef: float = 0.0
    """0.0 = pure SALE (fixes v6/v7's unnormalized act_pred hijacking of zsa)"""
    encoder_lr: float = 3e-4
    critic_lr: float = 3e-4
    critic_batch_size: int = 256
    num_rounds: int = 2
    critic_updates_per_rollout: int = 512
    critic_graph_block_size: int = 8
    target_update_samples: int = 65536
    trace_lambda: float = 0.0
    """0.0 = unbiased TD(0) matching 17.3k qsd_fast_ens_v7"""
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4
    history_span: int = 8
    history_decay: float = 0.70710678
    next_policy_samples: int = 2

    # Exact Joint Action-Space Block-PCG & Real QSD Kalman HindsightTrust
    actor_warmup_rollouts: int = 1
    actor_mean_pairs: int = 2
    """2 antithetic eps pairs (4 draws) for z=0 on all N0=8192 fresh rollout states"""
    actor_indexed_pairs: int = 1
    """1 shared antithetic eps pair across +z_i and -z_i (4 indexed draws/state)"""
    actor_val_pairs: int = 4
    """4 antithetic eps pairs (8 draws) for paired-MC SE CRN validation on N0 states"""
    pcg_iters: int = 60
    pcg_tol: float = 1e-5
    fisher_rel_damp: float = 1e-3
    """block-relative damping on trunk, M0, Delta"""
    fisher_rel_damp_w: float = 1e-2
    """block-relative damping on linear variance w to stabilize collinear h_2^2 modes"""
    actor_kl_target: float = 0.03
    trust_adapt: bool = True
    trust_min_kl: float = 0.005
    trust_max_kl: float = 0.50
    trust_growth: float = 2.0
    trust_ema: float = 0.90
    pess_beta_max: float = 10.0
    ccal_warmup_updates: int = 2
    ccal_max: float = 4.0
    actor_gain_se_mult: float = 2.0
    """qsd_fast_ens_v7 paired-MC SE gate: accept FIRST trial passing gain >= -mult * sem"""
    ent_coef_act: float = 0.0
    """optional action-space Jacobian entropy weight (0.0 by default)"""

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


class BayesianReadoutLayoutV8:
    """Flat parameter layout for phi = (W1, b1, W2, b2, M0, w, [Delta_orth])."""

    def __init__(self, state_dim: int, hidden_dim: int, action_dim: int, heads: int, indexed: bool, device: torch.device):
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_dim = int(action_dim)
        self.heads = int(heads)
        self.k_orth = heads - 1
        self.indexed = bool(indexed)
        self.h_aug_dim = hidden_dim + 1
        self.device = device

        specs = [
            ("w1", (hidden_dim, state_dim)),
            ("b1", (hidden_dim,)),
            ("w2", (hidden_dim, hidden_dim)),
            ("b2", (hidden_dim,)),
            ("m0", (action_dim, hidden_dim + 1)),
            ("w", (action_dim, hidden_dim + 1)),
        ]
        if self.indexed:
            specs.append(("delta", (self.k_orth, action_dim, hidden_dim + 1)))

        self.names = tuple(s[0] for s in specs)
        self.shapes = tuple(s[1] for s in specs)
        slices = []
        off = 0
        for _, shape in specs:
            sz = int(math.prod(shape))
            slices.append(slice(off, off + sz))
            off += sz
        self.slices = tuple(slices)
        self.param_dim = off
        self.w1_sl, self.b1_sl, self.w2_sl, self.b2_sl, self.m0_sl, self.w_sl = self.slices[:6]
        self.delta_sl = self.slices[6] if self.indexed else slice(off, off)
        self.helmert_Q = helmert_basis(heads, device)  # (K, K-1)

    def split(self, phi: torch.Tensor):
        h, s, a = self.hidden_dim, self.state_dim, self.action_dim
        w1 = phi[self.w1_sl].view(h, s)
        b1 = phi[self.b1_sl]
        w2 = phi[self.w2_sl].view(h, h)
        b2 = phi[self.b2_sl]
        m0 = phi[self.m0_sl].view(a, h + 1)
        w = phi[self.w_sl].view(a, h + 1)
        delta = phi[self.delta_sl].view(self.k_orth, a, h + 1) if self.indexed else None
        return w1, b1, w2, b2, m0, w, delta

    def pack(self, w1, b1, w2, b2, m0, w, delta=None) -> torch.Tensor:
        parts = [w1.reshape(-1), b1.reshape(-1), w2.reshape(-1), b2.reshape(-1), m0.reshape(-1), w.reshape(-1)]
        if self.indexed:
            parts.append(delta.reshape(-1))
        return torch.cat(parts, dim=0)

    def init_phi_and_bounds(self, args: Args, device: torch.device):
        h, s, a = self.hidden_dim, self.state_dim, self.action_dim
        w1 = torch.empty(h, s, dtype=torch.float32, device=device)
        nn.init.orthogonal_(w1, gain=math.sqrt(2.0))
        b1 = torch.zeros(h, dtype=torch.float32, device=device)
        w2 = torch.empty(h, h, dtype=torch.float32, device=device)
        nn.init.orthogonal_(w2, gain=math.sqrt(2.0))
        b2 = torch.zeros(h, dtype=torch.float32, device=device)

        m0 = torch.zeros(a, h + 1, dtype=torch.float32, device=device)
        nn.init.orthogonal_(m0[:, :-1], gain=args.init_w3_gain)

        # Calibrate initial variance weights w = sigma^2 to exact init_v_total (~0.25)
        with torch.no_grad():
            probe_x = torch.randn(2048, s, dtype=torch.float32, device=device)
            h1_p = torch.tanh(F.linear(probe_x, w1, b1))
            h2_p, _ = apply_h2_act(F.linear(h1_p, w2, b2), args.h2_act)
            mean_h2_sq_sum = float(h2_p.square().sum(dim=-1).mean().clamp_min(1.0))

        v_bias = args.init_v_total * args.init_v_bias_frac
        v_feat_each = (args.init_v_total * (1.0 - args.init_v_bias_frac)) / mean_h2_sq_sum
        w = torch.empty(a, h + 1, dtype=torch.float32, device=device)
        w[:, :-1].fill_(v_feat_each)
        w[:, -1].fill_(v_bias)

        w_min = torch.empty_like(w)
        w_min[:, :-1].fill_(args.w_w3_min)
        w_min[:, -1].fill_(args.w_b3_min)
        w_max = torch.empty_like(w)
        w_max[:, :-1].fill_(args.w_w3_max)
        w_max[:, -1].fill_(args.w_b3_max)
        w.clamp_(w_min, w_max)

        delta = torch.zeros(self.k_orth, a, h + 1, dtype=torch.float32, device=device) if self.indexed else None
        phi = self.pack(w1, b1, w2, b2, m0, w, delta)
        return phi, w_min.reshape(-1), w_max.reshape(-1)


class BayesianReadoutAgentV8(nn.Module):
    """64x64 Pure Weight-Sampled Bayesian Readout Actor + K=8 QSD SALE Critic."""

    def __init__(self, envs, args: Args, device: torch.device):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("BayesianReadoutAgentV8 requires a Box action space")
        low = np.asarray(space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(space.high, dtype=np.float32).reshape(-1)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("action bounds must be finite and strictly ordered")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.state_dim = int(np.prod(envs.single_observation_space.shape))
        self.ensemble_heads = int(args.ensemble_heads)
        self.h2_act = args.h2_act
        self.indexed = bool(args.indexed)
        self.layout = BayesianReadoutLayoutV8(
            self.state_dim, args.actor_hidden_dim, self.action_dim, self.ensemble_heads, self.indexed, device
        )

        self.register_buffer("action_low", torch.as_tensor(low.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_high", torch.as_tensor(high.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_mid", 0.5 * (self.action_low + self.action_high))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))

        phi_init, w_min_flat, w_max_flat = self.layout.init_phi_and_bounds(args, device)
        self.register_buffer("phi", phi_init)
        self.register_buffer("w_min_flat", w_min_flat)
        self.register_buffer("w_max_flat", w_max_flat)

        # Pure SALE encoder (act_pred_coef=0.0 default)
        self.encoder = ActivationSALEEncoder(
            self.state_dim, self.action_dim, self.action_dim, args.zs_dim, args.hidden_dim
        ).to(device)
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(self.encoder).requires_grad_(False)

        self.critic = PackedEnsembleCriticV6(
            args.ensemble_heads,
            self.state_dim,
            self.action_dim,
            args.zs_dim,
            args.hidden_dim,
            args.prior_coef,
            args.prior_width,
            args.seed,
        ).to(device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)

    def forward_law(self, x: torch.Tensor, phi: torch.Tensor | None = None):
        """Returns (m0, v, d_orth, h1, dh1, h2, dh2, h_aug) on N states."""
        p = self.phi if phi is None else phi
        w1, b1, w2, b2, m0, w, delta = self.layout.split(p)
        u1 = F.linear(x, w1, b1)
        h1 = torch.tanh(u1)
        dh1 = 1.0 - h1.square()
        u2 = F.linear(h1, w2, b2)
        h2, dh2 = apply_h2_act(u2, self.h2_act)
        ones = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)
        h_aug = torch.cat((h2, ones), dim=-1)
        h_sq = h_aug.square()
        m_out = F.linear(h_aug, m0)
        v_out = F.linear(h_sq, w).clamp_min(1e-6)
        if self.indexed and delta is not None:
            # d_orth: (N, K-1, d_a)
            d_orth = torch.einsum("nh,rah->nra", h_aug, delta)
        else:
            d_orth = None
        return m_out, v_out, d_orth, h1, dh1, h2, dh2, h_aug

    def q_values(self, x: torch.Tensor, a_unit: torch.Tensor, *, target: bool = False) -> torch.Tensor:
        enc = self.fixed_encoder_target if target else self.fixed_encoder
        crit = self.critic_target if target else self.critic
        zs = enc.zs(x)
        zsa = enc.zsa(zs, a_unit)
        return crit(x, a_unit, zsa, zs)


class BayesianReadoutRolloutEngineV8:
    """Zero-GPU-sync CPU rollout engine with episode-persistent continuous sphere z_orth & weight sampling."""

    def __init__(self, agent: BayesianReadoutAgentV8, args: Args, device: torch.device):
        self.agent = agent
        self.layout = agent.layout
        self.args = args
        self.device = device
        self.num_envs = args.num_envs
        self.num_steps = args.num_steps
        self.k_orth = self.layout.k_orth
        self.inv_sqrt_km1 = 1.0 / math.sqrt(float(self.k_orth))
        self.indexed = agent.indexed
        self.h2_act = args.h2_act
        self.rng = np.random.default_rng(args.seed + 101)

        self.obs_mean_np = np.zeros(agent.state_dim, dtype=np.float32)
        self.obs_std_np = np.ones(agent.state_dim, dtype=np.float32)
        self.act_mid_np = agent.action_mid.detach().cpu().numpy()
        self.act_half_np = agent.action_half.detach().cpu().numpy()

        h, s, a = self.layout.hidden_dim, agent.state_dim, agent.action_dim
        self.w1_np = np.empty((h, s), dtype=np.float32)
        self.b1_np = np.empty((h,), dtype=np.float32)
        self.w2_np = np.empty((h, h), dtype=np.float32)
        self.b2_np = np.empty((h,), dtype=np.float32)
        self.m0_np = np.empty((a, h + 1), dtype=np.float32)
        self.w_np = np.empty((a, h + 1), dtype=np.float32)
        self.delta_np = np.zeros((self.k_orth, a, h + 1), dtype=np.float32)

        # Per-env continuous sphere z_orth (||z_orth|| = sqrt(K-1)) & episode-persistent readout weights M_e
        self.z_orth_env = self._sample_sphere(self.num_envs)
        self.m_env_np = np.empty((self.num_envs, a, h + 1), dtype=np.float32)
        self._h_aug_buf = np.ones((self.num_envs, h + 1), dtype=np.float32)

        self._a_host = torch.empty(self.num_steps, self.num_envs, a, dtype=torch.float32, pin_memory=True)
        self._a_np = self._a_host.numpy()
        self.rollout_a_unit = torch.empty(self.num_steps, self.num_envs, a, dtype=torch.float32, device=device)
        self.refresh_policy_host()

    def _sample_sphere(self, count: int) -> np.ndarray:
        u = self.rng.standard_normal((count, self.k_orth), dtype=np.float32)
        nrm = np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        return (u * (math.sqrt(float(self.k_orth)) / nrm)).astype(np.float32)

    def _rebuild_env_readouts(self, env_idx=None):
        if not self.indexed:
            if env_idx is None:
                self.m_env_np[...] = self.m0_np[None, :, :]
            else:
                self.m_env_np[env_idx] = self.m0_np[None, :, :]
            return
        if env_idx is None:
            # (E, K-1) x (K-1, d_a, H+1) -> (E, d_a, H+1)
            self.m_env_np[...] = self.m0_np[None] + self.inv_sqrt_km1 * np.einsum(
                "er,rah->eah", self.z_orth_env, self.delta_np
            )
        else:
            self.m_env_np[env_idx] = self.m0_np[None] + self.inv_sqrt_km1 * np.einsum(
                "er,rah->eah", self.z_orth_env[env_idx], self.delta_np
            )

    @torch.no_grad()
    def set_obs_frame(self, mean: np.ndarray, std: np.ndarray):
        self.obs_mean_np[...] = mean
        self.obs_std_np[...] = std

    @torch.no_grad()
    def refresh_policy_host(self):
        w1, b1, w2, b2, m0, w, delta = self.layout.split(self.agent.phi)
        self.w1_np[...] = w1.detach().cpu().numpy()
        self.b1_np[...] = b1.detach().cpu().numpy()
        self.w2_np[...] = w2.detach().cpu().numpy()
        self.b2_np[...] = b2.detach().cpu().numpy()
        self.m0_np[...] = m0.detach().cpu().numpy()
        self.w_np[...] = w.detach().cpu().numpy()
        if self.indexed and delta is not None:
            self.delta_np[...] = delta.detach().cpu().numpy()
        self._rebuild_env_readouts()

    @torch.no_grad()
    def begin_rollout(self):
        self.refresh_policy_host()

    def _forward_numpy(self, x: np.ndarray) -> np.ndarray:
        h1 = np.tanh(x @ self.w1_np.T + self.b1_np)
        h2 = apply_h2_act_np(h1 @ self.w2_np.T + self.b2_np, self.h2_act)
        self._h_aug_buf[:, :-1] = h2
        # Mean from episode-persistent readout weights M_e; variance from per-weight sigma^2 = w!
        if self.indexed:
            m = np.einsum("eah,eh->ea", self.m_env_np, self._h_aug_buf)
        else:
            m = self._h_aug_buf @ self.m0_np.T
        v = np.maximum((self._h_aug_buf * self._h_aug_buf) @ self.w_np.T, 1e-6)
        eps = self.rng.standard_normal(m.shape, dtype=np.float32)
        u3 = m + np.sqrt(v) * eps
        return np.tanh(u3)

    def step_act(self, step: int, raw_obs_np: np.ndarray, prev_done_np: np.ndarray) -> np.ndarray:
        done_idx = np.flatnonzero(prev_done_np > 0.5)
        if done_idx.size > 0 and self.indexed:
            self.z_orth_env[done_idx] = self._sample_sphere(done_idx.size)
            self._rebuild_env_readouts(done_idx)
        x = np.clip((raw_obs_np - self.obs_mean_np) / self.obs_std_np, -10.0, 10.0).astype(np.float32, copy=False)
        a_unit = self._forward_numpy(x)
        self._a_np[step] = a_unit
        a_env = self.act_mid_np + self.act_half_np * a_unit
        if not np.isfinite(a_env).all():
            raise FloatingPointError("Bayesian readout actor produced nonfinite actions")
        return a_env.reshape((self.num_envs,) + self.agent.action_shape).copy()

    def act_warmup(self, norm_obs_np: np.ndarray) -> np.ndarray:
        a_unit = self._forward_numpy(np.asarray(norm_obs_np, dtype=np.float32))
        a_env = self.act_mid_np + self.act_half_np * a_unit
        if not np.isfinite(a_env).all():
            raise FloatingPointError("warmup actor produced nonfinite actions")
        return a_env.reshape((self.num_envs,) + self.agent.action_shape)

    @torch.no_grad()
    def upload_rollout(self):
        self.rollout_a_unit.copy_(self._a_host, non_blocking=self.args.non_blocking_transfers)


class SimpleRecencyLAPBufferV8:
    """Short-window on-policy batch-history GPU buffer with robust k=0 priority init."""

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
    ):
        slot = self.slot_ptr
        s0 = slot * self.batch_size
        s1 = s0 + self.batch_size
        self.raw_obs[s0:s1].copy_(raw_obs.reshape(self.batch_size, -1))
        self.raw_next[s0:s1].copy_(raw_next.reshape(self.batch_size, -1))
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

    def current_rollout_raw_obs(self) -> torch.Tensor:
        return self.raw_obs[self.last_slot_start : self.last_slot_start + self.batch_size]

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
# Exact Closed-Form Sphere KL in FP64: KL_joint = KL_mean + KL_delta
# =============================================================================
@torch.no_grad()
def exact_joint_sphere_kl_fp64(
    m_old: torch.Tensor,
    v_old: torch.Tensor,
    d_old: torch.Tensor | None,
    m_new: torch.Tensor,
    v_new: torch.Tensor,
    d_new: torch.Tensor | None,
    k_orth: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact diffeomorphism-invariant FP64 KL = 0.5*KL(z=0) + 0.5*E_z[KL(z)] = KL_mean + KL_delta."""
    mo, mn = m_old.double(), m_new.double()
    vo, vn = v_old.double().clamp_min(1e-12), v_new.double().clamp_min(1e-12)
    kl_m_per_dim = 0.5 * ((mn - mo).square() / vn + vo / vn - 1.0 + (vn / vo).log())
    kl_mean = kl_m_per_dim.sum(dim=-1).mean().clamp_min(0.0)
    if d_old is not None and d_new is not None:
        dd = (d_new - d_old).double()  # (N, K-1, d_a)
        # 0.5 (half weight on indexed) * 0.5 (Gaussian 1/2) * (1/(K-1)) = 0.25 / (K-1)
        kl_delta = (0.25 / float(k_orth)) * (dd.square().sum(dim=1) / vn).sum(dim=-1).mean().clamp_min(0.0)
    else:
        kl_delta = torch.zeros((), dtype=torch.float64, device=m_old.device)
    return kl_mean + kl_delta, kl_mean, kl_delta


@torch.no_grad()
def exact_behavior_kl_from_mean_fp64(v: torch.Tensor, d_orth: torch.Tensor | None, k_orth: int) -> torch.Tensor:
    """Exact closed-form E_{x, z}[KL(pi(0|x) || pi(z|x))] = 0.5/(K-1) * E_x[sum_{r,j} d_{r,j}^2 / v_j]."""
    if d_orth is None:
        return torch.zeros((), dtype=torch.float64, device=v.device)
    return (0.5 / float(k_orth)) * (d_orth.double().square().sum(dim=1) / v.double().clamp_min(1e-12)).sum(dim=-1).mean()


class PureSALECriticTrainerV8:
    """Captured K=8 QSD + Pure SALE critic (TD(0) default, optional Peng Q(lambda))."""

    metric_names = (
        "encoder_loss",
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

    def __init__(self, agent: BayesianReadoutAgentV8, buffer: SimpleRecencyLAPBufferV8, args: Args, device: torch.device):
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
        self.cached_act = torch.zeros(self.cap, agent.action_dim, dtype=torch.float32, device=device)
        self.cached_zs = torch.zeros(self.cap, args.zs_dim, dtype=torch.float32, device=device)
        self.cached_zsa = torch.zeros(self.cap, args.zs_dim, dtype=torch.float32, device=device)
        self.cached_prior = torch.zeros(args.ensemble_heads, self.cap, dtype=torch.float32, device=device)
        self.cached_targets = torch.zeros(self.cap, dtype=torch.float32, device=device)
        self.cached_clip_frac = torch.zeros((), dtype=torch.float32, device=device)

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
            act = buf.a_unit[s0:s1]
            self.cached_x[s0:s1].copy_(x)
            self.cached_x_next[s0:s1].copy_(x_next)
            self.cached_act[s0:s1].copy_(act)

            zs_f = agent.fixed_encoder.zs(x)
            zsa_f = agent.fixed_encoder.zsa(zs_f, act)
            self.cached_zs[s0:s1].copy_(zs_f)
            self.cached_zsa[s0:s1].copy_(zsa_f)
            self.cached_prior[:, s0:s1].copy_(agent.critic.prior(x, act))

            # Bootstrap target V(s') under MEAN policy (z=0)
            t_terms = agent.critic_target.precompute_state_terms(agent.fixed_encoder_target, x_next)
            m_next, v_next_law, _, _, _, _, _, _ = agent.forward_law(x_next)
            sd_next = v_next_law.sqrt()
            n_pairs = max(1, args.next_policy_samples // 2)
            v_sum = torch.zeros(n, dtype=torch.float32, device=self.device)
            for _ in range(n_pairs):
                eps = torch.randn(n, agent.action_dim, dtype=torch.float32, device=self.device)
                for sign in (1.0, -1.0):
                    a_next = torch.tanh(m_next + (sign * sd_next) * eps)
                    q_next = agent.critic_target.forward_from_terms(agent.fixed_encoder_target, x_next, a_next, t_terms)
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
            lanes = lambda t: t.view(n_slots, t_len, n_envs).transpose(0, 1).reshape(t_len, n_slots * n_envs)  # noqa: E731
            t_one = lanes(one_step_targets)
            v_next_l = lanes(next_values)
            w_l = args.gamma * lanes(trace_w)
            correction = solve_backward(w_l * (t_one.roll(-1, dims=0) - v_next_l), w_l)
            targets = one_step_targets + correction.view(t_len, n_slots, n_envs).transpose(0, 1).reshape(size)
        else:
            targets = one_step_targets

        self.cached_targets[:size].copy_(targets)
        torch.minimum(self.running_min, targets.min(), out=self.running_min)
        torch.maximum(self.running_max, targets.max(), out=self.running_max)

    def _encoder_loss(self, x, act, x_next):
        with torch.no_grad():
            target_zs = self.agent.encoder.zs(x_next)
        zs = self.agent.encoder.zs(x)
        zsa = self.agent.encoder.zsa(zs, act)
        return F.mse_loss(zsa, target_zs)

    def _critic_loss(self, x, act, zsa, zs, prior, targets):
        q = self.agent.critic(x, act, zsa, zs, prior_override=prior)
        td = (q - targets.unsqueeze(0)).abs()
        loss = lap_huber_per_sample(td, self.args.min_priority)
        return loss, td.detach(), q.detach()

    def _single_step(self):
        idx = self.buffer.sample(self.args.critic_batch_size)
        x = self.cached_x.index_select(0, idx)
        x_next = self.cached_x_next.index_select(0, idx)
        act = self.cached_act.index_select(0, idx)
        zs = self.cached_zs.index_select(0, idx)
        zsa = self.cached_zsa.index_select(0, idx)
        prior = self.cached_prior.index_select(1, idx)
        targets = self.cached_targets.index_select(0, idx)

        self.enc_optimizer.zero_grad(set_to_none=False)
        enc_loss = self.enc_loss_fn(x, act, x_next)
        enc_loss.backward()
        self.enc_optimizer.step()

        self.crit_optimizer.zero_grad(set_to_none=False)
        crit_loss, td, q = self.crit_loss_fn(x, act, zsa, zs, prior, targets)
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


class ExactQSDHindsightTrustV8:
    """Exact qsd_fast_ens_speed_v1 Kalman/EM HindsightTrust with cached (m, v) laws & share_ema scaling."""

    def __init__(self, args: Args):
        self.args = args
        self.adapt = bool(args.trust_adapt)
        self.epsilon = float(args.actor_kl_target)
        self.radius = float(args.actor_kl_target)
        self.probes = ([], [], [], [])
        self.kf_state = None
        self.pending = None
        self.ratio_ema = 0.0
        self.ratio_weight = 0.0
        self.a2_ema = 0.0
        self.a2_weight = 0.0
        self.slope = 1.0
        self.pess_updates = 0
        self.share_ema = None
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
        old_mv: tuple[torch.Tensor, torch.Tensor],
        half_mv: tuple[torch.Tensor, torch.Tensor],
        new_mv: tuple[torch.Tensor, torch.Tensor],
        e_half: float,
        e_full: float,
        joint_div: float,
        g_hat: float,
        eps_probe: torch.Tensor,
        predicted_heads: torch.Tensor,
    ):
        """Caches step-time (m, v) laws at z=0 (~1.1 MB) -> pure critic-drift measurement on next rollout."""
        if not (math.isfinite(g_hat) and g_hat > 0.0 and math.isfinite(e_full) and e_full > 1.5 * e_half > 0.0):
            return
        self.pending = (
            raw_obs.detach().clone(),
            (old_mv[0].detach().clone(), old_mv[1].detach().clone()),
            (half_mv[0].detach().clone(), half_mv[1].detach().clone()),
            (new_mv[0].detach().clone(), new_mv[1].detach().clone()),
            float(e_half),
            float(e_full),
            float(joint_div),
            float(g_hat),
            eps_probe.detach().clone(),
            predicted_heads.detach().clone(),
        )

    @torch.no_grad()
    def update(self, eval_mv_heads_fn, obs_mean: torch.Tensor, obs_std: torch.Tensor):
        if self.pending is None:
            return
        raw_obs, old_mv, half_mv, new_mv, e_half, e_full, joint_div, g_hat, eps_probe, predicted_heads = self.pending
        self.pending = None

        x = ((raw_obs - obs_mean) / obs_std).clamp(-10.0, 10.0)
        q_old = eval_mv_heads_fn(x, old_mv[0], old_mv[1], eps_probe)
        q_half = eval_mv_heads_fn(x, half_mv[0], half_mv[1], eps_probe)
        q_new = eval_mv_heads_fn(x, new_mv[0], new_mv[1], eps_probe)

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
        z1 = max(-2.0, min(4.0, g_full / g_hat))
        z2 = max(-2.0, min(4.0, (r1 / rh) * (g_half / g_hat)))
        for hist, val in zip(self.probes, (z1, z2, r1, rh)):
            hist.append(val)

        state = {} if self.kf_state is None else self.kf_state
        state["eps"] = self.epsilon
        target, self.kf_state = probe_trust_step(
            *map(np.asarray, self.probes),
            state,
            eps_min=self.args.trust_min_kl,
            eps_max=self.args.trust_max_kl,
            growth=self.args.trust_growth,
            eps_init=self.args.actor_kl_target,
        )

        decay = self.args.trust_ema
        share = e_full / joint_div if (self.args.indexed and joint_div > 0.0 and math.isfinite(joint_div)) else 1.0
        share = min(1.0, max(0.0, share))
        self.share_ema = share if self.share_ema is None else decay * self.share_ema + (1.0 - decay) * share
        if self.adapt:
            self.epsilon = float(target)
            self.radius = min(max(self.epsilon / max(self.share_ema, 0.25), self.args.trust_min_kl), self.args.trust_max_kl)

        a_t = g_hat / max(r1, 1e-8)
        if math.isfinite(ccal_num) and math.isfinite(ccal_den) and a_t > 1e-8:
            self.ccal_num = decay * self.ccal_num + (1.0 - decay) * (ccal_num / a_t)
            self.ccal_den = decay * self.ccal_den + (1.0 - decay) * (ccal_den / a_t)
            if self.ccal_den > 1e-12:
                self.ccal_raw = self.ccal_num / self.ccal_den

        a_two_point = (r1 * z2 - rh * z1) / max(r1 - rh, 1e-8)
        self.a2_ema = decay * self.a2_ema + (1.0 - decay) * a_two_point
        self.a2_weight = decay * self.a2_weight + (1.0 - decay)
        self.slope = float(self.kf_state["mu"][0]) if self.adapt else (self.a2_ema / self.a2_weight)

        ratio = sigma_delta / g_hat
        if math.isfinite(ratio):
            self.ratio_ema = decay * self.ratio_ema + (1.0 - decay) * ratio
            self.ratio_weight = decay * self.ratio_weight + (1.0 - decay)

        self.pess_updates += 1
        self.last_z1 = z1
        self.last_a = self.slope
        self.last_g_real = g_full
        self.last_g_hat = g_hat


class JointBayesianFisherOperatorV8:
    """Exact Closed-Form Sphere Joint Fisher F_joint over ALL 5 blocks + Block-Cholesky/K-FAC Preconditioner."""

    def __init__(
        self,
        agent: BayesianReadoutAgentV8,
        x: torch.Tensor,
        phi: torch.Tensor,
        *,
        blocked_w: torch.Tensor | None = None,
        rel_damp: float = 1e-3,
        rel_damp_w: float = 1e-2,
    ):
        self.agent = agent
        self.layout = agent.layout
        self.x = x
        self.n = x.shape[0]
        self.device = x.device
        self.indexed = agent.indexed
        self.k_orth = self.layout.k_orth
        self.delta_scale = 0.5 / float(self.k_orth)

        with torch.no_grad(), exact_fp32_matmul():
            w1, b1, w2, b2, m0, w, delta = self.layout.split(phi)
            self.w2 = w2
            self.m0_w = m0[:, :-1]  # (d_a, H)
            self.w_w = w[:, :-1]  # (d_a, H)
            self.delta_w = delta[:, :, :-1] if (self.indexed and delta is not None) else None  # (K-1, d_a, H)

            m_out, v_out, d_orth, h1, dh1, h2, dh2, h_aug = agent.forward_law(x, phi)
            self.m_out = m_out
            self.v_out = v_out
            self.d_orth = d_orth
            self.h1 = h1
            self.dh1 = dh1
            self.h2 = h2
            self.dh2 = dh2
            self.h_aug = h_aug
            self.h_sq = h_aug.square()
            self.inv_v = 1.0 / v_out  # (N, d_a)
            self.inv_v2 = self.inv_v.square()  # (N, d_a)

            if blocked_w is None:
                self.blocked_w = torch.zeros(self.layout.w_sl.stop - self.layout.w_sl.start, dtype=torch.bool, device=self.device)
            else:
                self.blocked_w = blocked_w.to(dtype=torch.bool, device=self.device)
            self.free_w_mask = (~self.blocked_w).double()

            # Build exact per-block preconditioners & exact block-relative dampings!
            adim, h_aug_d = self.layout.action_dim, self.layout.h_aug_dim
            inv_n = 1.0 / float(self.n)
            # 1. Exact M0 blocks: F_{M0, j} = E[(1/v_j) h_aug h_aug^T]  (d_a, H+1, H+1)
            F_m0 = torch.einsum("na,ni,nj->aij", self.inv_v, h_aug, h_aug).double() * inv_n
            # 2. Exact w blocks: F_{w, j} = 0.5 * E[(1/v_j^2) h_sq h_sq^T]  (d_a, H+1, H+1)
            F_w = 0.5 * torch.einsum("na,ni,nj->aij", self.inv_v2, self.h_sq, self.h_sq).double() * inv_n

            # 3. Exact K-FAC trunk diagonals (W2, W1)
            ones = torch.ones(self.n, 1, dtype=torch.float32, device=self.device)
            x_aug = torch.cat((x, ones), dim=-1)
            h1_aug = torch.cat((h1, ones), dim=-1)
            A1 = (x_aug.T @ x_aug).double() * inv_n
            A2 = (h1_aug.T @ h1_aug).double() * inv_n

            # Per-state output metric diagonal on u_2 (N, H):
            # dh2^2 * [ (inv_v @ m0_w^2) + 2*h2^2 * (inv_v2 @ w_w^2) + delta_scale * sum_r (inv_v @ delta_w[r]^2) ]
            b_h2_state = (self.inv_v @ self.m0_w.square()) + 2.0 * h2.square() * (self.inv_v2 @ self.w_w.square())
            if self.indexed and self.delta_w is not None:
                b_h2_state = b_h2_state + self.delta_scale * (self.inv_v @ self.delta_w.square().sum(dim=0))
            b_u2_state = dh2.square() * b_h2_state  # (N, H)
            b2 = b_u2_state.mean(dim=0).double()  # (H,)
            b_u1_state = dh1.square() * (b_u2_state @ self.w2.square())  # (N, H)
            b1 = b_u1_state.mean(dim=0).double()  # (H,)

            # Compute exact block-relative dampings (eliminates 10,000x scale mismatch!)
            mean_diag_m0 = float(torch.diagonal(F_m0, dim1=1, dim2=2).mean())
            mean_diag_w = float(torch.diagonal(F_w, dim1=1, dim2=2).mean())
            mean_diag_w1 = float(b1.mean()) * float(A1.trace()) / float(A1.shape[0])
            mean_diag_w2 = float(b2.mean()) * float(A2.trace()) / float(A2.shape[0])

            self.damp_w1 = max(1e-6, rel_damp * mean_diag_w1)
            self.damp_w2 = max(1e-6, rel_damp * mean_diag_w2)
            self.damp_m0 = max(1e-6, rel_damp * mean_diag_m0)
            self.damp_w = max(1e-6, rel_damp_w * mean_diag_w)
            self.damp_delta = max(1e-6, rel_damp * (self.delta_scale * mean_diag_m0))

            # Build per-block Cholesky preconditioners
            eye_h = torch.eye(h_aug_d, dtype=torch.float64, device=self.device)
            self.L_m0 = torch.linalg.cholesky(F_m0 + self.damp_m0 * eye_h.unsqueeze(0))
            if self.indexed:
                self.L_delta = torch.linalg.cholesky(
                    self.delta_scale * F_m0 + self.damp_delta * eye_h.unsqueeze(0)
                )
            else:
                self.L_delta = None

            # Active-set exact Cholesky per action dim for w!
            self.L_w_free = []
            self.free_w_idx = []
            bw_2d = self.blocked_w.view(adim, h_aug_d)
            for j in range(adim):
                idx_j = torch.nonzero(~bw_2d[j], as_tuple=False).squeeze(-1)
                self.free_w_idx.append(idx_j)
                if idx_j.numel() > 0:
                    F_sub = F_w[j].index_select(0, idx_j).index_select(1, idx_j)
                    F_sub = F_sub + self.damp_w * torch.eye(idx_j.numel(), dtype=torch.float64, device=self.device)
                    self.L_w_free.append(torch.linalg.cholesky(F_sub))
                else:
                    self.L_w_free.append(None)

            # Martens-Grosse factored K-FAC Cholesky for W1, W2
            def make_kfac_chol(A_m, b_v, d_val):
                sd = math.sqrt(d_val)
                ma = float(A_m.trace()) / float(A_m.shape[0])
                mb = float(b_v.mean())
                pi_l = math.sqrt(max(mb, 1e-12) / max(ma, 1e-12))
                L = torch.linalg.cholesky(
                    A_m + (sd / max(pi_l, 1e-6)) * torch.eye(A_m.shape[0], dtype=torch.float64, device=self.device)
                )
                return L, b_v + sd * pi_l

            self.L_a1, self.b1_reg = make_kfac_chol(A1, b1, self.damp_w1)
            self.L_a2, self.b2_reg = make_kfac_chol(A2, b2, self.damp_w2)

            # Flat block damping vector (P,) in FP64
            damp_vec = torch.empty(self.layout.param_dim, dtype=torch.float64, device=self.device)
            damp_vec[self.layout.w1_sl].fill_(self.damp_w1)
            damp_vec[self.layout.b1_sl].fill_(self.damp_w1)
            damp_vec[self.layout.w2_sl].fill_(self.damp_w2)
            damp_vec[self.layout.b2_sl].fill_(self.damp_w2)
            damp_vec[self.layout.m0_sl].fill_(self.damp_m0)
            damp_vec[self.layout.w_sl].fill_(self.damp_w)
            if self.indexed:
                damp_vec[self.layout.delta_sl].fill_(self.damp_delta)
            self.damp_vec = damp_vec

    @torch.no_grad()
    def fvp(self, v: torch.Tensor, *, include_damp: bool = True) -> torch.Tensor:
        """Exact symmetric Fisher-vector product F_joint @ v in FP64 (IEEE FP32 matmuls + chunked FP64 VJP)."""
        lay = self.layout
        v_proj = v.clone()
        if bool(self.blocked_w.any()):
            v_proj[lay.w_sl].mul_(self.free_w_mask)

        scale = float(v_proj.abs().max().clamp_min(1e-30))
        u32 = (v_proj / scale).float()
        vw1, vb1, vw2, vb2, vm0, vw, vdelta = lay.split(u32)

        inv_n = 1.0 / float(self.n)
        n_chunks = 8 if (self.n >= 64 and self.n % 8 == 0) else 1
        cs = self.n // n_chunks
        h, s, a, ha = lay.hidden_dim, lay.state_dim, lay.action_dim, lay.h_aug_dim

        with exact_fp32_matmul():
            # Forward JVP through trunk
            du1 = F.linear(self.x, vw1, vb1)
            dh1_v = du1 * self.dh1
            du2 = F.linear(self.h1, vw2, vb2) + F.linear(dh1_v, self.w2)
            dh2_v = du2 * self.dh2  # (N, H)

            # Mean tangent dm0 (N, d_a)
            dm0 = F.linear(self.h_aug, vm0) + F.linear(dh2_v, self.m0_w)
            # Variance tangent dv (N, d_a): exact linear w + 2*h2*dh2_v @ w_w^T
            dv = F.linear(self.h_sq, vw) + F.linear(2.0 * self.h2 * dh2_v, self.w_w)

            # Gaussian action-space Fisher metric multiply
            g_m0 = (dm0 * self.inv_v) * inv_n
            g_v = (0.5 * dv * self.inv_v2) * inv_n

            # Reverse VJP with chunked FP64 accumulation
            h_aug_c = self.h_aug.view(n_chunks, cs, ha)
            h_sq_c = self.h_sq.view(n_chunks, cs, ha)
            gm0_c = g_m0.view(n_chunks, cs, a)
            gv_c = g_v.view(n_chunks, cs, a)

            out_m0 = torch.einsum("cna,cnh->cah", gm0_c, h_aug_c).double().sum(dim=0)
            out_w = torch.einsum("cna,cnh->cah", gv_c, h_sq_c).double().sum(dim=0)
            g_h2 = F.linear(g_m0, self.m0_w.T) + (2.0 * self.h2) * F.linear(g_v, self.w_w.T)

            if self.indexed and vdelta is not None and self.delta_w is not None:
                # Posterior head tangent dd_r (N, K-1, d_a)
                dd = torch.einsum("nh,rah->nra", self.h_aug, vdelta) + torch.einsum("nh,rah->nra", dh2_v, self.delta_w)
                g_d = dd * (self.delta_scale * inv_n) * self.inv_v.unsqueeze(1)
                gd_c = g_d.view(n_chunks, cs, self.k_orth, a)
                out_delta = torch.einsum("cnra,cnh->crah", gd_c, h_aug_c).double().sum(dim=0)
                g_h2 = g_h2 + torch.einsum("nra,rah->nh", g_d, self.delta_w)
            else:
                out_delta = None

            g_u2 = g_h2 * self.dh2
            gu2_c = g_u2.view(n_chunks, cs, h)
            h1_c = self.h1.view(n_chunks, cs, h)
            out_w2 = torch.einsum("cnk,cnh->ckh", gu2_c, h1_c).double().sum(dim=0)
            out_b2 = gu2_c.double().sum(dim=(0, 1))

            g_u1 = F.linear(g_u2, self.w2.T) * self.dh1
            gu1_c = g_u1.view(n_chunks, cs, h)
            x_c = self.x.view(n_chunks, cs, s)
            out_w1 = torch.einsum("cnh,cnd->chd", gu1_c, x_c).double().sum(dim=0)
            out_b1 = gu1_c.double().sum(dim=(0, 1))

            out = lay.pack(out_w1, out_b1, out_w2, out_b2, out_m0, out_w, out_delta) * scale

        if include_damp:
            out.add_(self.damp_vec * v_proj)
        if bool(self.blocked_w.any()):
            out[lay.w_sl].mul_(self.free_w_mask)
        return out

    @torch.no_grad()
    def precond(self, r: torch.Tensor) -> torch.Tensor:
        """Exact Block-Cholesky (M0, w, Delta) + Martens-Grosse K-FAC (W1, W2) preconditioner in FP64."""
        lay = self.layout
        rw1, rb1, rw2, rb2, rm0, rw, rdelta = lay.split(r)
        # W1, b1
        R1 = torch.cat((rw1, rb1.unsqueeze(-1)), dim=-1)
        Y1 = torch.cholesky_solve(R1.T, self.L_a1).T / self.b1_reg.unsqueeze(-1)
        # W2, b2
        R2 = torch.cat((rw2, rb2.unsqueeze(-1)), dim=-1)
        Y2 = torch.cholesky_solve(R2.T, self.L_a2).T / self.b2_reg.unsqueeze(-1)
        # M0: (d_a, H+1)
        Ym0 = torch.cholesky_solve(rm0.unsqueeze(-1), self.L_m0).squeeze(-1)
        # w: active-set Cholesky per action dim
        Yw = torch.zeros_like(rw)
        for j in range(lay.action_dim):
            idx_j = self.free_w_idx[j]
            if idx_j.numel() > 0:
                sub = torch.cholesky_solve(rw[j, idx_j].unsqueeze(-1), self.L_w_free[j]).squeeze(-1)
                Yw[j, idx_j] = sub
        # Delta_orth: (K-1, d_a, H+1) -> batch solve over (d_a, H+1, K-1)
        if self.indexed and rdelta is not None and self.L_delta is not None:
            Ydelta = torch.cholesky_solve(rdelta.permute(1, 2, 0), self.L_delta).permute(2, 0, 1)
        else:
            Ydelta = None
        return lay.pack(Y1[:, :-1], Y1[:, -1], Y2[:, :-1], Y2[:, -1], Ym0, Yw, Ydelta)

    @torch.no_grad()
    def solve_pcg(self, b: torch.Tensor, *, max_iters: int = 35, tol: float = 1e-5) -> tuple[torch.Tensor, int, float]:
        b64 = b.double().clone()
        if bool(self.blocked_w.any()):
            b64[self.layout.w_sl].mul_(self.free_w_mask)
        bn = float(b64.norm())
        if bn < 1e-24:
            return torch.zeros_like(b64), 0, 0.0
        x_cg = torch.zeros_like(b64)
        r = b64.clone()
        z = self.precond(r)
        p = z.clone()
        rz = float(torch.dot(r, z))
        iters = 0
        for it in range(1, max_iters + 1):
            iters = it
            Ap = self.fvp(p, include_damp=True)
            pAp = float(torch.dot(p, Ap))
            if pAp <= 1e-30:
                break
            alpha = rz / pAp
            x_cg.add_(p, alpha=alpha)
            r.sub_(Ap, alpha=alpha)
            rel = float(r.norm()) / bn
            if rel <= tol:
                break
            z = self.precond(r)
            rz_new = float(torch.dot(r, z))
            p = z + (rz_new / max(rz, 1e-30)) * p
            rz = rz_new
        rel_res = float(r.norm()) / bn
        return x_cg, iters, rel_res


class BayesianReadoutActorTrainerV8:
    """Exact Joint Action-Space Block-PCG Actor Trainer with Double-Antithetic (+-z, +-eps) Gradients."""

    def __init__(self, agent: BayesianReadoutAgentV8, args: Args, device: torch.device):
        self.agent = agent
        self.args = args
        self.device = device
        self.layout = agent.layout
        self.inv_sqrt_km1 = 1.0 / math.sqrt(float(self.layout.k_orth))

    @torch.no_grad()
    def _eval_mv_heads(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        eps_pairs: torch.Tensor,
        *,
        terms: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        """Evaluate mean across 2*P antithetic draws for (m, v): returns (K, N)."""
        p_pairs, n, _ = eps_pairs.shape
        agent = self.agent
        if terms is None:
            terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
        sd = v.clamp_min(1e-6).sqrt()
        q_acc = torch.zeros(agent.critic.heads, n, dtype=torch.float32, device=self.device)
        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            for sign in (1.0, -1.0):
                a_unit = torch.tanh(m + (sign * sd) * e_base)
                q_acc.add_(agent.critic.forward_from_terms(agent.fixed_encoder, x, a_unit, terms))
        return q_acc / float(2 * p_pairs)

    @torch.no_grad()
    def _eval_mv_pair_means(
        self,
        x: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        eps_pairs: torch.Tensor,
        terms: tuple[torch.Tensor, ...],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns per-pair Q_bar (P_pairs, N) and full mean Q_heads (K, N) for exact paired-MC SE."""
        p_pairs, n, _ = eps_pairs.shape
        agent = self.agent
        sd = v.clamp_min(1e-6).sqrt()
        pair_qbar = torch.empty(p_pairs, n, dtype=torch.float32, device=self.device)
        q_heads_acc = torch.zeros(agent.critic.heads, n, dtype=torch.float32, device=self.device)
        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            q_p = agent.critic.forward_from_terms(agent.fixed_encoder, x, torch.tanh(m + sd * e_base), terms)
            q_m = agent.critic.forward_from_terms(agent.fixed_encoder, x, torch.tanh(m - sd * e_base), terms)
            q_pair = 0.5 * (q_p + q_m)
            pair_qbar[p_idx].copy_(q_pair.mean(dim=0))
            q_heads_acc.add_(q_pair)
        return pair_qbar, q_heads_acc / float(p_pairs)

    def _compute_double_antithetic_grad(
        self,
        x: torch.Tensor,
        phi: torch.Tensor,
        terms: tuple[torch.Tensor, ...],
        c_cal: float,
    ) -> torch.Tensor:
        """Exact pathwise gradient g_phi = nabla_phi J(phi) with double-antithetic (+-z, +-eps) variance reduction."""
        args = self.args
        agent = self.agent
        lay = self.layout
        n = x.shape[0]
        adim = lay.action_dim
        k_orth = lay.k_orth

        phi_var = phi.detach().clone().requires_grad_(True)
        m0, v_out, d_orth, _, _, _, _, _ = agent.forward_law(x, phi_var)
        sd = v_out.sqrt()
        sd_idx = sd.detach() if args.var_grad_source == "mean_only" else sd

        # 1. Mean head (z = 0) maximizing Q_bar
        w_mean = 0.5 if args.indexed else 1.0
        n_m_draws = float(2 * args.actor_mean_pairs)
        j_total = torch.zeros((), dtype=torch.float32, device=self.device)

        for _ in range(args.actor_mean_pairs):
            eps = torch.randn(n, adim, dtype=torch.float32, device=self.device)
            for sign in (1.0, -1.0):
                u3 = m0 + (sign * sd) * eps
                a_unit = torch.tanh(u3)
                q_bar = agent.critic.forward_from_terms(agent.fixed_encoder, x, a_unit, terms).mean(dim=0)
                if args.ent_coef_act != 0.0:
                    # Action-space Jacobian entropy term log(1 - tanh^2(u3)) + 0.5*log(v)
                    ent = (1.0 - a_unit.square()).clamp_min(1e-6).log().sum(dim=-1) + 0.5 * v_out.log().sum(dim=-1)
                    q_bar = q_bar + args.ent_coef_act * ent
                j_total = j_total + (w_mean / n_m_draws) * q_bar.mean()

        # 2. Double-antithetic (+z_i, -z_i) with SHARED +-eps draws maximizing Q_{+-z_i}^{cal}!
        if args.indexed and d_orth is not None:
            n_i_draws = float(2 * args.actor_indexed_pairs)
            for _ in range(args.actor_indexed_pairs):
                # Uniform on sphere ||z_orth|| = sqrt(K-1)
                z_raw = torch.randn(n, k_orth, dtype=torch.float32, device=self.device)
                z_orth = z_raw * (math.sqrt(float(k_orth)) / z_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                # Map to head weights via Helmert Q: z_heads = z_orth @ Q^T -> sum_k z_heads = 0!
                z_heads = z_orth @ lay.helmert_Q.T  # (N, K)
                w_pos = (1.0 / float(lay.heads)) + (c_cal * self.inv_sqrt_km1) * z_heads  # (N, K)
                w_neg = (1.0 / float(lay.heads)) - (c_cal * self.inv_sqrt_km1) * z_heads  # (N, K)

                # Linear readout offset delta_m = (1/sqrt(K-1)) * sum_r z_orth_r * d_orth_r  (N, d_a)
                delta_m = self.inv_sqrt_km1 * torch.einsum("nr,nra->na", z_orth, d_orth)
                m_pos = m0 + delta_m
                m_neg = m0 - delta_m

                eps = torch.randn(n, adim, dtype=torch.float32, device=self.device)
                for sign in (1.0, -1.0):
                    noise = (sign * sd_idx) * eps
                    a_pos = torch.tanh(m_pos + noise)
                    q_pos = agent.critic.forward_from_terms(agent.fixed_encoder, x, a_pos, terms)  # (K, N)
                    j_pos = (w_pos.T * q_pos).sum(dim=0).mean()

                    a_neg = torch.tanh(m_neg + noise)
                    q_neg = agent.critic.forward_from_terms(agent.fixed_encoder, x, a_neg, terms)  # (K, N)
                    j_neg = (w_neg.T * q_neg).sum(dim=0).mean()

                    j_total = j_total + (0.25 / n_i_draws) * (j_pos + j_neg)

        g_phi = torch.autograd.grad(j_total, phi_var)[0].detach()
        return g_phi

    def update(
        self,
        buffer: SimpleRecencyLAPBufferV8,
        critic_trainer: PureSALECriticTrainerV8,
        hindsight: ExactQSDHindsightTrustV8,
        *,
        run_hindsight: bool,
        record_hindsight: bool,
    ) -> dict[str, torch.Tensor]:
        args = self.args
        agent = self.agent
        lay = self.layout
        obs_mean, obs_std = critic_trainer.obs_mean, critic_trainer.obs_std

        if run_hindsight:
            hindsight.update(self._eval_mv_heads, obs_mean, obs_std)
        beta_pess, pess_gate = hindsight.pessimism()
        critic_trainer.set_pessimism(beta_pess, pess_gate)
        kl_budget = hindsight.radius
        c_cal = hindsight.c_cal

        # Exact on-policy current rollout states (N0 = 8,192, matching qsd_fast_ens_v7!)
        raw_obs = buffer.current_rollout_raw_obs()
        x = ((raw_obs - obs_mean) / obs_std).clamp(-10.0, 10.0)
        phi_old = agent.phi.clone()

        frozen_params = list(agent.critic.parameters()) + list(agent.fixed_encoder.parameters())
        prev_req = [p.requires_grad for p in frozen_params]
        for p in frozen_params:
            p.requires_grad_(False)

        try:
            terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
            g_phi = self._compute_double_antithetic_grad(x, phi_old, terms, c_cal)

            # Active-set box mask on linear variance w = sigma^2 (2 passes to ensure KKT feasibility)
            w_old = phi_old[lay.w_sl]
            g_w = g_phi[lay.w_sl]
            at_low = w_old <= (agent.w_min_flat + 1e-9)
            at_high = w_old >= (agent.w_max_flat - 1e-9)
            blocked_w = (at_low & (g_w < 0.0)) | (at_high & (g_w > 0.0))

            op = JointBayesianFisherOperatorV8(
                agent,
                x,
                phi_old,
                blocked_w=blocked_w,
                rel_damp=args.fisher_rel_damp,
                rel_damp_w=args.fisher_rel_damp_w,
            )
            d_phi64, pcg_iters, pcg_res = op.solve_pcg(g_phi, max_iters=args.pcg_iters, tol=args.pcg_tol)

            # One active-set check: if any free w at boundary wants to step outward, lock it and re-solve
            d_w_raw = d_phi64[lay.w_sl]
            newly_blocked = (~blocked_w) & ((at_low & (d_w_raw < 0.0)) | (at_high & (d_w_raw > 0.0)))
            if bool(newly_blocked.any()):
                blocked_w = blocked_w | newly_blocked
                op = JointBayesianFisherOperatorV8(
                    agent,
                    x,
                    phi_old,
                    blocked_w=blocked_w,
                    rel_damp=args.fisher_rel_damp,
                    rel_damp_w=args.fisher_rel_damp_w,
                )
                d_phi64, pcg_iters, pcg_res = op.solve_pcg(g_phi, max_iters=args.pcg_iters, tol=args.pcg_tol)

            with torch.no_grad():
                Fd64 = op.fvp(d_phi64, include_damp=False)
                kl_quad = max(0.0, 0.5 * float(torch.dot(d_phi64, Fd64)))
                eta_quad = math.sqrt(kl_budget / kl_quad) if kl_quad > 1e-18 else 0.0
                d_phi = d_phi64.float()

                m_old, v_old, d_old = op.m_out, op.v_out, op.d_orth

                def eval_cand_law_kl(eta_val: float):
                    phi_c = phi_old + eta_val * d_phi
                    phi_c[lay.w_sl].clamp_(agent.w_min_flat, agent.w_max_flat)
                    m_c, v_c, d_c, _, _, _, _, _ = agent.forward_law(x, phi_c)
                    kl_j, kl_m, kl_d = exact_joint_sphere_kl_fp64(m_old, v_old, d_old, m_c, v_c, d_c, lay.k_orth)
                    return phi_c, m_c, v_c, d_c, float(kl_j), float(kl_m), float(kl_d)

                # Exact FP64 joint KL bisection to hit kl_budget cleanly
                eta_max = eta_quad
                if eta_max > 0.0:
                    _, _, _, _, kl_at_max, _, _ = eval_cand_law_kl(eta_max)
                    for _ in range(12):
                        if kl_at_max <= kl_budget * 1.005 or eta_max < 1e-10:
                            break
                        eta_max *= 0.5
                        _, _, _, _, kl_at_max, _, _ = eval_cand_law_kl(eta_max)
                    if kl_at_max > 1e-12 and kl_at_max < 0.90 * kl_budget:
                        lo = eta_max
                        hi = min(eta_max * 2.0, eta_max * math.sqrt(kl_budget / kl_at_max) * 1.15)
                        _, _, _, _, kl_hi, _, _ = eval_cand_law_kl(hi)
                        if kl_hi <= kl_budget:
                            eta_max = hi
                        else:
                            for _ in range(8):
                                mid = 0.5 * (lo + hi)
                                _, _, _, _, kl_m_val, _, _ = eval_cand_law_kl(mid)
                                if kl_m_val <= kl_budget:
                                    lo = mid
                                else:
                                    hi = mid
                            eta_max = lo

                # Exact qsd_fast_ens_v7 Paired-MC SE CRN Validation Gate (z=0 mean head, first-pass accept!)
                eps_val = torch.randn(args.actor_val_pairs, x.shape[0], lay.action_dim, dtype=torch.float32, device=self.device)
                base_pairs, base_heads = self._eval_mv_pair_means(x, m_old, v_old, eps_val, terms)

                accepted_alpha = 0.0
                accepted_gain = 0.0
                accepted_sem = 0.0
                best_phi = phi_old
                best_m, best_v, best_d = m_old, v_old, d_old
                best_kl_j, best_kl_m, best_kl_d = 0.0, 0.0, 0.0
                best_diff_heads = None

                if eta_max > 0.0:
                    for alpha in (1.0, 0.5, 0.25, 0.125):
                        phi_c, m_c, v_c, d_c, kl_j, kl_m, kl_d = eval_cand_law_kl(alpha * eta_max)
                        cand_pairs, cand_heads = self._eval_mv_pair_means(x, m_c, v_c, eps_val, terms)
                        pair_diff = cand_pairs - base_pairs  # (P_pairs, N)
                        gain_val = float(pair_diff.mean())
                        # True paired-MC action standard error across the P_pairs antithetic pairs!
                        pair_means_over_states = pair_diff.mean(dim=1)  # (P_pairs,)
                        sem_val = float(pair_means_over_states.std(unbiased=True)) / math.sqrt(float(args.actor_val_pairs))
                        if gain_val >= -args.actor_gain_se_mult * sem_val:
                            accepted_alpha = alpha
                            accepted_gain = gain_val
                            accepted_sem = sem_val
                            best_phi = phi_c
                            best_m, best_v, best_d = m_c, v_c, d_c
                            best_kl_j, best_kl_m, best_kl_d = kl_j, kl_m, kl_d
                            best_diff_heads = cand_heads - base_heads
                            break

                agent.phi.copy_(best_phi)

                if record_hindsight and accepted_alpha > 0.0 and best_diff_heads is not None and accepted_gain > 0.0:
                    phi_half = 0.5 * (phi_old + best_phi)
                    phi_half[lay.w_sl].clamp_(agent.w_min_flat, agent.w_max_flat)
                    m_h, v_h, d_h, _, _, _, _, _ = agent.forward_law(x, phi_half)
                    _, kl_m_half, _ = exact_joint_sphere_kl_fp64(m_old, v_old, d_old, m_h, v_h, d_h, lay.k_orth)
                    hindsight.record(
                        raw_obs,
                        (m_old, v_old),
                        (m_h, v_h),
                        (best_m, best_v),
                        float(kl_m_half),
                        best_kl_m,
                        best_kl_j,
                        accepted_gain,
                        eps_val,
                        best_diff_heads,
                    )

                # Rich geometric diagnostics (every metric recommended by red-team!)
                sd_new = best_v.sqrt()
                a_p = torch.tanh(best_m + sd_new * eps_val[0])
                a_m = torch.tanh(best_m - sd_new * eps_val[0])
                action_std_induced = (0.5 * (a_p - a_m).square().mean()).sqrt()
                a_old_0 = torch.tanh(m_old + v_old.sqrt() * eps_val[0])
                da_rms = (a_p - a_old_0).square().mean().sqrt()

                beh_kl = exact_behavior_kl_from_mean_fp64(best_v, best_d, lay.k_orth)
                w1_n, _, w2_n, _, m0_n, w_n, _ = lay.split(best_phi)
                v_cv = (best_v.std(dim=0) / best_v.mean(dim=0).clamp_min(1e-8)).mean()
                v_bias_share = (w_n[:, -1].unsqueeze(0) / best_v.clamp_min(1e-8)).mean()
                m_abs = best_m.abs()
                m_p95 = torch.quantile(m_abs.reshape(-1), 0.95)
                sat99_frac = (torch.tanh(best_m).abs() > 0.99).float().mean()
        finally:
            for p, r in zip(frozen_params, prev_req):
                p.requires_grad_(r)

        return {
            "actor/kl_joint": torch.tensor(best_kl_j, dtype=torch.float32, device=self.device),
            "actor/kl_mean": torch.tensor(best_kl_m, dtype=torch.float32, device=self.device),
            "actor/kl_delta": torch.tensor(best_kl_d, dtype=torch.float32, device=self.device),
            "actor/kl_radius": torch.tensor(kl_budget, dtype=torch.float32, device=self.device),
            "actor/kl_eps": torch.tensor(hindsight.epsilon, dtype=torch.float32, device=self.device),
            "actor/alpha": torch.tensor(accepted_alpha, dtype=torch.float32, device=self.device),
            "actor/val_gain_qbar": torch.tensor(accepted_gain, dtype=torch.float32, device=self.device),
            "actor/val_sem": torch.tensor(accepted_sem, dtype=torch.float32, device=self.device),
            "actor/da_rms": da_rms,
            "actor/pcg_iters": torch.tensor(float(pcg_iters), dtype=torch.float32, device=self.device),
            "actor/pcg_res": torch.tensor(pcg_res, dtype=torch.float32, device=self.device),
            "actor/action_std_induced": action_std_induced,
            "policy/behavior_kl_from_mean": beh_kl.float(),
            "policy/v_sqrt_mean": sd_new.mean(),
            "policy/v_sqrt_min": sd_new.min(),
            "policy/v_sqrt_max": sd_new.max(),
            "policy/v_cv": v_cv,
            "policy/v_bias_share": v_bias_share,
            "policy/w_w3_zero_frac": (w_n[:, :-1] <= args.w_w3_min + 1e-8).float().mean(),
            "policy/m_p95": m_p95,
            "policy/m_max": m_abs.max(),
            "policy/sat99_frac": sat99_frac,
            "policy/w1_norm": w1_n.norm(),
            "policy/w2_norm": w2_n.norm(),
            "policy/m0_norm": m0_n.norm(),
            "hindsight/a_last": torch.tensor(hindsight.last_a, dtype=torch.float32, device=self.device),
            "hindsight/z1_last": torch.tensor(hindsight.last_z1, dtype=torch.float32, device=self.device),
            "hindsight/g_real": torch.tensor(hindsight.last_g_real, dtype=torch.float32, device=self.device),
            "hindsight/g_hat": torch.tensor(hindsight.last_g_hat, dtype=torch.float32, device=self.device),
            "hindsight/pess_beta": torch.tensor(beta_pess, dtype=torch.float32, device=self.device),
            "hindsight/c_cal": torch.tensor(c_cal, dtype=torch.float32, device=self.device),
            "hindsight/share_ema": torch.tensor(
                1.0 if hindsight.share_ema is None else hindsight.share_ema, dtype=torch.float32, device=self.device
            ),
        }


def save_checkpoint(
    path: Path,
    args: Args,
    global_step: int,
    iteration: int,
    agent: BayesianReadoutAgentV8,
    obs_norm: TrackingPooledObsNorm,
    reason: str,
):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "version": 8,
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
        raise ValueError("qsd_perceptron_critic_v8 requires CUDA")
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
    if args.actor_val_pairs < 2:
        raise ValueError("actor_val_pairs must be >= 2 for paired-MC SE")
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
            raise ValueError("qsd_perceptron_critic_v8 expects flat observations")

        agent = BayesianReadoutAgentV8(envs, args, device)
        rollout_engine = BayesianReadoutRolloutEngineV8(agent, args, device)
        buffer = SimpleRecencyLAPBufferV8(
            args.history_span,
            args.num_steps,
            args.num_envs,
            args.history_decay,
            agent.state_dim,
            agent.action_dim,
            device,
        )
        critic_trainer = PureSALECriticTrainerV8(agent, buffer, args, device)
        actor_trainer = BayesianReadoutActorTrainerV8(agent, args, device)
        hindsight = ExactQSDHindsightTrustV8(args)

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
            f"initialized QSD BayesianReadout v8: P={agent.layout.param_dim}, indexed={args.indexed}, "
            f"h2_act={args.h2_act}, trace_lambda={args.trace_lambda}, critic_upd={args.critic_updates_per_rollout}, "
            f"var_grad={args.var_grad_source}",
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
                b_act = rollout_engine.rollout_a_unit.reshape(args.batch_size, -1)
                prefit_chunks = []
                for s0 in range(0, args.batch_size, 1024):
                    q_out = agent.q_values(b_x[s0 : s0 + 1024], b_act[s0 : s0 + 1024], target=False)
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
                    rollout_engine.rollout_a_unit,
                    batch.rewards,
                    batch.terminations,
                    batch.truncations,
                )

            if stopping["signal"] is not None:
                break

            critic_metrics_acc = torch.zeros_like(critic_trainer.block_metrics)
            actor_metrics = {}
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    cm_rnd, _ = critic_trainer.train_round(round_updates)
                    critic_metrics_acc.add_(cm_rnd / float(args.num_rounds))
                with timer.span("update"):
                    if iteration >= args.actor_warmup_rollouts:
                        actor_metrics = actor_trainer.update(
                            buffer,
                            critic_trainer,
                            hindsight,
                            run_hindsight=(rnd == 0),
                            record_hindsight=(rnd == args.num_rounds - 1),
                        )

            with timer.span("diagnostics"), torch.no_grad():
                diag = {
                    **{f"critic/{name}": val for name, val in zip(critic_trainer.metric_names, critic_metrics_acc)},
                    "critic/prefit_ev": prefit_ev,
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
                    f"kl={scalars.get('actor/kl_joint', 0.0):.4f}(m={scalars.get('actor/kl_mean', 0.0):.3f},d={scalars.get('actor/kl_delta', 0.0):.3f})/{scalars.get('actor/kl_radius', 0.0):.3f} "
                    f"beh_kl={scalars.get('policy/behavior_kl_from_mean', 0.0):.2f} "
                    f"pcg={scalars.get('actor/pcg_iters', 0.0):.0f}({scalars.get('actor/pcg_res', 0.0):.1e}) "
                    f"v_sd={scalars.get('policy/v_sqrt_mean', 0.0):.3f}(cv={scalars.get('policy/v_cv', 0.0):.2f}) "
                    f"astd={scalars.get('actor/action_std_induced', 0.0):.3f} da={scalars.get('actor/da_rms', 0.0):.4f} "
                    f"m95={scalars.get('policy/m_p95', 0.0):.2f} td={scalars['critic/absolute_td']:.2f} "
                    f"ev={scalars['critic/prefit_ev']:.2f} beta={scalars.get('hindsight/pess_beta', 0.0):.2f} "
                    f"ccal={scalars.get('hindsight/c_cal', 1.0):.2f}",
                    flush=True,
                )

            if args.save_model and args.checkpoint_interval > 0 and global_step >= next_checkpoint:
                save_checkpoint(
                    run_dir / f"checkpoint_{global_step}.pt", args, global_step, iteration, agent, obs_norm, "periodic"
                )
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
