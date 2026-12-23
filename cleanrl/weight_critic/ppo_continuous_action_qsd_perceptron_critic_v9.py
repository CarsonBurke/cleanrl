# QSD Bayesian Per-Weight Readout v9:
# Pure Weight-Sampled Factored Precision-Allocation Readout + Std-Scaled Helmert Posterior Bank +
# Full-B K-FAC / Exact 66x66 Block-Cholesky PCG with Isotropic Damping + Exact qsd_fast_ens_v6 Parity.
#
# Key breakthroughs fixing every diagnosed v8 failure mode:
# 1. Isotropic Fisher Damping (actor_fisher_damping = 1e-3) + Zero Mean Readout Init (M_0 = 0):
#    - Eliminates v8's fatal block-relative damping bug (which set damp_w2=1e-6 on iter 1 -> 264x
#      ||dW2|| jump -> ||W2||=60, then damp_w1=28.0 freezing ||W1||=6.9 forever).
# 2. Pure Weight-Sampled Factored Precision-Allocation with Structural Bias Floor (rho_min = 0.15):
#    - Every readout weight (W_3, b_3) is sampled independently from N(M(z), diag(sigma^2)):
#        p_j = 1 + softplus(theta_{p, j})                           (per-joint inverse-std scale)
#        alpha_{j, :} = softmax(theta_{r, j, :})                    (per-weight variance allocation)
#        sigma_{W3, j, k}^2 = (s_0^2 / p_j^2) * (1 - rho_min) * alpha_{j, k} / e_k
#        sigma_{b3, j}^2    = (s_0^2 / p_j^2) * (rho_min + (1 - rho_min) * alpha_{j, H})
#    - Induced pre-tanh variance v_j(x) = (s_0^2 / p_j^2) * S_j(x), strictly bounded away from 0
#      (S_j >= rho_min), C^inf everywhere (zero box clamps / active-set kinks), scale-free F_{theta_r},
#      and self-braking F_{theta_p} ~ 2/p_j^2 matching Beta mode_softplus around std ~ 0.04-0.06.
#    - Optional --squash erf (unit slope at 0, exact Gaussian KL/Fisher) cuts boundary KL 2.8x-3.4x.
# 3. Std-Scaled Odd-in-z Helmert Posterior Weight Bank (ZERO 1/v beh_kl Ratchet):
#    - M(z_orth) = M_0 + (s_0 / p) * (1/sqrt(K-1)) * sum_r z_{orth, r} Delta_{orth, r}.
#    - (s_0 / p)^2 cancels identically in beh_kl and F_Delta -> zero 1/v hysteresis lock-in and
#      exact coupling to theta_p in F_joint & FP64 KL_joint.
# 4. Full 64x64 B2/B1 K-FAC + Exact 66x66 (theta_p, theta_r) Batched Cholesky + Compiled Zero-Sync FVP:
#    - 3.5x-6.7x tighter PCG residual at late v_sd=0.05 and ~3x-5x faster updates via compiled FVP.
# 5. Exact qsd_fast_ens_v6 Critic & Trust Parity:
#    - No actor update on iter 1 (critic_trainer.updates > 0 gate), lap_huber summed across K=8 heads,
#      td_ms=0 init & 0.99 decay, HindsightTrust.update() at rnd == num_rounds - 1 (no z1/z2 clamp),
#      12,288-dof paired-MC SE on strided 4096 states, and pure SALE (act_pred_coef=0.0).
#
# Hypothesis: restoring healthy W1/W2 feature learning (isotropic damp=1e-3), self-braking factored
# per-weight variance (rho_min=0.15), ratchet-free std-scaled Delta_orth, and exact qsd_fast_ens_v6
# critic/trust parity lifts pure weight-sampled 64x64 HalfCheetah-v4 from 10.5k into the 14.5k-17k
# Q-SALE / QSD SOTA regime.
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
from scipy.special import erf as scipy_erf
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
    make_training_env,
    raw_transition_observations,
    solve_backward,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v6 import (
    PackedEnsembleCriticV6,
    exact_fp32_matmul,
    probe_trust_step,
)
from cleanrl.weight_critic.ppo_continuous_action_qsd_perceptron_critic_v8 import (
    SimpleRecencyLAPBufferV8,
    exact_behavior_kl_from_mean_fp64,
    exact_joint_sphere_kl_fp64,
    helmert_basis,
)

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
ERF_SCALE = math.sqrt(math.pi) * 0.5  # exact unit slope d(erf(ERF_SCALE * u))/du = 1 at u = 0


def squash_torch(u: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "tanh":
        return torch.tanh(u)
    if kind == "erf":
        return torch.erf(ERF_SCALE * u)
    raise ValueError(f"unknown squash={kind}")


def squash_np(u: np.ndarray, kind: str) -> np.ndarray:
    if kind == "tanh":
        return np.tanh(u)
    if kind == "erf":
        return scipy_erf(ERF_SCALE * u).astype(np.float32)
    raise ValueError(f"unknown squash={kind}")


def lap_huber_sum_heads(td_loss: torch.Tensor, min_priority: float = 1.0) -> torch.Tensor:
    """Exact qsd_fast_ens_v6 / TD7 LAP Huber: sums over K heads (head grad independent of K), mean over batch."""
    h = torch.where(td_loss < min_priority, 0.5 * td_loss.square(), min_priority * td_loss)
    return h.sum(dim=0).mean()


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = False
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    num_envs: int = 16
    num_steps: int = 1024
    gamma: float = 0.99

    # Pure Weight-Sampled Bayesian Factored Precision-Allocation Readout Actor (64x64 MLP, ZERO action noise)
    actor_hidden_dim: int = 64
    squash: Literal["tanh", "erf"] = "tanh"
    """action bijection: tanh or unit-slope erf (same exact Gaussian KL/Fisher, 2.8x-3.4x lower boundary KL)"""
    init_s0: float = 0.85
    """scale s_0 in sigma0 = s_0 / (1 + softplus(theta_p)); at theta_p=0, p=1.693 -> v_sd ~ 0.50"""
    rho_min: float = 0.15
    """structural bias-variance floor inside S_j(x) = rho_min + (1-rho_min)*sum alpha_k (h_k^2/e_k)"""
    init_bias_alpha_frac: float = 0.20
    """initial softmax share on bias weight inside the (1 - rho_min) allocation"""
    e_feat: float = 0.30
    """fixed normalization E_0[h_2^2] for orthogonal tanh init"""
    freeze_theta_r: bool = False
    """diagnostic ablation: freeze per-weight variance allocation theta_r at init"""
    indexed: bool = True
    """std-scaled odd-in-z Helmert (K-1) linear readout weight bank Delta_orth"""
    var_grad_source: Literal["joint", "mean_only"] = "joint"
    """joint: scalar objective into all params; mean_only: variance params see z=0 Q_bar only"""

    # QSD K=8 Ensemble Critic + Pure SALE (exact qsd_fast_ens_v6 parity)
    ensemble_heads: int = 8
    prior_coef: float = 0.1
    prior_width: int = 64
    hidden_dim: int = 256
    zs_dim: int = 256
    encoder_lr: float = 3e-4
    critic_lr: float = 3e-4
    critic_batch_size: int = 256
    num_rounds: int = 2
    critic_updates_per_rollout: int = 1024
    critic_graph_block_size: int = 8
    target_update_samples: int = 65536
    trace_lambda: float = 0.0
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4
    td_rms_decay: float = 0.99
    history_span: int = 4
    history_decay: float = 0.5
    next_policy_samples: int = 2

    # Exact Joint Action-Space Full-B K-FAC / 66x66 Block-Cholesky PCG & Exact QSD HindsightTrust
    actor_mean_pairs: int = 2
    """antithetic eps pairs for z=0 mean objective on N0 fresh rollout states"""
    actor_indexed_pairs: int = 1
    """shared antithetic eps pairs across +z_i and -z_i"""
    actor_val_states: int = 4096
    """strided rollout states for paired-MC SE CRN validation & HindsightTrust (matching q_sale_v22)"""
    actor_val_pairs: int = 4
    """antithetic eps pairs for validation (12,288 dof on 4096 states)"""
    max_grad_norm: float = 0.5
    pcg_iters: int = 80
    pcg_check_interval: int = 8
    pcg_tol: float = 1e-5
    actor_fisher_damping: float = 1e-3
    """exact isotropic damping across all parameter blocks (matching q_sale_v22 / qsd_fast_ens_v6)"""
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
    ent_coef_act: float = 0.0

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


class BayesianReadoutLayoutV9:
    """Flat parameter layout for phi = (w1, b1, w2, b2, m0, theta_p, theta_r, [delta])."""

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
            ("theta_p", (action_dim,)),
            ("theta_r", (action_dim, hidden_dim + 1)),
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
        (
            self.w1_sl,
            self.b1_sl,
            self.w2_sl,
            self.b2_sl,
            self.m0_sl,
            self.tp_sl,
            self.tr_sl,
        ) = self.slices[:7]
        self.delta_sl = self.slices[7] if self.indexed else slice(off, off)
        self.helmert_Q = helmert_basis(heads, device)

    def split(self, phi: torch.Tensor):
        h, s, a = self.hidden_dim, self.state_dim, self.action_dim
        w1 = phi[self.w1_sl].view(h, s)
        b1 = phi[self.b1_sl]
        w2 = phi[self.w2_sl].view(h, h)
        b2 = phi[self.b2_sl]
        m0 = phi[self.m0_sl].view(a, h + 1)
        tp = phi[self.tp_sl]
        tr = phi[self.tr_sl].view(a, h + 1)
        delta = phi[self.delta_sl].view(self.k_orth, a, h + 1) if self.indexed else None
        return w1, b1, w2, b2, m0, tp, tr, delta

    def pack(self, w1, b1, w2, b2, m0, tp, tr, delta=None) -> torch.Tensor:
        parts = [
            w1.reshape(-1),
            b1.reshape(-1),
            w2.reshape(-1),
            b2.reshape(-1),
            m0.reshape(-1),
            tp.reshape(-1),
            tr.reshape(-1),
        ]
        if self.indexed:
            parts.append(delta.reshape(-1))
        return torch.cat(parts, dim=0)

    def init_phi(self, args: Args, device: torch.device) -> torch.Tensor:
        h, s, a = self.hidden_dim, self.state_dim, self.action_dim
        w1 = torch.empty(h, s, dtype=torch.float32, device=device)
        nn.init.orthogonal_(w1, gain=math.sqrt(2.0))
        b1 = torch.zeros(h, dtype=torch.float32, device=device)
        w2 = torch.empty(h, h, dtype=torch.float32, device=device)
        nn.init.orthogonal_(w2, gain=math.sqrt(2.0))
        b2 = torch.zeros(h, dtype=torch.float32, device=device)

        # Exact zero readout mean init (matching q_sale_v22 / qsd_fast_ens_v6 -> zero iter-1 trunk shock)
        m0 = torch.zeros(a, h + 1, dtype=torch.float32, device=device)
        tp = torch.zeros(a, dtype=torch.float32, device=device)
        tr = torch.zeros(a, h + 1, dtype=torch.float32, device=device)
        # Set bias logit so softmax puts init_bias_alpha_frac on bias and (1 - frac) uniformly across H features
        bf = min(max(float(args.init_bias_alpha_frac), 1e-4), 1.0 - 1e-4)
        tr[:, -1].fill_(math.log((bf * float(h)) / (1.0 - bf)))
        delta = torch.zeros(self.k_orth, a, h + 1, dtype=torch.float32, device=device) if self.indexed else None
        return self.pack(w1, b1, w2, b2, m0, tp, tr, delta)


class BayesianReadoutAgentV9(nn.Module):
    """64x64 Pure Weight-Sampled Factored Precision-Allocation Readout Actor + K=8 QSD SALE Critic."""

    def __init__(self, envs, args: Args, device: torch.device):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("BayesianReadoutAgentV9 requires a Box action space")
        low = np.asarray(space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(space.high, dtype=np.float32).reshape(-1)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("action bounds must be finite and strictly ordered")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.state_dim = int(np.prod(envs.single_observation_space.shape))
        self.ensemble_heads = int(args.ensemble_heads)
        self.indexed = bool(args.indexed)
        self.squash = args.squash
        self.init_s0 = float(args.init_s0)
        self.rho_min = float(args.rho_min)
        self.e_feat = float(args.e_feat)
        self.layout = BayesianReadoutLayoutV9(
            self.state_dim, args.actor_hidden_dim, self.action_dim, self.ensemble_heads, self.indexed, device
        )

        self.register_buffer("action_low", torch.as_tensor(low.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_high", torch.as_tensor(high.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_mid", 0.5 * (self.action_low + self.action_high))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))
        e_vec = torch.full((args.actor_hidden_dim + 1,), self.e_feat, dtype=torch.float32, device=device)
        e_vec[-1] = 1.0
        self.register_buffer("e_vec", e_vec)
        self.register_buffer("inv_e_vec", 1.0 / e_vec)
        self.register_buffer("phi", self.layout.init_phi(args, device))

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
        # Match qsd_fast_ens_v6 exact td_ms = 0.0 initialization
        self.critic.td_ms.zero_()
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)

    def variance_weights(self, tp: torch.Tensor, tr: torch.Tensor):
        """Returns (p, sig_p, sigma0, alpha, w_eff) for exact per-weight variances sigma^2 = w_eff."""
        p = 1.0 + F.softplus(tp)  # (A,)
        sig_p = torch.sigmoid(tp)  # (A,)
        sigma0 = self.init_s0 / p  # (A,)
        alpha = torch.softmax(tr, dim=-1)  # (A, H+1)
        sigma0_sq = sigma0.square().unsqueeze(-1)  # (A, 1)
        one_m_rho = 1.0 - self.rho_min
        w_eff = sigma0_sq * (one_m_rho * alpha * self.inv_e_vec.unsqueeze(0))
        # Add structural bias variance floor rho_min * sigma0^2 onto bias weight k = H (e_H = 1.0)
        bias_add = torch.zeros_like(w_eff)
        bias_add[:, -1] = sigma0.square() * self.rho_min
        w_eff = w_eff + bias_add
        return p, sig_p, sigma0, alpha, w_eff

    def forward_law(self, x: torch.Tensor, phi: torch.Tensor | None = None):
        """Returns (m_out, v_out, d_orth, u_orth, S_val, h1, dh1, h2, dh2, h_aug, q_feat, p, sig_p, sigma0, alpha)."""
        p_flat = self.phi if phi is None else phi
        w1, b1, w2, b2, m0, tp, tr, delta = self.layout.split(p_flat)
        u1 = F.linear(x, w1, b1)
        h1 = torch.tanh(u1)
        dh1 = 1.0 - h1.square()
        u2 = F.linear(h1, w2, b2)
        h2 = torch.tanh(u2)
        dh2 = 1.0 - h2.square()
        ones = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)
        h_aug = torch.cat((h2, ones), dim=-1)
        q_feat = h_aug.square() * self.inv_e_vec.unsqueeze(0)  # (N, H+1)

        p, sig_p, sigma0, alpha, _ = self.variance_weights(tp, tr)
        q_bar = F.linear(q_feat, alpha)  # (N, A)
        S_val = self.rho_min + (1.0 - self.rho_min) * q_bar  # (N, A), strictly >= rho_min
        v_out = (sigma0.square().unsqueeze(0) * S_val).clamp_min(1e-12)
        m_out = F.linear(h_aug, m0)

        if self.indexed and delta is not None:
            u_orth = torch.einsum("nh,rah->nra", h_aug, delta)  # (N, K-1, A)
            d_orth = u_orth * sigma0.view(1, 1, -1)  # std-scaled -> zero 1/v beh_kl ratchet!
        else:
            u_orth = None
            d_orth = None
        return m_out, v_out, d_orth, u_orth, S_val, h1, dh1, h2, dh2, h_aug, q_feat, p, sig_p, sigma0, alpha

    def q_values(self, x: torch.Tensor, a_unit: torch.Tensor, *, target: bool = False) -> torch.Tensor:
        enc = self.fixed_encoder_target if target else self.fixed_encoder
        crit = self.critic_target if target else self.critic
        zs = enc.zs(x)
        zsa = enc.zsa(zs, a_unit)
        return crit(x, a_unit, zsa, zs)


class BayesianReadoutRolloutEngineV9:
    """Zero-GPU-sync CPU rollout engine with episode-persistent std-scaled readout weights M(z_orth)."""

    def __init__(self, agent: BayesianReadoutAgentV9, args: Args, device: torch.device):
        self.agent = agent
        self.layout = agent.layout
        self.args = args
        self.device = device
        self.num_envs = args.num_envs
        self.num_steps = args.num_steps
        self.k_orth = self.layout.k_orth
        self.inv_sqrt_km1 = 1.0 / math.sqrt(float(self.k_orth))
        self.indexed = agent.indexed
        self.squash = args.squash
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
        self.w_eff_np = np.empty((a, h + 1), dtype=np.float32)
        self.delta_scaled_np = np.zeros((self.k_orth, a, h + 1), dtype=np.float32)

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
            self.m_env_np[...] = self.m0_np[None] + self.inv_sqrt_km1 * np.einsum(
                "er,rah->eah", self.z_orth_env, self.delta_scaled_np
            )
        else:
            self.m_env_np[env_idx] = self.m0_np[None] + self.inv_sqrt_km1 * np.einsum(
                "er,rah->eah", self.z_orth_env[env_idx], self.delta_scaled_np
            )

    @torch.no_grad()
    def set_obs_frame(self, mean: np.ndarray, std: np.ndarray):
        self.obs_mean_np[...] = mean
        self.obs_std_np[...] = std

    @torch.no_grad()
    def refresh_policy_host(self):
        w1, b1, w2, b2, m0, tp, tr, delta = self.layout.split(self.agent.phi)
        _, _, sigma0, _, w_eff = self.agent.variance_weights(tp, tr)
        self.w1_np[...] = w1.detach().cpu().numpy()
        self.b1_np[...] = b1.detach().cpu().numpy()
        self.w2_np[...] = w2.detach().cpu().numpy()
        self.b2_np[...] = b2.detach().cpu().numpy()
        self.m0_np[...] = m0.detach().cpu().numpy()
        self.w_eff_np[...] = w_eff.detach().cpu().numpy()
        if self.indexed and delta is not None:
            self.delta_scaled_np[...] = (delta * sigma0.view(1, -1, 1)).detach().cpu().numpy()
        self._rebuild_env_readouts()

    @torch.no_grad()
    def begin_rollout(self):
        self.refresh_policy_host()

    def _forward_numpy(self, x: np.ndarray) -> np.ndarray:
        h1 = np.tanh(x @ self.w1_np.T + self.b1_np)
        h2 = np.tanh(h1 @ self.w2_np.T + self.b2_np)
        self._h_aug_buf[:, :-1] = h2
        if self.indexed:
            m = np.einsum("eah,eh->ea", self.m_env_np, self._h_aug_buf)
        else:
            m = self._h_aug_buf @ self.m0_np.T
        v = np.maximum((self._h_aug_buf * self._h_aug_buf) @ self.w_eff_np.T, 1e-12)
        eps = self.rng.standard_normal(m.shape, dtype=np.float32)
        return squash_np(m + np.sqrt(v) * eps, self.squash)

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


class PureSALECriticTrainerV9:
    """Captured K=8 QSD + Pure SALE critic with exact qsd_fast_ens_v6 LAP Huber sum & td_ms decay."""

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

    def __init__(self, agent: BayesianReadoutAgentV9, buffer: SimpleRecencyLAPBufferV8, args: Args, device: torch.device):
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

            t_terms = agent.critic_target.precompute_state_terms(agent.fixed_encoder_target, x_next)
            m_next, v_next_law, *_ = agent.forward_law(x_next)
            sd_next = v_next_law.sqrt()
            n_pairs = max(1, args.next_policy_samples // 2)
            v_sum = torch.zeros(n, dtype=torch.float32, device=self.device)
            for _ in range(n_pairs):
                eps = torch.randn(n, agent.action_dim, dtype=torch.float32, device=self.device)
                for sign in (1.0, -1.0):
                    a_next = squash_torch(m_next + (sign * sd_next) * eps, args.squash)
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
        loss = lap_huber_sum_heads(td, self.args.min_priority)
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
            decay = self.args.td_rms_decay
            self.agent.critic.td_ms.mul_(decay).add_(td.square().mean(), alpha=1.0 - decay)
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


class ExactQSDHindsightTrustV9:
    """Exact qsd_fast_ens_v6 Kalman/EM HindsightTrust (unclamped z1/z2, updates after final critic round)."""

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
        self.dropped_probes = 0
        self.share_ema = None
        self.ccal_num = 0.0
        self.ccal_den = 0.0
        self.ccal_raw = 1.0
        self.last_z1 = 1.0
        self.last_a = 1.0
        self.last_b = 0.5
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
        if not (math.isfinite(g_hat) and g_hat > 0.0 and math.isfinite(e_full) and e_full > 1.5 * e_half > 0.0):
            self.dropped_probes += 1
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

        d_half = q_half - q_old  # (K, N_val)
        d_full = q_new - q_old  # (K, N_val)
        g_half = float(d_half.mean())
        g_full = float(d_full.mean())
        sigma_delta = float(d_full.double().var(dim=0, unbiased=True).mean().sqrt())
        delta = predicted_heads.double().mean(dim=0) - d_full.double().mean(dim=0)
        ccal_num = float((delta - delta.mean()).square().mean().sqrt())
        ccal_den = float(predicted_heads.double().var(dim=0, unbiased=True).mean().sqrt())

        if not (math.isfinite(g_half) and math.isfinite(g_full) and math.isfinite(sigma_delta)):
            self.dropped_probes += 1
            return

        r1, rh = math.sqrt(e_full), math.sqrt(e_half)
        z1 = g_full / g_hat
        z2 = (r1 / rh) * (g_half / g_hat)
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
        self.last_b = float(self.kf_state["mu"][1])
        self.last_g_real = g_full
        self.last_g_hat = g_hat


# =============================================================================
# Compiled Zero-Sync Exact Fisher-Vector Product Core (IEEE FP32 + Chunked FP64 VJP)
# =============================================================================
def _fvp_core_v9(
    v: torch.Tensor,
    x: torch.Tensor,
    w2: torch.Tensor,
    m0_w: torch.Tensor,
    alpha: torch.Tensor,
    alpha_w_scaled: torch.Tensor,
    c_p: torch.Tensor,
    h1: torch.Tensor,
    dh1: torch.Tensor,
    h2: torch.Tensor,
    dh2: torch.Tensor,
    h_aug: torch.Tensor,
    q_feat: torch.Tensor,
    inv_v: torch.Tensor,
    inv_S: torch.Tensor,
    delta_w: torch.Tensor | None,
    u_orth: torch.Tensor | None,
    *,
    w1_sl: slice,
    b1_sl: slice,
    w2_sl: slice,
    b2_sl: slice,
    m0_sl: slice,
    tp_sl: slice,
    tr_sl: slice,
    delta_sl: slice,
    hidden_dim: int,
    state_dim: int,
    action_dim: int,
    k_orth: int,
    one_m_rho: float,
    delta_scale: float,
    n_chunks: int,
    indexed: bool,
    freeze_theta_r: bool,
) -> torch.Tensor:
    """Zero-host-sync exact F_joint @ v in FP64 (must be traced and called under exact_fp32_matmul())."""
    n = x.shape[0]
    inv_n = 1.0 / float(n)
    cs = n // n_chunks
    h, s, a, ha = hidden_dim, state_dim, action_dim, hidden_dim + 1

    scale = v.abs().amax().clamp_min(1e-30)
    u32 = (v / scale).float()

    vw1 = u32[w1_sl].view(h, s)
    vb1 = u32[b1_sl]
    vw2 = u32[w2_sl].view(h, h)
    vb2 = u32[b2_sl]
    vm0 = u32[m0_sl].view(a, ha)
    vtp = u32[tp_sl]
    vtr = torch.zeros(a, ha, dtype=u32.dtype, device=u32.device) if freeze_theta_r else u32[tr_sl].view(a, ha)

    # 1. Forward JVP through deterministic 64x64 trunk
    du1 = F.linear(x, vw1, vb1)
    dh1_v = du1 * dh1
    du2 = F.linear(h1, vw2, vb2) + F.linear(dh1_v, w2)
    dh2_v = du2 * dh2  # (N, H)

    # 2. Mean tangent dm0 (N, A)
    dm0 = F.linear(h_aug, vm0) + F.linear(dh2_v, m0_w)

    # 3. Log-variance tangent dlogv = dv / v (N, A): sigma0 cancels cleanly!
    a_dot_vtr = (alpha * vtr).sum(dim=-1, keepdim=True)
    vtr_eff = alpha * (vtr - a_dot_vtr)  # (A, H+1)
    dS_from_r = one_m_rho * F.linear(q_feat, vtr_eff)
    dS_from_h2 = F.linear(2.0 * h2 * dh2_v, alpha_w_scaled)
    dlogv = (2.0 * c_p * vtp).unsqueeze(0) + (dS_from_r + dS_from_h2) * inv_S

    # 4. Gaussian action-space Fisher metric multiply
    g_m0 = (dm0 * inv_v) * inv_n
    g_logv = (0.5 * dlogv) * inv_n
    g_S = g_logv * inv_S

    # 5. Chunked FP64 VJP accumulation (using bmm for fast FP32 matmul + FP64 sum across chunks)
    h_aug_c = h_aug.view(n_chunks, cs, ha)
    q_feat_c = q_feat.view(n_chunks, cs, ha)
    gm0_c = g_m0.view(n_chunks, cs, a)
    gS_c = g_S.view(n_chunks, cs, a)

    out_m0 = torch.bmm(gm0_c.transpose(1, 2), h_aug_c).double().sum(dim=0)  # (A, H+1)
    out_tp = (2.0 * c_p.double()) * g_logv.double().sum(dim=0)  # (A,)

    if freeze_theta_r:
        out_tr = torch.zeros(a, ha, dtype=torch.float64, device=v.device)
    else:
        g_vtr_eff = one_m_rho * torch.bmm(gS_c.transpose(1, 2), q_feat_c).double().sum(dim=0)  # (A, H+1)
        alpha64 = alpha.double()
        alpha_g = alpha64 * g_vtr_eff
        out_tr = alpha_g - alpha64 * alpha_g.sum(dim=-1, keepdim=True)

    g_h2 = F.linear(g_m0, m0_w.T) + (2.0 * h2) * F.linear(g_S, alpha_w_scaled.T)

    if indexed and delta_w is not None and u_orth is not None:
        vdelta = u32[delta_sl].view(k_orth, a, ha)
        # dd / sigma0: exact std-scaled posterior tangent (sigma0^2 cancels in dd^2 / v = (dd/sigma0)^2 / S!)
        dd_s = (
            (c_p * vtp).view(1, 1, a) * u_orth
            + torch.einsum("nh,rah->nra", h_aug, vdelta)
            + torch.einsum("nh,rah->nra", dh2_v, delta_w)
        )
        g_u = (delta_scale * inv_n) * dd_s * inv_S.unsqueeze(1)  # (N, K-1, A)
        gu_flat = g_u.view(n_chunks, cs, k_orth * a)
        out_delta = torch.bmm(gu_flat.transpose(1, 2), h_aug_c).double().sum(dim=0).view(k_orth, a, ha)
        out_tp = out_tp + c_p.double() * (g_u.double() * u_orth.double()).sum(dim=(0, 1))
        g_h2 = g_h2 + torch.einsum("nra,rah->nh", g_u, delta_w)
    else:
        out_delta = None

    g_u2 = g_h2 * dh2
    gu2_c = g_u2.view(n_chunks, cs, h)
    h1_c = h1.view(n_chunks, cs, h)
    out_w2 = torch.bmm(gu2_c.transpose(1, 2), h1_c).double().sum(dim=0)
    out_b2 = gu2_c.double().sum(dim=(0, 1))

    g_u1 = F.linear(g_u2, w2.T) * dh1
    gu1_c = g_u1.view(n_chunks, cs, h)
    x_c = x.view(n_chunks, cs, s)
    out_w1 = torch.bmm(gu1_c.transpose(1, 2), x_c).double().sum(dim=0)
    out_b1 = gu1_c.double().sum(dim=(0, 1))

    parts = [
        out_w1.reshape(-1),
        out_b1.reshape(-1),
        out_w2.reshape(-1),
        out_b2.reshape(-1),
        out_m0.reshape(-1),
        out_tp.reshape(-1),
        out_tr.reshape(-1),
    ]
    if indexed and out_delta is not None:
        parts.append(out_delta.reshape(-1))
    return torch.cat(parts, dim=0) * scale


class JointBayesianFisherOperatorV9:
    """Exact Closed-Form Sphere Joint Fisher F_joint + Full-B K-FAC & Exact 66x66 (tp, tr) Block-Cholesky PCG."""

    def __init__(
        self,
        agent: BayesianReadoutAgentV9,
        x: torch.Tensor,
        phi: torch.Tensor,
        *,
        damp: float = 1e-3,
        freeze_theta_r: bool = False,
        fvp_fn=None,
    ):
        self.agent = agent
        self.layout = agent.layout
        self.x = x
        self.n = x.shape[0]
        self.device = x.device
        self.indexed = agent.indexed
        self.k_orth = self.layout.k_orth
        self.delta_scale = 0.5 / float(self.k_orth)
        self.damp = float(damp)
        self.freeze_theta_r = bool(freeze_theta_r)
        self.one_m_rho = 1.0 - agent.rho_min
        self.n_chunks = 8 if (self.n >= 64 and self.n % 8 == 0) else 1
        self._fvp_fn = _fvp_core_v9 if fvp_fn is None else fvp_fn

        with torch.no_grad(), exact_fp32_matmul():
            w1, b1, w2, b2, m0, tp, tr, delta = self.layout.split(phi)
            self.w2 = w2
            self.m0_w = m0[:, :-1]  # (A, H)
            self.delta_w = delta[:, :, :-1] if (self.indexed and delta is not None) else None

            (
                m_out,
                v_out,
                d_orth,
                u_orth,
                S_val,
                h1,
                dh1,
                h2,
                dh2,
                h_aug,
                q_feat,
                p,
                sig_p,
                sigma0,
                alpha,
            ) = agent.forward_law(x, phi)
            self.m_out = m_out
            self.v_out = v_out
            self.d_orth = d_orth
            self.u_orth = u_orth
            self.S_val = S_val
            self.h1 = h1
            self.dh1 = dh1
            self.h2 = h2
            self.dh2 = dh2
            self.h_aug = h_aug
            self.q_feat = q_feat
            self.p = p
            self.sig_p = sig_p
            self.sigma0 = sigma0
            self.alpha = alpha
            self.c_p = -sig_p / p  # (A,)
            self.alpha_w_scaled = (self.one_m_rho * alpha[:, :-1]) * agent.inv_e_vec[:-1].unsqueeze(0)  # (A, H)
            self.inv_v = 1.0 / v_out  # (N, A)
            self.inv_S = 1.0 / S_val  # (N, A)

            adim, hdim, h_aug_d = self.layout.action_dim, self.layout.hidden_dim, self.layout.h_aug_dim
            inv_n = 1.0 / float(self.n)
            eye_h = torch.eye(h_aug_d, dtype=torch.float64, device=self.device)
            eye_66 = torch.eye(h_aug_d + 1, dtype=torch.float64, device=self.device)

            # 1. Exact M0 Cholesky blocks: F_{M0, j} = E[(1/v_j) h_aug h_aug^T]  (A, H+1, H+1)
            F_m0 = torch.einsum("na,ni,nj->aij", self.inv_v, h_aug, h_aug).double() * inv_n
            self.L_m0 = torch.linalg.cholesky(F_m0 + self.damp * eye_h.unsqueeze(0))

            # 2. Exact Delta Cholesky blocks: F_{Delta, j} = delta_scale * E[(1/S_j) h_aug h_aug^T]
            if self.indexed and u_orth is not None:
                F_d = self.delta_scale * torch.einsum("na,ni,nj->aij", self.inv_S, h_aug, h_aug).double() * inv_n
                self.L_delta = torch.linalg.cholesky(F_d + self.damp * eye_h.unsqueeze(0))
                beh_kl_per_a = (self.delta_scale * inv_n) * (u_orth.double().square().sum(dim=1) * self.inv_S.double()).sum(dim=0)
            else:
                self.L_delta = None
                beh_kl_per_a = torch.zeros(adim, dtype=torch.float64, device=self.device)

            # 3. Exact 66x66 Batched Cholesky for coupled (theta_p, theta_r) per joint!
            #    J_v[j] = [ 2*c_p[j],  ((1-rho)/S_j) * alpha_j * (q_feat - q_bar_j) ]
            if self.freeze_theta_r:
                F_pp_diag = (2.0 * self.c_p.double().square()) + self.c_p.double().square() * beh_kl_per_a
                self.inv_F_tp = 1.0 / (F_pp_diag + self.damp)
                self.L_pr = None
            else:
                q_bar = (S_val - agent.rho_min) / self.one_m_rho  # (N, A)
                # (N, A, H+1): J_r = (one_m_rho * inv_S) * alpha * (q_feat - q_bar)
                J_r = (
                    (self.one_m_rho * self.inv_S).unsqueeze(-1)
                    * alpha.unsqueeze(0)
                    * (q_feat.unsqueeze(1) - q_bar.unsqueeze(-1))
                )
                # Build exact 66x66 F_pr per joint in FP64 (avoid materializing huge intermediates: (A, N, 66))
                c2_col = (2.0 * self.c_p).view(1, adim, 1).expand(self.n, adim, 1)
                J_pr = torch.cat((c2_col, J_r), dim=-1).permute(1, 0, 2).contiguous()  # (A, N, 66)
                # Chunked bmm for FP64 precision & low memory
                F_pr = torch.zeros(adim, h_aug_d + 1, h_aug_d + 1, dtype=torch.float64, device=self.device)
                cs = self.n // self.n_chunks
                for c in range(self.n_chunks):
                    jc = J_pr[:, c * cs : (c + 1) * cs, :]
                    F_pr.add_(torch.bmm(jc.transpose(1, 2), jc).double())
                F_pr.mul_(0.5 * inv_n)
                # Add exact Delta-coupling curvature onto theta_p diagonal (index 0)
                F_pr[:, 0, 0].add_(self.c_p.double().square() * beh_kl_per_a)
                self.L_pr = torch.linalg.cholesky(F_pr + self.damp * eye_66.unsqueeze(0))
                self.inv_F_tp = None

            # 4. Exact Full 64x64 PSD B_2 & B_1 K-FAC Cholesky for W_2 and W_1!
            ones = torch.ones(self.n, 1, dtype=torch.float32, device=self.device)
            x_aug = torch.cat((x, ones), dim=-1)
            h1_aug = torch.cat((h1, ones), dim=-1)
            A1 = (x_aug.T @ x_aug).double() * inv_n
            A2 = (h1_aug.T @ h1_aug).double() * inv_n

            # Exact B_2 = sum_a (dh2^T diag(inv_v_a) dh2 / N) * (m0_a m0_a^T)
            #           + delta_scale * sum_a (dh2^T diag(inv_S_a) dh2 / N) * (D_a^T D_a)
            #           + 0.5 * sum_a ((2 h2 dh2)^T diag(inv_S_a^2) (2 h2 dh2) / N) * (aw_a aw_a^T)
            B2 = torch.zeros(hdim, hdim, dtype=torch.float64, device=self.device)
            two_h2_dh2 = 2.0 * h2 * dh2
            inv_S2 = self.inv_S.square()
            for j in range(adim):
                dh2_v = dh2 * self.inv_v[:, j : j + 1]
                cov_dh2_v = (dh2_v.T @ dh2).double() * inv_n
                m_j = self.m0_w[j].double()
                B2.add_(cov_dh2_v * torch.outer(m_j, m_j))

                if self.indexed and self.delta_w is not None:
                    dh2_s = dh2 * self.inv_S[:, j : j + 1]
                    cov_dh2_s = (dh2_s.T @ dh2).double() * inv_n
                    dw_j = self.delta_w[:, j, :].double()  # (K-1, H)
                    B2.add_((self.delta_scale * cov_dh2_s) * (dw_j.T @ dw_j))

                h2d_s = two_h2_dh2 * inv_S2[:, j : j + 1]
                cov_v = (h2d_s.T @ two_h2_dh2).double() * inv_n
                aw_j = self.alpha_w_scaled[j].double()
                B2.add_((0.5 * cov_v) * torch.outer(aw_j, aw_j))

            B2 = 0.5 * (B2 + B2.T)
            # Exact PSD B_1 via Schur product theorem: ((dh1^T dh1) / N) * (W_2^T B_2 W_2)
            cov_dh1 = (dh1.T @ dh1).double() * inv_n
            w2_64 = w2.double()
            B1 = cov_dh1 * (w2_64.T @ B2 @ w2_64)
            B1 = 0.5 * (B1 + B1.T)

            def make_full_kfac_chol(A_m: torch.Tensor, B_m: torch.Tensor, d_val: float):
                sd = math.sqrt(d_val)
                ma = float(A_m.trace()) / float(A_m.shape[0])
                mb = float(B_m.trace()) / float(B_m.shape[0])
                pi_l = math.sqrt(max(mb, 1e-12) / max(ma, 1e-12))
                pi_l = min(max(pi_l, 1e-3), 1e3)
                L_a = torch.linalg.cholesky(
                    A_m + (sd / pi_l) * torch.eye(A_m.shape[0], dtype=torch.float64, device=self.device)
                )
                L_b = torch.linalg.cholesky(
                    B_m + (sd * pi_l) * torch.eye(B_m.shape[0], dtype=torch.float64, device=self.device)
                )
                return L_a, L_b

            self.L_a1, self.L_b1 = make_full_kfac_chol(A1, B1, self.damp)
            self.L_a2, self.L_b2 = make_full_kfac_chol(A2, B2, self.damp)

    @torch.no_grad()
    def fvp(self, v: torch.Tensor, *, include_damp: bool = True) -> torch.Tensor:
        lay = self.layout
        with exact_fp32_matmul():
            out = self._fvp_fn(
                v,
                self.x,
                self.w2,
                self.m0_w,
                self.alpha,
                self.alpha_w_scaled,
                self.c_p,
                self.h1,
                self.dh1,
                self.h2,
                self.dh2,
                self.h_aug,
                self.q_feat,
                self.inv_v,
                self.inv_S,
                self.delta_w,
                self.u_orth,
                w1_sl=lay.w1_sl,
                b1_sl=lay.b1_sl,
                w2_sl=lay.w2_sl,
                b2_sl=lay.b2_sl,
                m0_sl=lay.m0_sl,
                tp_sl=lay.tp_sl,
                tr_sl=lay.tr_sl,
                delta_sl=lay.delta_sl,
                hidden_dim=lay.hidden_dim,
                state_dim=lay.state_dim,
                action_dim=lay.action_dim,
                k_orth=lay.k_orth,
                one_m_rho=self.one_m_rho,
                delta_scale=self.delta_scale,
                n_chunks=self.n_chunks,
                indexed=self.indexed,
                freeze_theta_r=self.freeze_theta_r,
            )
        if include_damp:
            out = out + self.damp * v
        if self.freeze_theta_r:
            out[lay.tr_sl].zero_()
        return out

    @torch.no_grad()
    def precond(self, r: torch.Tensor) -> torch.Tensor:
        """Full 64x64 B2/B1 K-FAC + exact M0/Delta + exact 66x66 (tp, tr) batched Cholesky in FP64."""
        lay = self.layout
        rw1, rb1, rw2, rb2, rm0, rtp, rtr, rdelta = lay.split(r)
        # W1, b1: (H, S+1)
        R1 = torch.cat((rw1, rb1.unsqueeze(-1)), dim=-1)
        Y1 = torch.cholesky_solve(torch.cholesky_solve(R1, self.L_b1).T, self.L_a1).T
        # W2, b2: (H, H+1)
        R2 = torch.cat((rw2, rb2.unsqueeze(-1)), dim=-1)
        Y2 = torch.cholesky_solve(torch.cholesky_solve(R2, self.L_b2).T, self.L_a2).T
        # M0: (A, H+1)
        Ym0 = torch.cholesky_solve(rm0.unsqueeze(-1), self.L_m0).squeeze(-1)
        # (theta_p, theta_r): exact 66x66 coupled Cholesky per joint
        if self.freeze_theta_r:
            Ytp = rtp * self.inv_F_tp
            Ytr = torch.zeros_like(rtr)
        else:
            R_pr = torch.cat((rtp.unsqueeze(-1), rtr), dim=-1).unsqueeze(-1)  # (A, 66, 1)
            Y_pr = torch.cholesky_solve(R_pr, self.L_pr).squeeze(-1)
            Ytp = Y_pr[:, 0]
            Ytr = Y_pr[:, 1:]
        # Delta_orth: (K-1, A, H+1)
        if self.indexed and rdelta is not None and self.L_delta is not None:
            Ydelta = torch.cholesky_solve(rdelta.permute(1, 2, 0), self.L_delta).permute(2, 0, 1)
        else:
            Ydelta = None
        return lay.pack(Y1[:, :-1], Y1[:, -1], Y2[:, :-1], Y2[:, -1], Ym0, Ytp, Ytr, Ydelta)

    @torch.no_grad()
    def solve_pcg(
        self,
        b: torch.Tensor,
        *,
        max_iters: int = 80,
        tol: float = 1e-5,
        check_interval: int = 8,
    ) -> tuple[torch.Tensor, int, float]:
        """Low-sync block-checked Preconditioned CG in FP64 (checks host convergence once per block)."""
        b64 = b.double().clone()
        if self.freeze_theta_r:
            b64[self.layout.tr_sl].zero_()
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
                Ap = self.fvp(p, include_damp=True)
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


class BayesianReadoutActorTrainerV9:
    """Exact Joint Action-Space Full-B K-FAC / 66x66 PCG Actor Trainer with Compiled FVP."""

    def __init__(self, agent: BayesianReadoutAgentV9, args: Args, device: torch.device):
        self.agent = agent
        self.args = args
        self.device = device
        self.layout = agent.layout
        self.inv_sqrt_km1 = 1.0 / math.sqrt(float(self.layout.k_orth))
        self._compiled_fvp = graph_compile(_fvp_core_v9) if args.compile else _fvp_core_v9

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
        p_pairs, n, _ = eps_pairs.shape
        agent = self.agent
        if terms is None:
            terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
        sd = v.clamp_min(1e-12).sqrt()
        q_acc = torch.zeros(agent.critic.heads, n, dtype=torch.float32, device=self.device)
        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            for sign in (1.0, -1.0):
                a_unit = squash_torch(m + (sign * sd) * e_base, self.args.squash)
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
        """Returns per-pair Q_bar (P_pairs, N_val) and full mean Q_heads (K, N_val) for 12,288-dof SE."""
        p_pairs, n, _ = eps_pairs.shape
        agent = self.agent
        sd = v.clamp_min(1e-12).sqrt()
        pair_qbar = torch.empty(p_pairs, n, dtype=torch.float32, device=self.device)
        q_heads_acc = torch.zeros(agent.critic.heads, n, dtype=torch.float32, device=self.device)
        for p_idx in range(p_pairs):
            e_base = eps_pairs[p_idx]
            q_p = agent.critic.forward_from_terms(
                agent.fixed_encoder, x, squash_torch(m + sd * e_base, self.args.squash), terms
            )
            q_m = agent.critic.forward_from_terms(
                agent.fixed_encoder, x, squash_torch(m - sd * e_base, self.args.squash), terms
            )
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
        args = self.args
        agent = self.agent
        lay = self.layout
        n = x.shape[0]
        adim = lay.action_dim
        k_orth = lay.k_orth

        phi_var = phi.detach().clone().requires_grad_(True)
        m0, v_out, d_orth, *_ = agent.forward_law(x, phi_var)
        sd = v_out.sqrt()
        sd_idx = sd.detach() if args.var_grad_source == "mean_only" else sd

        w_mean = 0.5 if args.indexed else 1.0
        n_m_draws = float(2 * args.actor_mean_pairs)
        j_total = torch.zeros((), dtype=torch.float32, device=self.device)

        for _ in range(args.actor_mean_pairs):
            eps = torch.randn(n, adim, dtype=torch.float32, device=self.device)
            for sign in (1.0, -1.0):
                u3 = m0 + (sign * sd) * eps
                a_unit = squash_torch(u3, args.squash)
                q_bar = agent.critic.forward_from_terms(agent.fixed_encoder, x, a_unit, terms).mean(dim=0)
                if args.ent_coef_act != 0.0:
                    if args.squash == "tanh":
                        log_jac = (1.0 - a_unit.square()).clamp_min(1e-6).log().sum(dim=-1)
                    else:
                        log_jac = (-((ERF_SCALE * u3).square())).sum(dim=-1)
                    ent = log_jac + 0.5 * v_out.log().sum(dim=-1)
                    q_bar = q_bar + args.ent_coef_act * ent
                j_total = j_total + (w_mean / n_m_draws) * q_bar.mean()

        if args.indexed and d_orth is not None:
            n_i_draws = float(2 * args.actor_indexed_pairs)
            for _ in range(args.actor_indexed_pairs):
                z_raw = torch.randn(n, k_orth, dtype=torch.float32, device=self.device)
                z_orth = z_raw * (math.sqrt(float(k_orth)) / z_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12))
                z_heads = z_orth @ lay.helmert_Q.T  # (N, K)
                w_pos = (1.0 / float(lay.heads)) + (c_cal * self.inv_sqrt_km1) * z_heads
                w_neg = (1.0 / float(lay.heads)) - (c_cal * self.inv_sqrt_km1) * z_heads

                delta_m = self.inv_sqrt_km1 * torch.einsum("nr,nra->na", z_orth, d_orth)
                m_pos = m0 + delta_m
                m_neg = m0 - delta_m

                eps = torch.randn(n, adim, dtype=torch.float32, device=self.device)
                for sign in (1.0, -1.0):
                    noise = (sign * sd_idx) * eps
                    a_pos = squash_torch(m_pos + noise, args.squash)
                    q_pos = agent.critic.forward_from_terms(agent.fixed_encoder, x, a_pos, terms)
                    j_pos = (w_pos.T * q_pos).sum(dim=0).mean()

                    a_neg = squash_torch(m_neg + noise, args.squash)
                    q_neg = agent.critic.forward_from_terms(agent.fixed_encoder, x, a_neg, terms)
                    j_neg = (w_neg.T * q_neg).sum(dim=0).mean()

                    j_total = j_total + (0.25 / n_i_draws) * (j_pos + j_neg)

        g_phi = torch.autograd.grad(j_total, phi_var)[0].detach()
        if args.freeze_theta_r:
            g_phi[lay.tr_sl].zero_()
        return g_phi

    def update(
        self,
        buffer: SimpleRecencyLAPBufferV8,
        critic_trainer: PureSALECriticTrainerV9,
        hindsight: ExactQSDHindsightTrustV9,
        *,
        record_hindsight: bool,
    ) -> dict[str, torch.Tensor]:
        args = self.args
        agent = self.agent
        lay = self.layout
        obs_mean, obs_std = critic_trainer.obs_mean, critic_trainer.obs_std

        kl_budget = hindsight.radius
        c_cal = hindsight.c_cal

        raw_obs = buffer.current_rollout_raw_obs()
        n0 = raw_obs.shape[0]
        x = ((raw_obs - obs_mean) / obs_std).clamp(-10.0, 10.0)
        phi_old = agent.phi.clone()

        # Strided 4096-state validation slice covering the entire rollout uniformly!
        val_n = min(n0, args.actor_val_states)
        stride = max(1, n0 // val_n)
        val_idx = torch.arange(0, n0, stride, device=self.device)[:val_n]
        x_val = x.index_select(0, val_idx)
        raw_obs_val = raw_obs.index_select(0, val_idx)

        frozen_params = list(agent.critic.parameters()) + list(agent.fixed_encoder.parameters())
        prev_req = [p.requires_grad for p in frozen_params]
        for p in frozen_params:
            p.requires_grad_(False)

        try:
            terms = agent.critic.precompute_state_terms(agent.fixed_encoder, x)
            val_terms = tuple(t.index_select(t.dim() - 2, val_idx).contiguous() for t in terms)

            g_phi = self._compute_double_antithetic_grad(x, phi_old, terms, c_cal)
            raw_grad_norm = float(g_phi.norm())
            if args.max_grad_norm > 0.0 and raw_grad_norm > args.max_grad_norm:
                g_phi = g_phi * (args.max_grad_norm / (raw_grad_norm + 1e-6))

            op = JointBayesianFisherOperatorV9(
                agent,
                x,
                phi_old,
                damp=args.actor_fisher_damping,
                freeze_theta_r=args.freeze_theta_r,
                fvp_fn=self._compiled_fvp,
            )
            d_phi64, pcg_iters, pcg_res = op.solve_pcg(
                g_phi, max_iters=args.pcg_iters, tol=args.pcg_tol, check_interval=args.pcg_check_interval
            )

            with torch.no_grad():
                Fd64 = op.fvp(d_phi64, include_damp=False)
                kl_quad = max(0.0, 0.5 * float(torch.dot(d_phi64, Fd64)))
                lin_gain = float(torch.dot(g_phi.double(), d_phi64))
                eta_quad = math.sqrt(kl_budget / kl_quad) if (kl_quad > 1e-18 and lin_gain > 0.0) else 0.0
                d_phi = d_phi64.float()

                m_old, v_old, d_old = op.m_out, op.v_out, op.d_orth

                def eval_cand_law_kl(eta_val: float):
                    phi_c = phi_old + eta_val * d_phi
                    m_c, v_c, d_c, *_ = agent.forward_law(x, phi_c)
                    kl_j, kl_m, kl_d = exact_joint_sphere_kl_fp64(m_old, v_old, d_old, m_c, v_c, d_c, lay.k_orth)
                    return phi_c, m_c, v_c, d_c, float(kl_j), float(kl_m), float(kl_d)

                # Exact FP64 joint KL bracket + bisection (smooth C^inf everywhere, zero box clamps!)
                eta_max = eta_quad
                if eta_max > 0.0:
                    _, _, _, _, kl_at_max, _, _ = eval_cand_law_kl(eta_max)
                    for _ in range(12):
                        if (math.isfinite(kl_at_max) and kl_at_max <= kl_budget * 1.002) or eta_max < 1e-10:
                            break
                        eta_max *= 0.5
                        _, _, _, _, kl_at_max, _, _ = eval_cand_law_kl(eta_max)
                    if math.isfinite(kl_at_max) and 1e-12 < kl_at_max < 0.95 * kl_budget:
                        lo = eta_max
                        hi = min(eta_max * 2.0, eta_max * math.sqrt(kl_budget / kl_at_max) * 1.15)
                        _, _, _, _, kl_hi, _, _ = eval_cand_law_kl(hi)
                        if math.isfinite(kl_hi) and kl_hi <= kl_budget:
                            eta_max = hi
                        else:
                            for _ in range(8):
                                mid = 0.5 * (lo + hi)
                                _, _, _, _, kl_m_val, _, _ = eval_cand_law_kl(mid)
                                if math.isfinite(kl_m_val) and kl_m_val <= kl_budget:
                                    lo = mid
                                else:
                                    hi = mid
                            eta_max = lo

                # Exact qsd_fast_ens_v6 Paired-MC SE CRN Validation Gate (12,288 dof on 4096 strided states!)
                eps_val = torch.randn(args.actor_val_pairs, val_n, lay.action_dim, dtype=torch.float32, device=self.device)
                m_old_val = m_old.index_select(0, val_idx)
                v_old_val = v_old.index_select(0, val_idx)
                base_pairs, base_heads = self._eval_mv_pair_means(x_val, m_old_val, v_old_val, eps_val, val_terms)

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
                        m_c_val = m_c.index_select(0, val_idx)
                        v_c_val = v_c.index_select(0, val_idx)
                        cand_pairs, cand_heads = self._eval_mv_pair_means(x_val, m_c_val, v_c_val, eps_val, val_terms)
                        pair_diff = cand_pairs - base_pairs  # (P_pairs, N_val)
                        gain_val = float(pair_diff.mean())
                        # Exact qsd_fast_ens_v6 paired-action MC SE: sqrt(sum_s var_p(diff_{p,s}) / P) / N_val
                        sem_val = float(
                            (pair_diff.double().var(dim=0, unbiased=True).sum() / float(args.actor_val_pairs)).sqrt()
                        ) / float(val_n)
                        if math.isfinite(gain_val) and math.isfinite(sem_val) and gain_val >= -args.actor_gain_se_mult * sem_val:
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
                    m_h_val, v_h_val, *_ = agent.forward_law(x_val, phi_half)
                    best_m_val = best_m.index_select(0, val_idx)
                    best_v_val = best_v.index_select(0, val_idx)
                    _, kl_m_half_val, _ = exact_joint_sphere_kl_fp64(
                        m_old_val, v_old_val, None, m_h_val, v_h_val, None, lay.k_orth
                    )
                    _, kl_m_full_val, _ = exact_joint_sphere_kl_fp64(
                        m_old_val, v_old_val, None, best_m_val, best_v_val, None, lay.k_orth
                    )
                    hindsight.record(
                        raw_obs_val,
                        (m_old_val, v_old_val),
                        (m_h_val, v_h_val),
                        (best_m_val, best_v_val),
                        float(kl_m_half_val),
                        float(kl_m_full_val),
                        best_kl_j,
                        accepted_gain,
                        eps_val,
                        best_diff_heads,
                    )

                # Rich geometric diagnostics
                best_m_v = best_m.index_select(0, val_idx)
                best_v_v = best_v.index_select(0, val_idx)
                sd_new = best_v_v.sqrt()
                a_p = squash_torch(best_m_v + sd_new * eps_val[0], args.squash)
                a_m = squash_torch(best_m_v - sd_new * eps_val[0], args.squash)
                action_std_induced = (0.5 * (a_p - a_m).square().mean()).sqrt()
                a_old_0 = squash_torch(m_old_val + v_old_val.sqrt() * eps_val[0], args.squash)
                da_rms = (a_p - a_old_0).square().mean().sqrt()

                beh_kl = exact_behavior_kl_from_mean_fp64(best_v, best_d, lay.k_orth)
                w1_n, _, w2_n, _, m0_n, tp_n, tr_n, delta_n = lay.split(best_phi)
                p_n, _, sigma0_n, alpha_n, _ = agent.variance_weights(tp_n, tr_n)
                v_cv = (best_v.std(dim=0) / best_v.mean(dim=0).clamp_min(1e-12)).mean()
                S_new = best_v / sigma0_n.square().unsqueeze(0).clamp_min(1e-12)
                m_abs = best_m.abs()
                m_p95 = torch.quantile(m_abs.reshape(-1), 0.95)
                sat99_frac = (squash_torch(best_m, args.squash).abs() > 0.99).float().mean()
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
            "actor/raw_grad_norm": torch.tensor(raw_grad_norm, dtype=torch.float32, device=self.device),
            "actor/da_rms": da_rms,
            "actor/pcg_iters": torch.tensor(float(pcg_iters), dtype=torch.float32, device=self.device),
            "actor/pcg_res": torch.tensor(pcg_res, dtype=torch.float32, device=self.device),
            "actor/action_std_induced": action_std_induced,
            "policy/behavior_kl_from_mean": beh_kl.float(),
            "policy/v_sqrt_mean": best_v.sqrt().mean(),
            "policy/v_sqrt_min": best_v.sqrt().min(),
            "policy/v_sqrt_max": best_v.sqrt().max(),
            "policy/v_cv": v_cv,
            "policy/p_mean": p_n.mean(),
            "policy/S_mean": S_new.mean(),
            "policy/S_min": S_new.min(),
            "policy/alpha_bias_mean": alpha_n[:, -1].mean(),
            "policy/m_p95": m_p95,
            "policy/m_max": m_abs.max(),
            "policy/sat99_frac": sat99_frac,
            "policy/w1_norm": w1_n.norm(),
            "policy/w2_norm": w2_n.norm(),
            "policy/m0_norm": m0_n.norm(),
            "policy/delta_norm": delta_n.norm() if delta_n is not None else torch.zeros((), device=self.device),
            "hindsight/a_last": torch.tensor(hindsight.last_a, dtype=torch.float32, device=self.device),
            "hindsight/b_last": torch.tensor(hindsight.last_b, dtype=torch.float32, device=self.device),
            "hindsight/z1_last": torch.tensor(hindsight.last_z1, dtype=torch.float32, device=self.device),
            "hindsight/g_real": torch.tensor(hindsight.last_g_real, dtype=torch.float32, device=self.device),
            "hindsight/g_hat": torch.tensor(hindsight.last_g_hat, dtype=torch.float32, device=self.device),
            "hindsight/pess_beta": torch.tensor(critic_trainer.pess_beta, dtype=torch.float32, device=self.device),
            "hindsight/c_cal": torch.tensor(c_cal, dtype=torch.float32, device=self.device),
            "hindsight/share_ema": torch.tensor(
                1.0 if hindsight.share_ema is None else hindsight.share_ema, dtype=torch.float32, device=self.device
            ),
            "hindsight/dropped_probes": torch.tensor(float(hindsight.dropped_probes), dtype=torch.float32, device=self.device),
        }


def save_checkpoint(
    path: Path,
    args: Args,
    global_step: int,
    iteration: int,
    agent: BayesianReadoutAgentV9,
    obs_norm: TrackingPooledObsNorm,
    reason: str,
):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "version": 9,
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
        raise ValueError("qsd_perceptron_critic_v9 requires CUDA")
    if not (0.0 <= args.trace_lambda <= 1.0):
        raise ValueError("trace_lambda must lie in [0, 1]")
    if not (0.0 < args.rho_min < 1.0):
        raise ValueError("rho_min must lie in (0, 1)")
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
            raise ValueError("qsd_perceptron_critic_v9 expects flat observations")

        agent = BayesianReadoutAgentV9(envs, args, device)
        rollout_engine = BayesianReadoutRolloutEngineV9(agent, args, device)
        buffer = SimpleRecencyLAPBufferV8(
            args.history_span,
            args.num_steps,
            args.num_envs,
            args.history_decay,
            agent.state_dim,
            agent.action_dim,
            device,
        )
        critic_trainer = PureSALECriticTrainerV9(agent, buffer, args, device)
        actor_trainer = BayesianReadoutActorTrainerV9(agent, args, device)
        hindsight = ExactQSDHindsightTrustV9(args)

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
            f"initialized QSD BayesianReadout v9: P={agent.layout.param_dim}, indexed={args.indexed}, "
            f"squash={args.squash}, rho_min={args.rho_min}, damp={args.actor_fisher_damping}, "
            f"num_steps={args.num_steps}, hist={args.history_span}, critic_upd={args.critic_updates_per_rollout}, "
            f"trust_adapt={args.trust_adapt}, freeze_tr={args.freeze_theta_r}",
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

            # Exact q_sale_v22 / qsd_fast_ens_v6 gate: NO actor update on iteration 1 (before critic & fixed_encoder train)!
            actor_ready = critic_trainer.updates > 0
            critic_metrics_acc = torch.zeros_like(critic_trainer.block_metrics)
            actor_metrics = {}
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    cm_rnd, _ = critic_trainer.train_round(round_updates)
                    critic_metrics_acc.add_(cm_rnd / float(args.num_rounds))
                with timer.span("update"):
                    last_round = rnd == (args.num_rounds - 1)
                    if last_round:
                        hindsight.update(actor_trainer._eval_mv_heads, critic_trainer.obs_mean, critic_trainer.obs_std)
                        beta_pess, pess_gate = hindsight.pessimism()
                        critic_trainer.set_pessimism(beta_pess, pess_gate)
                    if actor_ready:
                        actor_metrics = actor_trainer.update(
                            buffer,
                            critic_trainer,
                            hindsight,
                            record_hindsight=last_round,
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

            if iteration <= 6 or iteration % 10 == 0:
                print(
                    f"iter={iteration} step={global_step} sps={sps} "
                    f"kl={scalars.get('actor/kl_joint', 0.0):.4f}(m={scalars.get('actor/kl_mean', 0.0):.3f},d={scalars.get('actor/kl_delta', 0.0):.3f})/{scalars.get('actor/kl_radius', 0.0):.3f} "
                    f"beh_kl={scalars.get('policy/behavior_kl_from_mean', 0.0):.2f} "
                    f"pcg={scalars.get('actor/pcg_iters', 0.0):.0f}({scalars.get('actor/pcg_res', 0.0):.1e}) "
                    f"v_sd={scalars.get('policy/v_sqrt_mean', 0.0):.3f}(cv={scalars.get('policy/v_cv', 0.0):.2f},S={scalars.get('policy/S_mean', 1.0):.2f}) "
                    f"astd={scalars.get('actor/action_std_induced', 0.0):.3f} da={scalars.get('actor/da_rms', 0.0):.4f} "
                    f"w1={scalars.get('policy/w1_norm', 0.0):.1f} w2={scalars.get('policy/w2_norm', 0.0):.1f} "
                    f"m95={scalars.get('policy/m_p95', 0.0):.2f} td={scalars['critic/absolute_td']:.2f} "
                    f"ev={scalars['critic/prefit_ev']:.2f} B={scalars.get('hindsight/b_last', 0.5):.2f} "
                    f"beta={scalars.get('hindsight/pess_beta', 0.0):.2f} ccal={scalars.get('hindsight/c_cal', 1.0):.2f}",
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
