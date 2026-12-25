"""Per-Trajectory Weight-Sampled Detached Per-Perceptron Critic v3.

Key ideas & novelty (upgrading v2 from verified HalfCheetah-v4 autopsy):
- Exact per-slot behavior ``sigma_beh`` storage (~4 KB in GPU replay buffer):
  every replay transition carries the exact ``var_u_beh = (sigma_beh * r_prev)^2``
  and ``scale_u_beh = sqrt(var_u_beh)`` that generated it — 100% immune to
  off-policy ``sigma`` drift in ``q_quad`` centering, ``L_du``, and ``Enc_su``.
- Singularity-free raw-unit PSD quadratic + rank-16 covariance critic (ZERO
  ensemble): ``H_raw(z_s) = diag(c_raw) + L_raw^T L_raw`` in raw ``[Return / u^2]``
  units (NO ``du / sigma`` division!), with ``c_raw`` bias initialized to ``-5.0``
  (``softplus(-5.0) = 0.0067`` -> zero phantom init collapse) and exact
  zero-mean centering ``q_quad = -0.5 * (du^T H_raw du - <h_raw_diag, var_u_beh>)``.
  Default ``use_q_odd=False`` eliminates ``q_odd`` Jacobian amplification while
  keeping ``z_su = Enc_su(z_s, 4*tanh(du/(4*scale_u_beh)))`` trained by dense
  ``L_zs + L_du`` targets; ``use_q_odd=True`` remains supported as a bounded
  smooth-clamped ablation.
- Singularity-free exact Bayesian precision-addition ``sigma`` update:
  ``c_weight_i = E_x[h_raw_diag_i * r_{l-1}^2]`` (ZERO ``1/sigma_old^2``
  singularity!), yielding ``sigma_star_i = (1/sigma_{0,l}^2 + c_weight_i / tau_l)^(-1/2)``.
- Exact analytic quadratic Newton step-size auto-braking: with ``use_q_odd=False``,
  ``g_u = g_lin(z_s)`` in ONE forward pass (zero MC noise, zero actor autograd),
  and ``alpha_opt = min(1.0, lin_gain / quad_cost)`` including full rank-16
  cross-perceptron covariance ``L_raw^T L_raw`` prevents late-gait overshoot.

Hypothesis:
- Removing the ``1/sigma_old^2`` curvature singularity, eliminating ``q_odd``
  Jacobian noise, storing exact ``sigma_beh`` per replay slot, and auto-braking
  actor trust-region steps with exact rank-16 Newton curvature keeps hidden
  exploration alive, preserves strong hidden credit alignment, and prevents
  late overshoot on MuJoCo continuous control.
"""

from __future__ import annotations

import copy
import math
import os
import random
import signal
import threading
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.cuda_update import CudaGraphUpdate
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import (
    explained_variance,
    gather_metrics,
    get_gae_fn,
)
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm, ufunc_clip

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))
VAR_U_MIN = 1e-6
DU_CLAMP_BOUND = 4.0
LS_BACKTRACK_FRACS = (1.0, 0.5, 0.25, 0.125)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""
    track: bool = False
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "cleanRL"
    """the wandb's project name"""
    wandb_entity: str | None = None
    """the entity (team) of wandb's project"""
    capture_video: bool = False
    """whether to capture videos of the agent performances"""
    save_model: bool = True
    """whether to save periodic/signal/final checkpoints into `runs/{run_name}`"""
    checkpoint_interval: int = 2_000_000
    """environment-step cadence for periodic checkpointing (0 disables periodic saves)"""

    # Environment & rollout settings
    env_id: str = "HalfCheetah-v4"
    """the id of the environment"""
    total_timesteps: int = 8_000_000
    """total timesteps of the experiments"""
    num_envs: int = 16
    """the number of parallel environments"""
    num_steps: int = 512
    """the number of steps per environment per rollout"""
    gamma: float = 0.99
    """discount factor gamma"""
    obs_clip: float = 10.0
    """symmetric clipping bound for normalized observations"""
    obs_norm_max_count: float | None = None
    """optional effective count cap for TrackingPooledObsNorm (None = exact cumulative)"""

    # Actor: Per-Trajectory Weight-Sampled MLP
    hidden_dim: int = 64
    """hidden width H of the 3-layer Tanh actor MLP (M = H + H + A)"""
    init_sigma_hidden: float = 0.25
    """initial and prior per-perceptron std sigma for hidden layers 1 and 2"""
    init_sigma_out: float = 0.50
    """initial and prior per-perceptron std sigma for output layer 3"""
    min_sigma: float = 0.01
    """lower numerical bound on per-perceptron sigma"""
    max_sigma: float = 1.50
    """upper numerical bound on per-perceptron sigma"""
    antithetic_episodes: bool = True
    """pair episode weight draws as (+eps, -eps) across resets"""

    # Detached Per-Perceptron Actor Optimizer & Singularity-Free Bayesian sigma Update
    num_rounds: int = 2
    """interleaved (critic_updates // num_rounds + detached actor update) rounds per rollout"""
    actor_eval_pairs: int = 4
    """antithetic Gaussian pairs xi for E_xi[d q_odd / d delta_u] (only used when use_q_odd=True)"""
    actor_kl_target: float = 0.15
    """total pre-activation KL budget per round across all 3 layers (0.05/layer x 2 rounds = 0.30/rollout)"""
    layer_damp_rel: float = 1e-3
    """relative trace damping for each layer's input covariance/Fisher matrix"""
    natural_sigma_metric: bool = True
    """use exact pre-activation KL Fisher F_l = E[h h^T / r^2] and sigma_i^2 row scaling"""
    ls_pairs: int = 2
    """antithetic pairs for CRN line search (only used when use_q_odd=True)"""
    surp_coef: float = 0.5
    """surprisal temperature coefficient (layer tau_l = (surp_coef / (3 * d_l)) * sigma_td)"""
    sigma_ema: float = 0.05
    """log-space relaxation rate toward exact Bayesian target sigma_star per actor update"""
    max_d_log_sigma: float = 0.05
    """maximum per-round |Delta log_sigma|"""

    # Recency Replay Buffer & Raw-Unit Quadratic + Rank-16 PSD Critic
    history_span: int = 8
    """number of recent rollouts kept in the GPU ring buffer"""
    use_lap: bool = True
    """use TD7-style Loss-Adjusted Prioritized replay"""
    lap_alpha: float = 0.4
    """LAP priority exponent"""
    lap_min_priority: float = 1.0
    """LAP Huber threshold and minimum priority"""
    recency_decay: float = 0.7071
    """per-rollout exponential recency factor in (0, 1] (0.7071 halves weight every 2 rollouts)"""
    zs_dim: int = 256
    """state latent dimension z_s"""
    zsu_dim: int = 256
    """perturbation-state latent dimension z_su"""
    critic_hidden_dim: int = 256
    """hidden width of critic value, slope, curvature, and auxiliary heads"""
    curv_rank: int = 16
    """low-rank cross-perceptron curvature factor rank R for H_raw = diag(c_raw) + L_raw^T L_raw"""
    curv_l2_coef: float = 1e-3
    """dimensionless curvature regularization weight on (h_raw_diag * var_u_beh)^2"""
    use_q_odd: bool = False
    """optional smooth-clamped odd nonlinear interaction residual q_odd (False = pure quadratic+rank-16)"""
    critic_lr: float = 3e-4
    """Adam learning rate for the single critic"""
    critic_batch_size: int = 256
    """minibatch size for critic updates"""
    critic_updates: int = 512
    """total critic minibatch updates per rollout (split across num_rounds)"""
    critic_max_grad_norm: float = 10.0
    """gradient norm clipping guard for the critic"""
    aux_zs_coef: float = 1.0
    """weight on next-state latent prediction MSE loss L_zs"""
    aux_du_coef: float = 1.0
    """weight on next-perturbation prediction MSE loss L_du"""
    target_tau: float = 0.005
    """Polyak target update rate (used when hard_update_every == 0)"""
    hard_update_every: int = 0
    """optional TD7-style hard target update interval in critic steps (0 = Polyak)"""
    use_q_clamp: bool = True
    """clamp target Q(x_{t+1}, delta_u_{t+1}) to running [min_q, max_q] bounds"""
    td_ema_decay: float = 0.99
    """EMA decay for running critic surprisal sigma_td = sqrt(EMA((y - Q)^2))"""

    # Execution controls
    env_backend: str = "auto"
    """native for supported v4 MuJoCo; sync for other continuous environments"""
    env_threads: int = 2
    """maximum physics threads per run"""
    compile: bool = True
    """compile critic loss with TorchInductor"""
    compile_mode: str = "reduce-overhead"
    """PyTorch compilation mode flag (accepted for CLI compatibility)"""
    capture_update: bool = True
    """capture critic forward+backward+Adam in one CUDA graph (requires --compile)"""
    non_blocking_transfers: bool = False
    """opt into event-protected asynchronous pinned transfers"""
    staggered_starts: bool = True
    """stagger parallel environments; warmup counts toward total_timesteps"""
    log_interval: int = 10
    """stdout summary cadence in iterations (iterations 1..6 always print)"""

    # Runtime-derived fields
    batch_size: int = 0
    """num_envs * num_steps (computed at runtime)"""
    num_iterations: int = 0
    """total training iterations (computed at runtime)"""


def avg_l1_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """TD7 / SALE AvgL1Norm: scale each row to unit mean absolute value."""
    return x / x.abs().mean(dim=-1, keepdim=True).clamp_min(eps)


def smooth_clamp_du_norm(delta_u: torch.Tensor, scale_u: torch.Tensor) -> torch.Tensor:
    """Smooth odd clamp ``4 * tanh(du / (4 * scale_u))`` preventing stale-rollout spikes."""
    return DU_CLAMP_BOUND * torch.tanh(delta_u / (DU_CLAMP_BOUND * scale_u))


class TrackingPooledObsNorm(PooledObsNorm):
    """Lossless pooled observation normalizer built on ``PooledObsNorm``.

    Tracks raw observations cleanly without gym wrappers, works directly with
    ``staggered_envs.run_phase_warmup`` (capturing the exact post-warmup raw
    observations in ``last_raw_obs``), and exposes a frozen start-of-rollout
    ``(obs_mean, obs_std)`` float32 frame shared between the host rollout
    engine and GPU replay/learner normalization.
    """

    def __init__(
        self,
        num_envs: int,
        obs_shape: tuple[int, ...],
        epsilon: float = 1e-8,
        clip: float = 10.0,
        max_count: float | None = None,
    ):
        if max_count is not None and max_count <= 0:
            raise ValueError("max_count must be positive when set")
        super().__init__(num_envs, obs_shape, epsilon=epsilon, clip=clip)
        self.obs_shape = tuple(obs_shape)
        self.max_count = None if max_count is None else float(max_count)
        self.last_raw_obs = np.zeros((num_envs,) + self.obs_shape, dtype=np.float32)

    def _cap_count(self) -> None:
        if self.max_count is not None and self.counts[0] > self.max_count:
            self.counts[...] = self.max_count

    def normalize(self, obs, rows=None, out_dtype=np.float32):
        obs_arr = np.asarray(obs, dtype=np.float32)
        if rows is None:
            self.last_raw_obs[...] = obs_arr
        else:
            self.last_raw_obs[rows] = obs_arr
        self._cap_count()
        return super().normalize(obs, rows=rows, out_dtype=out_dtype)

    def update_raw(self, raw_obs: np.ndarray) -> None:
        """Merge a batch of raw observations into pooled moments in place."""
        batch = np.asarray(raw_obs, dtype=np.float64).reshape((-1,) + self.obs_shape)
        k = int(batch.shape[0])
        if k == 0:
            return
        self._cap_count()
        mean = self.means[0]
        variance = self.variances[0]
        count = float(self.counts[0])
        batch_mean = batch.mean(axis=0)
        centered = batch - batch_mean
        batch_m2 = np.sum(centered * centered, axis=0)
        delta = batch_mean - mean
        total = count + k
        new_mean = mean + delta * (k / total)
        new_variance = (
            variance * count + batch_m2 + delta * delta * (count * k / total)
        ) / total
        # Mutate in place to preserve native C-kernel backing addresses.
        self.means[...] = new_mean
        self.variances[...] = new_variance
        self.counts[...] = total

    @property
    def obs_mean(self) -> np.ndarray:
        return self.means[0].astype(np.float32, copy=True)

    @property
    def obs_std(self) -> np.ndarray:
        return np.sqrt(self.variances[0] + self.epsilon).astype(np.float32, copy=True)

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        """Return a stationary float32 ``(obs_mean, obs_std)`` rollout frame."""
        return self.obs_mean, self.obs_std

    def device_frame(
        self, device: torch.device, frame: tuple[np.ndarray, np.ndarray] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std = self.snapshot() if frame is None else frame
        return (
            torch.as_tensor(mean, dtype=torch.float32, device=device),
            torch.as_tensor(std, dtype=torch.float32, device=device),
        )

    def normalize_raw_numpy(
        self, raw_obs: np.ndarray, mean: np.ndarray, std: np.ndarray, out: np.ndarray | None = None
    ) -> np.ndarray:
        x = (np.asarray(raw_obs, dtype=np.float32) - mean) / std
        if self.clip is not None:
            if out is not None:
                return ufunc_clip(x, -self.clip, self.clip, out=out)
            return ufunc_clip(x, -self.clip, self.clip)
        if out is not None:
            np.copyto(out, x)
            return out
        return x

    def normalize_raw_torch(
        self, raw_obs: torch.Tensor, mean_t: torch.Tensor, std_t: torch.Tensor
    ) -> torch.Tensor:
        x = (raw_obs - mean_t) / std_t
        if self.clip is not None:
            x = x.clamp(-self.clip, self.clip)
        return x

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
                # Pooled moments are identical across envs, enabling cross-num_envs eval reloads.
                target[...] = arr[0]
            else:
                raise ValueError(f"incompatible shape for obs_norm.{key}: {arr.shape} vs {target.shape}")


def _init_augmented_mu(d_out: int, d_in: int, gain: float) -> torch.Tensor:
    mu = torch.zeros((d_out, d_in + 1), dtype=torch.float32)
    nn.init.orthogonal_(mu[:, :-1], gain=gain)
    return mu


class PerceptronActor(nn.Module):
    """3-layer augmented Tanh MLP with per-perceptron weight noise scale sigma.

    Layers use augmented weights ``mu_l`` of shape ``(d_out, d_in + 1)`` acting
    on ``h_aug_{l-1} = [h_{l-1}, 1]``. ``mu_1, mu_2, mu_3`` are updated only by
    the detached closed-form per-layer natural gradient solver — never via
    actor autograd backprop.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dim: int = 64,
        init_sigma_hidden: float = 0.25,
        init_sigma_out: float = 0.50,
        action_low: np.ndarray | None = None,
        action_high: np.ndarray | None = None,
        obs_clip: float = 10.0,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_perceptrons = 2 * self.hidden_dim + self.act_dim
        self.obs_clip = float(obs_clip)
        self.layer_dims = (self.hidden_dim, self.hidden_dim, self.act_dim)
        self.layer_in_dims = (self.obs_dim + 1, self.hidden_dim + 1, self.hidden_dim + 1)
        self.layer_slices = (
            slice(0, self.hidden_dim),
            slice(self.hidden_dim, 2 * self.hidden_dim),
            slice(2 * self.hidden_dim, self.num_perceptrons),
        )

        self.mu_1 = nn.Parameter(_init_augmented_mu(self.hidden_dim, self.obs_dim, math.sqrt(2.0)))
        self.mu_2 = nn.Parameter(_init_augmented_mu(self.hidden_dim, self.hidden_dim, math.sqrt(2.0)))
        self.mu_3 = nn.Parameter(_init_augmented_mu(self.act_dim, self.hidden_dim, 0.01))

        init_log_sigma = torch.empty(self.num_perceptrons, dtype=torch.float32)
        init_log_sigma[: 2 * self.hidden_dim].fill_(math.log(init_sigma_hidden))
        init_log_sigma[2 * self.hidden_dim :].fill_(math.log(init_sigma_out))
        self.log_sigma = nn.Parameter(init_log_sigma)

        low = (
            np.full(self.act_dim, -1.0, dtype=np.float32)
            if action_low is None
            else np.asarray(action_low, dtype=np.float32)
        )
        high = (
            np.full(self.act_dim, 1.0, dtype=np.float32)
            if action_high is None
            else np.asarray(action_high, dtype=np.float32)
        )
        self.register_buffer("action_scale", torch.as_tensor(0.5 * (high - low), dtype=torch.float32))
        self.register_buffer("action_bias", torch.as_tensor(0.5 * (high + low), dtype=torch.float32))

    @property
    def mus(self) -> tuple[nn.Parameter, nn.Parameter, nn.Parameter]:
        return (self.mu_1, self.mu_2, self.mu_3)

    @property
    def sigma(self) -> torch.Tensor:
        return self.log_sigma.exp()

    @torch.no_grad()
    def act_mean(
        self, raw_obs: torch.Tensor, obs_mean: torch.Tensor, obs_std: torch.Tensor
    ) -> torch.Tensor:
        """Deterministic mean-policy action from raw observations (for evaluation)."""
        x = ((raw_obs - obs_mean) / obs_std).clamp(-self.obs_clip, self.obs_clip)
        u3 = self.forward_mean_detached(x)["u_bars"][2]
        return torch.tanh(u3) * self.action_scale + self.action_bias

    @torch.no_grad()
    def forward_mean_detached(self, x: torch.Tensor) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...]]:
        """Mean-policy forward pass, completely detached from actor autograd."""
        n = x.shape[0]
        ones = torch.ones((n, 1), device=x.device, dtype=x.dtype)
        h0_aug = torch.cat([x, ones], dim=-1)
        u1 = F.linear(h0_aug, self.mu_1)
        h1 = torch.tanh(u1)
        h1_aug = torch.cat([h1, ones], dim=-1)
        u2 = F.linear(h1_aug, self.mu_2)
        h2 = torch.tanh(u2)
        h2_aug = torch.cat([h2, ones], dim=-1)
        u3 = F.linear(h2_aug, self.mu_3)

        r0 = h0_aug.square().mean(dim=-1, keepdim=True).sqrt()
        r1 = h1_aug.square().mean(dim=-1, keepdim=True).sqrt()
        r2 = h2_aug.square().mean(dim=-1, keepdim=True).sqrt()
        h_dim, a_dim = self.hidden_dim, self.act_dim
        r_prev = torch.cat([r0.expand(n, h_dim), r1.expand(n, h_dim), r2.expand(n, a_dim)], dim=-1)
        sigma_det = self.log_sigma.detach().exp()
        var_u = (sigma_det * r_prev).square().clamp_min(VAR_U_MIN)
        scale_u = var_u.sqrt()
        return {
            "h_augs": (h0_aug, h1_aug, h2_aug),
            "h_acts": (h1, h2),
            "u_bars": (u1, u2, u3),
            "r_layers": (r0, r1, r2),
            "r_prev": r_prev,
            "var_u": var_u,
            "scale_u": scale_u,
            "sigma": sigma_det,
        }

    @staticmethod
    @torch.no_grad()
    def compute_local_perturbations_from_weights(
        raw_obs: torch.Tensor,
        u_exec: torch.Tensor,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
        mu_1: torch.Tensor,
        mu_2: torch.Tensor,
        mu_3: torch.Tensor,
        sigma_beh: torch.Tensor,
        hidden_dim: int,
        act_dim: int,
        obs_clip: float = 10.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(x, delta_u, var_u_beh, scale_u_beh, delta_u_norm)`` under live ``mu`` and exact ``sigma_beh``.

        Uses executed hidden activations ``tanh(u_1)`` and ``tanh(u_2)`` so that
        ``delta_u_l = u_l - mu_l @ h_aug_{l-1} = (W_{e,l} - mu_l) @ h_aug_{l-1}``
        is the exact local exogenous perturbation of every layer, while
        ``var_u_beh = (sigma_beh * r_prev)^2`` tracks each replay slot's exact
        behavior variance independently of off-policy ``sigma_live`` drift.
        """
        x = ((raw_obs - obs_mean) / obs_std).clamp(-obs_clip, obs_clip)
        b = x.shape[0]
        ones = torch.ones((b, 1), device=x.device, dtype=x.dtype)
        u1 = u_exec[:, :hidden_dim]
        u2 = u_exec[:, hidden_dim : 2 * hidden_dim]
        u3 = u_exec[:, 2 * hidden_dim :]

        h0_aug = torch.cat([x, ones], dim=-1)
        h1_aug = torch.cat([torch.tanh(u1), ones], dim=-1)
        h2_aug = torch.cat([torch.tanh(u2), ones], dim=-1)

        du1 = u1 - F.linear(h0_aug, mu_1)
        du2 = u2 - F.linear(h1_aug, mu_2)
        du3 = u3 - F.linear(h2_aug, mu_3)
        delta_u = torch.cat([du1, du2, du3], dim=-1)

        r0 = h0_aug.square().mean(dim=-1, keepdim=True).sqrt()
        r1 = h1_aug.square().mean(dim=-1, keepdim=True).sqrt()
        r2 = h2_aug.square().mean(dim=-1, keepdim=True).sqrt()
        r_prev = torch.cat(
            [r0.expand(b, hidden_dim), r1.expand(b, hidden_dim), r2.expand(b, act_dim)],
            dim=-1,
        )
        var_u_beh = (sigma_beh * r_prev).square().clamp_min(VAR_U_MIN)
        scale_u_beh = var_u_beh.sqrt()
        delta_u_norm = delta_u / scale_u_beh
        return x, delta_u, var_u_beh, scale_u_beh, delta_u_norm

    @torch.no_grad()
    def compute_local_perturbations(
        self,
        raw_obs: torch.Tensor,
        u_exec: torch.Tensor,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
        sigma_beh: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sig = self.log_sigma.detach().exp() if sigma_beh is None else sigma_beh
        return self.compute_local_perturbations_from_weights(
            raw_obs,
            u_exec,
            obs_mean,
            obs_std,
            self.mu_1.detach(),
            self.mu_2.detach(),
            self.mu_3.detach(),
            sig,
            self.hidden_dim,
            self.act_dim,
            self.obs_clip,
        )

    @torch.no_grad()
    def compute_chain_rule_credit(
        self, g_3: torch.Tensor, h_1: torch.Tensor, h_2: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Diagnostic-only analytic chain-rule propagation of ``g_3`` through ``mu_3, mu_2``."""
        w3 = self.mu_3[:, :-1]
        w2 = self.mu_2[:, :-1]
        g2_chain = (g_3 @ w3) * (1.0 - h_2.square())
        g1_chain = (g2_chain @ w2) * (1.0 - h_1.square())
        return g1_chain, g2_chain


class TrajectoryWeightRolloutEngine:
    """Fast preallocated NumPy host rollout engine with per-episode sampled weights.

    Zero per-step GPU synchronization. Each parallel environment ``e`` holds a
    persistent Gaussian weight draw ``eps_e`` for the duration of its episode
    (redrawn only on reset, optionally paired antithetically as ``(+eps, -eps)``).
    """

    def __init__(
        self,
        actor: PerceptronActor,
        num_envs: int,
        seed: int = 1,
        antithetic_episodes: bool = True,
        obs_clip: float = 10.0,
    ):
        self.num_envs = int(num_envs)
        self.obs_dim = actor.obs_dim
        self.hidden_dim = actor.hidden_dim
        self.act_dim = actor.act_dim
        self.num_perceptrons = actor.num_perceptrons
        self.antithetic_episodes = bool(antithetic_episodes)
        self.obs_clip = float(obs_clip)
        self.rng = np.random.default_rng(int(seed) + 10_007)

        self._mu_shapes = (
            (self.hidden_dim, self.obs_dim + 1),
            (self.hidden_dim, self.hidden_dim + 1),
            (self.act_dim, self.hidden_dim + 1),
        )
        self._inv_sqrt_in = (
            np.float32(1.0 / math.sqrt(self.obs_dim + 1)),
            np.float32(1.0 / math.sqrt(self.hidden_dim + 1)),
            np.float32(1.0 / math.sqrt(self.hidden_dim + 1)),
        )
        self.mu = [np.zeros(s, dtype=np.float32) for s in self._mu_shapes]
        self.sigma = [
            np.ones(self.hidden_dim, dtype=np.float32),
            np.ones(self.hidden_dim, dtype=np.float32),
            np.ones(self.act_dim, dtype=np.float32),
        ]
        self.action_scale = actor.action_scale.detach().cpu().numpy().astype(np.float32, copy=True)
        self.action_bias = actor.action_bias.detach().cpu().numpy().astype(np.float32, copy=True)
        self._unit_actions = bool(
            np.allclose(self.action_scale, 1.0) and np.allclose(self.action_bias, 0.0)
        )

        self.eps = [np.zeros((self.num_envs,) + s, dtype=np.float32) for s in self._mu_shapes]
        self.W = [np.zeros((self.num_envs,) + s, dtype=np.float32) for s in self._mu_shapes]
        self._pending_eps: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

        self.obs_mean = np.zeros(self.obs_dim, dtype=np.float32)
        self.obs_std = np.ones(self.obs_dim, dtype=np.float32)

        # Preallocated scratch buffers for zero-allocation stepping
        self._x_scratch = np.empty((self.num_envs, self.obs_dim), dtype=np.float32)
        self._h0_aug = np.ones((self.num_envs, self.obs_dim + 1), dtype=np.float32)
        self._h1_aug = np.ones((self.num_envs, self.hidden_dim + 1), dtype=np.float32)
        self._h2_aug = np.ones((self.num_envs, self.hidden_dim + 1), dtype=np.float32)
        self._u1 = np.empty((self.num_envs, self.hidden_dim, 1), dtype=np.float32)
        self._u2 = np.empty((self.num_envs, self.hidden_dim, 1), dtype=np.float32)
        self._u3 = np.empty((self.num_envs, self.act_dim, 1), dtype=np.float32)
        self._action_buf = np.empty((self.num_envs, self.act_dim), dtype=np.float32)
        self._u_exec_buf = np.empty((self.num_envs, self.num_perceptrons), dtype=np.float32)
        self._u_next_buf = np.empty((self.num_envs, self.num_perceptrons), dtype=np.float32)

        self.sync_from_actor(actor, recompute_weights=False)
        self.reset_all_weights()

    def set_obs_frame(self, obs_mean: np.ndarray, obs_std: np.ndarray) -> None:
        self.obs_mean[...] = np.asarray(obs_mean, dtype=np.float32)
        self.obs_std[...] = np.asarray(obs_std, dtype=np.float32)

    def sync_from_actor(self, actor: PerceptronActor, *, recompute_weights: bool = True) -> None:
        """Copy live ``(mu, sigma)`` from GPU actor to host; refresh ``W_e`` keeping active ``eps_e``."""
        with torch.no_grad():
            for l, mu_param in enumerate(actor.mus):
                self.mu[l][...] = mu_param.detach().cpu().numpy()
            sig_np = actor.log_sigma.detach().exp().cpu().numpy()
            for l, sl in enumerate(actor.layer_slices):
                self.sigma[l][...] = sig_np[sl]
        if recompute_weights:
            self._recompute_all_weights()

    def _recompute_all_weights(self) -> None:
        for l in range(3):
            scale = (self.sigma[l] * self._inv_sqrt_in[l])[None, :, None]
            np.multiply(self.eps[l], scale, out=self.W[l])
            self.W[l] += self.mu[l][None, :, :]

    def _recompute_env_weight(self, env_idx: int) -> None:
        for l in range(3):
            scale = (self.sigma[l] * self._inv_sqrt_in[l])[:, None]
            self.W[l][env_idx] = self.mu[l] + scale * self.eps[l][env_idx]

    def _draw_one_eps(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.antithetic_episodes and self._pending_eps is not None:
            eps = self._pending_eps
            self._pending_eps = None
            return eps
        e0 = self.rng.standard_normal(self._mu_shapes[0]).astype(np.float32)
        e1 = self.rng.standard_normal(self._mu_shapes[1]).astype(np.float32)
        e2 = self.rng.standard_normal(self._mu_shapes[2]).astype(np.float32)
        if self.antithetic_episodes:
            self._pending_eps = (-e0, -e1, -e2)
        return (e0, e1, e2)

    def reset_all_weights(self) -> None:
        """Draw fresh episode weights for all envs (paired antithetically if enabled)."""
        self._pending_eps = None
        for i in range(self.num_envs):
            e0, e1, e2 = self._draw_one_eps()
            self.eps[0][i] = e0
            self.eps[1][i] = e1
            self.eps[2][i] = e2
        self._recompute_all_weights()

    def redraw_envs(self, env_indices) -> None:
        """Redraw ``eps_e`` and ``W_e`` strictly for environments that just finished an episode."""
        for idx in env_indices:
            i = int(idx)
            e0, e1, e2 = self._draw_one_eps()
            self.eps[0][i] = e0
            self.eps[1][i] = e1
            self.eps[2][i] = e2
            self._recompute_env_weight(i)

    def _normalize_into_h0(self, raw_obs: np.ndarray) -> None:
        raw_f32 = np.asarray(raw_obs, dtype=np.float32)
        np.subtract(raw_f32, self.obs_mean, out=self._x_scratch)
        np.divide(self._x_scratch, self.obs_std, out=self._x_scratch)
        ufunc_clip(self._x_scratch, -self.obs_clip, self.obs_clip, out=self._h0_aug[:, :-1])

    def _forward_h0(self, out_u: np.ndarray) -> np.ndarray:
        np.matmul(self.W[0], self._h0_aug[:, :, None], out=self._u1)
        u1 = self._u1[:, :, 0]
        np.tanh(u1, out=self._h1_aug[:, :-1])

        np.matmul(self.W[1], self._h1_aug[:, :, None], out=self._u2)
        u2 = self._u2[:, :, 0]
        np.tanh(u2, out=self._h2_aug[:, :-1])

        np.matmul(self.W[2], self._h2_aug[:, :, None], out=self._u3)
        u3 = self._u3[:, :, 0]

        h = self.hidden_dim
        out_u[:, :h] = u1
        out_u[:, h : 2 * h] = u2
        out_u[:, 2 * h :] = u3
        return u3

    def action_from_u(self, u_all: np.ndarray) -> np.ndarray:
        """Map pre-activations ``u_all`` to clipped environment actions (zero allocations)."""
        u3 = u_all[:, 2 * self.hidden_dim :]
        np.tanh(u3, out=self._action_buf)
        if not self._unit_actions:
            self._action_buf *= self.action_scale
            self._action_buf += self.action_bias
        return self._action_buf

    def act_normalized(self, x_norm: np.ndarray) -> np.ndarray:
        """Action from already-normalized observations (used during phase warmup)."""
        self._h0_aug[:, :-1] = np.asarray(x_norm, dtype=np.float32)
        self._forward_h0(self._u_exec_buf)
        return self.action_from_u(self._u_exec_buf)

    def forward_step(self, raw_obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute ``(action, u_exec)`` from raw observations using current start-of-rollout frame."""
        self._normalize_into_h0(raw_obs)
        self._forward_h0(self._u_exec_buf)
        return self.action_from_u(self._u_exec_buf), self._u_exec_buf

    def compute_preactivations(
        self, raw_obs: np.ndarray, out_u: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute ``u = concat(u_1, u_2, u_3)`` on ``raw_obs`` using current ``W_e``."""
        target = self._u_next_buf if out_u is None else out_u
        self._normalize_into_h0(raw_obs)
        self._forward_h0(target)
        return target

    def compute_preactivations_rows(
        self, raw_obs: np.ndarray, env_indices, out_u: np.ndarray
    ) -> None:
        """Update ``out_u[i]`` strictly for the specified ``env_indices`` using current ``W_e[i]``."""
        h = self.hidden_dim
        for idx in env_indices:
            i = int(idx)
            x_i = (np.asarray(raw_obs[i], dtype=np.float32) - self.obs_mean) / self.obs_std
            ufunc_clip(x_i, -self.obs_clip, self.obs_clip, out=self._h0_aug[i, :-1])
            u1 = self.W[0][i] @ self._h0_aug[i]
            np.tanh(u1, out=self._h1_aug[i, :-1])
            u2 = self.W[1][i] @ self._h1_aug[i]
            np.tanh(u2, out=self._h2_aug[i, :-1])
            u3 = self.W[2][i] @ self._h2_aug[i]
            out_u[i, :h] = u1
            out_u[i, h : 2 * h] = u2
            out_u[i, 2 * h :] = u3


class TrajectoryReplayBuffer:
    """GPU ring buffer of the last ``history_span`` rollouts with exact per-slot ``sigma_beh``."""

    def __init__(
        self,
        history_span: int,
        rollout_size: int,
        obs_dim: int,
        num_perceptrons: int,
        device: torch.device,
        *,
        use_lap: bool = True,
        lap_alpha: float = 0.4,
        lap_min_priority: float = 1.0,
        recency_decay: float = 0.7071,
    ):
        if history_span <= 0 or rollout_size <= 0:
            raise ValueError("history_span and rollout_size must be positive")
        if not (0.0 < recency_decay <= 1.0):
            raise ValueError("recency_decay must be in (0, 1]")
        self.history_span = int(history_span)
        self.rollout_size = int(rollout_size)
        self.capacity = self.history_span * self.rollout_size
        self.obs_dim = int(obs_dim)
        self.num_perceptrons = int(num_perceptrons)
        self.device = torch.device(device)
        self.use_lap = bool(use_lap)
        self.lap_alpha = float(lap_alpha)
        self.lap_min_priority = float(lap_min_priority)
        self._min_p = float(self.lap_min_priority**self.lap_alpha)
        self.recency_decay = float(recency_decay)

        self.raw_obs = torch.empty((self.capacity, self.obs_dim), dtype=torch.float32, device=self.device)
        self.raw_next = torch.empty((self.capacity, self.obs_dim), dtype=torch.float32, device=self.device)
        self.u_exec = torch.empty((self.capacity, self.num_perceptrons), dtype=torch.float32, device=self.device)
        self.u_next = torch.empty((self.capacity, self.num_perceptrons), dtype=torch.float32, device=self.device)
        self.rew = torch.empty((self.capacity,), dtype=torch.float32, device=self.device)
        self.term = torch.empty((self.capacity,), dtype=torch.float32, device=self.device)
        self.trunc = torch.empty((self.capacity,), dtype=torch.float32, device=self.device)

        # Exact behavior sigma per rollout slot (~4 KB total; zero extra per-transition memory).
        self.slot_sigma = torch.ones(
            (self.history_span, self.num_perceptrons), dtype=torch.float32, device=self.device
        )

        self.priorities = torch.full((self.capacity,), self._min_p, dtype=torch.float32, device=self.device)
        self.slot_weights = torch.ones((self.capacity,), dtype=torch.float32, device=self.device)
        self._slot_generations = np.full(self.history_span, -1, dtype=np.int64)
        self.max_priority = torch.tensor(self._min_p, dtype=torch.float32, device=self.device)

        self.size = 0
        self.num_slots_filled = 0
        self.write_slot = 0
        self.generation = 0

    @torch.no_grad()
    def add_rollout(
        self,
        raw_obs: torch.Tensor,
        raw_next: torch.Tensor,
        u_exec: torch.Tensor,
        u_next: torch.Tensor,
        rew: torch.Tensor,
        term: torch.Tensor,
        trunc: torch.Tensor,
        sigma_beh: torch.Tensor,
    ) -> None:
        b = self.rollout_size
        flat_obs = raw_obs.reshape(b, self.obs_dim)
        flat_next = raw_next.reshape(b, self.obs_dim)
        flat_u = u_exec.reshape(b, self.num_perceptrons)
        flat_un = u_next.reshape(b, self.num_perceptrons)
        flat_r = rew.reshape(b)
        flat_term = term.reshape(b)
        flat_trunc = trunc.reshape(b)

        slot = self.write_slot
        start = slot * b
        end = start + b

        # Evict the outgoing slot BEFORE refreshing max_priority so an evicted outlier
        # never permanently inflates incoming rollouts.
        if self.use_lap:
            if self.num_slots_filled == self.history_span:
                if self.history_span == 1:
                    self.max_priority.fill_(self._min_p)
                else:
                    self.priorities[start:end].zero_()
                    self.max_priority.copy_(self.priorities[: self.size].max().clamp_min(self._min_p))
            elif self.size > 0:
                self.max_priority.copy_(self.priorities[: self.size].max().clamp_min(self._min_p))
            else:
                self.max_priority.fill_(self._min_p)

        self.raw_obs[start:end].copy_(flat_obs)
        self.raw_next[start:end].copy_(flat_next)
        self.u_exec[start:end].copy_(flat_u)
        self.u_next[start:end].copy_(flat_un)
        self.rew[start:end].copy_(flat_r)
        self.term[start:end].copy_(flat_term)
        self.trunc[start:end].copy_(flat_trunc)
        self.slot_sigma[slot].copy_(sigma_beh.detach().reshape(self.num_perceptrons))
        self.priorities[start:end].copy_(self.max_priority.expand(b))

        self._slot_generations[slot] = self.generation
        self.generation += 1
        self.write_slot = (slot + 1) % self.history_span
        self.num_slots_filled = min(self.history_span, self.num_slots_filled + 1)
        self.size = self.num_slots_filled * b

        if self.recency_decay < 1.0:
            latest_gen = self.generation - 1
            for s in range(self.num_slots_filled):
                age = int(latest_gen - self._slot_generations[s])
                self.slot_weights[s * b : (s + 1) * b].fill_(self.recency_decay**age)

    @torch.no_grad()
    def sample_indices(self, batch_size: int) -> torch.Tensor:
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty replay buffer")
        if not self.use_lap and self.recency_decay == 1.0:
            return torch.randint(0, self.size, (batch_size,), device=self.device)
        if self.use_lap and self.recency_decay < 1.0:
            weights = self.priorities[: self.size] * self.slot_weights[: self.size]
        elif self.use_lap:
            weights = self.priorities[: self.size]
        else:
            weights = self.slot_weights[: self.size]
        # FP64 prefix sum prevents float32 precision loss on trailing weights over 65k entries.
        cdf = weights.cumsum(dim=0, dtype=torch.float64)
        u = torch.rand((batch_size,), device=self.device, dtype=torch.float64) * cdf[-1]
        return torch.searchsorted(cdf, u, right=True).clamp_(0, self.size - 1)

    @torch.no_grad()
    def gather(self, indices: torch.Tensor) -> tuple[torch.Tensor, ...]:
        slot_idx = torch.div(indices, self.rollout_size, rounding_mode="floor")
        return (
            self.raw_obs.index_select(0, indices),
            self.raw_next.index_select(0, indices),
            self.u_exec.index_select(0, indices),
            self.u_next.index_select(0, indices),
            self.rew.index_select(0, indices),
            self.term.index_select(0, indices),
            self.trunc.index_select(0, indices),
            self.slot_sigma.index_select(0, slot_idx),
        )

    @torch.no_grad()
    def update_priorities(self, indices: torch.Tensor, abs_td_err: torch.Tensor) -> None:
        if not self.use_lap:
            return
        new_p = abs_td_err.detach().clamp_min(self.lap_min_priority).pow(self.lap_alpha)
        self.priorities.scatter_reduce_(0, indices, new_p, reduce="amax", include_self=False)
        self.max_priority.copy_(torch.maximum(self.max_priority, new_p.max()))


class PerceptronAdvantageCriticV3(nn.Module):
    """Singularity-free raw-unit quadratic + rank-16 PSD covariance critic (ZERO ensemble).

    Decomposition in raw ``delta_u`` units (NO ``du / sigma`` division in ``H_raw``):
        ``Q(x, du, var_u_beh) = V(z_s) + <g_lin(z_s), du> + q_quad(z_s, du, var_u_beh) [+ q_odd]``
    where:
    - ``H_raw(z_s) = diag(c_raw) + L_raw^T L_raw`` has raw units ``[Return / u^2]``
      and strictly PSD diagonal ``h_raw_diag = c_raw + sum_r L_raw[r]^2 > 0``.
    - ``q_quad = -0.5 * (du^T H_raw du - <h_raw_diag, var_u_beh>)`` satisfies
      ``E_{du ~ N(0, diag(var_u_beh))}[q_quad] === 0`` identically on every
      replay slot regardless of off-policy ``sigma_live`` drift.
    - ``z_su = Enc_su(z_s, 4 * tanh(du / (4 * scale_u_beh)))`` is always trained
      by ``L_zs + L_du``, feeding dense self-supervised covariance gradients into
      the shared state encoder ``Enc_s``.
    - ``use_q_odd=False`` (default) yields zero-noise analytic actor gradients
      ``g_u = g_lin(z_s)`` in one forward pass and exact Newton step-size
      auto-braking; ``use_q_odd=True`` adds a bounded odd interaction residual.
    """

    def __init__(
        self,
        obs_dim: int,
        num_perceptrons: int,
        zs_dim: int = 256,
        zsu_dim: int = 256,
        hidden_dim: int = 256,
        curv_rank: int = 16,
        use_q_odd: bool = False,
    ):
        super().__init__()
        if curv_rank < 0:
            raise ValueError("curv_rank must be nonnegative")
        self.obs_dim = int(obs_dim)
        self.num_perceptrons = int(num_perceptrons)
        self.zs_dim = int(zs_dim)
        self.zsu_dim = int(zsu_dim)
        self.hidden_dim = int(hidden_dim)
        self.curv_rank = int(curv_rank)
        self.use_q_odd = bool(use_q_odd)
        self._inv_sqrt_curv_rank = 1.0 / math.sqrt(self.curv_rank) if self.curv_rank > 0 else 0.0

        # State encoder Enc_s(x): 3-layer MLP with ELU + AvgL1Norm
        self.zs1 = nn.Linear(self.obs_dim, self.zs_dim)
        self.zs2 = nn.Linear(self.zs_dim, self.zs_dim)
        self.zs3 = nn.Linear(self.zs_dim, self.zs_dim)

        # Perturbation-state encoder Enc_su([z_s, du_beh_norm_clamped]): 2-layer ELU + AvgL1Norm
        self.zsu1 = nn.Linear(self.zs_dim + self.num_perceptrons, self.zsu_dim)
        self.zsu2 = nn.Linear(self.zsu_dim, self.zsu_dim)

        # State value V(z_s) and linear per-perceptron advantage slope g_lin(z_s): 2-layer ELU + AvgL1Norm
        self.v1 = nn.Linear(self.zs_dim, self.hidden_dim)
        self.v2 = nn.Linear(self.hidden_dim, 1)
        self.g1 = nn.Linear(self.zs_dim, self.hidden_dim)
        self.g2 = nn.Linear(self.hidden_dim, self.num_perceptrons)

        # Raw-unit PSD curvature/covariance head H_raw(z_s) = diag(c_raw) + L_raw^T L_raw
        self.curv_fc1 = nn.Linear(self.zs_dim, self.hidden_dim)
        self.head_c_raw = nn.Linear(self.hidden_dim, self.num_perceptrons)
        nn.init.orthogonal_(self.head_c_raw.weight, gain=0.05)
        nn.init.constant_(self.head_c_raw.bias, -5.0)

        if self.curv_rank > 0:
            self.head_L_raw = nn.Linear(self.hidden_dim, self.curv_rank * self.num_perceptrons)
            nn.init.normal_(self.head_L_raw.weight, mean=0.0, std=0.02 / math.sqrt(self.hidden_dim))
            nn.init.zeros_(self.head_L_raw.bias)
        else:
            self.head_L_raw = None

        # Optional smooth-clamped odd nonlinear interaction residual q_odd(x, u_c)
        if self.use_q_odd:
            self.q1: nn.Linear | None = nn.Linear(self.obs_dim + self.num_perceptrons, self.hidden_dim)
            self.q2: nn.Linear | None = nn.Linear(
                self.hidden_dim + self.zsu_dim + self.zs_dim, self.hidden_dim
            )
            self.q3: nn.Linear | None = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.q4: nn.Linear | None = nn.Linear(self.hidden_dim, 1)
        else:
            self.q1 = None
            self.q2 = None
            self.q3 = None
            self.q4 = None

        # Auxiliary covariance-aligned predictive heads (fed z_su_pos)
        self.head_zs_next = nn.Linear(self.zsu_dim, self.zs_dim)
        self.head_du_next_1 = nn.Linear(self.zsu_dim + self.zs_dim, self.hidden_dim)
        self.head_du_next_2 = nn.Linear(self.hidden_dim, self.num_perceptrons)

    def encode_state(self, x: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.zs1(x))
        h = F.elu(self.zs2(h))
        return avg_l1_norm(self.zs3(h))

    def encode_perturbation(self, z_s: torch.Tensor, du_clamped: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.zsu1(torch.cat([z_s, du_clamped], dim=-1)))
        return avg_l1_norm(self.zsu2(h))

    def _q_nl_raw(
        self,
        x: torch.Tensor,
        du_clamped: torch.Tensor,
        z_su: torch.Tensor,
        z_s: torch.Tensor,
    ) -> torch.Tensor:
        assert self.q1 is not None and self.q2 is not None and self.q3 is not None and self.q4 is not None
        h = avg_l1_norm(self.q1(torch.cat([x, du_clamped], dim=-1)))
        h = F.elu(self.q2(torch.cat([h, z_su, z_s], dim=-1)))
        h = F.elu(self.q3(h))
        return self.q4(h).squeeze(-1)

    def value_and_slope(self, z_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.v2(F.elu(avg_l1_norm(self.v1(z_s)))).squeeze(-1)
        g_lin = self.g2(F.elu(avg_l1_norm(self.g1(z_s))))
        return v, g_lin

    def curvature_params(
        self, z_s: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Predict strictly PSD raw-unit curvature factors ``(c_raw, L_raw, h_raw_diag)``."""
        h_curv = F.elu(self.curv_fc1(z_s))
        c_raw = F.softplus(self.head_c_raw(h_curv))
        if self.head_L_raw is not None:
            b = z_s.shape[0]
            l_raw = (
                self.head_L_raw(h_curv).view(b, self.curv_rank, self.num_perceptrons)
                * self._inv_sqrt_curv_rank
            )
            h_raw_diag = c_raw + l_raw.square().sum(dim=1)
        else:
            l_raw = None
            h_raw_diag = c_raw
        return c_raw, l_raw, h_raw_diag

    @staticmethod
    def _eval_quad(
        delta_u: torch.Tensor,
        c_raw: torch.Tensor,
        l_raw: torch.Tensor | None,
    ) -> torch.Tensor:
        quad = (c_raw * delta_u.square()).sum(dim=-1)
        if l_raw is not None:
            l_du = torch.einsum("brm,bm->br", l_raw, delta_u)
            quad = quad + l_du.square().sum(dim=-1)
        return quad

    def state_value(self, x: torch.Tensor) -> torch.Tensor:
        z_s = self.encode_state(x)
        return self.v2(F.elu(avg_l1_norm(self.v1(z_s)))).squeeze(-1)

    def forward_full(
        self,
        x: torch.Tensor,
        delta_u: torch.Tensor,
        var_u_beh: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Full structured forward returning ``(q, v, g_lin, q_odd, q_quad, h_raw_diag, z_s, z_su_pos)``."""
        scale_u_beh = var_u_beh.clamp_min(VAR_U_MIN).sqrt()
        du_clamped = smooth_clamp_du_norm(delta_u, scale_u_beh)

        z_s = self.encode_state(x)
        v, g_lin = self.value_and_slope(z_s)
        c_raw, l_raw, h_raw_diag = self.curvature_params(z_s)

        quad = self._eval_quad(delta_u, c_raw, l_raw)
        q_quad = -0.5 * (quad - (h_raw_diag * var_u_beh).sum(dim=-1))

        if self.use_q_odd:
            b = x.shape[0]
            z_s_2 = torch.cat([z_s, z_s], dim=0)
            x_2 = torch.cat([x, x], dim=0)
            du_c_2 = torch.cat([du_clamped, -du_clamped], dim=0)
            z_su_2 = self.encode_perturbation(z_s_2, du_c_2)
            q_nl_2 = self._q_nl_raw(x_2, du_c_2, z_su_2, z_s_2)
            z_su_pos = z_su_2[:b]
            q_odd = 0.5 * (q_nl_2[:b] - q_nl_2[b:])
            q = v + (g_lin * delta_u).sum(dim=-1) + q_odd + q_quad
        else:
            z_su_pos = self.encode_perturbation(z_s, du_clamped)
            q_odd = torch.zeros_like(v)
            q = v + (g_lin * delta_u).sum(dim=-1) + q_quad

        return q, v, g_lin, q_odd, q_quad, h_raw_diag, z_s, z_su_pos

    def q_value(
        self, x: torch.Tensor, delta_u: torch.Tensor, var_u_beh: torch.Tensor
    ) -> torch.Tensor:
        if not self.use_q_odd:
            z_s = self.encode_state(x)
            v, g_lin = self.value_and_slope(z_s)
            c_raw, l_raw, h_raw_diag = self.curvature_params(z_s)
            quad = self._eval_quad(delta_u, c_raw, l_raw)
            q_quad = -0.5 * (quad - (h_raw_diag * var_u_beh).sum(dim=-1))
            return v + (g_lin * delta_u).sum(dim=-1) + q_quad
        q, _, _, _, _, _, _, _ = self.forward_full(x, delta_u, var_u_beh)
        return q

    def predict_aux(
        self, z_su_pos: torch.Tensor, z_s_next_sg: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hat_zs_next = self.head_zs_next(z_su_pos)
        hat_du_next_norm = self.head_du_next_2(
            F.elu(self.head_du_next_1(torch.cat([z_su_pos, z_s_next_sg], dim=-1)))
        )
        return hat_zs_next, hat_du_next_norm

    @torch.no_grad()
    def encode_state_cache(self, x: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        """Precompute state-only projections and raw curvature factors once per actor batch."""
        z_s = self.encode_state(x)
        v, g_lin = self.value_and_slope(z_s)
        c_raw, l_raw, h_raw_diag = self.curvature_params(z_s)

        if self.use_q_odd:
            assert self.q1 is not None and self.q2 is not None
            zsu1_s_bias = F.linear(z_s, self.zsu1.weight[:, : self.zs_dim], self.zsu1.bias)
            q1_x_bias = F.linear(x, self.q1.weight[:, : self.obs_dim], self.q1.bias)
            hz_dim = self.hidden_dim + self.zsu_dim
            q2_zs_bias = F.linear(z_s, self.q2.weight[:, hz_dim:], self.q2.bias)
        else:
            zsu1_s_bias = None
            q1_x_bias = None
            q2_zs_bias = None

        return v, g_lin, c_raw, l_raw, h_raw_diag, zsu1_s_bias, q1_x_bias, q2_zs_bias

    def h_raw_diag_from_state_cache(
        self, state_cache: tuple[torch.Tensor | None, ...]
    ) -> torch.Tensor:
        """Extract precomputed raw per-state diagonal curvature ``h_raw_diag`` ``(N, M)``."""
        h_raw_diag = state_cache[4]
        assert h_raw_diag is not None
        return h_raw_diag

    def eval_quad_from_state_cache(
        self, delta_u: torch.Tensor, state_cache: tuple[torch.Tensor | None, ...]
    ) -> torch.Tensor:
        """Evaluate raw quadratic form ``du^T H_raw(z_s) du`` using cached ``(c_raw, L_raw)``."""
        c_raw = state_cache[2]
        l_raw = state_cache[3]
        assert c_raw is not None
        return self._eval_quad(delta_u, c_raw, l_raw)

    def q_odd_from_state_cache(
        self,
        delta_u: torch.Tensor,
        scale_u: torch.Tensor,
        state_cache: tuple[torch.Tensor | None, ...],
    ) -> torch.Tensor:
        """Evaluate smooth-clamped odd branch ``q_odd(x, u_c)`` reusing cached state terms."""
        if not self.use_q_odd:
            return torch.zeros((delta_u.shape[0],), device=delta_u.device, dtype=delta_u.dtype)
        zsu1_s_bias = state_cache[5]
        q1_x_bias = state_cache[6]
        q2_zs_bias = state_cache[7]
        assert (
            zsu1_s_bias is not None
            and q1_x_bias is not None
            and q2_zs_bias is not None
            and self.q1 is not None
            and self.q2 is not None
            and self.q3 is not None
            and self.q4 is not None
        )

        du_clamped = smooth_clamp_du_norm(delta_u, scale_u)
        b = delta_u.shape[0]

        zsu_du = F.linear(du_clamped, self.zsu1.weight[:, self.zs_dim :])
        zsu_pre_2 = torch.cat([zsu1_s_bias + zsu_du, zsu1_s_bias - zsu_du], dim=0)
        z_su_2 = avg_l1_norm(self.zsu2(F.elu(zsu_pre_2)))

        q1_du = F.linear(du_clamped, self.q1.weight[:, self.obs_dim :])
        h1_2 = avg_l1_norm(torch.cat([q1_x_bias + q1_du, q1_x_bias - q1_du], dim=0))

        hz_dim = self.hidden_dim + self.zsu_dim
        q2_zs_2 = torch.cat([q2_zs_bias, q2_zs_bias], dim=0)
        h2_2 = F.elu(
            F.linear(torch.cat([h1_2, z_su_2], dim=-1), self.q2.weight[:, :hz_dim]) + q2_zs_2
        )
        q_nl_2 = self.q4(F.elu(self.q3(h2_2))).squeeze(-1)
        return 0.5 * (q_nl_2[:b] - q_nl_2[b:])

    def q_quad_from_state_cache(
        self,
        delta_u: torch.Tensor,
        var_u: torch.Tensor,
        state_cache: tuple[torch.Tensor | None, ...],
    ) -> torch.Tensor:
        """Evaluate zero-mean raw-unit PSD quadratic branch ``q_quad(z_s, du, var_u)``."""
        h_raw_diag = self.h_raw_diag_from_state_cache(state_cache)
        quad = self.eval_quad_from_state_cache(delta_u, state_cache)
        return -0.5 * (quad - (h_raw_diag * var_u).sum(dim=-1))

    def q_from_state_cache(
        self,
        delta_u: torch.Tensor,
        var_u: torch.Tensor,
        state_cache: tuple[torch.Tensor | None, ...],
    ) -> torch.Tensor:
        """Evaluate full ``Q(x, delta_u, var_u)`` reusing cached state features."""
        v = state_cache[0]
        g_lin = state_cache[1]
        assert v is not None and g_lin is not None
        q_quad = self.q_quad_from_state_cache(delta_u, var_u, state_cache)
        if not self.use_q_odd:
            return v + (g_lin * delta_u).sum(dim=-1) + q_quad
        scale_u = var_u.clamp_min(VAR_U_MIN).sqrt()
        q_odd = self.q_odd_from_state_cache(delta_u, scale_u, state_cache)
        return v + (g_lin * delta_u).sum(dim=-1) + q_odd + q_quad


class CriticLearner:
    """Single-critic SARSA TD(0) + auxiliary dynamics/perturbation trainer.

    Uses exact per-slot ``sigma_beh`` from the replay batch so ``var_u_beh`` and
    ``scale_u_beh`` remain exact across off-policy ``sigma_live`` updates.
    Supports both pure eager execution and Inductor-compiled + CUDA-graph
    captured updates (zero ``.item()`` calls inside the update loop).
    """

    METRIC_NAMES = (
        "critic/td_loss",
        "critic/zs_next_loss",
        "critic/du_next_loss",
        "critic/du_next_r2",
        "critic/q_mean",
        "critic/v_mean",
        "critic/q_minus_v",
        "critic/q_odd_rms",
        "critic/q_quad_rms",
        "critic/g_lin_norm",
        "critic/h_raw_l1",
        "critic/h_raw_l2",
        "critic/h_raw_l3",
    )

    def __init__(
        self,
        critic: PerceptronAdvantageCriticV3,
        actor: PerceptronActor,
        args: Args,
        device: torch.device,
    ):
        self.critic = critic
        self.critic_target = copy.deepcopy(critic).to(device)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)
        self.args = args
        self.device = torch.device(device)
        self.obs_dim = actor.obs_dim
        self.hidden_dim = actor.hidden_dim
        self.act_dim = actor.act_dim
        self.obs_clip = float(args.obs_clip)
        self.num_perceptrons = actor.num_perceptrons

        self.optimizer = optim.Adam(
            self.critic.parameters(),
            lr=args.critic_lr,
            eps=1e-5,
            fused=(self.device.type == "cuda"),
        )
        self._critic_params = tuple(self.critic.parameters())
        self._target_params = tuple(self.critic_target.parameters())

        # Persistent device buffers read inside the critic graph and updated in place outside it.
        self.td_mse_ema = torch.tensor(1.0, dtype=torch.float32, device=self.device)
        self.td_ema_init = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        self.min_q = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        self.max_q = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        self._iter_obs_mean = torch.zeros((self.obs_dim,), dtype=torch.float32, device=self.device)
        self._iter_obs_std = torch.ones((self.obs_dim,), dtype=torch.float32, device=self.device)
        self._iter_mu_1 = torch.empty_like(actor.mu_1.detach(), device=self.device)
        self._iter_mu_2 = torch.empty_like(actor.mu_2.detach(), device=self.device)
        self._iter_mu_3 = torch.empty_like(actor.mu_3.detach(), device=self.device)
        self.total_critic_steps = 0

        self._raw_loss_fn = self._build_loss_fn()
        self._compiled_loss_fn = (
            graph_compile(self._raw_loss_fn)
            if (args.compile and not args.capture_update)
            else self._raw_loss_fn
        )
        self._captured: CudaGraphUpdate | None = None

    @property
    def sigma_td(self) -> torch.Tensor:
        return self.td_mse_ema.clamp_min(1e-8).sqrt()

    def _build_loss_fn(self):
        critic = self.critic
        critic_target = self.critic_target
        gamma = float(self.args.gamma)
        lap_min_priority = float(self.args.lap_min_priority)
        aux_zs_coef = float(self.args.aux_zs_coef)
        aux_du_coef = float(self.args.aux_du_coef)
        curv_l2_coef = float(self.args.curv_l2_coef)
        use_q_clamp = bool(self.args.use_q_clamp)
        hidden_dim = self.hidden_dim
        act_dim = self.act_dim
        obs_clip = self.obs_clip
        num_p = float(self.num_perceptrons)

        obs_mean = self._iter_obs_mean
        obs_std = self._iter_obs_std
        mu_1 = self._iter_mu_1
        mu_2 = self._iter_mu_2
        mu_3 = self._iter_mu_3
        min_q = self.min_q
        max_q = self.max_q

        def loss_fn(
            raw_obs: torch.Tensor,
            raw_next: torch.Tensor,
            u_exec: torch.Tensor,
            u_next: torch.Tensor,
            rew: torch.Tensor,
            term: torch.Tensor,
            trunc: torch.Tensor,
            sigma_beh: torch.Tensor,
        ):
            with torch.no_grad():
                x, du, var_u_beh, _, _ = PerceptronActor.compute_local_perturbations_from_weights(
                    raw_obs, u_exec, obs_mean, obs_std, mu_1, mu_2, mu_3, sigma_beh,
                    hidden_dim, act_dim, obs_clip,
                )
                x_next, du_next, var_u_next_beh, _, du_next_norm = (
                    PerceptronActor.compute_local_perturbations_from_weights(
                        raw_next, u_next, obs_mean, obs_std, mu_1, mu_2, mu_3, sigma_beh,
                        hidden_dim, act_dim, obs_clip,
                    )
                )
                q_next = critic_target.q_value(x_next, du_next, var_u_next_beh)
                if use_q_clamp:
                    q_next = q_next.clamp(min_q, max_q)
                y_t = rew + gamma * (1.0 - term) * q_next
                y_min = y_t.min()
                y_max = y_t.max()
                z_s_next_sg = critic.encode_state(x_next)

            q, v, g_lin, q_odd, q_quad, h_raw_diag, _, z_su_pos = critic.forward_full(
                x, du, var_u_beh
            )
            hat_zs_next, hat_du_next_norm = critic.predict_aux(z_su_pos, z_s_next_sg)

            td_err = y_t - q
            loss_td = F.huber_loss(q, y_t, reduction="mean", delta=lap_min_priority)
            loss_zs = F.mse_loss(hat_zs_next, z_s_next_sg)

            not_done = 1.0 - torch.maximum(term, trunc)
            du_sq_err = (hat_du_next_norm - du_next_norm).square().mean(dim=-1)
            not_done_count = not_done.sum()
            not_done_denom = not_done_count.clamp_min(1.0)
            loss_du = (du_sq_err * not_done).sum() / not_done_denom

            total_loss = loss_td + aux_zs_coef * loss_zs + aux_du_coef * loss_du
            if curv_l2_coef > 0.0:
                total_loss = total_loss + curv_l2_coef * (h_raw_diag * var_u_beh).square().mean()

            with torch.no_grad():
                w = not_done.unsqueeze(-1)
                du_mean = (du_next_norm * w).sum(dim=0, keepdim=True) / not_done_denom
                du_var = ((du_next_norm - du_mean).square() * w).sum() / (not_done_denom * num_p)
                du_next_r2 = torch.where(
                    not_done_count > 0.5,
                    1.0 - loss_du / du_var.clamp_min(1e-6),
                    torch.zeros_like(loss_du),
                )
                abs_td_err = td_err.abs()
                batch_td_mse = td_err.square().mean()
                metrics_vec = torch.stack(
                    (
                        loss_td,
                        loss_zs,
                        loss_du,
                        du_next_r2,
                        q.mean(),
                        v.mean(),
                        (q - v).mean(),
                        q_odd.square().mean().sqrt(),
                        q_quad.square().mean().sqrt(),
                        g_lin.norm(dim=-1).mean(),
                        h_raw_diag[:, :hidden_dim].mean(),
                        h_raw_diag[:, hidden_dim : 2 * hidden_dim].mean(),
                        h_raw_diag[:, 2 * hidden_dim :].mean(),
                    )
                )
            return total_loss, (abs_td_err, y_min, y_max, batch_td_mse, metrics_vec)

        return loss_fn

    @torch.no_grad()
    def _stage_iteration_state(
        self,
        actor: PerceptronActor,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
    ) -> None:
        """Copy round-constant actor weights and obs frame into static device buffers once."""
        self._iter_obs_mean.copy_(obs_mean)
        self._iter_obs_std.copy_(obs_std)
        self._iter_mu_1.copy_(actor.mu_1.detach())
        self._iter_mu_2.copy_(actor.mu_2.detach())
        self._iter_mu_3.copy_(actor.mu_3.detach())

    @torch.no_grad()
    def _update_target(self) -> None:
        self.total_critic_steps += 1
        if self.args.hard_update_every > 0:
            if self.total_critic_steps % self.args.hard_update_every == 0:
                torch._foreach_copy_(self._target_params, self._critic_params)
        else:
            torch._foreach_lerp_(self._target_params, self._critic_params, float(self.args.target_tau))

    @torch.no_grad()
    def _update_trackers(
        self, y_min: torch.Tensor, y_max: torch.Tensor, batch_td_mse: torch.Tensor
    ) -> None:
        self.min_q.copy_(torch.minimum(self.min_q, y_min))
        self.max_q.copy_(torch.maximum(self.max_q, y_max))
        decay = float(self.args.td_ema_decay)
        updated_ema = torch.where(
            self.td_ema_init > 0.5,
            decay * self.td_mse_ema + (1.0 - decay) * batch_td_mse,
            batch_td_mse,
        )
        self.td_mse_ema.copy_(updated_ema)
        self.td_ema_init.fill_(1.0)

    def step(
        self, batch: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one critic gradient step on ``batch`` (after ``_stage_iteration_state``)."""
        if self.args.compile and self.args.capture_update and self.device.type == "cuda":
            if self._captured is None:
                self._captured = CudaGraphUpdate(
                    self._raw_loss_fn,
                    self.optimizer,
                    batch,
                    modules=(self.critic,),
                    max_grad_norm=self.args.critic_max_grad_norm,
                    compile_loss=True,
                )
            _, aux = self._captured(*batch)
            abs_td_err, y_min, y_max, batch_td_mse, metrics_vec = aux
            grad_norm = self._captured.grad_norms[0]
        else:
            self.optimizer.zero_grad(set_to_none=True)
            total_loss, aux = self._compiled_loss_fn(*batch)
            total_loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(
                self._critic_params, self.args.critic_max_grad_norm, foreach=True
            )
            self.optimizer.step()
            abs_td_err, y_min, y_max, batch_td_mse, metrics_vec = aux

        self._update_trackers(y_min, y_max, batch_td_mse)
        self._update_target()
        return abs_td_err, metrics_vec, grad_norm

    def train_iteration(
        self,
        replay: TrajectoryReplayBuffer,
        actor: PerceptronActor,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
        num_updates: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run ``num_updates`` minibatch critic updates and return mean 0-d metric tensors."""
        n_upd = self.args.critic_updates if num_updates is None else int(num_updates)
        self._stage_iteration_state(actor, obs_mean, obs_std)

        metrics_acc = torch.zeros(len(self.METRIC_NAMES), dtype=torch.float32, device=self.device)
        grad_norm_acc = torch.zeros((), dtype=torch.float32, device=self.device)

        for _ in range(n_upd):
            idx = replay.sample_indices(self.args.critic_batch_size)
            batch = replay.gather(idx)
            abs_td_err, metrics_vec, grad_norm = self.step(batch)
            replay.update_priorities(idx, abs_td_err)
            metrics_acc.add_(metrics_vec)
            grad_norm_acc.add_(grad_norm.detach())

        inv_n = 1.0 / float(max(1, n_upd))
        metrics_mean = metrics_acc * inv_n
        out = {name: metrics_mean[i] for i, name in enumerate(self.METRIC_NAMES)}
        out["critic/grad_norm"] = grad_norm_acc * inv_n
        out["critic/sigma_td"] = self.sigma_td
        return out

    def tracker_state(self) -> dict[str, torch.Tensor]:
        return {
            "td_mse_ema": self.td_mse_ema.detach().cpu(),
            "td_ema_init": self.td_ema_init.detach().cpu(),
            "min_q": self.min_q.detach().cpu(),
            "max_q": self.max_q.detach().cpu(),
            "total_critic_steps": torch.tensor(self.total_critic_steps, dtype=torch.int64),
        }

    def load_tracker_state(self, state: dict[str, torch.Tensor]) -> None:
        self.td_mse_ema.copy_(state["td_mse_ema"].to(self.device))
        self.td_ema_init.copy_(state["td_ema_init"].to(self.device))
        self.min_q.copy_(state["min_q"].to(self.device))
        self.max_q.copy_(state["max_q"].to(self.device))
        self.total_critic_steps = int(state["total_critic_steps"].item())


def compute_detached_actor_gradients(
    actor: PerceptronActor,
    critic: PerceptronAdvantageCriticV3,
    x: torch.Tensor,
    *,
    actor_eval_pairs: int = 4,
    xi_half: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    dict[str, torch.Tensor | tuple[torch.Tensor, ...]],
    tuple[torch.Tensor | None, ...],
]:
    """Compute ``(g_u, h_raw_diag, mean_cache, state_cache)`` with ZERO backprop through ``mu_1..3``.

    - When ``critic.use_q_odd=False`` (default): ``g_u = g_lin(z_s)`` directly in
      ONE forward pass (ZERO MC noise, ZERO autograd passes!), since
      ``E_xi[dq_quad / d delta_u] === 0`` identically.
    - When ``critic.use_q_odd=True``: exact antithetic parity yields
      ``g_u = g_lin(z_s) + E_xi[dq_odd(+du) / d delta_u]`` using detached leaf
      ``delta_u_k`` with zero connection to ``mu_1..3``.
    - Subclasses overriding ``q_from_state_cache`` fall back to the general ``2K``
      antithetic autograd loop.
    """
    n = x.shape[0]
    m = actor.num_perceptrons
    device = x.device
    dtype = x.dtype

    # Completely detached mean-policy pass and pre-projected state-only critic cache.
    mean_cache = actor.forward_mean_detached(x)
    r_prev = mean_cache["r_prev"]  # (N, M), detached
    var_u = mean_cache["var_u"]  # (N, M), detached
    scale_u = mean_cache["scale_u"]  # (N, M), detached
    sigma_det = mean_cache["sigma"]  # (M,), detached
    state_cache = critic.encode_state_cache(x)
    h_raw_diag = critic.h_raw_diag_from_state_cache(state_cache)

    is_standard_q = type(critic).q_from_state_cache is PerceptronAdvantageCriticV3.q_from_state_cache

    # Fast zero-MC, zero-autograd exact path when use_q_odd=False!
    if is_standard_q and not critic.use_q_odd:
        g_lin = state_cache[1]
        assert g_lin is not None
        return g_lin.detach(), h_raw_diag, mean_cache, state_cache

    if xi_half is None:
        xi_half = torch.randn((actor_eval_pairs, n, m), device=device, dtype=dtype)

    base_scale = r_prev * sigma_det
    use_fast_odd = (
        is_standard_q
        and critic.use_q_odd
        and type(critic).q_odd_from_state_cache is PerceptronAdvantageCriticV3.q_odd_from_state_cache
        and len(state_cache) >= 8
    )

    critic_params = tuple(critic.parameters())
    prev_req = [p.requires_grad for p in critic_params]
    try:
        for p in critic_params:
            p.requires_grad_(False)
        if use_fast_odd:
            num_half = xi_half.shape[0]
            g_odd_acc = torch.zeros((n, m), device=device, dtype=dtype)
            for k in range(num_half):
                delta_u_k = (base_scale * xi_half[k]).detach().requires_grad_(True)
                q_odd_k = critic.q_odd_from_state_cache(delta_u_k, scale_u, state_cache)
                grad_odd_k = torch.autograd.grad(q_odd_k.sum(), delta_u_k, create_graph=False)[0]
                g_odd_acc.add_(grad_odd_k.detach())
            g_lin = state_cache[1]
            assert g_lin is not None
            g_u = g_lin.detach() + g_odd_acc / float(num_half)
        else:
            xi = torch.cat([xi_half, -xi_half], dim=0)
            num_passes = xi.shape[0]
            g_u_acc = torch.zeros((n, m), device=device, dtype=dtype)
            for k in range(num_passes):
                delta_u_k = (base_scale * xi[k]).detach().requires_grad_(True)
                q_k = critic.q_from_state_cache(delta_u_k, var_u, state_cache)
                grad_du_k = torch.autograd.grad(q_k.sum(), delta_u_k, create_graph=False)[0]
                g_u_acc.add_(grad_du_k.detach())
            g_u = g_u_acc / float(num_passes)
    finally:
        for p, flag in zip(critic_params, prev_req):
            p.requires_grad_(flag)

    return g_u, h_raw_diag, mean_cache, state_cache


@torch.no_grad()
def solve_layer_natural_steps(
    h_augs: tuple[torch.Tensor, ...],
    g_u: torch.Tensor,
    var_u: torch.Tensor,
    layer_slices: tuple[slice, ...],
    *,
    r_layers: tuple[torch.Tensor, ...] | None = None,
    sigma: torch.Tensor | None = None,
    actor_kl_target: float = 0.15,
    layer_damp_rel: float = 1e-3,
    natural_sigma_metric: bool = True,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Closed-form FP64 detached per-layer natural gradient with exact pre-activation KL scaling.

    When ``natural_sigma_metric=True`` (default), solves the exact pre-activation
    KL trust-region optimum:
        ``F_l = (1/N) sum_n (h_l(x_n) h_l(x_n)^T) / r_l(x_n)^2``
        ``D_{l,i} = sigma_{l,i}^2 * (F_l + damp * I)^{-1} G_{l,i}``
    so low-``sigma`` locked-in perceptrons take proportionally smaller steps and
    never choke high-``sigma`` exploring perceptrons in the same layer.
    """
    kl_per_layer = float(actor_kl_target) / 3.0
    n = float(g_u.shape[0])
    d_mats: list[torch.Tensor] = []
    etas: list[torch.Tensor] = []
    du_scaled: list[torch.Tensor] = []
    kl_units: list[torch.Tensor] = []

    for l in range(3):
        sl = layer_slices[l]
        h_l = h_augs[l].to(torch.float64)
        g_l = g_u[:, sl].to(torch.float64)
        var_l = var_u[:, sl].to(torch.float64)

        d_in = h_l.shape[1]
        g_mat = (g_l.T @ h_l) / n

        if natural_sigma_metric and r_layers is not None and sigma is not None:
            r_l = r_layers[l].to(torch.float64).clamp_min(1e-6)
            h_w = h_l / r_l
            c_l = (h_w.T @ h_w) / n
            damp = torch.clamp_min(layer_damp_rel * torch.trace(c_l) / float(d_in), 1e-4)
            c_reg = c_l + damp * torch.eye(d_in, device=h_l.device, dtype=torch.float64)
            chol = torch.linalg.cholesky(c_reg)
            base_d = torch.cholesky_solve(g_mat.T, chol).T  # (d_out, d_in)
            sig_sq = sigma[sl].to(torch.float64).square()
            d_l = sig_sq[:, None] * base_d
        else:
            c_l = (h_l.T @ h_l) / n
            damp = torch.clamp_min(layer_damp_rel * torch.trace(c_l) / float(d_in), 1e-4)
            c_reg = c_l + damp * torch.eye(d_in, device=h_l.device, dtype=torch.float64)
            chol = torch.linalg.cholesky(c_reg)
            d_l = torch.cholesky_solve(g_mat.T, chol).T  # (d_out, d_in)

        du_l = h_l @ d_l.T  # (N, d_out)
        kl_l_unit = 0.5 * (du_l.square() / var_l).sum(dim=-1).mean()
        eta_l = torch.where(
            kl_l_unit > 1e-18,
            torch.sqrt(kl_per_layer / kl_l_unit.clamp_min(1e-18)),
            torch.zeros_like(kl_l_unit),
        )
        d_mats.append(d_l)
        etas.append(eta_l)
        du_scaled.append((eta_l * du_l).to(g_u.dtype))
        kl_units.append(kl_l_unit)

    return d_mats, etas, du_scaled, kl_units


@torch.no_grad()
def update_actor_log_sigma(
    actor: PerceptronActor,
    c_weight: torch.Tensor,
    sigma_td: torch.Tensor,
    *,
    init_sigma_hidden: float = 0.25,
    init_sigma_out: float = 0.50,
    surp_coef: float = 0.5,
    sigma_ema: float = 0.05,
    max_d_log_sigma: float = 0.05,
    min_sigma: float = 0.01,
    max_sigma: float = 1.50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Singularity-free exact Bayesian precision-addition update for per-perceptron ``log_sigma``.

    Given raw weight-space curvature ``c_weight_i = E_x[h_raw_diag_i(z_s) * r_{l-1}(x)^2]``
    (units ``[Return / weight^2]``, ZERO division by ``sigma_old^2``):
        ``tau_l = (surp_coef / (3 * d_l)) * sigma_td``
        ``prior_prec_i = 1 / sigma_{0,l}^2``
        ``sigma_star_i = (prior_prec_i + c_weight_i / tau_l)^{-1/2}``
    followed by smooth clamped log-space relaxation toward ``sigma_star``.
    ``sigma_star`` has ZERO dependence on ``sigma_old``, eliminating v2's
    ``1 / sigma_old^2`` collapse singularity.
    """
    device = actor.log_sigma.device
    dtype = actor.log_sigma.dtype
    m = actor.num_perceptrons

    prior_prec = torch.empty((m,), device=device, dtype=dtype)
    tau_per_unit = torch.empty((m,), device=device, dtype=dtype)
    layer_priors = (float(init_sigma_hidden), float(init_sigma_hidden), float(init_sigma_out))
    sigma_td_f = sigma_td.to(device=device, dtype=dtype)

    for sl, d_l, sig_0 in zip(actor.layer_slices, actor.layer_dims, layer_priors):
        prior_prec[sl] = 1.0 / (sig_0 * sig_0)
        tau_per_unit[sl] = (float(surp_coef) / (3.0 * float(d_l))) * sigma_td_f

    critic_prec = c_weight.clamp_min(0.0) / tau_per_unit.clamp_min(1e-6)
    sigma_star = (prior_prec + critic_prec).rsqrt().clamp(float(min_sigma), float(max_sigma))
    delta_ls = (float(sigma_ema) * (sigma_star.log() - actor.log_sigma)).clamp(
        -float(max_d_log_sigma), float(max_d_log_sigma)
    )
    actor.log_sigma.add_(delta_ls).clamp_(math.log(min_sigma), math.log(max_sigma))
    return delta_ls, sigma_star


def detached_actor_update(
    actor: PerceptronActor,
    critic: PerceptronAdvantageCriticV3,
    raw_obs: torch.Tensor,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    sigma_td: torch.Tensor,
    args: Args,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Run one detached per-perceptron actor update (mu + exact Newton auto-braking + Bayesian sigma)."""
    with torch.no_grad():
        x = ((raw_obs - obs_mean) / obs_std).clamp(-args.obs_clip, args.obs_clip)

    g_u, h_raw_diag, mean_cache, state_cache = compute_detached_actor_gradients(
        actor, critic, x, actor_eval_pairs=args.actor_eval_pairs
    )
    h_augs = mean_cache["h_augs"]
    h_1, h_2 = mean_cache["h_acts"]
    r_layers = mean_cache["r_layers"]
    r_prev = mean_cache["r_prev"]
    var_u = mean_cache["var_u"]
    sigma_det = mean_cache["sigma"]

    with torch.no_grad():
        # Compute analytic chain-rule credit diagnostic BEFORE mutating actor.mu_1..3!
        sl0, sl1, sl2 = actor.layer_slices
        g1, g2, g3 = g_u[:, sl0], g_u[:, sl1], g_u[:, sl2]
        g1_chain, g2_chain = actor.compute_chain_rule_credit(g3, h_1, h_2)

        def _safe_cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            af, bf = a.reshape(-1), b.reshape(-1)
            denom = (af.norm() * bf.norm()).clamp_min(1e-12)
            return (af * bf).sum() / denom

        cos_l1 = _safe_cos(g1, g1_chain)
        cos_l2 = _safe_cos(g2, g2_chain)

        # Exact raw weight-space curvature per perceptron: E_x[h_raw_diag_i * r_{l-1}^2]
        c_weight = (h_raw_diag.clamp_min(0.0) * r_prev.square()).mean(dim=0)

        d_mats, etas, du_scaled, kl_units = solve_layer_natural_steps(
            h_augs,
            g_u,
            var_u,
            actor.layer_slices,
            r_layers=r_layers,
            sigma=sigma_det,
            actor_kl_target=args.actor_kl_target,
            layer_damp_rel=args.layer_damp_rel,
            natural_sigma_metric=args.natural_sigma_metric,
        )

        # Exact analytic quadratic Newton step-size auto-braking (includes full rank-16 L_raw^T L_raw!)
        du_step = torch.cat(du_scaled, dim=-1)  # (N, M)
        lin_gain = (g_u * du_step).sum(dim=-1).mean()
        quad_cost = critic.eval_quad_from_state_cache(du_step, state_cache).mean()

        lin_gain_f = float(lin_gain.item())
        quad_cost_f = float(quad_cost.clamp_min(1e-12).item())
        if lin_gain_f <= 0.0:
            alpha_opt_val = 0.0
        else:
            alpha_opt_val = min(1.0, lin_gain_f / quad_cost_f)
        alpha_opt = torch.tensor(alpha_opt_val, device=x.device, dtype=x.dtype)

        if not critic.use_q_odd:
            alpha_chosen_val = alpha_opt_val
            if alpha_chosen_val <= 0.0:
                gain_chosen = torch.zeros((), device=x.device, dtype=x.dtype)
            else:
                gain_chosen = alpha_opt * lin_gain - 0.5 * alpha_opt.square() * quad_cost
            alpha_chosen = alpha_opt
        else:
            if alpha_opt_val > 0.0:
                n, m = x.shape[0], actor.num_perceptrons
                xi_ls_half = torch.randn((args.ls_pairs, n, m), device=x.device, dtype=x.dtype)
                xi_ls = torch.cat([xi_ls_half, -xi_ls_half], dim=0)
                base_scale = r_prev * sigma_det

                def _eval_crn_q(shift: torch.Tensor | None) -> torch.Tensor:
                    q_acc = torch.zeros((), device=x.device, dtype=x.dtype)
                    for k in range(xi_ls.shape[0]):
                        noise_k = base_scale * xi_ls[k]
                        du_k = noise_k if shift is None else (shift + noise_k)
                        q_acc.add_(critic.q_from_state_cache(du_k, var_u, state_cache).mean())
                    return q_acc / float(xi_ls.shape[0])

                q_base = _eval_crn_q(None)
                alpha_chosen_val = 0.0
                gain_chosen = torch.zeros((), device=x.device, dtype=x.dtype)
                for frac in LS_BACKTRACK_FRACS:
                    cand_alpha = frac * alpha_opt_val
                    cand_gain = _eval_crn_q(cand_alpha * du_step) - q_base
                    if float(cand_gain.item()) >= 0.0:
                        alpha_chosen_val = cand_alpha
                        gain_chosen = cand_gain
                        break
                alpha_chosen = torch.tensor(alpha_chosen_val, device=x.device, dtype=x.dtype)
            else:
                alpha_chosen_val = 0.0
                alpha_chosen = torch.zeros((), device=x.device, dtype=x.dtype)
                gain_chosen = torch.zeros((), device=x.device, dtype=x.dtype)

        # Apply accepted mu update in place
        alpha_64 = torch.tensor(alpha_chosen_val, device=x.device, dtype=torch.float64)
        realized_kls = []
        for l, mu_param in enumerate(actor.mus):
            if alpha_chosen_val > 0.0:
                step_l = (alpha_64 * etas[l] * d_mats[l]).to(mu_param.dtype)
                mu_param.add_(step_l)
            realized_kls.append((alpha_64 * etas[l]).square() * kl_units[l])

        # Singularity-free exact Bayesian precision-addition update for per-perceptron log_sigma
        _, sigma_star = update_actor_log_sigma(
            actor,
            c_weight,
            sigma_td,
            init_sigma_hidden=args.init_sigma_hidden,
            init_sigma_out=args.init_sigma_out,
            surp_coef=args.surp_coef,
            sigma_ema=args.sigma_ema,
            max_d_log_sigma=args.max_d_log_sigma,
            min_sigma=args.min_sigma,
            max_sigma=args.max_sigma,
        )

        sigma_new = actor.log_sigma.detach().exp()
        sig_l1, sig_l2, sig_l3 = sigma_new[sl0], sigma_new[sl1], sigma_new[sl2]

        policy_metrics = {
            "policy/sigma_mean_l1": sig_l1.mean(),
            "policy/sigma_mean_l2": sig_l2.mean(),
            "policy/sigma_mean_l3": sig_l3.mean(),
            "policy/sigma_star_l1": sigma_star[sl0].mean(),
            "policy/sigma_star_l2": sigma_star[sl1].mean(),
            "policy/sigma_star_l3": sigma_star[sl2].mean(),
            "policy/sigma_cv_l1": sig_l1.std(unbiased=False) / sig_l1.mean().clamp_min(1e-8),
            "policy/sigma_cv_l2": sig_l2.std(unbiased=False) / sig_l2.mean().clamp_min(1e-8),
            "policy/sigma_cv_l3": sig_l3.std(unbiased=False) / sig_l3.mean().clamp_min(1e-8),
            "policy/kl_l1": realized_kls[0].to(torch.float32),
            "policy/kl_l2": realized_kls[1].to(torch.float32),
            "policy/kl_l3": realized_kls[2].to(torch.float32),
            "policy/lin_gain": lin_gain,
            "policy/quad_cost": quad_cost,
            "policy/val_gain_q": gain_chosen,
            "policy/alpha_opt": alpha_opt,
            "policy/alpha_ls": alpha_chosen,
        }
        credit_metrics = {
            "credit/g_norm_l1": g1.norm(dim=-1).mean(),
            "credit/g_norm_l2": g2.norm(dim=-1).mean(),
            "credit/g_norm_l3": g3.norm(dim=-1).mean(),
            "credit/cos_l1_vs_chain": cos_l1,
            "credit/cos_l2_vs_chain": cos_l2,
            "credit/curv_l1": c_weight[sl0].mean(),
            "credit/curv_l2": c_weight[sl1].mean(),
            "credit/curv_l3": c_weight[sl2].mean(),
        }
    return policy_metrics, credit_metrics


def run_interleaved_rounds(
    learner: CriticLearner,
    replay: TrajectoryReplayBuffer,
    actor: PerceptronActor,
    flat_raw_obs: torch.Tensor,
    obs_mean_t: torch.Tensor,
    obs_std_t: torch.Tensor,
    args: Args,
    *,
    timer: PhaseTimer | None = None,
    stop_check=None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    """Run ``args.num_rounds`` interleaved (critic updates + detached actor update) rounds.

    Returns ``(critic_metrics, policy_metrics, credit_metrics, rounds_completed)``.
    """
    n_rounds = max(1, int(args.num_rounds))
    base_upd = int(args.critic_updates) // n_rounds
    rem_upd = int(args.critic_updates) % n_rounds

    critic_accum: dict[str, torch.Tensor] = {}
    policy_accum: dict[str, torch.Tensor] = {}
    credit_accum: dict[str, torch.Tensor] = {}
    last_policy: dict[str, torch.Tensor] = {}
    total_critic_upd = 0
    rounds_completed = 0

    latest_policy_keys = frozenset(
        (
            "policy/sigma_mean_l1",
            "policy/sigma_mean_l2",
            "policy/sigma_mean_l3",
            "policy/sigma_star_l1",
            "policy/sigma_star_l2",
            "policy/sigma_star_l3",
            "policy/sigma_cv_l1",
            "policy/sigma_cv_l2",
            "policy/sigma_cv_l3",
        )
    )

    for r in range(n_rounds):
        if stop_check is not None and stop_check():
            break
        upd_r = base_upd + (1 if r < rem_upd else 0)
        if timer is not None:
            with timer.span("critic", use_cuda=True):
                c_m = learner.train_iteration(replay, actor, obs_mean_t, obs_std_t, num_updates=upd_r)
        else:
            c_m = learner.train_iteration(replay, actor, obs_mean_t, obs_std_t, num_updates=upd_r)

        if timer is not None:
            with timer.span("update", use_cuda=True):
                p_m, cr_m = detached_actor_update(
                    actor, learner.critic, flat_raw_obs, obs_mean_t, obs_std_t, learner.sigma_td, args
                )
        else:
            p_m, cr_m = detached_actor_update(
                actor, learner.critic, flat_raw_obs, obs_mean_t, obs_std_t, learner.sigma_td, args
            )

        w_r = float(max(1, upd_r))
        total_critic_upd += max(1, upd_r)
        for k, v in c_m.items():
            if k == "critic/sigma_td":
                critic_accum[k] = v
            else:
                critic_accum[k] = critic_accum[k] + v * w_r if k in critic_accum else v * w_r
        for k, v in p_m.items():
            if k in latest_policy_keys:
                last_policy[k] = v
            else:
                policy_accum[k] = policy_accum[k] + v if k in policy_accum else v
        for k, v in cr_m.items():
            credit_accum[k] = credit_accum[k] + v if k in credit_accum else v
        rounds_completed += 1

    if rounds_completed == 0:
        return {}, {}, {}, 0

    inv_c = 1.0 / float(total_critic_upd)
    inv_r = 1.0 / float(rounds_completed)
    critic_out = {
        k: (v if k == "critic/sigma_td" else v * inv_c) for k, v in critic_accum.items()
    }
    policy_out = {**last_policy, **{k: v * inv_r for k, v in policy_accum.items()}}
    policy_out["policy/total_val_gain_q"] = policy_accum["policy/val_gain_q"]
    credit_out = {k: v * inv_r for k, v in credit_accum.items()}
    return critic_out, policy_out, credit_out, rounds_completed


def collect_rollout(
    env_step,
    rollout_engine: TrajectoryWeightRolloutEngine,
    transfer: RolloutTransfer,
    raw_obs_f32: np.ndarray,
    num_steps: int,
    num_envs: int,
    *,
    timer: PhaseTimer | None = None,
    global_step: int = 0,
    suppress_next_episode_log: np.ndarray | None = None,
    writer: SummaryWriter | None = None,
    recent_returns: deque | None = None,
    raw_obs_collector: np.ndarray | None = None,
):
    """Collect one rollout of ``num_steps`` with exact truncation ``u_next`` parity.

    For every transition ``t``:
    - Reuses ``u_next_{t-1}`` as ``u_exec_t`` on continuing (non-done) envs since
      ``raw_obs_t == raw_trans_{t-1}`` and ``W_e`` is unchanged, cutting host MLP
      work by ~50%.
    - Steps env -> ``(raw_next_reset, rew, term, trunc, infos)``.
    - Extracts ``raw_trans`` (using ``final_observation`` on done envs BEFORE reset).
    - Computes ``u_next`` on ``raw_trans`` using the **OLD ``W_e``** (BEFORE redrawing!).
    - Stages ``(raw_obs, raw_next=raw_trans, u_exec, u_next, rew, term, trunc)`` into
      ``RolloutTransfer``.
    - Redraws ``W_e`` ONLY on done envs and computes their post-reset ``u_exec``.

    Returns ``(batch, next_raw_obs_f32, global_step, reset_obs_list)``.
    """
    reset_obs_list: list[np.ndarray] = []

    if timer is not None:
        timer.start("rollout", use_cuda=False)
    action, u_exec_cur = rollout_engine.forward_step(raw_obs_f32)
    u_exec_buf = u_exec_cur.copy()
    if timer is not None:
        timer.stop()

    for step in range(num_steps):
        if timer is not None:
            timer.start("env", use_cuda=False)
        raw_next_raw, rew, term, trunc, infos = env_step(action)
        if timer is not None:
            timer.stop()
            timer.start("rollout", use_cuda=False)

        global_step += num_envs
        # Copy owned float32 array immediately (make_rollout_step returns a borrowed buffer).
        raw_next_f32 = np.array(raw_next_raw, dtype=np.float32, copy=True)
        done = np.logical_or(term, trunc)
        has_done = bool(np.count_nonzero(done))
        if has_done:
            done_indices = np.flatnonzero(done)
            raw_trans_f32 = raw_next_f32.copy()
            finals = infos.get("final_observation")
            masks = infos.get("_final_observation")
            if finals is None:
                raise RuntimeError("completed transition missing final_observation")
            for idx in done_indices:
                i = int(idx)
                if (masks is not None and not masks[i]) or finals[i] is None:
                    raise RuntimeError(f"completed environment {i} has no final_observation")
                raw_trans_f32[i] = np.asarray(finals[i], dtype=np.float32)
            reset_obs_list.append(raw_next_f32[done_indices].copy())
        else:
            done_indices = None
            raw_trans_f32 = raw_next_f32

        if raw_obs_collector is not None:
            raw_obs_collector[step] = raw_trans_f32

        # CRITICAL: compute u_next on raw_trans using the OLD W_e BEFORE redrawing done envs!
        u_next = rollout_engine.compute_preactivations(raw_trans_f32)
        transfer.push(
            step,
            rew,
            term,
            trunc,
            raw_obs=raw_obs_f32,
            raw_next=raw_trans_f32,
            u_exec=u_exec_buf,
            u_next=u_next,
        )

        # Prepare next step's u_exec and action: continuing envs reuse u_next directly.
        np.copyto(u_exec_buf, u_next)
        if has_done:
            rollout_engine.redraw_envs(done_indices)
            rollout_engine.compute_preactivations_rows(raw_next_f32, done_indices, u_exec_buf)
            if "final_info" in infos and (writer is not None or recent_returns is not None):
                final_infos = infos["final_info"]
                info_mask = infos.get("_final_info")
                for idx in done_indices:
                    i = int(idx)
                    if info_mask is not None and not info_mask[i]:
                        continue
                    info = final_infos[i]
                    if info is not None and "episode" in info:
                        if suppress_next_episode_log is not None and suppress_next_episode_log[i]:
                            suppress_next_episode_log[i] = False
                            continue
                        ep_ret = float(np.asarray(info["episode"]["r"]).item())
                        ep_len = int(np.asarray(info["episode"]["l"]).item())
                        if writer is not None:
                            writer.add_scalar("charts/episodic_return", ep_ret, global_step)
                            writer.add_scalar("charts/episodic_length", ep_len, global_step)
                        if recent_returns is not None:
                            recent_returns.append(ep_ret)

        raw_obs_f32 = raw_next_f32
        if step + 1 < num_steps:
            action = rollout_engine.action_from_u(u_exec_buf)
        if timer is not None:
            timer.stop()

    if timer is not None:
        timer.start("rollout", use_cuda=False)
    batch = transfer.upload()
    if timer is not None:
        timer.stop()
    return batch, raw_obs_f32, global_step, reset_obs_list


@torch.no_grad()
def compute_prefit_ev(
    critic: PerceptronAdvantageCriticV3,
    actor: PerceptronActor,
    batch,
    obs_mean: torch.Tensor,
    obs_std: torch.Tensor,
    gamma: float,
    *,
    gae_lambda: float = 0.95,
    gae_fn=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute pre-fit multi-step explained variance and executed action std on the fresh rollout.

    Uses ``critic`` for BOTH ``q_pred`` and ``q_next`` so GAE telescopes cleanly
    without target-critic discrepancy bias.
    """
    raw_obs = batch.fields["raw_obs"]  # (T, N, obs_dim)
    raw_next = batch.fields["raw_next"]
    u_exec = batch.fields["u_exec"]  # (T, N, M)
    u_next = batch.fields["u_next"]
    t_steps, n_envs = batch.rewards.shape
    total = t_steps * n_envs

    x, du, var_u, _, _ = actor.compute_local_perturbations(
        raw_obs.reshape(total, -1), u_exec.reshape(total, -1), obs_mean, obs_std
    )
    x_next, du_next, var_u_next, _, _ = actor.compute_local_perturbations(
        raw_next.reshape(total, -1), u_next.reshape(total, -1), obs_mean, obs_std
    )
    q_pred = critic.q_value(x, du, var_u).reshape(t_steps, n_envs)
    q_next = critic.q_value(x_next, du_next, var_u_next).reshape(t_steps, n_envs)
    fn = get_gae_fn(compiled=False, explicit_next_values=True) if gae_fn is None else gae_fn
    _, returns = fn(
        batch.rewards, q_pred, batch.terminations, batch.truncations, q_next, gamma, gae_lambda
    )
    prefit_ev = explained_variance(q_pred.reshape(-1), returns.reshape(-1))
    u3_exec = u_exec[..., actor.layer_slices[2]].reshape(total, actor.act_dim)
    exec_actions = torch.tanh(u3_exec) * actor.action_scale
    action_std = exec_actions.std(dim=0, unbiased=False).mean()
    return prefit_ev, action_std


def save_checkpoint(
    path: str,
    actor: PerceptronActor,
    learner: CriticLearner,
    obs_norm: TrackingPooledObsNorm,
    global_step: int,
    args: Args,
    *,
    reason: str = "manual",
) -> None:
    """Atomically write checkpoint (safe against mid-write kill; portable across eager/graphed)."""
    parent = os.path.dirname(path) or "."
    os.makedirs(parent, exist_ok=True)
    opt_state = copy.deepcopy(learner.optimizer.state_dict())
    # CudaGraphUpdate mutates group["lr"] to a 0-d CUDA tensor and sets capturable=True;
    # normalize on disk so checkpoints stay portable across eager/graphed/CPU loaders.
    for group in opt_state.get("param_groups", ()):
        if isinstance(group.get("lr"), torch.Tensor):
            group["lr"] = float(group["lr"].item())
        group["capturable"] = False
    tmp_path = f"{path}.tmp"
    torch.save(
        {
            "actor": actor.state_dict(),
            "critic": learner.critic.state_dict(),
            "critic_target": learner.critic_target.state_dict(),
            "critic_optimizer": opt_state,
            "obs_norm": {k: torch.from_numpy(v) for k, v in obs_norm.state_dict_np().items()},
            "obs_mean": torch.from_numpy(obs_norm.obs_mean),
            "obs_std": torch.from_numpy(obs_norm.obs_std),
            "tracker": learner.tracker_state(),
            "global_step": int(global_step),
            "checkpoint_reason": str(reason),
            "args": vars(args),
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def _save_run_checkpoint(
    run_dir: str,
    actor: PerceptronActor,
    learner: CriticLearner,
    obs_norm: TrackingPooledObsNorm,
    global_step: int,
    args: Args,
    reason: str,
) -> str:
    ckpt_path = os.path.join(run_dir, "checkpoint.pt")
    save_checkpoint(ckpt_path, actor, learner, obs_norm, global_step, args, reason=reason)
    archive_path = os.path.join(run_dir, f"checkpoint_{int(global_step)}.pt")
    if not os.path.exists(archive_path):
        try:
            os.link(ckpt_path, archive_path)
        except OSError:
            pass
    print(f"checkpoint saved: {ckpt_path} ({reason}, step={global_step})", flush=True)
    return ckpt_path


def load_checkpoint(
    path: str,
    actor: PerceptronActor,
    learner: CriticLearner,
    obs_norm: TrackingPooledObsNorm,
    device: torch.device,
) -> int:
    payload = torch.load(path, map_location=device, weights_only=False)
    actor.load_state_dict(payload["actor"])
    learner.critic.load_state_dict(payload["critic"])
    learner.critic_target.load_state_dict(payload["critic_target"])
    # Invalidate any previously captured CUDA graph since load_state_dict replaces optimizer state tensors.
    learner._captured = None
    learner.optimizer.load_state_dict(payload["critic_optimizer"])
    for group in learner.optimizer.param_groups:
        if isinstance(group.get("lr"), torch.Tensor):
            group["lr"] = float(group["lr"].item())
    obs_norm.load_state_dict_np(payload["obs_norm"])
    learner.load_tracker_state(payload["tracker"])
    return int(payload["global_step"])


def make_envs(args: Args, run_name: str):
    if args.env_backend == "auto":
        backend = "native" if (args.env_id in NATIVE_TASKS and not args.capture_video) else "sync"
    else:
        backend = args.env_backend
    return make_mujoco_vector_env(
        args.env_id,
        args.num_envs,
        backend=backend,
        num_threads=args.env_threads,
        capture_video=args.capture_video,
        run_name=run_name,
    )


def main(args: Args | None = None, *, run_dir: str | None = None) -> None:
    if args is None:
        args = tyro.cli(Args)
    if args.num_rounds < 1:
        raise ValueError("num_rounds must be >= 1")
    if args.checkpoint_interval < 0:
        raise ValueError("checkpoint_interval must be >= 0")

    args.batch_size = int(args.num_envs * args.num_steps)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    out_dir = run_dir if run_dir is not None else os.path.join("runs", run_name)
    os.makedirs(out_dir, exist_ok=True)

    stopping: dict[str, int | None] = {"signal": None}

    def _request_stop(signum, _frame):
        stopping["signal"] = int(signum)

    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # Disable TF32 for exact IEEE FP32 parity between host W_e @ h_aug and GPU delta_u = u - mu @ h_aug.
    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="highest",
        allow_tf32=False,
    )

    if args.cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device("cuda" if args.cuda else "cpu")

    with ExitStack() as resources:
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGINT):
                previous = signal.signal(signum, _request_stop)
                resources.callback(signal.signal, signum, previous)

        writer = SummaryWriter(out_dir)
        resources.callback(writer.close)
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n%s" % ("\n".join(f"|{key}|{value}|" for key, value in vars(args).items())),
        )

        envs = make_envs(args, run_name)
        resources.callback(envs.close)
        if not isinstance(envs.single_action_space, gym.spaces.Box):
            raise ValueError("only continuous Box action spaces are supported")

        obs_shape = tuple(envs.single_observation_space.shape)
        obs_dim = int(np.prod(obs_shape))
        act_dim = int(np.prod(envs.single_action_space.shape))

        obs_norm = TrackingPooledObsNorm(
            args.num_envs,
            obs_shape,
            clip=args.obs_clip,
            max_count=args.obs_norm_max_count,
        )
        actor = PerceptronActor(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=args.hidden_dim,
            init_sigma_hidden=args.init_sigma_hidden,
            init_sigma_out=args.init_sigma_out,
            action_low=envs.single_action_space.low,
            action_high=envs.single_action_space.high,
            obs_clip=args.obs_clip,
        ).to(device)
        critic = PerceptronAdvantageCriticV3(
            obs_dim=obs_dim,
            num_perceptrons=actor.num_perceptrons,
            zs_dim=args.zs_dim,
            zsu_dim=args.zsu_dim,
            hidden_dim=args.critic_hidden_dim,
            curv_rank=args.curv_rank,
            use_q_odd=args.use_q_odd,
        ).to(device)
        learner = CriticLearner(critic, actor, args, device)
        rollout_engine = TrajectoryWeightRolloutEngine(
            actor,
            num_envs=args.num_envs,
            seed=args.seed,
            antithetic_episodes=args.antithetic_episodes,
            obs_clip=args.obs_clip,
        )
        replay = TrajectoryReplayBuffer(
            history_span=args.history_span,
            rollout_size=args.batch_size,
            obs_dim=obs_dim,
            num_perceptrons=actor.num_perceptrons,
            device=device,
            use_lap=args.use_lap,
            lap_alpha=args.lap_alpha,
            lap_min_priority=args.lap_min_priority,
            recency_decay=args.recency_decay,
        )
        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            store_transition_observations=False,
            non_blocking=args.non_blocking_transfers,
            fields={
                "raw_obs": (obs_dim,),
                "raw_next": (obs_dim,),
                "u_exec": (actor.num_perceptrons,),
                "u_next": (actor.num_perceptrons,),
            },
        )
        resources.callback(transfer.close)

        env_step = make_rollout_step(envs)
        gae_fn = get_gae_fn(compiled=args.compile, mode="default", explicit_next_values=True)
        raw_obs_collector = np.empty((args.num_steps, args.num_envs, obs_dim), dtype=np.float32)
        timer = PhaseTimer()
        recent_returns: deque[float] = deque(maxlen=20)
        start_time = time.perf_counter()

        if args.staggered_starts:
            horizon = episode_horizon(args.env_id)
            phase_offsets = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phase_offsets)))

            def _warmup_single_reset(index: int):
                rollout_engine.redraw_envs((index,))
                if hasattr(envs, "reset_at"):
                    obs, _ = envs.reset_at(index)
                    return obs
                obs, _ = envs.envs[index].reset()
                return obs

            warm = run_phase_warmup(
                envs,
                obs_norm=obs_norm,
                act_fn=rollout_engine.act_normalized,
                horizon=horizon,
                phase_offsets=phase_offsets,
                seed=args.seed,
                rew_norm=None,
                single_reset=_warmup_single_reset,
            )
            raw_obs_f32 = obs_norm.last_raw_obs.copy()
            global_step = warm.transitions
            suppress_next_episode_log = warm.suppress_mask.copy()
            # Re-establish exact antithetic episode pairing at the recording boundary.
            rollout_engine.reset_all_weights()
        else:
            raw_init, _ = envs.reset(seed=args.seed)
            obs_norm.normalize(raw_init)
            raw_obs_f32 = np.array(raw_init, dtype=np.float32, copy=True)
            global_step = 0
            suppress_next_episode_log = np.zeros(args.num_envs, dtype=bool)

        args.num_iterations = max(0, (args.total_timesteps - global_step) // args.batch_size)
        interval_start, interval_step = time.perf_counter(), global_step
        next_checkpoint = args.checkpoint_interval
        last_saved_step = -1

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break

            # Freeze one stationary pooled obs frame for the entire rollout + this iter's rounds.
            obs_frame = obs_norm.snapshot()
            rollout_engine.set_obs_frame(*obs_frame)
            obs_mean_t, obs_std_t = obs_norm.device_frame(device, obs_frame)

            batch, raw_obs_f32, global_step, reset_obs_list = collect_rollout(
                env_step,
                rollout_engine,
                transfer,
                raw_obs_f32,
                args.num_steps,
                args.num_envs,
                timer=timer,
                global_step=global_step,
                suppress_next_episode_log=suppress_next_episode_log,
                writer=writer,
                recent_returns=recent_returns,
                raw_obs_collector=raw_obs_collector,
            )
            if stopping["signal"] is not None:
                break

            # Pre-fit EV on the fresh rollout BEFORE running this iteration's critic updates
            with timer.span("diagnostics", use_cuda=True):
                prefit_ev, action_std = compute_prefit_ev(
                    learner.critic,
                    actor,
                    batch,
                    obs_mean_t,
                    obs_std_t,
                    args.gamma,
                    gae_fn=gae_fn,
                )

            # Snapshot exact behavior sigma that generated this rollout BEFORE rounds mutate log_sigma.
            sigma_beh = actor.log_sigma.detach().exp()

            # Insert fresh rollout + exact behavior sigma into GPU recency/LAP replay buffer
            with timer.span("rollout", use_cuda=True):
                replay.add_rollout(
                    batch.fields["raw_obs"],
                    batch.fields["raw_next"],
                    batch.fields["u_exec"],
                    batch.fields["u_next"],
                    batch.rewards,
                    batch.terminations,
                    batch.truncations,
                    sigma_beh,
                )

            # Interleaved multi-round critic + detached actor updates (ZERO actor backprop!)
            flat_raw_obs = batch.fields["raw_obs"].reshape(args.batch_size, obs_dim)
            critic_metrics, policy_metrics, credit_metrics, rounds_done = run_interleaved_rounds(
                learner,
                replay,
                actor,
                flat_raw_obs,
                obs_mean_t,
                obs_std_t,
                args,
                timer=timer,
                stop_check=lambda: stopping["signal"] is not None,
            )
            if rounds_done == 0:
                break

            with timer.span("update", use_cuda=True):
                rollout_engine.sync_from_actor(actor, recompute_weights=True)

            # Update pooled obs stats AFTER rounds so rollout k had 100% exact obs-frame parity.
            obs_norm.update_raw(raw_obs_collector)
            if reset_obs_list:
                obs_norm.update_raw(np.concatenate(reset_obs_list, axis=0))

            # Single-sync metric gathering & logging
            all_device_metrics = {
                **critic_metrics,
                **policy_metrics,
                **credit_metrics,
                "critic/prefit_ev": prefit_ev,
                "policy/action_std": action_std,
            }
            logged = gather_metrics(all_device_metrics)
            nonfinite = [
                k for k, v in logged.items()
                if k != "critic/prefit_ev" and not np.isfinite(v)
            ]
            if nonfinite:
                raise FloatingPointError(f"nonfinite metrics at iter {iteration}: {nonfinite}")

            for name, value in logged.items():
                writer.add_scalar(name, value, global_step)

            now = time.perf_counter()
            sps = int(global_step / max(1e-6, now - start_time))
            interval_sps = (global_step - interval_step) / max(1e-6, now - interval_start)
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("charts/interval_SPS", interval_sps, global_step)
            timing_summary = timer.summary()
            for phase in ("env", "rollout", "critic", "update", "diagnostics"):
                total_s = timing_summary.get(phase, {}).get("total_s", 0.0)
                writer.add_scalar(f"timing/{phase}_s", total_s, global_step)
            timer.reset()
            interval_start, interval_step = now, global_step

            if iteration <= 6 or iteration % args.log_interval == 0 or iteration == args.num_iterations:
                ret_str = f"{np.mean(recent_returns):7.1f}" if recent_returns else "    n/a"
                print(
                    f"iter={iteration:4d} step={global_step:8d} sps={sps:6d} ret20={ret_str} "
                    f"td={logged['critic/td_loss']:6.2f} sigTD={logged['critic/sigma_td']:6.2f} "
                    f"ev={logged['critic/prefit_ev']:5.2f} duR2={logged['critic/du_next_r2']:5.2f} "
                    f"q-v={logged['critic/q_minus_v']:+5.2f} "
                    f"cos1={logged['credit/cos_l1_vs_chain']:+.2f} cos2={logged['credit/cos_l2_vs_chain']:+.2f} "
                    f"sig=({logged['policy/sigma_mean_l1']:.3f},{logged['policy/sigma_mean_l2']:.3f},{logged['policy/sigma_mean_l3']:.3f}) "
                    f"h=({logged['critic/h_raw_l1']:.3f},{logged['critic/h_raw_l2']:.3f},{logged['critic/h_raw_l3']:.3f}) "
                    f"a={logged['policy/alpha_opt']:.3f} qc={logged['policy/quad_cost']:.3f} "
                    f"dq={logged['policy/total_val_gain_q']:+.3f}",
                    flush=True,
                )

            checkpoint_due = args.checkpoint_interval > 0 and global_step >= next_checkpoint
            if args.save_model and (checkpoint_due or stopping["signal"] is not None):
                reason = "signal" if stopping["signal"] is not None else "periodic"
                writer.flush()
                _save_run_checkpoint(out_dir, actor, learner, obs_norm, global_step, args, reason)
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_checkpoint <= global_step:
                    next_checkpoint += args.checkpoint_interval
            if stopping["signal"] is not None:
                break

        if args.save_model and global_step != last_saved_step:
            reason = "signal" if stopping["signal"] is not None else "final"
            writer.flush()
            _save_run_checkpoint(out_dir, actor, learner, obs_norm, global_step, args, reason)


if __name__ == "__main__":
    main()
