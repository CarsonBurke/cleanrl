# Q-SALE Weight-Space Critic v1: generalized continuous-control learner whose ONLY
# stochasticity comes from per-step correlated weight sampling (Case 2 OU/AR(1) walk)
# and whose twin TD7 critic C(theta) sees ONLY the sampled actor weights theta (no state,
# no action).
#
# Key ideas & novelty:
# 1. Deterministic 64x64 Tanh MLP actor (P=5,702 on HalfCheetah-v4) whose per-env weight
#    vector theta_t evolves every step via stationary OU around (mu, sigma):
#      theta_{t+1} = mu + rho * (theta_t - mu) + sqrt(1 - rho^2) * sigma * eps_t
#    with exact marginal N(mu, diag(sigma^2)) and redraw on termination. Past correlation
#    couples s_t to theta_t over tau = 1/(1-rho) steps while forward TD bootstrapping
#    amplifies the steady-state reward gradient by 1/(1 - gamma*rho) (~33.6x at rho=0.98).
# 2. Pure-GPU CUDA-graphed rollout step executes OU update, rollout recording, PooledObsNorm
#    application, and batched 16-env 64x64 forward passes with zero 374 MB PCIe transfers and
#    O(1) termination redraws (generalizes cleanly to high-termination envs like Hopper/Walker).
# 3. Weight-only TD7 twin critic C(theta) with:
#    - Exact function-preserving affine standardization z = (theta - c) / s + Adam transport
#    - Soft avg_l1_norm x / (mean(|x|) + 1) + per-layer radial norms (preserves sigma/WD signal)
#    - muP fan-in LR scaling on q01/q02, decoupled AdamW weight decay, Gaussian input smoothing
#    - Uniform replay + MSE loss + twin-mean fresh-OU antithetic bootstrap (eliminates state-free
#      Huber/LAP bias on skewed/terminating targets and twin-min evaluation pessimism)
#    - Exact on-the-fly (W1, b1) affine transport across per-rollout PooledObsNorm frames
# 4. Closed-form diagonal-Gaussian natural-gradient actor update using antithetic pathwise
#    gradients through post-fit C(theta), with decoupled KL trust regions and sequential
#    twin-gated common-random-number (CRN) line searches for mu and log_sigma.
#
# Hypothesis: Case 2 correlated weight sampling (rho=0.95..0.98) + replay weight critic C(theta)
# learns coherent weight-space value gradients (positive twin_grad_cosine & held-out prefit R^2)
# and climbs HalfCheetah-v4 without action noise or state/action critic inputs, while rho=0.0
# stalls as a myopic control.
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
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm, PooledRewardNorm

IMPLEMENTATION_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = True
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    num_envs: int = 16
    num_steps: int = 1024
    gamma: float = 0.99

    # Weight-space OU sampling (Case 2)
    rho: float = 0.98
    """OU step-to-step correlation in [0, 1); 0.0 is i.i.d. Case 1 control"""
    actor_hidden_dim: int = 64
    init_w3_gain: float = 0.45
    """orthogonal gain for W3 so W1/W2 get strong initial action Jacobian without tanh saturation"""
    init_sigma_hidden_scale: float = 0.6
    """fan-in scaled initial std: scale / sqrt(fan_in + 1) for W1/b1/W2/b2"""
    init_sigma_out_scale: float = 0.35
    """fan-in scaled initial std for W3/b3 so ||sigma_3 eps|| < ||mu_3||"""
    sigma_mode: Literal["per_layer", "per_weight", "fixed"] = "per_layer"
    """per_layer gives ~1000x higher curvature SNR than 5,702-dim Hutchinson diagonal"""
    sigma_min_ratio: float = 0.05
    sigma_max_ratio: float = 2.0

    # Weight-only TD7 twin critic
    critic_lr: float = 3e-4
    critic_q0_lr: float = 0.0
    """0.0 auto-scales by muP fan-in: critic_lr * min(1, sqrt(24 / param_dim)) (~1.95e-5 for P=5702)"""
    critic_q0_weight_decay: float = 1e-2
    critic_hidden_dim: int = 256
    critic_use_radial_features: bool = True
    critic_input_noise: float = 0.25
    """additive Gaussian smoothing noise on standardized z during critic training (Bishop Ridge)"""
    critic_loss: Literal["mse", "lap_huber"] = "mse"
    """mse + uniform replay is unbiased on state-omitted targets; lap_huber is ablation"""
    critic_grad_clip_q0: float = 10.0
    critic_grad_clip_trunk: float = 10.0
    """separate norm caps for q0 (1.46M params) and trunk (130k params); 0 disables clipping"""
    critic_batch_size: int = 256
    critic_epochs_per_rollout: float = 1.0
    critic_max_updates_per_rollout: int = 512
    critic_graph_block_size: int = 16
    target_update_samples: int = 32768
    """sampled examples between hard target refreshes (128 updates at bs=256 -> 4/rollout at 512)"""
    target_range: bool = False
    """optional TD7 target clamp; off by default under unbiased MSE + twin-mean evaluation"""
    target_twin_reduce: Literal["mean", "min"] = "mean"
    """mean avoids 100x compounded pessimism & fake tail concavity in pure OU evaluation"""
    bootstrap_mode: Literal["fresh_ou", "logged"] = "fresh_ou"
    """fresh_ou evaluates current (mu, sigma) OU kernel with antithetic pairs; logged is SARSA"""
    antithetic_bootstrap: bool = True
    history_span: int = 8
    """number of recent rollouts retained in GPU ring buffer (1 = fresh; 8 = 131,072 rows, ~3 GiB)"""
    min_priority: float = 1.0
    lap_alpha: float = 0.4
    transport_obs_norm: bool = True
    """exact (W1, b1) affine transport across per-rollout PooledObsNorm frames"""

    # Closed-form diagonal-Gaussian natural-gradient actor update
    actor_warmup_rollouts: int = 4
    """collect rollouts & run critic backups before first (mu, sigma) move"""
    actor_grad_pairs: int = 1024
    """antithetic noise pairs for pathwise g_mu, g_ls (2048 critic evals)"""
    actor_grad_chunk: int = 256
    actor_val_pairs: int = 512
    """held-out CRN antithetic pairs for sequential twin-gated line search"""
    actor_twin_reduce: Literal["mean", "min"] = "mean"
    delta_kl_mu: float = 0.125
    """exact Gaussian KL trust region for mu step (0.125 => Mahalanobis radius r = 0.50)"""
    delta_kl_sigma: float = 0.05
    """separate Gaussian KL trust region for log_sigma step"""
    max_dls_step: float = 0.02
    """per-layer/per-weight absolute cap on |Delta log_sigma| per rollout"""
    sigma_per_weight_shrink: float = 0.5
    """when sigma_mode=per_weight, shrink d_ls toward its per-layer mean"""
    ent_coef: float = 0.0
    actor_gain_se_mu: float = 1.0
    actor_gain_se_sigma: float = 1.5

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


def soft_avg_l1_norm(x: torch.Tensor) -> torch.Tensor:
    """TD7-style L1 activation bound that preserves radial sensitivity & weight-decay effect."""
    return x / (x.abs().mean(-1, keepdim=True) + 1.0)


def lap_huber(td_loss: torch.Tensor, min_priority: float = 1.0) -> torch.Tensor:
    return torch.where(
        td_loss < min_priority,
        0.5 * td_loss.square(),
        min_priority * td_loss,
    ).sum(1).mean()


class ActorLayout:
    """Flat parameter layout for a deterministic 2-hidden-layer Tanh MLP actor."""

    def __init__(self, state_dim: int, hidden_dim: int, action_dim: int, device: torch.device):
        self.state_dim = int(state_dim)
        self.hidden_dim = int(hidden_dim)
        self.action_dim = int(action_dim)
        specs = (
            ("w1", (hidden_dim, state_dim), state_dim, "hidden"),
            ("b1", (hidden_dim,), state_dim, "hidden"),
            ("w2", (hidden_dim, hidden_dim), hidden_dim, "hidden"),
            ("b2", (hidden_dim,), hidden_dim, "hidden"),
            ("w3", (action_dim, hidden_dim), hidden_dim, "out"),
            ("b3", (action_dim,), hidden_dim, "out"),
        )
        self.names = tuple(s[0] for s in specs)
        self.shapes = tuple(s[1] for s in specs)
        self.fan_ins = tuple(s[2] for s in specs)
        self.groups = tuple(s[3] for s in specs)
        self.slices = []
        self.sizes = []
        offset = 0
        layer_idx_list = []
        for idx, (_, shape, _, _) in enumerate(specs):
            size = int(math.prod(shape))
            self.slices.append(slice(offset, offset + size))
            self.sizes.append(size)
            layer_idx_list.extend([idx] * size)
            offset += size
        self.slices = tuple(self.slices)
        self.sizes = tuple(self.sizes)
        self.param_dim = offset
        self.num_layers = len(specs)
        self.w1_sl, self.b1_sl, self.w2_sl, self.b2_sl, self.w3_sl, self.b3_sl = self.slices
        self.layer_index = torch.tensor(layer_idx_list, dtype=torch.long, device=device)
        self.layer_sizes_f = torch.tensor(self.sizes, dtype=torch.float32, device=device)
        self.radial_scales = tuple(math.sqrt(2.0 * s) for s in self.sizes)

    def init_mu_and_sigma(self, args: Args, device: torch.device):
        parts_mu = []
        layer_sigma_init = []
        for name, shape, fan_in, group in zip(self.names, self.shapes, self.fan_ins, self.groups):
            t = torch.zeros(shape, dtype=torch.float32, device=device)
            if name in ("w1", "w2"):
                nn.init.orthogonal_(t, gain=math.sqrt(2.0))
            elif name == "w3":
                nn.init.orthogonal_(t, gain=args.init_w3_gain)
            parts_mu.append(t.reshape(-1))
            scale = args.init_sigma_hidden_scale if group == "hidden" else args.init_sigma_out_scale
            layer_sigma_init.append(scale / math.sqrt(float(fan_in) + 1.0))
        mu = torch.cat(parts_mu, dim=0)
        sigma_layer = torch.tensor(layer_sigma_init, dtype=torch.float32, device=device)
        return mu, sigma_layer

    def forward_batched(
        self,
        obs: torch.Tensor,
        theta: torch.Tensor,
        action_mid: torch.Tensor,
        action_half: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate B independent actors theta (B, P) on obs (B, D_s) -> actions (B, D_a)."""
        bsz = obs.shape[0]
        hdim = self.hidden_dim
        w1 = theta[:, self.w1_sl].view(bsz, hdim, self.state_dim)
        b1 = theta[:, self.b1_sl]
        w2 = theta[:, self.w2_sl].view(bsz, hdim, hdim)
        b2 = theta[:, self.b2_sl]
        w3 = theta[:, self.w3_sl].view(bsz, self.action_dim, hdim)
        b3 = theta[:, self.b3_sl]
        h1 = torch.tanh(torch.bmm(w1, obs.unsqueeze(-1)).squeeze(-1) + b1)
        h2 = torch.tanh(torch.bmm(w2, h1.unsqueeze(-1)).squeeze(-1) + b2)
        a_unit = torch.tanh(torch.bmm(w3, h2.unsqueeze(-1)).squeeze(-1) + b3)
        return action_mid + action_half * a_unit

    def radial_features(self, z: torch.Tensor) -> torch.Tensor:
        """Per-layer standardized squared norms (||z_l||^2 - P_l) / sqrt(2 P_l), each N(0, 1)."""
        feats = [
            (z[:, sl].square().sum(-1) - float(sz)) / scale
            for sl, sz, scale in zip(self.slices, self.sizes, self.radial_scales)
        ]
        return torch.stack(feats, dim=-1)

    def transport_input_layer(
        self,
        theta: torch.Tensor,
        old_mean: torch.Tensor,
        old_std: torch.Tensor,
        cur_mean: torch.Tensor,
        cur_std: torch.Tensor,
    ) -> torch.Tensor:
        """Exact affine transport of (W1, b1) from frame (old_mean, old_std) to (cur_mean, cur_std)."""
        batch_shape = theta.shape[:-1]
        ratio = cur_std / old_std
        shift = (cur_mean - old_mean) / old_std
        w1 = theta[..., self.w1_sl].view(*batch_shape, self.hidden_dim, self.state_dim)
        b1 = theta[..., self.b1_sl]
        new_w1 = (w1 * ratio.unsqueeze(-2)).reshape(*batch_shape, -1)
        new_b1 = b1 + torch.einsum("...ij,...j->...i", w1, shift)
        return torch.cat((new_w1, new_b1, theta[..., self.b1_sl.stop:]), dim=-1)


class WeightCritic(nn.Module):
    """Weight-only TD7 twin critic C(theta) with exact affine input standardization."""

    def __init__(self, layout: ActorLayout, hdim: int = 256, use_radial_features: bool = True):
        super().__init__()
        self.layout = layout
        self.param_dim = layout.param_dim
        self.hdim = int(hdim)
        self.use_radial_features = bool(use_radial_features)
        rad_dim = layout.num_layers if self.use_radial_features else 0

        self.register_buffer("ref_c", torch.zeros(self.param_dim, dtype=torch.float32))
        self.register_buffer("ref_s", torch.ones(self.param_dim, dtype=torch.float32))

        self.q01 = nn.Linear(self.param_dim, self.hdim)
        self.q1 = nn.Linear(self.hdim + rad_dim, self.hdim)
        self.q2 = nn.Linear(self.hdim, self.hdim)
        self.q3 = nn.Linear(self.hdim, 1)

        self.q02 = nn.Linear(self.param_dim, self.hdim)
        self.q4 = nn.Linear(self.hdim + rad_dim, self.hdim)
        self.q5 = nn.Linear(self.hdim, self.hdim)
        self.q6 = nn.Linear(self.hdim, 1)

    def q0_parameters(self):
        return (self.q01.weight, self.q02.weight)

    def q0_bias_parameters(self):
        return (self.q01.bias, self.q02.bias)

    def trunk_parameters(self):
        return (
            self.q1.weight, self.q1.bias, self.q2.weight, self.q2.bias, self.q3.weight, self.q3.bias,
            self.q4.weight, self.q4.bias, self.q5.weight, self.q5.bias, self.q6.weight, self.q6.bias,
        )

    @property
    def head_weight(self) -> torch.Tensor:
        return torch.stack((self.q3.weight.squeeze(0), self.q6.weight.squeeze(0)))

    def forward(self, theta: torch.Tensor, *, input_noise_std: float = 0.0) -> torch.Tensor:
        z = (theta - self.ref_c) / self.ref_s
        if input_noise_std > 0.0:
            z1 = z + input_noise_std * torch.randn_like(z)
            z2 = z + input_noise_std * torch.randn_like(z)
        else:
            z1 = z
            z2 = z

        h1 = soft_avg_l1_norm(self.q01(z1))
        h2 = soft_avg_l1_norm(self.q02(z2))
        if self.use_radial_features:
            rad = self.layout.radial_features(z)
            if input_noise_std > 0.0:
                rad1 = rad + input_noise_std * torch.randn_like(rad)
                rad2 = rad + input_noise_std * torch.randn_like(rad)
            else:
                rad1 = rad
                rad2 = rad
            h1 = torch.cat((h1, rad1), dim=-1)
            h2 = torch.cat((h2, rad2), dim=-1)

        f1 = F.elu(self.q2(F.elu(self.q1(h1))))
        f2 = F.elu(self.q5(F.elu(self.q4(h2))))
        return torch.cat((self.q3(f1), self.q6(f2)), dim=-1)

    @torch.no_grad()
    def set_reference(self, c: torch.Tensor, s: torch.Tensor):
        self.ref_c.copy_(c)
        self.ref_s.copy_(s)

    @torch.no_grad()
    def transport(self, new_c: torch.Tensor, new_s: torch.Tensor, optimizer: torch.optim.Optimizer | None = None):
        """Exact function-preserving affine transport of q01/q02 (and AdamW moments) to (new_c, new_s)."""
        scale_ratio = new_s / self.ref_s
        inv_ratio = self.ref_s / new_s
        shift = (new_c - self.ref_c) / self.ref_s
        for layer in (self.q01, self.q02):
            layer.bias.add_(layer.weight @ shift)
            layer.weight.mul_(scale_ratio.unsqueeze(0))
            if optimizer is not None and layer.weight in optimizer.state:
                st = optimizer.state[layer.weight]
                if "exp_avg" in st:
                    st["exp_avg"].mul_(inv_ratio.unsqueeze(0))
                if "exp_avg_sq" in st:
                    st["exp_avg_sq"].mul_(inv_ratio.square().unsqueeze(0))
        self.ref_c.copy_(new_c)
        self.ref_s.copy_(new_s)

    @torch.no_grad()
    def transport_obs_frame(
        self,
        old_mean: torch.Tensor,
        old_std: torch.Tensor,
        new_mean: torch.Tensor,
        new_std: torch.Tensor,
        optimizer: torch.optim.Optimizer | None = None,
    ):
        """Exact transport so q0(T_obs(theta)) == q0_old(theta) when PooledObsNorm shifts."""
        layout = self.layout
        h_act = layout.hidden_dim
        d_s = layout.state_dim
        c_dim = self.hdim
        r = (new_std / old_std).view(1, 1, d_s)
        sh = ((new_mean - old_mean) / old_std).view(1, 1, d_s)
        s_w1 = self.ref_s[layout.w1_sl].view(1, h_act, d_s)
        s_b1 = self.ref_s[layout.b1_sl].view(1, h_act, 1)
        for layer in (self.q01, self.q02):
            w1_part = layer.weight[:, layout.w1_sl].view(c_dim, h_act, d_s)
            b1_part = layer.weight[:, layout.b1_sl].unsqueeze(-1)
            w1_new = (w1_part - (b1_part * (s_w1 / s_b1)) * sh) / r
            layer.weight[:, layout.w1_sl].copy_(w1_new.reshape(c_dim, h_act * d_s))
            if optimizer is not None and layer.weight in optimizer.state:
                st = optimizer.state[layer.weight]
                r_flat = r.expand(1, h_act, d_s).reshape(1, h_act * d_s)
                if "exp_avg" in st:
                    st["exp_avg"][:, layout.w1_sl].mul_(r_flat)
                if "exp_avg_sq" in st:
                    st["exp_avg_sq"][:, layout.w1_sl].mul_(r_flat.square())
        self.ref_c.copy_(layout.transport_input_layer(self.ref_c, old_mean, old_std, new_mean, new_std))


class TrackingPooledObsNorm(PooledObsNorm):
    """PooledObsNorm that retains exact latest raw observations across warmup resets."""

    def __init__(self, num_envs: int, obs_shape: tuple[int, ...]):
        super().__init__(num_envs, obs_shape)
        self.raw = np.empty((num_envs,) + tuple(obs_shape), dtype=np.float32)

    def normalize(self, obs, rows=None, out_dtype=np.float32):
        self.raw[slice(None) if rows is None else rows] = obs
        return super().normalize(obs, rows=rows, out_dtype=out_dtype)


class WeightAgent(nn.Module):
    """Holds policy weight distribution (mu, log_sigma) + twin weight critics (online & target)."""

    def __init__(self, envs, args: Args, device: torch.device):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("WeightAgent requires a Box action space")
        low = np.asarray(space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(space.high, dtype=np.float32).reshape(-1)
        if not (np.isfinite(low).all() and np.isfinite(high).all() and np.all(high > low)):
            raise ValueError("action bounds must be finite and strictly ordered")
        self.action_shape = tuple(space.shape)
        self.action_dim = int(np.prod(space.shape))
        self.state_dim = int(np.prod(envs.single_observation_space.shape))
        self.sigma_mode = args.sigma_mode
        self.layout = ActorLayout(self.state_dim, args.actor_hidden_dim, self.action_dim, device)

        self.register_buffer("action_low", torch.as_tensor(low.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_high", torch.as_tensor(high.copy(), dtype=torch.float32, device=device))
        self.register_buffer("action_mid", 0.5 * (self.action_low + self.action_high))
        self.register_buffer("action_half", 0.5 * (self.action_high - self.action_low))

        mu_init, sigma_layer_init = self.layout.init_mu_and_sigma(args, device)
        self.register_buffer("mu", mu_init)
        if args.sigma_mode in ("per_layer", "fixed"):
            self.register_buffer("log_sigma_param", sigma_layer_init.log())
            self.register_buffer("log_sigma_min", (sigma_layer_init * args.sigma_min_ratio).log())
            self.register_buffer("log_sigma_max", (sigma_layer_init * args.sigma_max_ratio).log())
        else:
            sigma_full_init = sigma_layer_init[self.layout.layer_index]
            self.register_buffer("log_sigma_param", sigma_full_init.log())
            self.register_buffer("log_sigma_min", (sigma_full_init * args.sigma_min_ratio).log())
            self.register_buffer("log_sigma_max", (sigma_full_init * args.sigma_max_ratio).log())
        self.register_buffer("sigma_full", torch.empty(self.layout.param_dim, dtype=torch.float32, device=device))
        self.sync_sigma_full()

        self.critic = WeightCritic(
            self.layout, hdim=args.critic_hidden_dim, use_radial_features=args.critic_use_radial_features
        ).to(device)
        self.critic.set_reference(self.mu, self.sigma_full)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)

    @torch.no_grad()
    def sync_sigma_full(self):
        if self.sigma_mode in ("per_layer", "fixed"):
            self.sigma_full.copy_(self.log_sigma_param.exp()[self.layout.layer_index])
        else:
            self.sigma_full.copy_(self.log_sigma_param.exp())

    def sigma_vector(self, log_sigma_param: torch.Tensor | None = None) -> torch.Tensor:
        lp = self.log_sigma_param if log_sigma_param is None else log_sigma_param
        if self.sigma_mode in ("per_layer", "fixed"):
            return lp.exp()[self.layout.layer_index]
        return lp.exp()


class GPURolloutEngine:
    """Pure-GPU CUDA-graphed OU weight stepper + batched 16-env 64x64 actor forward pass."""

    def __init__(self, agent: WeightAgent, args: Args, device: torch.device):
        self.agent = agent
        self.args = args
        self.device = device
        self.num_envs = args.num_envs
        self.num_steps = args.num_steps
        self.param_dim = agent.layout.param_dim
        self.rho = float(args.rho)
        self.innov_scale = math.sqrt(max(0.0, 1.0 - self.rho * self.rho))

        self.z_env = torch.randn(self.num_envs, self.param_dim, dtype=torch.float32, device=device)
        self.rollout_thetas = torch.empty(
            self.num_steps + 1, self.num_envs, self.param_dim, dtype=torch.float32, device=device
        )
        self.obs_mean = torch.zeros(agent.state_dim, dtype=torch.float32, device=device)
        self.obs_std = torch.ones(agent.state_dim, dtype=torch.float32, device=device)

        self.step_raw_obs = torch.zeros(self.num_envs, agent.state_dim, dtype=torch.float32, device=device)
        self.step_term = torch.zeros(self.num_envs, 1, dtype=torch.float32, device=device)
        self.step_action = torch.zeros(self.num_envs, agent.action_dim, dtype=torch.float32, device=device)
        self.step_idx = torch.zeros(1, dtype=torch.long, device=device)

        # Tiny pinned host staging buffers (~1.5 KB total)
        self._obs_host = torch.empty(self.num_envs, agent.state_dim, dtype=torch.float32, pin_memory=True)
        self._term_host = torch.empty(self.num_envs, 1, dtype=torch.float32, pin_memory=True)
        self._action_host = torch.empty(self.num_envs, agent.action_dim, dtype=torch.float32, pin_memory=True)
        self._obs_np = self._obs_host.numpy()
        self._term_np = self._term_host.numpy()
        self._action_np = self._action_host.numpy()

        self._step_graph = None

    @torch.no_grad()
    def set_obs_frame(self, mean: np.ndarray, std: np.ndarray):
        self.obs_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.device))
        self.obs_std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.device))

    @torch.no_grad()
    def _record_step_body(self):
        eps = torch.randn_like(self.z_env)
        z_ou = self.rho * self.z_env + self.innov_scale * eps
        self.z_env.copy_(torch.where(self.step_term > 0.5, eps, z_ou))
        theta = self.agent.mu.unsqueeze(0) + self.agent.sigma_full.unsqueeze(0) * self.z_env
        self.rollout_thetas.index_copy_(0, self.step_idx, theta.unsqueeze(0))
        norm_obs = ((self.step_raw_obs - self.obs_mean) / self.obs_std).clamp(-10.0, 10.0)
        actions = self.agent.layout.forward_batched(
            norm_obs, theta, self.agent.action_mid, self.agent.action_half
        )
        self.step_action.copy_(actions)
        self.step_idx.add_(1)

    @torch.no_grad()
    def _capture_step_graph(self):
        z_snap = self.z_env.clone()
        rng = torch.cuda.get_rng_state(self.device)
        caller = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.step_idx.zero_()
                    self._record_step_body()
            stream.synchronize()
            self.z_env.copy_(z_snap)
            self.step_idx.zero_()
            torch.cuda.set_rng_state(rng, self.device)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self._record_step_body()
            self._step_graph = graph
        finally:
            stream.synchronize()
            caller.wait_stream(stream)

    @torch.no_grad()
    def begin_rollout(self):
        self.step_idx.zero_()
        if self._step_graph is None:
            self._capture_step_graph()

    @torch.no_grad()
    def step_act(self, raw_obs_np: np.ndarray, prev_term_np: np.ndarray) -> np.ndarray:
        self._obs_np[...] = raw_obs_np
        self._term_np[:, 0] = prev_term_np
        self.step_raw_obs.copy_(self._obs_host, non_blocking=True)
        self.step_term.copy_(self._term_host, non_blocking=True)
        self._step_graph.replay()
        self._action_host.copy_(self.step_action, non_blocking=False)
        if not np.isfinite(self._action_np).all():
            raise FloatingPointError("weight-sampled actor produced nonfinite actions")
        return self._action_np.reshape((self.num_envs,) + self.agent.action_shape).copy()

    @torch.no_grad()
    def finalize_rollout_tail(self, last_term_np: np.ndarray):
        """Record theta_{num_steps} for logged-bootstrap alignment without mutating z_env."""
        eps = torch.randn_like(self.z_env)
        term = torch.as_tensor(last_term_np, dtype=torch.float32, device=self.device).unsqueeze(-1)
        z_tail = torch.where(term > 0.5, eps, self.rho * self.z_env + self.innov_scale * eps)
        theta_tail = self.agent.mu.unsqueeze(0) + self.agent.sigma_full.unsqueeze(0) * z_tail
        self.rollout_thetas[self.num_steps].copy_(theta_tail)

    @torch.no_grad()
    def act_warmup(self, norm_obs_np: np.ndarray) -> np.ndarray:
        """Stochastic OU weight-sampled action for staggered_envs.run_phase_warmup."""
        eps = torch.randn_like(self.z_env)
        self.z_env.mul_(self.rho).add_(eps, alpha=self.innov_scale)
        theta = self.agent.mu.unsqueeze(0) + self.agent.sigma_full.unsqueeze(0) * self.z_env
        obs_t = torch.as_tensor(norm_obs_np, dtype=torch.float32, device=self.device)
        actions = self.agent.layout.forward_batched(
            obs_t, theta, self.agent.action_mid, self.agent.action_half
        )
        out = actions.cpu().numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError("warmup weight-sampled actor produced nonfinite actions")
        return out.reshape((self.num_envs,) + self.agent.action_shape)


class WeightReplayBuffer:
    """Contiguous chunked GPU ring buffer for weight-space transitions (zero theta_{t+1} duplication)."""

    def __init__(self, history_span: int, num_steps: int, num_envs: int, param_dim: int, state_dim: int, device: torch.device):
        self.history_span = int(history_span)
        self.num_steps = int(num_steps)
        self.num_envs = int(num_envs)
        self.batch_size = self.num_steps * self.num_envs
        self.chunk_stride = (self.num_steps + 1) * self.num_envs
        self.capacity = self.history_span * self.batch_size
        self.param_dim = int(param_dim)
        self.state_dim = int(state_dim)
        self.device = device

        self.thetas = torch.zeros(self.history_span * self.chunk_stride, self.param_dim, dtype=torch.float32, device=device)
        self.raw_rewards = torch.zeros(self.capacity, 1, dtype=torch.float32, device=device)
        self.terminations = torch.zeros(self.capacity, 1, dtype=torch.float32, device=device)
        self.chunk_obs_means = torch.zeros(self.history_span, self.state_dim, dtype=torch.float32, device=device)
        self.chunk_obs_stds = torch.ones(self.history_span, self.state_dim, dtype=torch.float32, device=device)

        self.priority = torch.zeros(self.capacity, dtype=torch.float32, device=device)
        self.max_priority = torch.ones((), dtype=torch.float32, device=device)
        self.size_f = torch.zeros((), dtype=torch.float32, device=device)
        self.last = torch.zeros((), dtype=torch.long, device=device)

        self.chunk_ptr = 0
        self.valid_chunks = 0
        self.size = 0

    @torch.no_grad()
    def add_rollout(
        self,
        rollout_thetas: torch.Tensor,
        raw_rewards: torch.Tensor,
        terminations: torch.Tensor,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
        *,
        use_lap: bool = False,
    ):
        slot = self.chunk_ptr
        t_start = slot * self.chunk_stride
        self.thetas[t_start : t_start + self.chunk_stride].copy_(rollout_thetas.reshape(self.chunk_stride, self.param_dim))

        r_start = slot * self.batch_size
        r_stop = r_start + self.batch_size
        self.raw_rewards[r_start:r_stop].copy_(raw_rewards.reshape(self.batch_size, 1))
        self.terminations[r_start:r_stop].copy_(terminations.reshape(self.batch_size, 1))
        self.chunk_obs_means[slot].copy_(obs_mean)
        self.chunk_obs_stds[slot].copy_(obs_std)

        if use_lap:
            if self.history_span == 1:
                self.priority.zero_()
                self.max_priority.fill_(1.0)
            self.priority[r_start:r_stop].fill_(self.max_priority)

        self.chunk_ptr = (self.chunk_ptr + 1) % self.history_span
        self.valid_chunks = min(self.valid_chunks + 1, self.history_span)
        self.size = self.valid_chunks * self.batch_size
        self.size_f.fill_(float(self.size))
        self.last.fill_(self.size - 1)

    def sample_uniform(self, count: int):
        indices = torch.minimum((torch.rand(count, device=self.device) * self.size_f).long(), self.last)
        return indices

    def sample_lap(self, count: int):
        cumulative = self.priority.cumsum(0)
        total = cumulative.gather(0, self.last.unsqueeze(0)).squeeze(0)
        indices = torch.searchsorted(cumulative, torch.rand(count, device=self.device) * total, right=True)
        return torch.minimum(indices, self.last)

    def update_priorities(self, indices: torch.Tensor, priorities: torch.Tensor):
        self.priority.scatter_reduce_(0, indices, priorities, reduce="amax", include_self=False)


class WeightCriticTrainer:
    """CUDA-graphed block-captured trainer for WeightCritic with muP LR, AdamW, and fresh-OU bootstrap."""

    metric_names = (
        "critic_loss",
        "q_mean",
        "q_std",
        "twin_abs_diff",
        "target_mean",
        "absolute_td",
        "target_clip_fraction",
        "q0_preclip_norm",
        "trunk_preclip_norm",
        "head_delta_rms",
    )

    def __init__(self, agent: WeightAgent, buffer: WeightReplayBuffer, args: Args, device: torch.device):
        self.agent = agent
        self.buffer = buffer
        self.args = args
        self.device = device
        self.rho = float(args.rho)
        self.innov_scale = math.sqrt(max(0.0, 1.0 - self.rho * self.rho))
        self.use_lap = args.critic_loss == "lap_huber"

        q0_lr = args.critic_q0_lr if args.critic_q0_lr > 0.0 else args.critic_lr * min(
            1.0, math.sqrt(24.0 / float(agent.layout.param_dim))
        )
        self.q0_lr = float(q0_lr)
        self.q0_params = agent.critic.q0_parameters()
        self.q0_bias_params = agent.critic.q0_bias_parameters()
        self.trunk_params = agent.critic.trunk_parameters()
        self.q0_all_params = self.q0_params + self.q0_bias_params

        self.optimizer = torch.optim.AdamW(
            [
                {"params": list(self.q0_params), "lr": self.q0_lr, "weight_decay": args.critic_q0_weight_decay},
                {"params": list(self.q0_bias_params), "lr": self.q0_lr, "weight_decay": 0.0},
                {"params": list(self.trunk_params), "lr": args.critic_lr, "weight_decay": 0.0},
            ],
            eps=1e-8,
            fused=True,
        )

        self.cur_obs_mean = torch.zeros(agent.state_dim, dtype=torch.float32, device=device)
        self.cur_obs_std = torch.ones(agent.state_dim, dtype=torch.float32, device=device)
        self.min_target = torch.zeros((), dtype=torch.float32, device=device)
        self.max_target = torch.zeros((), dtype=torch.float32, device=device)
        self.running_min = torch.full((), 1e8, dtype=torch.float32, device=device)
        self.running_max = torch.full((), -1e8, dtype=torch.float32, device=device)

        self.block_metrics = torch.zeros(len(self.metric_names), dtype=torch.float32, device=device)
        self.sampled_examples = 0
        self.updates = 0
        self.target_version = 0
        self.next_target_update = args.target_update_samples
        self.block_graph = None
        self.replay_window = ReplayWindow(depth=2)
        self.loss_fn = graph_compile(self._critic_loss) if args.compile else self._critic_loss

    @torch.no_grad()
    def set_obs_frame(self, mean: np.ndarray, std: np.ndarray):
        self.cur_obs_mean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.device))
        self.cur_obs_std.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.device))

    def _gather_batch(self, indices: torch.Tensor):
        buf = self.buffer
        chunk_id = torch.div(indices, buf.batch_size, rounding_mode="floor")
        rem = indices - chunk_id * buf.batch_size
        flat_t = chunk_id * buf.chunk_stride + rem
        theta_t = buf.thetas.index_select(0, flat_t)
        if self.args.transport_obs_norm:
            old_m = buf.chunk_obs_means.index_select(0, chunk_id)
            old_s = buf.chunk_obs_stds.index_select(0, chunk_id)
            theta_t = self.agent.layout.transport_input_layer(
                theta_t, old_m, old_s, self.cur_obs_mean, self.cur_obs_std
            )
        rewards = buf.raw_rewards.index_select(0, indices)
        terminations = buf.terminations.index_select(0, indices)
        if self.args.bootstrap_mode == "logged":
            theta_next = buf.thetas.index_select(0, flat_t + buf.num_envs)
            if self.args.transport_obs_norm:
                theta_next = self.agent.layout.transport_input_layer(
                    theta_next, old_m, old_s, self.cur_obs_mean, self.cur_obs_std
                )
        else:
            theta_next = None
        return theta_t, theta_next, rewards, terminations

    def _reduce_twins(self, q: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "min":
            return q.min(dim=1, keepdim=True).values
        return 0.5 * (q[:, :1] + q[:, 1:])

    def _critic_loss(self, theta_t: torch.Tensor, theta_next: torch.Tensor | None, rewards: torch.Tensor, terminations: torch.Tensor):
        agent, args = self.agent, self.args
        with torch.no_grad():
            if args.bootstrap_mode == "fresh_ou":
                mu = agent.mu.unsqueeze(0)
                sigma = agent.sigma_full.unsqueeze(0)
                mean_next = mu + self.rho * (theta_t - mu)
                step_noise = (self.innov_scale * sigma) * torch.randn_like(theta_t)
                if args.antithetic_bootstrap:
                    q_pos = self._reduce_twins(agent.critic_target(mean_next + step_noise), args.target_twin_reduce)
                    q_neg = self._reduce_twins(agent.critic_target(mean_next - step_noise), args.target_twin_reduce)
                    next_q = 0.5 * (q_pos + q_neg)
                else:
                    next_q = self._reduce_twins(agent.critic_target(mean_next + step_noise), args.target_twin_reduce)
            else:
                next_q = self._reduce_twins(agent.critic_target(theta_next), args.target_twin_reduce)

            if args.target_range:
                clipped = next_q.clamp(self.min_target, self.max_target)
                clip_fraction = (clipped != next_q).float().mean()
            else:
                clipped = next_q
                clip_fraction = torch.zeros((), dtype=torch.float32, device=next_q.device)
            targets = rewards + args.gamma * (1.0 - terminations) * clipped

        prediction = agent.critic(theta_t, input_noise_std=args.critic_input_noise)
        diff = prediction - targets
        td = diff.abs()
        if self.use_lap:
            loss = lap_huber(td, args.min_priority)
        else:
            loss = 0.5 * diff.square().sum(1).mean()
        return loss, td.detach(), targets.detach(), prediction.detach(), clip_fraction

    def _single_step(self):
        indices = (
            self.buffer.sample_lap(self.args.critic_batch_size)
            if self.use_lap
            else self.buffer.sample_uniform(self.args.critic_batch_size)
        )
        theta_t, theta_next, rewards, terminations = self._gather_batch(indices)
        head_before = self.agent.critic.head_weight.detach().clone()

        self.optimizer.zero_grad(set_to_none=False)
        loss, td, targets, prediction, clip_fraction = self.loss_fn(theta_t, theta_next, rewards, terminations)
        loss.backward()
        if self.args.critic_grad_clip_q0 > 0.0:
            q0_norm = nn.utils.clip_grad_norm_(self.q0_all_params, self.args.critic_grad_clip_q0, foreach=True)
        else:
            q0_norm = nn.utils.clip_grad_norm_(self.q0_all_params, float("inf"), foreach=True)
        if self.args.critic_grad_clip_trunk > 0.0:
            trunk_norm = nn.utils.clip_grad_norm_(self.trunk_params, self.args.critic_grad_clip_trunk, foreach=True)
        else:
            trunk_norm = nn.utils.clip_grad_norm_(self.trunk_params, float("inf"), foreach=True)
        self.optimizer.step()

        with torch.no_grad():
            if self.use_lap:
                absolute_td = td.max(1).values
                priorities = absolute_td.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
                self.buffer.update_priorities(indices, priorities)
                torch.maximum(self.buffer.max_priority, priorities.max(), out=self.buffer.max_priority)
            torch.minimum(self.running_min, targets.min(), out=self.running_min)
            torch.maximum(self.running_max, targets.max(), out=self.running_max)
            q_mean_twin = 0.5 * (prediction[:, 0] + prediction[:, 1])
            step_metrics = torch.stack(
                (
                    loss.detach(),
                    q_mean_twin.mean(),
                    q_mean_twin.std(unbiased=False),
                    (prediction[:, 0] - prediction[:, 1]).abs().mean(),
                    targets.mean(),
                    td.mean(),
                    clip_fraction,
                    q0_norm,
                    trunk_norm,
                    (self.agent.critic.head_weight - head_before).square().mean().sqrt(),
                )
            )
            self.block_metrics.add_(step_metrics)

    def _block_step(self):
        self.block_metrics.zero_()
        for _ in range(self.args.critic_graph_block_size):
            self._single_step()
        self.block_metrics.div_(float(self.args.critic_graph_block_size))

    def capture(self):
        state_tensors = [
            self.buffer.priority,
            self.buffer.max_priority,
            self.running_min,
            self.running_max,
            self.block_metrics,
        ]
        self.block_graph = capture_steps(
            [self._block_step],
            optimizers=[self.optimizer],
            state_tensors=state_tensors,
        )[0]

    @torch.no_grad()
    def hard_update(self):
        self.agent.critic_target.load_state_dict(self.agent.critic.state_dict())
        self.min_target.copy_(self.running_min)
        self.max_target.copy_(self.running_max)
        if self.use_lap and self.buffer.size > 0:
            self.buffer.max_priority.copy_(self.buffer.priority[: self.buffer.size].max())
        self.target_version += 1

    def train_rollout(self) -> tuple[torch.Tensor, int]:
        if self.block_graph is None:
            self.capture()
        blk = self.args.critic_graph_block_size
        raw_updates = int(round((self.buffer.size / float(self.args.critic_batch_size)) * self.args.critic_epochs_per_rollout))
        target_updates = min(self.args.critic_max_updates_per_rollout, max(blk, raw_updates))
        num_blocks = max(1, (target_updates + blk - 1) // blk)
        total_updates = num_blocks * blk

        metrics_acc = torch.zeros_like(self.block_metrics)
        for _ in range(num_blocks):
            self.replay_window.replay(self.block_graph)
            metrics_acc.add_(self.block_metrics)
            self.updates += blk
            self.sampled_examples += blk * self.args.critic_batch_size
            if self.sampled_examples >= self.next_target_update:
                self.hard_update()
                while self.next_target_update <= self.sampled_examples:
                    self.next_target_update += self.args.target_update_samples
        return metrics_acc / float(num_blocks), total_updates


class WeightActorTrainer:
    """Closed-form diagonal-Gaussian natural-gradient actor with sequential twin-gated CRN line searches."""

    def __init__(self, agent: WeightAgent, args: Args, device: torch.device):
        self.agent = agent
        self.args = args
        self.device = device
        self.layout = agent.layout

    def _critic_scalar(self, c: torch.Tensor) -> torch.Tensor:
        if self.args.actor_twin_reduce == "min":
            return c.min(dim=1).values
        return 0.5 * (c[:, 0] + c[:, 1])

    def _compute_antithetic_gradients(self, mu: torch.Tensor, sigma: torch.Tensor):
        args = self.args
        pairs = args.actor_grad_pairs
        chunk = min(args.actor_grad_chunk, pairs)
        num_chunks = (pairs + chunk - 1) // chunk
        pdim = self.layout.param_dim

        g_mu_acc = torch.zeros(pdim, dtype=torch.float32, device=self.device)
        g_ls_acc = torch.zeros(pdim, dtype=torch.float32, device=self.device)
        g_mu_c1_acc = torch.zeros(pdim, dtype=torch.float32, device=self.device)
        g_mu_c2_acc = torch.zeros(pdim, dtype=torch.float32, device=self.device)
        g_ls_layer_chunks = []
        total_pairs = 0

        critic = self.agent.critic
        prev_req = [p.requires_grad for p in critic.parameters()]
        for p in critic.parameters():
            p.requires_grad_(False)
        try:
            for c_idx in range(num_chunks):
                cur = min(chunk, pairs - total_pairs)
                eps = torch.randn(cur, pdim, dtype=torch.float32, device=self.device)
                delta = eps * sigma.unsqueeze(0)
                theta_pos = (mu.unsqueeze(0) + delta).detach().requires_grad_(True)
                theta_neg = (mu.unsqueeze(0) - delta).detach().requires_grad_(True)
                theta_cat = torch.cat((theta_pos, theta_neg), dim=0)
                out = critic(theta_cat, input_noise_std=0.0)

                if c_idx == 0:
                    # Measure twin gradient agreement on chunk 0 (fast, zero extra chunks).
                    g1_pos, g1_neg = torch.autograd.grad(
                        out[:, 0].sum(), (theta_pos, theta_neg), retain_graph=True
                    )
                    g2_pos, g2_neg = torch.autograd.grad(
                        out[:, 1].sum(), (theta_pos, theta_neg), retain_graph=(args.actor_twin_reduce == "min")
                    )
                    g_mu_c1_acc.add_(0.5 * (g1_pos + g1_neg).sum(dim=0))
                    g_mu_c2_acc.add_(0.5 * (g2_pos + g2_neg).sum(dim=0))
                    if args.actor_twin_reduce == "mean":
                        g_pos = 0.5 * (g1_pos + g2_pos)
                        g_neg = 0.5 * (g1_neg + g2_neg)
                    else:
                        val = self._critic_scalar(out)
                        g_pos, g_neg = torch.autograd.grad(val.sum(), (theta_pos, theta_neg))
                else:
                    val = self._critic_scalar(out)
                    g_pos, g_neg = torch.autograd.grad(val.sum(), (theta_pos, theta_neg))

                g_mu_acc.add_(0.5 * (g_pos + g_neg).sum(dim=0))
                chunk_g_ls_per_pair = 0.5 * (g_pos - g_neg) * delta  # exact d/d(log_sigma) per pair
                g_ls_acc.add_(chunk_g_ls_per_pair.sum(dim=0))
                # Track per-layer chunk means to estimate g_ls SNR cleanly
                layer_sum = torch.stack(
                    [chunk_g_ls_per_pair[:, sl].sum(dim=-1).mean() for sl in self.layout.slices]
                )
                g_ls_layer_chunks.append(layer_sum)
                total_pairs += cur
        finally:
            for p, r in zip(critic.parameters(), prev_req):
                p.requires_grad_(r)

        inv_n = 1.0 / float(total_pairs)
        g_mu = g_mu_acc * inv_n
        g_ls = g_ls_acc * inv_n
        u1 = sigma * g_mu_c1_acc
        u2 = sigma * g_mu_c2_acc
        twin_grad_cos = F.cosine_similarity(u1.unsqueeze(0), u2.unsqueeze(0), eps=1e-12).squeeze(0)

        if len(g_ls_layer_chunks) > 1:
            stacked = torch.stack(g_ls_layer_chunks, dim=0)  # (C, 6)
            sig_sq = stacked.mean(0).square().sum()
            noise_sq = (stacked.var(0, unbiased=True) / float(len(g_ls_layer_chunks))).sum().clamp_min(1e-12)
            g_ls_snr = (sig_sq / noise_sq).sqrt()
        else:
            g_ls_snr = torch.zeros((), dtype=torch.float32, device=self.device)
        return g_mu, g_ls, twin_grad_cos, g_ls_snr

    @torch.no_grad()
    def _eval_antithetic_twins(self, mu: torch.Tensor, sigma: torch.Tensor, eps_val: torch.Tensor) -> torch.Tensor:
        """Evaluate critic twins on M_val antithetic pairs, returning (M_val, 2) pair-averaged values."""
        m_val = eps_val.shape[0]
        chunk = min(self.args.actor_grad_chunk, m_val)
        outs = []
        for start in range(0, m_val, chunk):
            e = eps_val[start : start + chunk]
            delta = e * sigma.unsqueeze(0)
            c_pos = self.agent.critic(mu.unsqueeze(0) + delta, input_noise_std=0.0)
            c_neg = self.agent.critic(mu.unsqueeze(0) - delta, input_noise_std=0.0)
            outs.append(0.5 * (c_pos + c_neg))
        return torch.cat(outs, dim=0)

    def _twin_gate_stats(self, c_cand: torch.Tensor, c_base: torch.Tensor):
        diff = c_cand - c_base  # (M_val, 2)
        mean_gain = diff.mean(dim=0)
        se = diff.std(dim=0, unbiased=True) / math.sqrt(float(diff.shape[0]))
        return mean_gain, se

    def update(self, critic_trainer: WeightCriticTrainer) -> dict[str, torch.Tensor]:
        args = self.args
        agent = self.agent
        layout = self.layout
        mu_old = agent.mu.clone()
        sigma_old = agent.sigma_full.clone()
        log_sigma_old = agent.log_sigma_param.clone()

        g_mu, g_ls, twin_grad_cos, g_ls_snr = self._compute_antithetic_gradients(mu_old, sigma_old)

        # Layer shares of Fisher-normed mu gradient u_mu = sigma * g_mu
        u_mu = sigma_old * g_mu
        u_mu_sq = u_mu.square()
        u_mu_norm_sq = u_mu_sq.sum().clamp_min(1e-24)
        u_mu_norm = u_mu_norm_sq.sqrt()
        share_1 = (u_mu_sq[layout.w1_sl].sum() + u_mu_sq[layout.b1_sl].sum()) / u_mu_norm_sq
        share_2 = (u_mu_sq[layout.w2_sl].sum() + u_mu_sq[layout.b2_sl].sum()) / u_mu_norm_sq
        share_3 = (u_mu_sq[layout.w3_sl].sum() + u_mu_sq[layout.b3_sl].sum()) / u_mu_norm_sq

        # 1. Sequential mu trust-region step + twin-gated CRN line search
        r_mu = math.sqrt(2.0 * args.delta_kl_mu)
        step_mu_full = (r_mu / u_mu_norm) * (sigma_old * u_mu) if float(u_mu_norm) > 1e-12 else torch.zeros_like(mu_old)

        eps_val_mu = torch.randn(args.actor_val_pairs, layout.param_dim, dtype=torch.float32, device=self.device)
        c_base_mu = self._eval_antithetic_twins(mu_old, sigma_old, eps_val_mu)

        best_alpha_mu = 0.0
        best_score_mu = -float("inf")
        best_gain_mu = torch.zeros(2, dtype=torch.float32, device=self.device)
        if float(u_mu_norm) > 1e-12:
            for alpha in (1.0, 0.5, 0.25, 0.125):
                mu_cand = mu_old + alpha * step_mu_full
                c_cand = self._eval_antithetic_twins(mu_cand, sigma_old, eps_val_mu)
                gain, se = self._twin_gate_stats(c_cand, c_base_mu)
                passes = bool((gain[0] > args.actor_gain_se_mu * se[0]) and (gain[1] > args.actor_gain_se_mu * se[1]))
                score = float(torch.minimum(gain[0], gain[1]))
                if passes and score > best_score_mu:
                    best_score_mu = score
                    best_alpha_mu = alpha
                    best_gain_mu = gain

        mu_new = mu_old + best_alpha_mu * step_mu_full
        kl_mu = 0.5 * ((mu_new - mu_old) / sigma_old).square().sum()

        # 2. Sequential log_sigma trust-region step at mu_new + separate twin-gated CRN line search
        best_alpha_sigma = 0.0
        best_gain_sigma = torch.zeros(2, dtype=torch.float32, device=self.device)
        log_sigma_new = log_sigma_old.clone()

        if args.sigma_mode != "fixed" and args.delta_kl_sigma > 0.0:
            if args.sigma_mode == "per_layer":
                g_ls_layer = torch.stack([g_ls[sl].sum() for sl in layout.slices])
                d_ls = (g_ls_layer + args.ent_coef * layout.layer_sizes_f) / (2.0 * layout.layer_sizes_f)
                fisher_norm = (layout.layer_sizes_f * d_ls.square()).sum().sqrt()
            else:
                d_ls_raw = 0.5 * (g_ls + args.ent_coef)
                if args.sigma_per_weight_shrink > 0.0:
                    layer_means = torch.stack([d_ls_raw[sl].mean() for sl in layout.slices])
                    d_ls = (1.0 - args.sigma_per_weight_shrink) * d_ls_raw + args.sigma_per_weight_shrink * layer_means[layout.layer_index]
                else:
                    d_ls = d_ls_raw
                fisher_norm = d_ls.square().sum().sqrt()

            if float(fisher_norm) > 1e-12:
                step_ls_full = (math.sqrt(args.delta_kl_sigma) / fisher_norm) * d_ls
                step_ls_full = step_ls_full.clamp(-args.max_dls_step, args.max_dls_step)

                eps_val_sig = torch.randn(args.actor_val_pairs, layout.param_dim, dtype=torch.float32, device=self.device)
                c_base_sig = self._eval_antithetic_twins(mu_new, sigma_old, eps_val_sig)
                best_score_sig = -float("inf")
                for alpha in (1.0, 0.5, 0.25):
                    ls_cand = (log_sigma_old + alpha * step_ls_full).clamp(agent.log_sigma_min, agent.log_sigma_max)
                    sig_cand = agent.sigma_vector(ls_cand)
                    c_cand = self._eval_antithetic_twins(mu_new, sig_cand, eps_val_sig)
                    gain, se = self._twin_gate_stats(c_cand, c_base_sig)
                    passes = bool((gain[0] > args.actor_gain_se_sigma * se[0]) and (gain[1] > args.actor_gain_se_sigma * se[1]))
                    score = float(torch.minimum(gain[0], gain[1]))
                    if passes and score > best_score_sig:
                        best_score_sig = score
                        best_alpha_sigma = alpha
                        best_gain_sigma = gain
                        log_sigma_new = ls_cand

        # Apply accepted updates & exact affine transport of online critic standardization
        with torch.no_grad():
            agent.mu.copy_(mu_new)
            agent.log_sigma_param.copy_(log_sigma_new)
            agent.sync_sigma_full()
            sigma_new = agent.sigma_full
            kl_sigma = 0.5 * (
                (sigma_old / sigma_new).square() - 1.0 + 2.0 * (sigma_new.log() - sigma_old.log())
            ).sum()
            agent.critic.transport(agent.mu, agent.sigma_full, optimizer=critic_trainer.optimizer)

        return {
            "actor/kl_mu": kl_mu,
            "actor/kl_sigma": kl_sigma,
            "actor/alpha_mu": torch.tensor(best_alpha_mu, dtype=torch.float32, device=self.device),
            "actor/alpha_sigma": torch.tensor(best_alpha_sigma, dtype=torch.float32, device=self.device),
            "actor/val_gain_mu_c1": best_gain_mu[0],
            "actor/val_gain_mu_c2": best_gain_mu[1],
            "actor/val_gain_sigma_c1": best_gain_sigma[0],
            "actor/val_gain_sigma_c2": best_gain_sigma[1],
            "actor/twin_grad_cosine": twin_grad_cos,
            "actor/g_mu_fisher_norm": u_mu_norm,
            "actor/g_ls_snr": g_ls_snr,
            "actor/layer_grad_share_1": share_1,
            "actor/layer_grad_share_2": share_2,
            "actor/layer_grad_share_3": share_3,
        }


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("q_sale_weight_critic_v1 requires CUDA")
    if not (0.0 <= args.rho < 1.0):
        raise ValueError("rho must lie in [0, 1)")
    if args.env_backend not in {"auto", "native", "threaded", "sync"}:
        raise ValueError("invalid env_backend")
    positive = (
        args.num_envs,
        args.num_steps,
        args.actor_hidden_dim,
        args.critic_hidden_dim,
        args.critic_batch_size,
        args.critic_max_updates_per_rollout,
        args.critic_graph_block_size,
        args.target_update_samples,
        args.history_span,
        args.actor_grad_pairs,
        args.actor_grad_chunk,
        args.actor_val_pairs,
        args.env_threads,
        args.init_w3_gain,
        args.init_sigma_hidden_scale,
        args.init_sigma_out_scale,
    )
    if min(positive) <= 0:
        raise ValueError("batch/network/scale arguments must be positive")
    if args.critic_epochs_per_rollout <= 0.0:
        raise ValueError("critic_epochs_per_rollout must be positive")
    if args.critic_max_updates_per_rollout % args.critic_graph_block_size != 0:
        raise ValueError("critic_max_updates_per_rollout must be divisible by critic_graph_block_size")
    if not (0.0 <= args.lap_alpha <= 1.0):
        raise ValueError("lap_alpha must lie in [0, 1]")
    if args.delta_kl_mu <= 0.0 or args.delta_kl_sigma < 0.0:
        raise ValueError("delta_kl_mu must be positive; delta_kl_sigma nonnegative")
    if args.sigma_min_ratio <= 0.0 or args.sigma_max_ratio < args.sigma_min_ratio:
        raise ValueError("invalid sigma_min_ratio / sigma_max_ratio")
    args.batch_size = args.num_envs * args.num_steps
    return args


def make_training_env(args: Args, run_name: str):
    backend = args.env_backend
    if backend == "auto":
        backend = "native" if args.env_id in NATIVE_TASKS and gym.__version__ == "0.29.1" else "sync"
    return make_mujoco_vector_env(
        args.env_id,
        args.num_envs,
        backend=backend,
        num_threads=min(args.env_threads, args.num_envs),
        capture_video=args.capture_video,
        run_name=run_name,
    )


def compute_mc_returns(
    rewards: torch.Tensor,
    terminations: torch.Tensor,
    truncations: torch.Tensor,
    bootstrap_values: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Exact backward discounted return over a (T, N) rollout for leak-free prefit holdout R^2."""
    steps, envs = rewards.shape
    returns = torch.empty_like(rewards)
    running = bootstrap_values[-1]
    for t in range(steps - 1, -1, -1):
        alive = 1.0 - terminations[t]
        trunc = truncations[t]
        next_val = torch.where(trunc > 0.5, bootstrap_values[t], running)
        running = rewards[t] + gamma * alive * next_val
        returns[t] = running
    return returns


def save_checkpoint(run_dir: Path, payload: dict, reason: str):
    path = run_dir / "checkpoint.pt"
    tmp = run_dir / "checkpoint.pt.tmp"
    payload["checkpoint_reason"] = reason
    torch.save(payload, tmp)
    os.replace(tmp, path)
    step = payload["global_step"]
    archive = run_dir / f"checkpoint_{step}.pt"
    if not archive.exists():
        os.link(path, archive)
    print(f"checkpoint saved: {path} ({reason}, step={step})", flush=True)


def main():
    args = validate_args(tyro.cli(Args))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="highest",
        allow_tf32=False,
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
            raise ValueError("q_sale_weight_critic_v1 expects flat observations")

        agent = WeightAgent(envs, args, device)
        rollout_engine = GPURolloutEngine(agent, args, device)
        buffer = WeightReplayBuffer(
            args.history_span,
            args.num_steps,
            args.num_envs,
            agent.layout.param_dim,
            agent.state_dim,
            device,
        )
        critic_trainer = WeightCriticTrainer(agent, buffer, args, device)
        actor_trainer = WeightActorTrainer(agent, args, device)

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            store_transition_observations=False,
            non_blocking=args.non_blocking_transfers,
            fields={"raw_rewards": (1,)},
        )
        resources.callback(transfer.close)

        obs_norm = TrackingPooledObsNorm(args.num_envs, obs_shape)
        rew_norm = PooledRewardNorm(args.num_envs, args.gamma)

        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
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
            global_step, suppress = warm.transitions, warm.suppress_mask
            raw_obs_np = obs_norm.raw.copy()
        else:
            raw, _ = envs.reset(seed=args.seed)
            raw_obs_np = np.asarray(raw, dtype=np.float32).copy()
            obs_norm.normalize(raw_obs_np)
            global_step = 0

        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        print(
            f"initialized WeightCritic v1: P={agent.layout.param_dim}, q0_lr={critic_trainer.q0_lr:.2e}, "
            f"rho={args.rho}, K={args.history_span}, sigma_mode={args.sigma_mode}",
            flush=True,
        )

        # Rollout-frozen PooledObsNorm snapshot (exact within-rollout observation frame)
        frame_mean = obs_norm.means[0].astype(np.float32).copy()
        frame_std = np.sqrt(obs_norm.variances[0] + obs_norm.epsilon).astype(np.float32).copy()
        rollout_engine.set_obs_frame(frame_mean, frame_std)
        critic_trainer.set_obs_frame(frame_mean, frame_std)

        prev_term_np = np.zeros(args.num_envs, dtype=np.float32)
        raw_obs_stage = np.empty((args.num_steps, args.num_envs) + obs_shape, dtype=np.float32)
        next_checkpoint = args.checkpoint_interval
        interval_start, interval_step = time.perf_counter(), global_step
        last_saved_step = -1

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break

            rollout_engine.begin_rollout()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    raw_obs_stage[step] = raw_obs_np
                    actions = rollout_engine.step_act(raw_obs_np, prev_term_np)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                with timer.span("normalize_transfer", use_cuda=False):
                    norm_rew = rew_norm.normalize(raw_rewards, terminated)
                    transfer.push(
                        step,
                        norm_rew,
                        terminated,
                        truncated,
                        raw_rewards=np.asarray(raw_rewards, dtype=np.float32)[:, None],
                    )
                    raw_obs_np = np.asarray(raw_next, dtype=np.float32)
                    prev_term_np = np.asarray(terminated, dtype=np.float32)
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        value = float(info["episode"]["r"])
                        writer.add_scalar("charts/episodic_return", value, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        print(f"global_step={global_step}, episodic_return={value}", flush=True)

            rollout_engine.finalize_rollout_tail(prev_term_np)

            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                b_raw_rew = batch.fields["raw_rewards"].squeeze(-1)  # (T, N)
                b_term = batch.terminations  # (T, N)
                b_trunc = batch.truncations  # (T, N)

                # Leak-free out-of-sample prefit evaluation of C(theta) on the brand-new rollout
                prefit_preds = []
                flat_thetas = rollout_engine.rollout_thetas[: args.num_steps].reshape(args.batch_size, -1)
                for s0 in range(0, args.batch_size, 512):
                    c_out = agent.critic(flat_thetas[s0 : s0 + 512], input_noise_std=0.0)
                    prefit_preds.append(0.5 * (c_out[:, 0] + c_out[:, 1]))
                prefit_v = torch.cat(prefit_preds, dim=0).view(args.num_steps, args.num_envs)
                tail_c = agent.critic(rollout_engine.rollout_thetas[args.num_steps], input_noise_std=0.0)
                tail_v = 0.5 * (tail_c[:, 0] + tail_c[:, 1])
                boot_v = torch.cat((prefit_v[1:], tail_v.unsqueeze(0)), dim=0)
                mc_returns = compute_mc_returns(b_raw_rew, b_term, b_trunc, boot_v, args.gamma)
                prefit_holdout_r2 = explained_variance(prefit_v.flatten(), mc_returns.flatten())

                # Add rollout to GPU ring buffer with its exact rollout observation frame
                rollout_mean_t = rollout_engine.obs_mean.clone()
                rollout_std_t = rollout_engine.obs_std.clone()
                buffer.add_rollout(
                    rollout_engine.rollout_thetas,
                    batch.fields["raw_rewards"],
                    batch.terminations,
                    rollout_mean_t,
                    rollout_std_t,
                    use_lap=(args.critic_loss == "lap_huber"),
                )

                # Batch-update PooledObsNorm for the next rollout and transport current frame + mu
                old_mean_t = rollout_mean_t
                old_std_t = rollout_std_t
                for step in range(args.num_steps):
                    obs_norm.normalize(raw_obs_stage[step])
                new_mean_np = obs_norm.means[0].astype(np.float32).copy()
                new_std_np = np.sqrt(obs_norm.variances[0] + obs_norm.epsilon).astype(np.float32).copy()
                obs_norm_drift = float(
                    max(
                        np.max(np.abs(new_mean_np - frame_mean) / np.maximum(frame_std, 1e-6)),
                        np.max(np.abs(new_std_np - frame_std) / np.maximum(frame_std, 1e-6)),
                    )
                )
                frame_mean, frame_std = new_mean_np, new_std_np
                rollout_engine.set_obs_frame(frame_mean, frame_std)
                critic_trainer.set_obs_frame(frame_mean, frame_std)
                if args.transport_obs_norm:
                    new_mean_t = rollout_engine.obs_mean
                    new_std_t = rollout_engine.obs_std
                    mu_transported = agent.layout.transport_input_layer(
                        agent.mu, old_mean_t, old_std_t, new_mean_t, new_std_t
                    )
                    agent.mu.copy_(mu_transported)
                    agent.critic.transport_obs_frame(
                        old_mean_t, old_std_t, new_mean_t, new_std_t, optimizer=critic_trainer.optimizer
                    )
                    agent.critic_target.transport_obs_frame(
                        old_mean_t, old_std_t, new_mean_t, new_std_t, optimizer=None
                    )

            if stopping["signal"] is not None:
                break

            with timer.span("critic"):
                critic_metrics, critic_updates_this_iter = critic_trainer.train_rollout()

            actor_metrics = {}
            with timer.span("update"):
                if iteration >= args.actor_warmup_rollouts:
                    actor_metrics = actor_trainer.update(critic_trainer)

            with timer.span("diagnostics"), torch.no_grad():
                sig_full = agent.sigma_full
                layout = agent.layout
                diag = {
                    **{f"critic/{name}": val for name, val in zip(critic_trainer.metric_names, critic_metrics)},
                    "critic/prefit_holdout_r2": prefit_holdout_r2,
                    "critic/prefit_v_mean": prefit_v.mean(),
                    "critic/mc_return_mean": mc_returns.mean(),
                    "critic/mc_return_std": mc_returns.std(unbiased=False),
                    "sigma/mean": sig_full.mean(),
                    "sigma/min": sig_full.min(),
                    "sigma/max": sig_full.max(),
                    "sigma/layer1_mean": sig_full[layout.w1_sl].mean(),
                    "sigma/layer2_mean": sig_full[layout.w2_sl].mean(),
                    "sigma/layer3_mean": sig_full[layout.w3_sl].mean(),
                    "policy/mu_rms": agent.mu.square().mean().sqrt(),
                    "policy/mu_w3_rms": agent.mu[layout.w3_sl].square().mean().sqrt(),
                    "targets/minimum": critic_trainer.min_target,
                    "targets/maximum": critic_trainer.max_target,
                    **actor_metrics,
                }
                logged = gather_metrics(diag)

            for name, value in logged.items():
                if name != "critic/prefit_holdout_r2" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}: {value}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("diagnostics/obs_norm_drift", obs_norm_drift, global_step)
            writer.add_scalar("training/critic_updates_iter", critic_updates_this_iter, global_step)
            writer.add_scalar("training/critic_updates_total", critic_trainer.updates, global_step)
            writer.add_scalar("training/target_version", critic_trainer.target_version, global_step)
            writer.add_scalar("training/buffer_size", buffer.size, global_step)
            now = time.perf_counter()
            sps = global_step / (now - start_time)
            interval_sps = (global_step - interval_step) / max(now - interval_start, 1e-6)
            writer.add_scalar("charts/SPS", sps, global_step)
            writer.add_scalar("charts/interval_SPS", interval_sps, global_step)
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(
                f"iter={iteration} step={global_step} SPS={int(sps)} interval_SPS={int(interval_sps)} "
                f"r2={logged['critic/prefit_holdout_r2']:.3f} td={logged['critic/absolute_td']:.2f} "
                f"tcos={logged.get('actor/twin_grad_cosine', 0.0):.3f} amu={logged.get('actor/alpha_mu', 0.0):.3f}",
                flush=True,
            )
            interval_start, interval_step = time.perf_counter(), global_step

            checkpoint_due = bool(args.checkpoint_interval and global_step >= next_checkpoint)
            if args.save_model and (checkpoint_due or stopping["signal"] is not None):
                reason = "signal" if stopping["signal"] is not None else "periodic"
                save_checkpoint(
                    run_dir,
                    {
                        "version": 1,
                        "implementation_sha256": IMPLEMENTATION_SHA256,
                        "args": vars(args),
                        "global_step": global_step,
                        "iteration": iteration,
                        "agent": {k: v.detach().cpu() for k, v in agent.state_dict().items()},
                        "obs_norm": {
                            "means": obs_norm.means.copy(),
                            "variances": obs_norm.variances.copy(),
                            "counts": obs_norm.counts.copy(),
                        },
                    },
                    reason,
                )
                last_saved_step = global_step
                while args.checkpoint_interval and next_checkpoint <= global_step:
                    next_checkpoint += args.checkpoint_interval
            if stopping["signal"] is not None:
                break

        if args.save_model and global_step != last_saved_step:
            reason = "signal" if stopping["signal"] is not None else "final"
            save_checkpoint(
                run_dir,
                {
                    "version": 1,
                    "implementation_sha256": IMPLEMENTATION_SHA256,
                    "args": vars(args),
                    "global_step": global_step,
                    "iteration": iteration,
                    "agent": {k: v.detach().cpu() for k, v in agent.state_dict().items()},
                    "obs_norm": {
                        "means": obs_norm.means.copy(),
                        "variances": obs_norm.variances.copy(),
                        "counts": obs_norm.counts.copy(),
                    },
                },
                reason,
            )


if __name__ == "__main__":
    main()
