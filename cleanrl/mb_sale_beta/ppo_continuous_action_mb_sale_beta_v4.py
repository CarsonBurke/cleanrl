# Multi-Batch SALE Beta RL v4 (MB-SALE-Beta v4).
#
# Built on v3_wide512_softpess (all-time repo #1 AUC: 16,282, 7-8M p50=18,614, max=18,817),
# targeting 20,000-25,000+ on HalfCheetah-v4 at 3x-4x higher throughput (~11-15k+ SPS) by
# fixing all four diagnosed ceilings of v2/v3:
# 1. Scale-Adaptive Mean-Seeking Critic + Annealed Wide LN Encoder + Raw Obs:
#    - Replaces fixed delta=1.0 LAP Huber (which was 50-89% pure L1 median-biased at Q~3,850!)
#      with adaptive delta = max(1.0, 0.5 * r_bar) where r_bar = EMA(|Q|*(1-gamma)), plus
#      critic grad clipping (10.0) and gamma-matched q_scale = r_bar.clamp_min(5.0).
#    - Upgrades SALE Encoder to hdim=512 with LayerNorm and cosine-annealed encoder_lr (3e-4->5e-5).
#    - Uses raw observations by default (matching 19.3k TD7 runs, eliminating retroactive norm drift).
# 2. Fast Multi-Batch Engine (~3x-4x SPS):
#    - K=32 (decay=0.92), 128c/64a @ bs=512, block=32, target_update_rollouts=2, BF16 target refresh,
#      exact 1-step temporal shift reuse for next_obs (patching done boundaries), 7-step Blelloch
#      parallel associative Retrace(lambda) scan, and fast FP32 analytic Beta KL.
# 3. Optional Multi-Step Contiguous Trajectory World-Model SALE (encoder_horizon=5):
#    - Exploits contiguous (K, T, E) trajectories in D_K to unroll z_k = zsa(avg_l1_norm(z_{k-1}), a)
#      for k=1..H, predicting both sg(zs(s_{t+k})) and scaled rewards r_{t+k-1} (done-masked).
# 4. Optional Heterogeneous Stride-Correlated Explorer Fleet + Decoupled Mode Trust Region:
#    - Seeds D_K with AR(1) stride-coherent gait probes on a subset of envs (4->2->0 by 7M, exact IS)
#      and replaces std-collapsing Beta KL with sigma-independent physical mode-step trust region.
import copy
import gc
import math
import os
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v1 import (
    MultiBatchTrajectoryRing,
    TrackingObsNorm,
    WideBetaActor,
    avg_l1_norm,
    make_training_env,
    raw_transition_observations,
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v2 import (
    beta_concentrations_full_torque_host,
    beta_shapes_full_torque,
    schedule_log_nu_target,
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v3 import (
    V3EnsembleCritic,
    schedule_cosine_lr_step,
)
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = True
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    num_envs: int = 16
    num_steps: int = 128
    gamma: float = 0.995
    gae_lambda: float = 0.95
    obs_norm: bool = False
    """raw observations by default (SALE avg_l1_norm + LN); True enables TrackingObsNorm"""

    # Fast Contiguous Multi-Batch Trajectory Ring D_K
    history_span: int = 32
    history_decay: float = 0.92
    min_slots: int = 2

    # High-Throughput Multi-Batch Retrace(lambda) + Scale-Adaptive Critic + Wide LN World-Model SALE
    critic_updates_per_rollout: int = 128
    """128 x 512 = 65,536 critic samples/rollout (exact UTD match to v3's 256 x 256 at 2x occupancy)"""
    target_update_rollouts: int = 2
    refresh_chunk_slots: int = 16
    refresh_bf16: bool = False
    """keep FP32 (TF32 matmuls) so Q~4,000 targets preserve 23-bit mantissa (BF16 ULP is 16-32 at Q~4k)"""
    critic_batch_size: int = 512
    critic_graph_block_size: int = 32
    num_critics: int = 4
    pess_mix: float = 0.5
    critic_ln: bool = True
    hidden_dim: int = 512
    zs_dim: int = 256
    encoder_hdim: int = 512
    encoder_ln: bool = True
    encoder_horizon: int = 1
    """1 = 1-step SALE; 5 = MR.Q 5-step contiguous trajectory dynamics + reward prediction"""
    encoder_horizon_discount: float = 0.8
    encoder_reward_coef: float = 0.25
    critic_lr: float = 3e-4
    critic_lr_min: float = 5e-5
    encoder_lr: float = 3e-4
    encoder_lr_min: float = 5e-5
    critic_grad_clip: float = 10.0
    next_policy_samples: int = 1
    retrace_lambda: float = 0.85
    target_range: bool = True
    min_priority: float = 1.0
    adaptive_huber_frac: float = 0.5
    """Huber delta = max(min_priority, adaptive_huber_frac * r_bar); 0.0 restores fixed min_priority"""
    lap_alpha: float = 0.4

    # Unified Multi-Batch Actor Objective + Optional Decoupled Physical Mode Trust Region
    actor_width: int = 256
    actor_lr: float = 3e-4
    actor_lr_min: float = 5e-5
    lr_anneal_start_step: int = 2000000
    actor_batch_size: int = 512
    policy_freq: int = 2
    pathwise_samples: int = 1
    max_grad_norm: float = 0.5
    conc_max: float = 500.0
    decoupled_trust_region: bool = False
    """False = FP32 analytic Beta KL; True = sigma-independent physical mode + log_nu trust region"""
    target_kl: float = 0.03
    target_mode_rms: float = 0.025
    target_log_nu_rms: float = 0.08
    kl_barrier_coef: float = 50.0
    init_beta_kl: float = 1.0
    dual_lr: float = 1e-2
    q_scale_floor: float = 5.0

    # Mode-Invariant Concentration Control
    nu_target_start: float = 40.0
    nu_target_end: float = 250.0
    nu_anneal_start_step: int = 1000000
    nu_anneal_end_step: int = 7000000
    init_alpha_nu: float = 0.01

    # Heterogeneous Stride-Correlated Explorer Fleet (exact Retrace IS, anneals to 0 by 7M)
    explorer_envs: int = 0
    """number of trailing envs running AR(1) stride-correlated mode exploration (0 disables; 4 recommended)"""
    explorer_rho: float = 0.85
    explorer_half_step: int = 5000000
    explorer_end_step: int = 7000000

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    capture_video: bool = False
    batch_size: int = 0
    num_iterations: int = 0


class IdentityObsNorm:
    """Drop-in TrackingObsNorm replacement passing raw float32 observations unchanged."""

    def __init__(self, num_envs: int, obs_shape):
        self.num_envs = num_envs
        self.obs_shape = tuple(obs_shape)
        self.epsilon = 1e-8
        self.means = np.zeros((num_envs,) + self.obs_shape, dtype=np.float32)
        self.variances = np.ones((num_envs,) + self.obs_shape, dtype=np.float32)
        self.raw = np.empty((num_envs,) + self.obs_shape, dtype=np.float32)

    def normalize(self, observations, rows=None, out_dtype=np.float32):
        arr = np.asarray(observations, dtype=np.float32)
        if rows is None:
            self.raw[...] = arr
        else:
            self.raw[rows] = arr
        return np.array(arr, dtype=out_dtype, copy=True)

    def normalize_step(self, raw_next, terminations, truncations, infos, out_dtype=np.float32):
        return self.normalize(raw_next, out_dtype=out_dtype), None


def exact_beta_kl_fp32(old_alpha: torch.Tensor, old_beta: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Fast FP32 analytic KL(old Beta || Beta) with straight-through non-negative clamp (exact digamma grads at conc=500)."""
    old_tot = old_alpha + old_beta
    tot = alpha + beta
    kl = (
        torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(tot)
        - torch.lgamma(old_alpha) - torch.lgamma(old_beta) + torch.lgamma(old_tot)
        + (old_alpha - alpha) * (torch.digamma(old_alpha) - torch.digamma(old_tot))
        + (old_beta - beta) * (torch.digamma(old_beta) - torch.digamma(old_tot))
    )
    kl_sum = kl.sum(-1)
    return kl_sum + (kl_sum.clamp_min(0.0) - kl_sum).detach()


def blelloch_retrace_scan(delta: torch.Tensor, done: torch.Tensor, c_act: torch.Tensor, gamma: float) -> torch.Tensor:
    """Exact O(log2 T) parallel suffix associative scan for Retrace(lambda) over (N, T, E)."""
    T = delta.shape[1]
    acc = delta.clone()
    if T <= 1:
        return acc
    g = torch.zeros_like(delta)
    g[:, :-1] = gamma * (1.0 - done[:, :-1]) * c_act[:, 1:]
    stride = 1
    while stride < T:
        acc_prev = acc[:, :-stride] + g[:, :-stride] * acc[:, stride:]
        g_prev = g[:, :-stride] * g[:, stride:]
        acc = torch.cat((acc_prev, acc[:, -stride:]), dim=1)
        g = torch.cat((g_prev, g[:, -stride:]), dim=1)
        stride *= 2
    return acc


class V4Encoder(nn.Module):
    """Wide SALE encoder with optional LayerNorm and auxiliary reward head for H-step MR.Q world modeling."""

    def __init__(self, state_dim: int, action_dim: int, zs_dim: int = 256, hdim: int = 512, use_ln: bool = True, reward_head: bool = False):
        super().__init__()
        self.use_ln = use_ln
        self.has_reward_head = reward_head
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)
        if use_ln:
            self.zs_ln1 = nn.LayerNorm(hdim)
            self.zs_ln2 = nn.LayerNorm(hdim)
            self.zsa_ln1 = nn.LayerNorm(hdim)
            self.zsa_ln2 = nn.LayerNorm(hdim)
        if reward_head:
            self.rew1 = nn.Linear(zs_dim, hdim // 2)
            self.rew2 = nn.Linear(hdim // 2, 1)

    def zs(self, state: torch.Tensor) -> torch.Tensor:
        h = self.zs1(state)
        if self.use_ln:
            h = self.zs_ln1(h)
        h = F.elu(h)
        h = self.zs2(h)
        if self.use_ln:
            h = self.zs_ln2(h)
        h = F.elu(h)
        return avg_l1_norm(self.zs3(h))

    def zsa(self, zs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        h = self.zsa1(torch.cat([zs, action], 1))
        if self.use_ln:
            h = self.zsa_ln1(h)
        h = F.elu(h)
        h = self.zsa2(h)
        if self.use_ln:
            h = self.zsa_ln2(h)
        h = F.elu(h)
        return self.zsa3(h)

    def predict_reward(self, zsa: torch.Tensor) -> torch.Tensor:
        return self.rew2(F.silu(self.rew1(zsa)))


class V4ActorQView:
    """Detached persistent views of critic + fixed_encoder (with optional LN) for CUDA-graph-safe pathwise grads."""

    def __init__(self, agent: "V4Agent"):
        self.agent = agent
        self.use_ln = agent.fixed_encoder.use_ln
        self.critic_params = {n: p.detach() for n, p in agent.critic.named_parameters()}
        self.critic_bufs = {n: b.detach() for n, b in agent.critic.named_buffers()}
        self.enc_params = {n: p.detach() for n, p in agent.fixed_encoder.named_parameters()}

    def __call__(self, observations: torch.Tensor, actions: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        p = self.enc_params
        h = F.linear(torch.cat((zs, actions), dim=1), p["zsa1.weight"], p["zsa1.bias"])
        if self.use_ln:
            h = F.layer_norm(h, (h.shape[-1],), p["zsa_ln1.weight"], p["zsa_ln1.bias"], 1e-5)
        h = F.elu(h)
        h = F.linear(h, p["zsa2.weight"], p["zsa2.bias"])
        if self.use_ln:
            h = F.layer_norm(h, (h.shape[-1],), p["zsa_ln2.weight"], p["zsa_ln2.bias"], 1e-5)
        h = F.elu(h)
        zsa = F.linear(h, p["zsa3.weight"], p["zsa3.bias"])
        return torch.func.functional_call(
            self.agent.critic, (self.critic_params, self.critic_bufs), (observations, actions, zsa, zs)
        )


class HostV4BetaActor:
    """Fused C host mirror of fixed_encoder.zs (with optional LayerNorm) + WideBetaActor."""

    def __init__(self, actor: WideBetaActor, encoder: V4Encoder, num_envs: int):
        self.use_ln = encoder.use_ln
        self.encoder_mod = encoder
        self.stem = make_host_mirror(actor.stem, num_envs)
        self.encoder = tuple(make_host_mirror(nn.Sequential(layer), num_envs) for layer in (encoder.zs1, encoder.zs2, encoder.zs3))
        self.policy = make_host_mirror(actor.policy, num_envs)
        width = actor.stem[0].out_features
        hdim = encoder.zs1.out_features
        zs_dim = encoder.zs3.out_features
        self.joint = np.empty((num_envs, width + zs_dim), dtype=np.float32)
        self.hidden, self.zs = self.joint[:, :width], self.joint[:, width:]
        self.negative = np.empty((num_envs, hdim), dtype=np.float32)
        self.h_mag = np.empty((num_envs, width), dtype=np.float32)
        self.z_mag = np.empty((num_envs, zs_dim), dtype=np.float32)
        self.scale = np.empty((num_envs, 1), dtype=np.float32)
        self.ln1_w = np.ones((1, hdim), dtype=np.float32)
        self.ln1_b = np.zeros((1, hdim), dtype=np.float32)
        self.ln2_w = np.ones((1, hdim), dtype=np.float32)
        self.ln2_b = np.zeros((1, hdim), dtype=np.float32)
        self.refresh()

    def refresh(self):
        for mirror in (self.stem, *self.encoder, self.policy):
            mirror.refresh()
        if self.use_ln:
            self.ln1_w[0] = self.encoder_mod.zs_ln1.weight.detach().cpu().numpy()
            self.ln1_b[0] = self.encoder_mod.zs_ln1.bias.detach().cpu().numpy()
            self.ln2_w[0] = self.encoder_mod.zs_ln2.weight.detach().cpu().numpy()
            self.ln2_b[0] = self.encoder_mod.zs_ln2.bias.detach().cpu().numpy()

    def _ln(self, x: np.ndarray, w: np.ndarray, b: np.ndarray):
        mean = x.mean(axis=1, keepdims=True)
        x -= mean
        var = (x * x).mean(axis=1, keepdims=True)
        x /= np.sqrt(var + np.float32(1e-5))
        x *= w
        x += b

    def _elu(self, values: np.ndarray):
        np.minimum(values, np.float32(0), out=self.negative)
        np.expm1(self.negative, out=self.negative)
        np.maximum(values, np.float32(0), out=values)
        np.add(values, self.negative, out=values)

    def _avg_l1(self, values: np.ndarray, mag_buf: np.ndarray, out: np.ndarray):
        np.abs(values, out=mag_buf)
        np.mean(mag_buf, axis=1, keepdims=True, out=self.scale)
        np.maximum(self.scale, np.float32(1e-8), out=self.scale)
        np.divide(values, self.scale, out=out)

    def __call__(self, observations: np.ndarray) -> np.ndarray:
        self._avg_l1(self.stem(observations), self.h_mag, self.hidden)
        first, second, third = self.encoder
        latent = first(observations)
        if self.use_ln:
            self._ln(latent, self.ln1_w, self.ln1_b)
        self._elu(latent)
        latent = second(latent)
        if self.use_ln:
            self._ln(latent, self.ln2_w, self.ln2_b)
        self._elu(latent)
        latent = third(latent)
        self._avg_l1(latent, self.z_mag, self.zs)
        return self.policy(self.joint)


class StrideExplorerFleet:
    """Heterogeneous AR(1) stride-coherent mode-perturbation fleet with exact Beta behavior law."""

    # Per-explorer ladder from gentle stride refinement to bold macroscopic gait jumps
    AMP_LADDER = (0.06, 0.10, 0.14, 0.18)
    NU_MULT_LADDER = (0.60, 0.45, 0.35, 0.25)

    def __init__(self, num_envs: int, action_dim: int, max_explorers: int, rho: float, half_step: int, end_step: int, rng: np.random.Generator):
        self.num_envs = num_envs
        self.action_dim = action_dim
        self.max_explorers = max_explorers
        self.rho = float(rho)
        self.noise_scale = math.sqrt(max(1e-8, 1.0 - self.rho * self.rho))
        self.half_step = int(half_step)
        self.end_step = int(end_step)
        self.rng = rng
        self.ou = np.zeros((num_envs, action_dim), dtype=np.float32)

    def active_count(self, global_step: int) -> int:
        if self.max_explorers <= 0 or global_step >= self.end_step:
            return 0
        if global_step >= self.half_step:
            return max(1, self.max_explorers // 2)
        return self.max_explorers

    def reset_done(self, terminated: np.ndarray, truncated: np.ndarray):
        if self.max_explorers <= 0:
            return
        done = np.logical_or(terminated, truncated)
        if np.any(done):
            self.ou[done] = 0.0

    def perturb(self, alpha: np.ndarray, beta: np.ndarray, global_step: int):
        n_exp = self.active_count(global_step)
        if n_exp <= 0:
            return alpha, beta, 0
        alpha = alpha.copy()
        beta = beta.copy()
        start = self.num_envs - n_exp
        for slot_i in range(n_exp):
            env_i = start + slot_i
            amp = self.AMP_LADDER[slot_i % len(self.AMP_LADDER)]
            nu_mult = self.NU_MULT_LADDER[slot_i % len(self.NU_MULT_LADDER)]
            eps = self.rng.standard_normal(self.action_dim).astype(np.float32)
            self.ou[env_i] = self.rho * self.ou[env_i] + self.noise_scale * amp * eps
            nu_base = np.maximum(alpha[env_i] + beta[env_i] - 2.0, np.float32(1e-4))
            mode_base = (alpha[env_i] - 1.0) / nu_base
            mode_exp = np.clip(mode_base + self.ou[env_i], np.float32(1e-3), np.float32(1.0 - 1e-3))
            nu_exp = np.minimum(nu_base, np.maximum(np.float32(4.0), nu_base * np.float32(nu_mult)))
            alpha[env_i] = 1.0 + mode_exp * nu_exp
            beta[env_i] = 1.0 + (1.0 - mode_exp) * nu_exp
        return alpha, beta, n_exp


class V4Agent(nn.Module):
    def __init__(self, envs, args: Args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("MB-SALE-Beta v4 requires a Box action space")
        low, high = np.asarray(space.low).reshape(-1), np.asarray(space.high).reshape(-1)
        self.action_shape = tuple(space.shape)
        self.action_dim = d = int(np.prod(space.shape))
        self.state_dim = int(np.prod(envs.single_observation_space.shape))
        self.nu_max = float(args.conc_max - 2.0)
        self.register_buffer("action_low", torch.as_tensor(low.copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.copy(), dtype=torch.float32))
        self.register_buffer("log_action_scale", (self.action_high - self.action_low).log())
        self.actor = WideBetaActor(self.state_dim, d, args.zs_dim, args.actor_width)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic = V3EnsembleCritic(self.state_dim, d, args.zs_dim, args.hidden_dim, args.num_critics, args.critic_ln)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.encoder = V4Encoder(
            self.state_dim, d, args.zs_dim, args.encoder_hdim, args.encoder_ln, reward_head=(args.encoder_horizon > 1)
        )
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(self.encoder).requires_grad_(False)

    def policy(self, observations: torch.Tensor, zs: torch.Tensor | None = None):
        zs = self.fixed_encoder.zs(observations) if zs is None else zs
        return beta_shapes_full_torque(self.actor(observations, zs), self.nu_max)

    def policy_target(self, observations: torch.Tensor, zs: torch.Tensor | None = None):
        zs = self.fixed_encoder_target.zs(observations) if zs is None else zs
        return beta_shapes_full_torque(self.actor_target(observations, zs), self.nu_max)


class V4MultiBatchTrainer:
    """High-throughput Multi-Batch Retrace(0.85) + Adaptive Huber + H-Step World-Model SALE + Decoupled Mode TR."""

    metric_names = (
        "encoder_loss",
        "encoder_rew_loss",
        "critic_loss",
        "q_mean",
        "target_mean",
        "twin_gap_mean",
        "absolute_td",
        "huber_linear_fraction",
        "huber_delta",
        "actor_q_mean",
        "actor_kl",
        "mode_step_rms",
        "actor_log_nu",
        "beta_kl",
        "alpha_nu",
        "q_scale",
        "critic_pre_norm",
        "actor_pre_norm",
    )

    def __init__(self, agent: V4Agent, buffer: MultiBatchTrajectoryRing, args: Args, device):
        self.agent, self.buffer, self.args, self.device = agent, buffer, args, device
        self.encoder_params = tuple(agent.encoder.parameters())
        self.critic_params = tuple(agent.critic.parameters())
        self.actor_params = tuple(agent.actor.parameters())

        # Persistent 0-d CUDA LR tensors so cosine annealing works live inside captured CUDA graphs (incl. encoder!)
        self.encoder_lr_tensor = torch.tensor(args.encoder_lr, device=device, dtype=torch.float32)
        self.critic_lr_tensor = torch.tensor(args.critic_lr, device=device, dtype=torch.float32)
        self.actor_lr_tensor = torch.tensor(args.actor_lr, device=device, dtype=torch.float32)
        self.encoder_optimizer = torch.optim.Adam(self.encoder_params, lr=self.encoder_lr_tensor, fused=True, eps=1e-8)
        self.critic_optimizer = torch.optim.Adam(self.critic_params, lr=self.critic_lr_tensor, fused=True, eps=1e-8)
        self.actor_optimizer = torch.optim.Adam(self.actor_params, lr=self.actor_lr_tensor, fused=True, eps=1e-8)
        self.critic_view = V4ActorQView(agent)

        self.obs_means = torch.zeros(args.num_envs, agent.state_dim, device=device)
        self.obs_scales = torch.ones_like(self.obs_means)
        self.min_target = torch.full((), -1e8, device=device)
        self.max_target = torch.full((), 1e8, device=device)
        self.running_min = torch.full((), 1e8, device=device)
        self.running_max = torch.full((), -1e8, device=device)
        self.r_bar = torch.full((), args.q_scale_floor, device=device, dtype=torch.float32)
        self.log_beta_kl = torch.tensor(math.log(args.init_beta_kl), device=device, dtype=torch.float32)
        self.log_alpha_nu = torch.tensor(math.log(args.init_alpha_nu), device=device, dtype=torch.float32)
        self.log_nu_target_buf = torch.tensor(math.log(args.nu_target_start), device=device, dtype=torch.float32)

        M = args.num_critics
        p = float(args.pess_mix)
        agg_w = [p * (2.0 * (M - 1 - i) / (M * (M - 1))) + (1.0 - p) * (1.0 / M) for i in range(M)]
        self.agg_weights = torch.tensor(agg_w, device=device, dtype=torch.float32)

        cap = buffer.capacity
        self.cached_obs = torch.empty(cap, agent.state_dim, device=device)
        self.cached_next_obs = torch.empty(cap, agent.state_dim, device=device)
        self.cached_actions = torch.empty(cap, agent.action_dim, device=device)
        self.cached_rewards = torch.empty(cap, 1, device=device)
        self.cached_done = torch.empty(cap, 1, device=device)
        self.cached_zs = torch.empty(cap, args.zs_dim, device=device)
        self.cached_zsa = torch.empty(cap, args.zs_dim, device=device)
        self.cached_targets = torch.empty(cap, 1, device=device)
        self.cached_old_alpha = torch.empty(cap, agent.action_dim, device=device)
        self.cached_old_beta = torch.empty(cap, agent.action_dim, device=device)

        self._td0_buf = torch.empty(buffer.history_span, buffer.num_steps, buffer.num_envs, device=device)
        self._qbeh_buf = torch.empty_like(self._td0_buf)
        self._c_buf = torch.empty_like(self._td0_buf)

        self.metrics = torch.zeros(len(self.metric_names), device=device)
        self.metrics_acc = torch.zeros_like(self.metrics)
        self.last_retrace_c = torch.zeros((), device=device)
        self.last_clip_frac = torch.zeros((), device=device)
        self.updates = 0
        self.actor_updates = 0
        self.rollouts_trained = 0
        self.cache_initialized = False
        self.block_graph = None

        self.slot_refresh_fn = graph_compile(self._refresh_chunk_base) if args.compile else self._refresh_chunk_base
        self.chunk_refresh_fn = graph_compile(self._refresh_chunk_base) if args.compile else self._refresh_chunk_base
        self.slot_qtarget_fn = graph_compile(self._refresh_chunk_qtargets) if args.compile else self._refresh_chunk_qtargets
        self.chunk_qtarget_fn = graph_compile(self._refresh_chunk_qtargets) if args.compile else self._refresh_chunk_qtargets
        # Keep 7-step parallel Retrace scan eager: n_slots walks 1..history_span (>recompile_limit=8) and takes <0.4ms eager
        self.retrace_scan_fn = blelloch_retrace_scan
        self.encoder_loss_fn = graph_compile(self._encoder_loss) if args.compile else self._encoder_loss
        self.critic_loss_fn = graph_compile(self._critic_loss) if args.compile else self._critic_loss
        self.actor_loss_fn = graph_compile(self._actor_loss) if args.compile else self._actor_loss
        self.sample_critic_fn = graph_compile(self._sample_critic) if args.compile else self._sample_critic
        self.sample_actor_fn = graph_compile(self._sample_actor) if args.compile else self._sample_actor
        self.finish_critic_fn = graph_compile(self._finish_critic) if args.compile else self._finish_critic
        self.finish_actor_fn = graph_compile(self._finish_actor) if args.compile else self._finish_actor

    @torch.no_grad()
    def set_normalizers(self, observations):
        if not self.args.obs_norm:
            return
        self.obs_means.copy_(torch.as_tensor(observations.means, device=self.device, dtype=torch.float32))
        self.obs_scales.copy_(
            torch.as_tensor(np.sqrt(observations.variances + observations.epsilon), device=self.device, dtype=torch.float32)
        )

    @torch.no_grad()
    def set_schedules(self, global_step: int):
        self.log_nu_target_buf.fill_(schedule_log_nu_target(global_step, self.args))
        e_lr = schedule_cosine_lr_step(
            global_step, self.args.lr_anneal_start_step, self.args.total_timesteps, self.args.encoder_lr, self.args.encoder_lr_min
        )
        c_lr = schedule_cosine_lr_step(
            global_step, self.args.lr_anneal_start_step, self.args.total_timesteps, self.args.critic_lr, self.args.critic_lr_min
        )
        a_lr = schedule_cosine_lr_step(
            global_step, self.args.lr_anneal_start_step, self.args.total_timesteps, self.args.actor_lr, self.args.actor_lr_min
        )
        self.encoder_lr_tensor.fill_(e_lr)
        self.critic_lr_tensor.fill_(c_lr)
        self.actor_lr_tensor.fill_(a_lr)
        return e_lr, c_lr, a_lr

    @torch.no_grad()
    def hard_update(self):
        self.agent.critic_target.load_state_dict(self.agent.critic.state_dict())
        self.agent.actor_target.load_state_dict(self.agent.actor.state_dict())
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.agent.fixed_encoder.load_state_dict(self.agent.encoder.state_dict())
        if self.args.target_range:
            self.min_target.copy_(self.running_min)
            self.max_target.copy_(self.running_max)

    def _aggregate_target_q(self, q_all: torch.Tensor) -> torch.Tensor:
        q_sorted = q_all.sort(dim=-1).values
        return (q_sorted * self.agg_weights).sum(dim=-1)

    def _normalize_chunk(self, raw_obs: torch.Tensor, raw_next: torch.Tensor, env_ids: torch.Tensor):
        B = env_ids.numel()
        if not self.args.obs_norm:
            return raw_obs.reshape(B, -1), raw_next.reshape(B, -1)
        env_flat = env_ids.reshape(B)
        means = self.obs_means[env_flat]
        scales = self.obs_scales[env_flat]
        obs = ((raw_obs.reshape(B, -1) - means) / scales).clamp(-10.0, 10.0)
        next_obs = ((raw_next.reshape(B, -1) - means) / scales).clamp(-10.0, 10.0)
        return obs, next_obs

    def _refresh_chunk_base(self, raw_obs: torch.Tensor, raw_next: torch.Tensor, native: torch.Tensor, env_ids: torch.Tensor):
        """Phase 1 of chunk refresh: compute obs, next_obs, zs, zsa, targ_zs, old_a, old_b + boundary (t=T-1) next_zs/next_pi."""
        C, T, E = env_ids.shape
        B = C * T * E
        obs, next_obs = self._normalize_chunk(raw_obs, raw_next, env_ids)
        nat_flat = native.reshape(B, -1)
        actions = 2.0 * nat_flat - 1.0

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.args.refresh_bf16):
            zs = self.agent.fixed_encoder.zs(obs)
            zsa = self.agent.fixed_encoder.zsa(zs, actions)
            targ_zs = self.agent.fixed_encoder_target.zs(obs)
            old_alpha, old_beta = self.agent.policy_target(obs, targ_zs)

            last_next = next_obs.view(C, T, E, -1)[:, T - 1].reshape(C * E, -1)
            last_next_zs = self.agent.fixed_encoder_target.zs(last_next)
            last_next_a, last_next_b = self.agent.policy_target(last_next, last_next_zs)

        return (
            obs,
            next_obs,
            actions,
            zs.float(),
            zsa.float(),
            targ_zs.float(),
            old_alpha.float(),
            old_beta.float(),
            last_next_zs.float(),
            last_next_a.float(),
            last_next_b.float(),
        )

    def _refresh_chunk_qtargets(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        actions: torch.Tensor,
        nat_flat: torch.Tensor,
        targ_zs: torch.Tensor,
        old_alpha: torch.Tensor,
        old_beta: torch.Tensor,
        targ_next_zs: torch.Tensor,
        next_a: torch.Tensor,
        next_b: torch.Tensor,
        rewards: torch.Tensor,
        term: torch.Tensor,
        beh_lp: torch.Tensor,
    ):
        """Phase 2 of chunk refresh: sample next actions in FP32, evaluate critic_target in BF16, compute TD0/q_beh/c in FP32."""
        C, T, E = term.shape
        B = C * T * E
        S = self.args.next_policy_samples
        if S == 1:
            next_nat = Beta(next_a, next_b, validate_args=False).sample().clamp(1e-5, 1.0 - 1e-5)
            next_phys = 2.0 * next_nat - 1.0
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.args.refresh_bf16):
                targ_next_zsa = self.agent.fixed_encoder_target.zsa(targ_next_zs, next_phys)
                q_next_all = self.agent.critic_target(next_obs, next_phys, targ_next_zsa, targ_next_zs)
            v_next = self._aggregate_target_q(q_next_all.float())
        else:
            next_nat = Beta(next_a, next_b, validate_args=False).sample((S,)).clamp(1e-5, 1.0 - 1e-5)
            next_phys = (2.0 * next_nat - 1.0).reshape(S * B, -1)
            next_obs_rep = next_obs.unsqueeze(0).expand(S, -1, -1).reshape(S * B, -1)
            targ_next_zs_rep = targ_next_zs.unsqueeze(0).expand(S, -1, -1).reshape(S * B, -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.args.refresh_bf16):
                targ_next_zsa = self.agent.fixed_encoder_target.zsa(targ_next_zs_rep, next_phys)
                q_next_all = self.agent.critic_target(next_obs_rep, next_phys, targ_next_zsa, targ_next_zs_rep)
            v_next = self._aggregate_target_q(q_next_all.float()).view(S, B).mean(0)

        v_next_clipped = v_next.clamp(self.min_target, self.max_target)
        clip_frac = (v_next_clipped != v_next).float().mean()
        td0_target = (rewards.reshape(B) + self.args.gamma * (1.0 - term.reshape(B)) * v_next_clipped).view(C, T, E)

        if self.args.retrace_lambda <= 0.0:
            q_beh = torch.zeros(C, T, E, device=obs.device)
            c = torch.zeros(C, T, E, device=obs.device)
        else:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.args.refresh_bf16):
                targ_zsa = self.agent.fixed_encoder_target.zsa(targ_zs, actions)
                q_beh_all = self.agent.critic_target(obs, actions, targ_zsa, targ_zs)
            q_beh = self._aggregate_target_q(q_beh_all.float()).view(C, T, E)
            cur_lp = Beta(old_alpha, old_beta, validate_args=False).log_prob(nat_flat).sum(-1)
            log_rho = (cur_lp - beh_lp.reshape(B)).clamp(-10.0, 0.0)
            c = (self.args.retrace_lambda * log_rho.exp()).view(C, T, E)

        return td0_target, q_beh, c, clip_frac

    @torch.no_grad()
    def _apply_chunk_refresh(self, start_slot: int, end_slot: int, base_fn, qt_fn):
        B_slot = self.buffer.batch_size
        C = end_slot - start_slot
        T, E = self.buffer.num_steps, self.buffer.num_envs
        B = C * B_slot
        s, e = start_slot * B_slot, end_slot * B_slot

        raw_obs = self.buffer.raw_obs[start_slot:end_slot]
        raw_next = self.buffer.raw_next[start_slot:end_slot]
        native = self.buffer.native_actions[start_slot:end_slot]
        env_ids = self.buffer.env_ids[start_slot:end_slot]
        rewards = self.buffer.raw_rewards[start_slot:end_slot]
        term = self.buffer.terminations[start_slot:end_slot]
        trunc = self.buffer.truncations[start_slot:end_slot]
        beh_lp = self.buffer.beh_logprob[start_slot:end_slot]
        done = (term + trunc).clamp(max=1.0)

        (
            obs,
            next_obs,
            actions,
            zs,
            zsa,
            targ_zs,
            old_a,
            old_b,
            last_next_zs,
            last_next_a,
            last_next_b,
        ) = base_fn(raw_obs, raw_next, native, env_ids)

        # Exact 1-step temporal shift reuse for next_obs[t] == obs[t+1] (99.2% of rows!),
        # patching the rare mid-rollout episode boundaries (done[:, :-1] > 0) in eager!
        tz_3d = targ_zs.view(C, T, E, -1)
        oa_3d = old_a.view(C, T, E, -1)
        ob_3d = old_b.view(C, T, E, -1)
        targ_next_zs_3d = torch.empty_like(tz_3d)
        next_a_3d = torch.empty_like(oa_3d)
        next_b_3d = torch.empty_like(ob_3d)
        if T > 1:
            targ_next_zs_3d[:, :-1].copy_(tz_3d[:, 1:])
            next_a_3d[:, :-1].copy_(oa_3d[:, 1:])
            next_b_3d[:, :-1].copy_(ob_3d[:, 1:])
        targ_next_zs_3d[:, T - 1].copy_(last_next_zs.view(C, E, -1))
        next_a_3d[:, T - 1].copy_(last_next_a.view(C, E, -1))
        next_b_3d[:, T - 1].copy_(last_next_b.view(C, E, -1))

        if T > 1:
            done_mid = done[:, :-1] > 0.5
            if bool(done_mid.any().item()):
                mid_idx = done_mid.nonzero(as_tuple=False)
                ci, ti, ei = mid_idx[:, 0], mid_idx[:, 1], mid_idx[:, 2]
                patch_obs = next_obs.view(C, T, E, -1)[ci, ti, ei]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.args.refresh_bf16):
                    p_zs = self.agent.fixed_encoder_target.zs(patch_obs)
                    p_a, p_b = self.agent.policy_target(patch_obs, p_zs)
                targ_next_zs_3d[ci, ti, ei] = p_zs.float()
                next_a_3d[ci, ti, ei] = p_a.float()
                next_b_3d[ci, ti, ei] = p_b.float()

        td0, q_beh, c, clip_frac = qt_fn(
            obs,
            next_obs,
            actions,
            native.reshape(B, -1),
            targ_zs,
            old_a,
            old_b,
            targ_next_zs_3d.reshape(B, -1),
            next_a_3d.reshape(B, -1),
            next_b_3d.reshape(B, -1),
            rewards,
            term,
            beh_lp,
        )

        self.cached_obs[s:e].copy_(obs)
        self.cached_next_obs[s:e].copy_(next_obs)
        self.cached_actions[s:e].copy_(actions)
        self.cached_rewards[s:e].copy_(rewards.reshape(B, 1))
        self.cached_done[s:e].copy_(done.reshape(B, 1))
        self.cached_zs[s:e].copy_(zs)
        self.cached_zsa[s:e].copy_(zsa)
        self.cached_old_alpha[s:e].copy_(old_a)
        self.cached_old_beta[s:e].copy_(old_b)
        self._td0_buf[start_slot:end_slot].copy_(td0)
        self._qbeh_buf[start_slot:end_slot].copy_(q_beh)
        self._c_buf[start_slot:end_slot].copy_(c)
        return clip_frac

    @torch.no_grad()
    def _run_retrace_scan(self, start_slot: int, end_slot: int):
        B_slot = self.buffer.batch_size
        n = end_slot - start_slot
        td0 = self._td0_buf[start_slot:end_slot]
        if self.args.retrace_lambda <= 0.0:
            targets_3d = td0
            mean_c = torch.zeros((), device=self.device)
        else:
            qbeh = self._qbeh_buf[start_slot:end_slot]
            c_act = self._c_buf[start_slot:end_slot]
            delta = td0 - qbeh
            done = (self.buffer.terminations[start_slot:end_slot] + self.buffer.truncations[start_slot:end_slot]).clamp(max=1.0)
            ret_diff = self.retrace_scan_fn(delta, done, c_act, self.args.gamma)
            targets_3d = qbeh + ret_diff
            mean_c = c_act.mean()
        s, e = start_slot * B_slot, end_slot * B_slot
        flat_targets = targets_3d.reshape(n * B_slot, 1)
        self.cached_targets[s:e].copy_(flat_targets)
        torch.minimum(self.running_min, flat_targets.min(), out=self.running_min)
        torch.maximum(self.running_max, flat_targets.max(), out=self.running_max)
        return mean_c

    @torch.no_grad()
    def refresh_cache(self, *, full: bool):
        n_slots = self.buffer.num_slots
        if not full:
            slot = self.buffer.last_slot
            clip = self._apply_chunk_refresh(slot, slot + 1, self.slot_refresh_fn, self.slot_qtarget_fn)
            self._run_retrace_scan(slot, slot + 1)
            self.last_clip_frac.copy_(clip)
            return

        chunk = self.args.refresh_chunk_slots
        clip_sum = torch.zeros((), device=self.device)
        count_slots = 0
        pos = 0
        while pos + chunk <= n_slots:
            clip_sum.add_(
                self._apply_chunk_refresh(pos, pos + chunk, self.chunk_refresh_fn, self.chunk_qtarget_fn) * float(chunk)
            )
            pos += chunk
            count_slots += chunk
        while pos < n_slots:
            clip_sum.add_(self._apply_chunk_refresh(pos, pos + 1, self.slot_refresh_fn, self.slot_qtarget_fn))
            pos += 1
            count_slots += 1
        mean_c = self._run_retrace_scan(0, n_slots)
        self.last_retrace_c.copy_(mean_c)
        self.last_clip_frac.copy_(clip_sum / float(max(1, count_slots)))
        self.cache_initialized = True

    def _sample_critic(self, uniforms: torch.Tensor):
        total = self.buffer.critic_cdf.gather(0, self.buffer.last).squeeze(0)
        idx = torch.searchsorted(self.buffer.critic_cdf, uniforms * total, right=True)
        idx = torch.minimum(idx, self.buffer.last)
        return (
            idx,
            self.cached_obs[idx],
            self.cached_actions[idx],
            self.cached_next_obs[idx],
            self.cached_zs[idx],
            self.cached_zsa[idx],
            self.cached_targets[idx],
        )

    def _sample_actor(self, uniforms: torch.Tensor):
        total = self.buffer.actor_cdf.gather(0, self.buffer.last).squeeze(0)
        idx = torch.searchsorted(self.buffer.actor_cdf, uniforms * total, right=True)
        idx = torch.minimum(idx, self.buffer.last)
        return (
            self.cached_obs[idx],
            self.cached_zs[idx],
            self.cached_old_alpha[idx],
            self.cached_old_beta[idx],
        )

    def _encoder_loss(self, idx: torch.Tensor, obs: torch.Tensor, actions: torch.Tensor, next_obs: torch.Tensor):
        H = self.args.encoder_horizon
        if H <= 1:
            with torch.no_grad():
                target = self.agent.encoder.zs(next_obs)
            pred = self.agent.encoder.zsa(self.agent.encoder.zs(obs), actions)
            dyn_loss = F.mse_loss(pred, target)
            return dyn_loss, dyn_loss.detach(), torch.zeros((), device=obs.device)

        # Multi-step contiguous trajectory MR.Q world-model SALE along (K, T, E) ring!
        # Flat layout is slot * (T * E) + t * E + e -> next time step is strictly +E inside same slot.
        T = self.buffer.num_steps
        E = self.buffer.num_envs
        TE = T * E
        slot = torch.div(idx, TE, rounding_mode="floor")
        rem = idx - slot * TE
        t = torch.div(rem, E, rounding_mode="floor")
        e = rem - t * E
        t0 = torch.clamp(t, max=T - H)
        idx_k = slot * TE + t0 * E + e

        z = self.agent.encoder.zs(self.cached_obs[idx_k])
        alive = torch.ones((idx.shape[0], 1), device=obs.device, dtype=obs.dtype)
        r_scale = self.r_bar.clamp_min(1.0).detach()
        dyn_total = torch.zeros((), device=obs.device)
        rew_total = torch.zeros((), device=obs.device)
        w = 1.0
        w_sum = 0.0
        for k in range(H):
            a_k = self.cached_actions[idx_k]
            n_obs_k = self.cached_next_obs[idx_k]
            r_k = self.cached_rewards[idx_k] / r_scale
            done_k = self.cached_done[idx_k]

            z_pred = self.agent.encoder.zsa(z, a_k)
            with torch.no_grad():
                z_targ = self.agent.encoder.zs(n_obs_k)
            dyn_k = (alive * (z_pred - z_targ).square()).mean()
            r_pred = self.agent.encoder.predict_reward(z_pred)
            rew_k = (alive * F.smooth_l1_loss(r_pred, r_k, reduction="none")).mean()

            dyn_total = dyn_total + w * dyn_k
            rew_total = rew_total + w * rew_k
            w_sum += w
            w *= self.args.encoder_horizon_discount
            if k + 1 < H:
                z = avg_l1_norm(z_pred)
                alive = alive * (1.0 - done_k)
                idx_k = idx_k + E

        dyn_mean = dyn_total / w_sum
        rew_mean = rew_total / w_sum
        total = dyn_mean + self.args.encoder_reward_coef * rew_mean
        return total, dyn_mean.detach(), rew_mean.detach()

    def _critic_loss(self, obs: torch.Tensor, actions: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor, targets: torch.Tensor):
        pred = self.agent.critic(obs, actions, zsa, zs)
        td = (pred - targets).abs()
        if self.args.adaptive_huber_frac > 0.0:
            delta = (self.args.adaptive_huber_frac * self.r_bar).clamp_min(self.args.min_priority).detach()
        else:
            delta = torch.full((), self.args.min_priority, device=obs.device, dtype=obs.dtype)
        elem = torch.where(td < delta, 0.5 * td.square(), delta * (td - 0.5 * delta))
        # Divide by delta so critic gradient scale stays invariant as delta adapts from 1.0 -> ~9.5
        loss = (elem / delta).sum(1).mean()
        return loss, td.detach(), pred.detach(), delta.detach()

    def _actor_loss(self, obs: torch.Tensor, zs: torch.Tensor, old_alpha: torch.Tensor, old_beta: torch.Tensor):
        alpha, beta = self.agent.policy(obs, zs)
        dist = Beta(alpha, beta, validate_args=False)
        P = self.args.pathwise_samples
        B, d = obs.shape[0], self.agent.action_dim
        if P == 1:
            nat = dist.rsample().clamp(1e-5, 1.0 - 1e-5)
            q_all = self.critic_view(obs, 2.0 * nat - 1.0, zs)
        else:
            nat = dist.rsample((P,)).clamp(1e-5, 1.0 - 1e-5)
            phys = (2.0 * nat - 1.0).reshape(P * B, d)
            obs_rep = obs.unsqueeze(0).expand(P, -1, -1).reshape(P * B, -1)
            zs_rep = zs.unsqueeze(0).expand(P, -1, -1).reshape(P * B, -1)
            q_all = self.critic_view(obs_rep, phys, zs_rep)

        q_mean = q_all.mean()
        q_scale = self.r_bar.clamp_min(self.args.q_scale_floor).detach()
        j_path = q_mean / q_scale

        kl_mean = exact_beta_kl_fp32(old_alpha, old_beta, alpha, beta).mean()
        old_tot = old_alpha + old_beta
        tot = alpha + beta
        old_phys_mean = 2.0 * (old_alpha / old_tot) - 1.0
        phys_mean = 2.0 * (alpha / tot) - 1.0
        mode_mse = (phys_mean - old_phys_mean).square().mean()
        mode_rms = mode_mse.clamp_min(1e-12).sqrt()

        log_nu_per_dim = (tot - 2.0).clamp_min(1e-4).log()
        log_nu_mean = log_nu_per_dim.mean()
        old_log_nu = (old_tot - 2.0).clamp_min(1e-4).log()

        beta_kl = self.log_beta_kl.exp().detach()
        if self.args.decoupled_trust_region:
            mode_ratio = mode_mse / (self.args.target_mode_rms ** 2)
            log_nu_ratio = (log_nu_per_dim - old_log_nu).square().mean() / (self.args.target_log_nu_rms ** 2)
            # Place dimensionless mode+nu ratio on the exact O(target_kl) scale so beta_kl and kl_barrier_coef match KL units
            scaled_tr = self.args.target_kl * (mode_ratio + 0.25 * log_nu_ratio)
            tr_excess = F.relu(scaled_tr - 4.0 * self.args.target_kl)
            tr_pen = beta_kl * scaled_tr + self.args.kl_barrier_coef * tr_excess.square()
            tr_err = (mode_ratio - 1.0).detach()
        else:
            kl_excess = F.relu(kl_mean - 2.0 * self.args.target_kl)
            tr_pen = beta_kl * kl_mean + self.args.kl_barrier_coef * kl_excess.square()
            tr_err = ((kl_mean - self.args.target_kl) / self.args.target_kl).detach()

        alpha_nu = self.log_alpha_nu.exp().detach()
        nu_pen = alpha_nu * log_nu_per_dim.sum(-1).mean()

        loss = -(j_path - tr_pen - nu_pen)
        return loss, q_mean.detach(), kl_mean.detach(), mode_rms.detach(), log_nu_mean.detach(), tr_err

    @torch.no_grad()
    def _finish_critic(self, idx, enc_loss, enc_rew_loss, crit_loss, td, targets, pred, delta, critic_norm):
        abs_td = td.max(1).values
        priorities = (abs_td / delta).clamp_min(1.0).pow(self.args.lap_alpha)
        self.buffer.update_priorities(idx, priorities)
        r_unit = pred.abs().mean() * (1.0 - self.args.gamma)
        self.r_bar.mul_(0.99).add_(r_unit, alpha=0.01)
        twin_gap = (pred.max(1).values - pred.min(1).values).mean()
        self.metrics[0].copy_(enc_loss)
        self.metrics[1].copy_(enc_rew_loss)
        self.metrics[2].copy_(crit_loss)
        self.metrics[3].copy_(pred.mean())
        self.metrics[4].copy_(targets.mean())
        self.metrics[5].copy_(twin_gap)
        self.metrics[6].copy_(td.mean())
        self.metrics[7].copy_((td >= delta).float().mean())
        self.metrics[8].copy_(delta)
        self.metrics[15].copy_(self.r_bar.clamp_min(self.args.q_scale_floor))
        self.metrics[16].copy_(critic_norm)

    @torch.no_grad()
    def _finish_actor(self, actor_q, kl_mean, mode_rms, log_nu_mean, tr_err, actor_norm):
        self.log_beta_kl.add_(self.args.dual_lr * tr_err.clamp(-1.0, 5.0)).clamp_(math.log(1e-2), math.log(500.0))
        nu_err = (log_nu_mean - self.log_nu_target_buf).clamp(-2.0, 2.0)
        self.log_alpha_nu.add_(self.args.dual_lr * nu_err).clamp_(math.log(1e-3), math.log(200.0))
        self.metrics[9].copy_(actor_q)
        self.metrics[10].copy_(kl_mean)
        self.metrics[11].copy_(mode_rms)
        self.metrics[12].copy_(log_nu_mean)
        self.metrics[13].copy_(self.log_beta_kl.exp())
        self.metrics[14].copy_(self.log_alpha_nu.exp())
        self.metrics[17].copy_(actor_norm)

    def _single_critic_step(self):
        uniforms = torch.rand(self.args.critic_batch_size, device=self.device)
        idx, obs, actions, next_obs, zs, zsa, targets = self.sample_critic_fn(uniforms)
        self.encoder_optimizer.zero_grad(set_to_none=False)
        enc_total, enc_dyn, enc_rew = self.encoder_loss_fn(idx, obs, actions, next_obs)
        enc_total.backward()
        if self.args.critic_grad_clip > 0.0:
            nn.utils.clip_grad_norm_(self.encoder_params, self.args.critic_grad_clip, foreach=True)
        self.encoder_optimizer.step()

        self.critic_optimizer.zero_grad(set_to_none=False)
        crit_loss, td, pred, delta = self.critic_loss_fn(obs, actions, zsa, zs, targets)
        crit_loss.backward()
        if self.args.critic_grad_clip > 0.0:
            critic_norm = nn.utils.clip_grad_norm_(self.critic_params, self.args.critic_grad_clip, foreach=True)
        else:
            critic_norm = nn.utils.get_total_norm([p.grad for p in self.critic_params if p.grad is not None], foreach=True)
        self.critic_optimizer.step()
        self.finish_critic_fn(idx, enc_dyn, enc_rew, crit_loss.detach(), td, targets, pred, delta, critic_norm)

    def _single_actor_step(self):
        uniforms = torch.rand(self.args.actor_batch_size, device=self.device)
        obs, zs, old_a, old_b = self.sample_actor_fn(uniforms)
        self.actor_optimizer.zero_grad(set_to_none=False)
        loss, actor_q, kl_mean, mode_rms, log_nu_mean, tr_err = self.actor_loss_fn(obs, zs, old_a, old_b)
        loss.backward()
        actor_norm = nn.utils.clip_grad_norm_(self.actor_params, self.args.max_grad_norm, foreach=True)
        self.actor_optimizer.step()
        self.finish_actor_fn(actor_q, kl_mean, mode_rms, log_nu_mean, tr_err, actor_norm)

    def _block_step(self):
        pf = self.args.policy_freq
        for step_idx in range(self.args.critic_graph_block_size):
            self._single_critic_step()
            if (step_idx + 1) % pf == 0:
                self._single_actor_step()
            self.metrics_acc.add_(self.metrics)

    def capture(self):
        random_state = torch.cuda.get_rng_state(self.device)
        graphs = capture_steps(
            [self._block_step],
            optimizers=[self.encoder_optimizer, self.critic_optimizer, self.actor_optimizer],
            state_tensors=[
                self.buffer.raw_priority,
                self.buffer.eff_priority,
                self.r_bar,
                self.log_beta_kl,
                self.log_alpha_nu,
                self.metrics,
                self.metrics_acc,
            ],
        )
        self.block_graph = graphs[0]
        torch.cuda.set_rng_state(random_state, self.device)
        gc.collect()

    def train_rollout(self):
        do_hard = self.updates > 0 and (self.rollouts_trained % self.args.target_update_rollouts == 0)
        if do_hard:
            self.hard_update()
        self.refresh_cache(full=(do_hard or not self.cache_initialized))
        self.buffer.refresh_cdfs()
        if self.block_graph is None:
            self.capture()
        self.metrics_acc.zero_()
        block = self.args.critic_graph_block_size
        n_blocks = self.args.critic_updates_per_rollout // block
        for b in range(n_blocks):
            if b > 0:
                self.buffer.refresh_critic_cdf()
            self.block_graph.replay()
        self.updates += self.args.critic_updates_per_rollout
        self.actor_updates += self.args.critic_updates_per_rollout // self.args.policy_freq
        self.rollouts_trained += 1
        return self.metrics_acc / float(self.args.critic_updates_per_rollout)


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("MB-SALE-Beta v4 requires CUDA")
    if args.num_critics < 2:
        raise ValueError("num_critics >= 2 required")
    if not (0.0 <= args.pess_mix <= 1.0):
        raise ValueError("pess_mix must lie in [0.0, 1.0]")
    if args.conc_max <= 4.0:
        raise ValueError("conc_max > 4.0 required")
    if not (0.0 <= args.retrace_lambda <= 1.0):
        raise ValueError("retrace_lambda must lie in [0, 1]")
    if args.history_span < 1 or not (0.0 < args.history_decay <= 1.0):
        raise ValueError("history_span >= 1 and 0 < history_decay <= 1 required")
    if not (1 <= args.min_slots <= args.history_span):
        raise ValueError("1 <= min_slots <= history_span required")
    if not (1 <= args.encoder_horizon <= args.num_steps):
        raise ValueError("1 <= encoder_horizon <= num_steps required")
    if args.target_update_rollouts < 1 or args.refresh_chunk_slots < 1:
        raise ValueError("target_update_rollouts and refresh_chunk_slots must be >= 1")
    if args.critic_updates_per_rollout % args.critic_graph_block_size != 0:
        raise ValueError("critic_updates_per_rollout must be divisible by critic_graph_block_size")
    if args.critic_graph_block_size % args.policy_freq != 0:
        raise ValueError("critic_graph_block_size must be divisible by policy_freq")
    if not (0.0 < args.critic_lr_min <= args.critic_lr and 0.0 < args.actor_lr_min <= args.actor_lr and 0.0 < args.encoder_lr_min <= args.encoder_lr):
        raise ValueError("0 < lr_min <= lr required")
    if args.nu_target_start < 2.0 or args.nu_target_end < args.nu_target_start or args.nu_target_end > args.conc_max - 2.0:
        raise ValueError("2.0 <= nu_target_start <= nu_target_end <= conc_max - 2 required")
    if not (0 <= args.explorer_envs < args.num_envs):
        raise ValueError("0 <= explorer_envs < num_envs required")
    args.batch_size = args.num_envs * args.num_steps
    return args


def main():
    args = validate_args(tyro.cli(Args))
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="high", allow_tf32=True)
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

    previous_handlers = {number: signal.signal(number, request_stop) for number in (signal.SIGTERM, signal.SIGINT)}
    with ExitStack() as resources:
        for number, handler in previous_handlers.items():
            resources.callback(signal.signal, number, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = V4Agent(envs, args).to(device)
        buffer = MultiBatchTrajectoryRing(
            args.history_span, args.num_steps, args.num_envs, args.history_decay, agent.state_dim, agent.action_dim, device
        )
        trainer = V4MultiBatchTrainer(agent, buffer, args, device)
        gae_fn = get_gae_fn(compiled=False, explicit_next_values=True)

        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        host_actor = HostV4BetaActor(agent.actor, agent.fixed_encoder, args.num_envs)
        low, high = (v.cpu().numpy() for v in (agent.action_low, agent.action_high))
        sampling_generator = np.random.default_rng(args.seed)
        explorer_fleet = StrideExplorerFleet(
            args.num_envs,
            d,
            args.explorer_envs,
            args.explorer_rho,
            args.explorer_half_step,
            args.explorer_end_step,
            np.random.default_rng(args.seed + 1009),
        )
        nu_max = agent.nu_max

        def act(observations, cur_step: int = -1):
            logits = host_actor(observations)
            alpha, beta = beta_concentrations_full_torque_host(logits, nu_max)
            if cur_step >= 0 and args.explorer_envs > 0:
                alpha, beta, _ = explorer_fleet.perturb(alpha, beta, cur_step)
            native = sampling_generator.beta(alpha, beta).astype(np.float32)
            np.clip(native, 1e-5, 1.0 - 1e-5, out=native)
            actions = low + (high - low) * native
            if not np.isfinite(actions).all():
                raise FloatingPointError("actor produced nonfinite actions")
            return native, actions.reshape((args.num_envs,) + agent.action_shape), alpha, beta

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            store_transition_observations=False,
            non_blocking=args.non_blocking_transfers,
            fields={
                "native_actions": (d,),
                "behavior_alpha": (d,),
                "behavior_beta": (d,),
                "raw_observations": obs_shape,
                "raw_next": obs_shape,
                "raw_rewards": (1,),
                "env_ids": (1,),
            },
        )
        resources.callback(transfer.close)
        obs_norm = TrackingObsNorm(args.num_envs, obs_shape) if args.obs_norm else IdentityObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        env_ids = np.arange(args.num_envs, dtype=np.float32)[:, None]
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda obs: act(obs, -1)[1], horizon=horizon, phase_offsets=phases, seed=args.seed
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step
        log_every = max(1, 16384 // args.batch_size)

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            cur_e_lr, cur_c_lr, cur_a_lr = trainer.set_schedules(global_step)
            host_actor.refresh()
            active_exp = explorer_fleet.active_count(global_step)
            exp_start_idx = args.num_envs - active_exp
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    observations = next_obs_np
                    raw_observations = obs_norm.raw.copy()
                    native, actions, beh_alpha, beh_beta = act(observations, global_step)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                    explorer_fleet.reset_done(terminated, truncated)
                with timer.span("normalize_transfer", use_cuda=False):
                    raw_transition = raw_transition_observations(raw_next, terminated, truncated, infos)
                    next_obs_np, _ = obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    transfer.push(
                        step,
                        raw_rewards,
                        terminated,
                        truncated,
                        native_actions=native,
                        behavior_alpha=beh_alpha,
                        behavior_beta=beh_beta,
                        raw_observations=raw_observations,
                        raw_next=raw_transition,
                        raw_rewards=np.asarray(raw_rewards)[:, None],
                        env_ids=env_ids,
                    )
                global_step += args.num_envs
                for index, info in enumerate(infos.get("final_info", ())):
                    if info and "episode" in info:
                        if suppress[index]:
                            suppress[index] = False
                            continue
                        value = float(info["episode"]["r"])
                        writer.add_scalar("charts/episodic_return", value, global_step)
                        writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                        if args.explorer_envs > 0:
                            if index >= exp_start_idx:
                                writer.add_scalar("charts/explore_return", value, global_step)
                            else:
                                writer.add_scalar("charts/exploit_return", value, global_step)
                        print(f"global_step={global_step}, episodic_return={value}")

            with timer.span("transfer"), torch.no_grad():
                batch = transfer.upload()
                trainer.set_normalizers(obs_norm)
                buffer.add(batch.fields, batch.terminations, batch.truncations)
            if stopping["signal"] is not None:
                break

            if buffer.num_slots >= args.min_slots:
                with timer.span("update"):
                    avg_metrics = trainer.train_rollout()
            else:
                avg_metrics = None

            if iteration % log_every == 0 and avg_metrics is not None:
                with timer.span("diagnostics"), torch.no_grad():
                    s0 = buffer.last_slot * buffer.batch_size
                    e0 = s0 + buffer.batch_size
                    b_obs = trainer.cached_obs[s0:e0]
                    b_zs = trainer.cached_zs[s0:e0]
                    b_alpha = batch.fields["behavior_alpha"].reshape(buffer.batch_size, d)
                    b_beta = batch.fields["behavior_beta"].reshape(buffer.batch_size, d)
                    cur_alpha, cur_beta = agent.policy(b_obs, b_zs)
                    post_kl = exact_beta_kl_fp32(b_alpha, b_beta, cur_alpha, cur_beta).mean()
                    tot_conc = cur_alpha + cur_beta
                    phys_std = 2.0 * (cur_alpha * cur_beta / (tot_conc.square() * (tot_conc + 1.0))).sqrt()
                    mean_abs_action = (2.0 * (cur_alpha / tot_conc) - 1.0).abs().mean()
                    b_vals = trainer.critic_view(b_obs, trainer.cached_actions[s0:e0], b_zs).mean(-1)
                    b_next_obs = trainer.cached_next_obs[s0:e0]
                    b_next_zs = agent.fixed_encoder.zs(b_next_obs)
                    na, nb = agent.policy(b_next_obs, b_next_zs)
                    mean_next_act = 2.0 * (na / (na + nb)) - 1.0
                    next_vals = trainer.critic_view(b_next_obs, mean_next_act, b_next_zs).mean(-1)
                    _, gae_ret = gae_fn(
                        batch.fields["raw_rewards"].squeeze(-1),
                        b_vals.view(args.num_steps, args.num_envs),
                        batch.terminations,
                        batch.truncations,
                        next_vals.view(args.num_steps, args.num_envs),
                        args.gamma,
                        args.gae_lambda,
                    )
                    # Effective rank of zs representations (exp(H(singular values)))
                    zs_centered = b_zs - b_zs.mean(0, keepdim=True)
                    sv = torch.linalg.svdvals(zs_centered)
                    sv_p = (sv.square() / sv.square().sum().clamp_min(1e-12)).clamp_min(1e-12)
                    zs_eff_rank = (-(sv_p * sv_p.log()).sum()).exp()

                    eff_c = trainer.last_retrace_c
                    eff_h = 1.0 / (1.0 - args.gamma * eff_c).clamp_min(1e-4)
                    logged = gather_metrics({
                        **{f"train/{name}": val for name, val in zip(trainer.metric_names, avg_metrics)},
                        "losses/post_update_kl": post_kl,
                        "losses/explained_variance": explained_variance(b_vals, gae_ret.flatten()),
                        "policy/std_mean": phys_std.mean(),
                        "policy/concentration_mean": tot_conc.mean(),
                        "policy/mean_abs_action": mean_abs_action,
                        "policy/nu_target": trainer.log_nu_target_buf.exp(),
                        "encoder/zs_eff_rank": zs_eff_rank,
                        "retrace/mean_c": eff_c,
                        "retrace/eff_horizon": eff_h,
                        "critic/target_clip_fraction": trainer.last_clip_frac,
                    })
                for name, value in logged.items():
                    if name != "losses/explained_variance" and not np.isfinite(value):
                        raise FloatingPointError(f"nonfinite metric {name}")
                    writer.add_scalar(name, value, global_step)
                writer.add_scalar("train/encoder_lr", cur_e_lr, global_step)
                writer.add_scalar("train/critic_lr", cur_c_lr, global_step)
                writer.add_scalar("train/actor_lr", cur_a_lr, global_step)
                writer.add_scalar("policy/active_explorers", float(active_exp), global_step)
                writer.add_scalar("training/critic_updates", trainer.updates, global_step)
                writer.add_scalar("training/actor_updates", trainer.actor_updates, global_step)
                now = time.perf_counter()
                writer.add_scalar("charts/SPS", global_step / (now - start_time), global_step)
                writer.add_scalar("charts/interval_SPS", (global_step - interval_step) / (now - interval_start), global_step)
                for phase, timing in timer.summary().items():
                    writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
                timer.reset()
                print(f"SPS: {int(global_step / (now - start_time))}", flush=True)
                interval_start, interval_step = time.perf_counter(), global_step


if __name__ == "__main__":
    main()
