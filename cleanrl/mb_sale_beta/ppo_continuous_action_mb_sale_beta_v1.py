# Multi-Batch SALE Beta RL (MB-SALE-Beta v1).
#
# True multi-batch objective for BOTH critic and actor on short-rollout contiguous trajectory
# history D_K (16 envs x 128 steps = 2,048 frames/rollout, K=64 batches = 131k recent rows),
# replacing q_sale_hist's slow single-batch TD(0) + 80-iter Fisher CG bottleneck (~6-11k SPS,
# 976 tiny KL=0.03 steps, std -> 0.041 collapse) with a fast (~22-30k SPS) high-UTD engine:
# 1. Multi-Batch Off-Policy Retrace(lambda) Critic: precomputes exact multi-step Retrace(lambda)
#    targets over contiguous (T=128, E=16) trajectories in D_K once per rollout using stored
#    generating Beta laws (beh_alpha, beh_beta) -> zero per-step target/Beta.sample inside the
#    CUDA-graphed critic loop, fused EnsembleLinear (M=2 or M=4 REDQ), TF32 matmuls, block=16.
# 2. Unified Multi-Batch Actor Objective (width=256 AvgL1Norm+SiLU Beta actor, interleaved
#    inside the same CUDA graph -> 500k actor steps over 8M frames):
#    - Scale-invariant pathwise E[Q] / q_scale (P=2 draws),
#    - Exact analytic Beta KL(pi_old || pi_theta) mirror descent anchored to pre-swap
#      actor_target(s, fixed_encoder_target.zs(s)) (auto-distills encoder swaps with 0 lockouts),
#    - Adaptive dual Beta entropy floor (actor-only, NO SAC soft-Q) preventing std->0.04 collapse,
#    - Optional non-local widened-probe Beta MPO (M=8 probes at 0.5x conc) to escape local gaits.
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

from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import PooledObsNorm, VectorRewardNorm

NATIVE_TASKS = frozenset(("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4"))
MODE_MIN = 0.02
MODE_SPAN = 0.96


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
    """short rollout length (16 x 128 = 2,048 frames -> 3,906 rollouts in 8M steps)"""
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # Contiguous Multi-Batch Trajectory Ring D_K
    history_span: int = 64
    """number of recent contiguous rollouts retained (64 x 2,048 = 131,072 rows)"""
    history_decay: float = 0.96
    """per-rollout exponential recency multiplier for critic LAP & actor state sampling"""
    min_slots: int = 2
    """minimum rollouts before starting critic/actor updates (2 x 2,048 = 4,096 transitions)"""

    # Multi-Batch Critic + Retrace(lambda) + Fused Ensemble SALE
    critic_updates_per_rollout: int = 256
    """critic+SALE SGD steps per 2,048-frame rollout (256 = 1 exact TD7 target segment -> 1M total)"""
    critic_batch_size: int = 256
    critic_graph_block_size: int = 16
    """interleaved steps per CUDA graph replay (16 divides 256 cleanly -> 16 launches/rollout)"""
    num_critics: int = 2
    """fused EnsembleLinear critic count (2 = Twin-Q; 4 = REDQ random-2-min)"""
    hidden_dim: int = 256
    zs_dim: int = 256
    critic_lr: float = 3e-4
    encoder_lr: float = 3e-4
    next_policy_samples: int = 2
    """MC draws from actor_target(s') per transition during vectorized Retrace refresh"""
    retrace_lambda: float = 0.55
    """off-policy multi-batch Retrace(lambda); 0.0 = exact 1-step TD(0)"""
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4

    # Unified Multi-Batch Actor Objective (Pathwise + Mirror-Descent KL + Dual Entropy + Optional MPO)
    actor_width: int = 256
    actor_lr: float = 3e-4
    actor_batch_size: int = 256
    policy_freq: int = 2
    """actor steps per critic step (2 -> 128 actor steps/rollout = 500k total over 8M)"""
    pathwise_samples: int = 2
    max_grad_norm: float = 0.5
    conc_max: float = 200.0
    """smooth upper bound on Beta total concentration (alpha + beta < conc_max)"""
    target_kl: float = 0.03
    """per-rollout mirror-descent KL(pi_old || pi_theta) target (auto-distills encoder swaps)"""
    kl_barrier_coef: float = 50.0
    """soft quadratic barrier above 2 * target_kl"""
    init_beta_kl: float = 1.0
    target_entropy: float = -5.0
    """actor-only dual Beta entropy floor (avg physical std ~ 0.105 across 6 dims)"""
    init_alpha_ent: float = 0.01
    dual_lr: float = 1e-2
    """normalized log-space step size for beta_kl and alpha_ent duals"""
    mpo_coef: float = 0.0
    """non-local widened-probe Beta MPO weight (0.0 disables; 0.25 enables basin escape)"""
    mpo_samples: int = 8
    mpo_probe_shrink: float = 0.5
    """concentration multiplier on pi_old for widened MPO probes (0.5 -> ~1.41x action radius)"""
    mpo_temp: float = 0.5

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    capture_video: bool = False
    batch_size: int = 0
    num_iterations: int = 0


def avg_l1_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.abs().mean(-1, keepdim=True).clamp(min=eps)


def lap_huber_ensemble(td_loss: torch.Tensor, min_priority: float = 1.0) -> torch.Tensor:
    """TD7 LAP Huber loss summed over critic members and averaged over batch (identical per-member grad scale for any M)."""
    elem = torch.where(td_loss < min_priority, 0.5 * td_loss.square(), min_priority * td_loss)
    return elem.sum(1).mean()


def beta_shapes_bounded(logits: torch.Tensor, nu_max: float):
    """Smooth bounded mode_softplus Beta head: mode in [0.02, 0.98], alpha+beta in (2, 2+nu_max)."""
    z_m, z_nu = logits.chunk(2, dim=-1)
    nu_raw = 2.0 * F.softplus(z_nu)
    nu = nu_max * torch.tanh(nu_raw / nu_max)
    mode = MODE_MIN + MODE_SPAN * torch.sigmoid(z_m)
    one_minus_mode = MODE_MIN + MODE_SPAN * torch.sigmoid(-z_m)
    return 1.0 + mode * nu, 1.0 + one_minus_mode * nu


def beta_concentrations_bounded_host(logits: np.ndarray, nu_max: float):
    """Host FP64 counterpart of beta_shapes_bounded, matching GPU to <1e-6 KL."""
    half = logits.shape[-1] // 2
    z = logits[..., :half].astype(np.float64)
    s = logits[..., half:].astype(np.float64)
    with np.errstate(over="ignore"):
        nu_raw = 2.0 * (np.maximum(s, 0.0) + np.log1p(np.exp(-np.abs(s))))
        nu = nu_max * np.tanh(nu_raw / nu_max)
        mode = MODE_MIN + MODE_SPAN / (1.0 + np.exp(-z))
        one_minus_mode = MODE_MIN + MODE_SPAN / (1.0 + np.exp(z))
        alpha = 1.0 + mode * nu
        beta = 1.0 + one_minus_mode * nu
    return alpha.astype(np.float32), beta.astype(np.float32)


def exact_beta_kl_per_state(old_alpha: torch.Tensor, old_beta: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Closed-form KL(old Beta || Beta) summed over action dims in FP64 (avoids lgamma cancellation at conc~200), shape (batch,)."""
    a, b, x, y = old_alpha.double(), old_beta.double(), alpha.double(), beta.double()
    old_tot, tot = a + b, x + y
    kl = (
        torch.lgamma(x) + torch.lgamma(y) - torch.lgamma(tot)
        - torch.lgamma(a) - torch.lgamma(b) + torch.lgamma(old_tot)
        + (a - x) * (torch.digamma(a) - torch.digamma(old_tot))
        + (b - y) * (torch.digamma(b) - torch.digamma(old_tot))
    )
    return kl.clamp_min(0.0).sum(-1).float()


class Encoder(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, zs_dim: int = 256, hdim: int = 256):
        super().__init__()
        self.zs1 = nn.Linear(state_dim, hdim)
        self.zs2 = nn.Linear(hdim, hdim)
        self.zs3 = nn.Linear(hdim, zs_dim)
        self.zsa1 = nn.Linear(zs_dim + action_dim, hdim)
        self.zsa2 = nn.Linear(hdim, hdim)
        self.zsa3 = nn.Linear(hdim, zs_dim)

    def zs(self, state: torch.Tensor) -> torch.Tensor:
        zs = F.elu(self.zs1(state))
        zs = F.elu(self.zs2(zs))
        return avg_l1_norm(self.zs3(zs))

    def zsa(self, zs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        zsa = F.elu(self.zsa1(torch.cat([zs, action], 1)))
        zsa = F.elu(self.zsa2(zsa))
        return self.zsa3(zsa)


class EnsembleLinear(nn.Module):
    """Fused M-member linear layer via a single batched matmul."""

    def __init__(self, members: int, in_features: int, out_features: int):
        super().__init__()
        bound = in_features**-0.5
        self.weight = nn.Parameter(torch.empty(members, in_features, out_features).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(members, 1, out_features).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class EnsembleCritic(nn.Module):
    """Fused M-member TD7 SALE critic (M=2 Twin-Q or M=4 REDQ)."""

    def __init__(self, state_dim: int, action_dim: int, zs_dim: int = 256, hdim: int = 256, num_critics: int = 2):
        super().__init__()
        self.num_critics = num_critics
        self.hdim = hdim
        self.q0 = nn.Linear(state_dim + action_dim, num_critics * hdim)
        self.q1 = EnsembleLinear(num_critics, 2 * zs_dim + hdim, hdim)
        self.q2 = EnsembleLinear(num_critics, hdim, hdim)
        self.q3 = EnsembleLinear(num_critics, hdim, 1)
        bound = (state_dim + action_dim) ** -0.5
        nn.init.uniform_(self.q0.weight, -bound, bound)
        nn.init.uniform_(self.q0.bias, -bound, bound)

    def forward(self, state: torch.Tensor, action: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        batch = state.shape[0]
        h = avg_l1_norm(self.q0(torch.cat([state, action], 1)).view(batch, self.num_critics, self.hdim)).transpose(0, 1)
        embeddings = torch.cat([zsa, zs], 1).unsqueeze(0).expand(self.num_critics, batch, -1)
        h = F.elu(self.q1(torch.cat([h, embeddings], 2)))
        h = F.elu(self.q2(h))
        return self.q3(h).squeeze(-1).transpose(0, 1)  # (batch, num_critics)


class WideBetaActor(nn.Module):
    """Expressive width=256 AvgL1Norm+SiLU SALE Beta actor (9x richer than v46's 64-wide tanh)."""

    def __init__(self, state_dim: int, action_dim: int, zs_dim: int = 256, width: int = 256):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(state_dim, width))
        self.policy = nn.Sequential(
            nn.Linear(width + zs_dim, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 2 * action_dim),
        )
        # Zero-init head -> exact uniform-like Beta(1.69, 1.69) at start
        nn.init.zeros_(self.policy[-1].weight)
        nn.init.zeros_(self.policy[-1].bias)

    def forward(self, observations: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        hidden = avg_l1_norm(self.stem(observations))
        return self.policy(torch.cat((hidden, zs), dim=-1))


class HostWideBetaActor:
    """Fused C host mirror of fixed_encoder.zs + WideBetaActor for zero-GPU-sync rollouts."""

    def __init__(self, actor: WideBetaActor, encoder: Encoder, num_envs: int):
        self.stem = make_host_mirror(actor.stem, num_envs)
        self.encoder = tuple(make_host_mirror(nn.Sequential(layer), num_envs) for layer in (encoder.zs1, encoder.zs2, encoder.zs3))
        self.policy = make_host_mirror(actor.policy, num_envs)
        width = actor.stem[0].out_features
        zs_dim = encoder.zs3.out_features
        self.joint = np.empty((num_envs, width + zs_dim), dtype=np.float32)
        self.hidden, self.zs = self.joint[:, :width], self.joint[:, width:]
        self.negative = np.empty((num_envs, encoder.zs1.out_features), dtype=np.float32)
        self.h_mag = np.empty((num_envs, width), dtype=np.float32)
        self.z_mag = np.empty((num_envs, zs_dim), dtype=np.float32)
        self.scale = np.empty((num_envs, 1), dtype=np.float32)
        self.refresh()

    def refresh(self):
        for mirror in (self.stem, *self.encoder, self.policy):
            mirror.refresh()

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
        self._elu(latent)
        latent = second(latent)
        self._elu(latent)
        latent = third(latent)
        self._avg_l1(latent, self.z_mag, self.zs)
        return self.policy(self.joint)


class Agent(nn.Module):
    def __init__(self, envs, args: Args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("MB-SALE-Beta requires a Box action space")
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
        self.critic = EnsembleCritic(self.state_dim, d, args.zs_dim, args.hidden_dim, args.num_critics)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.encoder = Encoder(self.state_dim, d, args.zs_dim, args.hidden_dim)
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(self.encoder).requires_grad_(False)

    def policy(self, observations: torch.Tensor, zs: torch.Tensor | None = None):
        zs = self.fixed_encoder.zs(observations) if zs is None else zs
        return beta_shapes_bounded(self.actor(observations, zs), self.nu_max)

    def policy_target(self, observations: torch.Tensor, zs: torch.Tensor | None = None):
        zs = self.fixed_encoder_target.zs(observations) if zs is None else zs
        return beta_shapes_bounded(self.actor_target(observations, zs), self.nu_max)


class ActorQView:
    """Detached persistent views of critic + fixed_encoder for CUDA-graph-safe actor pathwise gradients."""

    def __init__(self, agent: Agent):
        self.agent = agent
        self.critic_params = {n: p.detach() for n, p in agent.critic.named_parameters()}
        self.critic_bufs = {n: b.detach() for n, b in agent.critic.named_buffers()}
        self.enc_params = {n: p.detach() for n, p in agent.fixed_encoder.named_parameters()}
        self.enc_bufs = {n: b.detach() for n, b in agent.fixed_encoder.named_buffers()}

    def __call__(self, observations: torch.Tensor, actions: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        # Functional call on fixed_encoder.zsa keeps action gradients without touching fixed_encoder requires_grad
        zsa = F.elu(
            F.linear(
                torch.cat((zs, actions), dim=1),
                self.enc_params["zsa1.weight"],
                self.enc_params["zsa1.bias"],
            )
        )
        zsa = F.elu(F.linear(zsa, self.enc_params["zsa2.weight"], self.enc_params["zsa2.bias"]))
        zsa = F.linear(zsa, self.enc_params["zsa3.weight"], self.enc_params["zsa3.bias"])
        return torch.func.functional_call(
            self.agent.critic, (self.critic_params, self.critic_bufs), (observations, actions, zsa, zs)
        )


class TrackingObsNorm(PooledObsNorm):
    """PooledObsNorm retaining raw current observations for canonical GPU re-normalization."""

    def __init__(self, num_envs: int, obs_shape):
        super().__init__(num_envs, obs_shape)
        self.raw = np.empty((num_envs,) + tuple(obs_shape), dtype=np.float32)

    def normalize(self, observations, rows=None, out_dtype=np.float32):
        self.raw[slice(None) if rows is None else rows] = observations
        return super().normalize(observations, rows=rows, out_dtype=out_dtype)


def raw_transition_observations(raw_next, terminations, truncations, infos):
    if not (np.count_nonzero(terminations) or np.count_nonzero(truncations)):
        return raw_next
    transition = np.array(raw_next, copy=True)
    finals, masks = infos.get("final_observation"), infos.get("_final_observation")
    if finals is None:
        raise RuntimeError("completed transition missing final_observation")
    for index in np.flatnonzero(np.logical_or(terminations, truncations)):
        if (masks is not None and not masks[index]) or finals[index] is None:
            raise RuntimeError(f"completed environment {index} missing final observation")
        transition[index] = finals[index]
    return transition


class MultiBatchTrajectoryRing:
    """Contiguous (K, T, E) GPU ring storing raw trajectories + behavior Beta log-probs + decoupled LAP priorities."""

    def __init__(self, history_span: int, num_steps: int, num_envs: int, history_decay: float, state_dim: int, action_dim: int, device):
        self.history_span = int(history_span)
        self.num_steps = int(num_steps)
        self.num_envs = int(num_envs)
        self.batch_size = self.num_steps * self.num_envs
        self.history_decay = float(history_decay)
        self.capacity = self.history_span * self.batch_size
        self.slot_ptr = 0
        self.num_slots = 0
        self.last_slot = 0
        self.size = 0

        self.raw_obs = torch.zeros(self.history_span, self.num_steps, self.num_envs, state_dim, device=device)
        self.raw_next = torch.zeros_like(self.raw_obs)
        self.native_actions = torch.zeros(self.history_span, self.num_steps, self.num_envs, action_dim, device=device)
        self.raw_rewards = torch.zeros(self.history_span, self.num_steps, self.num_envs, device=device)
        self.env_ids = torch.zeros(self.history_span, self.num_steps, self.num_envs, device=device, dtype=torch.long)
        self.terminations = torch.zeros(self.history_span, self.num_steps, self.num_envs, device=device)
        self.truncations = torch.zeros(self.history_span, self.num_steps, self.num_envs, device=device)
        self.beh_logprob = torch.zeros(self.history_span, self.num_steps, self.num_envs, device=device)

        self.raw_priority = torch.zeros(self.capacity, device=device)
        self.recency_weight = torch.zeros(self.capacity, device=device)
        self.eff_priority = torch.zeros(self.capacity, device=device)
        self.critic_cdf = torch.zeros(self.capacity, device=device)
        self.actor_cdf = torch.zeros(self.capacity, device=device)
        self.last = torch.zeros(1, device=device, dtype=torch.long)

    @torch.no_grad()
    def add(self, fields, terminations: torch.Tensor, truncations: torch.Tensor):
        device = self.raw_obs.device
        slot = self.slot_ptr
        start = slot * self.batch_size
        end = start + self.batch_size
        if self.num_slots == 0:
            init_p = torch.ones((), device=device)
        else:
            p0 = self.last_slot * self.batch_size
            prev_p = self.raw_priority[p0 : p0 + self.batch_size]
            init_p = torch.minimum(prev_p.max(), 2.5 * prev_p.mean()).clamp_min(1.0)
            self.recency_weight[: self.size].mul_(self.history_decay)
            self.eff_priority[: self.size].mul_(self.history_decay)

        self.raw_obs[slot].copy_(fields["raw_observations"])
        self.raw_next[slot].copy_(fields["raw_next"])
        nat = fields["native_actions"]
        self.native_actions[slot].copy_(nat)
        self.raw_rewards[slot].copy_(fields["raw_rewards"].squeeze(-1))
        self.env_ids[slot].copy_(fields["env_ids"].squeeze(-1).long())
        self.terminations[slot].copy_(terminations)
        self.truncations[slot].copy_(truncations)
        beh_lp = Beta(fields["behavior_alpha"], fields["behavior_beta"], validate_args=False).log_prob(nat).sum(-1)
        self.beh_logprob[slot].copy_(beh_lp)

        self.recency_weight[start:end].fill_(1.0)
        self.raw_priority[start:end].fill_(init_p)
        self.eff_priority[start:end].fill_(init_p)

        self.last_slot = slot
        self.slot_ptr = (slot + 1) % self.history_span
        self.num_slots = min(self.num_slots + 1, self.history_span)
        self.size = self.num_slots * self.batch_size
        self.last.fill_(self.size - 1)
        self.refresh_cdfs()

    @torch.no_grad()
    def refresh_cdfs(self):
        torch.cumsum(self.eff_priority, 0, out=self.critic_cdf)
        torch.cumsum(self.recency_weight, 0, out=self.actor_cdf)

    @torch.no_grad()
    def refresh_critic_cdf(self):
        torch.cumsum(self.eff_priority, 0, out=self.critic_cdf)

    def update_priorities(self, indices: torch.Tensor, priorities: torch.Tensor):
        self.raw_priority.scatter_reduce_(0, indices, priorities, reduce="amax", include_self=False)
        eff = priorities * self.recency_weight[indices]
        self.eff_priority.scatter_reduce_(0, indices, eff, reduce="amax", include_self=False)


class MultiBatchTrainer:
    """Vectorized Multi-Batch Retrace(lambda) + CUDA-graphed interleaved SALE/Critic/Beta-Actor trainer."""

    metric_names = (
        "encoder_loss",
        "critic_loss",
        "q_mean",
        "target_mean",
        "twin_gap_mean",
        "absolute_td",
        "huber_linear_fraction",
        "actor_q_mean",
        "actor_mpo_loss",
        "actor_kl",
        "actor_entropy",
        "beta_kl",
        "alpha_ent",
        "q_scale",
        "critic_pre_norm",
        "actor_pre_norm",
    )

    def __init__(self, agent: Agent, buffer: MultiBatchTrajectoryRing, args: Args, device):
        self.agent, self.buffer, self.args, self.device = agent, buffer, args, device
        self.encoder_params = tuple(agent.encoder.parameters())
        self.critic_params = tuple(agent.critic.parameters())
        self.actor_params = tuple(agent.actor.parameters())
        self.encoder_optimizer = torch.optim.Adam(self.encoder_params, lr=args.encoder_lr, fused=True, eps=1e-8)
        self.critic_optimizer = torch.optim.Adam(self.critic_params, lr=args.critic_lr, fused=True, eps=1e-8)
        self.actor_optimizer = torch.optim.Adam(self.actor_params, lr=args.actor_lr, fused=True, eps=1e-8)
        self.critic_view = ActorQView(agent)

        self.obs_means = torch.zeros(args.num_envs, agent.state_dim, device=device)
        self.obs_scales = torch.ones_like(self.obs_means)
        self.min_target = torch.full((), -1e8, device=device)
        self.max_target = torch.full((), 1e8, device=device)
        self.running_min = torch.full((), 1e8, device=device)
        self.running_max = torch.full((), -1e8, device=device)
        self.q_scale = torch.ones((), device=device)
        # Exact expectation of min(Q_i, Q_j) over random distinct pair (i, j) from M sorted critics:
        # for M=2 -> [1, 0] (= exact min); for M=4 -> [3/6, 2/6, 1/6, 0] (zero-variance REDQ!)
        M = args.num_critics
        redq_w = [2.0 * (M - 1 - i) / (M * (M - 1)) for i in range(M)]
        self.redq_weights = torch.tensor(redq_w, device=device, dtype=torch.float32)
        self.log_beta_kl = torch.tensor(math.log(args.init_beta_kl), device=device, dtype=torch.float32)
        self.log_alpha_ent = torch.tensor(math.log(args.init_alpha_ent), device=device, dtype=torch.float32)
        self.target_ent_buf = torch.tensor(args.target_entropy, device=device, dtype=torch.float32)

        # Precomputed per-rollout GPU caches (eliminates all target/encoder/normalization work from CUDA graph!)
        cap = buffer.capacity
        self.cached_obs = torch.empty(cap, agent.state_dim, device=device)
        self.cached_next_obs = torch.empty(cap, agent.state_dim, device=device)
        self.cached_actions = torch.empty(cap, agent.action_dim, device=device)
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
        self.block_graph = None

        self.slot_refresh_fn = graph_compile(self._refresh_slot_impl) if args.compile else self._refresh_slot_impl
        self.encoder_loss_fn = graph_compile(self._encoder_loss) if args.compile else self._encoder_loss
        self.critic_loss_fn = graph_compile(self._critic_loss) if args.compile else self._critic_loss
        self.actor_loss_fn = graph_compile(self._actor_loss) if args.compile else self._actor_loss
        self.sample_critic_fn = graph_compile(self._sample_critic) if args.compile else self._sample_critic
        self.sample_actor_fn = graph_compile(self._sample_actor) if args.compile else self._sample_actor
        self.finish_critic_fn = graph_compile(self._finish_critic) if args.compile else self._finish_critic
        self.finish_actor_fn = graph_compile(self._finish_actor) if args.compile else self._finish_actor

    @torch.no_grad()
    def set_normalizers(self, observations: TrackingObsNorm):
        self.obs_means.copy_(torch.as_tensor(observations.means, device=self.device, dtype=torch.float32))
        self.obs_scales.copy_(
            torch.as_tensor(np.sqrt(observations.variances + observations.epsilon), device=self.device, dtype=torch.float32)
        )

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
        """Exact pessimistic ensemble aggregator (identical for V_next and Q_beh so Retrace telescopes cleanly!)."""
        if self.args.num_critics == 2:
            return q_all.min(dim=-1).values
        q_sorted = q_all.sort(dim=-1).values
        return (q_sorted * self.redq_weights).sum(dim=-1)

    def _refresh_slot_impl(
        self,
        raw_obs: torch.Tensor,
        raw_next: torch.Tensor,
        native: torch.Tensor,
        rewards: torch.Tensor,
        env_ids: torch.Tensor,
        term: torch.Tensor,
        trunc: torch.Tensor,
        beh_lp: torch.Tensor,
    ):
        """Compiled per-slot (T, E) feature cache + pre-swap anchor cache + Retrace ingredients (single compile!)."""
        T, E = term.shape
        B = T * E
        env_flat = env_ids.reshape(B)
        means = self.obs_means[env_flat]
        scales = self.obs_scales[env_flat]
        obs = ((raw_obs.reshape(B, -1) - means) / scales).clamp(-10.0, 10.0)
        next_obs = ((raw_next.reshape(B, -1) - means) / scales).clamp(-10.0, 10.0)
        nat_flat = native.reshape(B, -1)
        actions = 2.0 * nat_flat - 1.0

        # New fixed_encoder features for critic & actor training
        zs = self.agent.fixed_encoder.zs(obs)
        zsa = self.agent.fixed_encoder.zsa(zs, actions)

        # Pre-swap anchor policy (exact actor_target under fixed_encoder_target!)
        targ_zs = self.agent.fixed_encoder_target.zs(obs)
        old_alpha, old_beta = self.agent.policy_target(obs, targ_zs)

        # Next-state target value V_targ(s') under actor_target + critic_target
        targ_next_zs = self.agent.fixed_encoder_target.zs(next_obs)
        next_a, next_b = self.agent.policy_target(next_obs, targ_next_zs)
        S = self.args.next_policy_samples
        next_nat = Beta(next_a, next_b, validate_args=False).sample((S,)).clamp(1e-5, 1.0 - 1e-5)
        next_phys = (2.0 * next_nat - 1.0).reshape(S * B, -1)
        next_obs_rep = next_obs.unsqueeze(0).expand(S, -1, -1).reshape(S * B, -1)
        targ_next_zs_rep = targ_next_zs.unsqueeze(0).expand(S, -1, -1).reshape(S * B, -1)
        targ_next_zsa = self.agent.fixed_encoder_target.zsa(targ_next_zs_rep, next_phys)
        q_next_all = self.agent.critic_target(next_obs_rep, next_phys, targ_next_zsa, targ_next_zs_rep)  # (S*B, M)
        v_next = self._aggregate_target_q(q_next_all).view(S, B).mean(0)
        v_next_clipped = v_next.clamp(self.min_target, self.max_target)
        clip_frac = (v_next_clipped != v_next).float().mean()

        rew_flat = rewards.reshape(B)
        term_flat = term.reshape(B)
        td0_target = rew_flat + self.args.gamma * (1.0 - term_flat) * v_next_clipped

        if self.args.retrace_lambda <= 0.0:
            q_beh = torch.zeros(T, E, device=obs.device)
            c = torch.zeros(T, E, device=obs.device)
        else:
            targ_zsa = self.agent.fixed_encoder_target.zsa(targ_zs, actions)
            # Match Q_beh aggregator identically to V_next so E[V_next - Q_beh] == 0 on-policy!
            q_beh_all = self.agent.critic_target(obs, actions, targ_zsa, targ_zs)
            q_beh = self._aggregate_target_q(q_beh_all).view(T, E)
            cur_lp = Beta(old_alpha, old_beta, validate_args=False).log_prob(nat_flat).sum(-1)
            log_rho = (cur_lp - beh_lp.reshape(B)).clamp(-10.0, 0.0)
            c = (self.args.retrace_lambda * log_rho.exp()).view(T, E)
        return obs, next_obs, actions, zs, zsa, old_alpha, old_beta, td0_target.view(T, E), q_beh, c, clip_frac

    @torch.no_grad()
    def refresh_retrace_targets(self):
        clip_sum = torch.zeros((), device=self.device)
        B = self.buffer.batch_size
        n_slots = self.buffer.num_slots
        for slot in range(n_slots):
            s = slot * B
            e = s + B
            obs, next_obs, actions, zs, zsa, old_a, old_b, td0, q_beh, c, clip_frac = self.slot_refresh_fn(
                self.buffer.raw_obs[slot],
                self.buffer.raw_next[slot],
                self.buffer.native_actions[slot],
                self.buffer.raw_rewards[slot],
                self.buffer.env_ids[slot],
                self.buffer.terminations[slot],
                self.buffer.truncations[slot],
                self.buffer.beh_logprob[slot],
            )
            self.cached_obs[s:e].copy_(obs)
            self.cached_next_obs[s:e].copy_(next_obs)
            self.cached_actions[s:e].copy_(actions)
            self.cached_zs[s:e].copy_(zs)
            self.cached_zsa[s:e].copy_(zsa)
            self.cached_old_alpha[s:e].copy_(old_a)
            self.cached_old_beta[s:e].copy_(old_b)
            self._td0_buf[slot].copy_(td0)
            self._qbeh_buf[slot].copy_(q_beh)
            self._c_buf[slot].copy_(c)
            clip_sum.add_(clip_frac)

        # One batched backward Retrace(lambda) scan over all active slots (zero Inductor loop unrolling!)
        td0_active = self._td0_buf[:n_slots]
        if self.args.retrace_lambda <= 0.0:
            targets_3d = td0_active
            self.last_retrace_c.zero_()
        else:
            qbeh_active = self._qbeh_buf[:n_slots]
            c_active = self._c_buf[:n_slots]
            delta = td0_active - qbeh_active
            done = (self.buffer.terminations[:n_slots] + self.buffer.truncations[:n_slots]).clamp(max=1.0)
            T = self.buffer.num_steps
            ret_diff = torch.empty_like(delta)
            ret_diff[:, T - 1] = delta[:, T - 1]
            acc = delta[:, T - 1]
            gamma = self.args.gamma
            for t in range(T - 2, -1, -1):
                acc = delta[:, t] + gamma * (1.0 - done[:, t]) * c_active[:, t + 1] * acc
                ret_diff[:, t] = acc
            targets_3d = qbeh_active + ret_diff
            self.last_retrace_c.copy_(c_active.mean())
        flat_targets = targets_3d.reshape(n_slots * B, 1)
        self.cached_targets[: n_slots * B].copy_(flat_targets)
        torch.minimum(self.running_min, flat_targets.min(), out=self.running_min)
        torch.maximum(self.running_max, flat_targets.max(), out=self.running_max)
        self.last_clip_frac.copy_(clip_sum / float(max(1, n_slots)))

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

    def _encoder_loss(self, obs: torch.Tensor, actions: torch.Tensor, next_obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            target = self.agent.encoder.zs(next_obs)
        pred = self.agent.encoder.zsa(self.agent.encoder.zs(obs), actions)
        return F.mse_loss(pred, target)

    def _critic_loss(self, obs: torch.Tensor, actions: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor, targets: torch.Tensor):
        pred = self.agent.critic(obs, actions, zsa, zs)
        td = (pred - targets).abs()
        loss = lap_huber_ensemble(td, self.args.min_priority)
        return loss, td.detach(), pred.detach()

    def _actor_loss(self, obs: torch.Tensor, zs: torch.Tensor, old_alpha: torch.Tensor, old_beta: torch.Tensor):
        alpha, beta = self.agent.policy(obs, zs)
        dist = Beta(alpha, beta, validate_args=False)
        P = self.args.pathwise_samples
        B, d = obs.shape[0], self.agent.action_dim
        nat = dist.rsample((P,)).clamp(1e-5, 1.0 - 1e-5)
        phys = (2.0 * nat - 1.0).reshape(P * B, d)
        obs_rep = obs.unsqueeze(0).expand(P, -1, -1).reshape(P * B, -1)
        zs_rep = zs.unsqueeze(0).expand(P, -1, -1).reshape(P * B, -1)
        q_raw = self.critic_view(obs_rep, phys, zs_rep).mean(-1).mean()
        j_path = q_raw / self.q_scale.clamp_min(1.0).detach()

        if self.args.mpo_coef > 0.0:
            with torch.no_grad():
                M_mpo = self.args.mpo_samples
                pa = 1.0 + self.args.mpo_probe_shrink * (old_alpha - 1.0)
                pb = 1.0 + self.args.mpo_probe_shrink * (old_beta - 1.0)
                nat_m = Beta(pa, pb, validate_args=False).sample((M_mpo,)).clamp(1e-5, 1.0 - 1e-5)
                phys_m = (2.0 * nat_m - 1.0).reshape(M_mpo * B, d)
                obs_m = obs.unsqueeze(0).expand(M_mpo, -1, -1).reshape(M_mpo * B, -1)
                zs_m = zs.unsqueeze(0).expand(M_mpo, -1, -1).reshape(M_mpo * B, -1)
                q_m = self.critic_view(obs_m, phys_m, zs_m).mean(-1).view(M_mpo, B)
                q_norm = (q_m - q_m.mean(0, keepdim=True)) / (q_m.std(0, keepdim=True) + 1e-4)
                w_m = F.softmax(q_norm / self.args.mpo_temp, dim=0)
            logp_m = dist.log_prob(nat_m).sum(-1)
            j_mpo = (w_m * logp_m).sum(0).mean()
        else:
            j_mpo = torch.zeros((), device=obs.device)

        kl_mean = exact_beta_kl_per_state(old_alpha, old_beta, alpha, beta).mean()
        kl_excess = F.relu(kl_mean - 2.0 * self.args.target_kl)
        beta_kl = self.log_beta_kl.exp().detach()
        kl_pen = beta_kl * kl_mean + self.args.kl_barrier_coef * kl_excess.square()

        ent_mean = (dist.entropy() + self.agent.log_action_scale).sum(-1).mean()
        alpha_ent = self.log_alpha_ent.exp().detach()

        loss = -(j_path + self.args.mpo_coef * j_mpo + alpha_ent * ent_mean - kl_pen)
        return loss, q_raw.detach(), j_mpo.detach(), kl_mean.detach(), ent_mean.detach()

    @torch.no_grad()
    def _finish_critic(self, idx, enc_loss, crit_loss, td, targets, pred, critic_norm):
        abs_td = td.max(1).values
        priorities = abs_td.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
        self.buffer.update_priorities(idx, priorities)
        # Scale Q to O(10) so d(Q/q_scale)/da ~ O(0.3-1.0), matching beta_kl, alpha_ent, and mpo_coef!
        q_abs = pred.abs().mean() / 10.0
        self.q_scale.mul_(0.995).add_(q_abs, alpha=0.005)
        twin_gap = (pred.max(1).values - pred.min(1).values).mean()
        self.metrics[0].copy_(enc_loss)
        self.metrics[1].copy_(crit_loss)
        self.metrics[2].copy_(pred.mean())
        self.metrics[3].copy_(targets.mean())
        self.metrics[4].copy_(twin_gap)
        self.metrics[5].copy_(td.mean())
        self.metrics[6].copy_((td >= self.args.min_priority).float().mean())
        self.metrics[13].copy_(self.q_scale.clamp_min(1.0))
        self.metrics[14].copy_(critic_norm)

    @torch.no_grad()
    def _finish_actor(self, actor_q, j_mpo, kl_mean, ent_mean, actor_norm):
        kl_err = ((kl_mean - self.args.target_kl) / self.args.target_kl).clamp(-1.0, 5.0)
        self.log_beta_kl.add_(self.args.dual_lr * kl_err).clamp_(math.log(1e-2), math.log(500.0))
        ent_err = (self.target_ent_buf - ent_mean).clamp(-2.0, 2.0)
        self.log_alpha_ent.add_(self.args.dual_lr * ent_err).clamp_(math.log(1e-5), math.log(10.0))
        self.metrics[7].copy_(actor_q)
        self.metrics[8].copy_(j_mpo)
        self.metrics[9].copy_(kl_mean)
        self.metrics[10].copy_(ent_mean)
        self.metrics[11].copy_(self.log_beta_kl.exp())
        self.metrics[12].copy_(self.log_alpha_ent.exp())
        self.metrics[15].copy_(actor_norm)

    def _single_critic_step(self):
        uniforms = torch.rand(self.args.critic_batch_size, device=self.device)
        idx, obs, actions, next_obs, zs, zsa, targets = self.sample_critic_fn(uniforms)
        self.encoder_optimizer.zero_grad(set_to_none=False)
        enc_loss = self.encoder_loss_fn(obs, actions, next_obs)
        enc_loss.backward()
        self.encoder_optimizer.step()

        self.critic_optimizer.zero_grad(set_to_none=False)
        crit_loss, td, pred = self.critic_loss_fn(obs, actions, zsa, zs, targets)
        crit_loss.backward()
        critic_norm = nn.utils.get_total_norm([p.grad for p in self.critic_params if p.grad is not None], foreach=True)
        self.critic_optimizer.step()
        self.finish_critic_fn(idx, enc_loss.detach(), crit_loss.detach(), td, targets, pred, critic_norm)

    def _single_actor_step(self):
        uniforms = torch.rand(self.args.actor_batch_size, device=self.device)
        obs, zs, old_a, old_b = self.sample_actor_fn(uniforms)
        self.actor_optimizer.zero_grad(set_to_none=False)
        loss, actor_q, j_mpo, kl_mean, ent_mean = self.actor_loss_fn(obs, zs, old_a, old_b)
        loss.backward()
        actor_norm = nn.utils.clip_grad_norm_(self.actor_params, self.args.max_grad_norm, foreach=True)
        self.actor_optimizer.step()
        self.finish_actor_fn(actor_q, j_mpo, kl_mean, ent_mean, actor_norm)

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
                self.q_scale,
                self.log_beta_kl,
                self.log_alpha_ent,
                self.metrics,
                self.metrics_acc,
            ],
        )
        self.block_graph = graphs[0]
        torch.cuda.set_rng_state(random_state, self.device)
        gc.collect()

    def train_rollout(self):
        if self.updates > 0:
            self.hard_update()
        self.refresh_retrace_targets()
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
        return self.metrics_acc / float(self.args.critic_updates_per_rollout)


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("MB-SALE-Beta requires CUDA")
    if args.num_critics < 2:
        raise ValueError("num_critics >= 2 required")
    if args.conc_max <= 4.0:
        raise ValueError("conc_max > 4.0 required")
    if not (0.0 <= args.retrace_lambda <= 1.0):
        raise ValueError("retrace_lambda must lie in [0, 1]")
    if args.history_span < 1 or not (0.0 < args.history_decay <= 1.0):
        raise ValueError("history_span >= 1 and 0 < history_decay <= 1 required")
    if not (1 <= args.min_slots <= args.history_span):
        raise ValueError("1 <= min_slots <= history_span required")
    if args.critic_updates_per_rollout % args.critic_graph_block_size != 0:
        raise ValueError("critic_updates_per_rollout must be divisible by critic_graph_block_size")
    if args.critic_graph_block_size % args.policy_freq != 0:
        raise ValueError("critic_graph_block_size must be divisible by policy_freq")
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
        agent = Agent(envs, args).to(device)
        buffer = MultiBatchTrajectoryRing(
            args.history_span, args.num_steps, args.num_envs, args.history_decay, agent.state_dim, agent.action_dim, device
        )
        trainer = MultiBatchTrainer(agent, buffer, args, device)
        gae_fn = get_gae_fn(compiled=False, explicit_next_values=True)

        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        host_actor = HostWideBetaActor(agent.actor, agent.fixed_encoder, args.num_envs)
        low, high = (v.cpu().numpy() for v in (agent.action_low, agent.action_high))
        sampling_generator = np.random.default_rng(args.seed)
        nu_max = agent.nu_max

        def act(observations):
            logits = host_actor(observations)
            alpha, beta = beta_concentrations_bounded_host(logits, nu_max)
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
        obs_norm = TrackingObsNorm(args.num_envs, obs_shape)
        rew_norm = VectorRewardNorm(args.num_envs, args.gamma)
        env_ids = np.arange(args.num_envs, dtype=np.float32)[:, None]
        timer = PhaseTimer()
        start_time = time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if horizon:
            phases = compute_phase_offsets(args.num_envs, horizon, args.seed)
            writer.add_text("initial_phase_offsets", ",".join(map(str, phases)))
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=lambda obs: act(obs)[1], horizon=horizon, phase_offsets=phases, seed=args.seed
            )
            next_obs_np, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            next_obs_np, global_step = obs_norm.normalize(raw), 0
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)
        interval_start, interval_step = time.perf_counter(), global_step
        log_every = max(1, 16384 // args.batch_size)  # log diagnostics every ~16k env steps (matches v1/v2 cadence)

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            host_actor.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    observations = next_obs_np
                    raw_observations = obs_norm.raw.copy()
                    native, actions, beh_alpha, beh_beta = act(observations)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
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
                    post_kl = exact_beta_kl_per_state(b_alpha, b_beta, cur_alpha, cur_beta).mean()
                    tot_conc = cur_alpha + cur_beta
                    phys_std = 2.0 * (cur_alpha * cur_beta / (tot_conc.square() * (tot_conc + 1.0))).sqrt()
                    # Diagnostic GAE EV on latest rollout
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
                    eff_c = trainer.last_retrace_c
                    eff_h = 1.0 / (1.0 - args.gamma * eff_c).clamp_min(1e-4)
                    logged = gather_metrics({
                        **{f"train/{name}": val for name, val in zip(trainer.metric_names, avg_metrics)},
                        "losses/post_update_kl": post_kl,
                        "losses/explained_variance": explained_variance(b_vals, gae_ret.flatten()),
                        "policy/std_mean": phys_std.mean(),
                        "policy/concentration_mean": tot_conc.mean(),
                        "retrace/mean_c": eff_c,
                        "retrace/eff_horizon": eff_h,
                        "critic/target_clip_fraction": trainer.last_clip_frac,
                    })
                for name, value in logged.items():
                    if name != "losses/explained_variance" and not np.isfinite(value):
                        raise FloatingPointError(f"nonfinite metric {name}")
                    writer.add_scalar(name, value, global_step)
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
