# On-Policy Batch-History TD(0) Q + SALE + Pathwise Beta Fisher (v1).
#
# Leverages recent on-policy batch history (K=4..8 recent rollouts with exponential recency decay,
# GPU canonical re-normalization, and zero stale 16-batch off-policy replay) on top of v46's
# strictly on-policy TD(0) Twin-Q + SALE + analytic Beta Fisher CG engine (15,793 / 12,328 AUC):
# 1. RecencyLAPBuffer: maintains raw_priority, recency_weight=history_decay**age, and eff_priority
#    (zero per-step multiply overhead, zero stale-slot outlier contamination of new k=0 init priority,
#    chunked static-shape feature cache refresh for zero Inductor recompiles).
# 2. Start-of-segment hard_update(): aligns fixed_encoder/target refreshes to segment starts so the
#    critic always gets a full 256-step adaptation window on the active fixed_encoder before ActorTrainer.
# 3. Supports 3 clean batch-history regimes: (A) K=4 recency-weighted 1024-step rollouts,
#    (B) Half-Horizon Fresh Rollout + Batch History (num_steps=512, K=8, decay=0.707 -> 976 fresh
#    on-policy Fisher steps at matched 500k critic steps & 65k history), and (C) Interleaved 2-Round
#    Policy Iteration (512 critic -> Fisher 1 -> 512 critic on pi_1 -> Fisher 2, Round-1 distill only).
# 4. Guarded zs_distill (skips wasted 60-HVP refits when switch KL > 5.0) + critic_graph_block_size=16
#    for ~1.5-2x faster wall-clock SPS than v46 while preserving exact 80-iter Fisher CG quality.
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
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    NATIVE_TASKS,
    ActorQView,
    Agent,
    TrackingObsNorm,
    ZsHostActor,
    actor_concentrations,
    beta_fisher_product,
    beta_kl_descent,
    canonical_observation_pairs,
    exact_beta_kl,
    exact_beta_kl_dimensions,
    flat_actor,
    lap_huber,
    make_gae_fn,
    make_training_env,
    normalize_rows,
    normalized_gae_inputs,
    pathwise_actor_loss,
    raw_transition_observations,
    split_actor,
)
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.ppo_loop import device_minibatches, explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host, make_beta_sampler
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
    critic_lr: float = 3e-4
    encoder_lr: float = 3e-4
    num_envs: int = 16
    num_steps: int = 1024
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # Batch-History & Multi-Round Policy Iteration Controls
    history_span: int = 4
    """number of most recent on-policy rollouts retained (1 = exact fresh v46; 4 at h=1024 or 8 at h=512 -> 65,536 rows)"""
    history_decay: float = 0.50
    """exponential recency multiplier applied to prior rollouts' effective LAP priority each rollout"""
    num_rounds: int = 1
    """interleaved critic+Fisher rounds per rollout (1 = standard/half-horizon; 2 = 512+512 interleaved 2-round)"""
    critic_updates_per_rollout: int = 1024
    """total critic+SALE SGD steps per rollout (split equally across num_rounds)"""

    # Actor Fisher Trust Region (exact v46 tanh + mode_softplus defaults)
    actor_mode: str = "pathwise_fisher"
    pathwise_samples: int = 1
    actor_gradient_passes: int = 10
    actor_gradient_batch_size: int = 2048
    actor_fisher_damping: float = 0.001
    actor_cg_iterations: int = 80
    actor_cg_tolerance: float = 1e-5
    actor_kl_target: float = 0.03
    actor_kl_margin: float = 1e-6
    actor_kl_backtracks: int = 12
    actor_kl_refinements: int = 8
    actor_gain_trials: int = 4
    actor_validation_samples: int = 8
    actor_validation_batch_size: int = 4096
    actor_gain_se_multiplier: float = 2.0
    clip_coef: float = 0.2
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5
    hidden_dim: int = 256
    zs_dim: int = 256
    actor_arch: Literal["tanh", "residual"] = "tanh"
    beta_head: Literal["softplus", "mode_softplus"] = "mode_softplus"
    actor_width: int = 64
    actor_blocks: int = 3
    zs_snapshot: str = "distill"
    zs_distill_steps: int = 3
    zs_distill_cg_iterations: int = 20
    zs_distill_max_kl: float = 5.0
    """skip 60-HVP distill refit when raw switch KL already exceeds this threshold"""

    # Critic / SALE / LAP / Fast Block Graphs
    critic_batch_size: int = 256
    critic_graph_block_size: int = 16
    """SGD steps per CUDA graph replay (16 divides 256-step target segments cleanly -> ~2-3x faster critic)"""
    critic_feature_cache: bool = True
    critic_fuse_sample: bool = True
    critic_fuse_finish: bool = True
    target_update_samples: int = 65536
    """256 author-sized 256-row updates per target segment (start-of-segment aligned)"""
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4
    baseline_samples: int = 8
    next_policy_samples: int = 1

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "default"
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    capture_video: bool = False
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


class RecencyLAPBuffer:
    """Short-window on-policy batch-history GPU ring buffer with decoupled raw/recency/effective LAP priorities."""

    def __init__(self, history_span: int, batch_size: int, history_decay: float, state_dim: int, action_dim: int, device):
        self.history_span = int(history_span)
        self.batch_size = int(batch_size)
        self.history_decay = float(history_decay)
        self.capacity = self.history_span * self.batch_size
        self.ptr = 0
        self.size = 0
        self.last_slot_start = 0
        self.fields, width = {}, 0
        for name, dim in (
            ("raw_observations", state_dim),
            ("native_actions", action_dim),
            ("raw_next", state_dim),
            ("raw_rewards", 1),
            ("env_ids", 1),
            ("terminations", 1),
            ("truncations", 1),
        ):
            self.fields[name] = slice(width, width + dim)
            width += dim
        self.data = torch.zeros(self.capacity, width, device=device)
        self.raw_priority = torch.zeros(self.capacity, device=device)
        self.recency_weight = torch.zeros(self.capacity, device=device)
        self.eff_priority = torch.zeros(self.capacity, device=device)
        self.last = torch.zeros(1, device=device, dtype=torch.long)

    @torch.no_grad()
    def add(self, fields, terminations, truncations):
        count = terminations.numel()
        if count != self.batch_size:
            raise ValueError(f"expected rollout of {self.batch_size} rows, got {count}")
        device = self.data.device
        if self.history_span == 1:
            self.ptr = 0
            self.size = 0
            self.raw_priority.zero_()
            self.recency_weight.zero_()
            self.eff_priority.zero_()
            init_p = torch.ones((), device=device)
        else:
            if self.size == 0:
                init_p = torch.ones((), device=device)
            else:
                # Robust k=0 init priority from ONLY the previous newest slot (immune to stale k=K-1 outliers!)
                prev_p = self.raw_priority[self.last_slot_start : self.last_slot_start + count]
                init_p = torch.minimum(prev_p.max(), 2.5 * prev_p.mean()).clamp_min(1.0)
                self.recency_weight[: self.size].mul_(self.history_decay)
                self.eff_priority[: self.size].mul_(self.history_decay)

        indices = torch.arange(self.ptr, self.ptr + count, device=device)
        for name, sl in self.fields.items():
            source = terminations if name == "terminations" else truncations if name == "truncations" else fields[name]
            self.data[:, sl].index_copy_(0, indices, source.reshape(count, -1))
        self.recency_weight.index_fill_(0, indices, 1.0)
        self.raw_priority.index_fill_(0, indices, init_p)
        self.eff_priority.index_fill_(0, indices, init_p)
        self.last_slot_start = self.ptr
        self.ptr = (self.ptr + count) % self.capacity
        self.size = min(self.size + count, self.capacity)
        self.last.fill_(self.size - 1)

    def update_priorities(self, indices, priorities):
        self.raw_priority.scatter_reduce_(0, indices, priorities, reduce="amax", include_self=False)
        eff = priorities * self.recency_weight[indices]
        self.eff_priority.scatter_reduce_(0, indices, eff, reduce="amax", include_self=False)

    def k0_mass_fraction(self) -> torch.Tensor:
        if self.size == 0:
            return torch.ones((), device=self.data.device)
        k0_sum = self.eff_priority[self.last_slot_start : self.last_slot_start + self.batch_size].sum()
        tot_sum = self.eff_priority[: self.size].sum().clamp_min(1e-12)
        return k0_sum / tot_sum


class HistoryCriticTrainer:
    """Captured SALE/LAP/Huber critic over RecencyLAPBuffer with start-of-segment target refreshes & static chunked cache."""

    metric_names = (
        "encoder_loss",
        "critic_loss",
        "q_mean",
        "target_mean",
        "absolute_td",
        "priority_floor_fraction",
        "huber_linear_fraction",
        "target_clip_fraction",
        "encoder_pre_norm",
        "critic_pre_norm",
    )

    def __init__(self, agent: Agent, buffer: RecencyLAPBuffer, args: Args, device):
        self.agent, self.buffer, self.args = agent, buffer, args
        self.encoder_parameters = tuple(agent.encoder.parameters())
        self.critic_parameters = tuple(agent.critic.parameters())
        self.encoder_optimizer = torch.optim.Adam(self.encoder_parameters, lr=args.encoder_lr, fused=True, eps=1e-8)
        self.critic_optimizer = torch.optim.Adam(self.critic_parameters, lr=args.critic_lr, fused=True, eps=1e-8)
        self.obs_means = torch.zeros(args.num_envs, agent.state_dim, device=device)
        self.obs_scales = torch.ones_like(self.obs_means)
        self.reward_scales = torch.ones(args.num_envs, device=device)
        self.min_target = torch.zeros((), device=device)
        self.max_target = torch.zeros((), device=device)
        self.running_min = torch.full((), 1e8, device=device)
        self.running_max = torch.full((), -1e8, device=device)
        self.metrics = torch.zeros(len(self.metric_names), device=device)
        self.metrics_accumulator = torch.zeros_like(self.metrics)
        self.sampled_examples = 0
        self.updates = 0
        self.target_version = 0
        self.next_target_update = args.target_update_samples
        self.graph = None
        self.block_graph = None
        self.last_graph_launches = 0
        self.cache_generation = 0
        if args.critic_feature_cache:
            self.cached_zs = torch.empty(buffer.capacity, args.zs_dim, device=device)
            self.cached_zsa = torch.empty_like(self.cached_zs)
            self.cached_target_zs = torch.empty_like(self.cached_zs)
            self.cached_alpha = torch.empty(buffer.capacity, agent.action_dim, device=device)
            self.cached_beta = torch.empty_like(self.cached_alpha)
        self.encoder_loss_fn = self._compile(self._encoder_loss)
        self.critic_loss_fn = self._compile(self._cached_critic_loss if args.critic_feature_cache else self._critic_loss)
        self.cache_feature_fn = self._compile(self._cache_features)
        self.cache_policy_fn = self._compile(agent.policy)
        self.sample_fn = self._compile(self._sample_rows) if args.critic_fuse_sample else None
        self.finish_fn = self._compile(self._finish) if args.critic_fuse_finish else self._finish

    def _compile(self, fn):
        if not self.args.compile:
            return fn
        return graph_compile(fn)

    def set_normalizers(self, observations, rewards):
        self.obs_means.copy_(torch.as_tensor(observations.means, device=self.obs_means.device, dtype=torch.float32))
        self.obs_scales.copy_(
            torch.as_tensor(np.sqrt(observations.variances + observations.epsilon), device=self.obs_means.device, dtype=torch.float32)
        )
        self.reward_scales.copy_(
            torch.as_tensor(np.sqrt(rewards.variances + rewards.epsilon), device=self.obs_means.device, dtype=torch.float32)
        )

    def _encoder_loss(self, observations, actions, next_observations):
        with torch.no_grad():
            target = self.agent.encoder.zs(next_observations)
        prediction = self.agent.encoder.zsa(self.agent.encoder.zs(observations), actions)
        return F.mse_loss(prediction, target)

    def _critic_loss(self, observations, actions, next_observations, rewards, terminations):
        agent, args = self.agent, self.args
        with torch.no_grad():
            alpha, beta = agent.policy(next_observations)
            native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1 - 1e-6)
            draws, batch, dim = native.shape
            repeated = next_observations.unsqueeze(0).expand(draws, -1, -1).reshape(draws * batch, -1)
            next_q = agent.q_values(repeated, (2 * native - 1).reshape(draws * batch, dim), target=True).min(1).values
            next_q = next_q.view(draws, batch).mean(0).unsqueeze(-1)
            if args.target_range:
                clipped = next_q.clamp(self.min_target, self.max_target)
                clip_fraction = (clipped != next_q).float().mean()
            else:
                clipped, clip_fraction = next_q, torch.zeros((), device=next_q.device)
            targets = rewards + args.gamma * (1 - terminations) * clipped
            zs = agent.fixed_encoder.zs(observations)
            zsa = agent.fixed_encoder.zsa(zs, actions)
        prediction = agent.critic(observations, actions, zsa, zs)
        td = (prediction - targets).abs()
        loss = lap_huber(td, args.min_priority)
        return loss, td.detach(), targets.detach(), prediction.detach(), clip_fraction

    def _cache_features(self, observations, actions, next_observations):
        zs = self.agent.fixed_encoder.zs(observations)
        zsa = self.agent.fixed_encoder.zsa(zs, actions)
        target_zs = self.agent.fixed_encoder_target.zs(next_observations)
        return zs, zsa, target_zs

    @torch.no_grad()
    def refresh_feature_cache(self, *, refresh_policy: bool):
        """Refresh cached SALE features & next-policy Beta params in fixed batch_size chunks (zero recompilations!)."""
        if not self.args.critic_feature_cache or not self.buffer.size:
            return
        chunk = self.buffer.batch_size
        for start in range(0, self.buffer.size, chunk):
            end = start + chunk
            observations, actions, next_observations, _, _ = normalize_rows(
                self.buffer.data[start:end], self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales
            )
            zs, zsa, target_zs = self.cache_feature_fn(observations, actions, next_observations)
            self.cached_zs[start:end].copy_(zs)
            self.cached_zsa[start:end].copy_(zsa)
            self.cached_target_zs[start:end].copy_(target_zs)
            if refresh_policy:
                alpha, beta = self.cache_policy_fn(next_observations)
                self.cached_alpha[start:end].copy_(alpha)
                self.cached_beta[start:end].copy_(beta)
        self.cache_generation += 1

    def _cached_critic_loss(self, observations, actions, next_observations, rewards, terminations, indices):
        agent, args = self.agent, self.args
        with torch.no_grad():
            alpha, beta = self.cached_alpha[indices], self.cached_beta[indices]
            native = Beta(alpha, beta, validate_args=False).sample((args.next_policy_samples,)).clamp(1e-6, 1 - 1e-6)
            draws, batch, dim = native.shape
            repeated = next_observations.unsqueeze(0).expand(draws, -1, -1).reshape(draws * batch, -1)
            physical = (2 * native - 1).reshape(draws * batch, dim)
            target_zs = self.cached_target_zs[indices][None].expand(draws, -1, -1).reshape(draws * batch, -1)
            target_zsa = agent.fixed_encoder_target.zsa(target_zs, physical)
            next_q = agent.critic_target(repeated, physical, target_zsa, target_zs).min(1).values
            next_q = next_q.view(draws, batch).mean(0).unsqueeze(-1)
            if args.target_range:
                clipped = next_q.clamp(self.min_target, self.max_target)
                clip_fraction = (clipped != next_q).float().mean()
            else:
                clipped, clip_fraction = next_q, torch.zeros((), device=next_q.device)
            targets = rewards + args.gamma * (1 - terminations) * clipped
            zs, zsa = self.cached_zs[indices], self.cached_zsa[indices]
        prediction = agent.critic(observations, actions, zsa, zs)
        td = (prediction - targets).abs()
        loss = lap_huber(td, args.min_priority)
        return loss, td.detach(), targets.detach(), prediction.detach(), clip_fraction

    def _sample_rows(self, uniforms):
        cumulative = self.buffer.eff_priority.cumsum(0)
        total = cumulative.gather(0, self.buffer.last).squeeze(0)
        indices = torch.searchsorted(cumulative, uniforms * total, right=True)
        indices = torch.minimum(indices, self.buffer.last)
        rows = self.buffer.data[indices]
        normalized = normalize_rows(rows, self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales)
        return indices, normalized

    @torch.no_grad()
    def _finish(self, indices, encoder_loss, critic_loss, td, targets, prediction, clip_fraction, encoder_norm, critic_norm):
        absolute_td = td.max(1).values
        priorities = absolute_td.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
        self.buffer.update_priorities(indices, priorities)
        torch.minimum(self.running_min, targets.min(), out=self.running_min)
        torch.maximum(self.running_max, targets.max(), out=self.running_max)
        self.metrics.copy_(
            torch.stack((
                encoder_loss,
                critic_loss,
                prediction.mean(),
                targets.mean(),
                td.mean(),
                (absolute_td <= self.args.min_priority).float().mean(),
                (td >= self.args.min_priority).float().mean(),
                clip_fraction,
                encoder_norm,
                critic_norm,
            ))
        )
        self.metrics_accumulator.add_(self.metrics)

    def _step(self):
        uniforms = torch.rand(self.args.critic_batch_size, device=self.metrics.device)
        if self.sample_fn is not None:
            indices, normalized = self.sample_fn(uniforms)
        else:
            indices, normalized = self._sample_rows(uniforms)
        observations, actions, next_observations, rewards, terminations = normalized
        self.encoder_optimizer.zero_grad(set_to_none=False)
        encoder_loss = self.encoder_loss_fn(observations, actions, next_observations)
        encoder_loss.backward()
        encoder_norm = nn.utils.get_total_norm([p.grad for p in self.encoder_parameters if p.grad is not None], foreach=True)
        self.encoder_optimizer.step()
        self.critic_optimizer.zero_grad(set_to_none=False)
        inputs = (observations, actions, next_observations, rewards, terminations)
        if self.args.critic_feature_cache:
            inputs = (*inputs, indices)
        critic_loss, td, targets, prediction, clip_fraction = self.critic_loss_fn(*inputs)
        critic_loss.backward()
        critic_norm = nn.utils.get_total_norm([p.grad for p in self.critic_parameters if p.grad is not None], foreach=True)
        self.critic_optimizer.step()
        self.finish_fn(indices, encoder_loss.detach(), critic_loss.detach(), td, targets, prediction, clip_fraction, encoder_norm, critic_norm)

    def _block_step(self):
        for _ in range(self.args.critic_graph_block_size):
            self._step()

    def capture(self):
        if self.args.critic_feature_cache and self.cache_generation == 0:
            self.refresh_feature_cache(refresh_policy=True)
        random_state = torch.cuda.get_rng_state(self.metrics.device)
        functions = [self._step]
        if self.args.critic_graph_block_size > 1:
            functions.append(self._block_step)
        graphs = capture_steps(
            functions,
            optimizers=[self.encoder_optimizer, self.critic_optimizer],
            state_tensors=[
                self.buffer.raw_priority,
                self.buffer.recency_weight,
                self.buffer.eff_priority,
                self.running_min,
                self.running_max,
                self.metrics,
                self.metrics_accumulator,
            ],
        )
        self.graph = graphs[0]
        self.block_graph = graphs[1] if len(graphs) > 1 else None
        torch.cuda.set_rng_state(random_state, self.metrics.device)

    @torch.no_grad()
    def hard_update(self, *, refresh_policy: bool = False):
        self.agent.critic_target.load_state_dict(self.agent.critic.state_dict())
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.agent.fixed_encoder.load_state_dict(self.agent.encoder.state_dict())
        self.min_target.copy_(self.running_min)
        self.max_target.copy_(self.running_max)
        self.target_version += 1
        self.refresh_feature_cache(refresh_policy=refresh_policy)

    def train_segment(self, num_steps: int, *, refresh_policy: bool = True):
        """Run `num_steps` critic+SALE updates with START-of-segment hard_update so ActorQView never sees 0-step fixed_encoder!"""
        # If a target refresh is already due before we start, fire it now (refreshing both encoders & policy cache once)
        if self.updates > 0 and self.sampled_examples >= self.next_target_update:
            self.hard_update(refresh_policy=refresh_policy)
            self.next_target_update += self.args.target_update_samples
        else:
            self.refresh_feature_cache(refresh_policy=refresh_policy)
        if self.graph is None:
            self.capture()
        self.metrics_accumulator.zero_()
        remaining = num_steps
        self.last_graph_launches = 0
        block = self.args.critic_graph_block_size
        while remaining > 0:
            if self.updates > 0 and self.sampled_examples >= self.next_target_update:
                self.hard_update(refresh_policy=False)
                self.next_target_update += self.args.target_update_samples
            until_target = (self.next_target_update - self.sampled_examples) // self.args.critic_batch_size
            if until_target < 1:
                raise ValueError("target cadence counters must point to a future full critic update")
            count = block if self.block_graph is not None and min(remaining, until_target) >= block else 1
            (self.block_graph if count > 1 else self.graph).replay()
            remaining -= count
            self.last_graph_launches += 1
            self.updates += count
            self.sampled_examples += count * self.args.critic_batch_size
        return self.metrics_accumulator / float(num_steps)


class HistoryActorTrainer:
    """v46 AD Beta Fisher natural expected-Q step with guarded zs_distill and multi-round support."""

    def __init__(self, agent: Agent, args: Args, device):
        self.agent, self.args, self.device = agent, args, device
        self.parameters = tuple(agent.actor.parameters())
        self.critic_view = ActorQView(agent)
        dtype = self.parameters[0].dtype
        self.observations = torch.empty(args.batch_size, agent.state_dim, device=device, dtype=dtype)
        self.critic_observations = torch.empty_like(self.observations)
        self.native_actions = torch.empty(args.batch_size, agent.action_dim, device=device, dtype=dtype)
        self.old_logprobs = torch.empty(args.batch_size, device=device, dtype=dtype)
        self.indices = torch.arange(args.minibatch_size, device=device)
        size = sum(p.numel() for p in self.parameters)
        self.gradient_sum = torch.zeros(size, device=device, dtype=torch.float64)
        self.metrics_history = torch.zeros(1, 4, device=device, dtype=torch.float64)
        self.gradient_norms = torch.zeros(1, device=device, dtype=torch.float64)
        self.base_weights = tuple(p.detach().clone() for p in self.parameters)
        self.rollback_weights = tuple(p.detach().clone() for p in self.parameters)
        self.behavior_weights = tuple(p.detach().clone() for p in self.parameters)
        self.snapshot_parameters = tuple(agent.actor_encoder.parameters())
        self.rollback_snapshot = tuple(p.detach().clone() for p in self.snapshot_parameters)
        self.snapshot_version, self.zs_report, self.distill_cg_residual = 0, {}, None
        self.actor_zs = torch.empty(args.batch_size, args.zs_dim, device=device, dtype=dtype)
        self.aa = torch.empty(args.batch_size, agent.action_dim, device=device, dtype=torch.float64)
        self.bb, self.cross = torch.empty_like(self.aa), torch.empty_like(self.aa)
        self.basis_alpha, self.basis_beta = torch.empty_like(self.aa), torch.empty_like(self.aa)
        self.cg_x = torch.zeros(size, device=device, dtype=torch.float64)
        self.cg_residual, self.cg_direction = torch.zeros_like(self.cg_x), torch.zeros_like(self.cg_x)
        self.cg_squared = torch.zeros((), device=device, dtype=torch.float64)
        self.cg_initial_squared = torch.zeros_like(self.cg_squared)
        self.cg_active = torch.zeros((), device=device, dtype=torch.bool)
        self.cg_failed = torch.zeros_like(self.cg_active)
        self.cg_count = torch.zeros((), device=device, dtype=torch.long)
        self.probe_vector, self.probe_result = torch.zeros_like(self.cg_x), torch.zeros_like(self.cg_x)
        self.graphs = None
        self.last_report, self.burst_number = {}, 0
        self.validation_generator = torch.Generator(device=device)
        self.policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        self.validation_q = graph_compile(self.critic_view.__call__) if args.compile else self.critic_view

        def objective(policy_obs, critic_obs, native, old_logprobs, zs):
            return pathwise_actor_loss(agent, policy_obs, native, old_logprobs, args, self.critic_view, critic_obs, zs)

        self.objective = graph_compile(objective) if args.compile else objective

        def concentrations(weights):
            return actor_concentrations(agent.actor, weights, self.observations, self.actor_zs)

        self.concentrations = concentrations

        def product(vector):
            return beta_fisher_product(concentrations, self.base_weights, self.aa, self.bb, self.cross, vector)

        self.fisher_product = graph_compile(product) if args.compile else product

        def kl_descent(old_alpha, old_beta):
            return beta_kl_descent(concentrations, self.base_weights, self.basis_alpha, self.basis_beta, old_alpha, old_beta)

        self.kl_descent = graph_compile(kl_descent) if args.compile else kl_descent

    @torch.no_grad()
    def load_rollout(self, observations, native_actions, old_logprobs, critic_observations=None):
        self.observations.copy_(observations)
        self.critic_observations.copy_(observations if critic_observations is None else critic_observations)
        self.native_actions.copy_(native_actions)
        self.old_logprobs.copy_(old_logprobs)
        self.gradient_sum.zero_()
        self.metrics_history.zero_()
        self.gradient_norms.zero_()
        self._load_basis()

    @torch.no_grad()
    def _load_basis(self):
        self.actor_zs.copy_(self.agent.actor_encoder.zs(self.observations))
        self._load_fisher_basis()

    @torch.no_grad()
    def _load_fisher_basis(self):
        for saved, parameter in zip(self.base_weights, self.parameters):
            saved.copy_(parameter)
        alpha, beta = self.concentrations(self.base_weights).double().chunk(2, -1)
        self.basis_alpha.copy_(alpha)
        self.basis_beta.copy_(beta)
        common = -torch.polygamma(1, alpha + beta)
        self.cross.copy_(common)
        self.aa.copy_(torch.polygamma(1, alpha) + common)
        self.bb.copy_(torch.polygamma(1, beta) + common)

    def _gradient_step(self):
        policy_obs = self.observations.index_select(0, self.indices)
        critic_obs = self.critic_observations.index_select(0, self.indices)
        native = self.native_actions.index_select(0, self.indices)
        logprob = self.old_logprobs.index_select(0, self.indices)
        zs = self.actor_zs.index_select(0, self.indices)
        loss, metrics = self.objective(policy_obs, critic_obs, native, logprob, zs)
        gradient = flat_actor(torch.autograd.grad(loss, self.parameters))
        chunks = self.args.actor_gradient_passes * (self.args.batch_size // self.args.minibatch_size)
        with torch.no_grad():
            self.gradient_sum.add_(gradient.double(), alpha=-1 / chunks)
            self.metrics_history.add_(metrics.double().unsqueeze(0) / chunks)

    def _cg_step(self):
        product = self.fisher_product(self.cg_direction) + self.args.actor_fisher_damping * self.cg_direction
        curvature = self.cg_direction @ product
        valid = torch.isfinite(curvature) & (curvature > 0)
        running = self.cg_active & valid
        denominator = torch.where(running, curvature, torch.ones_like(curvature))
        step = torch.where(running, self.cg_squared / denominator, torch.zeros_like(curvature))
        self.cg_x.add_(torch.where(running, step * self.cg_direction, torch.zeros_like(self.cg_direction)))
        self.cg_residual.sub_(torch.where(running, step * product, torch.zeros_like(product)))
        next_squared = self.cg_residual @ self.cg_residual
        continuing = running & (next_squared > self.args.actor_cg_tolerance**2 * self.cg_initial_squared)
        ratio = next_squared / self.cg_squared.clamp_min(1e-300)
        self.cg_direction.copy_(
            torch.where(continuing, self.cg_residual + ratio * self.cg_direction, torch.zeros_like(self.cg_direction))
        )
        self.cg_squared.copy_(next_squared)
        self.cg_failed.logical_or_(self.cg_active & ~valid)
        self.cg_count.add_(self.cg_active.long())
        self.cg_active.copy_(continuing)

    @torch.no_grad()
    def _probe_step(self):
        self.probe_result.copy_(self.fisher_product(self.probe_vector))

    def capture(self):
        self.graphs = capture_steps(
            [self._gradient_step, self._cg_step, self._probe_step],
            optimizers=[],
            state_tensors=[
                self.gradient_sum,
                self.metrics_history,
                self.gradient_norms,
                self.cg_x,
                self.cg_residual,
                self.cg_direction,
                self.cg_squared,
                self.cg_initial_squared,
                self.cg_active,
                self.cg_failed,
                self.cg_count,
                self.probe_vector,
                self.probe_result,
            ],
        )

    @torch.no_grad()
    def solve(self, gradient, iterations=None):
        self.cg_x.zero_()
        self.cg_residual.copy_(gradient)
        self.cg_direction.copy_(gradient)
        self.cg_initial_squared.copy_(gradient @ gradient)
        self.cg_squared.copy_(self.cg_initial_squared)
        self.cg_active.copy_(self.cg_initial_squared > 0)
        self.cg_failed.zero_()
        self.cg_count.zero_()
        for _ in range(self.args.actor_cg_iterations if iterations is None else iterations):
            self.graphs[1].replay()
        self.probe_vector.copy_(self.cg_x)
        self.graphs[2].replay()
        true_residual = gradient - (self.probe_result + self.args.actor_fisher_damping * self.cg_x)
        relative = true_residual.norm() / gradient.norm().clamp_min(1e-300)
        return self.cg_x, self.probe_result, relative

    @torch.no_grad()
    def _set_candidate(self, direction, scale):
        parts = split_actor(direction, self.parameters)
        for parameter, base, tangent in zip(self.parameters, self.rollback_weights, parts):
            parameter.copy_(base + scale * tangent.to(parameter.dtype))

    @torch.no_grad()
    def _restore_actor(self):
        for parameter, saved in zip(self.parameters, self.rollback_weights):
            parameter.copy_(saved)

    @torch.no_grad()
    def _restore_snapshot(self):
        for parameter, saved in zip(self.snapshot_parameters, self.rollback_snapshot):
            parameter.copy_(saved)
        self._load_basis()

    @torch.no_grad()
    def _restore_behavior(self):
        for parameter, saved in zip(self.parameters, self.behavior_weights):
            parameter.copy_(saved)
        self._restore_snapshot()

    def _policy(self):
        return self.policy_statistics(self.observations, self.actor_zs)

    @torch.no_grad()
    def _candidate_kl(self, direction, scale, old_alpha, old_beta):
        self._set_candidate(direction, scale)
        alpha, beta = self._policy()
        return float(exact_beta_kl(old_alpha, old_beta, alpha, beta))

    @torch.no_grad()
    def _distill_switch(self, old_alpha, old_beta, limit):
        for saved, parameter in zip(self.rollback_snapshot, self.snapshot_parameters):
            saved.copy_(parameter)
        for parameter, value in zip(self.snapshot_parameters, self.agent.fixed_encoder.parameters()):
            parameter.copy_(value)
        self._load_basis()
        before = current = float(exact_beta_kl(old_alpha, old_beta, *self._policy()))
        steps, self.distill_cg_residual = 0, None
        # Guard: skip 60 wasted Fisher HVPs once encoder has permanently diverged past zs_distill_max_kl
        if not math.isfinite(before) or before > self.args.zs_distill_max_kl:
            self._restore_behavior()
            return before, before, 0, False
        for _ in range(self.args.zs_distill_steps):
            if current <= 0:
                break
            for saved, parameter in zip(self.rollback_weights, self.parameters):
                saved.copy_(parameter)
            self._load_fisher_basis()
            direction, _, relative = self.solve(self.kl_descent(old_alpha, old_beta), self.args.zs_distill_cg_iterations)
            self.distill_cg_residual = relative
            scale, improved = 1.0, False
            for _ in range(self.args.actor_kl_backtracks):
                measured = self._candidate_kl(direction, scale, old_alpha, old_beta)
                if math.isfinite(measured) and measured < current:
                    current, improved = measured, True
                    break
                scale *= 0.5
            if not improved:
                self._restore_actor()
                break
            steps += 1
        adopted = math.isfinite(current) and current <= limit
        if adopted:
            self._load_fisher_basis()
        else:
            self._restore_behavior()
        return before, current, steps, adopted

    @torch.no_grad()
    def expected_q_gain(self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, seed):
        count, n = self.args.actor_validation_samples, self.args.batch_size
        states = self.critic_observations[None].expand(count, -1, -1).reshape(count * n, -1)
        values = []
        for alpha, beta in ((reference_alpha, reference_beta), (candidate_alpha, candidate_beta)):
            self.validation_generator.manual_seed(seed)
            concentration = torch.stack((alpha, beta), -1)[None].expand(count, -1, -1, -1)
            native = torch._sample_dirichlet(concentration, generator=self.validation_generator)[..., 0]
            actions = (2 * native.clamp(1e-6, 1 - 1e-6) - 1).reshape(count * n, self.agent.action_dim)
            rows = []
            for obs, action in zip(
                states.split(self.args.actor_validation_batch_size),
                actions.split(self.args.actor_validation_batch_size),
            ):
                rows.append(self.validation_q(obs, action).mean(-1).double())
            values.append(torch.cat(rows).view(count, n))
        paired = values[1] - values[0]
        return paired.mean(), (paired.var(0, unbiased=True).sum() / count).sqrt() / n

    def train_rollout(
        self,
        observations,
        native_actions,
        old_logprobs,
        generator,
        *,
        critic_observations=None,
        old_alpha=None,
        old_beta=None,
        encoder_version=None,
        skip_distill: bool = False,
    ):
        self.load_rollout(observations, native_actions, old_logprobs, critic_observations)
        with torch.no_grad():
            if old_alpha is None or old_beta is None:
                old_alpha, old_beta = (x.clone() for x in self._policy())
            limit = self.args.actor_kl_target - self.args.actor_kl_margin
            initial_alpha, initial_beta = self._policy()
            initial_kl = float(exact_beta_kl(old_alpha, old_beta, initial_alpha, initial_beta))
            if not math.isfinite(initial_kl) or initial_kl > limit:
                raise ValueError(f"stored behavior law outside KL budget at init: {initial_kl:.6f} > {limit:.6f}")
            for saved, parameter in zip(self.behavior_weights, self.parameters):
                saved.copy_(parameter)
        if self.graphs is None:
            self.capture()
        with torch.no_grad():
            mode = "frozen_init" if skip_distill else self.args.zs_snapshot
            distill_before = distill_after = distill_steps = fallback = math.nan
            self.distill_cg_residual = None
            if mode == "distill":
                distill_before, distill_after, distill_steps, switched = self._distill_switch(old_alpha, old_beta, limit)
                switch_kl, fallback = distill_before, float(not switched)
                start_kl = distill_after if switched else 0.0
            else:
                switch_kl, switched, start_kl = math.nan, False, 0.0
            budget = limit - start_kl
            for saved, parameter in zip(self.rollback_weights, self.parameters):
                saved.copy_(parameter)

        for _ in range(self.args.actor_gradient_passes):
            for indices in device_minibatches(self.args.batch_size, self.args.minibatch_size, self.device, generator):
                self.indices.copy_(indices)
                self.graphs[0].replay()
        with torch.no_grad():
            raw_norm = self.gradient_sum.norm()
            self.gradient_norms[0].copy_(raw_norm)
            multiplier = (self.args.max_grad_norm / (raw_norm + 1e-6)).clamp(max=1)
            gradient = self.gradient_sum * multiplier
        direction, fisher_direction, residual = self.solve(gradient)
        with torch.no_grad():
            quadratic = float(direction @ fisher_direction)
            linear = float(gradient @ direction)
            residual_value = float(residual)
            accepted, scale, gain, sem = False, 0.0, 0.0, 0.0
            valid_direction = math.isfinite(quadratic) and quadratic > 0 and math.isfinite(linear) and linear > 0 and budget > 0
            seed = self.args.seed + 1700003 + 1009 * self.burst_number
            self.burst_number += 1
            if valid_direction:
                proposed = math.sqrt(2 * budget / quadratic)
                feasible, upper = None, None
                for _ in range(self.args.actor_kl_backtracks):
                    measured = self._candidate_kl(direction, proposed, old_alpha, old_beta)
                    if math.isfinite(measured) and measured <= limit:
                        feasible = proposed
                        break
                    upper = proposed
                    excess = measured - start_kl
                    proposed *= min(0.9, math.sqrt(budget / excess)) if math.isfinite(measured) and excess > 0 else 0.5
                if feasible is not None and upper is None:
                    for _ in range(4):
                        proposed = feasible * 2
                        measured = self._candidate_kl(direction, proposed, old_alpha, old_beta)
                        if not math.isfinite(measured) or measured > limit:
                            upper = proposed
                            break
                        feasible = proposed
                if feasible is not None and upper is not None:
                    for _ in range(self.args.actor_kl_refinements):
                        midpoint = (feasible + upper) / 2
                        measured = self._candidate_kl(direction, midpoint, old_alpha, old_beta)
                        if math.isfinite(measured) and measured <= limit:
                            feasible = midpoint
                        else:
                            upper = midpoint
                if feasible is not None:
                    scale = feasible
                    for _ in range(self.args.actor_gain_trials):
                        measured = self._candidate_kl(direction, scale, old_alpha, old_beta)
                        alpha, beta = self._policy()
                        if math.isfinite(measured) and measured <= limit:
                            gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                            gain, sem = float(gain_tensor), float(sem_tensor)
                        else:
                            gain, sem = math.nan, math.nan
                        good = math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier * sem
                        if good and math.isfinite(measured) and measured <= limit:
                            final_alpha, final_beta = self._policy()
                            final_kl = float(exact_beta_kl(old_alpha, old_beta, final_alpha, final_beta))
                            if math.isfinite(final_kl) and final_kl <= limit:
                                accepted = True
                                break
                        scale *= 0.5
            if not accepted:
                self._restore_actor()
                scale, gain, sem = 0.0, 0.0, 0.0
                if switched:
                    alpha, beta = self._policy()
                    gain_tensor, sem_tensor = self.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                    gain, sem = float(gain_tensor), float(sem_tensor)
                    if not (math.isfinite(gain) and math.isfinite(sem) and gain >= -self.args.actor_gain_se_multiplier * sem):
                        self._restore_behavior()
                        switched, gain, sem = False, 0.0, 0.0
            if switched and encoder_version is not None:
                self.snapshot_version = encoder_version
            alpha, beta = self.policy_statistics(self.observations)
            joint = float(exact_beta_kl(old_alpha, old_beta, alpha, beta))
            if not skip_distill:
                self.zs_report = {
                    "zs_switch_kl": switch_kl,
                    "zs_switch_accepted": int(switched),
                    "zs_snapshot_lag": (encoder_version - self.snapshot_version) if encoder_version is not None else 0,
                    "zs_distill_kl_before": distill_before,
                    "zs_distill_kl_after": distill_after,
                    "zs_distill_steps": distill_steps,
                    "zs_distill_fallback": fallback,
                }
            self.last_report = {
                "accepted": int(accepted),
                "joint_kl": joint,
                "budget_utilization": joint / self.args.actor_kl_target,
                "accepted_scale": scale,
                "estimated_q_gain": gain,
                "paired_action_mc_se": sem,
                "cg_iterations": int(self.cg_count),
                "cg_true_relative_residual": residual_value,
                "raw_gradient_norm": float(raw_norm),
            }
        return int(accepted)


def validate_args(args: Args) -> Args:
    if not (0 < args.actor_kl_target <= 0.10 and 0 <= args.actor_kl_margin < args.actor_kl_target):
        raise ValueError("actor_kl_target must lie in (0, 0.10] with smaller margin")
    if not args.cuda:
        raise ValueError("q_sale_hist_v1 requires CUDA")
    if args.actor_mode != "pathwise_fisher" or args.ent_coef != 0.0:
        raise ValueError("q_sale_hist_v1 uses pathwise_fisher with ent_coef == 0.0")
    if args.zs_snapshot not in {"distill", "frozen_init"}:
        raise ValueError(f"zs_snapshot must be 'distill' or 'frozen_init', got {args.zs_snapshot}")
    if args.history_span < 1 or not (0.0 < args.history_decay <= 1.0):
        raise ValueError("history_span >= 1 and 0 < history_decay <= 1 required")
    positive = (
        args.num_envs,
        args.num_steps,
        args.num_rounds,
        args.critic_updates_per_rollout,
        args.critic_batch_size,
        args.critic_graph_block_size,
        args.target_update_samples,
        args.actor_gradient_batch_size,
        args.actor_gradient_passes,
        args.actor_cg_iterations,
        args.zs_distill_max_kl,
    )
    if min(positive) <= 0:
        raise ValueError("all batch, update, CG, block, and KL-guard sizes must be positive")
    if args.critic_updates_per_rollout % args.num_rounds != 0:
        raise ValueError("critic_updates_per_rollout must be divisible by num_rounds")
    args.batch_size = args.num_envs * args.num_steps
    if args.batch_size % args.actor_gradient_batch_size != 0:
        raise ValueError("actor_gradient_batch_size must divide batch_size evenly")
    args.minibatch_size = args.actor_gradient_batch_size
    if args.target_update_samples % args.critic_batch_size != 0:
        raise ValueError("target_update_samples must be divisible by critic_batch_size")
    return args


def main():
    args = validate_args(tyro.cli(Args))
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="highest", allow_tf32=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover warmup and at least one full rollout")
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
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = HistoryCriticTrainer(agent, buffer, args, device)
        actor_trainer = HistoryActorTrainer(agent, args, device)
        expected_value = graph_compile(agent.get_value) if args.compile else agent.get_value
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        host_actor = ZsHostActor(agent.actor, agent.actor_encoder, args.num_envs)
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        sample_actions = make_beta_sampler(args.num_envs, d, low, high, parameterization=args.beta_head)
        sampling_generator = np.random.default_rng(args.seed)

        def act(observations):
            logits = host_actor(observations)
            behavior_alpha, behavior_beta = beta_concentrations_host(logits, args.beta_head)
            native, actions = sample_actions(logits, sampling_generator)
            if not np.isfinite(actions).all():
                raise FloatingPointError("actor produced nonfinite actions")
            return native, actions.reshape((args.num_envs,) + agent.action_shape), behavior_alpha, behavior_beta

        transfer = RolloutTransfer(
            args.num_steps,
            args.num_envs,
            obs_shape,
            device,
            store_transition_observations=True,
            non_blocking=args.non_blocking_transfers,
            fields={
                "observations": obs_shape,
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
        shuffle_generator = torch.Generator(device=device).manual_seed(args.seed + 1)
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
        steps_per_round = args.critic_updates_per_rollout // args.num_rounds

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            host_actor.refresh()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    observations = next_obs_np
                    raw_observations = obs_norm.raw.copy()
                    native, actions, behavior_alpha, behavior_beta = act(observations)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(actions)
                with timer.span("normalize_transfer", use_cuda=False):
                    raw_transition = raw_transition_observations(raw_next, terminated, truncated, infos)
                    rewards = rew_norm.normalize(raw_rewards, terminated)
                    next_obs_np, transition = obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    transfer.push(
                        step,
                        rewards,
                        terminated,
                        truncated,
                        transition_observations=transition,
                        observations=observations,
                        native_actions=native,
                        behavior_alpha=behavior_alpha,
                        behavior_beta=behavior_beta,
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

            with timer.span("targets"), torch.no_grad():
                batch = transfer.upload()
                b_obs = batch.fields["observations"].flatten(0, 1).clone()
                b_native = batch.fields["native_actions"].flatten(0, 1).clone()
                b_alpha = batch.fields["behavior_alpha"].flatten(0, 1).clone()
                b_beta = batch.fields["behavior_beta"].flatten(0, 1).clone()
                b_logprobs = (Beta(b_alpha, b_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale).sum(-1)
                trainer.set_normalizers(obs_norm, rew_norm)
                b_critic_obs, b_critic_next_obs = canonical_observation_pairs(
                    batch.fields["raw_observations"].flatten(0, 1),
                    batch.fields["raw_next"].flatten(0, 1),
                    batch.fields["env_ids"].flatten(0, 1),
                    trainer.obs_means,
                    trainer.obs_scales,
                )
                b_values = expected_value(b_obs, b_critic_obs).clone()
                next_values = expected_value(batch.transition_observations.flatten(0, 1), b_critic_next_obs).clone()
                reward_scale_snapshot = torch.as_tensor(np.sqrt(rew_norm.variances + rew_norm.epsilon), device=device, dtype=torch.float32)
                b_gae_values, b_gae_next_values, b_gae_rewards, _, _ = normalized_gae_inputs(
                    b_values, next_values, batch.fields["raw_rewards"], batch.fields["env_ids"], reward_scale_snapshot
                )
                _, returns = gae_fn(
                    b_gae_rewards.view(args.num_steps, args.num_envs),
                    b_gae_values.view(args.num_steps, args.num_envs),
                    batch.terminations,
                    batch.truncations,
                    b_gae_next_values.view(args.num_steps, args.num_envs),
                    args.gamma,
                    args.gae_lambda,
                )
                b_returns = returns.flatten().clone()
                buffer.add(batch.fields, batch.terminations, batch.truncations)
            if stopping["signal"] is not None:
                break

            actor_ready = trainer.updates > 0
            total_actor_updates = 0
            total_round_kl = 0.0
            round_kls = [0.0, 0.0]
            round_gains = [0.0, 0.0]
            critic_metrics_acc = torch.zeros(len(trainer.metric_names), device=device)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True)
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                with timer.span("update"):
                    if actor_ready:
                        if rnd == 0:
                            acc = actor_trainer.train_rollout(
                                b_obs,
                                b_native,
                                b_logprobs,
                                shuffle_generator,
                                critic_observations=b_critic_obs,
                                old_alpha=b_alpha,
                                old_beta=b_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=False,
                            )
                        else:
                            # Round 2+: exact canonical coordinates & fresh (old_alpha, old_beta) under pi^{(rnd)}
                            with torch.no_grad():
                                r_alpha, r_beta = (x.clone() for x in policy_statistics(b_critic_obs))
                                r_logprobs = (
                                    Beta(r_alpha, r_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale
                                ).sum(-1)
                            acc = actor_trainer.train_rollout(
                                b_critic_obs,
                                b_native,
                                r_logprobs,
                                shuffle_generator,
                                critic_observations=b_critic_obs,
                                old_alpha=r_alpha,
                                old_beta=r_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=True,
                            )
                        total_actor_updates += acc
                        r_kl = actor_trainer.last_report.get("joint_kl", 0.0)
                        r_gain = actor_trainer.last_report.get("estimated_q_gain", 0.0)
                        total_round_kl += r_kl
                        if rnd < 2:
                            round_kls[rnd] = r_kl
                            round_gains[rnd] = r_gain

            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl_dims = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta)
                post_kl = post_kl_dims.sum()
                total_conc = alpha + beta
                physical_std = 2 * (alpha * beta / (total_conc.square() * (total_conc + 1))).sqrt()
                selection = b_obs[:: max(1, args.batch_size // 1024)]
                latent = agent.encoder.zs(selection)
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent - latent.mean(0)
                gram = centered.T @ centered / max(1, latent.shape[0] - 1)
                latent_rank = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
                eff_p = buffer.eff_priority[: buffer.size]
                priority_ess = eff_p.sum().square() / eff_p.square().sum().clamp_min(1e-12)
                logged = gather_metrics({
                    **{f"critic/{name}": value for name, value in zip(trainer.metric_names, critic_metrics_acc)},
                    "losses/entropy": (Beta(alpha, beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1).mean(),
                    "losses/post_update_kl": post_kl,
                    "losses/explained_variance": explained_variance(b_gae_values, b_returns),
                    "policy/std_mean": physical_std.mean(),
                    "policy/concentration_mean": total_conc.mean(),
                    "sale/latent_participation_rank": latent_rank,
                    "sale/fixed_encoder_lag": (latent - fixed_latent).square().mean(),
                    "sale/actor_encoder_lag": (fixed_latent - actor_latent).square().mean(),
                    "history/k0_mass_fraction": buffer.k0_mass_fraction(),
                    "history/priority_ess": priority_ess,
                    "history/buffer_size": torch.tensor(float(buffer.size), device=device),
                })
            for name, value in logged.items():
                if name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("training/actor_updates", total_actor_updates, global_step)
            writer.add_scalar("training/total_round_kl", total_round_kl, global_step)
            writer.add_scalar("actor_trust/r1_kl", round_kls[0], global_step)
            writer.add_scalar("actor_trust/r2_kl", round_kls[1], global_step)
            writer.add_scalar("actor_trust/r1_gain", round_gains[0], global_step)
            writer.add_scalar("actor_trust/r2_gain", round_gains[1], global_step)
            writer.add_scalar("training/critic_updates", trainer.updates, global_step)
            for name, value in actor_trainer.zs_report.items():
                if math.isfinite(value):
                    writer.add_scalar(f"actor/{name}", value, global_step)
            for name, value in actor_trainer.last_report.items():
                if isinstance(value, (float, int)) and math.isfinite(value):
                    writer.add_scalar(f"actor_trust/{name}", value, global_step)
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
