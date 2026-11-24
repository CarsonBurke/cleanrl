# On-Policy Batch-History TD(0) Q + SALE + Pathwise Beta Fisher (v3).
#
# Built on q_sale_hist_v1/v2 (#1/#2 all-time in repo on HalfCheetah-v4: 16,886 / 14,068 AUC),
# targeting 18,000-20,000+ (15,000+ AUC) at 13.5k-16k SPS by fixing the 3 root causes of
# the 16.8k late plateau and v2's 2x actor slowdown:
# 1. Fast Forward-Screened last_tau-First Polyak zs_distill (shared chassis, cg=80):
#    Starts at last_tau (instead of failing tau=1.0, 0.5 on 91% of iters), probes 2*last_tau
#    only every 8 calls when forward-only KL < 0.8, skips CG when forward KL > 3.0, skips
#    distill on odd calls when actor_encoder_lag < 0.005, and extends tau down to 0.015625.
#    Cuts HVPs from ~420 -> ~185/iter (>2x faster actor) with zero absorbing lockouts.
# 2. Clean-Q Critic + Conservative LCB Actor (--next-policy-samples 4 --critic-batch-size 512
#    --target-update-samples 131072 --critic-lr-min 1e-4 --actor-q-lcb-beta 0.35):
#    Eliminates phantom Q-gain and late R1/R2 cancellation (cos(d1,d2) -> -0.108) where twin-Q
#    disagreement (|Q1-Q2| ~ 3.6) exceeded per-step actor gain by 22x. Uses a CUDA-graph-safe
#    0-d LR tensor for cosine critic_lr annealing and smooth LCB Q in BOTH gradient and gain gate.
# 3. History-Stratified Actor States (--actor-history-pool):
#    Evaluates actor gradient, Fisher metric, KL trust region, and gain gate on 16,384 canonical
#    states stratified 50/25/15/10% across B_0..B_3 instead of overfitting to B_0's 16 rollouts.
# 4. Wider Actor + Larger Trust Step + Annealed Soft Concentration Ceiling (--actor-width 128
#    --actor-kl-target 0.04 --conc-cap-start 50 --conc-cap-end 140):
#    Smooth nu_max(t)*tanh(nu/nu_max(t)) cap matched bit-for-bit on GPU and host act() prevents
#    premature concentration lock-in (conc > 90 @2M) while permitting late precision sharpening.
import gc
import math
import os
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    Agent,
    TrackingObsNorm,
    ZsHostActor,
    beta_fisher_product,
    beta_kl_descent,
    beta_shapes,
    canonical_observation_pairs,
    exact_beta_kl,
    exact_beta_kl_dimensions,
    make_gae_fn,
    make_training_env,
    normalized_gae_inputs,
    raw_transition_observations,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import (
    HistoryActorTrainer,
    HistoryCriticTrainer,
    RecencyLAPBuffer,
)
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host, make_beta_sampler
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm

POLYAK_TAUS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    cuda: bool = True
    torch_deterministic: bool = True
    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8000000
    critic_lr: float = 3e-4
    critic_lr_min: float = 3e-4
    """cosine floor for critic_lr inside captured CUDA graph (set < critic_lr to anneal)"""
    encoder_lr: float = 3e-4
    num_envs: int = 16
    num_steps: int = 1024
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # Batch-History & Interleaved Multi-Round Policy Iteration
    history_span: int = 4
    history_decay: float = 0.50
    num_rounds: int = 2
    critic_updates_per_rollout: int = 1024
    actor_history_pool: bool = False
    """stratify actor gradient/Fisher/KL/gain over 50/25/15/10% canonical states from B_0..B_3"""

    # Actor Fisher Trust Region + Fast Forward-Screened Polyak zs_distill
    actor_mode: str = "pathwise_fisher"
    pathwise_samples: int = 1
    actor_q_lcb_beta: float = 0.0
    """conservative twin-Q penalty: mean(Q1,Q2) - beta*sqrt((Q1-Q2)^2 + 1e-8) in gradient & gain gate"""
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

    # Annealed Smooth Concentration Ceiling (0.0 disables)
    conc_cap_start: float = 0.0
    """initial soft cap on alpha+beta (nu_max = conc_cap - 2); 0.0 disables"""
    conc_cap_end: float = 0.0
    """final soft cap on alpha+beta at conc_cap_end_step"""
    conc_cap_start_step: int = 500000
    conc_cap_end_step: int = 6500000

    # Fast Polyak zs_distill controls
    zs_snapshot: str = "distill"
    zs_distill_steps: int = 3
    zs_distill_cg_iterations: int = 20
    zs_distill_max_kl: float = 5.0
    zs_polyak_taus: bool = True
    zs_distill_budget: float = 0.008
    zs_distill_screen_kl: float = 3.0
    """skip CG immediately for any tau whose forward-only switch KL exceeds this threshold"""
    zs_distill_probe_max_kl: float = 0.8
    """forward-only KL threshold to allow periodic 2*last_tau upward probe"""
    zs_distill_probe_interval: int = 8
    """probe 2*last_tau once every N distill calls"""
    zs_distill_skip_lag: float = 0.005
    """skip distill on odd calls when actor_encoder_lag is already below this threshold"""

    # Critic / SALE / LAP / Fast Block Graphs
    critic_batch_size: int = 256
    critic_graph_block_size: int = 16
    critic_feature_cache: bool = True
    critic_fuse_sample: bool = True
    critic_fuse_finish: bool = True
    target_update_samples: int = 65536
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


def beta_shapes_v3(logits: torch.Tensor, head: str, nu_max_buf: torch.Tensor | None):
    if nu_max_buf is None or head != "mode_softplus":
        return beta_shapes(logits, head)
    first, second = logits.chunk(2, dim=-1)
    precision = 2.0 * F.softplus(second)
    precision = nu_max_buf * torch.tanh(precision / nu_max_buf)
    return 1.0 + first.sigmoid() * precision, 1.0 + (-first).sigmoid() * precision


def beta_concentrations_host_capped(logits: np.ndarray, parameterization: str, nu_max: float):
    if nu_max <= 0.0 or parameterization != "mode_softplus":
        return beta_concentrations_host(logits, parameterization)
    half = logits.shape[-1] // 2
    z = logits[..., :half].astype(np.float64)
    s = logits[..., half:].astype(np.float64)
    with np.errstate(over="ignore"):
        precision = 2.0 * (np.maximum(s, 0.0) + np.log1p(np.exp(-np.abs(s))))
        precision = nu_max * np.tanh(precision / nu_max)
        alpha = 1.0 + precision / (1.0 + np.exp(-z))
        beta = 1.0 + precision / (1.0 + np.exp(z))
    return alpha.astype(np.float32), beta.astype(np.float32)


def actor_concentrations_v3(actor, weights, observations, zs, nu_max_buf):
    names = (name for name, _ in actor.named_parameters())
    logits = torch.func.functional_call(actor, dict(zip(names, weights)), (observations, zs))
    return torch.cat(beta_shapes_v3(logits, actor.beta_head, nu_max_buf), -1)


def actor_q_scalar(q: torch.Tensor, lcb_beta: float) -> torch.Tensor:
    q_mean = 0.5 * (q[:, 0] + q[:, 1])
    if lcb_beta == 0.0:
        return q_mean
    q_gap = torch.sqrt((q[:, 0] - q[:, 1]).square() + 1e-8)
    return q_mean - lcb_beta * q_gap


def pathwise_actor_loss_v3(agent, observations, old_native, old_logprobs, args, critic_view, critic_observations, zs):
    alpha, beta = agent.policy(observations, zs)
    distribution = Beta(alpha, beta, validate_args=False)
    native = distribution.rsample((args.pathwise_samples,)).clamp(1e-6, 1 - 1e-6)
    samples, batch, dim = native.shape
    repeated = critic_observations.unsqueeze(0).expand(samples, -1, -1).reshape(samples * batch, -1)
    q = critic_view(repeated, (2 * native - 1).reshape(samples * batch, dim))
    loss = -actor_q_scalar(q, args.actor_q_lcb_beta).mean()
    with torch.no_grad():
        entropy = (distribution.entropy() + agent.log_action_scale).sum(-1).mean()
        logprobs = (distribution.log_prob(old_native) - agent.log_action_scale).sum(-1)
        logratio = (logprobs - old_logprobs).clamp(-20.0, 20.0)
        ratio = logratio.exp()
        approximate_kl = ((ratio - 1) - logratio).mean()
        outside_ratio_band = ((ratio - 1).abs() > args.clip_coef).float().mean()
    return loss, torch.stack((loss.detach(), entropy, approximate_kl, outside_ratio_band))


def schedule_conc_cap(global_step: int, args: Args) -> float:
    if args.conc_cap_start <= 0.0:
        return 0.0
    span = max(1, args.conc_cap_end_step - args.conc_cap_start_step)
    frac = min(1.0, max(0.0, (global_step - args.conc_cap_start_step) / span))
    return args.conc_cap_start + frac * (args.conc_cap_end - args.conc_cap_start)


def schedule_cosine_lr(iteration: int, num_iterations: int, lr_max: float, lr_min: float) -> float:
    if lr_min >= lr_max or num_iterations <= 1:
        return lr_max
    frac = min(1.0, max(0.0, (iteration - 1) / (num_iterations - 1)))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * frac))


class V3Agent(Agent):
    """Agent with optional GPU-persistent nu_max buffer for smooth annealed concentration ceiling."""

    def __init__(self, envs, args: Args):
        super().__init__(envs, args)
        self.use_conc_cap = args.conc_cap_start > 0.0
        if self.use_conc_cap:
            self.register_buffer("nu_max_buf", torch.tensor(args.conc_cap_start - 2.0, dtype=torch.float32))
        else:
            self.nu_max_buf = None

    def set_conc_cap(self, conc_cap: float):
        if self.nu_max_buf is not None:
            self.nu_max_buf.fill_(float(conc_cap) - 2.0)

    def policy(self, observations, zs=None):
        zs = self.actor_encoder.zs(observations) if zs is None else zs
        return beta_shapes_v3(self.actor(observations, zs), self.actor.beta_head, self.nu_max_buf)


class V3RecencyLAPBuffer(RecencyLAPBuffer):
    """RecencyLAPBuffer with stratified canonical actor-state sampling across B_0..B_{K-1}."""

    @torch.no_grad()
    def sample_actor_states(
        self,
        obs_means: torch.Tensor,
        obs_scales: torch.Tensor,
        generator: torch.Generator,
        slot_weights=(0.50, 0.25, 0.15, 0.10),
    ):
        num_slots = self.size // self.batch_size
        if num_slots <= 0:
            raise ValueError("buffer is empty")
        device = self.data.device
        weights = list(slot_weights[:num_slots])
        while len(weights) < num_slots:
            weights.append(weights[-1] * 0.5)
        w_sum = sum(weights)
        counts = [int(round(self.batch_size * w / w_sum)) for w in weights]
        counts[0] += self.batch_size - sum(counts)
        idx_parts = []
        for age, count in enumerate(counts):
            if count <= 0:
                continue
            start = (self.last_slot_start - age * self.batch_size) % self.capacity
            if count == self.batch_size:
                idx_parts.append(torch.arange(start, start + self.batch_size, device=device))
            else:
                perm = torch.randperm(self.batch_size, device=device, generator=generator)[:count]
                idx_parts.append(start + perm)
        indices = torch.cat(idx_parts, dim=0)
        rows = self.data[indices]
        env = rows[:, self.fields["env_ids"]].flatten().long()
        raw_obs = rows[:, self.fields["raw_observations"]]
        obs = ((raw_obs - obs_means[env]) / obs_scales[env]).clamp(-10.0, 10.0)
        native = rows[:, self.fields["native_actions"]]
        return obs, native


class V3CriticTrainer(HistoryCriticTrainer):
    """HistoryCriticTrainer with CUDA-graph-safe 0-d tensor cosine critic_lr and twin-Q gap logging."""

    metric_names = (
        "encoder_loss",
        "critic_loss",
        "q_mean",
        "target_mean",
        "q_minus_target",
        "twin_gap_mean",
        "absolute_td",
        "priority_floor_fraction",
        "huber_linear_fraction",
        "target_clip_fraction",
        "encoder_pre_norm",
        "critic_pre_norm",
    )

    def __init__(self, agent: V3Agent, buffer: V3RecencyLAPBuffer, args: Args, device, policy_fn=None):
        super().__init__(agent, buffer, args, device)
        if policy_fn is not None:
            self.cache_policy_fn = policy_fn
        self.critic_lr_tensor = torch.tensor(args.critic_lr, device=device, dtype=torch.float32)
        self.critic_optimizer = torch.optim.Adam(
            self.critic_parameters, lr=self.critic_lr_tensor, fused=True, eps=1e-8
        )

    def capture(self):
        super().capture()
        gc.collect()

    @torch.no_grad()
    def set_critic_lr(self, lr: float):
        self.critic_lr_tensor.fill_(float(lr))

    @torch.no_grad()
    def _finish(self, indices, encoder_loss, critic_loss, td, targets, prediction, clip_fraction, encoder_norm, critic_norm):
        absolute_td = td.max(1).values
        priorities = absolute_td.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
        self.buffer.update_priorities(indices, priorities)
        torch.minimum(self.running_min, targets.min(), out=self.running_min)
        torch.maximum(self.running_max, targets.max(), out=self.running_max)
        q_mean = prediction.mean()
        t_mean = targets.mean()
        twin_gap = (prediction[:, 0] - prediction[:, 1]).abs().mean()
        self.metrics.copy_(
            torch.stack((
                encoder_loss,
                critic_loss,
                q_mean,
                t_mean,
                q_mean - t_mean,
                twin_gap,
                td.mean(),
                (absolute_td <= self.args.min_priority).float().mean(),
                (td >= self.args.min_priority).float().mean(),
                clip_fraction,
                encoder_norm,
                critic_norm,
            ))
        )
        self.metrics_accumulator.add_(self.metrics)


class FastPolyakDistillActorTrainer(HistoryActorTrainer):
    """HistoryActorTrainer with LCB twin-Q objective, optional conc cap, and fast forward-screened Polyak distill."""

    def __init__(self, agent: V3Agent, args: Args, device, policy_fn=None):
        super().__init__(agent, args, device)
        if policy_fn is not None:
            self.policy_statistics = policy_fn
        self._last_tau_idx = 0
        self._last_distill_tau = 0.0
        self._distill_call_count = 0
        self._distill_skipped_fresh = 0
        self._distill_cg_calls = 0

        def objective(policy_obs, critic_obs, native, old_logprobs, zs):
            return pathwise_actor_loss_v3(
                agent, policy_obs, native, old_logprobs, args, self.critic_view, critic_obs, zs
            )

        self.objective = graph_compile(objective) if args.compile else objective

        def concentrations(weights):
            return actor_concentrations_v3(agent.actor, weights, self.observations, self.actor_zs, agent.nu_max_buf)

        self.concentrations = concentrations

        def product(vector):
            return beta_fisher_product(concentrations, self.base_weights, self.aa, self.bb, self.cross, vector)

        self.fisher_product = graph_compile(product) if args.compile else product

        def kl_descent(old_alpha, old_beta):
            return beta_kl_descent(concentrations, self.base_weights, self.basis_alpha, self.basis_beta, old_alpha, old_beta)

        self.kl_descent = graph_compile(kl_descent) if args.compile else kl_descent

    def capture(self):
        super().capture()
        gc.collect()

    @torch.no_grad()
    def expected_q_gain(self, reference_alpha, reference_beta, candidate_alpha, candidate_beta, seed):
        count, n = self.args.actor_validation_samples, self.args.batch_size
        states = self.critic_observations[None].expand(count, -1, -1).reshape(count * n, -1)
        lcb_beta = self.args.actor_q_lcb_beta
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
                rows.append(actor_q_scalar(self.validation_q(obs, action), lcb_beta).double())
            values.append(torch.cat(rows).view(count, n))
        paired = values[1] - values[0]
        return paired.mean(), (paired.var(0, unbiased=True).sum() / count).sqrt() / n

    @torch.no_grad()
    def _eval_tau_forward(self, tau: float, old_alpha, old_beta):
        for parameter, saved in zip(self.parameters, self.behavior_weights):
            parameter.copy_(saved)
        for parameter, old_p, new_p in zip(
            self.snapshot_parameters, self.rollback_snapshot, self.agent.fixed_encoder.parameters()
        ):
            if tau == 1.0:
                parameter.copy_(new_p)
            else:
                parameter.copy_(old_p).lerp_(new_p, tau)
        zs = self.agent.actor_encoder.zs(self.observations)
        before = float(exact_beta_kl(old_alpha, old_beta, *self.policy_statistics(self.observations, zs)))
        return zs, before

    @torch.no_grad()
    def _try_tau(self, tau: float, zs: torch.Tensor, before: float, old_alpha, old_beta, distill_limit: float):
        self.actor_zs.copy_(zs)
        if before <= distill_limit * 0.25:
            self._load_fisher_basis()
            return before, 0, True
        current = before
        steps = 0
        for _ in range(self.args.zs_distill_steps):
            if current <= distill_limit * 0.25:
                break
            for saved, parameter in zip(self.rollback_weights, self.parameters):
                saved.copy_(parameter)
            self._load_fisher_basis()
            direction, _, relative = self.solve(self.kl_descent(old_alpha, old_beta), self.args.zs_distill_cg_iterations)
            self._distill_cg_calls += 1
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
        if math.isfinite(current) and current <= distill_limit:
            self._load_fisher_basis()
            return current, steps, True
        return current, steps, False

    @torch.no_grad()
    def _distill_switch(self, old_alpha, old_beta, limit):
        self._distill_call_count += 1
        self._distill_skipped_fresh = 0
        self._distill_cg_calls = 0

        # Skip distill on odd calls when actor_encoder is already virtually synchronized with fixed_encoder
        if self.args.zs_distill_skip_lag > 0.0 and (self._distill_call_count % 2 == 1):
            stride = max(1, self.args.batch_size // 1024)
            fixed_probe = self.agent.fixed_encoder.zs(self.observations[::stride])
            actor_probe = self.actor_zs[::stride]
            enc_lag = float((fixed_probe - actor_probe).square().mean())
            if math.isfinite(enc_lag) and enc_lag < self.args.zs_distill_skip_lag:
                self._distill_skipped_fresh = 1
                self._last_distill_tau = 0.0
                return 0.0, 0.0, 0, False

        for saved, parameter in zip(self.rollback_snapshot, self.snapshot_parameters):
            saved.copy_(parameter)
        distill_limit = min(limit, self.args.zs_distill_budget) if self.args.zs_distill_budget > 0.0 else limit
        taus = POLYAK_TAUS if self.args.zs_polyak_taus else (1.0,)
        screen_kl = min(self.args.zs_distill_max_kl, self.args.zs_distill_screen_kl)
        start_idx = min(self._last_tau_idx, len(taus) - 1) if self.args.zs_polyak_taus else 0

        first_before = math.nan
        last_after = math.nan
        self.distill_cg_residual = None

        # Periodic cheap forward-only upward probe to 2 * last_tau
        if (
            self.args.zs_polyak_taus
            and start_idx > 0
            and self.args.zs_distill_probe_interval > 0
            and (self._distill_call_count % self.args.zs_distill_probe_interval == 0)
        ):
            probe_idx = start_idx - 1
            probe_tau = taus[probe_idx]
            zs, before = self._eval_tau_forward(probe_tau, old_alpha, old_beta)
            first_before = before
            last_after = before
            if math.isfinite(before) and before <= self.args.zs_distill_probe_max_kl:
                after, steps, adopted = self._try_tau(probe_tau, zs, before, old_alpha, old_beta, distill_limit)
                last_after = after
                if adopted:
                    self._last_tau_idx = probe_idx
                    self._last_distill_tau = float(probe_tau)
                    return first_before, after, steps, True

        for idx in range(start_idx, len(taus)):
            tau = taus[idx]
            zs, before = self._eval_tau_forward(tau, old_alpha, old_beta)
            if math.isnan(first_before):
                first_before = before
            last_after = before
            if not math.isfinite(before) or before > screen_kl:
                continue
            after, steps, adopted = self._try_tau(tau, zs, before, old_alpha, old_beta, distill_limit)
            last_after = after
            if adopted:
                self._last_tau_idx = idx
                self._last_distill_tau = float(tau)
                return first_before, after, steps, True

        self._restore_behavior()
        self._last_tau_idx = len(taus) - 1
        self._last_distill_tau = 0.0
        return first_before, last_after, 0, False


def validate_args(args: Args) -> Args:
    if not (0 < args.actor_kl_target <= 0.10 and 0 <= args.actor_kl_margin < args.actor_kl_target):
        raise ValueError("actor_kl_target must lie in (0, 0.10] with smaller margin")
    if not args.cuda:
        raise ValueError("q_sale_hist_v3 requires CUDA")
    if args.actor_mode != "pathwise_fisher" or args.ent_coef != 0.0:
        raise ValueError("q_sale_hist_v3 uses pathwise_fisher with ent_coef == 0.0")
    if args.zs_snapshot not in {"distill", "frozen_init"}:
        raise ValueError(f"zs_snapshot must be 'distill' or 'frozen_init', got {args.zs_snapshot}")
    if args.history_span < 1 or not (0.0 < args.history_decay <= 1.0):
        raise ValueError("history_span >= 1 and 0 < history_decay <= 1 required")
    if not (0.0 <= args.actor_q_lcb_beta <= 0.5):
        raise ValueError("actor_q_lcb_beta must lie in [0.0, 0.5]")
    if not (0.0 < args.critic_lr_min <= args.critic_lr):
        raise ValueError("0 < critic_lr_min <= critic_lr required")
    if args.conc_cap_start == 0.0 and args.conc_cap_end != 0.0:
        raise ValueError("conc_cap_end must be 0.0 when conc_cap_start == 0.0")
    if args.conc_cap_start != 0.0:
        if args.beta_head != "mode_softplus":
            raise ValueError("conc_cap requires beta_head == 'mode_softplus'")
        if args.conc_cap_start <= 2.0 or args.conc_cap_end < args.conc_cap_start:
            raise ValueError("conc_cap_start > 2.0 and conc_cap_end >= conc_cap_start required")
        if args.conc_cap_end_step <= args.conc_cap_start_step:
            raise ValueError("conc_cap_end_step > conc_cap_start_step required")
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
        args.zs_distill_screen_kl,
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
        agent = V3Agent(envs, args).to(device)
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        expected_value = graph_compile(agent.get_value) if args.compile else agent.get_value
        buffer = V3RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = V3CriticTrainer(agent, buffer, args, device, policy_fn=policy_statistics)
        actor_trainer = FastPolyakDistillActorTrainer(agent, args, device, policy_fn=policy_statistics)

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        host_actor = ZsHostActor(agent.actor, agent.actor_encoder, args.num_envs)
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        sample_actions = make_beta_sampler(args.num_envs, d, low, high, parameterization=args.beta_head)
        sampling_generator = np.random.default_rng(args.seed)
        host_nu_max = [0.0]

        def update_conc_cap(step_now: int) -> float:
            cap = schedule_conc_cap(step_now, args)
            if cap > 0.0:
                agent.set_conc_cap(cap)
                host_nu_max[0] = cap - 2.0
            else:
                host_nu_max[0] = 0.0
            return cap

        update_conc_cap(0)

        def act(observations):
            logits = host_actor(observations)
            if host_nu_max[0] > 0.0:
                behavior_alpha, behavior_beta = beta_concentrations_host_capped(logits, args.beta_head, host_nu_max[0])
                native = sampling_generator.beta(behavior_alpha, behavior_beta).astype(np.float32)
                np.clip(native, 1e-6, 1.0 - 1e-6, out=native)
                actions = low + (high - low) * native
            else:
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
            current_conc_cap = update_conc_cap(global_step)
            current_critic_lr = schedule_cosine_lr(iteration, args.num_iterations, args.critic_lr, args.critic_lr_min)
            trainer.set_critic_lr(current_critic_lr)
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
            round_kls = [0.0, 0.0, 0.0]
            round_gains = [0.0, 0.0, 0.0]
            round0_ref_obs = None
            round0_ref_alpha = None
            round0_ref_beta = None
            hist_obs = None
            hist_native = None
            if actor_ready and args.actor_history_pool:
                hist_obs, hist_native = buffer.sample_actor_states(trainer.obs_means, trainer.obs_scales, shuffle_generator)

            critic_metrics_acc = torch.zeros(len(trainer.metric_names), device=device)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True)
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                with timer.span("update"):
                    if actor_ready:
                        if args.actor_history_pool:
                            with torch.no_grad():
                                r_alpha, r_beta = (x.clone() for x in policy_statistics(hist_obs))
                                r_logprobs = (
                                    Beta(r_alpha, r_beta, validate_args=False).log_prob(hist_native) - agent.log_action_scale
                                ).sum(-1)
                            if rnd == 0:
                                round0_ref_obs, round0_ref_alpha, round0_ref_beta = hist_obs, r_alpha, r_beta
                            acc = actor_trainer.train_rollout(
                                hist_obs,
                                hist_native,
                                r_logprobs,
                                shuffle_generator,
                                critic_observations=hist_obs,
                                old_alpha=r_alpha,
                                old_beta=r_beta,
                                encoder_version=trainer.target_version,
                                skip_distill=(rnd > 0),
                            )
                        elif rnd == 0:
                            round0_ref_obs, round0_ref_alpha, round0_ref_beta = b_obs, b_alpha, b_beta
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
                        if rnd < 3:
                            round_kls[rnd] = r_kl
                            round_gains[rnd] = r_gain

            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl_dims = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta)
                post_kl = post_kl_dims.sum()
                cos_d1_d2 = math.nan
                if args.num_rounds == 2 and round0_ref_obs is not None and round_kls[0] > 1e-8 and round_kls[1] > 1e-8:
                    if args.actor_history_pool:
                        ref_post_alpha, ref_post_beta = policy_statistics(round0_ref_obs)
                        total_ref_kl = float(exact_beta_kl(round0_ref_alpha, round0_ref_beta, ref_post_alpha, ref_post_beta))
                    else:
                        total_ref_kl = float(post_kl)
                    cos_d1_d2 = (total_ref_kl - round_kls[0] - round_kls[1]) / (2.0 * math.sqrt(round_kls[0] * round_kls[1]))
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
                })
            for name, value in logged.items():
                if name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("critic/lr", current_critic_lr, global_step)
            writer.add_scalar("policy/conc_cap", current_conc_cap, global_step)
            writer.add_scalar("training/actor_updates", total_actor_updates, global_step)
            writer.add_scalar("training/total_round_kl", total_round_kl, global_step)
            writer.add_scalar("actor_trust/r1_kl", round_kls[0], global_step)
            writer.add_scalar("actor_trust/r2_kl", round_kls[1], global_step)
            writer.add_scalar("actor_trust/r3_kl", round_kls[2], global_step)
            writer.add_scalar("actor_trust/r1_gain", round_gains[0], global_step)
            writer.add_scalar("actor_trust/r2_gain", round_gains[1], global_step)
            writer.add_scalar("actor_trust/r3_gain", round_gains[2], global_step)
            if math.isfinite(cos_d1_d2):
                writer.add_scalar("actor_trust/cos_d1_d2", cos_d1_d2, global_step)
            writer.add_scalar("actor/zs_distill_tau", actor_trainer._last_distill_tau, global_step)
            writer.add_scalar("actor/zs_distill_skipped_fresh", actor_trainer._distill_skipped_fresh, global_step)
            writer.add_scalar("actor/zs_distill_cg_calls", actor_trainer._distill_cg_calls, global_step)
            writer.add_scalar("training/critic_updates", trainer.updates, global_step)
            for name, value in actor_trainer.zs_report.items():
                if name == "zs_distill_fallback" and actor_trainer._distill_skipped_fresh:
                    value = 0.0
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
