# Multi-Batch SALE Beta RL v2 (MB-SALE-Beta v2).
#
# Built directly on MB-SALE-Beta v1 (which shattered every early record on HalfCheetah-v4:
# 12,189 @500k / 14,133 @1M / 15,318 @2M, 2x+ faster than q_sale_hist_v1), fixing all 3 root
# causes of v1's 15.5k plateau and 3k SPS throughput ceiling to target 20,000-30,000+ at 12-20k SPS:
# 1. Eliminates v1's Beta Entropy Torque Tax & MODE_MIN=0.02 Wall:
#    - Pure mode_softplus (MODE_MIN=0.0, conc_max=500) unlocks full +-1.0 bang-bang torque.
#    - Replaces raw H(Beta) (which punished boundary +-1 actions and forced std=0.16-0.20) with
#      mode-invariant annealed concentration control on log(nu) (nu_target: 40 -> 200 over 1.5M-7.5M),
#      giving ZERO gradient bias into the action mode z_m!
# 2. Reward-Unit Scale-Invariant Actor Q (q_scale = EMA(|Q|) * (1 - gamma)):
#    - Invariant to BOTH reward magnitude (500 -> 30,000+) AND discount gamma (0.99 vs 0.995).
# 3. 4x-5x Faster Execution (~12-20k SPS):
#    - 128 critic / 64 actor steps per 2,048-frame rollout, hard_update every 2 rollouts (256 critic
#      steps = exact TD7 cadence): odd rollouts refresh ONLY the 1 newly added slot (~1.5 ms!),
#      even rollouts refresh D_K in fused 8-slot (16,384-row) chunks; pathwise_samples=1.
# 4. Two High-Leverage Multi-Batch 20k-30k+ Exploration Arms:
#    - Optimistic UCB-Q Actor on M=4 REDQ (--num-critics 4 --actor-ucb-beta 0.5 --gamma 0.995):
#      annealed mean(Q) + beta(t)*std(Q) actively explores high-velocity bounding gaits inside
#      the mirror-descent trust region while critic targets keep zero-variance sorted-pair REDQ.
#    - Multi-Batch Retrace-AWR (--awr-coef 0.15): directly amplifies real environment-verified
#      positive-advantage actions (R_retrace(s,a) > V_targ(s)) across the entire 64-batch history!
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
    NATIVE_TASKS,
    ActorQView,
    Encoder,
    EnsembleCritic,
    HostWideBetaActor,
    MultiBatchTrajectoryRing,
    TrackingObsNorm,
    WideBetaActor,
    exact_beta_kl_per_state,
    lap_huber_ensemble,
    make_training_env,
    raw_transition_observations,
)
from cleanrl.shared.graph_step import capture_steps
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
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # Contiguous Multi-Batch Trajectory Ring D_K
    history_span: int = 64
    history_decay: float = 0.96
    min_slots: int = 2

    # Fast Multi-Batch Critic + Retrace(lambda) + Fused Ensemble SALE
    critic_updates_per_rollout: int = 128
    """128 critic / 64 actor per 2,048-frame rollout -> 500k critic / 250k actor over 8M (~4x faster than v1!)"""
    target_update_rollouts: int = 2
    """hard_update every N rollouts (2 x 128 = 256 critic steps = exact TD7 cadence; odd rollouts refresh 1 slot!)"""
    refresh_chunk_slots: int = 8
    """slots fused per refresh_chunk_fn call on hard_update rollouts (8 x 2,048 = 16,384 rows)"""
    critic_batch_size: int = 256
    critic_graph_block_size: int = 16
    num_critics: int = 2
    hidden_dim: int = 256
    zs_dim: int = 256
    critic_lr: float = 3e-4
    encoder_lr: float = 3e-4
    next_policy_samples: int = 2
    retrace_lambda: float = 0.55
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4

    # Unified Multi-Batch Actor Objective (Full +-1 Torque + Mode-Free Concentration Control)
    actor_width: int = 256
    actor_lr: float = 3e-4
    actor_batch_size: int = 256
    policy_freq: int = 2
    pathwise_samples: int = 1
    max_grad_norm: float = 0.5
    conc_max: float = 500.0
    """smooth numerical ceiling on alpha+beta (nu_max = conc_max - 2); MODE_MIN=0.0 unlocks full +-1 torque!"""
    target_kl: float = 0.04
    kl_barrier_coef: float = 50.0
    init_beta_kl: float = 1.0
    dual_lr: float = 1e-2

    # Mode-Invariant Concentration Control (zero gradient into action mode z_m!)
    nu_target_start: float = 40.0
    """initial soft cap target on Beta precision nu = alpha+beta-2 (rich early exploration, zero +-1 torque tax)"""
    nu_target_end: float = 200.0
    """final precision target at nu_anneal_end_step (surgical high-speed bounding)"""
    nu_anneal_start_step: int = 1500000
    nu_anneal_end_step: int = 7500000
    init_alpha_nu: float = 0.01

    # Arm 2: Annealed Optimistic UCB-Q Actor Exploration (M=4 REDQ + gamma=0.995)
    actor_ucb_beta: float = 0.0
    """initial weight on std_m(Q_m) in actor objective (0.0 disables; 0.5 annealed -> 0.0 by ucb_anneal_end_step)"""
    ucb_anneal_end_step: int = 6500000

    # Arm 3: Multi-Batch Retrace Advantage-Weighted Policy Guidance (AWR over D_K)
    awr_coef: float = 0.0
    """weight on positive-advantage multi-batch Retrace AWR term (0.0 disables; 0.15 amplifies top trajectories in D_K)"""
    awr_temp: float = 1.0
    awr_max_weight: float = 10.0

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    capture_video: bool = False
    batch_size: int = 0
    num_iterations: int = 0


def beta_shapes_full_torque(logits: torch.Tensor, nu_max: float):
    """Pure mode_softplus Beta head with smooth z_m/nu caps (reaches +-0.9999 torque with live grads forever!)."""
    z_m, z_nu = logits.chunk(2, dim=-1)
    z_m = 10.0 * torch.tanh(z_m / 10.0)
    nu_raw = 2.0 * F.softplus(z_nu)
    nu = nu_max * torch.tanh(nu_raw / nu_max)
    return 1.0 + torch.sigmoid(z_m) * nu, 1.0 + torch.sigmoid(-z_m) * nu


def beta_concentrations_full_torque_host(logits: np.ndarray, nu_max: float):
    """Host FP64 counterpart of beta_shapes_full_torque, matching GPU to <1e-5 KL."""
    half = logits.shape[-1] // 2
    z = 10.0 * np.tanh(logits[..., :half].astype(np.float64) / 10.0)
    s = logits[..., half:].astype(np.float64)
    with np.errstate(over="ignore"):
        nu_raw = 2.0 * (np.maximum(s, 0.0) + np.log1p(np.exp(-np.abs(s))))
        nu = nu_max * np.tanh(nu_raw / nu_max)
        alpha = 1.0 + nu / (1.0 + np.exp(-z))
        beta = 1.0 + nu / (1.0 + np.exp(z))
    return alpha.astype(np.float32), beta.astype(np.float32)


def schedule_log_nu_target(global_step: int, args: Args) -> float:
    span = max(1, args.nu_anneal_end_step - args.nu_anneal_start_step)
    frac = min(1.0, max(0.0, (global_step - args.nu_anneal_start_step) / span))
    cos_t = 0.5 * (1.0 - math.cos(math.pi * frac))
    nu_t = args.nu_target_start + cos_t * (args.nu_target_end - args.nu_target_start)
    return math.log(max(1.0, nu_t))


def schedule_ucb_beta(global_step: int, args: Args) -> float:
    if args.actor_ucb_beta <= 0.0:
        return 0.0
    frac = min(1.0, max(0.0, global_step / max(1, args.ucb_anneal_end_step)))
    return args.actor_ucb_beta * 0.5 * (1.0 + math.cos(math.pi * frac))


class V2Agent(nn.Module):
    def __init__(self, envs, args: Args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("MB-SALE-Beta v2 requires a Box action space")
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
        return beta_shapes_full_torque(self.actor(observations, zs), self.nu_max)

    def policy_target(self, observations: torch.Tensor, zs: torch.Tensor | None = None):
        zs = self.fixed_encoder_target.zs(observations) if zs is None else zs
        return beta_shapes_full_torque(self.actor_target(observations, zs), self.nu_max)


class V2MultiBatchTrainer:
    """Fast chunked Multi-Batch Retrace + Mode-Free Concentration + UCB-Q / Retrace-AWR CUDA-graphed trainer."""

    metric_names = (
        "encoder_loss",
        "critic_loss",
        "q_mean",
        "target_mean",
        "twin_gap_mean",
        "absolute_td",
        "huber_linear_fraction",
        "actor_q_mean",
        "actor_awr_obj",
        "actor_kl",
        "actor_log_nu",
        "beta_kl",
        "alpha_nu",
        "q_scale",
        "critic_pre_norm",
        "actor_pre_norm",
    )

    def __init__(self, agent: V2Agent, buffer: MultiBatchTrajectoryRing, args: Args, device):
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
        self.log_beta_kl = torch.tensor(math.log(args.init_beta_kl), device=device, dtype=torch.float32)
        self.log_alpha_nu = torch.tensor(math.log(args.init_alpha_nu), device=device, dtype=torch.float32)
        self.log_nu_target_buf = torch.tensor(math.log(args.nu_target_start), device=device, dtype=torch.float32)
        self.ucb_beta_buf = torch.tensor(args.actor_ucb_beta, device=device, dtype=torch.float32)
        self.adv_scale = torch.ones((), device=device)

        M = args.num_critics
        redq_w = [2.0 * (M - 1 - i) / (M * (M - 1)) for i in range(M)]
        self.redq_weights = torch.tensor(redq_w, device=device, dtype=torch.float32)

        cap = buffer.capacity
        self.cached_obs = torch.empty(cap, agent.state_dim, device=device)
        self.cached_next_obs = torch.empty(cap, agent.state_dim, device=device)
        self.cached_actions = torch.empty(cap, agent.action_dim, device=device)
        self.cached_native = torch.empty(cap, agent.action_dim, device=device)
        self.cached_zs = torch.empty(cap, args.zs_dim, device=device)
        self.cached_zsa = torch.empty(cap, args.zs_dim, device=device)
        self.cached_targets = torch.empty(cap, 1, device=device)
        self.cached_adv = torch.zeros(cap, device=device)
        self.cached_old_alpha = torch.empty(cap, agent.action_dim, device=device)
        self.cached_old_beta = torch.empty(cap, agent.action_dim, device=device)

        self._td0_buf = torch.empty(buffer.history_span, buffer.num_steps, buffer.num_envs, device=device)
        self._qbeh_buf = torch.empty_like(self._td0_buf)
        self._vcurr_buf = torch.empty_like(self._td0_buf)
        self._c_buf = torch.empty_like(self._td0_buf)

        self.metrics = torch.zeros(len(self.metric_names), device=device)
        self.metrics_acc = torch.zeros_like(self.metrics)
        self.last_retrace_c = torch.zeros((), device=device)
        self.last_clip_frac = torch.zeros((), device=device)
        self.last_awr_pos_frac = torch.zeros((), device=device)
        self.updates = 0
        self.actor_updates = 0
        self.rollouts_trained = 0
        self.cache_initialized = False
        self.block_graph = None

        self.slot_refresh_fn = graph_compile(self._refresh_chunk_impl) if args.compile else self._refresh_chunk_impl
        self.chunk_refresh_fn = graph_compile(self._refresh_chunk_impl) if args.compile else self._refresh_chunk_impl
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
    def set_schedules(self, global_step: int):
        self.log_nu_target_buf.fill_(schedule_log_nu_target(global_step, self.args))
        self.ucb_beta_buf.fill_(schedule_ucb_beta(global_step, self.args))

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
        if self.args.num_critics == 2:
            return q_all.min(dim=-1).values
        q_sorted = q_all.sort(dim=-1).values
        return (q_sorted * self.redq_weights).sum(dim=-1)

    def _refresh_chunk_impl(
        self,
        raw_obs: torch.Tensor,
        raw_next: torch.Tensor,
        native: torch.Tensor,
        rewards: torch.Tensor,
        env_ids: torch.Tensor,
        term: torch.Tensor,
        beh_lp: torch.Tensor,
    ):
        """Fused vectorized feature + anchor + Retrace ingredient pass for C slots: shapes (C, T, E, ...)."""
        C, T, E = term.shape
        B = C * T * E
        env_flat = env_ids.reshape(B)
        means = self.obs_means[env_flat]
        scales = self.obs_scales[env_flat]
        obs = ((raw_obs.reshape(B, -1) - means) / scales).clamp(-10.0, 10.0)
        next_obs = ((raw_next.reshape(B, -1) - means) / scales).clamp(-10.0, 10.0)
        nat_flat = native.reshape(B, -1)
        actions = 2.0 * nat_flat - 1.0

        zs = self.agent.fixed_encoder.zs(obs)
        zsa = self.agent.fixed_encoder.zsa(zs, actions)

        targ_zs = self.agent.fixed_encoder_target.zs(obs)
        old_alpha, old_beta = self.agent.policy_target(obs, targ_zs)

        targ_next_zs = self.agent.fixed_encoder_target.zs(next_obs)
        next_a, next_b = self.agent.policy_target(next_obs, targ_next_zs)
        S = self.args.next_policy_samples
        next_nat = Beta(next_a, next_b, validate_args=False).sample((S,)).clamp(1e-5, 1.0 - 1e-5)
        next_phys = (2.0 * next_nat - 1.0).reshape(S * B, -1)
        next_obs_rep = next_obs.unsqueeze(0).expand(S, -1, -1).reshape(S * B, -1)
        targ_next_zs_rep = targ_next_zs.unsqueeze(0).expand(S, -1, -1).reshape(S * B, -1)
        targ_next_zsa = self.agent.fixed_encoder_target.zsa(targ_next_zs_rep, next_phys)
        q_next_all = self.agent.critic_target(next_obs_rep, next_phys, targ_next_zsa, targ_next_zs_rep)
        v_next = self._aggregate_target_q(q_next_all).view(S, B).mean(0)
        v_next_clipped = v_next.clamp(self.min_target, self.max_target)
        clip_frac = (v_next_clipped != v_next).float().mean()

        rew_flat = rewards.reshape(B)
        term_flat = term.reshape(B)
        td0_target = (rew_flat + self.args.gamma * (1.0 - term_flat) * v_next_clipped).view(C, T, E)

        if self.args.retrace_lambda <= 0.0:
            q_beh = torch.zeros(C, T, E, device=obs.device)
            c = torch.zeros(C, T, E, device=obs.device)
        else:
            targ_zsa = self.agent.fixed_encoder_target.zsa(targ_zs, actions)
            q_beh_all = self.agent.critic_target(obs, actions, targ_zsa, targ_zs)
            q_beh = self._aggregate_target_q(q_beh_all).view(C, T, E)
            cur_lp = Beta(old_alpha, old_beta, validate_args=False).log_prob(nat_flat).sum(-1)
            log_rho = (cur_lp - beh_lp.reshape(B)).clamp(-10.0, 0.0)
            c = (self.args.retrace_lambda * log_rho.exp()).view(C, T, E)

        if self.args.awr_coef > 0.0:
            # Deterministic target-policy mean baseline V_targ(s) for exact multi-batch advantage A_mb = R_retrace - V_targ
            mean_act = 2.0 * (old_alpha / (old_alpha + old_beta)) - 1.0
            mean_zsa = self.agent.fixed_encoder_target.zsa(targ_zs, mean_act)
            v_curr = self._aggregate_target_q(self.agent.critic_target(obs, mean_act, mean_zsa, targ_zs)).view(C, T, E)
        else:
            v_curr = torch.zeros(C, T, E, device=obs.device)

        return obs, next_obs, actions, nat_flat, zs, zsa, old_alpha, old_beta, td0_target, q_beh, v_curr, c, clip_frac

    @torch.no_grad()
    def _run_retrace_scan(self, start_slot: int, end_slot: int):
        B = self.buffer.batch_size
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
            T = self.buffer.num_steps
            ret_diff = torch.empty_like(delta)
            ret_diff[:, T - 1] = delta[:, T - 1]
            acc = delta[:, T - 1]
            gamma = self.args.gamma
            for t in range(T - 2, -1, -1):
                acc = delta[:, t] + gamma * (1.0 - done[:, t]) * c_act[:, t + 1] * acc
                ret_diff[:, t] = acc
            targets_3d = qbeh + ret_diff
            mean_c = c_act.mean()
        s, e = start_slot * B, end_slot * B
        flat_targets = targets_3d.reshape(n * B, 1)
        self.cached_targets[s:e].copy_(flat_targets)
        torch.minimum(self.running_min, flat_targets.min(), out=self.running_min)
        torch.maximum(self.running_max, flat_targets.max(), out=self.running_max)
        if self.args.awr_coef > 0.0:
            adv = (targets_3d - self._vcurr_buf[start_slot:end_slot]).reshape(n * B)
            self.cached_adv[s:e].copy_(adv)
        return mean_c

    @torch.no_grad()
    def _apply_chunk_refresh(self, start_slot: int, end_slot: int, fn):
        B = self.buffer.batch_size
        s, e = start_slot * B, end_slot * B
        obs, next_obs, actions, nat_flat, zs, zsa, old_a, old_b, td0, q_beh, v_curr, c, clip_frac = fn(
            self.buffer.raw_obs[start_slot:end_slot],
            self.buffer.raw_next[start_slot:end_slot],
            self.buffer.native_actions[start_slot:end_slot],
            self.buffer.raw_rewards[start_slot:end_slot],
            self.buffer.env_ids[start_slot:end_slot],
            self.buffer.terminations[start_slot:end_slot],
            self.buffer.beh_logprob[start_slot:end_slot],
        )
        self.cached_obs[s:e].copy_(obs)
        self.cached_next_obs[s:e].copy_(next_obs)
        self.cached_actions[s:e].copy_(actions)
        self.cached_native[s:e].copy_(nat_flat)
        self.cached_zs[s:e].copy_(zs)
        self.cached_zsa[s:e].copy_(zsa)
        self.cached_old_alpha[s:e].copy_(old_a)
        self.cached_old_beta[s:e].copy_(old_b)
        self._td0_buf[start_slot:end_slot].copy_(td0)
        self._qbeh_buf[start_slot:end_slot].copy_(q_beh)
        self._vcurr_buf[start_slot:end_slot].copy_(v_curr)
        self._c_buf[start_slot:end_slot].copy_(c)
        return clip_frac

    @torch.no_grad()
    def refresh_cache(self, *, full: bool):
        n_slots = self.buffer.num_slots
        if not full:
            # Fast path on odd rollouts: targets & fixed_encoder unchanged -> refresh ONLY the newly added slot!
            slot = self.buffer.last_slot
            clip = self._apply_chunk_refresh(slot, slot + 1, self.slot_refresh_fn)
            self._run_retrace_scan(slot, slot + 1)
            self.last_clip_frac.copy_(clip)
            return

        chunk = self.args.refresh_chunk_slots
        clip_sum = torch.zeros((), device=self.device)
        count_slots = 0
        pos = 0
        while pos + chunk <= n_slots:
            clip_sum.add_(self._apply_chunk_refresh(pos, pos + chunk, self.chunk_refresh_fn) * float(chunk))
            pos += chunk
            count_slots += chunk
        while pos < n_slots:
            clip_sum.add_(self._apply_chunk_refresh(pos, pos + 1, self.slot_refresh_fn))
            pos += 1
            count_slots += 1
        mean_c = self._run_retrace_scan(0, n_slots)
        self.last_retrace_c.copy_(mean_c)
        self.last_clip_frac.copy_(clip_sum / float(max(1, count_slots)))
        if self.args.awr_coef > 0.0:
            active_adv = self.cached_adv[: n_slots * self.buffer.batch_size]
            self.adv_scale.copy_(active_adv.std().clamp_min(1e-2))
            self.last_awr_pos_frac.copy_((active_adv > 0.0).float().mean())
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
            self.cached_native[idx],
            self.cached_adv[idx],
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

    def _actor_loss(
        self,
        obs: torch.Tensor,
        zs: torch.Tensor,
        old_alpha: torch.Tensor,
        old_beta: torch.Tensor,
        hist_native: torch.Tensor,
        hist_adv: torch.Tensor,
    ):
        alpha, beta = self.agent.policy(obs, zs)
        dist = Beta(alpha, beta, validate_args=False)
        P = self.args.pathwise_samples
        B, d = obs.shape[0], self.agent.action_dim
        if P == 1:
            nat = dist.rsample().clamp(1e-5, 1.0 - 1e-5)
            q_all = self.critic_view(obs, 2.0 * nat - 1.0, zs)  # (B, M)
        else:
            nat = dist.rsample((P,)).clamp(1e-5, 1.0 - 1e-5)
            phys = (2.0 * nat - 1.0).reshape(P * B, d)
            obs_rep = obs.unsqueeze(0).expand(P, -1, -1).reshape(P * B, -1)
            zs_rep = zs.unsqueeze(0).expand(P, -1, -1).reshape(P * B, -1)
            q_all = self.critic_view(obs_rep, phys, zs_rep)  # (P*B, M)

        q_mean = q_all.mean(-1)
        if self.args.actor_ucb_beta > 0.0:
            # Smooth ensemble std: optimism in the face of uncertainty for discovering 20k-30k bounding gaits!
            q_std = q_all.var(-1, unbiased=False).add(1e-6).sqrt()
            q_obj = (q_mean + self.ucb_beta_buf * q_std).mean()
        else:
            q_obj = q_mean.mean()
        j_path = q_obj / self.q_scale.clamp_min(1.0).detach()

        if self.args.awr_coef > 0.0:
            # Multi-Batch Retrace AWR: pull ONLY action mode toward positive-advantage actions in D_K
            # (detached nu avoids downward conc pull; / (nu/40) keeps scale invariant from nu=40 -> 200!)
            pos_mask = (hist_adv > 0.0).float()
            scaled = (hist_adv / (self.args.awr_temp * self.adv_scale.clamp_min(1e-2))).clamp(0.0, 3.0)
            weights = (scaled.exp() * pos_mask).clamp(max=self.args.awr_max_weight)
            w_norm = weights / weights.sum().clamp_min(1e-4)
            nu_raw_cur = (alpha + beta - 2.0).clamp_min(1e-4)
            mode_cur = (alpha - 1.0) / nu_raw_cur
            nu_det = nu_raw_cur.detach()
            dist_mode = Beta(1.0 + mode_cur * nu_det, 1.0 + (1.0 - mode_cur) * nu_det, validate_args=False)
            logp_hist = dist_mode.log_prob(hist_native.clamp(1e-5, 1.0 - 1e-5)).sum(-1)
            nu_scale = (nu_det.mean() / 40.0).clamp_min(1.0)
            j_awr = (w_norm.detach() * logp_hist).sum() / nu_scale
        else:
            j_awr = torch.zeros((), device=obs.device)

        kl_mean = exact_beta_kl_per_state(old_alpha, old_beta, alpha, beta).mean()
        kl_excess = F.relu(kl_mean - 2.0 * self.args.target_kl)
        beta_kl = self.log_beta_kl.exp().detach()
        kl_pen = beta_kl * kl_mean + self.args.kl_barrier_coef * kl_excess.square()

        # Mode-invariant concentration control: regulates ONLY nu = alpha + beta - 2 (ZERO gradient into mode z_m!)
        log_nu_per_dim = (alpha + beta - 2.0).clamp_min(1e-4).log()
        log_nu_mean = log_nu_per_dim.mean()
        alpha_nu = self.log_alpha_nu.exp().detach()
        nu_pen = alpha_nu * log_nu_per_dim.sum(-1).mean()

        loss = -(j_path + self.args.awr_coef * j_awr - kl_pen - nu_pen)
        return loss, q_mean.mean().detach(), j_awr.detach(), kl_mean.detach(), log_nu_mean.detach()

    @torch.no_grad()
    def _finish_critic(self, idx, enc_loss, crit_loss, td, targets, pred, critic_norm):
        abs_td = td.max(1).values
        priorities = abs_td.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
        self.buffer.update_priorities(idx, priorities)
        # Reward-unit scale: |Q| * (1 - gamma) ~ r_bar -> invariant to BOTH reward scale AND gamma!
        r_unit = pred.abs().mean() * (1.0 - self.args.gamma)
        self.q_scale.mul_(0.995).add_(r_unit, alpha=0.005)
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
    def _finish_actor(self, actor_q, j_awr, kl_mean, log_nu_mean, actor_norm):
        kl_err = ((kl_mean - self.args.target_kl) / self.args.target_kl).clamp(-1.0, 5.0)
        self.log_beta_kl.add_(self.args.dual_lr * kl_err).clamp_(math.log(1e-2), math.log(500.0))
        nu_err = (log_nu_mean - self.log_nu_target_buf).clamp(-2.0, 2.0)
        self.log_alpha_nu.add_(self.args.dual_lr * nu_err).clamp_(math.log(1e-3), math.log(200.0))
        self.metrics[7].copy_(actor_q)
        self.metrics[8].copy_(j_awr)
        self.metrics[9].copy_(kl_mean)
        self.metrics[10].copy_(log_nu_mean)
        self.metrics[11].copy_(self.log_beta_kl.exp())
        self.metrics[12].copy_(self.log_alpha_nu.exp())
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
        obs, zs, old_a, old_b, hist_nat, hist_adv = self.sample_actor_fn(uniforms)
        self.actor_optimizer.zero_grad(set_to_none=False)
        loss, actor_q, j_awr, kl_mean, log_nu_mean = self.actor_loss_fn(obs, zs, old_a, old_b, hist_nat, hist_adv)
        loss.backward()
        actor_norm = nn.utils.clip_grad_norm_(self.actor_params, self.args.max_grad_norm, foreach=True)
        self.actor_optimizer.step()
        self.finish_actor_fn(actor_q, j_awr, kl_mean, log_nu_mean, actor_norm)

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
        raise ValueError("MB-SALE-Beta v2 requires CUDA")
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
    if args.target_update_rollouts < 1 or args.refresh_chunk_slots < 1:
        raise ValueError("target_update_rollouts and refresh_chunk_slots must be >= 1")
    if args.critic_updates_per_rollout % args.critic_graph_block_size != 0:
        raise ValueError("critic_updates_per_rollout must be divisible by critic_graph_block_size")
    if args.critic_graph_block_size % args.policy_freq != 0:
        raise ValueError("critic_graph_block_size must be divisible by policy_freq")
    if args.nu_target_start < 2.0 or args.nu_target_end < args.nu_target_start:
        raise ValueError("2.0 <= nu_target_start <= nu_target_end required")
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
        agent = V2Agent(envs, args).to(device)
        buffer = MultiBatchTrajectoryRing(
            args.history_span, args.num_steps, args.num_envs, args.history_decay, agent.state_dim, agent.action_dim, device
        )
        trainer = V2MultiBatchTrainer(agent, buffer, args, device)
        gae_fn = get_gae_fn(compiled=False, explicit_next_values=True)

        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        host_actor = HostWideBetaActor(agent.actor, agent.fixed_encoder, args.num_envs)
        low, high = (v.cpu().numpy() for v in (agent.action_low, agent.action_high))
        sampling_generator = np.random.default_rng(args.seed)
        nu_max = agent.nu_max

        def act(observations):
            logits = host_actor(observations)
            alpha, beta = beta_concentrations_full_torque_host(logits, nu_max)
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
        log_every = max(1, 16384 // args.batch_size)

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            trainer.set_schedules(global_step)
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
                        "policy/ucb_beta": trainer.ucb_beta_buf,
                        "retrace/mean_c": eff_c,
                        "retrace/eff_horizon": eff_h,
                        "awr/pos_fraction": trainer.last_awr_pos_frac,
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
