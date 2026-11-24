# Multi-Batch SALE Beta RL v5 (MB-SALE-Beta v5).
#
# Zero-regression superset of v3_wide512_softpess (all-time repo #1 AUC: 16,282, 7-8M p50=18,614,
# max=18,817 on HalfCheetah-v4), keeping v3's exact winning engine (obs_norm=True, 256c/128a @ bs=256,
# hard_update/1, hdim=512 LN M=4 REDQ pess_mix=0.5, retrace=0.85, q_scale=|Q|/100, enc_hdim=256)
# plus behavior-preserving speedups (7-step Blelloch Retrace scan, ST-FP32 Beta KL, 1-step temporal
# shift refresh) and annealed encoder_lr, isolating four orthogonal 20k+ breakthrough levers:
# 1. High-UTD Short-Rollout + Freed Trust Region (h=64, K=64 -> 2x UTD & Bellman rate, KL=0.08, nu=400).
# 2. Multi-Step Contiguous-Trajectory MR.Q World-Model SALE (encoder_horizon=5 dynamics+reward on D_K).
# 3. Non-Local Pessimistic Best-of-K Critic-Guided Mode Escape (mode-only, detached nu) + AR(1)
#    Stride-Correlated Explorer Fleet (4->2->0 by 7M, exact Retrace IS).
# 4. Deeper Horizon (gamma=0.997) + Mean-Seeking Huber (huber_delta=3.0) + Freed KL/Concentration.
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
    ActorQView,
    Encoder,
    HostWideBetaActor,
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
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v4 import (
    StrideExplorerFleet,
    blelloch_retrace_scan,
    exact_beta_kl_fp32,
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
    gamma: float = 0.995
    gae_lambda: float = 0.95

    # Contiguous Multi-Batch Trajectory Ring D_K (exact v3 winner defaults)
    history_span: int = 64
    history_decay: float = 0.96
    min_slots: int = 2

    # High-UTD Multi-Batch Retrace(lambda) + LayerNorm REDQ Critic (exact v3_wide512_softpess defaults)
    critic_updates_per_rollout: int = 256
    target_update_rollouts: int = 1
    refresh_chunk_slots: int = 16
    critic_batch_size: int = 256
    critic_graph_block_size: int = 16
    num_critics: int = 4
    pess_mix: float = 0.5
    critic_ln: bool = True
    hidden_dim: int = 512
    zs_dim: int = 256
    encoder_hdim: int = 256
    encoder_horizon: int = 1
    """1 = exact v3 SALE; 5 = MR.Q 5-step contiguous trajectory dynamics + reward world model"""
    encoder_horizon_discount: float = 0.8
    encoder_reward_coef: float = 0.25
    critic_lr: float = 3e-4
    critic_lr_min: float = 5e-5
    encoder_lr: float = 3e-4
    encoder_lr_min: float = 5e-5
    next_policy_samples: int = 1
    retrace_lambda: float = 0.85
    target_range: bool = True
    min_priority: float = 1.0
    huber_delta: float = 1.0
    """critic Huber transition threshold; 1.0 = exact v3 LAP Huber, 3.0 = gentler mean-seeking Huber"""
    lap_alpha: float = 0.4

    # Unified Multi-Batch Actor Objective + Optional Non-Local Pessimistic Mode Escape
    actor_width: int = 256
    actor_lr: float = 3e-4
    actor_lr_min: float = 5e-5
    lr_anneal_start_step: int = 2000000
    actor_batch_size: int = 256
    policy_freq: int = 2
    pathwise_samples: int = 1
    max_grad_norm: float = 0.5
    conc_max: float = 500.0
    target_kl: float = 0.03
    kl_barrier_coef: float = 50.0
    init_beta_kl: float = 1.0
    dual_lr: float = 1e-2

    # Non-Local Pessimistic Best-of-K Critic-Guided Mode Escape (0 disables)
    nonlocal_candidates: int = 0
    """number of broadened/global action candidates scored by pessimistic REDQ critic (8 recommended)"""
    nonlocal_batch: int = 64
    """sub-batch size for non-local candidate scoring (<8% overhead)"""
    nonlocal_coef: float = 0.5
    """weight on advantage-gated mode-only pull toward best pessimistic candidate"""

    # Mode-Invariant Concentration Control
    nu_target_start: float = 40.0
    nu_target_end: float = 250.0
    nu_anneal_start_step: int = 1000000
    nu_anneal_end_step: int = 7000000
    init_alpha_nu: float = 0.01

    # Heterogeneous Stride-Correlated Explorer Fleet (exact Retrace IS, 0 disables)
    explorer_envs: int = 0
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


class V5Encoder(Encoder):
    """Exact v1/v3 SALE Encoder with optional auxiliary reward head for H>1 MR.Q world modeling."""

    def __init__(self, state_dim: int, action_dim: int, zs_dim: int = 256, hdim: int = 256, reward_head: bool = False):
        super().__init__(state_dim, action_dim, zs_dim, hdim)
        self.has_reward_head = reward_head
        if reward_head:
            self.rew1 = nn.Linear(zs_dim, hdim)
            self.rew2 = nn.Linear(hdim, 1)

    def predict_reward(self, zsa: torch.Tensor) -> torch.Tensor:
        return self.rew2(F.silu(self.rew1(zsa)))


class V5Agent(nn.Module):
    def __init__(self, envs, args: Args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("MB-SALE-Beta v5 requires a Box action space")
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
        self.encoder = V5Encoder(self.state_dim, d, args.zs_dim, args.encoder_hdim, reward_head=(args.encoder_horizon > 1))
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(self.encoder).requires_grad_(False)

    def policy_logits_and_shapes(self, observations: torch.Tensor, zs: torch.Tensor | None = None):
        zs = self.fixed_encoder.zs(observations) if zs is None else zs
        logits = self.actor(observations, zs)
        alpha, beta = beta_shapes_full_torque(logits, self.nu_max)
        return logits, alpha, beta

    def policy(self, observations: torch.Tensor, zs: torch.Tensor | None = None):
        _, alpha, beta = self.policy_logits_and_shapes(observations, zs)
        return alpha, beta

    def policy_target(self, observations: torch.Tensor, zs: torch.Tensor | None = None):
        zs = self.fixed_encoder_target.zs(observations) if zs is None else zs
        return beta_shapes_full_torque(self.actor_target(observations, zs), self.nu_max)


class V5MultiBatchTrainer:
    """Zero-regression v3_wide512_softpess engine + Blelloch scan + shift refresh + ST-FP32 KL + v5 levers."""

    metric_names = (
        "encoder_loss",
        "encoder_rew_loss",
        "critic_loss",
        "q_mean",
        "target_mean",
        "twin_gap_mean",
        "absolute_td",
        "huber_linear_fraction",
        "actor_q_mean",
        "actor_kl",
        "actor_log_nu",
        "beta_kl",
        "alpha_nu",
        "q_scale",
        "critic_pre_norm",
        "actor_pre_norm",
        "nonlocal_win_frac",
        "nonlocal_adv",
    )

    def __init__(self, agent: V5Agent, buffer: MultiBatchTrajectoryRing, args: Args, device):
        self.agent, self.buffer, self.args, self.device = agent, buffer, args, device
        self.encoder_params = tuple(agent.encoder.parameters())
        self.critic_params = tuple(agent.critic.parameters())
        self.actor_params = tuple(agent.actor.parameters())

        # Persistent 0-d CUDA LR tensors (now including encoder_lr to prevent late 6-8M encoder churn!)
        self.encoder_lr_tensor = torch.tensor(args.encoder_lr, device=device, dtype=torch.float32)
        self.critic_lr_tensor = torch.tensor(args.critic_lr, device=device, dtype=torch.float32)
        self.actor_lr_tensor = torch.tensor(args.actor_lr, device=device, dtype=torch.float32)
        self.encoder_optimizer = torch.optim.Adam(self.encoder_params, lr=self.encoder_lr_tensor, fused=True, eps=1e-8)
        self.critic_optimizer = torch.optim.Adam(self.critic_params, lr=self.critic_lr_tensor, fused=True, eps=1e-8)
        self.actor_optimizer = torch.optim.Adam(self.actor_params, lr=self.actor_lr_tensor, fused=True, eps=1e-8)
        self.critic_view = ActorQView(agent)

        self.obs_means = torch.zeros(args.num_envs, agent.state_dim, device=device)
        self.obs_scales = torch.ones_like(self.obs_means)
        self.min_target = torch.full((), -1e8, device=device)
        self.max_target = torch.full((), 1e8, device=device)
        self.running_min = torch.full((), 1e8, device=device)
        self.running_max = torch.full((), -1e8, device=device)
        self.q_scale = torch.ones((), device=device)
        self.r_scale = torch.ones((), device=device)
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

    def _refresh_chunk_base(self, raw_obs: torch.Tensor, raw_next: torch.Tensor, native: torch.Tensor, env_ids: torch.Tensor):
        C, T, E = env_ids.shape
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

        last_next = next_obs.view(C, T, E, -1)[:, T - 1].reshape(C * E, -1)
        last_next_zs = self.agent.fixed_encoder_target.zs(last_next)
        last_next_a, last_next_b = self.agent.policy_target(last_next, last_next_zs)
        return obs, next_obs, actions, zs, zsa, targ_zs, old_alpha, old_beta, last_next_zs, last_next_a, last_next_b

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
        C, T, E = term.shape
        B = C * T * E
        S = self.args.next_policy_samples
        if S == 1:
            next_nat = Beta(next_a, next_b, validate_args=False).sample().clamp(1e-5, 1.0 - 1e-5)
            next_phys = 2.0 * next_nat - 1.0
            targ_next_zsa = self.agent.fixed_encoder_target.zsa(targ_next_zs, next_phys)
            q_next_all = self.agent.critic_target(next_obs, next_phys, targ_next_zsa, targ_next_zs)
            v_next = self._aggregate_target_q(q_next_all)
        else:
            next_nat = Beta(next_a, next_b, validate_args=False).sample((S,)).clamp(1e-5, 1.0 - 1e-5)
            next_phys = (2.0 * next_nat - 1.0).reshape(S * B, -1)
            next_obs_rep = next_obs.unsqueeze(0).expand(S, -1, -1).reshape(S * B, -1)
            targ_next_zs_rep = targ_next_zs.unsqueeze(0).expand(S, -1, -1).reshape(S * B, -1)
            targ_next_zsa = self.agent.fixed_encoder_target.zsa(targ_next_zs_rep, next_phys)
            q_next_all = self.agent.critic_target(next_obs_rep, next_phys, targ_next_zsa, targ_next_zs_rep)
            v_next = self._aggregate_target_q(q_next_all).view(S, B).mean(0)

        v_next_clipped = v_next.clamp(self.min_target, self.max_target)
        clip_frac = (v_next_clipped != v_next).float().mean()
        td0_target = (rewards.reshape(B) + self.args.gamma * (1.0 - term.reshape(B)) * v_next_clipped).view(C, T, E)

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

        # Bit-identical 1-step temporal shift reuse for next_obs[t] == obs[t+1], patching mid-rollout done boundaries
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
                p_zs = self.agent.fixed_encoder_target.zs(patch_obs)
                p_a, p_b = self.agent.policy_target(patch_obs, p_zs)
                targ_next_zs_3d[ci, ti, ei] = p_zs
                next_a_3d[ci, ti, ei] = p_a
                next_b_3d[ci, ti, ei] = p_b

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
            ret_diff = blelloch_retrace_scan(delta, done, c_act, self.args.gamma)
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
        r_scale = self.r_scale.clamp_min(1.0).detach()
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
        return dyn_mean + self.args.encoder_reward_coef * rew_mean, dyn_mean.detach(), rew_mean.detach()

    def _critic_loss(self, obs: torch.Tensor, actions: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor, targets: torch.Tensor):
        pred = self.agent.critic(obs, actions, zsa, zs)
        td = (pred - targets).abs()
        delta = self.args.huber_delta
        # Exact continuous slope-normalized Huber; at delta=1.0, matches v3 lap_huber_ensemble gradient identically
        elem = torch.where(td < delta, 0.5 * td.square(), delta * (td - 0.5 * delta)) / delta
        loss = elem.sum(1).mean()
        return loss, td.detach(), pred.detach()

    def _actor_loss(self, obs: torch.Tensor, zs: torch.Tensor, old_alpha: torch.Tensor, old_beta: torch.Tensor):
        logits, alpha, beta = self.agent.policy_logits_and_shapes(obs, zs)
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
        q_scale = self.q_scale.clamp_min(1.0).detach()
        j_path = q_mean / q_scale

        kl_mean = exact_beta_kl_fp32(old_alpha, old_beta, alpha, beta).mean()
        kl_excess = F.relu(kl_mean - 2.0 * self.args.target_kl)
        beta_kl = self.log_beta_kl.exp().detach()
        kl_pen = beta_kl * kl_mean + self.args.kl_barrier_coef * kl_excess.square()

        log_nu_per_dim = (alpha + beta - 2.0).clamp_min(1e-4).log()
        log_nu_mean = log_nu_per_dim.mean()
        alpha_nu = self.log_alpha_nu.exp().detach()
        nu_pen = alpha_nu * log_nu_per_dim.sum(-1).mean()

        nl_loss = torch.zeros((), device=obs.device)
        nl_win = torch.zeros((), device=obs.device)
        nl_adv = torch.zeros((), device=obs.device)
        K_nl = self.args.nonlocal_candidates
        if K_nl > 0 and self.args.nonlocal_coef > 0.0:
            B_nl = min(B, self.args.nonlocal_batch)
            K_half = K_nl // 2
            K_glob = K_nl - K_half
            # Mode-ONLY head slice (strictly z_m, zero gradient into z_nu -> never blurs concentration!)
            z_m = logits[:B_nl, :d]
            phys_mode = 2.0 * torch.sigmoid(10.0 * torch.tanh(z_m * 0.1)) - 1.0
            with torch.no_grad():
                oa_s = old_alpha[:B_nl]
                ob_s = old_beta[:B_nl]
                nu_old = (oa_s + ob_s - 2.0).clamp_min(1e-4)
                m_old = (oa_s - 1.0) / nu_old
                # Half broadened Beta probes (0.2x conc -> 2.2x wider radius), half true global [-1, 1] torque-flip probes
                nu_wide = (nu_old * 0.2).clamp_min(2.0)
                a_wide = 1.0 + m_old * nu_wide
                b_wide = 1.0 + (1.0 - m_old) * nu_wide
                cand_list = [phys_mode.detach().unsqueeze(0)]
                if K_half > 0:
                    nat_w = Beta(a_wide, b_wide, validate_args=False).sample((K_half,)).clamp(1e-5, 1.0 - 1e-5)
                    cand_list.append(2.0 * nat_w - 1.0)
                if K_glob > 0:
                    u_glob = (torch.rand((K_glob, B_nl, d), device=obs.device) * 2.0 - 1.0).clamp(-0.9999, 0.9999)
                    cand_list.append(u_glob)
                all_cands = torch.cat(cand_list, dim=0)  # (K_nl + 1, B_nl, d); slot 0 is current phys_mode
                K_tot = K_nl + 1
                obs_nl = obs[:B_nl].unsqueeze(0).expand(K_tot, -1, -1).reshape(K_tot * B_nl, -1)
                zs_nl = zs[:B_nl].unsqueeze(0).expand(K_tot, -1, -1).reshape(K_tot * B_nl, -1)
                q_cands_all = self.critic_view(obs_nl, all_cands.reshape(K_tot * B_nl, d), zs_nl)
                q_cands_pess = self._aggregate_target_q(q_cands_all).view(K_tot, B_nl)
                q_cur_pess = q_cands_pess[0]
                q_best, best_idx = q_cands_pess[1:].max(dim=0)  # (B_nl,)
                gather_idx = best_idx.view(1, B_nl, 1).expand(1, B_nl, d)
                a_best = all_cands[1:].gather(0, gather_idx).squeeze(0)  # (B_nl, d)

                adv = (F.relu(q_best - q_cur_pess) / q_scale).clamp(max=2.0)
                nl_win = (q_best > q_cur_pess).float().mean()
                nl_adv = adv.mean()

            nl_loss = self.args.nonlocal_coef * (adv * (phys_mode - a_best).square().sum(-1)).mean()

        loss = -(j_path - kl_pen - nu_pen) + nl_loss
        return loss, q_mean.detach(), kl_mean.detach(), log_nu_mean.detach(), nl_win.detach(), nl_adv.detach()

    @torch.no_grad()
    def _finish_critic(self, idx, enc_loss, enc_rew_loss, crit_loss, td, targets, pred, critic_norm):
        abs_td = td.max(1).values
        lap_floor = max(self.args.min_priority, self.args.huber_delta)
        priorities = abs_td.clamp_min(lap_floor).pow(self.args.lap_alpha)
        self.buffer.update_priorities(idx, priorities)
        q_unit = pred.abs().mean() / 100.0
        self.q_scale.mul_(0.995).add_(q_unit, alpha=0.005)
        r_unit = pred.abs().mean() * (1.0 - self.args.gamma)
        self.r_scale.mul_(0.995).add_(r_unit, alpha=0.005)
        twin_gap = (pred.max(1).values - pred.min(1).values).mean()
        self.metrics[0].copy_(enc_loss)
        self.metrics[1].copy_(enc_rew_loss)
        self.metrics[2].copy_(crit_loss)
        self.metrics[3].copy_(pred.mean())
        self.metrics[4].copy_(targets.mean())
        self.metrics[5].copy_(twin_gap)
        self.metrics[6].copy_(td.mean())
        self.metrics[7].copy_((td >= self.args.huber_delta).float().mean())
        self.metrics[13].copy_(self.q_scale.clamp_min(1.0))
        self.metrics[14].copy_(critic_norm)

    @torch.no_grad()
    def _finish_actor(self, actor_q, kl_mean, log_nu_mean, nl_win, nl_adv, actor_norm):
        kl_err = ((kl_mean - self.args.target_kl) / self.args.target_kl).clamp(-1.0, 5.0)
        self.log_beta_kl.add_(self.args.dual_lr * kl_err).clamp_(math.log(1e-2), math.log(500.0))
        nu_err = (log_nu_mean - self.log_nu_target_buf).clamp(-2.0, 2.0)
        self.log_alpha_nu.add_(self.args.dual_lr * nu_err).clamp_(math.log(1e-3), math.log(200.0))
        self.metrics[8].copy_(actor_q)
        self.metrics[9].copy_(kl_mean)
        self.metrics[10].copy_(log_nu_mean)
        self.metrics[11].copy_(self.log_beta_kl.exp())
        self.metrics[12].copy_(self.log_alpha_nu.exp())
        self.metrics[15].copy_(actor_norm)
        self.metrics[16].copy_(nl_win)
        self.metrics[17].copy_(nl_adv)

    def _single_critic_step(self):
        uniforms = torch.rand(self.args.critic_batch_size, device=self.device)
        idx, obs, actions, next_obs, zs, zsa, targets = self.sample_critic_fn(uniforms)
        self.encoder_optimizer.zero_grad(set_to_none=False)
        enc_total, enc_dyn, enc_rew = self.encoder_loss_fn(idx, obs, actions, next_obs)
        enc_total.backward()
        self.encoder_optimizer.step()

        self.critic_optimizer.zero_grad(set_to_none=False)
        crit_loss, td, pred = self.critic_loss_fn(obs, actions, zsa, zs, targets)
        crit_loss.backward()
        critic_norm = nn.utils.get_total_norm([p.grad for p in self.critic_params if p.grad is not None], foreach=True)
        self.critic_optimizer.step()
        self.finish_critic_fn(idx, enc_dyn, enc_rew, crit_loss.detach(), td, targets, pred, critic_norm)

    def _single_actor_step(self):
        uniforms = torch.rand(self.args.actor_batch_size, device=self.device)
        obs, zs, old_a, old_b = self.sample_actor_fn(uniforms)
        self.actor_optimizer.zero_grad(set_to_none=False)
        loss, actor_q, kl_mean, log_nu_mean, nl_win, nl_adv = self.actor_loss_fn(obs, zs, old_a, old_b)
        loss.backward()
        actor_norm = nn.utils.clip_grad_norm_(self.actor_params, self.args.max_grad_norm, foreach=True)
        self.actor_optimizer.step()
        self.finish_actor_fn(actor_q, kl_mean, log_nu_mean, nl_win, nl_adv, actor_norm)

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
                self.r_scale,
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
        raise ValueError("MB-SALE-Beta v5 requires CUDA")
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
    if args.huber_delta <= 0.0:
        raise ValueError("huber_delta must be > 0")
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
        agent = V5Agent(envs, args).to(device)
        buffer = MultiBatchTrajectoryRing(
            args.history_span, args.num_steps, args.num_envs, args.history_decay, agent.state_dim, agent.action_dim, device
        )
        trainer = V5MultiBatchTrainer(agent, buffer, args, device)
        gae_fn = get_gae_fn(compiled=False, explicit_next_values=True)

        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        host_actor = HostWideBetaActor(agent.actor, agent.fixed_encoder, args.num_envs)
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
