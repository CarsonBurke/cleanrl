# Multi-Batch SALE Beta RL v6 (MB-SALE-Beta v6).
#
# Built directly on v5_mrq_h5's breakthrough multi-step world-model SALE (24662: 15,651 @1.5M /
# 16,118 @1.99M, +1,849 ahead of all-time #1 24625 at 1.5M), curing v5's 270x actor gradient-clipping
# pathology (actor_pre_norm -> 134.8) and activating the learned H=5 world model inside the actor:
# 1. RMSNorm Beta Actor (natively C-fused by HostWideBetaActor) + Gentle AdamW(1e-4) on hidden 2D
#    actor/critic weights: eliminates 134-218 actor_pre_norm spikes without touching V6Encoder.
# 2. Full 5-Step MDP-Homomorphism World Model (Batched H=5): adds avg_l1_norm inside predict_reward
#    (preventing ||z_1|| norm exploitation), a z-scored V_retrace Value-Equivalence head, and batched
#    target-zs/reward/value passes (+10-15% SPS recovery).
# 3. Exact Multi-Step On-Policy V_retrace(s_{t+1}) + Dual-Manifold M=4 LN V_lat(z): trains V_lat on
#    BOTH cached_next_zs and avg_l1_norm(cached_zsa) so dV_lat/dz is directly supervised along J_zsa
#    (curing td7/consequenceq_v1's off-manifold gradient blindness with ZERO model bias in TD targets).
# 4. Hybrid Differentiable Latent H=1 MVE / H=2 Closed-Loop SVG Actor:
#    Q_actor = (1 - w_svg) * Q_critic(s_0, a_0) + w_svg * Q_svg(zs_0, a_0),
#    with snapshot fixed_r_scale, pessimistic V_lat_pess, RMSNorm+tanh pi_lat(z), and linear w_svg
#    warmup (150k -> 450k).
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
    Encoder,
    EnsembleLinear,
    HostWideBetaActor,
    MultiBatchTrajectoryRing,
    TrackingObsNorm,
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
    EnsembleLayerNorm,
    V3EnsembleCritic,
    schedule_cosine_lr_step,
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v4 import (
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

    # Contiguous Multi-Batch Trajectory Ring D_K
    history_span: int = 64
    history_decay: float = 0.96
    min_slots: int = 2

    # High-UTD Multi-Batch Retrace(lambda) + LayerNorm REDQ Critic + Full H=5 MDP-Homomorphism World Model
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
    encoder_horizon: int = 5
    encoder_horizon_discount: float = 0.8
    encoder_reward_coef: float = 0.25
    encoder_val_coef: float = 0.10
    """z-scored V_retrace value-equivalence head weight in V6Encoder (0.0 disables)"""
    vlat_hdim: int = 256
    critic_lr: float = 3e-4
    critic_lr_min: float = 5e-5
    encoder_lr: float = 3e-4
    encoder_lr_min: float = 5e-5
    weight_decay: float = 1e-4
    """gentle AdamW weight decay on hidden 2D actor/critic/vlat weights only (never on encoder/heads/norms)"""
    critic_grad_clip: float = 0.0
    """0.0 = exact v3/v5 unclipped; set 100.0 when using huber_delta=5.0"""
    next_policy_samples: int = 1
    retrace_lambda: float = 0.85
    target_range: bool = True
    min_priority: float = 1.0
    huber_delta: float = 1.0
    lap_alpha: float = 0.4

    # RMSNorm Beta Actor + Hybrid Differentiable Latent SVG Objective
    actor_width: int = 256
    actor_rmsnorm: bool = True
    """add natively C-fused RMSNorm inside actor policy MLP (cures 134-218 actor_pre_norm spikes)"""
    actor_lr: float = 3e-4
    actor_lr_min: float = 5e-5
    lr_anneal_start_step: int = 2000000
    actor_batch_size: int = 256
    policy_freq: int = 2
    pathwise_samples: int = 1
    max_grad_norm: float = 0.5
    conc_max: float = 500.0
    target_kl: float = 0.08
    kl_barrier_coef: float = 50.0
    init_beta_kl: float = 1.0
    dual_lr: float = 1e-2

    # Differentiable Latent MVE / Closed-Loop SVG Controls
    svg_horizon: int = 2
    """0 = pure Q_critic; 1 = H=1 Latent MVE; 2 = H=2 Closed-Loop Latent SVG"""
    svg_weight: float = 0.30
    """final blend weight w_svg on Q_svg (linearly warmed up from 0 over svg_warmup_start -> svg_warmup_end)"""
    svg_warmup_start: int = 150000
    svg_warmup_end: int = 450000
    svg_detach_pi_lat: bool = False
    """False = full closed-loop gradient through a_1=pi_lat(z_1); True = Envelope Theorem detached a_1"""

    # Mode-Invariant Concentration Control
    nu_target_start: float = 40.0
    nu_target_end: float = 250.0
    nu_anneal_start_step: int = 1000000
    nu_anneal_end_step: int = 7000000
    init_alpha_nu: float = 0.01

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    capture_video: bool = False
    batch_size: int = 0
    num_iterations: int = 0


def schedule_linear_ramp(global_step: int, start_step: int, end_step: int, target_val: float) -> float:
    if target_val <= 0.0 or global_step <= start_step:
        return 0.0
    if global_step >= end_step or end_step <= start_step:
        return target_val
    return target_val * ((global_step - start_step) / float(end_step - start_step))


def build_decay_param_groups(module: nn.Module, wd: float, exclude_names: tuple[str, ...] = ()):
    """Apply AdamW weight decay strictly to hidden 2D/3D linear weights (never biases, norms, or output heads)."""
    decay, no_decay = [], []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        is_excluded = any(ex in name for ex in exclude_names)
        if wd > 0.0 and param.ndim >= 2 and not is_excluded and not name.endswith(".bias") and "ln" not in name and "norm" not in name:
            decay.append(param)
        else:
            no_decay.append(param)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": wd})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


class NormWideBetaActor(nn.Module):
    """WideBetaActor with optional natively C-fused RMSNorm layers (HostWideBetaActor compatible)."""

    def __init__(self, state_dim: int, action_dim: int, zs_dim: int = 256, width: int = 256, use_rmsnorm: bool = True):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(state_dim, width))
        if use_rmsnorm:
            self.policy = nn.Sequential(
                nn.Linear(width + zs_dim, width),
                nn.RMSNorm(width, eps=1e-5),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.RMSNorm(width, eps=1e-5),
                nn.SiLU(),
                nn.Linear(width, 2 * action_dim),
            )
        else:
            self.policy = nn.Sequential(
                nn.Linear(width + zs_dim, width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, 2 * action_dim),
            )
        nn.init.zeros_(self.policy[-1].weight)
        nn.init.zeros_(self.policy[-1].bias)

    def forward(self, observations: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        hidden = avg_l1_norm(self.stem(observations))
        return self.policy(torch.cat((hidden, zs), dim=-1))


class V6Encoder(Encoder):
    """SALE Encoder with unit-L1-norm-guarded reward head + z-scored V_retrace value-equivalence head."""

    def __init__(self, state_dim: int, action_dim: int, zs_dim: int = 256, hdim: int = 256, with_world_heads: bool = True):
        super().__init__(state_dim, action_dim, zs_dim, hdim)
        self.with_world_heads = with_world_heads
        if with_world_heads:
            self.rew1 = nn.Linear(zs_dim, hdim)
            self.rew2 = nn.Linear(hdim, 1)
            self.val1 = nn.Linear(zs_dim, hdim)
            self.val2 = nn.Linear(hdim, 1)

    def predict_reward_from_norm(self, z_norm: torch.Tensor) -> torch.Tensor:
        return self.rew2(F.silu(self.rew1(z_norm)))

    def predict_value_from_norm(self, z_norm: torch.Tensor) -> torch.Tensor:
        return self.val2(F.silu(self.val1(z_norm)))


class V6LatentValueEnsemble(nn.Module):
    """Fused M-member LayerNorm pure-latent state value ensemble V_lat(z_norm)."""

    def __init__(self, zs_dim: int = 256, hdim: int = 256, num_critics: int = 4):
        super().__init__()
        self.num_critics = num_critics
        self.v1 = EnsembleLinear(num_critics, zs_dim, hdim)
        self.ln1 = EnsembleLayerNorm(num_critics, hdim)
        self.v2 = EnsembleLinear(num_critics, hdim, hdim)
        self.ln2 = EnsembleLayerNorm(num_critics, hdim)
        self.v3 = EnsembleLinear(num_critics, hdim, 1)

    def forward(self, z_norm: torch.Tensor) -> torch.Tensor:
        h = z_norm.unsqueeze(0).expand(self.num_critics, -1, -1)
        h = F.elu(self.ln1(self.v1(h)))
        h = F.elu(self.ln2(self.v2(h)))
        return self.v3(h).squeeze(-1).transpose(0, 1)  # (batch, num_critics)


class LatentPolicyHead(nn.Module):
    """Compact RMSNorm+SiLU+tanh latent policy pi_lat(z_norm) -> a in (-1, 1) distilled from actor mode."""

    def __init__(self, zs_dim: int = 256, action_dim: int = 6, hdim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(zs_dim, hdim),
            nn.RMSNorm(hdim, eps=1e-5),
            nn.SiLU(),
            nn.Linear(hdim, hdim),
            nn.RMSNorm(hdim, eps=1e-5),
            nn.SiLU(),
            nn.Linear(hdim, action_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z_norm: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(z_norm))


class V6WorldModelView:
    """Detached persistent views of critic, fixed_encoder (zsa + rew), v_lat, and pi_lat for CUDA-graph-safe SVG."""

    def __init__(self, agent: "V6Agent"):
        self.agent = agent
        self.critic_params = {n: p.detach() for n, p in agent.critic.named_parameters()}
        self.critic_bufs = {n: b.detach() for n, b in agent.critic.named_buffers()}
        self.enc_params = {n: p.detach() for n, p in agent.fixed_encoder.named_parameters()}
        self.vlat_params = {n: p.detach() for n, p in agent.v_lat.named_parameters()} if agent.v_lat is not None else None
        self.vlat_bufs = {n: b.detach() for n, b in agent.v_lat.named_buffers()} if agent.v_lat is not None else None
        self.pilat_params = {n: p.detach() for n, p in agent.pi_lat.named_parameters()} if agent.pi_lat is not None else None
        self.pilat_bufs = {n: b.detach() for n, b in agent.pi_lat.named_buffers()} if agent.pi_lat is not None else None

    def zsa(self, zs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        p = self.enc_params
        h = F.elu(F.linear(torch.cat((zs, actions), dim=1), p["zsa1.weight"], p["zsa1.bias"]))
        h = F.elu(F.linear(h, p["zsa2.weight"], p["zsa2.bias"]))
        return F.linear(h, p["zsa3.weight"], p["zsa3.bias"])

    def reward_from_norm(self, z_norm: torch.Tensor) -> torch.Tensor:
        p = self.enc_params
        h = F.silu(F.linear(z_norm, p["rew1.weight"], p["rew1.bias"]))
        return F.linear(h, p["rew2.weight"], p["rew2.bias"]).squeeze(-1)

    def critic_from_zsa(self, obs: torch.Tensor, actions: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(
            self.agent.critic, (self.critic_params, self.critic_bufs), (obs, actions, zsa, zs)
        )

    def critic(self, obs: torch.Tensor, actions: torch.Tensor, zs: torch.Tensor) -> torch.Tensor:
        return self.critic_from_zsa(obs, actions, self.zsa(zs, actions), zs)

    def vlat(self, z_norm: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(self.agent.v_lat, (self.vlat_params, self.vlat_bufs), (z_norm,))

    def pilat(self, z_norm: torch.Tensor) -> torch.Tensor:
        return torch.func.functional_call(self.agent.pi_lat, (self.pilat_params, self.pilat_bufs), (z_norm,))


class V6Agent(nn.Module):
    def __init__(self, envs, args: Args):
        super().__init__()
        space = envs.single_action_space
        if not isinstance(space, gym.spaces.Box):
            raise TypeError("MB-SALE-Beta v6 requires a Box action space")
        low, high = np.asarray(space.low).reshape(-1), np.asarray(space.high).reshape(-1)
        self.action_shape = tuple(space.shape)
        self.action_dim = d = int(np.prod(space.shape))
        self.state_dim = int(np.prod(envs.single_observation_space.shape))
        self.nu_max = float(args.conc_max - 2.0)
        self.register_buffer("action_low", torch.as_tensor(low.copy(), dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(high.copy(), dtype=torch.float32))
        self.register_buffer("log_action_scale", (self.action_high - self.action_low).log())

        self.actor = NormWideBetaActor(self.state_dim, d, args.zs_dim, args.actor_width, args.actor_rmsnorm)
        self.actor_target = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic = V3EnsembleCritic(self.state_dim, d, args.zs_dim, args.hidden_dim, args.num_critics, args.critic_ln)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        need_heads = args.encoder_horizon > 1 or args.svg_horizon > 0
        self.encoder = V6Encoder(self.state_dim, d, args.zs_dim, args.encoder_hdim, with_world_heads=need_heads)
        self.fixed_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.fixed_encoder_target = copy.deepcopy(self.encoder).requires_grad_(False)
        self.v_lat = V6LatentValueEnsemble(args.zs_dim, args.vlat_hdim, args.num_critics) if args.svg_horizon > 0 else None
        self.pi_lat = LatentPolicyHead(args.zs_dim, d, 256) if args.svg_horizon >= 2 else None

    def policy(self, observations: torch.Tensor, zs: torch.Tensor | None = None):
        zs = self.fixed_encoder.zs(observations) if zs is None else zs
        return beta_shapes_full_torque(self.actor(observations, zs), self.nu_max)

    def policy_target(self, observations: torch.Tensor, zs: torch.Tensor | None = None):
        zs = self.fixed_encoder_target.zs(observations) if zs is None else zs
        return beta_shapes_full_torque(self.actor_target(observations, zs), self.nu_max)


class V6MultiBatchTrainer:
    """Multi-Batch Retrace(0.85) + Full H=5 MDP-Homomorphism World Model + Dual-Manifold V_lat + H=1/2 SVG."""

    metric_names = (
        "encoder_loss",
        "encoder_rew_loss",
        "encoder_val_loss",
        "critic_loss",
        "q_mean",
        "target_mean",
        "twin_gap_mean",
        "absolute_td",
        "huber_linear_fraction",
        "vlat_abs_td",
        "vlat_pred_real_gap",
        "vlat_twin_gap",
        "actor_q_mean",
        "actor_kl",
        "actor_log_nu",
        "beta_kl",
        "alpha_nu",
        "q_scale",
        "critic_pre_norm",
        "actor_pre_norm",
        "svg_pi_lat_mse",
        "svg_q_gap",
    )

    def __init__(self, agent: V6Agent, buffer: MultiBatchTrajectoryRing, args: Args, device):
        self.agent, self.buffer, self.args, self.device = agent, buffer, args, device
        self.encoder_params = tuple(agent.encoder.parameters())
        self.critic_params = tuple(agent.critic.parameters())
        self.actor_params = tuple(agent.actor.parameters())
        self.vlat_params = tuple(agent.v_lat.parameters()) if agent.v_lat is not None else ()
        self.pilat_params = tuple(agent.pi_lat.parameters()) if agent.pi_lat is not None else ()

        self.encoder_lr_tensor = torch.tensor(args.encoder_lr, device=device, dtype=torch.float32)
        self.critic_lr_tensor = torch.tensor(args.critic_lr, device=device, dtype=torch.float32)
        self.actor_lr_tensor = torch.tensor(args.actor_lr, device=device, dtype=torch.float32)

        # NEVER put weight decay on V6Encoder; gentle AdamW(1e-4) on hidden 2D actor/critic/vlat weights only
        self.encoder_optimizer = torch.optim.Adam(self.encoder_params, lr=self.encoder_lr_tensor, fused=True, eps=1e-8)
        critic_groups = build_decay_param_groups(agent.critic, args.weight_decay, exclude_names=("q3",))
        self.critic_optimizer = torch.optim.AdamW(critic_groups, lr=self.critic_lr_tensor, fused=True, eps=1e-8)
        actor_groups = build_decay_param_groups(agent.actor, args.weight_decay, exclude_names=("policy.6", "policy.4"))
        self.actor_optimizer = torch.optim.AdamW(actor_groups, lr=self.actor_lr_tensor, fused=True, eps=1e-8)
        self.vlat_optimizer = (
            torch.optim.AdamW(
                build_decay_param_groups(agent.v_lat, args.weight_decay, exclude_names=("v3",)),
                lr=self.critic_lr_tensor,
                fused=True,
                eps=1e-8,
            )
            if agent.v_lat is not None
            else None
        )
        self.pilat_optimizer = (
            torch.optim.AdamW(
                build_decay_param_groups(agent.pi_lat, args.weight_decay, exclude_names=("net.6",)),
                lr=self.actor_lr_tensor,
                fused=True,
                eps=1e-8,
            )
            if agent.pi_lat is not None
            else None
        )
        self.wm_view = V6WorldModelView(agent)

        self.obs_means = torch.zeros(args.num_envs, agent.state_dim, device=device)
        self.obs_scales = torch.ones_like(self.obs_means)
        self.min_target = torch.full((), -1e8, device=device)
        self.max_target = torch.full((), 1e8, device=device)
        self.running_min = torch.full((), 1e8, device=device)
        self.running_max = torch.full((), -1e8, device=device)
        self.q_scale = torch.ones((), device=device)
        self.r_scale = torch.ones((), device=device)
        self.fixed_r_scale = torch.ones((), device=device)
        self.v_mean = torch.zeros((), device=device)
        self.v_var = torch.full((), 100.0, device=device)
        self.w_svg_buf = torch.zeros((), device=device)
        self.log_beta_kl = torch.tensor(math.log(args.init_beta_kl), device=device, dtype=torch.float32)
        self.log_alpha_nu = torch.tensor(math.log(args.init_alpha_nu), device=device, dtype=torch.float32)
        self.log_nu_target_buf = torch.tensor(math.log(args.nu_target_start), device=device, dtype=torch.float32)

        M = args.num_critics
        p = float(args.pess_mix)
        agg_w = [p * (2.0 * (M - 1 - i) / (M * (M - 1))) + (1.0 - p) * (1.0 / M) for i in range(M)]
        self.agg_weights = torch.tensor(agg_w, device=device, dtype=torch.float32)

        H = args.encoder_horizon
        disc_vals = [args.encoder_horizon_discount ** k for k in range(H)]
        disc_sum = sum(disc_vals)
        self.enc_disc = torch.tensor([v / disc_sum for v in disc_vals], device=device, dtype=torch.float32).view(H, 1, 1)
        self.enc_offsets = torch.arange(H, device=device, dtype=torch.long) * buffer.num_envs

        cap = buffer.capacity
        self.cached_obs = torch.empty(cap, agent.state_dim, device=device)
        self.cached_next_obs = torch.empty(cap, agent.state_dim, device=device)
        self.cached_actions = torch.empty(cap, agent.action_dim, device=device)
        self.cached_rewards = torch.empty(cap, 1, device=device)
        self.cached_done = torch.empty(cap, 1, device=device)
        self.cached_not_term = torch.empty(cap, 1, device=device)
        self.cached_zs = torch.empty(cap, args.zs_dim, device=device)
        self.cached_next_zs = torch.empty(cap, args.zs_dim, device=device)
        self.cached_zsa = torch.empty(cap, args.zs_dim, device=device)
        self.cached_targets = torch.empty(cap, 1, device=device)
        self.cached_v_targets = torch.empty(cap, 1, device=device)
        self.cached_old_alpha = torch.empty(cap, agent.action_dim, device=device)
        self.cached_old_beta = torch.empty(cap, agent.action_dim, device=device)

        self._td0_buf = torch.empty(buffer.history_span, buffer.num_steps, buffer.num_envs, device=device)
        self._vnext_buf = torch.empty_like(self._td0_buf)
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
        self.vlat_loss_fn = graph_compile(self._vlat_loss) if (args.compile and agent.v_lat is not None) else self._vlat_loss
        self.actor_loss_fn = graph_compile(self._actor_loss) if args.compile else self._actor_loss
        self.pilat_loss_fn = graph_compile(self._pilat_loss) if (args.compile and agent.pi_lat is not None) else self._pilat_loss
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
        w_svg = (
            schedule_linear_ramp(global_step, self.args.svg_warmup_start, self.args.svg_warmup_end, self.args.svg_weight)
            if self.args.svg_horizon > 0
            else 0.0
        )
        self.w_svg_buf.fill_(w_svg)
        return e_lr, c_lr, a_lr, w_svg

    @torch.no_grad()
    def hard_update(self):
        self.agent.critic_target.load_state_dict(self.agent.critic.state_dict())
        self.agent.actor_target.load_state_dict(self.agent.actor.state_dict())
        self.agent.fixed_encoder_target.load_state_dict(self.agent.fixed_encoder.state_dict())
        self.agent.fixed_encoder.load_state_dict(self.agent.encoder.state_dict())
        self.fixed_r_scale.copy_(self.r_scale.clamp_min(1.0))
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
        last_next_zs_cur = self.agent.fixed_encoder.zs(last_next)
        last_next_zs_targ = self.agent.fixed_encoder_target.zs(last_next)
        last_next_a, last_next_b = self.agent.policy_target(last_next, last_next_zs_targ)
        return obs, next_obs, actions, zs, zsa, targ_zs, old_alpha, old_beta, last_next_zs_cur, last_next_zs_targ, last_next_a, last_next_b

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
        v_next_3d = v_next_clipped.view(C, T, E)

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

        return td0_target, v_next_3d, q_beh, c, clip_frac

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
            last_next_zs_cur,
            last_next_zs_targ,
            last_next_a,
            last_next_b,
        ) = base_fn(raw_obs, raw_next, native, env_ids)

        # Exact 1-step temporal shift reuse for BOTH next_zs (fixed_encoder) and targ_next_zs / next_pi (target)
        zs_3d = zs.view(C, T, E, -1)
        tz_3d = targ_zs.view(C, T, E, -1)
        oa_3d = old_a.view(C, T, E, -1)
        ob_3d = old_b.view(C, T, E, -1)
        next_zs_3d = torch.empty_like(zs_3d)
        targ_next_zs_3d = torch.empty_like(tz_3d)
        next_a_3d = torch.empty_like(oa_3d)
        next_b_3d = torch.empty_like(ob_3d)
        if T > 1:
            next_zs_3d[:, :-1].copy_(zs_3d[:, 1:])
            targ_next_zs_3d[:, :-1].copy_(tz_3d[:, 1:])
            next_a_3d[:, :-1].copy_(oa_3d[:, 1:])
            next_b_3d[:, :-1].copy_(ob_3d[:, 1:])
        next_zs_3d[:, T - 1].copy_(last_next_zs_cur.view(C, E, -1))
        targ_next_zs_3d[:, T - 1].copy_(last_next_zs_targ.view(C, E, -1))
        next_a_3d[:, T - 1].copy_(last_next_a.view(C, E, -1))
        next_b_3d[:, T - 1].copy_(last_next_b.view(C, E, -1))

        if T > 1:
            done_mid = done[:, :-1] > 0.5
            if bool(done_mid.any().item()):
                mid_idx = done_mid.nonzero(as_tuple=False)
                ci, ti, ei = mid_idx[:, 0], mid_idx[:, 1], mid_idx[:, 2]
                patch_obs = next_obs.view(C, T, E, -1)[ci, ti, ei]
                next_zs_3d[ci, ti, ei] = self.agent.fixed_encoder.zs(patch_obs)
                p_zs = self.agent.fixed_encoder_target.zs(patch_obs)
                p_a, p_b = self.agent.policy_target(patch_obs, p_zs)
                targ_next_zs_3d[ci, ti, ei] = p_zs
                next_a_3d[ci, ti, ei] = p_a
                next_b_3d[ci, ti, ei] = p_b

        td0, v_next_3d, q_beh, c, clip_frac = qt_fn(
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
        self.cached_not_term[s:e].copy_((1.0 - term).reshape(B, 1))
        self.cached_zs[s:e].copy_(zs)
        self.cached_next_zs[s:e].copy_(next_zs_3d.reshape(B, -1))
        self.cached_zsa[s:e].copy_(zsa)
        self.cached_old_alpha[s:e].copy_(old_a)
        self.cached_old_beta[s:e].copy_(old_b)
        self._td0_buf[start_slot:end_slot].copy_(td0)
        self._vnext_buf[start_slot:end_slot].copy_(v_next_3d)
        self._qbeh_buf[start_slot:end_slot].copy_(q_beh)
        self._c_buf[start_slot:end_slot].copy_(c)
        return clip_frac

    @torch.no_grad()
    def _run_retrace_scan(self, start_slot: int, end_slot: int):
        B_slot = self.buffer.batch_size
        n = end_slot - start_slot
        td0 = self._td0_buf[start_slot:end_slot]
        vnext = self._vnext_buf[start_slot:end_slot]
        if self.args.retrace_lambda <= 0.0:
            targets_3d = td0
            v_ret_3d = vnext
            mean_c = torch.zeros((), device=self.device)
        else:
            qbeh = self._qbeh_buf[start_slot:end_slot]
            c_act = self._c_buf[start_slot:end_slot]
            delta = td0 - qbeh
            done = (self.buffer.terminations[start_slot:end_slot] + self.buffer.truncations[start_slot:end_slot]).clamp(max=1.0)
            ret_diff = blelloch_retrace_scan(delta, done, c_act, self.args.gamma)
            targets_3d = qbeh + ret_diff
            # Exact multi-step on-policy V_retrace(s_{t+1}): satisfies r_t + gamma * V_ret(s_{t+1}) == Q_ret(s_t, a_t)!
            v_ret_3d = vnext.clone()
            if self.buffer.num_steps > 1:
                v_ret_3d[:, :-1] = vnext[:, :-1] + (1.0 - done[:, :-1]) * c_act[:, 1:] * ret_diff[:, 1:]
            mean_c = c_act.mean()
        s, e = start_slot * B_slot, end_slot * B_slot
        flat_targets = targets_3d.reshape(n * B_slot, 1)
        self.cached_targets[s:e].copy_(flat_targets)
        self.cached_v_targets[s:e].copy_(v_ret_3d.reshape(n * B_slot, 1))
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
            self.cached_next_zs[idx],
            self.cached_zsa[idx],
            self.cached_targets[idx],
            self.cached_v_targets[idx],
            self.cached_not_term[idx],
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
        B = idx.shape[0]
        if H <= 1:
            with torch.no_grad():
                target = self.agent.encoder.zs(next_obs)
            pred = self.agent.encoder.zsa(self.agent.encoder.zs(obs), actions)
            dyn_loss = F.mse_loss(pred, target)
            zero = torch.zeros((), device=obs.device)
            return dyn_loss, dyn_loss.detach(), zero, zero

        # Batched H-step contiguous-trajectory MDP-Homomorphism world model (dynamics + unit-norm reward + z-scored V_retrace)
        T = self.buffer.num_steps
        E = self.buffer.num_envs
        TE = T * E
        slot = torch.div(idx, TE, rounding_mode="floor")
        rem = idx - slot * TE
        t = torch.div(rem, E, rounding_mode="floor")
        e = rem - t * E
        t0 = torch.clamp(t, max=T - H)
        idx0 = slot * TE + t0 * E + e  # (B,)

        idx_mat = idx0.unsqueeze(0) + self.enc_offsets.unsqueeze(1)  # (H, B)
        idx_flat = idx_mat.reshape(H * B)

        all_actions = self.cached_actions[idx_flat].view(H, B, -1)
        all_next_obs = self.cached_next_obs[idx_flat]  # (H * B, obs_dim)
        all_rewards = self.cached_rewards[idx_flat].view(H, B, 1)
        all_done = self.cached_done[idx_flat].view(H, B, 1)
        all_not_term = self.cached_not_term[idx_flat].view(H, B, 1)
        all_v_targs = self.cached_v_targets[idx_flat].view(H, B, 1)

        with torch.no_grad():
            z_targs = self.agent.encoder.zs(all_next_obs).view(H, B, -1)

        z = self.agent.encoder.zs(self.cached_obs[idx0])
        z_preds = []
        z_norms = []
        alives = []
        alive = torch.ones((B, 1), device=obs.device, dtype=obs.dtype)
        for k in range(H):
            z_pred = self.agent.encoder.zsa(z, all_actions[k])
            z_norm = avg_l1_norm(z_pred)
            z_preds.append(z_pred)
            z_norms.append(z_norm)
            alives.append(alive)
            if k + 1 < H:
                z = z_norm
                alive = alive * (1.0 - all_done[k])

        z_preds_t = torch.stack(z_preds, dim=0)  # (H, B, zs_dim)
        z_norms_flat = torch.stack(z_norms, dim=0).reshape(H * B, -1)
        alive_t = torch.stack(alives, dim=0)  # (H, B, 1)

        r_scale = self.r_scale.clamp_min(1.0).detach()
        r_preds = self.agent.encoder.predict_reward_from_norm(z_norms_flat).view(H, B, 1)
        r_targs = all_rewards / r_scale

        disc = self.enc_disc

        dyn_loss = (disc * alive_t * (z_preds_t - z_targs).square()).sum(0).mean()
        rew_loss = (disc * alive_t * F.smooth_l1_loss(r_preds, r_targs, reduction="none")).sum(0).mean()
        total = dyn_loss + self.args.encoder_reward_coef * rew_loss

        if self.args.encoder_val_coef > 0.0:
            v_std = self.v_var.clamp_min(100.0).sqrt().detach()
            v_norm_targs = (all_v_targs - self.v_mean.detach()) / v_std
            v_preds = self.agent.encoder.predict_value_from_norm(z_norms_flat).view(H, B, 1)
            val_loss = (disc * alive_t * all_not_term * F.smooth_l1_loss(v_preds, v_norm_targs, reduction="none")).sum(0).mean()
            total = total + self.args.encoder_val_coef * val_loss
        else:
            val_loss = torch.zeros((), device=obs.device)

        return total, dyn_loss.detach(), rew_loss.detach(), val_loss.detach()

    def _critic_loss(self, obs: torch.Tensor, actions: torch.Tensor, zsa: torch.Tensor, zs: torch.Tensor, targets: torch.Tensor):
        pred = self.agent.critic(obs, actions, zsa, zs)
        td = (pred - targets).abs()
        delta = self.args.huber_delta
        elem = torch.where(td < delta, 0.5 * td.square(), delta * (td - 0.5 * delta)) / delta
        loss = elem.sum(1).mean()
        return loss, td.detach(), pred.detach()

    def _vlat_loss(self, next_zs: torch.Tensor, zsa: torch.Tensor, v_targets: torch.Tensor, not_term: torch.Tensor):
        """Dual-manifold V_lat(z) trained on BOTH real next_zs AND imagined avg_l1_norm(zsa) against exact V_retrace."""
        z_in = torch.cat((next_zs, avg_l1_norm(zsa)), dim=0)
        v_all = self.agent.v_lat(z_in)  # (2B, M)
        v_real, v_pred = v_all.chunk(2, dim=0)
        td_real = (v_real - v_targets).abs()
        td_pred = (v_pred - v_targets).abs()
        delta = self.args.huber_delta
        e_real = torch.where(td_real < delta, 0.5 * td_real.square(), delta * (td_real - 0.5 * delta)) / delta
        e_pred = torch.where(td_pred < delta, 0.5 * td_pred.square(), delta * (td_pred - 0.5 * delta)) / delta
        mask = not_term  # (B, 1)
        loss = 0.5 * ((mask * e_real).sum(1).mean() + (mask * e_pred).sum(1).mean())
        denom = (mask.sum() * float(self.args.num_critics)).clamp_min(1.0)
        abs_td = 0.5 * ((mask * td_real).sum() + (mask * td_pred).sum()) / denom
        pred_real_gap = (mask * (v_pred - v_real).abs()).sum() / denom
        twin_gap = (v_real.max(1).values - v_real.min(1).values).mean()
        return loss, abs_td.detach(), pred_real_gap.detach(), twin_gap.detach()

    def _compute_svg_q(self, z1_norm: torch.Tensor) -> torch.Tensor:
        gamma = self.args.gamma
        r_scale = self.fixed_r_scale.clamp_min(1.0).detach()
        r1 = self.wm_view.reward_from_norm(z1_norm) * r_scale
        if self.args.svg_horizon == 1:
            v1 = self._aggregate_target_q(self.wm_view.vlat(z1_norm))
            return r1 + gamma * v1
        # H=2 Closed-Loop Latent SVG: a_1 = pi_lat(z_1n) -> z_2 = zsa(z_1n, a_1) -> r_2 + gamma * V_lat_pess(z_2n)
        a1 = self.wm_view.pilat(z1_norm)
        if self.args.svg_detach_pi_lat:
            a1 = a1.detach()
        z2 = self.wm_view.zsa(z1_norm, a1)
        z2_norm = avg_l1_norm(z2)
        r2 = self.wm_view.reward_from_norm(z2_norm) * r_scale
        v2 = self._aggregate_target_q(self.wm_view.vlat(z2_norm))
        return r1 + gamma * r2 + (gamma * gamma) * v2

    def _actor_loss(self, obs: torch.Tensor, zs: torch.Tensor, old_alpha: torch.Tensor, old_beta: torch.Tensor):
        alpha, beta = self.agent.policy(obs, zs)
        dist = Beta(alpha, beta, validate_args=False)
        P = self.args.pathwise_samples
        B, d = obs.shape[0], self.agent.action_dim
        if P == 1:
            nat = dist.rsample().clamp(1e-5, 1.0 - 1e-5)
            phys = 2.0 * nat - 1.0
            z1 = self.wm_view.zsa(zs, phys)
            q_all = self.wm_view.critic_from_zsa(obs, phys, z1, zs)
        else:
            nat = dist.rsample((P,)).clamp(1e-5, 1.0 - 1e-5)
            phys = (2.0 * nat - 1.0).reshape(P * B, d)
            obs_rep = obs.unsqueeze(0).expand(P, -1, -1).reshape(P * B, -1)
            zs_rep = zs.unsqueeze(0).expand(P, -1, -1).reshape(P * B, -1)
            z1 = self.wm_view.zsa(zs_rep, phys)
            q_all = self.wm_view.critic_from_zsa(obs_rep, phys, z1, zs_rep)

        q_crit_vec = q_all.mean(-1)
        if self.args.svg_horizon > 0:
            q_svg_vec = self._compute_svg_q(avg_l1_norm(z1))
            w = self.w_svg_buf.detach()
            q_blend = (1.0 - w) * q_crit_vec + w * q_svg_vec
            svg_q_gap = (q_svg_vec - q_crit_vec).abs().mean()
        else:
            q_blend = q_crit_vec
            svg_q_gap = torch.zeros((), device=obs.device)

        q_mean = q_blend.mean()
        j_path = q_mean / self.q_scale.clamp_min(1.0).detach()

        kl_mean = exact_beta_kl_fp32(old_alpha, old_beta, alpha, beta).mean()
        kl_excess = F.relu(kl_mean - 2.0 * self.args.target_kl)
        beta_kl = self.log_beta_kl.exp().detach()
        kl_pen = beta_kl * kl_mean + self.args.kl_barrier_coef * kl_excess.square()

        log_nu_per_dim = (alpha + beta - 2.0).clamp_min(1e-4).log()
        log_nu_mean = log_nu_per_dim.mean()
        alpha_nu = self.log_alpha_nu.exp().detach()
        nu_pen = alpha_nu * log_nu_per_dim.sum(-1).mean()

        loss = -(j_path - kl_pen - nu_pen)
        target_mode = (2.0 * (alpha / (alpha + beta)) - 1.0).detach()
        return loss, q_mean.detach(), kl_mean.detach(), log_nu_mean.detach(), svg_q_gap.detach(), target_mode

    def _pilat_loss(self, zs: torch.Tensor, target_mode: torch.Tensor):
        pred_mode = self.agent.pi_lat(zs)
        return F.mse_loss(pred_mode, target_mode)

    @torch.no_grad()
    def _finish_critic(
        self, idx, enc_loss, enc_rew_loss, enc_val_loss, crit_loss, td, targets, pred, vlat_td, vlat_gap, vlat_twin, critic_norm
    ):
        abs_td = td.max(1).values
        lap_floor = max(self.args.min_priority, self.args.huber_delta)
        priorities = abs_td.clamp_min(lap_floor).pow(self.args.lap_alpha)
        self.buffer.update_priorities(idx, priorities)
        q_unit = pred.abs().mean() / 100.0
        self.q_scale.mul_(0.995).add_(q_unit, alpha=0.005)
        r_unit = pred.abs().mean() * (1.0 - self.args.gamma)
        self.r_scale.mul_(0.995).add_(r_unit, alpha=0.005)
        v_m = targets.mean()
        v_v = (targets - v_m).square().mean()
        self.v_mean.mul_(0.995).add_(v_m, alpha=0.005)
        self.v_var.mul_(0.995).add_(v_v, alpha=0.005)
        twin_gap = (pred.max(1).values - pred.min(1).values).mean()

        self.metrics[0].copy_(enc_loss)
        self.metrics[1].copy_(enc_rew_loss)
        self.metrics[2].copy_(enc_val_loss)
        self.metrics[3].copy_(crit_loss)
        self.metrics[4].copy_(pred.mean())
        self.metrics[5].copy_(targets.mean())
        self.metrics[6].copy_(twin_gap)
        self.metrics[7].copy_(td.mean())
        self.metrics[8].copy_((td >= self.args.huber_delta).float().mean())
        self.metrics[9].copy_(vlat_td)
        self.metrics[10].copy_(vlat_gap)
        self.metrics[11].copy_(vlat_twin)
        self.metrics[17].copy_(self.q_scale.clamp_min(1.0))
        self.metrics[18].copy_(critic_norm)

    @torch.no_grad()
    def _finish_actor(self, actor_q, kl_mean, log_nu_mean, pilat_mse, svg_q_gap, actor_norm):
        kl_err = ((kl_mean - self.args.target_kl) / self.args.target_kl).clamp(-1.0, 5.0)
        self.log_beta_kl.add_(self.args.dual_lr * kl_err).clamp_(math.log(1e-2), math.log(500.0))
        nu_err = (log_nu_mean - self.log_nu_target_buf).clamp(-2.0, 2.0)
        self.log_alpha_nu.add_(self.args.dual_lr * nu_err).clamp_(math.log(1e-3), math.log(200.0))
        self.metrics[12].copy_(actor_q)
        self.metrics[13].copy_(kl_mean)
        self.metrics[14].copy_(log_nu_mean)
        self.metrics[15].copy_(self.log_beta_kl.exp())
        self.metrics[16].copy_(self.log_alpha_nu.exp())
        self.metrics[19].copy_(actor_norm)
        self.metrics[20].copy_(pilat_mse)
        self.metrics[21].copy_(svg_q_gap)

    def _single_critic_step(self):
        uniforms = torch.rand(self.args.critic_batch_size, device=self.device)
        idx, obs, actions, next_obs, zs, next_zs, zsa, targets, v_targets, not_term = self.sample_critic_fn(uniforms)

        self.encoder_optimizer.zero_grad(set_to_none=False)
        enc_total, enc_dyn, enc_rew, enc_val = self.encoder_loss_fn(idx, obs, actions, next_obs)
        enc_total.backward()
        self.encoder_optimizer.step()

        self.critic_optimizer.zero_grad(set_to_none=False)
        crit_loss, td, pred = self.critic_loss_fn(obs, actions, zsa, zs, targets)
        crit_loss.backward()
        if self.args.critic_grad_clip > 0.0:
            critic_norm = nn.utils.clip_grad_norm_(self.critic_params, self.args.critic_grad_clip, foreach=True)
        else:
            critic_norm = nn.utils.get_total_norm([p.grad for p in self.critic_params if p.grad is not None], foreach=True)
        self.critic_optimizer.step()

        if self.vlat_optimizer is not None:
            self.vlat_optimizer.zero_grad(set_to_none=False)
            vlat_loss, vlat_td, vlat_gap, vlat_twin = self.vlat_loss_fn(next_zs, zsa, v_targets, not_term)
            vlat_loss.backward()
            if self.args.critic_grad_clip > 0.0:
                nn.utils.clip_grad_norm_(self.vlat_params, self.args.critic_grad_clip, foreach=True)
            self.vlat_optimizer.step()
        else:
            zero = torch.zeros((), device=self.device)
            vlat_td = vlat_gap = vlat_twin = zero

        self.finish_critic_fn(
            idx, enc_dyn, enc_rew, enc_val, crit_loss.detach(), td, targets, pred, vlat_td, vlat_gap, vlat_twin, critic_norm
        )

    def _single_actor_step(self):
        uniforms = torch.rand(self.args.actor_batch_size, device=self.device)
        obs, zs, old_a, old_b = self.sample_actor_fn(uniforms)

        self.actor_optimizer.zero_grad(set_to_none=False)
        loss, actor_q, kl_mean, log_nu_mean, svg_q_gap, target_mode = self.actor_loss_fn(obs, zs, old_a, old_b)
        loss.backward()
        actor_norm = nn.utils.clip_grad_norm_(self.actor_params, self.args.max_grad_norm, foreach=True)
        self.actor_optimizer.step()

        if self.pilat_optimizer is not None:
            self.pilat_optimizer.zero_grad(set_to_none=False)
            pilat_loss = self.pilat_loss_fn(zs, target_mode)
            pilat_loss.backward()
            nn.utils.clip_grad_norm_(self.pilat_params, self.args.max_grad_norm, foreach=True)
            self.pilat_optimizer.step()
            pilat_mse = pilat_loss.detach()
        else:
            pilat_mse = torch.zeros((), device=self.device)

        self.finish_actor_fn(actor_q, kl_mean, log_nu_mean, pilat_mse, svg_q_gap, actor_norm)

    def _block_step(self):
        pf = self.args.policy_freq
        for step_idx in range(self.args.critic_graph_block_size):
            self._single_critic_step()
            if (step_idx + 1) % pf == 0:
                self._single_actor_step()
            self.metrics_acc.add_(self.metrics)

    def capture(self):
        random_state = torch.cuda.get_rng_state(self.device)
        opts = [self.encoder_optimizer, self.critic_optimizer, self.actor_optimizer]
        if self.vlat_optimizer is not None:
            opts.append(self.vlat_optimizer)
        if self.pilat_optimizer is not None:
            opts.append(self.pilat_optimizer)
        graphs = capture_steps(
            [self._block_step],
            optimizers=opts,
            state_tensors=[
                self.buffer.raw_priority,
                self.buffer.eff_priority,
                self.q_scale,
                self.r_scale,
                self.v_mean,
                self.v_var,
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

    def svg_gradient_diagnostics(self, b_obs: torch.Tensor, b_zs: torch.Tensor):
        """Periodic diagnostic outside CUDA graph: cosine & RMS ratio of dQ_svg/da vs dQ_crit/da."""
        if self.args.svg_horizon <= 0:
            z = torch.zeros((), device=self.device)
            return z, z
        sub = min(256, b_obs.shape[0])
        obs_s = b_obs[:sub].detach()
        zs_s = b_zs[:sub].detach()
        with torch.no_grad():
            a, b = self.agent.policy(obs_s, zs_s)
            act0 = (2.0 * (a / (a + b)) - 1.0).clamp(-0.9999, 0.9999)
        act_c = act0.detach().clone().requires_grad_(True)
        q_c = self.wm_view.critic(obs_s, act_c, zs_s).mean(-1).sum()
        g_c = torch.autograd.grad(q_c, act_c)[0]

        act_s = act0.detach().clone().requires_grad_(True)
        z1_n = avg_l1_norm(self.wm_view.zsa(zs_s, act_s))
        q_s = self._compute_svg_q(z1_n).sum()
        g_s = torch.autograd.grad(q_s, act_s)[0]

        cos = F.cosine_similarity(g_c.flatten(), g_s.flatten(), dim=0)
        ratio = g_s.square().mean().sqrt() / g_c.square().mean().sqrt().clamp_min(1e-8)
        return cos.detach(), ratio.detach()


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("MB-SALE-Beta v6 requires CUDA")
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
    if args.svg_horizon not in (0, 1, 2):
        raise ValueError("svg_horizon must be 0, 1, or 2")
    if args.svg_horizon > 0 and args.encoder_horizon < 2:
        raise ValueError("svg_horizon > 0 requires encoder_horizon >= 2 (reward head trained)")
    if not (0.0 <= args.svg_weight <= 1.0):
        raise ValueError("svg_weight must lie in [0, 1]")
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
        agent = V6Agent(envs, args).to(device)
        buffer = MultiBatchTrajectoryRing(
            args.history_span, args.num_steps, args.num_envs, args.history_decay, agent.state_dim, agent.action_dim, device
        )
        trainer = V6MultiBatchTrainer(agent, buffer, args, device)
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
            cur_e_lr, cur_c_lr, cur_a_lr, cur_w_svg = trainer.set_schedules(global_step)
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
                with timer.span("diagnostics"):
                    s0 = buffer.last_slot * buffer.batch_size
                    e0 = s0 + buffer.batch_size
                    b_obs = trainer.cached_obs[s0:e0]
                    b_zs = trainer.cached_zs[s0:e0]
                    svg_cos, svg_rms_ratio = trainer.svg_gradient_diagnostics(b_obs, b_zs)
                    with torch.no_grad():
                        b_alpha = batch.fields["behavior_alpha"].reshape(buffer.batch_size, d)
                        b_beta = batch.fields["behavior_beta"].reshape(buffer.batch_size, d)
                        cur_alpha, cur_beta = agent.policy(b_obs, b_zs)
                        post_kl = exact_beta_kl_fp32(b_alpha, b_beta, cur_alpha, cur_beta).mean()
                        tot_conc = cur_alpha + cur_beta
                        phys_std = 2.0 * (cur_alpha * cur_beta / (tot_conc.square() * (tot_conc + 1.0))).sqrt()
                        mean_abs_action = (2.0 * (cur_alpha / tot_conc) - 1.0).abs().mean()
                        b_vals = trainer.wm_view.critic(b_obs, trainer.cached_actions[s0:e0], b_zs).mean(-1)
                        b_next_obs = trainer.cached_next_obs[s0:e0]
                        b_next_zs = agent.fixed_encoder.zs(b_next_obs)
                        na, nb = agent.policy(b_next_obs, b_next_zs)
                        mean_next_act = 2.0 * (na / (na + nb)) - 1.0
                        next_vals = trainer.wm_view.critic(b_next_obs, mean_next_act, b_next_zs).mean(-1)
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
                            "svg/grad_cos": svg_cos,
                            "svg/grad_rms_ratio": svg_rms_ratio,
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
                writer.add_scalar("svg/w_eff", cur_w_svg, global_step)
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
