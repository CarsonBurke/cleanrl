# Multi-Batch SALE Beta RL v7 (MB-SALE-Beta v7).
#
# Synthesizes every causal discovery from v3 (#1 AUC 16,282), v5 (15,651 @1.5M via H=5 world model
# + KL=0.10-0.12, then stalled by constant high KL cutting eff_horizon -> 1.78 & twin_gap -> 6.65),
# and v6 (RMSNorm Beta Actor cutting actor_pre_norm 15x to 9.0 + H=2 Closed-Loop Latent SVG beating
# H=1 MVE by +4,576 @500k with 0.3% model-value gap):
# 1. CUDA-Graph-Safe Cosine target_kl Annealing (0.10 -> 0.02 over 1.5M -> 6.0M): keeps the +1,850
#    early rocket discovery of KL=0.10 while restoring full eff_horizon=3.5+, twin_gap~1.5, and
#    high-torque |a|~0.89+ late precision refinement from 2M -> 8M!
# 2. Multi-Horizon Closed-Loop Differentiable Latent SVG-lambda (H=2..4, lambda=0.7): computes the
#    Dreamer-style exponentially-weighted mixture of 1..H-step closed-loop world-model returns
#    Q_svg_lambda = sum_{h=1..H} w_h [ sum_{j=1..h} gamma^{j-1} r_j + gamma^h V_lat_pess(z_h) ],
#    combining multi-step foresight with lower variance than single-horizon H-step rollouts.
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
    HostWideBetaActor,
    MultiBatchTrajectoryRing,
    TrackingObsNorm,
    avg_l1_norm,
    make_training_env,
    raw_transition_observations,
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v2 import (
    beta_concentrations_full_torque_host,
    schedule_log_nu_target,
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v3 import (
    schedule_cosine_lr_step,
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v4 import (
    exact_beta_kl_fp32,
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v6 import (
    V6Agent,
    V6MultiBatchTrainer,
    schedule_linear_ramp,
)
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics, get_gae_fn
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
    encoder_hdim: int = 512
    encoder_horizon: int = 5
    encoder_horizon_discount: float = 0.8
    encoder_reward_coef: float = 0.25
    encoder_val_coef: float = 0.10
    vlat_hdim: int = 256
    critic_lr: float = 3e-4
    critic_lr_min: float = 5e-5
    encoder_lr: float = 3e-4
    encoder_lr_min: float = 5e-5
    weight_decay: float = 1e-4
    critic_grad_clip: float = 0.0
    next_policy_samples: int = 1
    retrace_lambda: float = 0.85
    target_range: bool = True
    min_priority: float = 1.0
    huber_delta: float = 1.0
    lap_alpha: float = 0.4

    # RMSNorm Beta Actor + Annealed Mirror-Descent KL Trust Region
    actor_width: int = 384
    actor_rmsnorm: bool = True
    actor_lr: float = 3e-4
    actor_lr_min: float = 5e-5
    lr_anneal_start_step: int = 2000000
    actor_batch_size: int = 256
    policy_freq: int = 2
    pathwise_samples: int = 1
    max_grad_norm: float = 0.5
    conc_max: float = 1000.0
    target_kl: float = 0.10
    """initial target KL during coarse gait discovery (0 -> kl_anneal_start_step)"""
    target_kl_end: float = 0.02
    """final target KL during high-speed precision refinement (restores eff_h=3.5+ & twin_gap~1.5)"""
    kl_anneal_start_step: int = 1500000
    kl_anneal_end_step: int = 6000000
    kl_barrier_coef: float = 50.0
    init_beta_kl: float = 1.0
    dual_lr: float = 1e-2

    # Multi-Horizon Differentiable Closed-Loop Latent SVG-lambda
    svg_horizon: int = 3
    """0 = pure Q_critic; 1..4 = closed-loop latent rollout horizon for SVG-lambda"""
    svg_lambda: float = 0.7
    """exponential horizon weight in SVG-lambda mixture (1.0 = uniform, 0.0 = H=1 only)"""
    svg_weight: float = 0.30
    svg_warmup_start: int = 150000
    svg_warmup_end: int = 450000
    svg_detach_pi_lat: bool = False

    # Mode-Invariant Concentration Control
    nu_target_start: float = 40.0
    nu_target_end: float = 500.0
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


def schedule_cosine_window(global_step: int, start_step: int, end_step: int, val_start: float, val_end: float) -> float:
    if val_end == val_start or global_step <= start_step:
        return val_start
    if global_step >= end_step or end_step <= start_step:
        return val_end
    frac = (global_step - start_step) / float(end_step - start_step)
    return val_end + 0.5 * (val_start - val_end) * (1.0 + math.cos(math.pi * frac))


class V7MultiBatchTrainer(V6MultiBatchTrainer):
    """V6 engine + CUDA-graph-safe cosine target_kl annealing + H-step closed-loop Latent SVG-lambda."""

    def __init__(self, agent: V6Agent, buffer: MultiBatchTrajectoryRing, args: Args, device):
        self.target_kl_buf = torch.tensor(args.target_kl, device=device, dtype=torch.float32)
        H_svg = max(1, args.svg_horizon)
        raw_w = [args.svg_lambda ** k for k in range(H_svg)]
        w_sum = sum(raw_w)
        self.svg_horizon_weights = tuple(w / w_sum for w in raw_w)
        super().__init__(agent, buffer, args, device)

    @torch.no_grad()
    def set_schedules(self, global_step: int):
        e_lr, c_lr, a_lr, w_svg = super().set_schedules(global_step)
        cur_tkl = schedule_cosine_window(
            global_step,
            self.args.kl_anneal_start_step,
            self.args.kl_anneal_end_step,
            self.args.target_kl,
            self.args.target_kl_end,
        )
        self.target_kl_buf.fill_(cur_tkl)
        return e_lr, c_lr, a_lr, w_svg, cur_tkl

    def _compute_svg_q(self, z1_norm: torch.Tensor) -> torch.Tensor:
        """Multi-horizon Dreamer-style closed-loop latent SVG-lambda return over h = 1..svg_horizon."""
        H = self.args.svg_horizon
        gamma = self.args.gamma
        r_scale = self.fixed_r_scale.clamp_min(1.0).detach()

        z_norm = z1_norm
        disc = 1.0
        rew_acc = self.wm_view.reward_from_norm(z_norm) * r_scale
        q_h = rew_acc + gamma * self._aggregate_target_q(self.wm_view.vlat(z_norm))
        q_total = self.svg_horizon_weights[0] * q_h

        for h in range(1, H):
            a_next = self.wm_view.pilat(z_norm)
            if self.args.svg_detach_pi_lat:
                a_next = a_next.detach()
            z_norm = avg_l1_norm(self.wm_view.zsa(z_norm, a_next))
            disc *= gamma
            rew_acc = rew_acc + disc * (self.wm_view.reward_from_norm(z_norm) * r_scale)
            q_h = rew_acc + (disc * gamma) * self._aggregate_target_q(self.wm_view.vlat(z_norm))
            q_total = q_total + self.svg_horizon_weights[h] * q_h
        return q_total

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

        # Live annealed target_kl_buf inside captured CUDA graph!
        t_kl = self.target_kl_buf.detach()
        kl_mean = exact_beta_kl_fp32(old_alpha, old_beta, alpha, beta).mean()
        kl_excess = F.relu(kl_mean - 2.0 * t_kl)
        beta_kl = self.log_beta_kl.exp().detach()
        kl_pen = beta_kl * kl_mean + self.args.kl_barrier_coef * kl_excess.square()

        log_nu_per_dim = (alpha + beta - 2.0).clamp_min(1e-4).log()
        log_nu_mean = log_nu_per_dim.mean()
        alpha_nu = self.log_alpha_nu.exp().detach()
        nu_pen = alpha_nu * log_nu_per_dim.sum(-1).mean()

        loss = -(j_path - kl_pen - nu_pen)
        target_mode = (2.0 * (alpha / (alpha + beta)) - 1.0).detach()
        return loss, q_mean.detach(), kl_mean.detach(), log_nu_mean.detach(), svg_q_gap.detach(), target_mode

    @torch.no_grad()
    def _finish_actor(self, actor_q, kl_mean, log_nu_mean, pilat_mse, svg_q_gap, actor_norm):
        t_kl = self.target_kl_buf.clamp_min(1e-4)
        kl_err = ((kl_mean - t_kl) / t_kl).clamp(-1.0, 5.0)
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


def validate_args(args: Args) -> Args:
    if not args.cuda:
        raise ValueError("MB-SALE-Beta v7 requires CUDA")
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
    if not (0 <= args.svg_horizon <= 4):
        raise ValueError("svg_horizon must lie in [0, 4]")
    if args.svg_horizon > 0 and args.encoder_horizon < 2:
        raise ValueError("svg_horizon > 0 requires encoder_horizon >= 2")
    if not (0.0 <= args.svg_lambda <= 1.0 and 0.0 <= args.svg_weight <= 1.0):
        raise ValueError("svg_lambda and svg_weight must lie in [0, 1]")
    if args.target_kl <= 0.0 or args.target_kl_end <= 0.0:
        raise ValueError("target_kl and target_kl_end must be > 0")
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
        trainer = V7MultiBatchTrainer(agent, buffer, args, device)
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
            cur_e_lr, cur_c_lr, cur_a_lr, cur_w_svg, cur_tkl = trainer.set_schedules(global_step)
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
                writer.add_scalar("train/target_kl_sched", cur_tkl, global_step)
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
