"""Per-Trajectory Weight-Sampled Per-Perceptron Actor with an Action-Visible Critic v2.

Changes from v1, each from benchmarks/pc_interp_v1:
- The critic sees the executed action, computed by the real actor, so it no longer has to rediscover the actor's Jacobian.
  Per-perceptron credit is d Q(x, a(x, du), [du]) / d du: exact chain rule through the known actor at finite noise, plus
  (critic_input="action_du") a direct term for what the action does not explain.
- One Q network. v1's V(x) = Q(x, 0) was never observed (typical |du| is 11 sigma from 0) and was off by 5 to 46 return units.
- critic_target="trajectory" bootstraps from the action this episode's weights really take. "fresh" averages antithetic
  actions of the live policy, as QSD does. Given the action, du carries no information about a "fresh" target.
- mu and sigma take one joint natural-gradient step on E[Q] under one KL budget per layer. v1's TD-surprisal bonus pushed
  every sigma to its cap in 1.6M steps regardless of curvature.

Hypothesis: with the actor's Jacobian given, du only has to explain persistent weight effects the action misses. If
"action_du" does not beat "action", per-perceptron critic inputs do not earn their cost.
"""

from __future__ import annotations

import math
import os
import random
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Literal

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import tyro
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from cleanrl.perceptron_critic.ppo_continuous_action_perceptron_critic_v1 import (
    CriticLearner,
    PerceptronActor,
    TrackingPooledObsNorm,
    TrajectoryReplayBuffer,
    TrajectoryWeightRolloutEngine,
    avg_l1_norm,
    collect_rollout,
    make_envs,
    save_checkpoint,
    solve_layer_natural_steps,
)
from cleanrl.shared.mujoco_env import make_rollout_step
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = False
    wandb_project_name: str = "cleanRL"
    wandb_entity: str | None = None
    capture_video: bool = False
    save_model: bool = False
    """save a checkpoint every checkpoint_interval iterations and at the end"""
    checkpoint_interval: int = 100

    env_id: str = "HalfCheetah-v4"
    total_timesteps: int = 8_000_000
    num_envs: int = 16
    num_steps: int = 512
    gamma: float = 0.99
    obs_clip: float = 10.0

    # Actor
    hidden_dim: int = 64
    init_sigma_hidden: float = 0.25
    init_sigma_out: float = 0.50
    min_sigma: float = 0.01
    """numerical floor: activation KL scales as 1 / sigma^2"""
    antithetic_episodes: bool = True
    actor_eval_pairs: int = 4
    """antithetic du pairs per state for the credit estimate"""
    ls_pairs: int = 2
    """antithetic du pairs per state for the line search"""
    actor_kl_target: float = 0.03
    """KL budget per iteration, split equally over the 3 layers and shared by mu and sigma"""
    layer_damp_rel: float = 1e-3

    # Critic
    critic_input: Literal["action", "action_du"] = "action_du"
    critic_target: Literal["trajectory", "fresh"] = "trajectory"
    history_span: int = 8
    lap_alpha: float = 0.4
    lap_min_priority: float = 1.0
    zs_dim: int = 256
    zsu_dim: int = 256
    critic_hidden_dim: int = 256
    critic_lr: float = 3e-4
    critic_batch_size: int = 256
    critic_updates: int = 512
    """critic minibatches per rollout (each transition is replayed 16 times, as in QSD)"""
    critic_max_grad_norm: float = 10.0
    aux_zs_coef: float = 1.0
    target_tau: float = 0.005
    hard_update_every: int = 0
    use_q_clamp: bool = True
    td_ema_decay: float = 0.99

    # Execution
    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "reduce-overhead"
    capture_update: bool = True
    non_blocking_transfers: bool = False
    staggered_starts: bool = True
    log_interval: int = 10

    batch_size: int = 0
    num_iterations: int = 0


def actor_forward(x: torch.Tensor, delta_u: torch.Tensor, mus: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Action in [-1, 1] of the mean network under local pre-activation perturbations. Differentiable in delta_u."""
    h_dim = mus[0].shape[0]
    h = F.pad(x, (0, 1), value=1.0)
    h = F.pad(torch.tanh(F.linear(h, mus[0]) + delta_u[:, :h_dim]), (0, 1), value=1.0)
    h = F.pad(torch.tanh(F.linear(h, mus[1]) + delta_u[:, h_dim : 2 * h_dim]), (0, 1), value=1.0)
    return torch.tanh(F.linear(h, mus[2]) + delta_u[:, 2 * h_dim :])


def mean_noise_scale(x: torch.Tensor, mus: tuple[torch.Tensor, ...], sigma: torch.Tensor) -> torch.Tensor:
    """Std of delta_u on x: sigma_i times the RMS of the layer's inputs under the mean network."""
    h_dim = mus[0].shape[0]
    h0 = F.pad(x, (0, 1), value=1.0)
    h1 = F.pad(torch.tanh(F.linear(h0, mus[0])), (0, 1), value=1.0)
    h2 = F.pad(torch.tanh(F.linear(h1, mus[1])), (0, 1), value=1.0)
    rms = [h.square().mean(-1, keepdim=True).sqrt() for h in (h0, h1, h2)]
    r = torch.cat([rms[0].expand(-1, h_dim), rms[1].expand(-1, h_dim), rms[2].expand(-1, mus[2].shape[0])], -1)
    return (r * sigma).clamp_min(1e-3)


class ActionVisibleCritic(nn.Module):
    """TD7-style Q(x, a) or Q(x, a, du / scale) with a next-state latent prediction loss."""

    def __init__(self, obs_dim: int, act_dim: int, num_perceptrons: int, critic_input: str, zs_dim: int = 256, zsu_dim: int = 256, hidden_dim: int = 256):
        super().__init__()
        self.sees_du = critic_input == "action_du"
        ctrl_dim = act_dim + num_perceptrons * self.sees_du
        self.zs1 = nn.Linear(obs_dim, zs_dim)
        self.zs2 = nn.Linear(zs_dim, zs_dim)
        self.zs3 = nn.Linear(zs_dim, zs_dim)
        self.zsu1 = nn.Linear(zs_dim + ctrl_dim, zsu_dim)
        self.zsu2 = nn.Linear(zsu_dim, zsu_dim)
        self.next_zs = nn.Linear(zsu_dim, zs_dim)
        self.q1 = nn.Linear(obs_dim + ctrl_dim, hidden_dim)
        self.q2 = nn.Linear(hidden_dim + zsu_dim + zs_dim, hidden_dim)
        self.q3 = nn.Linear(hidden_dim, hidden_dim)
        self.q4 = nn.Linear(hidden_dim, 1)

    def encode_state(self, x: torch.Tensor) -> torch.Tensor:
        return avg_l1_norm(self.zs3(F.elu(self.zs2(F.elu(self.zs1(x))))))

    def forward(self, x: torch.Tensor, action: torch.Tensor, delta_u_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return Q and the predicted next-state latent."""
        ctrl = torch.cat([action, delta_u_norm], -1) if self.sees_du else action
        z_s = self.encode_state(x)
        z_su = avg_l1_norm(self.zsu2(F.elu(self.zsu1(torch.cat([z_s, ctrl], -1)))))
        h = avg_l1_norm(self.q1(torch.cat([x, ctrl], -1)))
        h = F.elu(self.q3(F.elu(self.q2(torch.cat([h, z_su, z_s], -1)))))
        return self.q4(h).squeeze(-1), self.next_zs(z_su)


class ActionVisibleLearner(CriticLearner):
    """v1's captured TD(0) trainer with an action-visible loss. Noise for fresh targets is a graph input."""

    metric_names = ("critic/td_loss", "critic/zs_next_loss", "critic/q_mean", "critic/q_std", "critic/target_mean")

    def _build_loss_fn(self):
        critic, target, args = self.critic, self.critic_target, self.args
        mean, std, sigma = self._iter_obs_mean, self._iter_obs_std, self._iter_sigma
        mus = (self._iter_mu_1, self._iter_mu_2, self._iter_mu_3)
        min_q, max_q = self.min_q, self.max_q
        out = slice(2 * self.hidden_dim, self.num_perceptrons)
        fresh = args.critic_target == "fresh"

        def local(raw_obs, u):
            return PerceptronActor.compute_local_perturbations_from_weights(
                raw_obs, u, mean, std, *mus, sigma, self.hidden_dim, self.act_dim, self.obs_clip
            )

        def loss_fn(raw_obs, raw_next, u_exec, u_next, rew, term, trunc, xi):
            with torch.no_grad():
                x, _, _, du_norm = local(raw_obs, u_exec)
                x_next, _, _, du_next_norm = local(raw_next, u_next)
                if fresh:
                    scale = mean_noise_scale(x_next, mus, sigma)
                    q_next = 0.5 * sum(target(x_next, actor_forward(x_next, scale * z, mus), z)[0] for z in (xi, -xi))
                else:
                    q_next = target(x_next, torch.tanh(u_next[:, out]), du_next_norm)[0]
                if args.use_q_clamp:
                    q_next = q_next.clamp(min_q, max_q)
                y = rew + args.gamma * (1.0 - term) * q_next
                z_next = critic.encode_state(x_next)
            q, z_hat = critic(x, torch.tanh(u_exec[:, out]), du_norm)
            td_loss = F.huber_loss(q, y, delta=args.lap_min_priority)
            zs_loss = F.mse_loss(z_hat, z_next)
            err = (y - q).detach()
            metrics = torch.stack((td_loss, zs_loss, q.mean(), q.std(), y.mean())).detach()
            return td_loss + args.aux_zs_coef * zs_loss, (err.abs(), y.min(), y.max(), err.square().mean(), metrics)

        return loss_fn

    def train_iteration(self, replay, actor, obs_mean, obs_std, num_updates=None) -> dict[str, torch.Tensor]:
        updates = self.args.critic_updates if num_updates is None else int(num_updates)
        self._stage_iteration_state(actor, obs_mean, obs_std)
        total = torch.zeros(len(self.metric_names) + 1, device=self.device)
        for _ in range(updates):
            idx = replay.sample_indices(self.args.critic_batch_size)
            xi = torch.randn(self.args.critic_batch_size, self.num_perceptrons, device=self.device)
            abs_td, metrics, grad_norm = self.step((*replay.gather(idx), xi))
            replay.update_priorities(idx, abs_td)
            total += torch.cat([metrics, grad_norm.detach().view(1)])
        total /= max(1, updates)
        return dict(zip((*self.metric_names, "critic/grad_norm"), total.unbind())) | {"critic/td_rms": self.sigma_td}


def perceptron_credit(actor: PerceptronActor, critic: ActionVisibleCritic, x: torch.Tensor, pairs: int):
    """Return E_xi[dQ/d du] (N, M), dE[Q]/d log sigma (M,), the direct (not via the action) credit and the mean pass."""
    mus = tuple(m.detach() for m in actor.mus)
    cache = actor.forward_mean_detached(x)
    scale = cache["scale_u"]
    credit, direct, g_log_sigma = torch.zeros_like(scale), torch.zeros_like(scale), torch.zeros_like(scale[0])
    for z in torch.randn(pairs, *scale.shape, device=x.device):
        for xi in (z, -z):
            du = (scale * xi).requires_grad_()
            action = actor_forward(x, du, mus)
            q = critic(x, action, du / scale)[0].sum()
            g_action, g_direct = torch.autograd.grad(q, (action, du), retain_graph=True, allow_unused=True) if critic.sees_du else (None, None)
            g = torch.autograd.grad(q, du)[0]
            credit += g
            g_log_sigma += (g * du.detach()).mean(0)
            if g_direct is not None:
                # du reaches Q through the action and directly: subtract the action path to isolate the direct one.
                du2 = (scale * xi).requires_grad_()
                direct += g - torch.autograd.grad(actor_forward(x, du2, mus), du2, g_action)[0]
    n = 2 * pairs
    return credit / n, g_log_sigma / n, direct / n, cache


def joint_natural_step(actor: PerceptronActor, credit: torch.Tensor, g_log_sigma: torch.Tensor, cache: dict, args: Args):
    """Natural gradient of E[Q] in (mu, log sigma), each layer scaled to its own share of the activation-KL budget."""
    d_mu, eta_mu, _, kl_mu = solve_layer_natural_steps(
        cache["h_augs"], credit, cache["var_u"], actor.layer_slices, r_layers=cache["r_layers"], sigma=cache["sigma"],
        actor_kl_target=args.actor_kl_target, layer_damp_rel=args.layer_damp_rel,
    )
    d_log_sigma = 0.5 * g_log_sigma.double()  # the KL's Hessian in log sigma is 2
    budget = args.actor_kl_target / 3.0
    steps, step_log_sigma = [], torch.zeros_like(d_log_sigma)
    for sl, d, kl in zip(actor.layer_slices, d_mu, kl_mu):
        eta = (budget / (kl + d_log_sigma[sl].square().sum()).clamp_min(1e-18)).sqrt()
        steps.append((eta * d).float())
        step_log_sigma[sl] = eta * d_log_sigma[sl]
    return steps, step_log_sigma.float()


def actor_update(actor: PerceptronActor, critic: ActionVisibleCritic, x: torch.Tensor, args: Args) -> dict[str, torch.Tensor]:
    """One joint (mu, log sigma) step, halved until the critic's common-noise estimate of E[Q] improves."""
    critic.requires_grad_(False)
    credit, g_log_sigma, direct, cache = perceptron_credit(actor, critic, x, args.actor_eval_pairs)
    with torch.no_grad():
        steps, d_log_sigma = joint_natural_step(actor, credit, g_log_sigma, cache, args)
        noise = torch.randn(args.ls_pairs, x.shape[0], actor.num_perceptrons, device=x.device)
        mu_old, log_sigma_old = [m.detach().clone() for m in actor.mus], actor.log_sigma.detach().clone()

        def policy(alpha):
            log_sigma = (log_sigma_old + alpha * d_log_sigma).clamp_min(math.log(args.min_sigma))
            return tuple(m + alpha * d for m, d in zip(mu_old, steps)), log_sigma

        def value(alpha):
            mus, log_sigma = policy(alpha)
            scale = mean_noise_scale(x, mus, log_sigma.exp())
            return sum(critic(x, actor_forward(x, scale * s * z, mus), s * z)[0].mean() for z in noise for s in (1, -1)) / (2 * len(noise))

        base, accepted, gain = value(0.0), 0.0, torch.zeros((), device=x.device)
        for alpha in (1.0, 0.5, 0.25, 0.125):
            gain_alpha = value(alpha) - base
            if float(gain_alpha) > 0.0:
                accepted, gain = alpha, gain_alpha
                break
        mus, log_sigma = policy(accepted)
        for param, m in zip(actor.mus, mus):
            param.copy_(m)
        actor.log_sigma.copy_(log_sigma)
        metrics = {"policy/q_gain": gain, "policy/step_scale": torch.tensor(accepted, device=x.device)}
        for i, sl in enumerate(actor.layer_slices, 1):
            metrics[f"policy/sigma_l{i}"] = log_sigma[sl].exp().mean()
            metrics[f"credit/norm_l{i}"] = credit[:, sl].norm(dim=-1).mean()
            if critic.sees_du:
                metrics[f"credit/direct_share_l{i}"] = direct[:, sl].norm() / (direct[:, sl].norm() + (credit - direct)[:, sl].norm())
    critic.requires_grad_(True)
    return metrics


@torch.no_grad()
def compute_prefit_ev(critic, actor, batch, obs_mean, obs_std, gamma, gae_fn) -> tuple[torch.Tensor, torch.Tensor]:
    """Explained variance of the critic's own lambda-returns on the fresh rollout, and the executed action std."""
    shape = batch.rewards.shape
    q = []
    for obs, u in (("raw_obs", "u_exec"), ("raw_next", "u_next")):
        u = batch.fields[u].flatten(0, 1)
        x, _, _, du_norm = actor.compute_local_perturbations(batch.fields[obs].flatten(0, 1), u, obs_mean, obs_std)
        q.append(critic(x, torch.tanh(u[:, actor.layer_slices[2]]), du_norm)[0].view(shape))
    _, returns = gae_fn(batch.rewards, q[0], batch.terminations, batch.truncations, q[1], gamma, 0.95)
    action = torch.tanh(batch.fields["u_exec"][..., actor.layer_slices[2]])
    return explained_variance(q[0].flatten(), returns.flatten()), action.std(dim=(0, 1)).mean()


def main(args: Args | None = None) -> None:
    if args is None:
        args = tyro.cli(Args)
    args.batch_size = int(args.num_envs * args.num_steps)
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"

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

    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join(f"|{key}|{value}|" for key, value in vars(args).items())),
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

    resources = ExitStack()
    try:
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
        critic = ActionVisibleCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            num_perceptrons=actor.num_perceptrons,
            critic_input=args.critic_input,
            zs_dim=args.zs_dim,
            zsu_dim=args.zsu_dim,
            hidden_dim=args.critic_hidden_dim,
        ).to(device)
        learner = ActionVisibleLearner(critic, actor, args, device)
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
            lap_alpha=args.lap_alpha,
            lap_min_priority=args.lap_min_priority,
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

        for iteration in range(1, args.num_iterations + 1):
            # Freeze one stationary pooled obs frame for the entire rollout + this iter's updates.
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

            # Pre-fit EV on the fresh rollout BEFORE running this iteration's critic updates
            with timer.span("diagnostics", use_cuda=True):
                prefit_ev, action_std = compute_prefit_ev(learner.critic, actor, batch, obs_mean_t, obs_std_t, args.gamma, gae_fn)

            # Insert fresh rollout into the GPU recency/LAP replay buffer
            with timer.span("rollout", use_cuda=True):
                replay.add_rollout(
                    batch.fields["raw_obs"],
                    batch.fields["raw_next"],
                    batch.fields["u_exec"],
                    batch.fields["u_next"],
                    batch.rewards,
                    batch.terminations,
                    batch.truncations,
                )

            with timer.span("critic", use_cuda=True):
                critic_metrics = learner.train_iteration(replay, actor, obs_mean_t, obs_std_t)

            with timer.span("update", use_cuda=True):
                x = ((batch.fields["raw_obs"].flatten(0, 1) - obs_mean_t) / obs_std_t).clamp(-args.obs_clip, args.obs_clip)
                policy_metrics = actor_update(actor, learner.critic, x, args)
                rollout_engine.sync_from_actor(actor, recompute_weights=True)

            # Update pooled obs stats AFTER updates so rollout k had 100% exact obs-frame parity,
            # merging both transition finals (raw_obs_collector) and post-reset initial states s_0.
            obs_norm.update_raw(raw_obs_collector)
            if reset_obs_list:
                obs_norm.update_raw(np.concatenate(reset_obs_list, axis=0))

            # Single-sync metric gathering & logging
            all_device_metrics = {
                **critic_metrics,
                **policy_metrics,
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
                    f"td={logged['critic/td_rms']:6.2f} ev={logged['critic/prefit_ev']:5.2f} q={logged['critic/q_mean']:7.1f} "
                    f"sig=({logged['policy/sigma_l1']:.3f},{logged['policy/sigma_l2']:.3f},{logged['policy/sigma_l3']:.3f}) "
                    f"astd={logged['policy/action_std']:.3f} dq={logged['policy/q_gain']:+.3f}x{logged['policy/step_scale']:.2f}",
                    flush=True,
                )
            if args.save_model and iteration % args.checkpoint_interval == 0:
                save_checkpoint(f"runs/{run_name}/iter{iteration:04d}.pt", actor, learner, obs_norm, global_step, args)

        if args.save_model:
            model_path = f"runs/{run_name}/{args.exp_name}.cleanrl_model"
            save_checkpoint(model_path, actor, learner, obs_norm, global_step, args)
            print(f"model saved to {model_path}", flush=True)
        writer.close()
    finally:
        resources.close()


if __name__ == "__main__":
    main()
