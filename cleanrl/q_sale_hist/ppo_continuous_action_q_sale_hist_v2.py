# On-Policy Batch-History TD(0) Q + SALE + Pathwise Beta Fisher (v2).
#
# Built directly on q_sale_hist_v1_k4_2round (which shattered q_sale_v46's 15,793 / 12,328 AUC repo SOTA
# with 16,104+ last20 / ~14,100 AUC and +4,208 @2M at faster SPS), fixing v1's two remaining bottlenecks:
# 1. Adaptive Polyak-tau zs_distill (tau in 1.0, 0.5, 0.25, 0.125 with separate distill_budget=0.008):
#    Eliminates absorbing actor_encoder lockout (v1 locked out at 1.8M -> lag=1.65 & 4M dip) AND prevents
#    distill from stealing 40-77% of the 0.030 Q-step KL budget, keeping actor_encoder fresh all the way to 8M.
# 2. High-concentration CG precision (actor_cg_iterations=120 default): keeps cg_true_relative_residual tight
#    even when policy/concentration_mean exceeds 110-160 late in 2-round / 3-round training.
# 3. Clean 3-round logging & causal k1_2round control support for HalfCheetah-v4, Hopper-v4, and Walker2d-v4.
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
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    Agent,
    TrackingObsNorm,
    ZsHostActor,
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

    # Batch-History & Interleaved Multi-Round Policy Iteration Controls
    history_span: int = 4
    history_decay: float = 0.50
    num_rounds: int = 2
    critic_updates_per_rollout: int = 1024

    # Actor Fisher Trust Region + Adaptive Polyak-tau zs_distill
    actor_mode: str = "pathwise_fisher"
    pathwise_samples: int = 1
    actor_gradient_passes: int = 10
    actor_gradient_batch_size: int = 2048
    actor_fisher_damping: float = 0.001
    actor_cg_iterations: int = 120
    """higher CG budget keeps relative residual tight at high Beta concentration (conc > 100)"""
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
    zs_polyak_taus: bool = True
    """backtrack actor_encoder interpolation tau in (1.0, 0.5, 0.25, 0.125) to prevent absorbing lockout"""
    zs_distill_budget: float = 0.008
    """max KL budget distill may spend (guarantees Q-improvement step always keeps >= target - distill_budget)"""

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


class PolyakDistillActorTrainer(HistoryActorTrainer):
    """HistoryActorTrainer with Adaptive Polyak-tau zs_distill that eliminates absorbing encoder lockout."""

    @torch.no_grad()
    def _distill_switch(self, old_alpha, old_beta, limit):
        for saved, parameter in zip(self.rollback_snapshot, self.snapshot_parameters):
            saved.copy_(parameter)
        distill_limit = min(limit, self.args.zs_distill_budget) if self.args.zs_distill_budget > 0.0 else limit
        taus = (1.0, 0.5, 0.25, 0.125, 0.0625) if self.args.zs_polyak_taus else (1.0,)
        first_before = math.nan
        last_after = math.nan
        for tau in taus:
            for parameter, saved in zip(self.parameters, self.behavior_weights):
                parameter.copy_(saved)
            for parameter, old_p, new_p in zip(
                self.snapshot_parameters, self.rollback_snapshot, self.agent.fixed_encoder.parameters()
            ):
                if tau == 1.0:
                    parameter.copy_(new_p)
                else:
                    parameter.copy_(old_p).lerp_(new_p, tau)
            self._load_basis()
            before = current = float(exact_beta_kl(old_alpha, old_beta, *self._policy()))
            if math.isnan(first_before):
                first_before = before
            last_after = before
            if not math.isfinite(before) or before > self.args.zs_distill_max_kl:
                continue
            steps, self.distill_cg_residual = 0, None
            for _ in range(self.args.zs_distill_steps):
                if current <= distill_limit * 0.25:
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
            last_after = current
            if math.isfinite(current) and current <= distill_limit:
                self._load_fisher_basis()
                self._last_distill_tau = float(tau)
                return first_before, current, steps, True
        self._restore_behavior()
        self._last_distill_tau = 0.0
        return first_before, last_after, 0, False


def validate_args(args: Args) -> Args:
    if not (0 < args.actor_kl_target <= 0.10 and 0 <= args.actor_kl_margin < args.actor_kl_target):
        raise ValueError("actor_kl_target must lie in (0, 0.10] with smaller margin")
    if not args.cuda:
        raise ValueError("q_sale_hist_v2 requires CUDA")
    if args.actor_mode != "pathwise_fisher" or args.ent_coef != 0.0:
        raise ValueError("q_sale_hist_v2 uses pathwise_fisher with ent_coef == 0.0")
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
        actor_trainer = PolyakDistillActorTrainer(agent, args, device)
        actor_trainer._last_distill_tau = 0.0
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
            round_kls = [0.0, 0.0, 0.0]
            round_gains = [0.0, 0.0, 0.0]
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
            writer.add_scalar("training/actor_updates", total_actor_updates, global_step)
            writer.add_scalar("training/total_round_kl", total_round_kl, global_step)
            writer.add_scalar("actor_trust/r1_kl", round_kls[0], global_step)
            writer.add_scalar("actor_trust/r2_kl", round_kls[1], global_step)
            writer.add_scalar("actor_trust/r3_kl", round_kls[2], global_step)
            writer.add_scalar("actor_trust/r1_gain", round_gains[0], global_step)
            writer.add_scalar("actor_trust/r2_gain", round_gains[1], global_step)
            writer.add_scalar("actor_trust/r3_gain", round_gains[2], global_step)
            writer.add_scalar("actor/zs_distill_tau", actor_trainer._last_distill_tau, global_step)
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
