# Q-SALE delight v1. Hold the rank-option double-Q critic and Fisher line search
# fixed. Compare pathwise ascent with leave-one-out policy gradients. Hypothesis:
# within-state comparisons reveal surprising gains without gating on trajectory noise.
# TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
import math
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
    exact_beta_kl_dimensions,
    lap_huber,
    make_gae_fn,
    make_training_env,
    normalized_gae_inputs,
    raw_transition_observations,
)
from cleanrl.ppo_continuous_action_q_sale_stream_v1 import PacedGraph
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import (
    HistoryCriticTrainer,
    RecencyLAPBuffer,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v2 import (
    Args as HistoryArgs,
    PolyakDistillActorTrainer,
    validate_args,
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
class Args(HistoryArgs):
    exp_name: str = Path(__file__).stem
    next_policy_samples: int = 2
    rank_credit: bool = False
    estimator: Literal["pathwise_fisher", "score_fisher", "delight_fisher"] = "pathwise_fisher"
    score_samples: int = 5
    delight_temperature: float = 1.0
    gate_scope: Literal["mean", "all"] = "mean"
    surprise: Literal["tail", "unit"] = "tail"


def rank_option(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two draws x batch x two twins. E[max Q] - max E[Q] for the two actions."""
    gaps = q[0] - q[1]
    left, right = gaps.unbind(-1)
    reversal = ((left > 0) & (right < 0)) | ((left < 0) & (right > 0))
    # The posterior-mean winner loses under one hypothesis by the smaller gap.
    regret = torch.minimum(left.abs(), right.abs())
    return torch.where(reversal, 0.5 * regret, 0.0), reversal


def beta_log_density(alpha, beta, x):
    """Per-dimension native Beta log density; differentiable in alpha and beta."""
    log_norm = torch.lgamma(alpha) + torch.lgamma(beta) - torch.lgamma(alpha + beta)
    return torch.xlogy(alpha - 1.0, x) + torch.xlogy(beta - 1.0, 1.0 - x) - log_norm


@torch.no_grad()
def beta_tail_surprisal(alpha, beta, native, cap):
    """-log P(l(A') >= l(a)), l = log pi(mode) - log pi(a), with l Gamma moment-matched.

    Calibrated: ~Exp(1) on-policy, invariant to action units and concentration.
    Copied from delight_gate v5.
    """
    alpha, beta, native = alpha.double(), beta.double(), native.double()
    concentration = alpha + beta
    mode = torch.where(
        concentration > 2.0 + 1e-9,
        (alpha - 1.0) / (concentration - 2.0).clamp_min(1e-9),
        torch.full_like(alpha, 0.5),
    )
    mode_log_density = beta_log_density(alpha, beta, mode)
    relative = (mode_log_density - beta_log_density(alpha, beta, native)).sum(-1).clamp_min(0.0)
    entropy = Beta(alpha, beta, validate_args=False).entropy()
    mean = (entropy + mode_log_density).sum(-1).clamp_min(1e-9)
    shared = torch.polygamma(1, concentration)
    variance = (
        (alpha - 1.0).square() * (torch.polygamma(1, alpha) - shared)
        + (beta - 1.0).square() * (torch.polygamma(1, beta) - shared)
        - 2.0 * (alpha - 1.0) * (beta - 1.0) * shared
    ).sum(-1).clamp_min(1e-18)
    shape, scale = mean.square() / variance, variance / mean
    tail = torch.special.gammaincc(shape, relative / scale)
    return (-tail.clamp_min(float(np.exp(-cap))).log()).float()


@torch.no_grad()
def score_cotangent(alpha, beta, native, twins, args):
    """Contract detached action values and Beta scores before actor backprop."""
    k = native.shape[0]
    q = twins.mean(-1)
    centered = q - q.mean(0, keepdim=True)
    # Subtract the other K-1 actions to avoid self-baseline attenuation.
    advantage = centered * (k / (k - 1))
    spread = (centered.square().mean() * (k / (k - 1))).sqrt().clamp_min(1e-8)
    total = alpha + beta
    psi = torch.digamma(total)
    da = native.log() + (psi - torch.digamma(alpha))
    db = torch.log1p(-native) + (psi - torch.digamma(beta))
    if args.estimator == "delight_fisher":
        surprise = (beta_tail_surprisal(alpha, beta, native, 12.0)
                    if args.surprise == "tail" else torch.ones_like(q))
        gate = torch.sigmoid(advantage * surprise / (args.delight_temperature * spread))
        weight = 2 * gate.unsqueeze(-1)
        if args.gate_scope == "mean":
            mean = alpha / total
            scale_score = mean * da + (1 - mean) * db
            da = scale_score + weight * (da - scale_score)
            db = scale_score + weight * (db - scale_score)
        else:
            da, db = weight * da, weight * db
    else:
        surprise, gate = torch.zeros_like(q), torch.full_like(q, 0.5)
    u = advantage.unsqueeze(-1)
    metrics = torch.stack((spread, gate.mean(), 2 * (gate - 0.5).abs().mean(), surprise.mean()))
    return (u * da).mean(0), (u * db).mean(0), metrics


def score_objective(agent, critic, policy_obs, critic_obs, zs, args):
    alpha, beta = agent.policy(policy_obs, zs)
    with torch.no_grad():
        draws = Beta(alpha, beta, validate_args=False).sample((args.score_samples,)).clamp(1e-6, 1 - 1e-6)
        k, batch, dim = draws.shape
        states = critic_obs.unsqueeze(0).expand(k, -1, -1).reshape(k * batch, -1)
        twins = critic(states, (2 * draws - 1).reshape(k * batch, dim)).view(k, batch, 2)
        da, db, metrics = score_cotangent(alpha, beta, draws, twins, args)
    return -(alpha * da + beta * db).sum(-1).mean(), metrics


class PacedActorTrainer(PolyakDistillActorTrainer):
    def __init__(self, agent, args, device):
        super().__init__(agent, args, device)
        if args.estimator != "pathwise_fisher":
            # The parent captures this objective and backward in one CUDA graph.
            def objective(policy_obs, critic_obs, native, old_logprobs, zs):
                return score_objective(agent, self.critic_view, policy_obs, critic_obs, zs, args)

            self.objective = objective


    def capture(self):
        super().capture()
        if torch.version.hip:
            self.graphs = [PacedGraph(graph) for graph in self.graphs]


class RankOptionTrainer(HistoryCriticTrainer):
    metric_names = HistoryCriticTrainer.metric_names + ("rank_reversal", "rank_option", "rank_option_after_clip")

    def capture(self):
        super().capture()
        if torch.version.hip:
            self.graph = PacedGraph(self.graph)
            if self.block_graph is not None:
                self.block_graph = PacedGraph(self.block_graph)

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
            q = agent.critic_target(repeated, physical, target_zsa, target_zs).view(draws, batch, 2)
            option, reversal = rank_option(q)
            base = q.amin(-1).mean(0)
            next_q = base + option if args.rank_credit else base
            if args.target_range:
                clipped = next_q.clamp(self.min_target, self.max_target)
                clip_fraction = (clipped != next_q).float().mean()
            else:
                clipped, clip_fraction = next_q, torch.zeros((), device=next_q.device)
            bounded_base = base.clamp(self.min_target, self.max_target) if args.target_range else base
            discount = args.gamma * (1 - terminations)
            targets = rewards + discount * clipped[:, None]
            stats = (clip_fraction, reversal.float().mean(), option.mean(), (discount * (clipped - bounded_base)[:, None]).mean())
            zs, zsa = self.cached_zs[indices], self.cached_zsa[indices]
        prediction = agent.critic(observations, actions, zsa, zs)
        td = (prediction - targets).abs()
        loss = lap_huber(td, args.min_priority)
        return loss, td.detach(), targets.detach(), prediction.detach(), stats

    def _finish(self, indices, encoder_loss, critic_loss, td, targets, prediction, stats, encoder_norm, critic_norm):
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
                stats[0],
                encoder_norm,
                critic_norm,
                *stats[1:],
            ))
        )
        self.metrics_accumulator.add_(self.metrics)

def main():
    args = validate_args(tyro.cli(Args))
    if args.score_samples < 2 or not math.isfinite(args.delight_temperature) or args.delight_temperature <= 0:
        raise ValueError("require at least two score samples and a finite positive temperature")
    if not args.critic_feature_cache or args.next_policy_samples != 2:
        raise ValueError("Rank option requires cached features and exactly two next-policy samples")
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
        trainer = RankOptionTrainer(agent, buffer, args, device)
        actor_trainer = PacedActorTrainer(agent, args, device)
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
            if actor_ready and args.estimator != "pathwise_fisher":
                # Metrics reset at each trust step. Report the final round.
                names = ("within_state_std", "gate_mean", "utilization", "surprisal_mean")
                for name, value in zip(names, actor_trainer.metrics_history[0].tolist()):
                    if not math.isfinite(value):
                        raise FloatingPointError(f"nonfinite delight metric {name}")
                    writer.add_scalar(f"delight/{name}", value, global_step)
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
