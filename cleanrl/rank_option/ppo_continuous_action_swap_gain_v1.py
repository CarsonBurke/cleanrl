# Swap gain v1. Estimate an accepted policy step's value from two unordered
# actions, integrating out which policy sampled which. Project future gains
# onto the last critic features for round two only. The Bellman critic stays
# extrinsic, so progress can never pay for an earlier progress estimate.
import math
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import tyro
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter

from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    ActorQView,
    Agent,
    TrackingObsNorm,
    ZsHostActor,
    canonical_observation_pairs,
    exact_beta_kl_dimensions,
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
    validate_args,
)
from cleanrl.rank_option.ppo_continuous_action_rank_option_v1 import PacedActorTrainer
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
    lp_horizon: float = 1.0
    critic_graph_block_size: int = 2


def swap_gain(q, log_ratio):
    """Conditional expectation of Q(new) - Q(old) given an unordered pair."""
    return (q[0] - q[1]) * torch.tanh(0.5 * (log_ratio[0] - log_ratio[1]))


def future_gain(gain, terminations, truncations, gamma, gae_fn):
    """Occupancy credit starts at the next state and stops at rollout or episode boundaries."""
    zeros = torch.zeros_like(gain)
    incoming = torch.cat((gain[1:], zeros[:1]))
    valid = (terminations == 0) & (truncations == 0)
    rewards = gamma * torch.where(valid, incoming, zeros)
    _, returns = gae_fn(rewards, zeros, terminations, truncations, zeros, gamma, 1.0)
    return returns


class ExtrinsicTrainer(HistoryCriticTrainer):
    def capture(self):
        super().capture()
        if torch.version.hip:
            self.graph = PacedGraph(self.graph)
            if self.block_graph is not None:
                self.block_graph = PacedGraph(self.block_graph)


class ProgressTrainer(PacedActorTrainer):
    def __init__(self, agent, args, device):
        super().__init__(agent, args, device)
        # Only propose steps with the projected heads. Validate each candidate
        # with the unmodified extrinsic twins and their usual paired draws.
        validate = ActorQView(agent)
        self.validation_q = graph_compile(validate.__call__) if args.compile else validate
        self.heads = []
        for name in ("q3.weight", "q6.weight"):
            weight = self.critic_view.parameters[name].clone()
            self.critic_view.parameters[name] = weight
            self.heads.append(weight)
        self.score_pair = graph_compile(self._score_pair) if args.compile else self._score_pair
        self.features = graph_compile(self._features) if args.compile else self._features

    def _score_pair(self, states, old_alpha, old_beta, new_alpha, new_beta):
        old = Beta(old_alpha, old_beta, validate_args=False)
        new = Beta(new_alpha, new_beta, validate_args=False)
        pair = torch.stack((new.sample(), old.sample())).clamp(1e-6, 1 - 1e-6)
        log_ratio = (new.log_prob(pair) - old.log_prob(pair)).sum(-1)
        q = self.agent.q_values(states.repeat(2, 1), 2 * pair.flatten(0, 1) - 1)
        return swap_gain(q.mean(-1).view(2, -1), log_ratio)

    def _features(self, states, native):
        actions = 2 * native - 1
        zs = self.agent.fixed_encoder.zs(states)
        zsa = self.agent.fixed_encoder.zsa(zs, actions)
        return self.agent.critic.features(states, actions, zsa, zs)

    @torch.no_grad()
    def project(self, states, native, returns):
        # Fit each readout with a free intercept (irrelevant to action gradients).
        # Ridge adds the mean squared feature value to each diagonal.
        x = self.features(states, native)
        x = x - x.mean(1, keepdim=True)
        y = (returns - returns.mean()).reshape(-1, 1)
        gram = x.transpose(1, 2) @ x
        diagonal = gram.diagonal(dim1=-2, dim2=-1)
        diagonal.add_(diagonal.mean(-1, keepdim=True) / x.size(1) + torch.finfo(x.dtype).eps)
        direction, info = torch.linalg.solve_ex(gram, x.transpose(1, 2) @ y)
        torch._assert_async((info == 0).all() & direction.isfinite().all(), "Invalid progress projection")
        direction = direction.squeeze(-1)
        for head, base, correction in zip(self.heads, self.agent.critic.head_weight, direction):
            head.copy_(base + self.args.lp_horizon * correction)
        return direction.norm(dim=-1).mean()


def main():
    args = validate_args(tyro.cli(Args))
    if args.num_rounds != 2 or args.num_envs % 2 or not args.critic_feature_cache:
        raise ValueError("Swap gain requires two rounds, even env count and cached features")
    if not math.isfinite(args.lp_horizon) or args.lp_horizon < 0:
        raise ValueError("lp_horizon must be finite and nonnegative")
    fold_args = validate_args(replace(args, num_envs=args.num_envs // 2))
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
        trainer = ExtrinsicTrainer(agent, buffer, args, device)
        actor_trainer = PacedActorTrainer(agent, fold_args, device)
        progress = ProgressTrainer(agent, args, device)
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
            progress_metrics = {}
            # Interleave environments to balance staggered phases, alternating
            # which half supplies the first policy update across rollouts.
            fit = slice(iteration % 2, None, 2)
            test = slice(1 - iteration % 2, None, 2)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True)
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                with timer.span("update"):
                    if actor_ready:
                        if rnd == 0:
                            current = actor_trainer
                            acc = current.train_rollout(
                                b_obs[fit], b_native[fit], b_logprobs[fit], shuffle_generator,
                                critic_observations=b_critic_obs[fit],
                                old_alpha=b_alpha[fit], old_beta=b_beta[fit],
                                encoder_version=trainer.target_version,
                            )
                            with torch.no_grad():
                                # Q is unchanged since the first policy step began.
                                new_alpha, new_beta = policy_statistics(b_obs[test].contiguous())
                                gain = progress.score_pair(
                                    b_critic_obs[test].contiguous(), b_alpha[test].contiguous(),
                                    b_beta[test].contiguous(), new_alpha, new_beta,
                                ).view(args.num_steps, -1)
                                credit = future_gain(
                                    gain, batch.terminations[:, test].contiguous(),
                                    batch.truncations[:, test].contiguous(), args.gamma, gae_fn,
                                ).clone()
                        else:
                            current = progress
                            with torch.no_grad():
                                norm = progress.project(
                                    b_critic_obs[test].contiguous(), b_native[test].contiguous(), credit
                                )
                                progress_metrics = {
                                    "lp/gain": gain.mean(), "lp/gain_std": gain.std(),
                                    "lp/credit_std": credit.std(), "lp/head_norm": norm,
                                }
                                r_alpha, r_beta = (x.clone() for x in policy_statistics(b_critic_obs))
                                r_logprobs = (
                                    Beta(r_alpha, r_beta, validate_args=False).log_prob(b_native) - agent.log_action_scale
                                ).sum(-1)
                            acc = current.train_rollout(
                                b_critic_obs, b_native, r_logprobs, shuffle_generator,
                                critic_observations=b_critic_obs, old_alpha=r_alpha, old_beta=r_beta,
                                encoder_version=trainer.target_version, skip_distill=True,
                            )
                        total_actor_updates += acc
                        r_kl = current.last_report.get("joint_kl", 0.0)
                        r_gain = current.last_report.get("estimated_q_gain", 0.0)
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
                    **progress_metrics,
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
            for name, value in progress.last_report.items():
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
