# Fast on-policy Q-SALE v2. Keep 16 Q stages but amortize them over larger
# minibatches, with fewer optimizer steps. Use a smaller Fisher solve and
# retain full-rollout KL checks. Hide local fits under native collection.
# TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
import math
import os
import random
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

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
    make_gae_fn,
    make_training_env,
    normalize_rows,
    normalized_gae_inputs,
    raw_transition_observations,
)
from cleanrl.ppo_continuous_action_q_sale_stream_v1 import Args as StreamArgs
from cleanrl.ppo_continuous_action_q_sale_stream_v1 import (
    PolicyBuffer,
    StreamCritic,
    join_chunks,
    validate_args,
)
from cleanrl.shared.mujoco_env import make_rollout_step
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.q_sale_fast_actor import FastActor
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.sampling import beta_concentrations_host, make_beta_sampler
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(StreamArgs):
    exp_name: str = os.path.basename(__file__)[:-3]
    critic_updates_per_rollout: int = 128
    critic_batch_size: int = 512
    local_updates: int = 8
    target_update_samples: int = 4096
    encoder_interval: int = 64
    hidden_dim: int = 128
    zs_dim: int = 128
    actor_gradient_passes: int = 2
    actor_cg_iterations: int = 32
    zs_distill_cg_iterations: int = 12
    actor_validation_batch_size: int = 16384
    actor_validation_samples: int = 4
    fisher_batch_size: int = 2048
    baseline_samples: int = 2
    overlap: bool = True
    """Submit local critic work in order while the host collects subsequent chunks."""


class ActiveCritic(StreamCritic):
    """Never compute embeddings for inactive chunks. Rebuild all on consolidation."""

    local = False

    @torch.no_grad()
    def refresh_feature_cache(self, *, refresh_policy):
        if not self.args.critic_feature_cache or not self.buffer.size:
            return
        b = self.buffer
        start = b.size - b.batch_size if self.local else 0
        active = slice(start, b.size)
        obs, actions, next_obs, _, _ = normalize_rows(
            b.data[active],
            b.fields,
            self.obs_means,
            self.obs_scales,
            self.reward_scales,
        )
        zs, zsa, target_zs = self.cache_feature_fn(obs, actions, next_obs)
        self.cached_zs[active].copy_(zs)
        self.cached_zsa[active].copy_(zsa)
        self.cached_target_zs[active].copy_(target_zs)
        if refresh_policy:
            alpha, beta = self.cache_policy_fn(next_obs)
            self.cached_alpha[active].copy_(alpha)
            self.cached_beta[active].copy_(beta)
        self.cache_generation += 1


class LocalFit:
    """One ordered producer of GPU commands. Only CPU collection runs concurrently."""

    def __init__(self, trainer, resources):
        self.trainer = trainer
        self.stream = torch.cuda.current_stream()
        self.timer = PhaseTimer()
        self.executor = None
        if trainer.args.overlap:
            self.executor = resources.enter_context(ThreadPoolExecutor(max_workers=1))

    def _run(self, transfer):
        with torch.cuda.stream(self.stream), self.timer.span("local_critic"):
            incoming = transfer.upload()
            self.trainer.buffer.append(incoming)
            steps = self.trainer.args.local_updates
            metrics = self.trainer.train_segment(steps) if steps else None
            return incoming, metrics

    def submit(self, transfer):
        if self.executor is None:
            return self._run(transfer)
        return self.executor.submit(self._run, transfer)

    def finish(self, pending, metrics):
        chunks = []
        args = self.trainer.args
        completed = (
            pending if self.executor is None else [item.result() for item in pending]
        )
        for batch, local in completed:
            chunks.append(batch)
            if local is not None:
                metrics.add_(
                    local, alpha=args.local_updates / args.critic_updates_per_rollout
                )
        return chunks


def main():
    args = validate_args(tyro.cli(Args))
    if args.actor_validation_samples < 2 or args.actor_validation_batch_size <= 0:
        raise ValueError(
            "paired Q validation requires multiple samples and positive batch size"
        )
    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="highest",
        allow_tf32=False,
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = (
        episode_horizon(args.env_id)
        if args.staggered_starts and args.num_envs > 1
        else 0
    )
    args.num_iterations = (
        args.total_timesteps - horizon * args.num_envs
    ) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError(
            "total_timesteps must cover warmup and at least one full rollout"
        )
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path("runs") / run_name
    stopping = {"signal": None}

    def request_stop(number, _frame):
        stopping["signal"] = number

    previous_handlers = {
        number: signal.signal(number, request_stop)
        for number in (signal.SIGTERM, signal.SIGINT)
    }
    with ExitStack() as resources:
        for number, handler in previous_handlers.items():
            resources.callback(signal.signal, number, handler)
        writer = SummaryWriter(str(run_dir))
        resources.callback(writer.close)
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n"
            + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()),
        )
        envs = make_training_env(args, run_name)
        resources.callback(envs.close)
        agent = Agent(envs, args).to(device)
        buffer = PolicyBuffer(args, agent, device)
        trainer = ActiveCritic(agent, buffer, args, device)
        actor_trainer = FastActor(agent, args, device)
        expected_value = (
            graph_compile(agent.get_value) if args.compile else agent.get_value
        )
        policy_statistics = (
            graph_compile(agent.policy) if args.compile else agent.policy
        )

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        host_actor = ZsHostActor(agent.actor, agent.actor_encoder, args.num_envs)
        low, high = (
            value.cpu().numpy() for value in (agent.action_low, agent.action_high)
        )
        sample_actions = make_beta_sampler(
            args.num_envs, d, low, high, parameterization=args.beta_head
        )
        sampling_generator = np.random.default_rng(args.seed)

        def act(observations):
            logits = host_actor(observations)
            behavior_alpha, behavior_beta = beta_concentrations_host(
                logits, args.beta_head
            )
            native, actions = sample_actions(logits, sampling_generator)
            if not np.isfinite(actions).all():
                raise FloatingPointError("actor produced nonfinite actions")
            return (
                native,
                actions.reshape((args.num_envs,) + agent.action_shape),
                behavior_alpha,
                behavior_beta,
            )

        chunk_steps = args.num_steps // args.chunks
        transfers = [
            RolloutTransfer(
                chunk_steps,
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
            for _ in range(args.chunks)
        ]
        for transfer in transfers:
            resources.callback(transfer.close)
        # ExitStack joins the worker before pinned transfers can be released.
        local_fit = LocalFit(trainer, resources)
        rollout_step = make_rollout_step(envs)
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
                envs,
                obs_norm=obs_norm,
                rew_norm=rew_norm,
                act_fn=lambda obs: act(obs)[1],
                horizon=horizon,
                phase_offsets=phases,
                seed=args.seed,
            )
            global_step, suppress = warm.transitions, warm.suppress_mask
        else:
            raw, _ = envs.reset(seed=args.seed)
            obs_norm.normalize(raw)
            global_step = 0
        writer.add_scalar(
            "timing/warmup_s", time.perf_counter() - start_time, global_step
        )
        interval_start, interval_step = time.perf_counter(), global_step

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            host_actor.refresh()
            actor_ready = trainer.updates > 0
            buffer.reset()
            pending = []
            trainer.local = True
            trainer.set_normalizers(obs_norm, rew_norm)
            mean = obs_norm.means.astype(np.float32)
            scale = np.sqrt(obs_norm.variances + obs_norm.epsilon).astype(np.float32)
            critic_metrics_acc = torch.zeros_like(trainer.metrics)
            for step in range(args.num_steps):
                chunk, offset = divmod(step, chunk_steps)
                with timer.span("rollout", use_cuda=False):
                    raw_observations = obs_norm.raw.copy()
                    observations = np.clip((raw_observations - mean) / scale, -10, 10)
                    native, actions, behavior_alpha, behavior_beta = act(observations)
                with timer.span("env", use_cuda=False):
                    raw_next, raw_rewards, terminated, truncated, infos = rollout_step(
                        actions
                    )
                with timer.span("normalize_transfer", use_cuda=False):
                    raw_transition = raw_transition_observations(
                        raw_next, terminated, truncated, infos
                    )
                    rewards = rew_norm.normalize(raw_rewards, terminated)
                    obs_norm.normalize_step(raw_next, terminated, truncated, infos)
                    transition = np.clip((raw_transition - mean) / scale, -10, 10)
                    transfers[chunk].push(
                        offset,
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
                        writer.add_scalar(
                            "charts/episodic_length",
                            float(info["episode"]["l"]),
                            global_step,
                        )
                        print(f"global_step={global_step}, episodic_return={value}")

                if offset + 1 == chunk_steps:
                    pending.append(local_fit.submit(transfers[chunk]))

            # No actor or GPU diagnostics until all chunks belong to this policy.
            chunks = local_fit.finish(pending, critic_metrics_acc)
            trainer.local = False
            with timer.span("critic"):
                buffer.consolidate()
                remaining = (
                    args.critic_updates_per_rollout - args.local_updates * args.chunks
                )
                fit = trainer.train_segment(remaining)
                critic_metrics_acc.add_(
                    fit, alpha=remaining / args.critic_updates_per_rollout
                )

            with timer.span("targets"), torch.no_grad():
                batch = join_chunks(chunks)
                b_obs = batch.fields["observations"].flatten(0, 1).clone()
                b_native = batch.fields["native_actions"].flatten(0, 1).clone()
                b_alpha = batch.fields["behavior_alpha"].flatten(0, 1).clone()
                b_beta = batch.fields["behavior_beta"].flatten(0, 1).clone()
                b_logprobs = (
                    Beta(b_alpha, b_beta, validate_args=False).log_prob(b_native)
                    - agent.log_action_scale
                ).sum(-1)
                b_critic_obs, b_critic_next_obs = canonical_observation_pairs(
                    batch.fields["raw_observations"].flatten(0, 1),
                    batch.fields["raw_next"].flatten(0, 1),
                    batch.fields["env_ids"].flatten(0, 1),
                    trainer.obs_means,
                    trainer.obs_scales,
                )
                b_values = expected_value(b_obs, b_critic_obs).clone()
                next_values = expected_value(
                    batch.transition_observations.flatten(0, 1), b_critic_next_obs
                ).clone()
                reward_scale_snapshot = torch.as_tensor(
                    np.sqrt(rew_norm.variances + rew_norm.epsilon),
                    device=device,
                    dtype=torch.float32,
                )
                b_gae_values, b_gae_next_values, b_gae_rewards, _, _ = (
                    normalized_gae_inputs(
                        b_values,
                        next_values,
                        batch.fields["raw_rewards"],
                        batch.fields["env_ids"],
                        reward_scale_snapshot,
                    )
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

            if stopping["signal"] is not None:
                break
            with timer.span("update"):
                accepted = 0
                if actor_ready:
                    accepted = actor_trainer.train_rollout(
                        b_obs,
                        b_native,
                        b_logprobs,
                        shuffle_generator,
                        critic_observations=b_critic_obs,
                        old_alpha=b_alpha,
                        old_beta=b_beta,
                        encoder_version=trainer.encoder_version,
                    )

            with timer.span("diagnostics"), torch.no_grad():
                alpha, beta = policy_statistics(b_obs)
                post_kl_dims = exact_beta_kl_dimensions(b_alpha, b_beta, alpha, beta)
                post_kl = post_kl_dims.sum()
                total_conc = alpha + beta
                physical_std = (
                    2 * (alpha * beta / (total_conc.square() * (total_conc + 1))).sqrt()
                )
                selection = batch.fields["observations"][
                    :: max(1, args.batch_size // 1024)
                ].flatten(0, 1)
                latent = agent.encoder.zs(selection)
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent - latent.mean(0)
                gram = centered.T @ centered / max(1, latent.shape[0] - 1)
                latent_rank = gram.trace().square() / gram.square().sum().clamp_min(
                    1e-12
                )
                eff_p = buffer.eff_priority[: buffer.size]
                priority_ess = eff_p.sum().square() / eff_p.square().sum().clamp_min(
                    1e-12
                )
                logged = gather_metrics(
                    {
                        **{
                            f"critic/{name}": value
                            for name, value in zip(
                                trainer.metric_names, critic_metrics_acc
                            )
                        },
                        "losses/entropy": (
                            Beta(alpha, beta, validate_args=False).entropy()
                            + agent.log_action_scale
                        )
                        .sum(-1)
                        .mean(),
                        "losses/post_update_kl": post_kl,
                        "losses/explained_variance": explained_variance(
                            b_gae_values, b_returns
                        ),
                        "policy/std_mean": physical_std.mean(),
                        "policy/concentration_mean": total_conc.mean(),
                        "sale/latent_participation_rank": latent_rank,
                        "sale/fixed_encoder_lag": (latent - fixed_latent)
                        .square()
                        .mean(),
                        "sale/actor_encoder_lag": (fixed_latent - actor_latent)
                        .square()
                        .mean(),
                        "stream/priority_ess": priority_ess,
                        "stream/buffer_size": torch.tensor(
                            float(buffer.size), device=device
                        ),
                    }
                )
            for name, value in logged.items():
                if name != "losses/explained_variance" and not np.isfinite(value):
                    raise FloatingPointError(f"nonfinite metric {name}")
                writer.add_scalar(name, value, global_step)
            writer.add_scalar("training/actor_updates", accepted, global_step)
            writer.add_scalar(
                "stream/target_version", trainer.target_version, global_step
            )
            writer.add_scalar(
                "stream/encoder_version", trainer.encoder_version, global_step
            )
            writer.add_scalar("training/critic_updates", trainer.updates, global_step)
            for name, value in actor_trainer.zs_report.items():
                if math.isfinite(value):
                    writer.add_scalar(f"actor/{name}", value, global_step)
            for name, value in actor_trainer.last_report.items():
                if isinstance(value, (float, int)) and math.isfinite(value):
                    writer.add_scalar(f"actor_trust/{name}", value, global_step)
            now = time.perf_counter()
            writer.add_scalar(
                "charts/SPS", global_step / (now - start_time), global_step
            )
            writer.add_scalar(
                "charts/interval_SPS",
                (global_step - interval_step) / (now - interval_start),
                global_step,
            )
            for phase, timing in (timer.summary() | local_fit.timer.summary()).items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            local_fit.timer.reset()
            print(f"SPS: {int(global_step / (now - start_time))}", flush=True)
            interval_start, interval_step = time.perf_counter(), global_step


if __name__ == "__main__":
    main()
