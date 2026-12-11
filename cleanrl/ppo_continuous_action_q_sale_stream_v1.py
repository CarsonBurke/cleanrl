# Streamed Q-SALE v1. Fit each chunk before advancing to the next,
# then fit across the entire current policy's data. Equal local work per chunk
# prevents prefix overuse. Refresh Q faster than SALE to propagate value without
# constantly changing the critic's input representation. One Fisher step per policy.
# TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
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
from cleanrl.shared.rollout_transfer import RolloutBatch, RolloutTransfer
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

    chunks: int = 8
    local_updates: int = 64
    """Updates per incoming chunk. The remaining updates fit all chunks together."""
    encoder_interval: int = 256
    """Critic updates between changes of the fixed input encoder."""
    critic_updates_per_rollout: int = 1024
    """Total critic and SALE steps across local and whole-rollout fits."""

    # Actor Fisher Trust Region (exact v46 tanh + mode_softplus defaults)
    actor_mode: str = "pathwise_fisher"
    pathwise_samples: int = 1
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
    zs_snapshot: str = "distill"
    zs_distill_steps: int = 3
    zs_distill_cg_iterations: int = 20
    zs_distill_max_kl: float = 5.0
    """skip 60-HVP distill refit when raw switch KL already exceeds this threshold"""

    # Critic / SALE / LAP / Fast Block Graphs
    critic_batch_size: int = 256
    critic_graph_block_size: int = 2
    """SGD steps per graph replay. Two worked on gfx1201 with paced dispatch."""
    critic_feature_cache: bool = True
    critic_fuse_sample: bool = True
    critic_fuse_finish: bool = True
    target_update_samples: int = 16384
    """Sampled transitions between hard Q backups"""
    target_range: bool = True
    min_priority: float = 1.0
    lap_alpha: float = 0.4
    baseline_samples: int = 8
    next_policy_samples: int = 1

    env_backend: str = "auto"
    env_threads: int = 2
    compile: bool = True
    compile_mode: str = "default"
    non_blocking_transfers: bool = True
    staggered_starts: bool = True
    capture_video: bool = False
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


class PolicyBuffer(RecencyLAPBuffer):
    """One rollout, split into disjoint blocks. No transition survives a policy change."""

    def __init__(self, args, agent, device):
        super().__init__(
            args.chunks,
            args.batch_size // args.chunks,
            1.0,
            agent.state_dim,
            agent.action_dim,
            device,
        )

    def reset(self):
        self.size = self.ptr = self.last_slot_start = 0
        self.raw_priority.zero_()
        self.eff_priority.zero_()
        self.recency_weight.zero_()

    @torch.no_grad()
    def append(self, batch):
        start = self.size
        end = start + self.batch_size
        if end > self.capacity or batch.terminations.numel() != self.batch_size:
            raise ValueError("expected one complete chunk from the current policy")
        for name, sl in self.fields.items():
            value = batch.fields[name] if name in batch.fields else getattr(batch, name)
            self.data[start:end, sl].copy_(value.reshape(self.batch_size, -1))
        self.size = end
        self.last.fill_(end - 1)
        self.raw_priority[start:end].fill_(1)
        self.recency_weight[start:end].fill_(1)
        self.eff_priority.zero_()
        self.eff_priority[start:end].fill_(1)

    def consolidate(self):
        if self.size != self.capacity:
            raise ValueError("incomplete policy rollout")
        self.eff_priority.copy_(self.raw_priority)


class PacedGraph:
    """Limit pending ROCm launches. Large bursts can exhaust the ROCr event queue."""

    def __init__(self, graph):
        self.graph = graph
        self.events = (torch.cuda.Event(), torch.cuda.Event())
        self.count = 0

    def replay(self):
        slot = self.events[self.count % 2]
        if self.count >= 2:
            slot.synchronize()
        self.graph.replay()
        slot.record()
        self.count += 1


class StreamActor(HistoryActorTrainer):
    def capture(self):
        super().capture()
        if torch.version.hip:
            self.graphs = [PacedGraph(g) for g in self.graphs]


class StreamCritic(HistoryCriticTrainer):
    def capture(self):
        super().capture()
        if torch.version.hip:
            self.graph = PacedGraph(self.graph)
            if self.block_graph is not None:
                self.block_graph = PacedGraph(self.block_graph)

    encoder_version = 0

    @torch.no_grad()
    def hard_update(self, *, refresh_policy=False):
        if self.updates % self.args.encoder_interval == 0:
            # The target Q always sees the exact encoder it was trained with.
            self.encoder_version += 1
            super().hard_update(refresh_policy=refresh_policy)
        else:
            self.agent.critic_target.load_state_dict(self.agent.critic.state_dict())
            self.min_target.copy_(self.running_min)
            self.max_target.copy_(self.running_max)
            self.target_version += 1
            # At the first Q-only rotation after a SALE change, align its
            # bootstrap encoder too. Neither encoder moves again until SALE rotates.
            interval = self.args.target_update_samples // self.args.critic_batch_size
            if self.updates % self.args.encoder_interval == interval:
                self.agent.fixed_encoder_target.load_state_dict(
                    self.agent.fixed_encoder.state_dict()
                )
                self.refresh_feature_cache(refresh_policy=refresh_policy)
            elif refresh_policy:
                self.refresh_feature_cache(refresh_policy=True)


def join_chunks(chunks):
    return RolloutBatch(
        *(
            torch.cat([getattr(chunk, key) for chunk in chunks])
            for key in RolloutBatch._fields[:-1]
        ),
        {
            key: torch.cat([chunk.fields[key] for chunk in chunks])
            for key in chunks[0].fields
        },
    )


def validate_args(args):
    if not args.cuda or args.actor_mode != "pathwise_fisher" or args.ent_coef != 0:
        raise ValueError(
            "streaming requires CUDA pathwise Fisher with zero entropy bonus"
        )
    if not (
        0 < args.actor_kl_target <= 0.10
        and 0 <= args.actor_kl_margin < args.actor_kl_target
    ):
        raise ValueError("invalid Fisher trust region")
    if args.zs_snapshot not in {"distill", "frozen_init"}:
        raise ValueError("invalid actor snapshot mode")
    if (
        min(
            args.num_steps,
            args.actor_gradient_batch_size,
            args.actor_gradient_passes,
            args.actor_cg_iterations,
            args.zs_distill_max_kl,
            args.next_policy_samples,
        )
        <= 0
    ):
        raise ValueError("expected positive training sizes")
    if args.chunks < 1 or args.num_steps % args.chunks or args.local_updates < 0:
        raise ValueError("use equal chunks and nonnegative local work")
    if args.chunks * args.local_updates >= args.critic_updates_per_rollout:
        raise ValueError("reserve updates for consolidation")
    if (
        min(
            args.critic_batch_size,
            args.target_update_samples,
            args.encoder_interval,
            args.critic_graph_block_size,
        )
        < 1
    ):
        raise ValueError("invalid update cadence")
    if args.target_update_samples % args.critic_batch_size or args.encoder_interval % (
        args.target_update_samples // args.critic_batch_size
    ):
        raise ValueError("align encoder changes to whole target intervals")
    if args.critic_updates_per_rollout % args.encoder_interval:
        raise ValueError("align encoder intervals to rollouts")
    if not args.staggered_starts or args.num_envs < 2:
        raise ValueError("frozen observation coordinates need a phase warmup")
    args.batch_size = args.num_envs * args.num_steps
    if args.batch_size % args.actor_gradient_batch_size:
        raise ValueError("actor minibatches must divide the rollout")
    args.minibatch_size = args.actor_gradient_batch_size
    return args


def main():
    args = validate_args(tyro.cli(Args))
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
        trainer = StreamCritic(agent, buffer, args, device)
        actor_trainer = StreamActor(agent, args, device)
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
            chunks = []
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
                    raw_next, raw_rewards, terminated, truncated, infos = envs.step(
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
                    with timer.span("critic"):
                        incoming = transfers[chunk].upload()
                        chunks.append(incoming)
                        buffer.append(incoming)
                        if args.local_updates:
                            local = trainer.train_segment(args.local_updates)
                            critic_metrics_acc.add_(
                                local,
                                alpha=args.local_updates
                                / args.critic_updates_per_rollout,
                            )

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
            for phase, timing in timer.summary().items():
                writer.add_scalar(f"timing/{phase}_s", timing["total_s"], global_step)
            timer.reset()
            print(f"SPS: {int(global_step / (now - start_time))}", flush=True)
            interval_start, interval_step = time.perf_counter(), global_step


if __name__ == "__main__":
    main()
