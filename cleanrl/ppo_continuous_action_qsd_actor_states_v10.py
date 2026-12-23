# qsd_actor_states_v10: qsd_fast_ens_speed_v1 with the actor step computed on the last 4 rollouts' states instead of 1.
# - Why: measured on 21 checkpoints (benchmarks/critic_truth_v1/{fresh_gain,gain_decay}.py), the step's Q gain mostly belongs
#   to the 8192 states it was fitted to. On fresh states of the SAME old policy it keeps ~90% at 0.5M steps but only ~10-40%
#   from 2M on, and it fades within ~8 environment steps. The gain check and the hindsight trust probe reuse those states, so
#   neither can see it.
# - Change: gradient, Fisher, KL budget, gain check and trust probe use --actor-span rollouts from the critic's buffer,
#   normalized as the critic sees them. Action draws per state fall in proportion (10 -> 4, validation 8 -> 2), so the
#   critic work per step is about unchanged; state coverage, not action sampling, is what limits the gradient.
# - Until the buffer holds actor_span rollouts, the available ones repeat. Critic, exploration and radius rule unchanged.
# Hypothesis: steps that generalize across states keep improving the policy past the 16-17k plateau.
# Checkpoints as in qsd_checkpoint_v1. TD7 components retain the Scott Fujimoto MIT notice in the root LICENSE.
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

from cleanrl.ppo_continuous_action_q_sale_delight_fast_v4 import (
    _base_validate_args,
)
from cleanrl.ppo_continuous_action_q_sale_matched_actor_precision_v46 import (
    TrackingObsNorm,
    canonical_observation_pairs,
    exact_beta_kl_dimensions,
    make_gae_fn,
    make_training_env,
    normalized_gae_inputs,
    raw_transition_observations,
)
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import Args as SpeedArgs
from cleanrl.ppo_continuous_action_qsd_fast_ens_speed_v1 import (
    FastEnsActorV1,
    FastEnsAgent,
    FastEnsCriticV1,
    FusedCheetahRollout,
    FusedCheetahRolloutIndexed,
    HindsightTrust,
    fast_diagnostic_values_ens,
    physical_mean_action,
    resolve_rollout_threads,
    sample_centered_gaussian_z,
)
from cleanrl.q_sale_hist.ppo_continuous_action_q_sale_hist_v1 import RecencyLAPBuffer
from cleanrl.shared.fast_zs_host_actor import FastZsHostActor
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import (
    compute_phase_offsets,
    episode_horizon,
    run_phase_warmup,
)
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(SpeedArgs):
    exp_name: str = Path(__file__).stem
    actor_span: int = 4
    """most recent rollouts whose states train the actor"""
    actor_gradient_passes: int = 4
    actor_validation_samples: int = 2
    checkpoint_steps: str = "1,2,4,6,7.9"
    """millions of steps; each is saved at the first accepted actor step past it"""


def recent_rows(buffer, span):
    """Raw observations, native actions and env ids of the newest `span` rollouts, newest first, repeating if fewer exist."""
    size, newest = buffer.batch_size, buffer.last_slot_start // buffer.batch_size
    stored = buffer.size // size
    slots = [(newest - j % stored) % buffer.history_span for j in range(span)]
    rows = torch.cat([buffer.data[k * size : (k + 1) * size] for k in slots])
    return tuple(rows[:, buffer.fields[name]] for name in ("raw_observations", "native_actions", "env_ids"))


def save_checkpoint(path, args, global_step, agent, critic_trainer, actor_trainer, batch):
    torch.save({
        "args": vars(args), "global_step": global_step, "agent": agent.state_dict(),
        "actor_before_step": [w.clone() for w in actor_trainer.rollback_weights],
        "obs_means": critic_trainer.obs_means, "obs_scales": critic_trainer.obs_scales,
        "reward_scales": critic_trainer.reward_scales,
        "raw_observations": batch.fields["raw_observations"].flatten(0, 1).clone(),
        "env_ids": batch.fields["env_ids"].flatten(0, 1).clone(),
        "estimated_q_gain": actor_trainer.last_report["estimated_q_gain"],
    }, path)


def main():
    args = _base_validate_args(tyro.cli(Args))
    if args.estimator != "pathwise_fisher":
        raise ValueError("qsd_actor_states_v10 implements the pathwise_fisher estimator only")
    if args.ensemble_heads < 2:
        raise ValueError("ensemble_heads must be >= 2")
    if not (0 < args.trust_min_kl <= args.actor_kl_target <= args.trust_max_kl and args.trust_growth >= 1.0):
        raise ValueError("need 0 < trust_min_kl <= actor_kl_target <= trust_max_kl and trust_growth >= 1")
    if not args.critic_feature_cache or args.next_policy_samples != 2:
        raise ValueError("Rank option requires cached features and exactly two next-policy samples")
    if args.batch_size % args.fisher_chunks != 0 or args.fisher_chunks % 2:
        raise ValueError("batch_size must be divisible by an even fisher_chunks (2N rows split at chunk C/2)")
    if args.indexed and not (args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4"):
        raise ValueError("qsd_fast_ens_v4's indexed behavior runs in the fused C rollout (HalfCheetah-v4 only)")

    if not args.indexed or not 1 <= args.actor_span <= args.history_span:
        raise ValueError("qsd_actor_states_v10 needs the indexed actor and 1 <= actor_span <= history_span")
    if args.rollout_threads <= 0:
        args.rollout_threads = resolve_rollout_threads(args.num_envs)
    configure_runtime(
        cudnn_deterministic=args.torch_deterministic,
        matmul_precision="high" if not args.torch_deterministic else "highest",
        allow_tf32=not args.torch_deterministic,
    )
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
        agent = FastEnsAgent(envs, args).to(device)
        buffer = RecencyLAPBuffer(args.history_span, args.batch_size, args.history_decay, agent.state_dim, agent.action_dim, device)
        trainer = FastEnsCriticV1(agent, buffer, args, device)
        # The trust radius writes its budget into the args the actor reads, so both share this copy.
        actor_args = replace(args, num_steps=args.num_steps * args.actor_span, fisher_chunks=args.fisher_chunks * args.actor_span)
        actor_args.batch_size = args.batch_size * args.actor_span
        actor_trainer = FastEnsActorV1(agent, actor_args, device)
        pess_sigma_index = trainer.metric_names.index("pess_sigma")
        trust = HindsightTrust(actor_args)
        policy_statistics = graph_compile(agent.policy) if args.compile else agent.policy
        diagnostic_generator = torch.Generator(device=device).manual_seed(args.seed + 7919)

        gae_fn = make_gae_fn(args)
        obs_shape = envs.single_observation_space.shape
        d = agent.action_dim
        low, high = (value.cpu().numpy() for value in (agent.action_low, agent.action_high))
        host_actor = FastZsHostActor(
            agent.actor, agent.actor_encoder, args.num_envs, low, high,
            beta_head=args.beta_head, seed=args.seed, num_threads=args.host_actor_threads,
        )
        resources.callback(host_actor.close)

        def act(observations):
            native, actions, ba, bb = host_actor.act(observations)
            return native, actions.reshape((args.num_envs,) + agent.action_shape), ba, bb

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

        # Bind 16-core zero-Python fused C rollout for HalfCheetah-v4 after staggered warmup!
        # The index head's output weight starts at zero, so the warmup's base-actor host draws are the
        # indexed policy's exactly. From here every env acts with its own sphere z, redrawn at each reset in C.
        if args.indexed:
            if not hasattr(envs, "_models"):
                raise ValueError("the indexed fused rollout needs the native MuJoCo vector env")
            fused_rollout = FusedCheetahRolloutIndexed(
                envs, agent.actor, agent.actor_encoder, obs_norm, rew_norm, transfer,
                next_obs_np, suppress, low, high,
                beta_head=args.beta_head, seed=args.seed + 9973, num_threads=args.rollout_threads,
                heads=args.ensemble_heads, index_width=args.index_width, z_seed=args.seed + 31,
            )
            resources.callback(fused_rollout.close)
        else:  # ens_v3's engine (the base stem/trunk/head; the actor's index head is never read)
            fused_rollout = None
            if args.use_fused_c_rollout and args.env_id == "HalfCheetah-v4" and hasattr(envs, "_models"):
                fused_rollout = FusedCheetahRollout(
                    envs, agent.actor, agent.actor_encoder, obs_norm, rew_norm, transfer,
                    next_obs_np, suppress, low, high,
                    beta_head=args.beta_head, seed=args.seed + 9973, num_threads=args.rollout_threads,
                )
                resources.callback(fused_rollout.close)

        interval_start, interval_step = time.perf_counter(), global_step
        steps_per_round = args.critic_updates_per_rollout // args.num_rounds

        @torch.no_grad()
        def trust_record(raw_obs, owners, policy_obs):
            """Keep the accepted last-round move's old/half/new laws (lerp of rollback -> current weights, exact
            restore) plus G_hat and the seed of the step-time paired-gain draws. No host sync."""
            current = tuple(p.detach().clone() for p in actor_trainer.parameters)
            points = []
            for weight in (0.0, 0.5, 1.0):
                for parameter, base, moved in zip(actor_trainer.parameters, actor_trainer.rollback_weights, current):
                    parameter.copy_(torch.lerp(base, moved, weight))
                points.append(tuple(x.clone() for x in policy_statistics(policy_obs)))
            for parameter, moved in zip(actor_trainer.parameters, current):
                parameter.copy_(moved)
            seed = args.seed + 1700003 + 1009 * (actor_trainer.burst_number - 1)  # train_rollout's last draw seed
            trust.record(
                raw_obs,
                owners,
                *points,
                actor_trainer.last_report.get("estimated_q_gain", math.nan),
                seed,
                actor_trainer.predicted_head_gains(points[0], points[2], seed),
                actor_trainer.last_report.get("joint_kl", math.nan),
            )

        checkpoints = sorted(float(x) for x in args.checkpoint_steps.split(","))
        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            if fused_rollout is not None:
                with timer.span("rollout", use_cuda=False):
                    fused_rollout.refresh_weights()
                with timer.span("env", use_cuda=False):
                    n_eps, ep_steps, ep_envs, ep_rets, ep_lens = fused_rollout.run(args.num_steps)
                base_step = global_step
                global_step += args.num_steps * args.num_envs
                for k in range(n_eps):
                    ep_gstep = base_step + (int(ep_steps[k]) + 1) * args.num_envs
                    val = float(ep_rets[k])
                    writer.add_scalar("charts/episodic_return", val, ep_gstep)
                    writer.add_scalar("charts/episodic_length", float(ep_lens[k]), ep_gstep)
                    print(f"global_step={ep_gstep}, episodic_return={val}")
            else:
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
                b_alpha = batch.fields["behavior_alpha"].flatten(0, 1).clone()
                b_beta = batch.fields["behavior_beta"].flatten(0, 1).clone()
                trainer.set_normalizers(obs_norm, rew_norm)
                b_critic_obs, b_critic_next_obs = canonical_observation_pairs(
                    batch.fields["raw_observations"].flatten(0, 1),
                    batch.fields["raw_next"].flatten(0, 1),
                    batch.fields["env_ids"].flatten(0, 1),
                    trainer.obs_means,
                    trainer.obs_scales,
                )
                b_values, next_values = fast_diagnostic_values_ens(
                    agent, actor_trainer.q_diag_fn, actor_trainer.diag_chunk, b_obs, b_critic_obs,
                    batch.transition_observations.flatten(0, 1), b_critic_next_obs,
                    batch.terminations, batch.truncations,
                    baseline_samples=args.baseline_samples, dtype=actor_trainer.q_dtype,
                )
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
                a_raw, a_native, a_owners = recent_rows(buffer, args.actor_span)
                a_obs, _ = canonical_observation_pairs(a_raw, a_raw, a_owners, trainer.obs_means, trainer.obs_scales)
            if stopping["signal"] is not None:
                break

            with torch.no_grad():  # behavior (per-env z) vs the mean head at the same, pre-update weights
                behavior_kl_from_mean = exact_beta_kl_dimensions(b_alpha, b_beta, *policy_statistics(b_obs)).sum(-1).mean()
            actor_ready = trainer.updates > 0
            total_actor_updates = 0
            total_round_kl = 0.0
            round_kls = [0.0, 0.0, 0.0]
            round_gains = [0.0, 0.0, 0.0]
            critic_metrics_acc = torch.zeros(len(trainer.metric_names), device=device)
            for rnd in range(args.num_rounds):
                with timer.span("critic"):
                    seg_metrics = trainer.train_segment(steps_per_round, refresh_policy=True, refresh_norm=(rnd == 0))
                    critic_metrics_acc.add_(seg_metrics / float(args.num_rounds))
                with timer.span("update"):
                    last_round = rnd == args.num_rounds - 1
                    if last_round:
                        trust.update(actor_trainer, trainer, seg_metrics[pess_sigma_index])
                        if args.target == "ens_pess":
                            pess_beta, pess_gate = trust.pessimism()
                            trainer.pess_beta.fill_(pess_beta)
                            trainer.pess_gate.fill_(pess_gate)
                    if actor_ready:
                        actor_trainer.c_cal = trust.c_cal
                        # indexed rows anchor at their own pre-step law, so no behavior statistics are passed
                        acc = actor_trainer.train_rollout(
                            a_obs, a_native, None, critic_observations=a_obs,
                            encoder_version=trainer.target_version, skip_distill=rnd > 0,
                        )
                        total_actor_updates += acc
                        if last_round and acc:
                            trust_record(a_raw, a_owners, a_obs)
                            if checkpoints and global_step >= checkpoints[0] * 1e6:
                                path = run_dir / f"checkpoint_{checkpoints.pop(0):g}M.pt"
                                save_checkpoint(path, args, global_step, agent, trainer, actor_trainer, batch)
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
                physical_std = 2.0 * (alpha * beta / (total_conc.square() * (total_conc + 1.0))).sqrt()
                selection = b_obs[:: max(1, args.batch_size // 1024)]
                latent = agent.encoder.zs(selection.bfloat16()).float()
                fixed_latent = agent.fixed_encoder.zs(selection)
                actor_latent = agent.actor_encoder.zs(selection)
                centered = latent - latent.mean(0)
                gram = centered.T @ centered / max(1, latent.shape[0] - 1)
                latent_rank = gram.trace().square() / gram.square().sum().clamp_min(1e-12)
                eff_p = buffer.eff_priority[: buffer.size]
                priority_ess = eff_p.sum().square() / eff_p.square().sum().clamp_min(1e-12)
                index_z = sample_centered_gaussian_z(
                    (selection.shape[0],), args.ensemble_heads, device=device, generator=diagnostic_generator
                )
                index_alpha, index_beta = agent.policy(selection, None, index_z)
                mean_alpha, mean_beta = policy_statistics(selection)
                index_shift = (physical_mean_action(index_alpha, index_beta) - physical_mean_action(mean_alpha, mean_beta)).abs().mean()
                logged = gather_metrics({
                    "policy/index_mean_shift": index_shift,
                    "policy/behavior_kl_from_mean": behavior_kl_from_mean,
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
            writer.add_scalar("trust/eps", actor_args.actor_kl_target, global_step)
            writer.add_scalar("trust/zs_distill_budget", actor_args.zs_distill_budget, global_step)
            for name, value in trust.report.items():
                if math.isfinite(value):
                    writer.add_scalar(name, value, global_step)
            trust.report = {}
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
