# Multi-Batch SALE Beta RL v8 (MB-SALE-Beta v8).
#
# Built directly on v6_norm_valeq_h2svg (24688: 9,613 @500k, 15,643 p50 @1.87M — beating #1 24625's
# 15,531 @2M early with actor_pre_norm=28, svg_pi_lat_mse=0.0022, svg_q_gap=0.14%), after v7 proved
# that ANY weight on H=1 MVE (SVG-lambda) drags early learning down to ~5k @500k:
# 1. Pure Terminal H-Step Closed-Loop Differentiable Latent SVG (0% weight on H=1 MVE!):
#    Q_svg^(H) = sum_{h=1..H} gamma^{h-1} r_hat(z_h) * fixed_r_scale + gamma^H V_lat_pess(z_H),
#    keeping exact 24688 capacity (enc_hdim=256, actor_width=256, huber_delta=1.0).
# 2. CUDA-Graph-Safe Cosine target_kl Annealing (0.08 -> 0.025 over 1.5M -> 6.0M) + nu_end=400/800:
#    preserves 24688's fast early gait climb while restoring full eff_horizon=3.5+, twin_gap~1.5,
#    and high-torque |a|~0.89+ late convergence to push past 20,000+!
import os
import random
import signal
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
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
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v4 import (
    exact_beta_kl_fp32,
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v6 import V6Agent
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v7 import (
    Args as V7Args,
    V7MultiBatchTrainer,
    validate_args,
)
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm


@dataclass
class Args(V7Args):
    exp_name: str = os.path.basename(__file__)[:-3]
    encoder_hdim: int = 256
    actor_width: int = 256
    conc_max: float = 800.0
    nu_target_end: float = 400.0
    target_kl: float = 0.08
    target_kl_end: float = 0.025
    svg_horizon: int = 2
    svg_weight: float = 0.30


class V8MultiBatchTrainer(V7MultiBatchTrainer):
    """Pure terminal H-step closed-loop Latent SVG (0% H=1 MVE drag) + cosine target_kl annealing."""

    def _compute_svg_q(self, z1_norm: torch.Tensor) -> torch.Tensor:
        H = self.args.svg_horizon
        gamma = self.args.gamma
        r_scale = self.fixed_r_scale.clamp_min(1.0).detach()

        z_norm = z1_norm
        disc = 1.0
        rew_acc = self.wm_view.reward_from_norm(z_norm) * r_scale
        for _ in range(1, H):
            a_next = self.wm_view.pilat(z_norm)
            if self.args.svg_detach_pi_lat:
                a_next = a_next.detach()
            z_norm = avg_l1_norm(self.wm_view.zsa(z_norm, a_next))
            disc *= gamma
            rew_acc = rew_acc + disc * (self.wm_view.reward_from_norm(z_norm) * r_scale)
        return rew_acc + (disc * gamma) * self._aggregate_target_q(self.wm_view.vlat(z_norm))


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
        trainer = V8MultiBatchTrainer(agent, buffer, args, device)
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
