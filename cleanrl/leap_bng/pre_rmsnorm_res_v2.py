# Pre-RMSNorm Residual SiTU-GLU Pure-Q(s, a) Critic + Decoupled Hidden-Layer AdamW (v2).
#
# Key ideas & novelty:
#   - Same proven pure-Q(s, a) architecture as `pre_rmsnorm_res_v1` (`16,570 @ 1.9M`, `5,377 SPS`):
#       h0     = rms_norm(q0([x, a]))                                        (256-d, param-free RMSNorm)
#       h      = rms_norm(q_in(cat([h0, zsa, zs])))                          (768->256, ortho gain=1)
#       g1, u1 = up1(rms_norm(h)).chunk(2, -1)                               (256->512, ortho gain=sqrt(2))
#       h1     = r1 * h + p1 * down1(situ_glu(g1, u1))                       (ortho down1 gain=0.5; r1=p1=1)
#       h1_n   = rms_norm(h1)                                                (256-d, param-free Pre-RMSNorm)
#       g2, u2 = up2(h1_n).chunk(2, -1)                                      (256->512, ortho gain=sqrt(2))
#       h2     = r2 * h1_n + p2 * situ_glu(g2, u2)                           (direct Pre-RMSNorm residual readout)
#       q      = q3(h2)                                                      (pure Q(s, a), ZERO V(s))
#   - Fixes v1's unbounded plain-Adam (`wd=0`) Brownian random walk `||upW(T)|| ~ sqrt(2 + 256*lr^2*T)`
#     (which inflated `upW: 1.41 -> 3.81` at 1.9M -> `dead1=32.4%, dead2=13.0%, p1 -> 0.04`) using
#     decoupled in-graph `AdamW` (`critic_weight_decay=0.08`) strictly on hidden projections
#     (`q0.weight, q_in.weight, up1.weight, down1.weight, up2.weight, up1.bias, up2.bias`), NEVER on
#     readout `q3`, residual scalars `r/p`, or non-gate biases.
#   - ZERO forward-graph WeightNorm (no `1/||w||` gradient damping), ZERO post-step projection
#     distortion (which caused `7.9-18.7%` dead2), ZERO speed overhead (fused into the exact same
#     in-graph Adam kernel inside whole-step CUDA graphs).
#
# Hypothesis: Decoupled AdamW (`wd=0.08`) on hidden critic projections bounds Brownian weight drift
# at `||upW|| ~ 0.7-1.1` indefinitely (<0.5% dead at T=300k updates) with zero Q-convergence slowdown.

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.epinet_belief.epinet_belief_v2_fast import lap_huber
from cleanrl.leap_bng import pre_rmsnorm_res_v1 as v1_rms
from cleanrl.leap_bng.pre_rmsnorm_res_v1 import (
    PreRMSNormResAgent,
    PreRMSNormResSiTUGLUCritic,
    inspect_pre_rmsnorm_critic_health,
)
from cleanrl.leap_bng.td7_clean_v1 import (
    TrackingPooledObsNorm,
    compute_rollout_next_actions,
    evaluate_with_q_telemetry,
    lift_obs_np,
    save_checkpoint,
)
from cleanrl.shared.mujoco_env import make_mujoco_vector_env, make_rollout_step
from cleanrl.shared.ppo_loop import gather_metrics
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer

DECAY_PARAM_NAMES: frozenset[str] = frozenset({
    "q0.weight",
    "q_in.weight",
    "up1.weight",
    "down1.weight",
    "up2.weight",
    "up1.bias",
    "up2.bias",
})


@dataclass
class Args(v1_rms.Args):
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    critic_weight_decay: float = 0.08
    """Decoupled AdamW weight decay on hidden critic weights + up1/up2 biases (0 disables)"""


class PreRMSNormResV2Agent(PreRMSNormResAgent):
    """PreRMSNormResAgent with fused in-graph decoupled AdamW on hidden critic projections."""

    def _init_engine(self, maybe_compile) -> None:
        self._critic_wd_flags: tuple[bool, ...] = tuple(
            name in DECAY_PARAM_NAMES for name, _ in self.critic.named_parameters()
        )
        super()._init_engine(maybe_compile)

    def _fast_critic_step_fn(
        self,
        ind: torch.Tensor,
        x: torch.Tensor,
        a: torch.Tensor,
        f_zsa: torch.Tensor,
        f_zs: torch.Tensor,
        q_targ: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        args = self.args
        use_amp = bool(args.critic_amp_fp16)
        q = self.critic.forward_amp(x, a, f_zsa, f_zs) if use_amp else self.critic(x, a, f_zsa, f_zs)
        td = (q - q_targ.unsqueeze(1)).abs()
        loss = lap_huber(td, args.min_priority)
        scale = 256.0 if use_amp else 1.0
        grads = torch.autograd.grad(loss * scale, self._critic_params)

        # In-graph FP32 decoupled AdamW (fused by Inductor with grad unscaling; zero forward-graph overhead)
        self._critic_adam_step.add_(1.0)
        step_f = self._critic_adam_step
        bc1 = 1.0 - torch.exp(step_f * math.log(0.9))
        bc2 = 1.0 - torch.exp(step_f * math.log(0.999))
        step_size = args.critic_lr / bc1
        inv_bc2_sqrt = bc2.rsqrt()
        inv_scale = 1.0 / scale
        wd = float(args.critic_weight_decay)
        wd_mul = 1.0 - args.critic_lr * wd
        for p, g, mb, vb, do_wd in zip(
            self._critic_params, grads, self._critic_m, self._critic_v, self._critic_wd_flags
        ):
            gg = g * inv_scale
            mb.mul_(0.9).add_(gg, alpha=0.1)
            vb.mul_(0.999).addcmul_(gg, gg, value=0.001)
            p.data.addcdiv_(mb, vb.sqrt().mul_(inv_bc2_sqrt).add_(1e-8), value=-step_size)
            if do_wd and wd > 0.0:
                p.data.mul_(wd_mul)

        td_det = td.detach()
        td_max = td_det.max(dim=1).values
        priority = td_max.clamp_min(args.min_priority).pow(args.lap_alpha)
        self.replay.priority[ind] = priority
        torch.maximum(self.replay.max_priority, priority.max(), out=self.replay.max_priority)
        return loss.detach(), q.detach().mean(), td_det.mean(), (td_max <= args.min_priority).float().mean()

    @torch.no_grad()
    def compute_diagnostics(self, num_states: int = 512) -> dict[str, torch.Tensor]:
        diag = super().compute_diagnostics(num_states=num_states)
        if isinstance(self.critic, PreRMSNormResSiTUGLUCritic):
            diag["critic/q_in_wnorm"] = self.critic.q_in.weight.norm(dim=1).mean()
            diag["critic/up1_bnorm"] = self.critic.up1.bias.abs().mean()
            diag["critic/up2_bnorm"] = self.critic.up2.bias.abs().mean()
        return diag


def train(args: Args) -> dict:
    configure_runtime()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for pre_rmsnorm_res_v2")
    device = torch.device("cuda")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = np.random.default_rng(args.seed)

    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"
    run_dir = Path(args.run_dir) if args.run_dir else Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(str(run_dir))
    writer.add_text("hyperparameters", "|param|value|\n|-|-|\n" + "\n".join(f"|{k}|{v}|" for k, v in vars(args).items()))

    stopping, old_handlers = {"signal": None}, {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            old_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, lambda s, _f: stopping.__setitem__("signal", s))
        except ValueError:
            pass

    summary: dict = {"run_dir": str(run_dir), "eval_returns": [], "checkpoints": []}
    with ExitStack() as resources:
        resources.callback(writer.close)
        for sig, prev in old_handlers.items():
            resources.callback(signal.signal, sig, prev)

        envs = make_mujoco_vector_env(
            args.env_id, args.num_envs, backend=args.env_backend,
            num_threads=args.env_threads, capture_video=args.capture_video, run_name=run_name,
        )
        eval_envs = make_mujoco_vector_env(
            args.env_id, args.eval_eps, backend=args.env_backend,
            num_threads=min(args.env_threads, max(1, args.eval_eps)), capture_video=False, run_name="",
        )
        resources.callback(envs.close)
        resources.callback(eval_envs.close)
        rollout_step = make_rollout_step(envs)

        raw_obs_shape = tuple(envs.single_observation_space.shape)
        raw_obs_dim, act_dim = int(np.prod(raw_obs_shape)), int(np.prod(envs.single_action_space.shape))
        act_low = np.asarray(envs.single_action_space.low, dtype=np.float32).reshape(-1)
        act_high = np.asarray(envs.single_action_space.high, dtype=np.float32).reshape(-1)
        act_mid, act_half = 0.5 * (act_low + act_high), 0.5 * (act_high - act_low)

        obs_norm = TrackingPooledObsNorm(args.num_envs, raw_obs_shape, clip=None)
        agent = PreRMSNormResV2Agent(raw_obs_dim, act_dim, args, device)
        host_policy = agent.make_host_policy(args.num_envs)
        host_policy.refresh()
        host_policy.init_episodes(rng)

        transfer = RolloutTransfer(
            args.num_steps, args.num_envs, raw_obs_shape, device,
            store_transition_observations=True, non_blocking=True,
            fields={"observations": raw_obs_shape, "actions": (act_dim,)},
        )
        resources.callback(transfer.close)

        timer, start_time = PhaseTimer(), time.perf_counter()
        suppress = np.zeros(args.num_envs, dtype=bool)
        if args.stagger_phases:
            horizon = episode_horizon(args.env_id)
            warm = run_phase_warmup(
                envs, obs_norm=obs_norm,
                act_fn=lambda _o: np.ascontiguousarray(
                    act_mid + act_half * rng.uniform(-1.0, 1.0, (args.num_envs, act_dim)).astype(np.float32)
                ),
                horizon=horizon, phase_offsets=compute_phase_offsets(args.num_envs, horizon, args.seed),
                seed=args.seed, rew_norm=None,
            )
            next_obs_norm, global_step, suppress = warm.next_obs, warm.transitions, warm.suppress_mask
        else:
            raw_obs, _ = envs.reset(seed=args.seed)
            next_obs_norm, global_step = obs_norm.normalize(raw_obs), 0

        raw_obs_curr = obs_norm.raw.copy()
        agent.sync_obs_stats(obs_norm)
        writer.add_scalar("timing/warmup_s", time.perf_counter() - start_time, global_step)

        num_iterations = max(0, (args.total_timesteps - global_step) // (args.num_envs * args.num_steps))
        next_eval_step = args.eval_freq if args.eval_freq > 0 else 0
        next_ckpt_step = args.checkpoint_interval if args.checkpoint_interval > 0 else 0
        last_saved_step, last_logged = -1, {}
        train_start_time, train_start_step = time.perf_counter(), global_step
        act_std_t = torch.zeros((), device=device, dtype=torch.float32)
        update_times_ms, rollout_times_ms = [], []

        for iteration in range(1, num_iterations + 1):
            if stopping["signal"] is not None:
                break
            allow_policy = agent.replay.size >= args.learning_starts
            t_roll0 = time.perf_counter()
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    if allow_policy:
                        policy_action = host_policy.act_rollout(
                            lift_obs_np(next_obs_norm, raw_obs_curr, args.obs_lift), rng, args.exploration_noise
                        )
                    else:
                        policy_action = rng.uniform(-1.0, 1.0, size=(args.num_envs, act_dim)).astype(np.float32)
                    env_action = np.ascontiguousarray(act_mid + act_half * policy_action, dtype=np.float32)
                with timer.span("env", use_cuda=False):
                    raw_next_obs, raw_reward, terms, truncs, infos = rollout_step(env_action)
                with timer.span("rollout", use_cuda=False):
                    next_obs_norm, _ = obs_norm.normalize_step(raw_next_obs, terms, truncs, infos)
                    transfer.push(
                        step, raw_reward, terms, truncs,
                        transition_observations=obs_norm.raw_transition,
                        observations=raw_obs_curr, actions=policy_action,
                    )
                    raw_obs_curr[...] = obs_norm.raw
                    global_step += args.num_envs
                    if np.count_nonzero(terms) or np.count_nonzero(truncs):
                        final_infos = infos.get("final_info", ())
                        for idx_i in map(int, np.flatnonzero(np.logical_or(terms, truncs))):
                            host_policy.on_episode_reset(idx_i, rng)
                            if idx_i < len(final_infos) and final_infos[idx_i] and "episode" in final_infos[idx_i]:
                                if suppress[idx_i]:
                                    suppress[idx_i] = False
                                else:
                                    ep_r = float(final_infos[idx_i]["episode"]["r"][0])
                                    writer.add_scalar("charts/episodic_return", ep_r, global_step)
                                    writer.add_scalar("charts/episodic_length", int(final_infos[idx_i]["episode"]["l"][0]), global_step)
                                    if idx_i == 0:
                                        writer.add_scalar("charts/env0_return", ep_r, global_step)
            roll_ms = (time.perf_counter() - t_roll0) * 1000.0

            t_upd0 = time.perf_counter()
            with timer.span("update"):
                batch = transfer.upload()
                obs_te, actions_te = batch.fields["observations"], batch.fields["actions"]
                s_flat, a_flat = obs_te.reshape(-1, raw_obs_dim), actions_te.reshape(-1, act_dim)
                s_next_flat = batch.transition_observations.reshape(-1, raw_obs_dim)
                r_flat, term_flat = batch.rewards.reshape(-1), batch.terminations.reshape(-1)
                next_a_te, has_next_te = compute_rollout_next_actions(actions_te, batch.terminations, batch.truncations)

                agent.sync_obs_stats(obs_norm)
                if allow_policy:
                    act_std_t = agent.measure_rollout_act_std(obs_te, actions_te)
                prefit_ev = agent.compute_prefit_ev(s_flat, a_flat, s_next_flat, r_flat, term_flat)
                agent.replay.add_batch(
                    s_flat, a_flat, s_next_flat, r_flat, term_flat,
                    next_a_te.reshape(-1, act_dim), has_next_te.reshape(-1),
                )
                did_update = agent.replay.size >= args.learning_starts
                if did_update:
                    agent.run_updates(args.critic_updates_per_rollout)
                    host_policy.refresh()
                    if args.explore_mode == "actor_bng" and args.target_act_std > 0.0:
                        probe_raw = obs_te[:32, 0].detach().cpu().numpy()
                        host_policy.calibrate_on_probe(
                            lift_obs_np(obs_norm.freeze_normalize(probe_raw), probe_raw, args.obs_lift)
                        )
            if did_update:
                update_times_ms.append((time.perf_counter() - t_upd0) * 1000.0)
                rollout_times_ms.append(roll_ms)

            should_log = did_update and (iteration % args.log_interval_rollouts == 0 or iteration == num_iterations)
            should_diag = did_update and (
                iteration % args.diag_interval_rollouts == 0
                or iteration == num_iterations
                or "critic/h2_eff_rank" not in last_logged
            )
            if should_log or should_diag:
                mt = {
                    "critic/encoder_loss": agent.metrics[0], "critic/loss": agent.metrics[1],
                    "critic/q_mean": agent.metrics[2], "critic/absolute_td": agent.metrics[3],
                    "critic/priority_floor_fraction": agent.metrics[4], "actor/loss": agent.metrics[6],
                    "critic/prefit_ev": prefit_ev, "bng/tau_a": agent.bng.tau_a, "bng/act_std": act_std_t,
                    "bng/hessian_align": agent.bng.metrics[0], "bng/quad_norm": agent.bng.metrics[1],
                    "bng/tr_scale": agent.bng.metrics[2], "bng/max_cond": agent.bng.compute_max_cond(),
                }
                if args.traj_max_backup:
                    mt["leap/replay_max_frac"] = agent.metrics[8]
                if args.nonlocal_pull:
                    mt.update({"leap/nl_jump_frac": agent.metrics[9], "leap/nl_w_mean": agent.metrics[10], "leap/nl_grad_ratio": agent.metrics[11]})
                if should_diag:
                    mt.update(agent.compute_diagnostics())
                gathered = gather_metrics(mt)
                for k, v in gathered.items():
                    if k != "critic/prefit_ev" and not math.isfinite(v):
                        raise FloatingPointError(f"nonfinite metric {k}: {v}")
                    writer.add_scalar(k, v, global_step)
                writer.add_scalar("bng/c_exp", host_policy.c_exp, global_step)
                last_logged.update(gathered)
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                writer.add_scalar("charts/SPS", sps, global_step)
                writer.add_scalar("training/replay_size", agent.replay.size, global_step)
                writer.add_scalar("training/updates", agent.training_steps, global_step)
                for phase_name, st in timer.summary().items():
                    writer.add_scalar(f"timing/{phase_name}_s", st["total_s"], global_step)
                timer.reset()

            if args.eval_freq > 0 and global_step >= next_eval_step:
                with timer.span("eval", use_cuda=False):
                    em = evaluate_with_q_telemetry(
                        agent, host_policy, obs_norm, eval_envs, args.obs_lift,
                        act_mid, act_half, eval_seed=args.seed + 1000, gamma=args.gamma,
                    )
                for k, v in em.items():
                    writer.add_scalar(k, v, global_step)
                summary["eval_returns"].append((global_step, em["eval/episodic_return"], em["eval/episodic_length"]))
                summary["last_eval"] = em
                sps = (global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6)
                print(
                    f"[pre_rms_v2|wd={args.critic_weight_decay:.2f}|{args.explore_mode}|b1={int(args.traj_max_backup)}] "
                    f"step={global_step} eval_ret={em['eval/episodic_return']:.1f} overest={em['eval/q_overest_ratio']:.3f} "
                    f"SPS={int(sps)} tau_a={last_logged.get('bng/tau_a', 0.0):.2f} "
                    f"h2_rank={last_logged.get('critic/h2_eff_rank', 0.0):.2f} "
                    f"h2_norm={last_logged.get('critic/h2_norm', 0.0):.1f} "
                    f"dead1={last_logged.get('critic/dead_q1_frac', 0.0):.4f} dead2={last_logged.get('critic/dead_q2_frac', 0.0):.4f} "
                    f"g1s={last_logged.get('critic/g1_std', 0.0):.2f} g2s={last_logged.get('critic/g2_std', 0.0):.2f} "
                    f"u2s={last_logged.get('critic/u2_std', 0.0):.2f} "
                    f"upW=({last_logged.get('critic/up1_wnorm', 0.0):.2f},{last_logged.get('critic/up2_wnorm', 0.0):.2f}) "
                    f"dn1W={last_logged.get('critic/down1_wnorm', 0.0):.2f} q3W={last_logged.get('critic/q3_wnorm', 0.0):.2f} "
                    f"r=({last_logged.get('critic/r1', 0.0):.2f},{last_logged.get('critic/r2', 0.0):.2f}) "
                    f"p=({last_logged.get('critic/p1', 0.0):.2f},{last_logged.get('critic/p2', 0.0):.2f}) "
                    f"align={last_logged.get('bng/hessian_align', 1.0):.3f} "
                    f"act_std={last_logged.get('bng/act_std', 0.0):.3f}",
                    flush=True,
                )
                while next_eval_step <= global_step:
                    next_eval_step += args.eval_freq

            if args.save_model and ((args.checkpoint_interval > 0 and global_step >= next_ckpt_step) or stopping["signal"] is not None):
                tag = "signal" if stopping["signal"] is not None else f"step_{global_step}"
                summary["checkpoints"].append(str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, iteration), tag)))
                last_saved_step = global_step
                while args.checkpoint_interval > 0 and next_ckpt_step <= global_step:
                    next_ckpt_step += args.checkpoint_interval

        if args.save_model and global_step != last_saved_step:
            tag = "signal" if stopping["signal"] is not None else "final"
            summary["checkpoints"].append(str(save_checkpoint(run_dir, agent.checkpoint_state(obs_norm, global_step, num_iterations), tag)))

        med_upd = float(np.median(update_times_ms)) if update_times_ms else 0.0
        med_roll = float(np.median(rollout_times_ms)) if rollout_times_ms else 0.0
        summary.update(
            global_step=global_step, training_steps=agent.training_steps, replay_size=agent.replay.size,
            last_logged=last_logged, update_ms_per_rollout=med_upd, rollout_ms_per_rollout=med_roll,
            total_ms_per_rollout=med_upd + med_roll,
            sps=(global_step - train_start_step) / max(time.perf_counter() - train_start_time, 1e-6),
            agent=agent, host_policy=host_policy,
        )
    return summary


if __name__ == "__main__":
    train(tyro.cli(Args))
