# MB-SALE-Beta v2 + pinned planner demonstration (diagnostic, demo_v1).
#
# Question: is reaching the rolling/somersault basin the only bottleneck, or can the learner
# also fail to VALUE or HOLD that basin after it has seen it?
#
# Learner: the unchanged MB-SALE-Beta v2 (Agent/Trainer imported verbatim). It is off-policy:
# Retrace critic and pathwise Beta actor over a 64-rollout ring. So "pre-load the replay buffer"
# is literal here. --demo-actions replays a saved MPPI action sequence in gym HalfCheetah-v4
# (reset seed=1) and stores the 1000 transitions in a slot of the ring that is never evicted
# and never recency-decayed. Its (128, 16) slot is filled by 16 overlapping contiguous
# 128-step windows that together cover steps 0..999. The planner is deterministic, so the
# behavior density is a delta and the Retrace traces are c = lambda * min(1, pi/mu) = 0. The
# demo gets exact one-step TD(0) targets for the current policy, so the critic learns
# Q^pi on demo (s, a) without bias. The actor optimizes Q at the demo states under the same KL
# trust region as every other replay state.
#
# Diagnostics:
#   rotation/*: pitch rate and net rotations per episode from the training envs.
#   demo/*:     the critic's value of the demo actions against the policy's own actions at demo states.
#   hold/*:     the deterministic policy rolled out from mid-roll demo states (set_state), which
#               tests whether it can keep the basin once it is placed inside it.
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
from torch.distributions import Beta
from torch.utils.tensorboard import SummaryWriter
import tyro

from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v1 import (
    HostWideBetaActor,
    MultiBatchTrajectoryRing,
    TrackingObsNorm,
    exact_beta_kl_per_state,
    make_training_env,
    raw_transition_observations,
)
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v2 import Args as V2Args
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v2 import (
    V2Agent,
    V2MultiBatchTrainer,
    beta_concentrations_full_torque_host,
    validate_args,
)
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm

PITCH_IDX = 1  # obs = qpos[1:] (rootz, rooty, ...) + qvel; rooty is the unwrapped pitch hinge
PITCH_RATE_IDX = 10  # qvel[2] = rooty angular velocity
TWO_PI = 2.0 * math.pi


@dataclass
class Args(V2Args):
    demo_actions: str = ""
    """path to a (1000, act_dim) .npy action sequence replayed from reset(seed=demo_seed); empty disables"""
    demo_seed: int = 1
    demo_weight: float = 1.0
    """constant recency weight of the pinned demo slot (fresh rollout = 1.0; full ring sums to ~25)"""
    hold_eval_every: int = 250_000
    hold_eval_starts: str = "150,350,550"
    """demo time indices whose (qpos, qvel) seed the hold test"""
    hold_eval_steps: int = 300


def replay_demo(path: str, env_id: str, seed: int):
    """Replay an action sequence in a fresh gym env and record every transition plus physics state."""
    actions = np.load(path).astype(np.float64)
    env = gym.make(env_id)
    obs, _ = env.reset(seed=seed)
    data = env.unwrapped.data
    rec = {k: [] for k in ("obs", "next", "act", "rew", "term", "trunc", "qpos", "qvel")}
    for a in actions:
        rec["qpos"].append(data.qpos.copy())
        rec["qvel"].append(data.qvel.copy())
        nxt, r, term, trunc, _ = env.step(a)
        for k, v in zip(("obs", "next", "act", "rew", "term", "trunc"), (obs, nxt, a, r, term, trunc)):
            rec[k].append(v)
        obs = nxt
        if term or trunc:
            break
    env.close()
    demo = {k: np.asarray(v) for k, v in rec.items()}
    if not np.all(np.isfinite(demo["next"])):
        raise FloatingPointError("demo replay produced nonfinite observations")
    return demo


def demo_slot_fields(demo, num_steps: int, num_envs: int):
    """Pack an N-step trajectory into one (T, E) slot of E overlapping contiguous windows covering 0..N-1."""
    n = len(demo["rew"])
    if n < num_steps:
        raise ValueError(f"demo has {n} steps < num_steps={num_steps}")
    starts = np.rint(np.linspace(0, n - num_steps, num_envs)).astype(np.int64)
    idx = starts[None, :] + np.arange(num_steps)[:, None]  # (T, E)
    f32 = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32))  # noqa: E731
    native = np.clip((demo["act"][idx] + 1.0) * 0.5, 1e-5, 1.0 - 1e-5)
    return {
        "raw_observations": f32(demo["obs"][idx]),
        "raw_next": f32(demo["next"][idx]),
        "native_actions": f32(native),
        "raw_rewards": f32(demo["rew"][idx]),
        "terminations": f32(demo["term"][idx]),
        "truncations": f32(demo["trunc"][idx]),
    }, idx


class DemoAnchoredRing(MultiBatchTrajectoryRing):
    """MultiBatchTrajectoryRing with `demo_slots` pinned slots at the front: never overwritten or decayed."""

    def __init__(self, history_span, num_steps, num_envs, history_decay, state_dim, action_dim, device, demo_slots: int):
        super().__init__(history_span + demo_slots, num_steps, num_envs, history_decay, state_dim, action_dim, device)
        self.ring_span = int(history_span)
        self.demo_slots = int(demo_slots)
        self.ring_ptr = 0
        self.num_real_slots = 0
        self.num_slots = 0  # demo slots count only once loaded

    @torch.no_grad()
    def load_demo(self, fields, weight: float):
        if self.demo_slots != 1:
            raise ValueError("load_demo packs exactly one slot")
        B = self.batch_size
        device = self.raw_obs.device
        self.raw_obs[0].copy_(fields["raw_observations"].to(device))
        self.raw_next[0].copy_(fields["raw_next"].to(device))
        self.native_actions[0].copy_(fields["native_actions"].to(device))
        self.raw_rewards[0].copy_(fields["raw_rewards"].to(device))
        self.env_ids[0].zero_()  # pooled obs statistics: every env row is identical
        self.terminations[0].copy_(fields["terminations"].to(device))
        self.truncations[0].copy_(fields["truncations"].to(device))
        # Deterministic behavior -> pi/mu = 0 -> log_rho clamps to -10 -> Retrace c ~ 0 (TD(0) targets).
        self.beh_logprob[0].fill_(1e4)
        self.recency_weight[:B].fill_(weight)
        self.raw_priority[:B].fill_(1.0)
        self.eff_priority[:B].fill_(weight)
        self.num_slots = self.demo_slots
        self.size = self.num_slots * B
        self.last.fill_(self.size - 1)
        self.refresh_cdfs()

    @torch.no_grad()
    def add(self, fields, terminations: torch.Tensor, truncations: torch.Tensor):
        device = self.raw_obs.device
        D = self.demo_slots if self.num_slots >= self.demo_slots else 0
        slot = D + self.ring_ptr
        start, end = slot * self.batch_size, (slot + 1) * self.batch_size
        real_lo = D * self.batch_size
        if self.num_real_slots == 0:
            init_p = torch.ones((), device=device)
        else:
            p0 = self.last_slot * self.batch_size
            prev_p = self.raw_priority[p0 : p0 + self.batch_size]
            init_p = torch.minimum(prev_p.max(), 2.5 * prev_p.mean()).clamp_min(1.0)
            self.recency_weight[real_lo : self.size].mul_(self.history_decay)
            self.eff_priority[real_lo : self.size].mul_(self.history_decay)

        self.raw_obs[slot].copy_(fields["raw_observations"])
        self.raw_next[slot].copy_(fields["raw_next"])
        nat = fields["native_actions"]
        self.native_actions[slot].copy_(nat)
        self.raw_rewards[slot].copy_(fields["raw_rewards"].squeeze(-1))
        self.env_ids[slot].copy_(fields["env_ids"].squeeze(-1).long())
        self.terminations[slot].copy_(terminations)
        self.truncations[slot].copy_(truncations)
        beh_lp = Beta(fields["behavior_alpha"], fields["behavior_beta"], validate_args=False).log_prob(nat).sum(-1)
        self.beh_logprob[slot].copy_(beh_lp)
        self.recency_weight[start:end].fill_(1.0)
        self.raw_priority[start:end].fill_(init_p)
        self.eff_priority[start:end].fill_(init_p)

        self.last_slot = slot
        self.ring_ptr = (self.ring_ptr + 1) % self.ring_span
        self.num_real_slots = min(self.num_real_slots + 1, self.ring_span)
        self.num_slots = D + self.num_real_slots
        self.size = self.num_slots * self.batch_size
        self.last.fill_(self.size - 1)
        self.refresh_cdfs()


class HoldEvaluator:
    """Deterministic policy-mean rollouts from demo physics states, batched across start points."""

    def __init__(self, env_id: str, demo, starts, steps: int, seed: int):
        self.envs = [gym.make(env_id) for _ in starts]
        self.starts, self.steps, self.seed, self.demo = list(starts), int(steps), seed, demo
        self.dt = float(self.envs[0].unwrapped.dt)
        ends = [min(s + self.steps, len(demo["rew"])) for s in self.starts]
        # Demo reference over the same windows (reward per step, |pitch rate|, rotations).
        self.ref_reward = float(np.mean([demo["rew"][s:e].mean() for s, e in zip(self.starts, ends)]))
        self.ref_pitch_rate = float(np.mean([np.abs(demo["obs"][s:e, PITCH_RATE_IDX]).mean() for s, e in zip(self.starts, ends)]))
        self.ref_rotations = float(
            np.mean([(demo["obs"][e - 1, PITCH_IDX] - demo["obs"][s, PITCH_IDX]) / TWO_PI for s, e in zip(self.starts, ends)])
        )

    def close(self):
        for env in self.envs:
            env.close()

    @torch.no_grad()
    def __call__(self, agent: V2Agent, obs_norm: TrackingObsNorm, device):
        mean = obs_norm.means[0].astype(np.float64)
        scale = np.sqrt(obs_norm.variances[0].astype(np.float64) + obs_norm.epsilon)
        raw = []
        for env, s in zip(self.envs, self.starts):
            env.reset(seed=self.seed)
            env.unwrapped.set_state(self.demo["qpos"][s], self.demo["qvel"][s])
            raw.append(env.unwrapped._get_obs())
        raw = np.stack(raw)
        start_pitch = raw[:, PITCH_IDX].copy()
        alive = np.ones(len(self.envs), dtype=bool)
        rew_sum = np.zeros(len(self.envs))
        rate_sum = np.zeros(len(self.envs))
        n = np.zeros(len(self.envs))
        last_pitch = start_pitch.copy()
        for _ in range(self.steps):
            x = torch.as_tensor(np.clip((raw - mean) / scale, -10.0, 10.0), dtype=torch.float32, device=device)
            a, b = agent.policy(x)
            act = (2.0 * a / (a + b) - 1.0).cpu().numpy().astype(np.float64)
            for i, env in enumerate(self.envs):
                if not alive[i]:
                    continue
                o, r, term, trunc, _ = env.step(act[i])
                raw[i] = o
                rew_sum[i] += r
                rate_sum[i] += abs(o[PITCH_RATE_IDX])
                n[i] += 1
                last_pitch[i] = o[PITCH_IDX]
                if term or trunc or not np.all(np.isfinite(o)):
                    alive[i] = False
        n = np.maximum(n, 1)
        return {
            "hold/reward_per_step": float((rew_sum / n).mean()),
            "hold/mean_abs_pitch_rate": float((rate_sum / n).mean()),
            "hold/net_rotations": float(((last_pitch - start_pitch) / TWO_PI).mean()),
            "hold/ref_reward_per_step": self.ref_reward,
            "hold/ref_mean_abs_pitch_rate": self.ref_pitch_rate,
            "hold/ref_net_rotations": self.ref_rotations,
        }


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

    demo = replay_demo(args.demo_actions, args.env_id, args.demo_seed) if args.demo_actions else None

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
        agent = V2Agent(envs, args).to(device)
        buffer = DemoAnchoredRing(
            args.history_span,
            args.num_steps,
            args.num_envs,
            args.history_decay,
            agent.state_dim,
            agent.action_dim,
            device,
            demo_slots=1 if demo is not None else 0,
        )
        hold_eval = None
        if demo is not None:
            fields, _ = demo_slot_fields(demo, args.num_steps, args.num_envs)
            buffer.load_demo(fields, args.demo_weight)
            demo_return = float(demo["rew"].sum())
            demo_rot = float((demo["next"][-1, PITCH_IDX] - demo["obs"][0, PITCH_IDX]) / TWO_PI)
            writer.add_scalar("demo/replay_return", demo_return, 0)
            writer.add_scalar("demo/replay_net_rotations", demo_rot, 0)
            print(f"demo replay: steps={len(demo['rew'])} return={demo_return:.1f} net_rotations={demo_rot:.1f}", flush=True)
            starts = [int(s) for s in args.hold_eval_starts.split(",") if s.strip()]
            hold_eval = HoldEvaluator(args.env_id, demo, starts, args.hold_eval_steps, args.demo_seed)
            resources.callback(hold_eval.close)
        trainer = V2MultiBatchTrainer(agent, buffer, args, device)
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
        ep_start_pitch = obs_norm.raw[:, PITCH_IDX].astype(np.float64).copy()
        next_hold = args.hold_eval_every

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            trainer.set_schedules(global_step)
            host_actor.refresh()
            abs_rate_sum = 0.0
            max_rate = 0.0
            inverted = 0
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    observations = next_obs_np
                    raw_observations = obs_norm.raw.copy()
                    native, actions, beh_alpha, beh_beta = act(observations)
                    rate = np.abs(raw_observations[:, PITCH_RATE_IDX])
                    abs_rate_sum += float(rate.sum())
                    max_rate = max(max_rate, float(rate.max()))
                    inverted += int(np.count_nonzero(np.cos(raw_observations[:, PITCH_IDX]) < 0.0))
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
                done_idx = np.flatnonzero(np.logical_or(terminated, truncated))
                for index in done_idx:
                    rotations = (float(raw_transition[index, PITCH_IDX]) - ep_start_pitch[index]) / TWO_PI
                    ep_start_pitch[index] = float(obs_norm.raw[index, PITCH_IDX])
                    info = infos["final_info"][index] if "final_info" in infos else None
                    if not (info and "episode" in info):
                        continue
                    if suppress[index]:
                        suppress[index] = False
                        continue
                    value = float(info["episode"]["r"])
                    writer.add_scalar("charts/episodic_return", value, global_step)
                    writer.add_scalar("charts/episodic_length", float(info["episode"]["l"]), global_step)
                    writer.add_scalar("rotation/episode_net_rotations", rotations, global_step)
                    print(f"global_step={global_step}, episodic_return={value}, net_rotations={rotations:.2f}")

            n_obs = args.num_steps * args.num_envs
            writer.add_scalar("rotation/mean_abs_pitch_rate", abs_rate_sum / n_obs, global_step)
            writer.add_scalar("rotation/max_abs_pitch_rate", max_rate, global_step)
            writer.add_scalar("rotation/inverted_fraction", inverted / n_obs, global_step)

            with timer.span("transfer"), torch.no_grad():
                batch = transfer.upload()
                trainer.set_normalizers(obs_norm)
                buffer.add(batch.fields, batch.terminations, batch.truncations)
            if stopping["signal"] is not None:
                break

            if buffer.num_real_slots >= args.min_slots:
                with timer.span("update"):
                    avg_metrics = trainer.train_rollout()
            else:
                avg_metrics = None

            if hold_eval is not None and avg_metrics is not None and global_step >= next_hold:
                with timer.span("hold_eval"):
                    for name, value in hold_eval(agent, obs_norm, device).items():
                        writer.add_scalar(name, value, global_step)
                next_hold += args.hold_eval_every

            if iteration % log_every == 0 and avg_metrics is not None:
                with timer.span("diagnostics"), torch.no_grad():
                    s0 = buffer.last_slot * buffer.batch_size
                    e0 = s0 + buffer.batch_size
                    b_obs = trainer.cached_obs[s0:e0]
                    b_zs = trainer.cached_zs[s0:e0]
                    b_alpha = batch.fields["behavior_alpha"].reshape(buffer.batch_size, d)
                    b_beta = batch.fields["behavior_beta"].reshape(buffer.batch_size, d)
                    cur_alpha, cur_beta = agent.policy(b_obs, b_zs)
                    post_kl = exact_beta_kl_per_state(b_alpha, b_beta, cur_alpha, cur_beta).mean()
                    tot_conc = cur_alpha + cur_beta
                    phys_std = 2.0 * (cur_alpha * cur_beta / (tot_conc.square() * (tot_conc + 1.0))).sqrt()
                    mean_abs_action = (2.0 * (cur_alpha / tot_conc) - 1.0).abs().mean()
                    b_vals = trainer.critic_view(b_obs, trainer.cached_actions[s0:e0], b_zs).mean(-1)
                    b_next_obs = trainer.cached_next_obs[s0:e0]
                    b_next_zs = agent.fixed_encoder.zs(b_next_obs)
                    na, nb = agent.policy(b_next_obs, b_next_zs)
                    mean_next_act = 2.0 * (na / (na + nb)) - 1.0
                    next_vals = trainer.critic_view(b_next_obs, mean_next_act, b_next_zs).mean(-1)
                    _, gae_ret = gae_fn(
                        batch.fields["raw_rewards"].squeeze(-1),
                        b_vals.view(args.num_steps, args.num_envs),
                        batch.terminations,
                        batch.truncations,
                        next_vals.view(args.num_steps, args.num_envs),
                        args.gamma,
                        args.gae_lambda,
                    )
                    eff_c = trainer.last_retrace_c
                    eff_h = 1.0 / (1.0 - args.gamma * eff_c).clamp_min(1e-4)
                    extra = {}
                    if demo is not None:
                        Bd = buffer.batch_size
                        d_obs, d_zs = trainer.cached_obs[:Bd], trainer.cached_zs[:Bd]
                        d_act = trainer.cached_actions[:Bd]
                        q_demo = trainer.critic_view(d_obs, d_act, d_zs).mean(-1)
                        da, db = agent.policy(d_obs, d_zs)
                        pi_act = 2.0 * (da / (da + db)) - 1.0
                        q_pi = trainer.critic_view(d_obs, pi_act, d_zs).mean(-1)
                        demo_p = buffer.eff_priority[:Bd].sum() / buffer.eff_priority[: buffer.size].sum()
                        extra = {
                            "demo/q_demo_action": q_demo.mean(),
                            "demo/q_policy_action": q_pi.mean(),
                            "demo/q_gap_demo_minus_policy": (q_demo - q_pi).mean(),
                            "demo/target_mean": trainer.cached_targets[:Bd].mean(),
                            "demo/onpolicy_q_mean": b_vals.mean(),
                            "demo/policy_action_l1": (pi_act - d_act).abs().mean(),
                            "demo/obs_clamped_fraction": (d_obs.abs() >= 10.0).float().mean(),
                            "demo/critic_sample_share": demo_p,
                        }
                    logged = gather_metrics({
                        **{f"train/{name}": val for name, val in zip(trainer.metric_names, avg_metrics)},
                        "losses/post_update_kl": post_kl,
                        "losses/explained_variance": explained_variance(b_vals, gae_ret.flatten()),
                        "policy/std_mean": phys_std.mean(),
                        "policy/concentration_mean": tot_conc.mean(),
                        "policy/mean_abs_action": mean_abs_action,
                        "policy/nu_target": trainer.log_nu_target_buf.exp(),
                        "policy/ucb_beta": trainer.ucb_beta_buf,
                        "retrace/mean_c": eff_c,
                        "retrace/eff_horizon": eff_h,
                        "awr/pos_fraction": trainer.last_awr_pos_frac,
                        "critic/target_clip_fraction": trainer.last_clip_frac,
                        **extra,
                    })
                for name, value in logged.items():
                    if name != "losses/explained_variance" and not np.isfinite(value):
                        raise FloatingPointError(f"nonfinite metric {name}")
                    writer.add_scalar(name, value, global_step)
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
