# MB-SALE-Beta v2 + pitch-phase observation encoding (pitchphase_v1).
#
# Finding behind this version (demo_v1): HalfCheetah's observation contains the unwrapped root
# pitch hinge angle qpos[2]. It grows without bound while the body rotates (79 rotations is
# ~500 rad). Pooled normalization with a non-rotating policy's statistics puts it at the +-10
# clip within a fraction of a turn, so a learner cannot tell where in a rotation it is.
# Here the agent observes [sin(pitch), cos(pitch)] in place of the raw angle, before
# normalization. This removes that barrier and leaves the learner unchanged (V2 Agent/Trainer
# are imported verbatim).
#
# --roll-start-envs K (hold diagnostic): the last K envs begin every episode from a random
# mid-roll (qpos, qvel) of the physical dt-robust MPPI trajectory via set_state. This supplies
# on-policy data inside the rolling basin with no off-policy demo transitions. Returns and
# rotation stats are logged separately: charts/* + rotation/* are NORMAL-reset envs only, and
# charts/*_rollstart + rotation_roll/* are the roll-start envs.
#
# hold/*: the deterministic policy rolled out from mid-roll demo states, as in demo_v1.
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
from cleanrl.mb_sale_beta.ppo_continuous_action_mb_sale_beta_v2_demo_v1 import replay_demo
from cleanrl.shared.ppo_loop import explained_variance, gather_metrics, get_gae_fn
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.staggered_envs import compute_phase_offsets, episode_horizon, run_phase_warmup
from cleanrl.shared.timing import PhaseTimer
from cleanrl.shared.vector_norm import VectorRewardNorm

PITCH_IDX = 1  # raw obs = qpos[1:] (rootz, rooty, ...) + qvel; rooty is the unwrapped pitch hinge
PITCH_RATE_IDX = 10  # raw obs qvel[2]
TWO_PI = 2.0 * math.pi


@dataclass
class Args(V2Args):
    roll_start_envs: int = 0
    """last K envs reset into random mid-roll physical-demo states on every episode (0 disables)"""
    roll_demo_actions: str = "benchmarks/hc_ceiling_v1/actions_robustB_H40_N512_T0.1_S0.7_I1.npy"
    """physical (dt-robust) planner actions; replayed for roll-start states and the hold test"""
    roll_demo_seed: int = 1
    roll_start_min: int = 150
    roll_start_max: int = 950
    hold_eval_every: int = 250_000
    hold_eval_starts: str = "150,350,550"
    hold_eval_steps: int = 300


def encode_pitch_phase(raw: np.ndarray) -> np.ndarray:
    """(..., 17) raw HalfCheetah obs -> (..., 18) with pitch replaced by [sin, cos]."""
    p = raw[..., PITCH_IDX : PITCH_IDX + 1]
    return np.concatenate((raw[..., :PITCH_IDX], np.sin(p), np.cos(p), raw[..., PITCH_IDX + 1 :]), axis=-1)


class PitchPhaseVectorEnv:
    """Vector-env adapter: pitch-phase encoding + optional mid-roll set_state starts for the last K envs.

    Keeps the raw (pre-encoding) current observation in `raw` and the raw final observation of
    each finished episode in `final_raw`, so rotation diagnostics use the unwrapped angle.
    """

    def __init__(self, envs, roll_envs: int = 0, roll_states=None, roll_range=(0, 1), seed: int = 0):
        self.env = envs
        self.num_envs = envs.num_envs
        dim = envs.single_observation_space.shape[0] + 1
        self.single_observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), np.float64)
        self.observation_space = gym.vector.utils.batch_space(self.single_observation_space, self.num_envs)
        self.single_action_space = envs.single_action_space
        self.action_space = envs.action_space
        self.roll_mask = np.zeros(self.num_envs, dtype=bool)
        if roll_envs:
            self.roll_mask[self.num_envs - roll_envs :] = True
        self.roll_states = roll_states
        self.roll_range = roll_range
        self.rng = np.random.default_rng(seed + 7919)
        self.raw = np.zeros((self.num_envs, dim - 1))
        self.final_raw = np.zeros((self.num_envs, dim - 1))

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _inject(self, index: int) -> np.ndarray:
        qpos, qvel = self.roll_states
        t = int(self.rng.integers(*self.roll_range))
        base = self.env.envs[index].unwrapped
        base.set_state(qpos[t], qvel[t])
        return base._get_obs()

    def reset(self, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        obs = np.array(obs, dtype=np.float64, copy=True)
        for i in np.flatnonzero(self.roll_mask):
            obs[i] = self._inject(i)
        self.raw[...] = obs
        return encode_pitch_phase(obs), info

    def reset_at(self, index, **kwargs):
        if hasattr(self.env, "reset_at"):
            obs, info = self.env.reset_at(index, **kwargs)
        else:
            obs, info = self.env.envs[index].reset(**kwargs)
        obs = np.asarray(obs, dtype=np.float64)
        if self.roll_mask[index]:
            obs = self._inject(index)
        self.raw[index] = obs
        return encode_pitch_phase(obs), info

    def step(self, actions):
        obs, rewards, terms, truncs, infos = self.env.step(actions)
        obs = np.array(obs, dtype=np.float64, copy=True)
        done = np.flatnonzero(np.logical_or(terms, truncs))
        if done.size:
            finals = np.array(infos["final_observation"], dtype=object, copy=True)
            for i in done:
                self.final_raw[i] = finals[i]
                finals[i] = encode_pitch_phase(np.asarray(finals[i], dtype=np.float64))
                if self.roll_mask[i]:
                    obs[i] = self._inject(i)
            infos = dict(infos)
            infos["final_observation"] = finals
        self.raw[...] = obs
        return encode_pitch_phase(obs), rewards, terms, truncs, infos

    def close(self):
        self.env.close()


class HoldEvaluator:
    """Deterministic policy-mean rollouts from demo physics states, batched across start points."""

    def __init__(self, env_id: str, demo, starts, steps: int, seed: int):
        self.envs = [gym.make(env_id) for _ in starts]
        self.starts, self.steps, self.seed, self.demo = list(starts), int(steps), seed, demo
        ends = [min(s + self.steps, len(demo["rew"])) for s in self.starts]
        self.ref = {
            "hold/ref_reward_per_step": float(np.mean([demo["rew"][s:e].mean() for s, e in zip(self.starts, ends)])),
            "hold/ref_mean_abs_pitch_rate": float(
                np.mean([np.abs(demo["obs"][s:e, PITCH_RATE_IDX]).mean() for s, e in zip(self.starts, ends)])
            ),
            "hold/ref_net_rotations": float(
                np.mean([(demo["obs"][e - 1, PITCH_IDX] - demo["obs"][s, PITCH_IDX]) / TWO_PI for s, e in zip(self.starts, ends)])
            ),
        }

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
        last_pitch = start_pitch.copy()
        alive = np.ones(len(self.envs), dtype=bool)
        rew_sum, rate_sum, n = (np.zeros(len(self.envs)) for _ in range(3))
        for _ in range(self.steps):
            x = np.clip((encode_pitch_phase(raw) - mean) / scale, -10.0, 10.0)
            a, b = agent.policy(torch.as_tensor(x, dtype=torch.float32, device=device))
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
            **self.ref,
        }


def main():
    args = validate_args(tyro.cli(Args))
    if args.env_id != "HalfCheetah-v4":
        raise ValueError("pitch-phase encoding indexes HalfCheetah-v4 observations")
    if not (0 <= args.roll_start_envs < args.num_envs):
        raise ValueError("0 <= roll_start_envs < num_envs required (normal-reset envs must remain)")
    configure_runtime(cudnn_deterministic=args.torch_deterministic, matmul_precision="high", allow_tf32=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    horizon = episode_horizon(args.env_id) if args.staggered_starts and args.num_envs > 1 else 0
    args.num_iterations = (args.total_timesteps - horizon * args.num_envs) // args.batch_size
    if args.num_iterations <= 0:
        raise ValueError("total_timesteps must cover warmup and at least one rollout")

    demo = replay_demo(args.roll_demo_actions, args.env_id, args.roll_demo_seed)
    if not (0 <= args.roll_start_min < args.roll_start_max <= len(demo["rew"])):
        raise ValueError("roll_start range must lie inside the demo")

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
        envs = PitchPhaseVectorEnv(
            make_training_env(args, run_name),
            roll_envs=args.roll_start_envs,
            roll_states=(demo["qpos"], demo["qvel"]),
            roll_range=(args.roll_start_min, args.roll_start_max),
            seed=args.seed,
        )
        resources.callback(envs.close)
        roll_mask = envs.roll_mask
        agent = V2Agent(envs, args).to(device)
        buffer = MultiBatchTrajectoryRing(
            args.history_span, args.num_steps, args.num_envs, args.history_decay, agent.state_dim, agent.action_dim, device
        )
        starts = [int(s) for s in args.hold_eval_starts.split(",") if s.strip()]
        hold_eval = HoldEvaluator(args.env_id, demo, starts, args.hold_eval_steps, args.roll_demo_seed)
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
        ep_start_pitch = envs.raw[:, PITCH_IDX].copy()
        next_hold = args.hold_eval_every
        groups = [("rotation", ~roll_mask)] + ([("rotation_roll", roll_mask)] if roll_mask.any() else [])

        for iteration in range(1, args.num_iterations + 1):
            if stopping["signal"] is not None:
                break
            trainer.set_schedules(global_step)
            host_actor.refresh()
            rate_sum = {g: 0.0 for g, _ in groups}
            rate_max = {g: 0.0 for g, _ in groups}
            inverted = {g: 0 for g, _ in groups}
            for step in range(args.num_steps):
                with timer.span("rollout", use_cuda=False):
                    observations = next_obs_np
                    raw_observations = obs_norm.raw.copy()
                    native, actions, beh_alpha, beh_beta = act(observations)
                    rate = np.abs(envs.raw[:, PITCH_RATE_IDX])
                    upside = np.cos(envs.raw[:, PITCH_IDX]) < 0.0
                    for g, mask in groups:
                        rate_sum[g] += float(rate[mask].sum())
                        rate_max[g] = max(rate_max[g], float(rate[mask].max()))
                        inverted[g] += int(np.count_nonzero(upside[mask]))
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
                for index in np.flatnonzero(np.logical_or(terminated, truncated)):
                    rotations = (envs.final_raw[index, PITCH_IDX] - ep_start_pitch[index]) / TWO_PI
                    ep_start_pitch[index] = envs.raw[index, PITCH_IDX]
                    info = infos["final_info"][index] if "final_info" in infos else None
                    if not (info and "episode" in info):
                        continue
                    if suppress[index]:
                        suppress[index] = False
                        continue
                    value = float(info["episode"]["r"])
                    suffix, group = ("_rollstart", "rotation_roll") if roll_mask[index] else ("", "rotation")
                    writer.add_scalar(f"charts/episodic_return{suffix}", value, global_step)
                    writer.add_scalar(f"charts/episodic_length{suffix}", float(info["episode"]["l"]), global_step)
                    writer.add_scalar(f"{group}/episode_net_rotations", rotations, global_step)
                    print(f"global_step={global_step}, episodic_return{suffix}={value}, net_rotations={rotations:.2f}")

            for g, mask in groups:
                n_obs = args.num_steps * int(mask.sum())
                writer.add_scalar(f"{g}/mean_abs_pitch_rate", rate_sum[g] / n_obs, global_step)
                writer.add_scalar(f"{g}/max_abs_pitch_rate", rate_max[g], global_step)
                writer.add_scalar(f"{g}/inverted_fraction", inverted[g] / n_obs, global_step)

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

            if avg_metrics is not None and global_step >= next_hold:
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
                    if roll_mask.any():
                        q_te = b_vals.view(args.num_steps, args.num_envs)
                        rm = torch.as_tensor(roll_mask, device=device)
                        extra = {"rollstart/q_mean_roll_envs": q_te[:, rm].mean(), "rollstart/q_mean_normal_envs": q_te[:, ~rm].mean()}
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
