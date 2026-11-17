"""Why do v1's timescales not move? Bounded v1 run (S1 config) with sampled per-parameter ObGD steps.

Every `--sample-every` steps one update is bracketed to record its real per-block L1 step and per-unit nu
step; at the end units are binned by decay time. Also: does masked HalfCheetah pay for history at all,
measured as held-out ridge R2 of velocity and return-to-go from stacks of masked observations.
"""
import argparse

import numpy as np
import torch

from cleanrl.ppo_continuous_action_rtu_stream_ac_v1 import POSITION_DIMS, Args, StreamActorCritic, mask_velocities
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm


def ridge_r2(features, targets, split, ridge=1e-3):
    mean_x, mean_y = features[:split].mean(0), targets[:split].mean(0)
    x, y = features - mean_x, targets - mean_y
    a = x[:split].T @ x[:split] + ridge * split * np.eye(x.shape[1])
    w = np.linalg.solve(a, x[:split].T @ y[:split])
    residual = ((y[split:] - x[split:] @ w) ** 2).sum(0)
    total = (y[split:] ** 2).sum(0)
    return 1.0 - residual.sum() / max(total.sum(), 1e-12)


def stack(signal, k, valid_from):
    return np.concatenate([signal[valid_from - lag:len(signal) - lag] for lag in range(k)], axis=1)


def binned(network, sums, count, drift, h2, s2, g2):
    p = network.params()
    tau = p["nu_log"].neg().exp().cpu().numpy()
    head = p["head_w"].abs().sum(0).cpu().numpy()
    n = network.units
    edges = (0, 2, 8, 64, 1e9)
    print("  tau-bin units | rms|h| rms|S_nu| rms|g_nu| mean|dnu_log| net_drift coherence | head_col_L1 |h|*col")
    for low, high in zip(edges, edges[1:]):
        members = np.flatnonzero((tau >= low) & (tau < high))
        if not members.size:
            print(f"  [{low},{high}) 0")
            continue
        rms_h = np.sqrt(h2[members] / count).mean()
        rms_s = np.sqrt(s2[members] / count).mean()
        rms_g = np.sqrt(g2[members] / count).mean()
        step = (sums[members] / count).mean()
        net = np.abs(drift[members]).mean()
        coherence = net / max(step * count * SAMPLE_EVERY, 1e-30)
        column = (head[members] + head[n + members]).mean()
        print(f"  [{low},{high}) {members.size:3d} | {rms_h:.3g} {rms_s:.3g} {rms_g:.3g} {step:.3g} {net:.3g} {coherence:.3g} "
              f"| {column:.3g} {rms_h * column:.3g}")


SAMPLE_EVERY = 256


def main():
    global SAMPLE_EVERY
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500000)
    parser.add_argument("--sample-every", type=int, default=256)
    parser.add_argument("--history-steps", type=int, default=30000)
    options = parser.parse_args()
    SAMPLE_EVERY = options.sample_every
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    args = Args(seed=1, mask_velocities=True, history="rtrl")
    position_dims = POSITION_DIMS[args.env_id]
    envs = make_mujoco_vector_env(args.env_id, 1, num_threads=1)
    obs_dim, act_dim = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]
    low, high = envs.single_action_space.low, envs.single_action_space.high
    obs_norm, reward_norm = VectorObsNorm(1, (obs_dim,)), VectorRewardNorm(1, args.gamma)
    model = StreamActorCritic(obs_dim, act_dim, args).to("cuda")
    array, pinned = model.stage_array()
    rng = np.random.Generator(np.random.PCG64(args.seed))
    noise = np.empty(act_dim, dtype=np.float32)

    def upload():
        model.inputs.data.copy_(pinned, non_blocking=True)

    raw, _ = envs.reset(seed=args.seed)
    first = obs_norm.normalize(raw).copy()
    first[:, position_dims:] = 0.0
    rng.standard_normal(out=noise, dtype=np.float32)
    model.stage(array, first[0], first[0], noise, 0.0, 0.0, 0.0)
    upload()
    model.act()
    step_fn = torch.compile(model.step, mode="reduce-overhead")
    networks = {"pi": model.actor, "v": model.critic}
    initial = {k: net.params()["nu_log"].cpu().numpy().copy() for k, net in networks.items()}
    for key, net in networks.items():
        tau = np.exp(-initial[key])
        print(f"init tau {key}: p10 {np.percentile(tau, 10):.2f} p50 {np.percentile(tau, 50):.2f} "
              f"p90 {np.percentile(tau, 90):.2f} max {tau.max():.1f}")
    names = [name for name, *_ in model.actor.slices]
    block_sum = {k: {n: 0.0 for n, *_ in net.slices} for k, net in networks.items()}
    unit_step = {k: np.zeros(net.units) for k, net in networks.items()}
    h2 = {k: np.zeros(net.units) for k, net in networks.items()}
    s2 = {k: np.zeros(net.units) for k, net in networks.items()}
    g2 = {k: np.zeros(net.units) for k, net in networks.items()}
    samples = 0
    history = []
    keep_from = options.steps - options.history_steps

    for step in range(1, options.steps + 1):
        action = np.maximum(np.minimum(model.action.cpu().numpy(), high), low)
        raw, rewards, terms, truncs, infos = envs.step(action[None])
        done = bool(terms[0] or truncs[0])
        next_obs, transition = obs_norm.normalize_step(raw, terms, truncs, infos)
        reward = reward_norm.normalize(rewards, terms)[0]
        next_obs, transition = next_obs.copy(), transition.copy()
        if step > keep_from:
            history.append((transition[0].copy(), float(rewards[0]), done))
        mask_velocities(next_obs, transition, position_dims)
        rng.standard_normal(out=noise, dtype=np.float32)
        model.stage(array, transition[0], next_obs[0], noise, reward, float(terms[0]), float(done))
        upload()
        sample = step % options.sample_every == 0
        if sample:
            before = {k: net.theta.data.cpu().numpy().copy() for k, net in networks.items()}
        step_fn()
        if sample:
            # theta moved by step t's update; h, S and g were recomputed for t+1. All unbiased over samples.
            for key, net in networks.items():
                change = np.abs(net.theta.data.cpu().numpy() - before[key])
                for name, start, end, _ in net.slices:
                    block_sum[key][name] += float(change[start:end].sum())
                start, end = next((s, e) for n, s, e, _ in net.slices if n == "nu_log")
                unit_step[key] += change[start:end]
                h2[key] += (net.h_re.data.square() + net.h_im.data.square()).cpu().numpy()
                s2[key] += (net.n_re.data.square() + net.n_im.data.square()).cpu().numpy()
                g2[key] += net.g.data[start:end].square().cpu().numpy()
            samples += 1

    print(f"\nran {options.steps} steps, {samples} sampled updates")
    for key, net in networks.items():
        total = sum(block_sum[key].values())
        shares = sorted(((v / total, n) for n, v in block_sum[key].items()), reverse=True)
        print(f"\n{key}: mean sampled ||dtheta||_1 {total / samples:.4g}; step share: "
              + " ".join(f"{n}={100 * share:.2f}%" for share, n in shares))
        nu_log = net.params()["nu_log"].cpu().numpy()
        tau = np.exp(-nu_log)
        drift = nu_log - initial[key]
        print(f"  final tau p10 {np.percentile(tau, 10):.2f} p50 {np.percentile(tau, 50):.2f} p90 {np.percentile(tau, 90):.2f} "
              f"max {tau.max():.1f}; |drift nu_log| max {np.abs(drift).max():.3g}, mean signed {drift.mean():.3g}")
        binned(net, unit_step[key], samples, drift, h2[key], s2[key], g2[key])

    # Does the task pay for history? Observations here are normalized, unmasked; positions are what's seen.
    observations = np.stack([row[0] for row in history])
    rewards = np.array([row[1] for row in history])
    ends = np.array([row[2] for row in history])
    returns = np.zeros(len(rewards))
    trailing = 0.0
    for index in reversed(range(len(rewards))):
        trailing = rewards[index] + args.gamma * (0.0 if ends[index] else trailing)
        returns[index] = trailing
    usable = len(rewards) - 500
    positions, velocities = observations[:, :position_dims], observations[:, position_dims:]
    print("\nheld-out ridge R2 from k stacked masked observations (one policy, last "
          f"{options.history_steps} steps, ignores episode cuts in the stack):")
    for k in (1, 2, 3, 4, 8, 16, 32, 64):
        valid = 64
        features = stack(positions, k, valid)
        split = int(0.7 * (usable - valid))
        velocity_r2 = ridge_r2(features[:usable - valid], velocities[valid:usable], split)
        return_r2 = ridge_r2(features[:usable - valid], returns[valid:usable, None], split)
        full = np.concatenate((observations[valid:usable], features[:usable - valid]), axis=1)
        full_r2 = ridge_r2(full, returns[valid:usable, None], split)
        print(f"  k={k:3d}: velocity R2 {velocity_r2:.3f}; return-to-go R2 from positions {return_r2:.3f}; "
              f"from full obs + stack {full_r2:.3f}")
    envs.close()


if __name__ == "__main__":
    main()
