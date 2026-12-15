"""Evaluate projected Bellman Q differences against paired HalfCheetah continuations.

Use mlq. Freeze an existing policy and use distinct reset streams for independent
critic fits and held-out probes. Raw rewards keep all estimates in return units.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import tyro
from scipy.special import betaincinv
from torch.nn import functional as F

from cleanrl import ppo_continuous_action_sepclip_epinet_probe_multistep_v9 as model
from cleanrl.shared.sampling import beta_concentrations_host


@torch.no_grad()
def main(checkpoint: Path, batches: int = 4):
    if batches < 1:
        raise ValueError("batches must be positive")
    model.configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert data["args"]["env_id"] == "HalfCheetah-v4"
    stats = data["obs_norm"]
    centers = stats["means"].numpy()
    scales = np.sqrt(stats["variances"].numpy() + 1e-8)
    lanes = len(centers)
    rng = np.random.default_rng(1)
    gpu = torch.Generator(device="cuda").manual_seed(1)
    gamma = data["args"]["gamma"]
    env = model.make_mujoco_vector_env("HalfCheetah-v4", lanes, num_threads=2)

    def normalize(obs, repeats=1):
        rows = obs.reshape(repeats, lanes, -1)
        return np.clip((rows - centers) / scales, -10, 10).astype(np.float32).reshape(len(obs), -1)

    def tensor(array):
        return torch.as_tensor(array, device="cuda", dtype=torch.float32)

    def basis(obs):
        return torch.cat((obs, torch.ones_like(obs[:, :1])), 1)

    def action_basis(obs, native):
        alpha, beta = (1 + F.softplus(agent.actor(obs))).chunk(2, dim=1)
        return (basis(obs)[:, :, None] * model.beta_basis(alpha, beta, native)[:, None, :]).flatten(1)

    try:
        agent = model.Agent(env).cuda()
        agent.load_state_dict(data["model"])
        agent.eval()
        actor = model.ResidualHostMirror(agent.actor, lanes)
        sampler = model.make_beta_sampler(lanes, 6, -np.ones(6, np.float32), np.ones(6, np.float32))
        probe = model.Probe(model.Args(), 17, 6, "cuda")
        raw, _ = env.reset(seed=1)
        anchors = []
        for t in range(505):
            obs = normalize(raw)
            if t in (60, 150, 270, 366, 445, 504):
                states = []
                for wrapper in env.envs:
                    d = wrapper.unwrapped.data
                    states.append((d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy(), d.time))
                first = np.stack([sampler(actor(obs), rng)[0].copy() for _ in range(2)])
                anchors.append((obs, states, first))
            raw, *_ = env.step(sampler(actor(obs), rng)[1])
        panel = tensor(np.concatenate([item[0] for item in anchors]))
        choices = tensor(np.concatenate([item[2] for item in anchors], axis=1))
        contrasts = action_basis(panel, choices[0]) - action_basis(panel, choices[1])
        estimates = {1: [], 16: []}
        steps = 960
        for fit in range(12):
            # These are independent data batches for one seed-1 checkpoint.
            raw, _ = env.reset(seed=int(rng.integers(1 << 30)))
            observations = np.empty((steps + 1, lanes, 17), np.float32)
            actions = np.empty((steps, lanes, 6), np.float32)
            rewards = np.empty((steps, lanes), np.float32)
            observations[0] = normalize(raw)
            for t in range(steps):
                native, physical = sampler(actor(observations[t]), rng)
                actions[t] = native
                raw, rewards[t], term, trunc, _ = env.step(physical)
                assert not term.any() and not trunc.any()
                observations[t+1] = normalize(raw)
            flat = tensor(observations).flatten(0, 1)
            phi = probe.state_basis(flat, agent.critic.features(flat))
            action = action_basis(flat[:-lanes], tensor(actions).flatten(0, 1))
            r = tensor(rewards)
            zeros = torch.zeros_like(r)
            batch = SimpleNamespace(terminations=zeros, truncations=zeros, rewards=r)
            for horizon in estimates:
                total, endpoint = model.n_step_inputs(batch, phi[lanes:], gamma, horizon)
                wild = model.cluster_weights(zeros, zeros, probe.rank, gpu, max(8, horizon))
                _, _, _, coef, perturb, info, _ = model.bellman_fit(phi[:-lanes], endpoint, action, total, gamma, wild)
                assert info == 0
                estimates[horizon].append((contrasts @ torch.cat((coef, perturb), 1)).cpu().numpy())
        print("Fitted 12 independent batches for each horizon", flush=True)
    finally:
        env.close()

    # Branch each state into two first actions. Couple future actions with the
    # same uniforms but evaluate each state's own conditional Beta quantiles.
    repeats = 32
    branches = model.make_mujoco_vector_env("HalfCheetah-v4", 2 * lanes * repeats, num_threads=2)
    results = []
    try:
        actor = model.ResidualHostMirror(agent.actor, branches.num_envs)
        for j, (obs, states, first) in enumerate(anchors * batches):
            branches.reset(seed=1)
            for i, wrapper in enumerate(branches.envs):
                qpos, qvel, warm, time = states[i % lanes]
                base = wrapper.unwrapped
                base.set_state(qpos, qvel)
                base.data.qacc_warmstart[:] = warm
                base.data.time = time
            action = np.repeat(first, repeats, axis=0).reshape(-1, 6) * 2 - 1
            returns = np.zeros(branches.num_envs, np.float64)
            for t in range(448):
                raw, reward, terms, truncs, _ = branches.step(action)
                assert not terms.any() and not truncs.any()
                returns += gamma**t * reward
                alpha, beta = beta_concentrations_host(actor(normalize(raw, 2 * repeats)))
                uniform = rng.random((repeats * lanes, 6))
                action = (2 * betaincinv(alpha, beta, np.tile(uniform, (2, 1))) - 1).astype(np.float32)
            pair = returns.reshape(2, repeats, lanes)
            results.append(pair[0] - pair[1])
            print(f"Completed paired panel {j+1}/{len(anchors) * batches}", flush=True)
    finally:
        branches.close()

    samples = np.concatenate(results, axis=1).reshape(repeats, batches, -1).reshape(repeats * batches, -1)
    truth = samples.mean(0)
    se = samples.std(0, ddof=1) / np.sqrt(samples.shape[0])
    clear = np.abs(truth) > 2 * se
    print(f"pairs={truth.size} resolved={clear.sum()} return_gap_rms={np.mean(truth**2)**0.5:.4g} MC_SE_rms={np.mean(se**2)**0.5:.4g}")
    output = {"samples": samples}
    # Resampling whole simulator lanes preserves dependence between the
    # six anchor ages. Resample entire fits independently of the panel.
    resample = np.random.default_rng(1)
    lane_ids = resample.integers(lanes, size=(2000, lanes))
    fit_ids = resample.integers(12, size=(2000, 12))
    for horizon, trials in estimates.items():
        trials = np.stack(trials)
        output[f"horizon_{horizon}"] = trials
        mu = trials[:, :, 0]
        std = trials[:, :, 1:].std(2)
        error = mu - truth
        covered = np.abs(error) <= 1.96 * np.sqrt(std**2 + se**2)
        sign = mu * truth > 0
        high = (np.abs(mu) > 2 * std) & clear
        # Cross-product of two independent rollout half-means removes MC
        # variance in expectation, though the resulting MSE can be negative.
        first, second = np.split(samples, 2)
        corrected = (mu - first.mean(0)) * (mu - second.mean(0))
        def interval(values):
            by_lane = values.reshape(len(trials), -1, lanes).mean(1)
            draws = by_lane[fit_ids[:, :, None], lane_ids[:, None, :]].mean((1, 2))
            return np.quantile(draws, [0.025, 0.975]).round(4)
        print(f"corrected_MSE={corrected.mean():.4g} interval={interval(corrected)} "
              f"sign_interval={interval(sign)}")
        print(f"horizon={horizon} rmse={np.mean(error**2)**0.5:.4g} "
              f"mean_fit_rmse={np.mean(error.mean(0)**2)**0.5:.4g} "
              f"refit_sd={np.mean(mu.var(0,ddof=1))**0.5:.4g} bootstrap_sd={np.mean(std**2)**0.5:.4g} "
              f"coverage={covered.mean():.3f} sign_accuracy={sign.mean():.3f} "
              f"resolved_accuracy={sign[:,clear].mean() if clear.any() else float('nan'):.3f} confident_resolved={high.sum()} "
              f"confident_accuracy={sign[high].mean() if high.any() else float('nan'):.3f}")
    np.savez(checkpoint.with_suffix(f".preferences-{samples.shape[0]}.npz"), **output)


if __name__ == "__main__":
    tyro.cli(main)
