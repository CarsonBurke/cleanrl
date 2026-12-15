"""Frozen-policy one-step Epinet audit on epinet_preference_audit.py's saved panel.

Run through mlq. Each setting sees the same seed-1 actions and reset stream.
The evaluation pairs and their returns are never added to replay. Intervals
resample the 16 environment lanes, conditional on the single fitted network.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import tyro
from scipy.special import logsumexp, ndtr

from cleanrl import ppo_continuous_action_sepclip_epinet_probe_multistep_v9 as old

LANES = 16
AGES = (60, 150, 270, 366, 445, 504)
STEPS = 960
BATCHES = 12
CHUNK = 256


def tensor(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


@torch.no_grad()
def verify_panel(agent, panel, choices, batch, reference, gamma):
    """Recompute all 96 original first-fit contrasts and 16 perturbations."""
    def action_basis(obs, native):
        alpha, beta = (1 + torch.nn.functional.softplus(agent.actor(obs))).chunk(2, dim=1)
        basis = torch.cat((obs, torch.ones_like(obs[:, :1])), 1)
        return (basis[:, :, None] * old.beta_basis(alpha, beta, native)[:, None, :]).flatten(1)

    obs, native, rewards, following, terms, _ = batch
    probe = old.Probe(old.Args(), obs.shape[1], native.shape[1], "cuda")
    flat = torch.cat((obs, following[-LANES:]))
    phi = probe.state_basis(flat, agent.critic.features(flat))
    zeros = terms.view(STEPS, LANES)
    wild = old.cluster_weights(zeros, zeros, probe.rank, torch.Generator(device="cuda").manual_seed(1), 8)
    _, _, _, coef, perturb, info, _ = old.bellman_fit(
        phi[:-LANES], phi[LANES:], action_basis(obs, native), rewards, gamma, wild
    )
    if info != 0:
        raise ArithmeticError("First reference Bellman fit was singular")
    contrasts = action_basis(panel, choices[0]) - action_basis(panel, choices[1])
    recreated = contrasts @ torch.cat((coef, perturb), 1)
    torch.testing.assert_close(recreated, tensor(reference), atol=2e-4, rtol=2e-4)
    print(f"Verified held-out contrasts against first TD fit, max error {(recreated-tensor(reference)).abs().max():.3g}")


@torch.no_grad()
def collect(checkpoint, reference, local=False):
    """Reuse the exact previous audit stream and keep all 12 batches on device."""
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if data["args"]["env_id"] != "HalfCheetah-v4" or data["args"]["gamma"] != 0.99:
        raise ValueError("Expected the HalfCheetah-v4 checkpoint with gamma=0.99")
    stats = data["obs_norm"]
    centers = stats["means"].numpy()
    scales = np.sqrt(stats["variances"].numpy() + 1e-8)

    def normalize(obs):
        return np.clip((obs - centers) / scales, -10, 10).astype(np.float32)

    rng = np.random.default_rng(1)
    # The old script never sampled an action at the training horizon. Draw
    # that extra SARSA action from a separate stream to preserve every reset.
    tail_rng = np.random.default_rng(np.random.SeedSequence(1).spawn(1)[0])
    env = old.make_mujoco_vector_env("HalfCheetah-v4", LANES, num_threads=2)
    try:
        agent = old.Agent(env).cuda()
        agent.load_state_dict(data["model"])
        agent.eval()
        actor = old.ResidualHostMirror(agent.actor, LANES)
        sampler = old.make_beta_sampler(LANES, 6, -np.ones(6, np.float32), np.ones(6, np.float32))
        raw, _ = env.reset(seed=1)
        anchors, actions = [], []
        for t in range(AGES[-1] + 1):
            obs = normalize(raw)
            if t in AGES:
                anchors.append(obs)
                actions.append(np.stack([sampler(actor(obs), rng)[0].copy() for _ in range(2)]))
            raw, *_ = env.step(sampler(actor(obs), rng)[1])
        panel = tensor(np.concatenate(anchors))
        choices = tensor(np.concatenate(actions, axis=1))
        stream = []
        for i in range(BATCHES):
            raw, _ = env.reset(seed=int(rng.integers(1 << 30)))
            observations = np.empty((STEPS + 1, LANES, 17), np.float32)
            native = np.empty((STEPS + 1, LANES, 6), np.float32)
            rewards = np.empty((STEPS, LANES), np.float32)
            observations[0] = normalize(raw)
            for t in range(STEPS):
                native[t], physical = sampler(actor(observations[t]), rng)
                raw, rewards[t], term, trunc, _ = env.step(physical)
                if term.any() or trunc.any():
                    raise RuntimeError("Unexpected boundary in the fixed 960-step audit sample")
                observations[t + 1] = normalize(raw)
            native[-1] = sampler(actor(observations[-1]), tail_rng)[0]
            x, a, r = tensor(observations).flatten(0, 1), tensor(native).flatten(0, 1), tensor(rewards).flatten()
            stream.append((x[:-LANES], a[:-LANES], r, x[LANES:], torch.zeros_like(r), a[LANES:]))
            if i == 0:
                verify_panel(agent, panel, choices, stream[0], reference, data["args"]["gamma"])
        if local:
            from cleanrl.shared.epinet_q import policy_coordinates

            def encode(state, action):
                alpha, beta = (1 + torch.nn.functional.softplus(agent.actor(state))).chunk(2, dim=-1)
                return policy_coordinates(action, alpha, beta)

            choices = encode(panel, choices)
            stream = [(s, encode(s, a), r, nxt, term, encode(nxt, tail))
                      for s, a, r, nxt, term, tail in stream]
        return panel, choices, stream
    finally:
        env.close()


def interval(values):
    """Cluster bootstrap the six repeated visits to each simulator lane."""
    by_lane = values.reshape(-1, LANES).mean(0)
    indices = np.random.default_rng(1).integers(LANES, size=(4000, LANES))
    return np.quantile(by_lane[indices].mean(1), (0.025, 0.975)).round(5).tolist()


def predictive_scores(gaps, observed, se):
    # A draw of the entire Q function implies a joint vector of differences.
    # Convolve with the estimated noise of each simulated mean. This is a
    # continuous log score in raw return units, not a categorical KL metric.
    standardized = (observed - gaps) / se
    log_density = -0.5 * standardized**2 - np.log(se * np.sqrt(2 * np.pi))
    nll = np.log(len(gaps)) - logsumexp(log_density, axis=0)
    group_density = log_density.reshape(len(gaps), len(AGES), LANES).sum(1)
    joint = (np.log(len(gaps)) - logsumexp(group_density, axis=0)) / len(AGES)
    cdf = ndtr(standardized).mean(0)
    covered = (cdf >= 0.025) & (cdf <= 0.975)
    return {
        "gap_sd_rms": float(np.sqrt(gaps.var(0, ddof=1).mean())),
        "coverage95": float(covered.mean()),
        "coverage95_interval": interval(covered),
        "gap_nll": float(nll.mean()),
        "joint_nll_per_pair": float(joint.mean()),
        "joint_nll_interval": interval(joint),
    }, joint


def score(q, samples):
    """Preserve both marginal laws exactly in the broken-pairing control."""
    truth = samples.mean(0)
    se = samples.std(0, ddof=1) / np.sqrt(len(samples))
    if not np.isfinite(q).all() or not np.all(se > 0):
        raise ValueError("Expected finite Q draws and positive Monte Carlo standard errors")
    gaps = q[:, 0] - q[:, 1]
    shuffled = q[:, 0] - np.random.default_rng(1).permuted(q[:, 1], axis=0)
    shared_stats, shared_joint = predictive_scores(gaps, truth, se)
    shuffled_stats, shuffled_joint = predictive_scores(shuffled, truth, se)
    mu = gaps.mean(0)
    error = mu - truth
    resolved = np.abs(truth) > 2 * se
    sign = mu * truth > 0
    halves = np.split(samples, 2)
    corrected = (mu - halves[0].mean(0)) * (mu - halves[1].mean(0))
    vs_zero = error**2 - truth**2
    return {
        "pairs": len(truth),
        "resolved": int(resolved.sum()),
        "mc_se_rms": float(np.sqrt(np.mean(se**2))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "corrected_mse": float(corrected.mean()),
        "corrected_mse_interval": interval(corrected),
        "mse_minus_zero": float(vs_zero.mean()),
        "mse_minus_zero_interval": interval(vs_zero),
        "sign": float(sign.mean()),
        "sign_interval": interval(sign),
        "resolved_sign": float(sign[resolved].mean()) if resolved.any() else None,
        "shared": shared_stats,
        "shuffled": shuffled_stats,
        "joint_nll_delta_interval": interval(shared_joint - shuffled_joint),
    }


def main(
    checkpoint: Path,
    prior_scales: tuple[float, ...] = (1.0, 0.0),
    updates_per_batch: int = STEPS * LANES,
    draws: int = 1024,
    label: str = "neural",
    local: bool = False,
    bootstrap: bool = False,
):
    """Run matched prior ablations against the saved 128-continuation panel."""
    from cleanrl.shared.epinet_q import Learner

    if not prior_scales or any(not np.isfinite(s) or s < 0 for s in prior_scales):
        raise ValueError("Expected nonnegative prior scales")
    if updates_per_batch < STEPS * LANES // CHUNK or draws < 2:
        raise ValueError("Need at least one update per replay chunk and at least two evaluation draws")
    old.configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    label += ("-local" if local else "") + ("-bootstrap" if bootstrap else "")
    started = time.perf_counter()
    with np.load(checkpoint.with_suffix(".preferences-128.npz")) as archive:
        samples = archive["samples"]
        if samples.shape != (128, LANES * len(AGES)):
            raise ValueError("Unexpected preference panel dimensions")
        panel, choices, stream = collect(checkpoint, archive["horizon_1"][0], local)
    torch.cuda.synchronize()
    print(f"Collected {STEPS*LANES*BATCHES} training transitions in {time.perf_counter()-started:.2f}s")
    z = torch.randn(draws, 2, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    chunks = STEPS * LANES // CHUNK
    for scale in prior_scales:
        torch.manual_seed(1)
        start = time.perf_counter()
        learner = Learner(panel.shape[1], choices.shape[2], prior_scale=scale, bootstrap=bootstrap)
        output = {"z": z.cpu().numpy(), "panel": panel.cpu().numpy(), "choices": choices.cpu().numpy()}
        for count, batch in enumerate(stream, 1):
            for j in range(chunks):
                part = slice(j * CHUNK, (j + 1) * CHUNK)
                learner.add(*(x[part] for x in batch))
                steps = (j + 1) * updates_per_batch // chunks - j * updates_per_batch // chunks
                loss = learner.train_steps(steps)
            last_loss = float(loss)
            print(f"prior={scale:g} batch={count}/{BATCHES} loss={last_loss:.5g} "
                  f"elapsed={time.perf_counter()-start:.2f}s", flush=True)
            if count in (1, 4, BATCHES):
                with torch.no_grad():
                    x, a = panel.repeat(2, 1), choices.flatten(0, 1)
                    q = torch.cat([learner.predict(x, a, chunk) for chunk in z.split(256)])
                    if q.shape != (draws, 2 * len(panel)):
                        raise ValueError(f"Unexpected Q output shape {q.shape}")
                    result = q.reshape(draws, 2, len(panel)).cpu().double().numpy()
                metrics = score(result, samples)
                metrics.update(prior_scale=scale, local=local, bootstrap=bootstrap, transitions=count * STEPS * LANES,
                               updates=count * updates_per_batch, last_loss=last_loss,
                               seconds=time.perf_counter() - start)
                print(json.dumps(metrics, allow_nan=False), flush=True)
                output[f"q_{count}"] = result
                output[f"metrics_{count}"] = json.dumps(metrics)
                path = checkpoint.with_suffix(f".{label}-prior{scale:g}-u{updates_per_batch}.npz")
                np.savez(path, **output)
        del learner


if __name__ == "__main__":
    tyro.cli(main)
