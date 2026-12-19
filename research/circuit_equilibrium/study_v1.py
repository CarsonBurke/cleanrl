"""Seed-one causal structure, decision and dynamics experiments on CUDA."""
import json
import math
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from equilibrium_v1 import Circuit

CUTS = [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)]
D = 4
SHAPE = (D,) * 4
DEVICE = dict(device="cuda", dtype=torch.float64)


def product(a, b, c, d):
    return torch.einsum("ni,nj,nk,nl->nijkl", a, b, c, d).flatten(1)


def record(label, **data):
    line = json.dumps(dict(label=label, **data), allow_nan=False)
    print(line, flush=True)
    with (Path(writer.log_dir) / "results.jsonl").open("a") as f:
        print(line, file=f)
    for k, v in data.items():
        if isinstance(v, (float, int)):
            writer.add_scalar(f"{label}/{k}", v, data.get("n", 0))
    writer.flush()


def fit(label, x, y, test, target, cuts=CUTS, local=False, cost=0.04):
    model = Circuit(SHAPE, cuts, cost)
    model.observe(x, y)
    stats = model.settle(local=local)
    error = (model.predict(test) - target).square().mean()
    record(label, n=len(y), mse=float(error), **stats)
    return model


def ridge(x, y, penalty):
    gram = x.T @ x
    gram.diagonal().add_(len(y) * penalty)
    return torch.linalg.solve(gram, x.T @ y)


def memory():
    # A single stream. At time t only samples t, t-1, t-7 and t-31 enter.
    # Hidden pairing (0,2)|(1,3) has rank one, both other cuts have rank 16.
    stream = torch.randn(9000, D, **DEVICE).sign()
    a, b, c, d = [stream[31-lag:9000-lag] for lag in (0, 1, 7, 31)]
    u, v = [torch.linalg.qr(torch.randn(D, D, **DEVICE))[0] / math.sqrt(D) for _ in range(2)]
    truth = ((a @ u) * c).sum(1) * ((b @ v) * d).sum(1)
    design = product(a, b, c, d)
    test, target = design[800:], truth[800:]
    noisy = truth + 0.1 * torch.randn_like(truth)
    for n in (128, 512):
        x, y = design[:n], noisy[:n]
        base = fit("all", x, y, test, target)
        for k in range(3):
            restricted = fit(f"without_{k}", x, y, test, target, CUTS[:k] + CUTS[k+1:])
            delta = restricted.stats["objective"] - base.stats["objective"]
            frozen = base.v - base.w[k][base.inverse[k]]
            loss = 0.5 * (y - x @ frozen).square().mean() + base.cost * (base.mass.sum() - base.mass[k].sum())
            record(f"credit_{k}", n=n, lower=delta-restricted.stats["gap"],
                   upper=delta+base.stats["gap"], frozen=float(loss)-base.stats["objective"])
        record("controls", n=n, dead_mse=float(target.square().mean()),
               ridge_mse=float((test @ ridge(x, y, 0.04) - target).square().mean()))
        if n == 512:
            fit("local", x, y, test, target, local=True)
            dup = fit("duplicate", x, y, test, target, CUTS + [CUTS[1]])
            record("redundancy", n=n, drift=float((dup.predict(test)-base.predict(test)).square().mean()),
                   combined=float(dup.mass[[1, 3]].sum()), original=float(base.mass[1].sum()))
            response = base.susceptibility()
            record("geometry", n=n, fixed_point_error=float((response @ (base.drive/n)-base.v).norm()))


def optimistic_gain(model, features, response, budget):
    """Feasible changes along a new product and a conditional response.

    The query itself is rank one under every cut. Adding t times that atom
    costs at most lambda*t*||query|| plus the exact quadratic loss change.
    For existing modes use the quadratic upper bound at fixed mass.
    """
    norm2 = features.square().sum(1)
    gram = model.gram / model.n
    residual = model.drive / model.n - gram @ model.v
    curvature = ((features @ gram) * features).sum(1).clamp_min(0)
    slope = model.cost * norm2.sqrt() - features @ residual
    # At equilibrium slope >= 0. Replacing a negative value by 0 is conservative.
    slope = slope.relu()
    birth = norm2 * (2 * budget) / (slope + (slope.square() + 2 * budget * curvature).sqrt()).clamp_min(1e-14)
    # Recenter at the exact conditional optimum, including any solver error.
    center = response @ (model.drive / model.n)
    variance = ((features @ response) * features).sum(1).clamp_min(0)
    live = features @ (center - model.v) + (2 * budget * variance).sqrt()
    return torch.maximum(live, birth)


def decisions():
    # Common contexts, full potential outcomes held outside the learner.
    # Reveal exactly one noisy reward per round, then re-equilibrate in blocks.
    size, arms, batch = 4096, 8, 64
    context = torch.randn(size, 3, D, **DEVICE).sign()
    actions = torch.randn(arms, D, **DEVICE)
    actions = actions / actions.norm(dim=1, keepdim=True) * math.sqrt(D)
    a, b, c = [p.repeat_interleave(arms, 0) for p in context.unbind(1)]
    x = product(a, b, c, actions.repeat(size, 1)).view(size, arms, -1)
    teacher = torch.randn(2, D, D, **DEVICE) / D
    reward = (((a @ teacher[0]) * c).sum(1) * ((b @ teacher[1]) * actions.repeat(size, 1)).sum(1)).view(size, arms)
    observed = reward + 0.3 * torch.randn_like(reward)
    random_arm = torch.randint(arms, (size,), device="cuda")
    for policy in ("greedy", "isotropic", "adaptive", "birth"):
        model = Circuit(SHAPE, CUTS, 0.04)
        regret = reward.new_zeros(())
        for start in range(0, size, batch):
            rows = torch.arange(start, start + batch, device="cuda")
            features = x[rows].flatten(0, 1)
            if start < 128:
                choice = random_arm[rows]
            else:
                score = model.predict(features)
                if policy == "birth":
                    score += optimistic_gain(model, features, model.susceptibility(), 0.18 / model.n)
                elif policy != "greedy":
                    if policy == "adaptive":
                        response = model.susceptibility()
                    else:
                        gram = model.gram / model.n
                        gram.diagonal().add_(model.cost)
                        response = torch.cholesky_inverse(torch.linalg.cholesky(gram))
                    var = ((features @ response) * features).sum(1) / model.n
                    score += 0.6 * var.clamp_min(0).sqrt()
                choice = score.view(batch, arms).argmax(1)
            regret += (reward[rows].amax(1) - reward[rows, choice]).sum()
            model.observe(x[rows, choice], observed[rows, choice])
            stats = model.settle(tolerance=1e-5, limit=512)
            record(policy, n=model.n, regret=float(regret), **stats)


def dynamics():
    # Independent episodes. Four groups: pose, velocity, selected controls,
    # lagged velocity. Predict change in forward velocity across a control step.
    env = gym.make("HalfCheetah-v4")
    rng = np.random.default_rng(1)
    episodes = []
    try:
        for episode in range(12):
            obs, _ = env.reset(seed=1 if episode == 0 else None)
            history = []
            trajectory = []
            action = np.zeros(6)
            for t in range(1000):
                if t % (1 if episode < 8 else 5) == 0:
                    action = rng.uniform(-1, 1, 6)
                nxt, _, terminated, truncated, _ = env.step(action)
                if t >= 4:
                    trajectory.append(np.r_[obs[:3], obs[8:11], action[:3], history[-4][8:11], nxt[8]-obs[8]])
                history.append(obs.copy())
                obs = nxt
                if terminated or truncated:
                    break
            episodes.append(torch.as_tensor(np.array(trajectory), **DEVICE))
    finally:
        env.close()
    train = torch.cat(episodes[:6])
    center, scale = train.mean(0), train.std(0)
    for name, episodes_out in (("iid", episodes[6:8]), ("held_actions", episodes[8:])):
        data = (torch.cat([train, *episodes_out]) - center) / scale
        groups = [torch.cat([torch.ones_like(g[:, :1]), g], 1) for g in data[:, :-1].chunk(4, 1)]
        design = product(*groups)
        n = len(train)
        x, y = design[:n], data[:n, -1]
        test, target = design[n:], data[n:, -1]
        fit(name, x, y, test, target, cost=0.01)
        linear = torch.cat([groups[0], data[:, 3:-1]], 1)
        for label, inputs in (("linear", linear), ("tensor_ridge", design)):
            prediction = inputs[n:] @ ridge(inputs[:n], y, 0.01)
            record(f"{name}_{label}", n=n, mse=float((prediction-target).square().mean()))


if __name__ == "__main__":
    torch.manual_seed(1)
    with SummaryWriter(f"runs/Circuit__circuit_equilibrium_v1__1__{int(time.time())}") as writer, torch.no_grad():
        memory()
        decisions()
        dynamics()
