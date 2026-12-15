"""Does integrating out hidden writes suffice to learn costly delayed memory?

A purchase reveals a fair sign; skipping guarantees 1/2. After H internal
updates the agent answers with its one-bit register. Each update flips the
bit with probability 1-p. The target can be correlated, independent, or
anticorrelated with the cue. Only the observed hit and fee train the agent.
All methods execute the same register dynamics via their sufficient statistic.
"""
import json
import time
from pathlib import Path

import torch

from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime

METHODS = ("sampled", "marginal", "endpoint")
HORIZONS = (1, 31, 127, 511)
CORRELATIONS = (0.8, -0.8, 0.0)
INITIAL = (0.99, 0.5)
STEPS, BATCH, REPLICAS = 1024, 64, 32
FEE, RATE = 0.1, 0.25


def endpoint(p, h):
    """Probability of matching the cue after h writes."""
    u = 2 * p - 1
    return (1 + u.sign().pow(h) * u.abs().pow(h)) / 2


def inverse(q, h):
    """Unique inverse for positive odd h, including the symmetric point."""
    c = 2 * q - 1
    return (1 + c.sign() * c.abs().pow(1 / h)) / 2


def sensitivity(p, h):
    """Derivative of endpoint probability w.r.t. the local stay logit, odd h."""
    return h * p * (1 - p) * (2 * p - 1).abs().pow(h - 1)


def local_scores(p, h, stays):
    match = (h - stays).remainder(2) == 0
    q = endpoint(p, h)
    dq = sensitivity(p, h)
    # Conditional expectation of the count score given the observed parity.
    observed = torch.where(match, dq / q, -dq / (1 - q))
    return stays - h * p, observed, match.to(p.dtype) - q


def expected(p, buy, h, rho):
    return 0.5 + buy * (rho * (endpoint(p, h) - 0.5) - FEE)


def moments(p, buy, h, rho):
    """Exact mean and variances of single-episode local-logit gradients."""
    q = endpoint(p, h)
    dq = sensitivity(p, h)
    mean = buy * rho * dq
    sampled = 0.25 * buy * h * p * (1 - p) - mean.square()
    marginal = 0.25 * buy * dq.square() / (q * (1 - q)) - mean.square()
    return mean, sampled, marginal


def update(theta, acquisition, p, h, stays, bought, hit):
    # Neither the hidden target nor its correlation is passed to the learner.
    noise, observed, end = local_scores(p, h, stays)
    score = torch.stack((noise[0], observed[1], end[2]))
    centered = hit.to(theta.dtype) - 0.5
    buy_grad = (bought.to(theta.dtype) - acquisition.sigmoid()) * bought * (centered - FEE)
    # Fee precedes the hidden writes. Their only payoff is the terminal hit.
    write_grad = score * bought * centered
    return (theta + RATE * write_grad.mean(-1, keepdim=True),
            acquisition + RATE * buy_grad.mean(-1, keepdim=True))


def physical(theta, h):
    parameter = theta.sigmoid()
    return torch.cat((parameter[:2], inverse(parameter[2:], h)), 0)


@torch.no_grad()
def train():
    opts = {"device": "cuda", "dtype": torch.float64}
    h = torch.tensor(HORIZONS, **opts).view(1, -1, 1, 1, 1, 1)
    rho = torch.tensor(CORRELATIONS, **opts).view(1, 1, -1, 1, 1, 1)
    initial = torch.tensor(INITIAL, **opts).view(1, 1, 1, -1, 1, 1)
    shape = (3, len(HORIZONS), len(CORRELATIONS), len(INITIAL), REPLICAS, 1)
    initial = initial.expand(shape)
    theta = torch.cat((initial[:2], endpoint(initial[2:], h)), 0).logit()
    acquisition = torch.zeros_like(theta)
    evaluate_p = graph_compile(physical)
    learn = graph_compile(update)
    checkpoints = []
    draws = (*shape[:-1], BATCH)
    for i in range(STEPS + 1):
        p = evaluate_p(theta, h)
        if i in (0, 16, 64, 256, STEPS):
            buy = acquisition.sigmoid()
            value = expected(p, buy, h, rho)
            # Evaluation uses the task law only for reporting.
            optimum = 0.5 + (rho.abs() / 2 - FEE).clamp_min(0)
            stats = torch.stack((value.mean(-2), value.std(-2), buy.mean(-2),
                                 endpoint(p, h).mean(-2), p.mean(-2),
                                 ((optimum - value) < .025).double().mean(-2)), -1)
            checkpoints.append((i, stats.squeeze(-2).cpu().tolist()))
        if i == STEPS:
            break
        # Marginal learners receive only parity in their scores. Sampling a
        # binomial count is equivalent to executing the full binary chain.
        stays = torch.binomial(h.expand(draws), p.expand(draws))
        bought = torch.rand(draws, **opts) < acquisition.sigmoid()
        target_matches_cue = torch.rand(draws, **opts) < (1 + rho) / 2
        hit = ((h - stays).remainder(2) == 0) == target_matches_cue
        theta, acquisition = learn(theta, acquisition, p, h, stays, bought, hit)

    rows = []
    for step, data in checkpoints:
        for m, method in enumerate(METHODS):
            for j, length in enumerate(HORIZONS):
                for r, relevance in enumerate(CORRELATIONS):
                    for k, start in enumerate(INITIAL):
                        keys = ("value", "std", "buy", "match", "stay", "success_fraction")
                        rows.append(dict(step=step, method=method, horizon=length, rho=relevance, initial=start,
                                         **dict(zip(keys, data[m][j][r][k]))))
    print("H, expected score gradient, sampled SD, marginalized SD at p=.99, rho=.8")
    for j, length in enumerate(HORIZONS):
        mean, vs, vm = moments(initial[0, 0, 0, 0, 0, 0], .5, h.flatten()[j], .8)
        print(length, *torch.stack((mean, vs.sqrt(), vm.sqrt())).tolist())
    root = Path("runs") / f"Toy__marginal_memory_v1__1__{int(time.time())}"
    root.mkdir(parents=True)
    report = dict(seed=1, steps=STEPS, batch=BATCH, replicas=REPLICAS, fee=FEE, rate=RATE, results=rows)
    (root / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(root)
    for row in rows:
        if row["step"] == STEPS:
            print("{method:9} H={horizon:3} rho={rho:4.1f} init={initial:.2f} "
                  "R={value:.4f} ±{std:.4f} buy={buy:.4f} match={match:.5f} success={success_fraction:.2f}".format(**row))


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    train()
