"""Separate errors in the valuation and selection of a changed plan.

Use the true posterior at every encountered belief. Perturb only the imagined
one-step update. This isolates premium errors from accumulated belief errors.
Policy returns use their own occupancies. Premium errors use the same exact
one-step KG policy occupancy for every estimator and average both probes.
"""

from math import comb

import torch

from toys.decision_depth import backup, evaluate, lattice, select


def premiums(mu, size, scale, common, bias):
    # Axes: state, probe, observation, perturbation. Payoffs are in probe-first order.
    p = mu[:, :, None, None]
    other = mu.flip(1)[:, :, None, None]
    step = 1 / (size[:, :, None, None] + 1)
    y = mu.new_tensor([1, 0])[None, None, :, None]
    prob = torch.where(y.bool(), p, 1 - p)
    correct = p + step * (y - p)
    estimate = p + step * (scale * (y - p) + bias)
    incumbent = torch.where(p == other, 0.5, (p > other).double())
    new = torch.where((estimate - other).abs() <= 1e-12, 0.5, (estimate > other).double())
    raw = torch.maximum(estimate, other) + common * step - torch.maximum(p, other)
    switch = (new - incumbent) * (estimate - other)
    honest = (new - incumbent) * (correct - other)
    return torch.stack([(v * prob).sum(2) for v in (raw, switch, honest)], dim=-1)


@torch.no_grad()
def study(horizon, prior):
    scenarios = [(1, 0, 0)]
    for delta in (0.01, 0.10, -0.10, 0.50):
        scenarios.extend(((1 + delta, 0, 0), (1, delta, 0), (1, 0, delta)))
    (a, b), (c, d) = prior
    i, j, k, children = lattice(horizon)
    params = i.new_tensor(scenarios).T
    width = 3 * len(scenarios)
    returns = i.new_zeros((i.numel(), width))
    errors = torch.zeros_like(returns)
    for t in reversed(range(horizon)):
        n = comb(t + 3, 3)
        size = torch.stack((j[:n] - 1 + a + b, t + 1 - j[:n] + c + d), dim=1)
        mu = torch.stack((i[:n] + a, k[:n] - j[:n] - 1 + c), dim=1) / size
        credit = premiums(mu, size, *params).flatten(2)
        scores = mu.unsqueeze(-1) + (horizon - t - 1) * credit
        returns = select(scores, backup(returns, children[:n], mu))
        local = (credit - credit[:, :, :1]).abs().mean(1)
        # Propagate error with the unperturbed policy and no extrinsic reward.
        nxt = errors[children[:n]].unflatten(1, (2, 2))
        future = torch.lerp(nxt[:, :, 1], nxt[:, :, 0], mu.unsqueeze(-1))
        errors = local + select(scores[:, :, :1], future)
    optimum, gaps, _, _ = evaluate(horizon, prior)
    regret = (optimum - returns[0]).view(-1, 3)
    mae = (errors[0] / horizon).view(-1, 3)
    torch.testing.assert_close(regret[0], i.new_full((3,), gaps[1]), atol=1e-9, rtol=0)
    torch.testing.assert_close(mae[2::3, 1:], torch.zeros_like(mae[2::3, 1:]), atol=1e-12, rtol=0)
    print(prior, horizon, "scale/common/probe, policy gap and premium MAE, each raw/switch/honest")
    for row, gap, error in zip(scenarios, regret.tolist(), mae.tolist()):
        print(row, *(f"{x:.8f}" for x in gap + error))


if __name__ == "__main__":
    torch.manual_seed(1)
    for prior in (((1, 1), (1, 1)), ((6, 4), (1, 1))):
        study(50, prior)
