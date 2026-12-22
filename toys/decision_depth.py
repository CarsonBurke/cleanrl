"""Exact policy evaluation for two independent Beta-Bernoulli arms.

Depth d optimizes the first d pulls and then commits to the best posterior
mean. Execute only the first action and replan after every observation.
Retirement allows repeated pulls of one arm until switching permanently to
the other. Both are restricted sets of continuation plans. Their planning
values are lower bounds, distinct from the returns of replanning policies.
One greedy policy improvement uses the actual continuation values of each
replanning policy. All expectations enumerate outcomes in float64 and mix
actions uniformly when their scores agree within 1e-12.
"""

from math import comb

import torch


def rank(i, j, k):
    """Colexicographic rank of three bars, 0 <= i < j < k."""
    return i + j * (j - 1) // 2 + k * (k - 1) * (k - 2) // 6


def lattice(horizon):
    # At time t the first C(t+3,3) triples encode the four counts summing to t.
    axis = torch.arange(horizon + 3, device="cuda")
    k, j, i = torch.meshgrid(axis, axis, axis, indexing="ij")
    valid = (i < j) & (j < k)
    i, j, k = i[valid], j[valid], k[valid]
    assert torch.equal(rank(i, j, k), torch.arange(i.numel(), device=i.device))
    children = torch.stack((
        rank(i + 1, j + 1, k + 1), rank(i, j + 1, k + 1),
        rank(i, j, k + 1), rank(i, j, k),
    ), dim=1)
    return i.double(), j.double(), k.double(), children


def backup(value, children, means):
    """Apply the two Bellman action operators to a bank of value columns."""
    future = value[children].unflatten(1, (2, 2))
    return torch.lerp(future[:, :, 1], 1 + future[:, :, 0], means.unsqueeze(-1))


def select(scores, actual):
    difference = scores[:, 1] - scores[:, 0]
    choose_b = torch.where(difference.abs() <= 1e-12, 0.5, (difference > 0).double())
    return torch.lerp(actual[:, 0], actual[:, 1], choose_b)


@torch.no_grad()
def evaluate(horizon, prior=((1, 1), (1, 1)), depth=8):
    if horizon < 1 or depth < 1 or any(min(pair) <= 0 for pair in prior):
        raise ValueError("Require positive horizon, depth and Beta shapes")
    (a, b), (c, d) = prior
    i, j, k, children = lattice(horizon)
    # Columns: depth 0..D, retirement A/B, exact optimum.
    plans = i.new_zeros((i.numel(), depth + 4))
    returns = i.new_zeros((i.numel(), depth + 2))
    improved = torch.zeros_like(returns)
    for t in reversed(range(horizon)):
        n, h = comb(t + 3, 3), horizon - t
        p = (i[:n] + a) / (j[:n] - 1 + a + b)
        q = (k[:n] - j[:n] - 1 + c) / (t + 1 - j[:n] + c + d)
        means = torch.stack((p, q), dim=1)
        candidates = backup(plans, children[:n], means)
        # Each retirement contract can stop at the start of any future pull.
        retire = torch.stack((candidates[:, 0, -3], candidates[:, 1, -2]), dim=1)
        scores = torch.cat((means.unsqueeze(-1), candidates[:, :, :depth], retire.unsqueeze(-1)), dim=2)
        actual = backup(returns, children[:n], means)
        returns = select(scores, actual)
        improved = select(actual, backup(improved, children[:n], means))
        plans = torch.cat((
            h * means.amax(1, keepdim=True),
            candidates[:, :, :depth].amax(1),
            torch.maximum(retire, h * means.flip(1)),
            candidates[:, :, -1].amax(1, keepdim=True),
        ), dim=1)
    optimum = plans[0, -1]
    bounds = torch.cat((plans[0, :depth + 1], plans[0, -3:-1].amax().view(1)))
    assert (returns[0] <= optimum + 1e-10).all()
    assert (bounds <= optimum + 1e-10).all()
    assert (bounds[1:-1] >= bounds[:-2] - 1e-10).all()
    assert (improved[0] >= returns[0] - 1e-10).all()
    assert (improved[0] <= optimum + 1e-10).all()
    if horizon <= depth:
        torch.testing.assert_close(returns[0, horizon], optimum)
    return float(optimum), (optimum - returns[0]).tolist(), (optimum - bounds).tolist(), (optimum - improved[0]).tolist()


if __name__ == "__main__":
    torch.manual_seed(1)
    # Uniform independent arms give 1/2 then 7/12 in expectation.
    assert abs(evaluate(2)[0] - 13 / 12) < 1e-12
    results = {}
    for priors in (((1, 1), (1, 1)), ((6, 4), (1, 1)), ((1, 1), (6, 4))):
        for steps in (8, 20, 50, 100):
            result = evaluate(steps, priors)
            results[priors, steps] = result
            if (priors[::-1], steps) in results:
                torch.testing.assert_close(result, results[priors[::-1], steps], rtol=0, atol=1e-9)
            optimal, gaps, bounds, improved = result
            print(f"{priors} T={steps} optimal={optimal:.8f}  greedy/kg1/kg2/kg4/kg8/retire")
            for name, values in (("policy gap", gaps), ("bound gap", bounds), ("improved gap", improved)):
                print(name, *(f"{values[x]:.7f}" for x in (0, 1, 2, 4, 8, -1)))
