"""Bound the cost of memoryless posterior-mean decisions on a finite bandit.

Two uniform Bernoulli arms. Use full-history optimal action gaps as the costs
of mistakes. Build a deterministic policy by choosing, at each time and pair
of posterior means, the action with lower occupancy-weighted immediate loss.
Its exact expected regret upper bounds the best achievable interface gap.

For a lower certificate keep only paths forced by strict optimality after
breaking the initial symmetry. If a group would require both actions, either
a policy deviates earlier or it must make a mistake in this group.
"""

from math import comb

import torch

from toys.decision_depth import backup, lattice


def accumulate(flow, actions, means, children, next_size):
    mass = torch.stack((flow * (1 - actions), flow * actions), 1)
    outcomes = torch.stack((mass * means, mass * (1 - means)), 2)
    return flow.new_zeros(next_size).scatter_add_(0, children.flatten(), outcomes.flatten())


def classes(means, horizon, intervals=None):
    # Distinct reduced fractions with denominators <= H+2 differ by >=1/(H+2)^2.
    stride = (intervals or 2 * (horizon + 2)**2) + 1
    keys = (means * (stride - 1)).round().long()
    return (keys[:, 0] * stride + keys[:, 1]).unique(return_inverse=True)[1]


def pool(losses, group):
    # Keeping the full layer shape avoids reading the number of groups on host.
    return torch.zeros_like(losses).index_add_(0, group, losses)


@torch.no_grad()
def analyze(horizon, intervals=None):
    i, j, k, children = lattice(horizon)
    value = torch.zeros_like(i)
    layers = []
    for t in reversed(range(horizon)):
        n = comb(t + 3, 3)
        means = torch.stack(((i[:n] + 1) / (j[:n] + 1), (k[:n] - j[:n]) / (t + 3 - j[:n])), 1)
        q = backup(value[:, None], children[:n], means).squeeze(-1)
        value = q.amax(1)
        layers.append((means, value[:, None] - q))

    flow = torch.ones_like(value)
    forced = flow.clone()
    lower = value.new_zeros(())
    upper = lower.clone()
    prefix_floor = value.new_full((), float("inf"))
    first = value.new_full((), horizon)
    tol = 1e-10
    for t, (means, loss) in enumerate(reversed(layers)):
        n = means.size(0)
        group = classes(means, horizon, intervals)
        costs = pool(flow[:, None] * loss, group)
        choose = (costs[:, 0] > costs[:, 1] + 1e-14).double()[group]
        upper += torch.lerp(loss[:, 0], loss[:, 1], choose).dot(flow)
        # At the symmetric initial state choose arm 0 without loss of generality.
        strict = loss.amax(1) > tol
        guarded = (loss - tol).clamp_min(0)
        forced_costs = pool(forced[:, None] * guarded, group)
        conflict = forced_costs.amin(1).sum()
        lower = torch.maximum(lower, torch.minimum(prefix_floor, conflict))
        first = torch.where((conflict > 0) & (first > t), t, first)

        if t > 0:
            # A deterministic policy's first disagreement with any forced state
            # incurs its entire forced occupancy times that state's action gap.
            cost = forced * guarded.amax(1)
            prefix_floor = torch.minimum(prefix_floor, torch.where(cost > 0, cost, torch.inf).amin())
            forced = forced * strict
        optimal = (loss[:, 0] > tol).double()
        size = comb(t + 4, 3)
        flow = accumulate(flow, choose, means, children[:n], size)
        forced = accumulate(forced, optimal, means, children[:n], size)
    torch.testing.assert_close(flow.sum(), value.new_ones(()))
    assert lower <= upper + tol
    print(f"H={horizon} intervals={intervals} optimal={float(value):.10f} deterministic_means_gap=[{float(lower):.10g},"
          f"{float(upper):.10g}] first_forced_conflict={int(first) if first < horizon else 'none'}")


if __name__ == "__main__":
    torch.manual_seed(1)
    for length in (4, 8, 20, 50, 100):
        analyze(length)
    for resolution in (8, 16, 32, 64, 128, 256):
        analyze(50, resolution)
