"""Plan under a discrete moment-matched prior and evaluate under the original law.

The quadrature nodes stay fixed. Observations update only their probabilities.
Both the exact and compressed policies are solved by exhaustive GPU belief DP.
"""

from math import comb, exp

import torch

from toys.decision_depth import backup, lattice, select


def nodes_weights(alpha, beta, count):
    """Gauss-Jacobi quadrature on [0,1] for Beta shapes >= 1, via the Jacobi matrix."""
    if min(alpha, beta) < 1 or count < 1:
        raise ValueError("This experiment uses Beta shapes and node counts >= 1")
    i = torch.arange(1, count, device="cuda", dtype=torch.float64)
    a, b = beta - 1, alpha - 1
    u = 2 * i + a + b
    diagonal = (b * b - a * a) / (u * (u + 2))
    diagonal = torch.cat((i.new_tensor([(b - a) / (a + b + 2)]), diagonal))
    edge = (4 * i * (i + a) * (i + b) * (i + a + b) / (u.square() * (u.square() - 1))).sqrt()
    matrix = diagonal.diag() + edge.diag(1) + edge.diag(-1)
    x, vectors = torch.linalg.eigh(matrix)
    return (x + 1) / 2, vectors[0].square()


def posterior_table(prior, horizon, counts):
    alpha, beta = prior
    rows = torch.arange(horizon + 1, device="cuda", dtype=torch.float64)
    s, f = rows[:, None], rows[None, :]
    tables = [(s + alpha) / (s + f + alpha + beta)]
    for count in counts:
        x, w = nodes_weights(alpha, beta, count)
        # Check the first 2n-1 moments, including the limiting n=1 rule.
        powers = torch.arange(2 * count, device=x.device, dtype=x.dtype)
        exact = ((alpha + powers[:-1]) / (alpha + beta + powers[:-1])).cumprod(0)
        torch.testing.assert_close(x[:, None].pow(powers[1:]).T @ w, exact, rtol=1e-9, atol=1e-14)
        logits = w.log() + s[..., None] * x.log() + f[..., None] * torch.log1p(-x)
        tables.append((logits.softmax(-1) * x).sum(-1))
    return torch.stack(tables, -1)


def regret_bound(horizon, count, arms=2):
    """Bound for product priors and rewards in [0,1]."""
    tail = sum(exp(-j * j / (2 * horizon)) for j in range(2 * count, horizon + 1))
    return min(horizon, 4 * arms * horizon * tail)


@torch.no_grad()
def evaluate_compression(horizon, priors, counts):
    i, j, k, children = lattice(horizon)
    i, j, k = i.long(), j.long(), k.long()
    first, second = (posterior_table(p, horizon, counts) for p in priors)
    planning = first.new_zeros((i.numel(), len(counts) + 1))
    actual = torch.zeros_like(planning)
    for t in reversed(range(horizon)):
        n = comb(t + 3, 3)
        means = torch.stack((
            first[i[:n], j[:n] - 1 - i[:n]],
            second[k[:n] - j[:n] - 1, t + 2 - k[:n]],
        ), dim=1)
        future = planning[children[:n]].unflatten(1, (2, 2))
        scores = torch.lerp(future[:, :, 1], 1 + future[:, :, 0], means)
        planning = scores.amax(1)
        actual = select(scores, backup(actual, children[:n], means[:, :, 0]))
    gaps = (planning[0, 0] - actual[0, 1:]).tolist()
    for count, gap in zip(counts, gaps):
        assert -1e-9 <= gap <= regret_bound(horizon, count) + 1e-9
    return float(planning[0, 0]), gaps


if __name__ == "__main__":
    torch.manual_seed(1)
    for horizon in (20, 50, 100):
        counts = [1, 2, 3, 4, 6, 8, 12, 16, 24, horizon // 2 + 1]
        print("nodes", counts, "bounds", [regret_bound(horizon, n) for n in counts])
        for pair in (((1, 1), (1, 1)), ((6, 4), (1, 1)), ((1, 9), (3, 17))):
            value, gaps = evaluate_compression(horizon, pair, counts)
            print(horizon, pair, f"V*={value:.8f}", *(f"{gap:.8f}" for gap in gaps))
