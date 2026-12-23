"""One unknown Bernoulli arm (uniform prior) against an arm known to pay c. Exact regret of three rules.

  optimal:   Bayes-optimal.
  hindsight: p_t = the average of what the last (greedy) self would do, over lives this same rule produces.
  mixed:     p_t maximises own expected reward + tau * hindsight agreement, solved self-consistently, largest solution kept.
Largest solution kept is deliberately generous: if trying the unknown arm can sustain itself at all, this finds it."""
import numpy as np


def solve(H, c, rule, tau=0.0):
    # last[s, f]: chance the final self picks the unknown arm; gain[s, f]: expected reward still to come
    s, f = np.meshgrid(np.arange(H + 2), np.arange(H + 2), indexing="ij")
    m = (s + 1) / (s + f + 2)
    last, gain = (m > c).astype(float), np.zeros_like(m)
    up = lambda x: np.pad(x, ((0, 1), (0, 0)))[1:]
    right = lambda x: np.pad(x, ((0, 0), (0, 1)))[:, 1:]
    grid = np.linspace(0, 1, 2001)[:, None, None]
    for t in reversed(range(H)):
        q1, q0 = m * up(last) + (1 - m) * right(last), last
        try_, keep = m + m * up(gain) + (1 - m) * right(gain), c + gain
        if rule == "optimal":
            p = (try_ > keep).astype(float)
        elif rule == "hindsight":
            p = np.where(q0 > 0, q0 / np.maximum(1 - q1 + q0, 1e-12), (q1 >= 1 - 1e-12).astype(float))
        else:
            # best reply to target y is increasing in y; iterate down from 1 to the largest fixed point
            p = np.ones_like(m)
            for _ in range(400):
                y, d = p * q1 + (1 - p) * q0, (m - c) / tau
                # d + y/p - (1-y)/(1-p) = 0  ->  d p^2 + (1 - d) p - y = 0
                b = 1 - d
                root = np.where(b + np.sqrt(b * b + 4 * d * y) > 1e-12, 2 * y / np.maximum(b + np.sqrt(np.maximum(b * b + 4 * d * y, 0)), 1e-12), np.clip(-b / np.where(d == 0, 1, d), 0, 1))
                p = np.clip(root, 0, 1)
        last, gain = p * q1 + (1 - p) * q0, p * try_ + (1 - p) * keep
    best = H * (c * c + (1 - c * c) / 2)
    return best - gain[0, 0], p[0, 0]


for H in (60, 300):
    for c in (0.4, 0.6, 0.7):
        row = [("optimal", 0), ("hindsight", 0)] + [("mixed", t) for t in (0.03, 0.1, 0.3, 1.0, 3.0)]
        print(H, c, "  ".join(f"{r}{t or ''}: {a:.2f} (p0 {p:.3f})" for r, t in row for a, p in [solve(H, c, r, t)]), flush=True)
