"""Raw next outcome, counted over every ordering of each life, equals the prior-free maximum-likelihood belief (payoff now)."""
from itertools import permutations
from math import comb
import numpy as np
g = np.random.default_rng(0); T, N = 6, 60; e = (g.random((N, T)) < g.random((N, 1))).astype(int); num, den = np.zeros((T, T + 1)), np.zeros((T, T + 1))
for life in e:
    for o in permutations(range(T)):
        s = 0
        for n in range(T): r = life[o[n]]; num[n, s] += r; den[n, s] += 1; s += r
q = np.bincount(e.sum(1), minlength=T + 1) / N; gap = 0
for n in range(T):
    for s in range(n + 1):
        h = np.array([comb(n, s) * comb(T - n, S - s) / comb(T, S) if 0 <= S - s <= T - n else 0 for S in range(T + 1)]); d = (q * h).sum()
        if d > 0: gap = max(gap, abs(num[n, s] / den[n, s] - (q * h * (np.arange(T + 1) - s)).sum() / (T - n) / d))
print("largest difference", gap)
