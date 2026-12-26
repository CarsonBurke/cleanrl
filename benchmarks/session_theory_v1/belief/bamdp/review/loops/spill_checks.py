"""Two checks of the numbers beside BamdpSpill. Seconds to run.
1. The table of job 47568 (life 1000 units, a way needs n own-equivalents, acts of other ways count s) for a learner that goes one way at a time and stops at the first good one, a look costing at least one unit.
2. `slips` when acts like b come in runs: the furthest stage reached at least twice in 1M acts."""
import numpy as np
N = 1000.
def two(n, p, s):
    B = np.arange(0, 1000.); m = np.where(s * B < n, B * (1 - s) / np.maximum(n - s * B, 1e-9), 1e9); v = (1 - B / N) * (1 - (1 - p) ** np.minimum(m, 1e6)); i = v.argmax(); return B[i] / N, v[i]
def one(n, p, s, look=1.):
    B = v = b = 0.; left = 1.
    while B < N and left > 1e-12:
        B = min(N, B + max(look, n - s * B)); v += left * p * (N - B); b += left * p * B; left *= 1 - p
    return (b + left * N) / N, v / N
print('share of life in breadth / pay: two parts | one by one')
S = (0, .01, .03, .1, .3); print('n    p    ' + ''.join(f'{"s=" + str(s):>26}' for s in S))
for n in (10, 20, 50):
    for p in (.03, .1): print(f'{n}k  {p:<5}' + ''.join(f'{"%.0f%% / %.2f | %.0f%% / %.2f" % (100 * two(n, p, s)[0], two(n, p, s)[1], 100 * one(n, p, s)[0], one(n, p, s)[1]):>26}' for s in S))
rng = np.random.default_rng(1)
print('\nfurthest stage reached twice in 1M acts; acts like b a share .1 (.3) of all, in runs of mean length T; T = 0: drawn apart')
for k in (.1, .3):
    for T in (0, 2, 5, 10, 50):
        U = rng.random(1_000_000).tolist(); on = False; L = 0; c = {}
        for u in U:
            on = u < k if T == 0 else (u >= 1 / T if on else u < k / (1 - k) / T)
            L = L + 1 if on else max(L - 1, 0)
            if on: c[L] = c.get(L, 0) + 1
        print(k, T, max(j for j in c if c[j] >= 2), flush=True)
