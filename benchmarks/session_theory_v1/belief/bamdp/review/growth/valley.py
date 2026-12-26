"""Exact. A valley: after W units on one thing a good one (chance p) leads through. Chance to be through within N units:
stake = go on with chance j/(j+1) after j units (`climb`), leash d = go on with chance exp(-1/d), and the value of ladders at small p."""
import numpy as np
from math import log
N = 1000
def through(W, p, go):
    s = np.concatenate([[1.], np.cumprod([go(j) for j in range(1, N + 1)])])       # s[j]: still held when unit j+1 begins
    end = s[:-1] - s[1:]                                                            # given up after unit j+1
    bad = np.array([end[k - 1] if (k < W) else (1 - p) * end[k - 1] for k in range(1, N + 1)])
    new = np.zeros(N + 1); new[0] = 1.
    for t in range(N):
        if new[t] > 0: new[t + 1:] += new[t] * bad[:N - t]
    return p * s[W - 1] * new[:N - W + 1].sum()
if __name__ == '__main__':
    Ws = (1, 3, 10, 20, 30, 60, 100)
    for p in (.03, .1, .3):
        print(f'p {p}: W', *(f'{w:5d}' for w in Ws))
        for name, go in [('stake', lambda j: j / (j + 1))] + [(f'leash {d}', (lambda d: lambda j: np.exp(-1 / d))(d)) for d in (3, 10, 20, 30, 50, 100)]:
            print(f'  {name:9s}', *(f'{through(w, p, go):.3f}' for w in Ws))
        print('  climb bound on units spent, of 1000:', *(f'{(1 + log(N + 1)) * (w + 1) / p:.0f}' for w in Ws))
    rng = np.random.default_rng(3); m, K, L = 50, 10, 200000; cost = 2. ** np.arange(-(K - 1), 1)
    for p in (.02, .03, .05, .1):
        t = (rng.geometric(p, (L, K)) * cost).sum(1); u = p * np.exp(rng.normal(0, 1, (L, K)) - .5); u = np.minimum(u, 1); t2 = (rng.geometric(u) * cost).sum(1)
        print(f'ladder p {p}: reached {np.mean(t < m):.2f}, share left {np.maximum(1 - t / m, 0).mean():.2f}, bound on cost {2 / p:.0f} of 50 trials; if the chance varies over worlds and steps (log-sd 1, same mean): {np.maximum(1 - t2 / m, 0).mean():.2f}')
