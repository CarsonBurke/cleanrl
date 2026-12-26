"""Least price under a broad belief nu >= w mu, for skills that show progress. Exact, no sampling. Regret in the TRUE world against its best practice in every episode.
Skills: a few courses, each a list of T losses that are seen, frozen after T; L the largest sum of a course's losses; states saved. K alike skills and a steady one that loses a.
FORECASTS (written before the first run)
 1 random worlds (T = 3, 5 courses, random mu, random rest of nu): regret of least price in the truth never above K L (1 + e / w); the worst found near K L / w or below, no sign of w^-K.
 2 false hope: truth 'never good', belief 1/2 'good after one practice': regret grows like K, in the believed world it stays below about 4, a true-world agent loses 0.
 3 cliff, one take-off time: with e (M + 1) <= w q a N the rule is the one with the true belief, ratio exactly 1. The last w with ratio 1 is within a factor 3 of that.
 4 several take-off times, doubt 'never' only, w above that threshold for the last time: the ratio to the true belief's rule is no longer 1 but at most about 1 / s, s the true chance of being still silent at the last time."""
import sys, itertools, numpy as np
from functools import lru_cache
def price(cs, p, h, N):
    """cs: courses (losses); p: chances under the belief; h: losses seen. Kept price, discount N/(N+1)."""
    b = N / (N + 1); T = len(cs[0]); idx0 = tuple(i for i, c in enumerate(cs) if p[i] > 0 and c[:len(h)] == h)
    best = min((1.,) + h)
    if not idx0 or len(h) >= T: return best
    def value(x):
        def V(idx, n, bst):
            v = min(0., (bst - x) / (1 - b))
            if n >= T: return v
            m = sum(p[i] for i in idx); g = {}
            for i in idx: g.setdefault(cs[i][n], []).append(i)
            return min(v, sum(sum(p[i] for i in ii) / m * (o - x + b * V(ii, n + 1, min(bst, o))) for o, ii in g.items()))
        return V(idx0, len(h), best)
    lo, hi = 0., best
    if value(hi) > -1e-12: return hi
    for _ in range(40):
        mid = (lo + hi) / 2
        if value(mid) > -1e-12: lo = mid
        else: hi = mid
    return lo
def regret(cs, true, bel, K, a, N):
    """regret in the world 'true' of least price under 'bel', K alike skills and the steady one"""
    T = len(cs[0]); memo = {}
    def g(h):
        if h not in memo: memo[h] = price(cs, bel, h, N)
        return memo[h]
    @lru_cache(None)
    def go(hs, t):
        if t >= N: return 0.
        m = min(hs, key=lambda h: (g(h), -len(h))); lv = min([a] + [min((1.,) + h) for h in hs])
        if g(m) >= lv - 1e-9: return (N - t) * lv
        i = hs.index(m); idx = [j for j, c in enumerate(cs) if true[j] > 0 and c[:len(m)] == m]; M = sum(true[j] for j in idx); r = 0.
        for j in idx: r += true[j] / M * (cs[j][len(m)] + go(tuple(sorted(hs[:i] + (m + (cs[j][len(m)],),) + hs[i + 1:])), t + 1))
        return r
    low = sorted({min(c) for c in cs} | {a}); fl = 0.; prev = 0.
    for x in low:                                                         # law of the least loss
        if x > a: continue
        P = 1. if x >= a else 1 - sum(p for c, p in zip(cs, true) if min(c) > x) ** K
        fl += x * (P - prev); prev = P
    return go(((),) * K, 0) - N * fl
rng = np.random.default_rng(1); T = 3; print("1: random worlds, 1500 each: worst regret / (K L), and that times w")
for w in (.5, .1, .02):
    out = []
    for K in (1, 2, 3):
        worst = 0.
        for _ in range(1500):
            cs = [tuple(rng.choice([0., .1, .3, 1.], p=[.15, .15, .2, .5], size=T)) for _ in range(5)]; cs = list(dict.fromkeys(cs)); n = len(cs)
            mu = rng.dirichlet(np.ones(n) * .3); nu = w * mu + (1 - w) * rng.dirichlet(np.ones(n) * .3); mu[mu < 1e-9] = 0; L = max(map(sum, cs)); a = rng.choice([.05, .2, .5]); N = int(rng.choice([20, 100, 1000, 10000]))
            if L > 0: worst = max(worst, regret(cs, tuple(mu), tuple(nu), K, a, N) / (K * L))
        out.append(f"K {K}: {worst:6.2f} ({worst * w:4.2f})")
    print(f"  w {w}: " + "  ".join(out) + f"   bound {1 + np.e / w:.1f}", flush=True)
print("2: false hope. truth, belief world")
for K in (1, 2, 4, 8): cs = [(1., 1.), (1., 0.)]; print(f"  K {K}: {regret(cs, (1., 0.), (.5, .5), K, .2, 200):6.2f} {regret(cs, (.5, .5), (.5, .5), K, .2, 200):6.2f}", flush=True)
print("3, 4: doubt 'never' only. ratio to the regret of the rule with the true belief")
def silent(times, M): return [tuple(1. if k < s else 0. for k in range(M + 1)) for s in times] + [(1.,) * (M + 1)]
for K, M, q in ((1, 4, .5), (3, 4, .3), (3, 2, .8)):
    cs = silent([M], M); mu = (q, 1 - q); a = .1; N = 3000; b = regret(cs, mu, mu, K, a, N); th = np.e * (M + 1) / (q * a * N)
    print(f"  K {K} M {M} q {q}: threshold {th:.4f}: " + "  ".join(f"{f}x {regret(cs, mu, (f * th * q, 1 - f * th * q), K, a, N) / b:6.2f}" for f in (4, 1, .5, .3, .2, .1)), flush=True)
for e in (.5, .2, .05, .01):
    for K in (1, 3):
        M = 8; cs = silent([1, M], M); mu = ((1 - e) * .9, e * .9, .1); a = .1; N = 200000; b = regret(cs, mu, mu, K, a, N); s = 1 - mu[0]; res = []
        for f in (100, 10, 1):
            w = min(1., f * np.e * (M + 1) / (mu[1] * a * N)); res.append(f"w {w:.4f} {regret(cs, mu, (w * mu[0], w * mu[1], 1 - w * .9), K, a, N) / b:6.2f}")
        print(f"  two times, eps {e} K {K} 1/s {1 / s:5.1f}: " + "  ".join(res), flush=True)
