"""Least price when a true take-off is given too little weight w. Silent skills, exact, no sampling. Regret in the TRUE world against its best practice in every episode.
Truth: each of K skills comes good after M = 20 practices with chance q, else never; steady loss a = .1. Belief, never told better:
  each   every skill on its own follows the truth with chance w, else never comes good (`doubt_once`)
  common one law for all: the truth with weight w, else no skill ever comes good; updated on all skills
FORECASTS (written before the first run)
 1 each: over the regret of w = 1, at most about 1 / w, alike for K = 1, 10, 100 with q K = 1 fixed; 1.0 as long as the price stays below a.
 2 common: the same cap, but a gradual rise, since failures lower w further.
 3 two times: one skill, good after 1 practice with chance 1 - eps, else after M' = 1/eps. w = 1/2, a N eps = M' / 2: regret about M' / 2 against about 2 for w = 1. So no bound by w against an agent in the true world alone.
 4 too much weight on early pay, `each`: the truth is that no skill pays, belief 1/2 that each pays after 20: regret about 20 K. Common law: a constant times 20, whatever K."""
import numpy as np
# Run 1 (job 47317) had N = 20000 for all K in part 1, 2, so that with K = 100 trying was hardly worth it even at w = 1. Now a N q = 1800 for every K. Forecasts unchanged.
def price(p, rest, N):
    """silent skill: p[k] chance to come good after k more practices, rest = never; all given silence so far"""
    b = N / (N + 1); p = np.asarray(p, float); tot = p.sum() + rest
    if p.sum() <= 0: return 1.
    k = np.arange(len(p)); alive = (tot - np.cumsum(p)) / tot; p = p / tot                    # alive[k]: practice k loses 1
    num = np.cumsum(b ** k * alive); den = np.cumsum(b ** k * alive) + np.cumsum(p * b ** k) / (1 - b)
    return float(np.min(num / den))
def run(true, belief_w, K, a, N, common, believed=None):
    """true, believed: chances of coming good after k practices"""
    true = np.asarray(true, float); bel = true if believed is None else np.asarray(believed, float); S = lambda d, n: 1 - d[:n].sum()
    L = len(bel); n = [0] * K; ev = 1.; alive = 1.; loss = 0.; t = 0; memo = {}
    while t < N:
        w = belief_w * ev / (belief_w * ev + 1 - belief_w) if common else belief_w
        def g(m):
            key = (m, round(w, 14))
            if key not in memo: memo[key] = price(w * bel[m:], w * (1 - bel.sum()) + (1 - w) * (S(bel, m) if common else 1.), N) if m < L else 1.
            return memo[key]
        cand = {m: g(m) for m in set(n)}; m = min(cand, key=lambda z: (cand[z], -z))
        if cand[m] >= a: loss += alive * a * (N - t); break
        i = n.index(m); s0 = S(true, m); s1 = S(true, m + 1)
        if s0 <= 0: break
        alive *= s1 / s0; loss += alive; ev *= max(S(bel, m + 1), 0.) / S(bel, m) if S(bel, m) > 0 else 0.; n[i] += 1; t += 1
        if alive <= 0: break
    return loss - a * N * (1 - true.sum()) ** K
def at(*kv): d = np.zeros(max(k for k, _ in kv) + 1); [d.__setitem__(k, p) for k, p in kv]; return d
a = .1; N = 20000
print("1, 2: regret and its ratio to w = 1. a N q = 1800")
for K in (1, 10, 100):
    q = .9 if K == 1 else 1 / K; T = at((20, q)); N = int(1800 / a / q); base = run(T, 1., K, a, N, False); print(f" K {K:3d} q {q:.2f}: w = 1: {base:7.1f}")
    for name, c in (("each", False), ("common", True)):
        print(f"   {name:6s} " + "  ".join(f"1/w {round(1 / w):5d}: {run(T, w, K, a, N, c) / base:7.2f}" for w in (.5, .2, .1, .03, .01, .003, .001)), flush=True)
print("3: two times, w = 1/2, one skill")
for M in (10, 30, 100, 300):
    e = 1 / M; n3 = int(M / 2 / (e * a)); T = at((1, 1 - e), (M, e)); print(f"  1/eps {M:4d} N {n3:7d}: w=1/2 {run(T, .5, 1, a, n3, False):7.2f}  w=1 {run(T, 1., 1, a, n3, False):6.2f}", flush=True)
N = 20000; print("4: no skill pays; believed with chance 1/2 to pay after 20")
for K in (1, 3, 10, 30, 100):
    B = at((20, 1.)); Z = np.zeros(21); print(f"  K {K:3d}: each {run(Z, .5, K, a, N, False, B):7.1f}  common {run(Z, .5, K, a, N, True, B):7.1f}", flush=True)
