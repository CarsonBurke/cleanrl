"""The rule without noise (BamdpPlans.exact_plans), and from what N on the bound with noise says anything for the features of all plans, d = K + K^2."""
import functools, math
import numpy as np
rng = np.random.default_rng(2)
def solve(q, K, saves):
    @functools.lru_cache(None)
    def opt(n, z):
        if n == 0: return 0.0, None
        return max((q(c, a) + opt(n - 1, z | {s} if saves else s)[0], (c, a)) for c in (sorted(z) if saves else (z,)) for a in range(K) for s in [tuple(x + (i == a) for i, x in enumerate(c))])
    return opt
def life(worlds, o, K, N, saves):
    qs = [lambda c, a, u=u, G=G: float(min(max(u[a] + sum(c[b] * G[b][a] for b in range(K)), 0), 1)) for u, G in worlds] if callable(worlds[0]) is False else worlds
    z = frozenset([(0,) * K]) if saves else (0,) * K; V0 = solve(qs[o], K, saves)(N, z)[0]
    live = list(range(len(qs))); got = 0; tau = 0; k = 0; b = None
    for t in range(N):
        if b is None: sol = {i: solve(qs[i], K, saves) for i in live}; b = max(live, key=lambda i: sol[i](N - t, z)[0]); U = sol[b]
        _, (c, a) = U(N - t, z); y = qs[o](c, a); got += y; live = [i for i in live if abs(qs[i](c, a) - y) < 1e-12]
        s = tuple(x + (i == a) for i, x in enumerate(c)); z = z | {s} if saves else s
        if b not in live: b = None; tau = t + 1; k += 1
    return V0, got, tau, k
viol = n = 0; slack = []
for trial in range(150):
    K, N, saves = [(2, 6, True), (3, 12, False), (2, 30, False)][trial % 3]; W = []
    for _ in range(int(rng.integers(2, 12))):
        u = rng.random(K) * .3 * (rng.random(K) < .5); G = rng.normal(size=(K, K)) / N if saves else rng.exponential(1, (K, K)) * (rng.random((K, K)) < .4) / N; W.append((u, G))
    V0, got, tau, k = life(W, int(rng.integers(len(W))), K, N, saves); n += 1; viol += V0 - got > tau + 1e-9 or k > len(W) - 1; slack.append((V0 - got, tau, k))
s = np.array(slack); print("random worlds, no noise: lives", n, "violations", viol, "mean loss, last surprise, surprises", s.mean(0).round(2), "largest loss / last surprise", round(np.max(s[:, 0] / np.maximum(s[:, 1], 1)), 2))
# hidden order of S wants out of K, each M practices, practice kept; 1 per episode after it is done
import itertools
for K, M, S, N in [(2, 1, 2, 12), (3, 1, 2, 16), (2, 2, 2, 20), (3, 2, 2, 24)]:
    orders = list(itertools.product(range(K), repeat=S)); worst = (0, 0, 0)
    def pay(sig):
        # state: record; useful practices
        def x(rec):
            j = 0
            for a in rec: j += j < M * S and a == sig[j // M]
            return j
        return x
    xs = [pay(s) for s in orders]
    def solveo(i):
        @functools.lru_cache(None)
        def opt(n, j):  # known world: progress j
            return 0 if n == 0 else (n if j >= M * S else opt(n - 1, j + 1))
        return opt
    for o in range(len(orders)):
        rec = (); live = list(range(len(orders))); got = 0; tau = 0; k = 0; b = None
        for t in range(N):
            if b is None: b = max(live, key=lambda i: solveo(i)(N - t, xs[i](rec)))
            j = xs[b](rec); a = orders[b][min(j, M * S - 1) // M]; y = xs[o](rec) >= M * S; got += y; live = [i for i in live if (xs[i](rec) >= M * S) == y]; rec += (a,)
            if b not in live: b = None; tau = t + 1; k += 1
        worst = max(worst, (N - M * S - got, tau, k))
    print(f"hidden order kept K={K} M={M} S={S} N={N}: worst loss, last surprise, surprises {worst}; no agent below (K-1) M S = {(K-1)*M*S}; orders {K**S}")
def L(N, d, v=.1, ell=.1): room = d * math.log(1 + N / (d * v)); be = math.sqrt(1 + room + 2 * math.log(20)); return 2 * be * math.sqrt(N * math.exp(ell) * (v + 1) * room)
for K in (1, 2, 4, 10, 34):
    d = K + K * K; N = 10.
    while min(L(N, d, ell=e) for e in (.05, .1, .3)) > N: N *= 1.05
    print(f"K={K}, d={d}: learning term (noise .1, prior 1, pay up to 1, chance .95) below the whole life from N = {N:.1e}")
