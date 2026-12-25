"""Plans that change wants: brute-force checks of the statements for BamdpPlans.lean."""
import itertools, math, functools, sys
import numpy as np
rng = np.random.default_rng(1)

# ---------- 1. one want against all plans, random pay tables g(record, a)
def tables(K, N, kind):
    g = {}
    for n in range(N):
        for H in itertools.product(range(K), repeat=n):  # oldest first
            for a in range(K):
                base = g[(H[:-1], a)] if n else 0.0
                own = n and H[-1] == a
                if kind == "rises": g[(H, a)] = min(1, base + rng.exponential(.15)) if own else rng.random() ** 3
                elif kind == "own":  g[(H, a)] = None
    return g
def total(g, h): return sum(g[(h[:t], h[t])] for t in range(len(h)))
worst = 0; worst2 = 0; bad = 0; cnt = 0
for trial in range(400):
    K, N = [(2, 7), (3, 5), (2, 6)][trial % 3]
    g = tables(K, N, "rises")
    Q = max(total(g, h) for h in itertools.product(range(K), repeat=N))
    M = max(sum(g[(H + (a,) * j, a)] for j in range(N - n)) for n in range(N) for H in itertools.product(range(K), repeat=n) for a in range(K))
    p = max(g.values()); b = M * (1 + math.log(p * N / M)); cnt += 1; bad += Q > b + 1e-9; worst = max(worst, Q / b)
    # own practice best up to r
    B = max(total(g, (a,) * N) for a in range(K))
    r = max(g[(H, a)] / max(g[((a,) * len(H), a)], 1e-12) for (H, a) in g)
    if r * B < p * N: bad += Q > r * B * (1 + math.log(p * N / (r * B))) + 1e-9
print("prepare then stay, own best: cases", cnt, "violations", bad, "largest share of the bound", round(worst, 3))
bad = 0; wr = 0
for trial in range(400):
    K, N = [(2, 8), (3, 6)][trial % 2]; e = rng.random() * .3
    f = np.cumsum(rng.exponential(.2, (K, N)) * (rng.random((K, N)) < .4), 1)
    def G(H, a): return f[a, H.count(a)] + e * (hash((H, a)) % 997) / 997
    Q = max(sum(G(h[:t], h[t]) for t in range(N)) for h in itertools.product(range(K), repeat=N)); B = max(f[a].sum() for a in range(K))
    bad += Q > B + N * e + 1e-9
print("apart: violations", bad)
for N in (10, 100, 1000): print("full transfer, N", N, "best plan / best want", round(sum(1 / k for k in range(1, N + 1)), 3), "bound", round(1 + math.log(N), 3))

# ---------- 2. hidden order: exact worst case over agents
def kept(K, M, S, signs):
    """fewest episodes that suffice in the worst order; signs: 'step' or 'practice'. State: for the present step, practices given to each want since it began (as far as the agent can tell)."""
    @functools.lru_cache(None)
    def one(c):  # c: practices of each want in this step, nothing seen yet; worst number of further episodes to end the step. orders still possible: wants with c < M
        alive = [a for a in range(K) if c[a] < M]
        best = math.inf
        for a in alive:
            if signs == "practice":  # shows at once
                yes = M - 1; no = one(tuple(M if i == a else x for i, x in enumerate(c))) if len(alive) > 1 else 0
                v = 1 + max(yes, no)
            else:
                d = tuple(x + (i == a) for i, x in enumerate(c))
                rest = [b for b in range(K) if d[b] < M]
                v = 1 + (one(tuple(sorted(d))) if rest else 0)
            best = min(best, v)
        return best
    return S * one((0,) * K)
for K, M, S in [(2, 1, 2), (3, 1, 3), (3, 2, 2), (4, 3, 2), (5, 3, 3)]:
    print(f"kept, K={K} M={M} S={S}: step signs {kept(K, M, S, 'step')} (K M S = {K*M*S}); practice signs {kept(K, M, S, 'practice')} (S (K-1+M) = {S*(K-1+M)})")
def undone(K, S):
    """wrong step undoes all, signs, no saves: win-stay, else redo and try the next. worst order"""
    w = 0
    for s in itertools.product(range(K), repeat=S):
        t = 0; j = 0; known = []; tried = [0] * S
        while j < S:
            a = known[j] if j < len(known) else tried[j]
            t += 1
            if a == s[j]:
                if j == len(known): known.append(a)
                j += 1
            else: tried[j] += 1; j = 0
        w = max(w, t)
    return w
for K, S in [(3, 2), (3, 4), (4, 5), (5, 6)]: print(f"undone with signs, K={K} S={S}: no saves {undone(K, S)}, formula S+(K-1)S(S+1)/2 = {S + (K-1)*S*(S+1)//2}; saves {K*S}; no signs at least {K**S}")

# ---------- 3. one memory over all plans, additive gains, learner may be harmed; with and without saves
def life(K, N, G, u, saves, noise, beta, ell=.7, v=None, prior=1.0):
    d = K * K + K; v = v or max(noise ** 2, 1e-3)
    th = np.concatenate([u, G.ravel()])
    def f(c, a): x = np.zeros(d); x[a] = 1; x[K + np.arange(K) * K + a] = np.array(c) / N; return x
    def solve(q):
        @functools.lru_cache(None)
        def opt(n, z):  # z: frozenset of count vectors (saves) or a single one
            if n == 0: return 0.0, None
            best = None
            for c in (z if saves else (z,)):
                for a in range(K):
                    c2 = tuple(x + (i == a) for i, x in enumerate(c)); val = q(c, a) + opt(n - 1, z | {c2} if saves else c2)[0]
                    if best is None or val > best[0]: best = (val, (c, a))
            return best
        return opt
    c0 = (0,) * K; z = frozenset([c0]) if saves else c0
    true = lambda c, a: float(f(c, a) @ th)
    V = solve(true); P = np.eye(d) * prior; S = np.zeros(d); Pp, Sp = P, S; U = None; got = 0; det0 = 0.0; det = 0.0; err = 0; brok = 0; start = 0
    pmax = 1.0; V0 = V(N, z)[0]; sure = True
    for t in range(N):
        if U is None:
            Pp, Sp = P.copy(), S.copy(); w = lambda x, A=Pp: math.sqrt(max(x @ A @ x, 0)); sel = (Pp, Sp)
            U = solve(lambda c, a, A=Pp, B=Sp: float(f(c, a) @ B + beta * math.sqrt(max(f(c, a) @ A @ f(c, a), 0)))); start = t
        val, (c, a) = U(N - t, z); x = f(c, a); y = x @ th + noise * rng.normal(); got += y
        err += 2 * beta * math.sqrt(x @ Pp @ x) + noise * 0 - (y - x @ th)
        c2 = tuple(b + (i == a) for i, b in enumerate(c)); z = z | {c2} if saves else c2
        g = P @ x / (v + x @ P @ x); det += math.log(1 + x @ P @ x / v); S = S + g * (y - x @ S); P = P - np.outer(g, P @ x)
        if det - det0 >= ell and t + 1 < N: brok += min((t + 1 - start) * cmax(K, N, G, u, saves), U(N - t - 1, z)[0] - V(N - t - 1, z)[0]); U = None; det0 = det
    return V0, got, err + brok, brok
def cmax(K, N, G, u, saves):
    pays = [u[a] + G[b, a] for a in range(K) for b in range(K)] + list(u); return max(1.0, max(pays)) if saves else N
viol = n = 0; ratio = []
for trial in range(60):
    K, N, saves = [(2, 6, True), (3, 14, False), (2, 24, False)][trial % 3]
    u = rng.random(K) * .3; G = rng.normal(size=(K, K)) * .5
    if saves: # pays must be >= 0: lift
        lo = min(u[a] + min(0, G[:, a].min()) for a in range(K)); u = u - min(lo, 0)
    beta = math.sqrt(u @ u + (G ** 2).sum())
    V0, got, bound, brok = life(K, N, G, u, saves, 0.0, beta)
    n += 1; viol += V0 - got > bound + 1e-6; ratio.append((V0 - got) / max(bound, 1e-9))
print("one memory over all plans, no noise: lives", n, "violations", viol, "largest loss / bound", round(max(ratio), 3))
# loss against N, against the best plan and the best single want
for N in (10, 20, 40, 80):
    out = []
    for trial in range(6):
        K = 2; u = np.array([.0, .0]); G = np.array([[.1, 1.], [0, .1]]) if trial % 2 else np.array([[.1, 0], [1., .1]]); beta = 1.0
        V0, got, _, brok = life(K, N, G, u, False, .1, beta, prior=1.0)
        one = max(sum(u[a] + G[a, a] * t / N for t in range(N)) for a in range(K)); out.append((V0, got, one, brok))
    print("prepare and use, N", N, "best plan, got, best single want, broken:", np.round(np.mean(out, 0), 2))
