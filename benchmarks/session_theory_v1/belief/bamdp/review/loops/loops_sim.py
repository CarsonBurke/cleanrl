"""Exact pay of learners in small worlds of loops with gaps. Each gap closes with chance q (known), a try takes c acts and tells which. A policy maps (what is known, acts left) to a gap or to living on the best closed loop."""
import itertools, numpy as np
rng = np.random.default_rng(1)
N = 2000
def world(kind):
    ng = 6
    q = rng.uniform(.2, .9, ng); c = rng.integers(5, 200, ng); g = 1.
    if kind == 'one gap each': loops = [(i,) for i in range(4)]
    if kind == 'three gaps each': ng = 6; loops = [(0, 1, 2), (3, 4, 5)]
    if kind == 'shared gaps': loops = [tuple(sorted(rng.choice(6, rng.integers(2, 4), replace=False))) for _ in range(4)]
    if kind == 'decoys': loops = [(0, 1), (2,), (3,), (4,), (5,)]
    G = 1 + rng.uniform(-.5, 1.5, len(loops))
    if kind == 'decoys': G[1:] = rng.uniform(.2, 1., 4); G[0] = 2.
    return q, c, g, loops, G
def rate(w, st):
    q, c, g, loops, G = w
    return max([g] + [G[i] for i, l in enumerate(loops) if all(st[k] == 1 for k in l)])
def order(w, gaps):  # cheapest and likeliest to fail first
    return sorted(gaps, key=lambda k: w[1][k] / (1 - w[0][k]))
def plans(w, st):
    """for each loop still possible: Q, cost in all, mean cost, gain, first gap"""
    q, c, g, loops, G = w; now = rate(w, st); out = []
    for i, l in enumerate(loops):
        if any(st[k] == 2 for k in l): continue
        o = order(w, [k for k in l if st[k] == 0])
        if not o: continue
        Q, m = 1., 0.
        for k in o: m += Q * c[k]; Q *= q[k]
        out.append((Q, sum(c[k] for k in o), m, G[i] - now, o[0], len(o), now))
    return out
def choose(name, w, st, n):
    """array over n of the gap tried, -1 to live on"""
    P = plans(w, st); a = np.full(n.shape, -1); b = np.zeros(n.shape)
    if name == 'all new':
        o = [k for k in {k for l in w[3] for k in l} if st[k] == 0]
        return np.full(n.shape, min(o)) if o else a
    for Q, C, m, d, k, left, now in P:
        if name == 'gap alone': v = (Q * (n - C) * d - m * now) if left == 1 else np.zeros(n.shape)
        if name == 'n(G-g)q': v = Q * n * d
        if name == 'less its cost': v = Q * (n - C) * d - m * now
        if name == 'hope as yes': v = (n - C) * d - C * now
        t = v > b; a[t] = k; b[t] = v[t]
    return a
def value(w, name):
    q, c, g, loops, G = w; n = np.arange(N + 1.); V = {}
    used = {k for l in loops for k in l}
    for st in sorted(itertools.product(range(3), repeat=6), key=lambda s: s.count(0)):
        if any(st[k] for k in range(6) if k not in used): continue
        live = n * rate(w, st); opt = {}
        for k in used:
            if st[k]: continue
            y = V[st[:k] + (1,) + st[k+1:]]; z = V[st[:k] + (2,) + st[k+1:]]
            v = np.zeros(N + 1); v[c[k]:] = q[k] * y[:N + 1 - c[k]] + (1 - q[k]) * z[:N + 1 - c[k]]; opt[k] = v
        if name == 'best': V[st] = np.max([live] + list(opt.values()), 0)
        else:
            a = choose(name, w, st, n); v = live.copy()
            for k in opt: v[a == k] = opt[k][a == k]
            V[st] = v
    return V[(0,) * 6][[200, 500, 1000, 2000]]
names = ['gap alone', 'all new', 'n(G-g)q', 'less its cost', 'hope as yes']
print('loss against the best learner that knows the chances, % of what it earns; mean (worst) of 40 worlds; acts 200, 500, 1000, 2000')
for kind in ['one gap each', 'three gaps each', 'shared gaps', 'decoys']:
    W = [world(kind) for _ in range(40)]; B = np.array([value(w, 'best') for w in W])
    for nm in names:
        L = 100 * (1 - np.array([value(w, nm) for w in W]) / B)
        assert L.min() > -1e-9
        print(f'{kind:16s} {nm:14s}', '  '.join(f'{a:5.1f} ({b:5.1f})' for a, b in zip(L.mean(0), L.max(0))), flush=True)
