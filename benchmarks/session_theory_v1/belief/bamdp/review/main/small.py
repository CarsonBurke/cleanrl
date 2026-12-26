"""Exact: loss of least price against the least value of `main`'s bound over go, way, c, bad (one choice per true world).
Skills: T practices losing 1; the first T-1 show a coin (chance p of 1 if good, q if dud); the T-th loses 0 if good, else 1. Steady skill loses a.
Belief: joint weight on kinds m(b), coins right. Truth: kinds b fixed."""
import itertools, math, sys
from functools import lru_cache
import numpy as np

def trees(d, T):
    """All plans from a node at depth d: None (stop) or (plan after 0, plan after 1). Depth T-1: go or stop."""
    if d == T - 1: return [None, ()]
    sub = trees(d + 1, T)
    return [None] + [(x, y) for x in sub for y in sub]

class W:
    def __init__(s, K, T, N, a, p, q, m):
        s.K, s.T, s.N, s.a, s.p, s.q, s.m = K, T, N, a, p, q, m  # m: dict kinds -> weight
        s.beta = N / (N + 1)
    def lik(s, h, good):  # h: tuple of coins, then possibly 'G'/'D'
        r = 1.0
        for o in h:
            if o in (0, 1): c = s.p if good else s.q; r *= c if o else 1 - c
            else: r *= (o == 'G') == good
        return r
    def good_chance(s, H, i):
        n = d = 0.0
        for b, w in s.m.items():
            l = w
            for j in range(s.K): l *= s.lik(H[j], b[j])
            d += l; n += l * b[i]
        return n / d
    def best(s, h): return 0.0 if h and h[-1] == 'G' else 1.0
    def price(s, g, h):
        """kept price; g: chance good given everything."""
        if len(h) >= s.T: return s.best(h)
        n0 = len(h); be = s.beta
        def V(x):
            def v(n, g):
                stop = min(0.0, (1 - x) / (1 - be))
                if n == s.T - 1:
                    go = g * (0 - x + be * min(0.0, (0 - x) / (1 - be))) + (1 - g) * (1 - x + be * stop)
                else:
                    p1 = g * s.p + (1 - g) * s.q; p0 = 1 - p1
                    go = 1 - x + be * ((p1 * v(n + 1, g * s.p / p1) if p1 else 0) + (p0 * v(n + 1, g * (1 - s.p) / p0) if p0 else 0))
                return min(stop, go)
            return v(n0, g)
        lo, hi = 0.0, 1.0
        for _ in range(45):
            x = (lo + hi) / 2
            if V(x) >= -1e-12: lo = x
            else: hi = x
        return lo
    def saves(s, g, h, y):
        """largest N * saving - loss over plans, from now on (for the plain rule), and for the plan that always goes on, with sunk loss"""
        whole = s.N * g * y - ((s.T - g))
        return whole
    def act(s, H, rule):
        """skill to practise or None (live)"""
        y = min([s.a] + [s.best(h) for h in H])
        gs = [s.good_chance(H, i) for i in range(s.K)]
        if rule == 'least':
            pr = [s.price(gs[i], H[i]) for i in range(s.K)]
            i = min(range(s.K), key=lambda i: (round(pr[i], 9), i))
            return i if pr[i] < y - 1e-9 and len(H[i]) < s.T else None
        ok = [i for i in range(s.K) if len(H[i]) < s.T and s.saves(gs[i], H[i], y) > 1e-9]
        if not ok: return None
        if rule == 'turn': return ok[0]
        if rule == 'most': return max(ok, key=lambda i: (round(gs[i], 9), -i))
        if rule == 'least hope': return min(ok, key=lambda i: (round(gs[i], 9), i))
    def run(s, b, rule):
        """list of (prob, path of (H, action)), the last with action None = for the rest"""
        out = []
        def go(H, pr, path):
            i = s.act(H, rule) if len(path) < s.N else None
            if len(path) == s.N: out.append((pr, path)); return
            if i is None: out.append((pr, path + [(H, None)])); return
            n = len(H[i])
            if n == s.T - 1: nxt = [(1.0, 'G' if b[i] else 'D')]
            else:
                c = s.p if b[i] else s.q; nxt = [(c, 1), (1 - c, 0)]
            for r, o in nxt:
                if r > 0: go(H[:i] + (H[i] + (o,),) + H[i + 1:], pr * r, path + [(H, i)])
        go(((),) * s.K, 1.0, [])
        return out
    def worth(s, H, i):
        h = H[i]
        if len(h) >= s.T: return s.best(h) > 0 and 1.0 <= s.a  # best 1, loses 1, low = 1: never for a < 1
        g = s.good_chance(H, i)
        loss = 1 - g if len(h) == s.T - 1 else 1.0
        return loss <= s.a + s.N * g * s.a
    def ev(s, tree, h, good, what):
        """over the whole course given it shows h: chance to run through / loss of the plan"""
        T = s.T
        node, on, loss, k = tree, 1, 0.0, 0
        for o in h:
            if node is None: on = 0; break
            loss += 0.0 if o == 'G' else 1.0
            k += 1
            if o in (0, 1): node = node[o]
        if len(h) == T or not on: return on if what == 'run' else loss
        def rec(node, k):
            if node is None: return 0.0, 0.0
            if k == T - 1: return 1.0, (0.0 if good else 1.0)
            c = s.p if good else s.q
            r1, l1 = rec(node[1], k + 1); r0, l0 = rec(node[0], k + 1)
            return c * r1 + (1 - c) * r0, 1 + c * l1 + (1 - c) * l0
        r, l = rec(node, k)
        return r if what == 'run' else loss + l
    def bound(s, b, rule):
        P = s.run(b, rule); N, a, T, K = s.N, s.a, s.T, s.K
        floor = 0.0 if any(b) else a
        prac = live = 0.0; visit = [set() for _ in range(K)]; occ = {}
        for pr, path in P:
            for t, (H, i) in enumerate(path):
                w = pr * (N - t if i is None else 1)
                y = min([a] + [s.best(h) for h in H])
                if i is None: live += w * (y - floor)
                else: prac += w * ((0.0 if (len(H[i]) == T - 1 and b[i]) else 1.0) - floor)
                key = (H, 'P' if i is not None else ('F' if y == 0 else 'L'))
                occ[key] = occ.get(key, 0) + w
                for j in range(K):
                    if s.worth(H, j): visit[j].add(H[j])
        # go: least set; its spend by the truth
        go = 0.0
        for j in range(K):
            def rec(h):
                if h not in visit[j]: return 0.0
                if len(h) == T - 1: return 0.0 if b[j] else 1.0
                c = s.p if b[j] else s.q
                return 1 + c * rec(h + (1,)) + (1 - c) * rec(h + (0,))
            go += rec(())
        ek = math.exp(T / N) / N
        rest = 0.0; split = {'P': 0.0, 'F': 0.0, 'L': 0.0, 'stop': 0.0}
        for j in range(K):
            if not b[j]: continue
            gc = {}
            top = None
            for tree in trees(0, T):
                stop = N * a * (1 - s.ev(tree, (), True, 'run'))
                part = {'P': 0.0, 'F': 0.0, 'L': 0.0, 'stop': stop}
                tot = stop
                if top is not None and tot >= top[0]: continue
                for (H, kind), w in occ.items():
                    if (H, j) not in gc: gc[H, j] = s.good_chance(H, j)
                    g = gc[H, j]
                    r = s.ev(tree, H[j], True, 'run')
                    if r == 0: x = 0.0
                    else:
                        owed = g * s.ev(tree, H[j], True, 'loss') + (1 - g) * s.ev(tree, H[j], False, 'loss')
                        x = min(a, ek * owed / g)
                    part[kind] += w * x; tot += w * x
                if top is None or tot < top[0]: top = (tot, part, tree)
            rest += top[0]
            for k in split: split[k] += top[1][k]
        return dict(true=prac + live, prac=prac, live=live, go=go, wait=rest, bound=go + rest, **split)

def uniform_share(K):
    return {b: 1 / (K + 1) / math.comb(K, sum(b)) for b in itertools.product((0, 1), repeat=K)}
def alone(K, g):
    return {b: math.prod(g if x else 1 - g for x in b) for b in itertools.product((0, 1), repeat=K)}

if __name__ == "__main__":
    f = lambda d, ks: "  ".join(f"{k} {d[k]:7.2f}" for k in ks)
    ks = ['true', 'prac', 'live', 'bound', 'go', 'wait', 'P', 'F', 'L', 'stop']
    print("wait split: P while practising, F after a good skill is had, L living without one, stop: a N chance(way stops)")
    for name, K, T, p, q in (("coins .8/.2", 3, 3, .8, .2), ("silent", 3, 3, .5, .5), ("coins .8/.2", 2, 3, .8, .2)):
        for N in (12, 30, 100, 1000):
            w = W(K, T, N, .5, p, q, uniform_share(K))
            tot = {k: 0.0 for k in ks}
            for b, m in w.m.items():
                r = w.bound(b, 'least')
                assert r['bound'] >= r['true'] - 1e-9, (b, r)
                for k in ks: tot[k] += m * r[k]
                if K == 3 and N == 30 and sum(b) <= 1: print("     world", b, f(r, ks), f" x{r['bound']/max(r['true'],1e-9):.2f}")
            print(f"K {K} T {T} {name:12} N {N:5} mean: {f(tot, ks)}  times too large {tot['bound']/tot['true']:.2f}", flush=True)
            if K == 3:
                for rule in ('turn', 'most', 'least hope'):
                    x = [(m, w.bound(b, rule)) for b, m in w.m.items()]
                    assert all(r['bound'] >= r['true'] - 1e-9 for _, r in x)
                    print(f"        plain rule, order '{rule}': true {sum(m*r['true'] for m,r in x):7.2f}  bound {sum(m*r['bound'] for m,r in x):7.2f}")
    # random small worlds
    rng = np.random.default_rng(1); R = []
    for _ in range(300):
        K, T = 2, int(rng.integers(1, 4)); N = int(rng.choice([10, 20, 50, 200])); a = float(rng.uniform(.1, .9))
        p, q = rng.uniform(.05, .95, 2); g = rng.dirichlet(np.ones(4)); m = {b: float(x) for b, x in zip(itertools.product((0, 1), repeat=2), g)}
        w = W(K, T, N, a, float(p), float(q), m)
        x = [(m_, w.bound(b, 'least')) for b, m_ in w.m.items()]
        assert all(r['bound'] >= r['true'] - 1e-9 for _, r in x)
        t, bd = sum(m_ * r['true'] for m_, r in x), sum(m_ * r['bound'] for m_, r in x)
        R.append((bd / t, bd - t, sum(m_ * (r['go'] - r['prac']) for m_, r in x), sum(m_ * (r['wait'] - r['live']) for m_, r in x), K, T, N, round(a, 2)))
    q_ = np.quantile([r[0] for r in R], [0, .1, .5, .9, 1])
    print("random worlds, K 2, T 1..3, 300: bound/true quantiles 0 .1 .5 .9 1:", np.round(q_, 2), " mean excess by go", round(np.mean([r[2] for r in R]), 2), " by wait and stop", round(np.mean([r[3] for r in R]), 2))
