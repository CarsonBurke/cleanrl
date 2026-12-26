"""Exact numbers for small worlds: `plain_rough` / `plain_left`, `one_plan`, `coins_late`, `no_shelter`.
World as `Evidence.table`: K skills lose 1 for n practices and show coins, practice n + 1 shows the kind and loses 0 if good. Steady skill loses a.
Belief on kinds: `evens` over K + 1 indices (one is the steady skill and means nothing), so P(kinds b) = the sum over that index."""
import itertools, math
from functools import lru_cache

def evens(K):
    M = K + 1
    f = lambda s: 1 / ((M + 1) * math.comb(M, s))
    return {b: f(sum(b)) + f(sum(b) + 1) for b in itertools.product((0, 1), repeat=K)}

class World:
    """starts: weights on the number m of practices in which a good skill tosses the dud's coin q before p."""
    def __init__(s, K, n, N, a, p, q, starts=None, qt=None, prior=None):
        s.K, s.n, s.N, s.a, s.p, s.q, s.qt = K, n, N, a, p, q, q if qt is None else qt
        s.w = starts or {0: 1.0}; s.prior = prior or evens(K); s.b = N / (N + 1)
        s.price = lru_cache(None)(s._price)
    def coins(s, h, m, p, q):
        r = 1.0
        for k, o in enumerate(h[:s.n]):
            c = q if k < m else p; r *= c if o else 1 - c
        return r
    def G(s, h):
        if len(h) > s.n and not h[s.n]: return 0.0
        return sum(w * s.coins(h, m, s.p, s.q) for m, w in s.w.items())
    def D(s, h, q=None):
        if len(h) > s.n and h[s.n]: return 0.0
        return s.coins(h, s.n + 9, 0, s.q if q is None else q)
    def best(s, h): return 0.0 if len(h) > s.n and h[s.n] else 1.0
    def like(s, H, b): return math.prod(s.G(h) if g else s.D(h) for h, g in zip(H, b))
    def good(s, H, i):
        d = {b: w * s.like(H, b) for b, w in s.prior.items()}; z = sum(d.values())
        return sum(v for b, v in d.items() if b[i]) / z
    # truth: kinds b, a start for each good skill, coin qt for duds
    def step(s, H, i, b, M):
        h = H[i]
        if len(h) == s.n: return [(b[i], 1.0)]
        c = (s.q if len(h) < M[i] else s.p) if b[i] else s.qt
        return [(1, c), (0, 1 - c)]
    def _price(s, h, odds):
        """`keptPrice` of one skill whose chance to be good after h is odds / (1 + odds), up to rounding"""
        if len(h) > s.n: return s.best(h)
        g0 = odds / (1 + odds); wt = lambda h2, k: (g0 * s.G(h2) / s.G(h)) if k else ((1 - g0) * s.D(h2) / s.D(h))
        def V(x):
            stop = min(0.0, (1 - x) / (1 - s.b))
            def v(h2):  # times the chance of h2
                g, d = wt(h2, 1), wt(h2, 0); z = g + d
                if z == 0: return 0.0
                if len(h2) == s.n: go = g * (-x - s.b * x / (1 - s.b)) + d * (1 - x + s.b * stop)
                else: go = z * (1 - x) + s.b * (v(h2 + (1,)) + v(h2 + (0,)))
                return min(z * stop, go)
            return v(h)
        lo, hi = 0.0, 1.0
        for _ in range(45):
            x = (lo + hi) / 2
            if V(x) >= -1e-12: lo = x
            else: hi = x
        return lo
    def act_least(s, H):
        pr = []
        for i in range(s.K):
            g = s.good(H, i); pr.append(s.best(H[i]) if len(H[i]) > s.n else s.price(H[i], round(g / (1 - g), 12)))
        y = min([s.a] + [s.best(h) for h in H]); i = min(range(s.K), key=lambda i: pr[i])
        return i if pr[i] < min(s.a, s.best(H[i])) - 1e-9 and pr[i] < y - 1e-9 else None
    def net(s, H, i):
        """N * mean saving - mean of what is left"""
        if len(H[i]) > s.n: return 0.0
        y = min([s.a] + [s.best(h) for h in H]); g = s.good(H, i)
        return s.N * g * y - (s.n - len(H[i]) + (1 - g))
    def act_plain(s, H):
        v = [s.net(H, i) for i in range(s.K)]; i = max(range(s.K), key=lambda i: v[i])
        return i if v[i] > 1e-12 else None
    def run(s, act, b, M, J=()):
        """(loss in N episodes against the best of the world, practice part of the loss, sum over held episodes / N of what is left of J)"""
        best = 0.0 if any(b) else s.a
        def go(H, t):
            if t == s.N: return (0.0, 0.0, 0.0)
            i = act(H)
            if i is None:
                y = min([s.a] + [s.best(h) for h in H])
                left = sum(0 if len(H[j]) > s.n else s.n - len(H[j]) + (1 - b[j]) for j in J)
                return ((s.N - t) * (y - best), 0.0, (s.N - t) / s.N * left)
            c = 0.0 if len(H[i]) == s.n and b[i] else 1.0
            r = [c - best, c, 0.0]
            for o, pr in s.step(H, i, b, M):
                if pr:
                    x = go(H[:i] + (H[i] + (o,),) + H[i + 1:], t + 1)
                    r = [u + pr * v for u, v in zip(r, x)]
            return tuple(r)
        return go(((),) * s.K, 0)

def part1():
    print("plain rule, exact means. truth = belief (w = 1, J = all): loss | plain_rough at best | plain_left | plain_le_all = build all | never try")
    for K, n, N, a, p, q in [(1, 0, 8, .5, .5, .5), (1, 1, 8, .5, .9, .1), (2, 1, 8, .5, .9, .1), (2, 1, 20, .5, .9, .1), (2, 2, 20, .5, .9, .1), (3, 1, 12, .5, .9, .1), (3, 1, 40, .5, .9, .1)]:
        W = World(K, n, N, a, p, q); al = tuple(range(K)); M = (0,) * K
        E = [0.0] * 5
        for b, w in W.prior.items():
            r = W.run(W.act_plain, b, M, al); build = K * (n + 1) - sum(b)
            for k, v in enumerate((r[0], r[1] + build, r[1] + r[2], build, N * a * any(b))): E[k] += w * v
        print(f"  K={K} n={n} N={N}: " + " | ".join(f"{x:.2f}" for x in E))
    print("truth: only skill 1 good, w = its share, J = {1}: loss | plain_rough at best | plain_left | build all | never try | w")
    for K, n, N, a, p, q in [(1, 1, 20, .5, .9, .1), (2, 1, 20, .5, .9, .1), (3, 1, 40, .5, .9, .1), (3, 2, 40, .5, .9, .1), (4, 1, 60, .5, .9, .1)]:
        W = World(K, n, N, a, p, q); M = (0,) * K; b0 = (1,) + (0,) * (K - 1); w = W.prior[b0]
        r = W.run(W.act_plain, b0, M); q1 = sum(v for b, v in W.prior.items() if b[0])
        left = sum(v * W.run(W.act_plain, b, M, (0,))[2] for b, v in W.prior.items())
        print(f"  K={K} n={n} N={N}: {r[0]:.2f} | {r[1] + (n + 1 - q1) / w:.2f} | {r[1] + left / w:.2f} | {K * (n + 1) - 1} | {N * a:.1f} | {w:.4f}")

def part2():
    print("one_plan, exact forecasts, plans: hold; build in a fixed order until one is good. K skills, n = 1. rule by truth | bound min over plans / w | best plan by truth | worst world: rule, bound")
    for K, N, a in [(1, 8, .5), (2, 8, .5), (2, 20, .5), (3, 20, .5)]:
        W = World(K, 1, N, a, .9, .1); M = (0,) * K
        def plan(order):
            def act(H):
                if any(W.best(h) == 0 for h in H): return None
                for i in order:
                    if len(H[i]) <= W.n: return i
                return None
            return act
        plans = [lambda H: None] + [plan(o) for k in range(1, K + 1) for o in itertools.permutations(range(K), k)]
        @lru_cache(None)
        def val(k, H, t, b):  # loss of plan k from H at t in world b
            if t == N: return 0.0
            best = 0.0 if any(b) else a; i = plans[k](H)
            if i is None: return (N - t) * (min([a] + [W.best(h) for h in H]) - best)
            c = 0.0 if len(H[i]) == W.n and b[i] else 1.0
            return c - best + sum(pr * val(k, H[:i] + (H[i] + (o,),) + H[i + 1:], t + 1, b) for o, pr in W.step(H, i, b, M) if pr)
        def pick(H, t): return min(range(len(plans)), key=lambda k: sum(v * W.like(H, b) * val(k, H, t, b) for b, v in W.prior.items()))
        def act_t(H): t = sum(map(len, H)); return plans[pick(H, t)](H)  # the rule holds for good once it holds
        rule = {b: W.run(act_t, b, M)[0] for b in W.prior}
        bel = min(sum(v * val(k, ((),) * K, 0, b) for b, v in W.prior.items()) for k in range(len(plans)))
        mean = sum(v * rule[b] for b, v in W.prior.items())
        print(f"  K={K} N={N}: by the belief rule {mean:.3f}, best single plan {bel:.3f}; " + "; ".join(f"{''.join(map(str, b))}: {rule[b]:.2f} <= {bel / v:.2f} (best plan there {min(val(k, ((),) * K, 0, b) for k in range(len(plans))):.2f})" for b, v in sorted(W.prior.items()) if sum(b) <= 1 and list(b) == sorted(b, reverse=True)))

def fair_miss(W, C, m):
    """the true chance that the odds D / G ever pass C on a good skill that starts at m"""
    def go(h):
        if W.D(h) > C * W.G(h): return 1.0
        if len(h) >= W.n: return 0.0
        c = W.q if len(h) < m else W.p
        return c * go(h + (1,)) + (1 - c) * go(h + (0,))
    return go(())

def part3():
    print("coins_late, one good skill that starts at m, others duds (right coins): loss of least price | coins_late, best C (good term, dud terms) | told_wrong, best C, exact chances and spend | build all | never try")
    grid = [math.exp(x / 20) for x in range(-160, 200)]
    for K, n, N, m in [(1, 2, 30, 0), (1, 2, 200, 0), (1, 2, 200, 1), (2, 2, 30, 0), (2, 2, 200, 1), (2, 3, 200, 0), (3, 2, 60, 0), (3, 2, 500, 0)]:
        a, p, q = .5, .9, .1; w = {k: 1 / (n + 1) for k in range(n + 1)}
        W = World(K, n, N, a, p, q, w); b = (1,) + (0,) * (K - 1); M = (m,) * K
        r = W.run(W.act_least, b, M)[0]
        ex = math.exp((n + 1) / N); f = q * math.sqrt(p / q) + (1 - q) * math.sqrt((1 - p) / (1 - q))
        lim = max(1, a * (N + 1) * (K + 1) / (1 - a))
        tail = lambda k: sum(w[j] for j in range(k, n + 1))
        bear = sum(min(1, math.sqrt(2 * lim) * sum(math.sqrt(w[j]) * f ** (k - j) for j in range(k))) if 2 * lim * tail(k) <= 1 else 1 for k in range(n + 1))
        good = min(n + 1 + ex * (n + 1) * (1 + C * (K + 1)) + a * N / (w[m] * C) for C in grid)
        def spend(h):
            if W.D(h) > lim * W.G(h) or len(h) > n: return 0.0
            return 1 + (spend(h + (0,)) if len(h) == n else q * spend(h + (1,)) + (1 - q) * spend(h + (0,)))
        told = min(n + 1 + ex * (n + 1) * (1 + C * (K + 1)) + a * N * fair_miss(W, C, m) for C in grid)
        print(f"  K={K} n={n} N={N} m={m}: {r:.2f} | {good + (K - 1) * bear:.0f} ({good:.0f} + {(K - 1) * bear:.1f}) | {told + (K - 1) * spend(()):.0f} | {K * (n + 1) - 1} | {a * N:.0f}")

def part4():
    print("no_shelter, K silent skills, n practices before the one that shows; a = .5, d = 1. least R of an agent that builds each skill or never tries | old bound | sharp bound")
    for K, n, N in [(1, 1, 50), (1, 10, 50), (3, 10, 200), (10, 10, 200), (10, 10, 2000)]:
        a = .5; S = (1 - a) * n * K; g = a * N
        # worlds: none good; only j good. build all in order: duds world (1 - a) K (n + 1); last good world K (n + 1) - 1
        R = min(max((1 - a) * K * (n + 1), K * (n + 1) - 1), a * N)
        old = S / 2 if S / 2 < g / (2 * math.exp(2 / math.e)) else g / (2 * math.exp(2 / math.e))
        print(f"  K={K} n={n} N={N}: {R:.1f} | {old:.1f} | {S * g / (S + g):.1f}")

if __name__ == '__main__':
    part1(); part2(); part3(); part4()
