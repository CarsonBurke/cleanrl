"""Least price when the law of practice is unknown and common to all skills. Exact, no sampling. Regret against the best practice of the world in every episode.
FORECASTS (written before the first run)
 1 'one look': law G with prior 1/K, under it each skill is good with chance 1/K; practice 1 loses 1 and shows law and skill; good skills lose 0 after it; a steady skill loses a. a N = .9 K^2.
   Least price never looks and loses about .57 K; look once, go on only under G: below 2. Ratio about .3 K.
 2 'decoy': two laws, chance 1/2 each. A: practice 1 shows the sign of a good skill with chance 1/K, and a skill with the sign loses 0 after K more practices. B: every skill shows the sign, none comes good. a N = K^2 / 2.
   Least price never looks, about .16 K^2; look at one skill, no sign means A: about 1.2 K. Ratio about K/8. So neither a prior bounded below nor laws ordered by speed help.
 3 'hints': as 1, but a practice shows only a coin, 2/3 against 1/3, on the law (likelihood ratio 2 at most) and a sign as frequent under both laws. Ratio still grows, about like K / log K.
 4 small K by dynamic programming over all agents: least price over optimum grows from K = 1 (at most 1 + e, near 1) with K.
 5 wrong law, never corrected: a skill comes good after M practices with chance q, else never, and shows nothing before. Believed M' < M: regret grows like a N, even for M' = M - 1. M' = c M: at most c times (1 + e), about c or less."""
import sys
from functools import lru_cache
import numpy as np
sys.setrecursionlimit(10 ** 6)
class Skill:
    """types: {name: chance}; course(type, k) -> (outcome, loss), the same from practice L on"""
    def __init__(s, types, course, L): s.types, s.course, s.L = types, course, L
def fits(s, e, h): return all(s.course(e, k)[0] == o for k, o in enumerate(h))
def price(s, types, h, N):
    """least price with finds kept, belief `types` (chance of each type before h), discount N/(N+1)"""
    b = N / (N + 1)
    def value(x):
        @lru_cache(None)
        def V(h, best):
            w = {e: p for e, p in types.items() if p > 0 and fits(s, e, h)}; m = sum(w.values()); v = min(0., (best - x) / (1 - b))
            if m == 0: return v
            if len(h) >= s.L: return min(v, (sum(p * s.course(e, len(h))[1] for e, p in w.items()) / m - x) / (1 - b))
            c = 0.; nx = {}
            for e, p in w.items(): o, l = s.course(e, len(h)); c += p * l; nx.setdefault((o, l), 0.); nx[(o, l)] += p
            return min(v, c / m - x + b * sum(p * V(h + (o,), min(best, l)) for (o, l), p in nx.items()) / m)
        best = 1.
        for k in range(len(h)): best = min(best, min(s.course(e, k)[1] for e in types if fits(s, e, h))) if any(fits(s, e, h) for e in types) else best
        return V(h, best), best
    lo, hi = 0., value(0.)[1]
    if value(hi)[0] > -1e-12: return hi
    for _ in range(45):
        mid = (lo + hi) / 2
        if value(mid)[0] > -1e-12: lo = mid
        else: hi = mid
    return lo
def solve(laws, w, a, N, K):
    """laws: list of Skill, one per law, K skills each; exact regret of least price (posterior from all skills) and of the optimum"""
    T = len(laws); L = laws[0].L
    like = lambda th, h: sum(p for e, p in laws[th].types.items() if fits(laws[th], e, h))
    F = 0.
    for th in range(T):
        good = sum(p for e, p in laws[th].types.items() if min(laws[th].course(e, k)[1] for k in range(L + 1)) < a)
        F += w[th] * a * (1 - good) ** K
    @lru_cache(None)
    def post(hs):
        v = np.array([w[th] * np.prod([like(th, h) for h in hs]) for th in range(T)]); return v / v.sum()
    @lru_cache(None)
    def step(hs, i):
        P = post(hs); h = hs[i]; l = 0.; nx = {}
        for th in range(T):
            m = like(th, h)
            if m == 0: continue
            for e, p in laws[th].types.items():
                if p > 0 and fits(laws[th], e, h):
                    o, c = laws[th].course(e, len(h)); q = P[th] * p / m; l += q * c; g = h + (o,) if len(h) < L else h; nx[g] = nx.get(g, 0.) + q
        return l, tuple(nx.items())
    put = lambda hs, i, g: tuple(sorted(hs[:i] + (g,) + hs[i + 1:]))
    @lru_cache(None)
    def least(hs):
        best = (a, -1)
        for i, h in enumerate(hs):
            if i and hs[i - 1] == h: continue
            P = post(hs); types = {}; base = laws[0]
            # belief on (law, type) before h, given the other skills
            v = np.array([P[th] / like(th, h) if like(th, h) else 0. for th in range(T)]); v /= v.sum()
            joint = Skill({(th, e): v[th] * p for th in range(T) for e, p in laws[th].types.items()}, lambda te, k: laws[te[0]].course(te[1], k), L)
            x = price(joint, joint.types, h, N)
            if x < best[0] - 1e-9: best = (x, i)
        return best[1]
    @lru_cache(None)
    def R(hs, n):
        if n == 0: return 0.
        i = least(hs)
        if i < 0: return a * n
        l, nx = step(hs, i); return l + sum(q * R(put(hs, i, g), n - 1) for g, q in nx)
    @lru_cache(None)
    def O(hs, n):
        if n == 0: return 0.
        v = a * n
        for i in range(K):
            if i and hs[i - 1] == hs[i]: continue
            l, nx = step(hs, i); v = min(v, l + sum(q * O(put(hs, i, g), n - 1) for g, q in nx))
        return v
    s0 = ((),) * K
    return R(s0, N) - F * N, O(s0, N) - F * N
def one_look(q):
    c = lambda e, k: ((e, 1.) if k == 0 else (0, 0. if e == 'g' else 1.))
    return [Skill({'g': q, 'd': 1 - q}, c, 1), Skill({'x': 1.}, c, 1)]
def decoy(q, M):
    c = lambda e, k: ((e != 'd', 1.) if k == 0 else (0, 1.) if k <= M else (e == 'g', 0. if e == 'g' else 1.))
    return [Skill({'g': q, 'd': 1 - q}, c, M + 2), Skill({'b': 1.}, c, M + 2)]
print("4: all agents, exact. columns: K, N, least price, optimum, ratio", flush=True)
for name in ("one look", "decoy"):
    for K in (1, 2, 3, 4, 5):
        if name == "one look": a = .05; laws = one_look(1 / K); w = [1 / K, 1 - 1 / K] if K > 1 else [.5, .5]; N = int(.9 * K * K / a) if K > 1 else 30
        else:
            if K > 3: continue
            a = .1; laws = decoy(1 / K, K); w = [.5, .5]; N = max(int(.8 * K * K / a), 10)
        r, o = solve(laws, w, a, N, K); print(f"  {name:9s} {K} {N:4d}  {r:7.3f} {o:7.3f}  {r / o:6.2f}", flush=True)
print("1-3: large K. price of a fresh skill over a (never practised if > 1), least price's regret, the named agent's regret, ratio")
for K in (4, 8, 16, 32, 64):
    q = 1 / K; some = 1 - (1 - q) ** K
    a = 1 / 50; N = int(.9 * K * K / a); L = one_look(q); J = Skill({(0, 'g'): q * q, (0, 'd'): q * (1 - q), (1, 'x'): 1 - q}, lambda te, k: L[te[0]].course(te[1], k), 1)
    p = price(J, J.types, (), N); r = q * some * a * N; tries = sum((1 - q) ** j for j in range(K)); s = (1 - q) * (1 - a) + q * (tries - a * tries * (1 - (1 - q) ** K) / 1)
    s = (1 - q) * (1 - a) + q * tries                                     # upper bound: every look counted in full
    M = K; a2 = 1 / 50; N2 = int(.5 * K * K / a2); D = decoy(q, M); J2 = Skill({(0, 'g'): q / 2, (0, 'd'): (1 - q) / 2, (1, 'b'): .5}, lambda te, k: D[te[0]].course(te[1], k), M + 2)
    p2 = price(J2, J2.types, (), N2); r2 = .5 * some * a2 * N2
    s2 = .5 * 1 + .5 * (q * (1 + a2 * N2) + (1 - q) * (tries + M))         # upper bound
    print(f"  K {K:3d}: one look {p / a:5.2f} {r:7.2f} {s:5.2f} {r / s:6.2f} | decoy {p2 / a2:5.2f} {r2:8.1f} {s2:6.1f} {r2 / s2:6.2f}", flush=True)
print("3: hints. practice 1 loses 1, shows a coin (2/3 under G, 1/3 under not G) and a sign (chance 1/K under both); a sign is worth 0 from practice 2 on only under G. prior of G 1/K")
for K in (8, 16, 32, 64, 128, 256):
    q = 1 / K; a = 1 / 50; some = 1 - (1 - q) ** K
    c = lambda e, k: ((e[1:], 1.) if k == 0 else (0, 0. if e[0] == 1 and e[2] else 1.))
    ty = {(g, s, t): (q if g else 1 - q) * ((2 if s == g else 1) / 3) * (q if t else 1 - q) for g in (0, 1) for s in (0, 1) for t in (0, 1)}
    f = .5; N = int(f * K * K / a); sk = Skill(ty, c, 1); p = price(sk, ty, (), N)
    # agent: look at fresh skills until the coin's odds pass m wins or n losses; signs are taken up only once G is believed. walk on net heads, exact.
    best = None
    G = a * N
    for up in range(1, 24):
        for down in (1, 2, 3, 4, 6):
            res = {}
            for g in (0, 1):
                ph = 2 / 3 if g else 1 / 3; d = {0: 1.}; looks = 0.; acc = 0.
                for n in range(K):
                    alive = sum(d.values()); looks += alive; nd = {}
                    for z, m in d.items():
                        for dz, pr in ((1, ph), (-1, 1 - ph)):
                            if z + dz >= up: acc += m * pr
                            elif z + dz > -down: nd[z + dz] = nd.get(z + dz, 0.) + m * pr
                    d = nd
                res[g] = (looks, acc)
            v = (1 - q) * (res[0][0] + res[0][1] * (K + K * q * 1)) + q * (res[1][0] + res[1][1] * (K + 2) + (1 - res[1][1]) * some * G)
            if best is None or v < best[0]: best = (v, up, down)
    r = q * some * G; print(f"  K {K:3d}: price/a {p / a:5.2f}  least price {r:7.2f}  agent <= {best[0]:6.2f} (odds 2^{best[1]}, 2^-{best[2]})  ratio >= {r / best[0]:5.2f}", flush=True)
print("5: wrong law. K = 10 skills, good with chance .3 after M = 20 practices, a = .1; regret of least price by belief M', over that by the true M")
def wrong(M, Mb, q, K, a, N):
    c = lambda m: (lambda e, k: (1, 0.) if e == 'g' and k >= m else (0, 1.))
    sk = Skill({'g': q, 'd': 1 - q}, c(Mb), Mb + 1)
    silent = [price(sk, sk.types, (0,) * k, N) for k in range(Mb + 2)]
    # how far a skill is followed: silent practices until the price passes a (all skills alike, so one after the other)
    f = 0
    while f < len(silent) and silent[f] < a - 1e-12: f += 1
    tot = 0.; alive = 1.; t = 0
    for i in range(K):
        if f > M:                                                                  # practice M+1 shows it
            tot += alive * (q * min(M, N - t) + (1 - q) * min(f, N - t)); alive_next = alive * (1 - q); t = min(N, t + f); alive = alive_next
        else: tot += alive * min(f, N - t); t = min(N, t + f)
        if t >= N: break
    good = (1 - q) ** K
    tot += alive * (N - t) * a - good * a * N
    return tot, f
for N in (1000, 5000, 20000):
    base = wrong(20, 20, .3, 10, .1, N)[0]
    print(f"  N {N}: true {base:7.1f} | " + ", ".join(f"M' {m}: {wrong(20, m, .3, 10, .1, N)[0] / base:6.2f}" for m in (10, 13, 19, 21, 30, 40, 80)), flush=True)
