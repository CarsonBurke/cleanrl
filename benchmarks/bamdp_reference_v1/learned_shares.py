"""Least price when the share of skills that pay is common to all, unknown and uniform beforehand. Prices are per skill, from its marginal belief given all that was seen.

A steady skill loses a. Building a skill takes L practices that lose 1 each; if it is good the last one already loses nothing (or `level`), else it never does. Exact, no draws except where said.
Forecasts, written first:
 1 alike skills: tries go on for about (1 + a N) / ((1 - a) L) duds, e / (1 - a) more than a N / (e L) says. At K = 34 all are tried for L = 5 and 20; with L = 50 and N = 500 not all.
 2 alike skills, mean loss under the belief over that of the best agent: below 1.3 for every K.
 3 unlike skills (cheap ones that tell the share, dear ones that pay): worst ratio at K = 34 below 3, where the kind and unkind law of common_law.py gave 11.
 4 progress that shows, any two kinds of skill, worst true world: loss / (K L) does not grow with K beyond 3.
"""
import itertools
import math
from functools import lru_cache

import numpy as np

E = math.e


def price(p, L, N, level=0.0):
    """Price of a skill not yet begun: good with chance p, then it loses `level`."""
    b = N / (N + 1)
    R, Q = (1 - b**L) / (1 - b), p * b ** (L - 1)
    return min((R - Q * (1 - level) + Q * N * level) / (R + Q * N), 1.0)


def one(k):
    return 1 / (k + 2)


def two(k):
    """Good only if live and paying, both shares uniform; k duds that show nothing of why."""
    H = [0.0]
    for i in range(1, k + 3):
        H.append(H[-1] + 1 / i)
    return 1 - H[k + 2] / (k + 2) / (H[k + 1] / (k + 1))


def tries(a, L, N, chance=one, top=10**6):
    k = 0
    while k < top and price(chance(k), L, N) < a:
        k += 1
    return k


def lost(n, first, a, L, N, some):
    """Loss over the floor if up to n skills are tried, `first` is the place of the first good one (None: none among all), `some`: any good at all."""
    total = t = 0
    for k in range(n):
        if t + L > N:
            break
        t += L
        if first == k:
            return total + L - 1
        total += L
    floor = 0 if some else a
    return total + (N - t) * a - N * floor


def by_count(n, K, s, a, L, N):
    """Mean with exactly s good among K, places by lot."""
    if s == 0:
        return lost(n, None, a, L, N, False)
    out, left = 0.0, 1.0
    for k in range(K - s + 1):
        q = s / (K - k)
        out += left * q * lost(n, k, a, L, N, True)
        left *= 1 - q
    return out


def part1():
    print("== 1 alike skills, K = 34: duds until it gives up (one share | two shares), a N / (e L); loss in the true world with s good of 34; bounds")
    for a in (0.2, 0.5):
        for N in (500, 1000):
            for L in (5, 20, 50):
                k1, k2 = tries(a, L, N), tries(a, L, N, two)
                n = min(k1, 34)
                row = [by_count(n, 34, s, a, L, N) for s in (0, 1, 3, 10, 34)]
                best = [min(by_count(m, 34, s, a, L, N) for m in range(35)) for s in (0, 1, 3, 10, 34)]
                print(f"  a {a} N {N:5} L {L:3}: {k1:4} | {k2:4}  rough {a*N/(E*L):6.1f}   loss s=0,1,3,10,34: {np.round(row,0)}  told s: {np.round(best,0)}  most there is {a*N:.0f}  34 L {34*L}  (34 + 35 e) L {(34+35*E)*L:.0f}")


def part2():
    print("== 2 alike skills, mean under the belief (each count of good ones equally likely): least price / best agent")
    for a, N in itertools.product((0.2, 0.5, 0.8), (500, 1000)):
        for L in (5, 20, 50):
            out = []
            for K in (1, 2, 3, 5, 10, 34):
                f = lambda n: np.mean([by_count(n, K, s, a, L, N) for s in range(K + 1)])
                out.append((f(min(tries(a, L, N), K)), min(f(n) for n in range(K + 1))))
            print(f"  a {a} N {N:5} L {L:3}: " + "  ".join(f"K{K} {x:.1f}/{y:.1f}={x/y:.2f}" for K, (x, y) in zip((1, 2, 3, 5, 10, 34), out)))


def unlike(m, d, LA, LB, aA, a, N):
    """m cheap skills that lose aA when good, d dear ones that lose 0. Mean loss over the floor under the belief: least price, best agent."""
    K = m + d
    # floor: P(no dear one good) = 1 / (d + 1), P(none at all) = 1 / (K + 1)
    low = min(aA, a)
    floor = N * (a / (K + 1) + low * (1 / (d + 1) - 1 / (K + 1)))

    @lru_cache(None)
    def go(n, s, k, best):
        t = n * LA + k * LB
        have = low if s else a
        stop = (N - t) * have
        p = (s + 1) / (n + k + 2)
        acts = {}
        if n < m and t + LA <= N:
            acts["A"] = lambda: p * (LA - 1 + aA + go(n + 1, s + 1, k, best)) + (1 - p) * (LA + go(n + 1, s, k, best))
        if k < d and t + LB <= N:
            acts["B"] = lambda: p * (LB - 1) + (1 - p) * (LB + go(n, s, k + 1, best))
        if best:
            return min([stop] + [f() for f in acts.values()])
        rate = {"A": price(p, LA, N, aA), "B": price(p, LB, N)}
        c = min(acts, key=rate.get, default=None)
        return acts[c]() if c and rate[c] < have else stop

    return go(0, 0, 0, False) - floor, go(0, 0, 0, True) - floor


def part3():
    print("== 3 unlike skills: worst ratio least price / best agent under the belief, search over worlds (random, seed 1)")
    rng = np.random.default_rng(1)
    for K, count in ((2, 4000), (4, 4000), (8, 2000), (16, 600), (34, 250)):
        top = (0,)
        for _ in range(count):
            N = int(rng.choice([200, 500, 1000]))
            m = int(rng.integers(1, K))
            LA, LB = int(rng.integers(1, 6)), int(np.exp(rng.uniform(0, math.log(N / 2))))
            a = float(rng.uniform(0.02, 0.98))
            aA = float(a * rng.uniform(0.5, 1.3))
            x, y = unlike(m, K - m, LA, LB, min(aA, 1), a, N)
            if y > 1e-9 and x / y > top[0]:
                top = (x / y, x, y, dict(m=m, d=K - m, LA=LA, LB=LB, aA=round(aA, 3), a=round(a, 3), N=N))
        print(f"  K {K:3}: {top[0]:.2f}  ({top[1]:.1f} / {top[2]:.1f})  {top[3]}", flush=True)
    print("  one dear skill, K - 1 cheap ones that save nothing: ", [(K, round(max((lambda v: v[0] / v[1])(unlike(K - 1, 1, 1, LB, 1.0, a, 1000)) for LB in range(20, 500, 40) for a in np.arange(0.02, 0.9, 0.04)), 2)) for K in (2, 4, 8, 16, 34)])


def part4():
    print("== 4 progress that shows, two kinds of skill, uniform share, all worlds: worst loss over the floor / (K L), N = 60")
    rng = np.random.default_rng(1)
    N, T, C = 60, 2, 4
    beta = N / (N + 1)
    for K, count in ((1, 150), (2, 150), (3, 100), (4, 25)):
        worst, mean = (0,), 0
        for _ in range(count):
            grid = np.array([0, 0.1, 0.5, 0.9, 1.0])
            course = rng.choice(grid, size=(C, T + 1))
            course[:, T] = course[:, :T].min(1)  # nothing better comes after T; shown = lost
            law = rng.dirichlet(np.full(C, 0.4), size=2)
            a = float(rng.choice([0.05, 0.2, 0.4]))
            worlds = np.array(list(itertools.product(range(C), repeat=K)))
            u, w = np.polynomial.legendre.leggauss(12)
            u, w = (u + 1) / 2, w / 2
            mix = u[:, None] * law[0] + (1 - u)[:, None] * law[1]
            prior = sum(wi * np.prod(mi[worlds], axis=1) for wi, mi in zip(w, mix))

            def value(q, alive, k, x):
                """Best saving at charge x, k practices done, courses `alive` with weights q."""
                here = min(0.0, ((course[alive[0], :k].min() if k else 1.0) - x) * (N + 1))
                if k == T:
                    return here
                out, tot = 0.0, q[alive].sum()
                for v in set(course[alive, k]):
                    sub = [c for c in alive if course[c, k] == v]
                    out += q[sub].sum() / tot * (v - x + beta * value(q, sub, k + 1, x))
                return min(here, out)

            def cost(q, alive, k):
                best = course[alive[0], :k].min() if k else 1.0
                lo, hi = 0.0, best
                if k == T or value(q, alive, k, hi) > -1e-12:
                    return best
                for _ in range(25):
                    mid = (lo + hi) / 2
                    lo, hi = (mid, hi) if value(q, alive, k, mid) > -1e-12 else (lo, mid)
                return lo

            memo = {}

            def prices(seen):
                if seen not in memo:
                    ok = np.ones(len(worlds), bool)
                    for i, h in enumerate(seen):
                        for k, v in enumerate(h):
                            ok &= course[worlds[:, i], k] == v
                    out = []
                    for i, h in enumerate(seen):
                        q = np.bincount(worlds[ok, i], weights=prior[ok], minlength=C)
                        alive = [c for c in range(C) if q[c] > 1e-14]
                        out.append((cost(q, alive, len(h)), min(h) if h else 1.0))
                    memo[seen] = out
                return memo[seen]

            Lmax = max(course[:, :T].sum(1).max(), 1e-9)
            avg = 0
            for wd, pr in zip(worlds, prior):
                if pr < 1e-12:
                    continue
                seen, total, t = tuple(() for _ in range(K)), 0.0, 0
                floor = min(a, course[wd].min())
                while t < N:
                    ps = prices(seen)
                    i = min(range(K), key=lambda j: ps[j][0])
                    if ps[i][0] >= a - 1e-9 or ps[i][0] >= ps[i][1] - 1e-9:
                        total += (N - t) * min(a, ps[i][1])
                        break
                    v = course[wd[i], len(seen[i])]
                    total += v
                    t += 1
                    seen = seen[:i] + (seen[i] + (v,),) + seen[i + 1:]
                reg = (total - N * floor) / (K * Lmax)
                avg += pr * reg
                if reg > worst[0]:
                    worst = (reg, pr)
            mean = max(mean, avg)
        print(f"  K {K}: worst world {worst[0]:.2f} (its chance {worst[1]:.4f}), worst mean under the belief {mean:.2f}; proved at most {1+E:.1f} in the mean", flush=True)


if __name__ == "__main__":
    part1()
    part2()
    part3()
    part4()
