"""Least price when practice lifts other skills too. Hand-made worlds with known courses; optimum by dynamic programming.
FORECASTS (written before the first run)
 1 lift by the clock, loss g(t) l_i(n_i), dear skill (1, 0, 0, ..) and steady a: least price loses 1/(a + 1/G) times the optimum, about G when a << 1/G; unchanged by an ADDED lift.
 2 the same rule started afresh each time g has halved, horizon = the phase: at most 4 (1 + e) = 14.9, in these worlds below 3; horizons 1, 2, 4, ..: at most (1 + e)(log2 N + 1), in these worlds below 5.
 3 a lift g = gamma^t is only a stronger discount: least price with the right horizon stays near 1.
 4 shares: dear skill needs k = 10 practices at 1 each, cheap one loses a and counts s for it: least price loses about s / a times the optimum when k/N < a < s, for every s > 0; spending evenly on both stays below 3."""
import numpy as np
from functools import lru_cache
import sys; sys.setrecursionlimit(100000)
def price(course, n, N):
    """least discounted loss per discounted episode over stretches from practice n on (best kept: may live by the best seen)"""
    b = N / (N + 1); best = min(course[:n], default=1.); p = best; num = den = 0.; w = 1.
    for k in range(n, len(course)):
        num += w * course[k]; den += w; w *= b; best = min(best, course[k])
        p = min(p, num / den, (num + w * best / (1 - b)) / (den + w / (1 - b)))
    return p
def life(courses, N, g, starts):
    """least price, started afresh at `starts`; returns lifted loss"""
    L = 0.; ends = starts[1:] + [N]
    for s, e in zip(starts, ends):
        n = [0] * len(courses); T = e - s
        for t in range(s, e):
            P = [(price(c, n[i], T), i) for i, c in enumerate(courses)]; p, i = min(P)
            live = min([min(c[:n[j]], default=1.) for j, c in enumerate(courses)])
            if live <= p + 1e-12: L += g(t) * live
            else: L += g(t) * courses[i][min(n[i], len(courses[i]) - 1)]; n[i] += 1
    return L
def opt(courses, N, g):
    m = [len(c) - 1 for c in courses]
    V = {}
    for t in range(N - 1, -1, -1):
        U = {}
        for n in np.ndindex(*[x + 1 for x in m]):
            if sum(n) > t: continue
            live = min([min(c[:n[j]], default=1.) for j, c in enumerate(courses)]); v = g(t) * live + V.get(n, 0.)
            for j, c in enumerate(courses):
                q = n[:j] + (min(n[j] + 1, m[j]),) + n[j + 1:]; v = min(v, g(t) * c[n[j]] + V.get(q, 0.))
            U[n] = v
        V = U
    return V[(0,) * len(courses)]
def halving(g, N):
    s = [0]
    for t in range(1, N):
        if g(t) <= g(s[-1]) / 2: s.append(t)
    return s
def doubling(N):
    s = [0]
    while 2 * s[-1] + 1 < N: s.append(2 * s[-1] + 1)
    return s
print("1, 2: loss / optimum: least price | afresh when g has halved | horizons 1, 2, 4, ..")
N = 400
for name, courses in (("dear 1 then 0, steady .02", [[1., 0, 0], [.02, .02]]), ("dear 1 x 5 then 0, steady .05", [[1.] * 5 + [0, 0], [.05, .05]]), ("three: 1 x 5 then 0, .3 x 5 then .1, steady .2", [[1.] * 5 + [0, 0], [.3] * 5 + [.1, .1], [.2, .2]])):
    print(" ", name)
    for lab, g in (("none", lambda t: 1.), ("1 then 1/10", lambda t: 1. if t < 1 else .1), ("1 then 1/100", lambda t: 1. if t < 1 else .01), ("1 for 20, then 1/100", lambda t: 1. if t < 20 else .01), ("1/(1+t)", lambda t: 1 / (1 + t)), (".95^t", lambda t: .95 ** t), ("1/sqrt(1+t)", lambda t: (1 + t) ** -.5)):
        o = opt(courses, N, g); print(f"    {lab:22s} {life(courses, N, g, [0]) / o:7.2f} | {life(courses, N, g, halving(g, N)) / o:6.2f} | {life(courses, N, g, doubling(N)) / o:6.2f}   phases {len(halving(g, N))}, {len(doubling(N))}", flush=True)
print("4: shares. dear: 10 practices at 1, then 0; cheap a, one practice counts s; N = 10000: least price / optimum, even spending / optimum")
k, N = 10, 10000
for s in (1, .5, .1, .02):
    for a in (.5, .1, .01, .002):
        def o():
            best = min(a * N, 1e9)
            for own in range(k + 1): best = min(best, own + a * np.ceil((k - own) / s - 1e-9))
            return best
        # least price of the dear one without help 10/N; of the cheap one a
        L = k if k / N < a else a * N
        spent = [0., 0.]; c = 0.
        while c < k - 1e-9 and sum(spent) < a * N * 2:
            if spent[1] + a <= spent[0] + 1: spent[1] += a; c += s
            else: spent[0] += 1; c += 1
        print(f"  s {s} a {a}: {L / o():6.1f}  {sum(spent) / o():5.2f}   s/a = {s / a:.1f}")
