"""Exact numbers for false_start against one_plan in small worlds. No sampling.
T: true loss of the best rule by the belief. one: the least that one_plan can give, for any list that holds the rule (its believed loss / w).
fs: false_start, best over the plans and tests tried here. All with exact forecasts, eps = 0. Losses count from the best of the world."""
from fractions import Fraction as F
from functools import lru_cache

# 1. K doors. World k: door k is right. Wrong door: loss 1 and no sign. Right door: loss 1 for the first L times, with a sign, then 0. Uniform belief.
# The best rule tries the doors in turn. The true one is the last.
def doors(K, L, N):
    w = F(1, K)
    lose = [min(k, N) + min(L, max(0, N - k)) for k in range(K)]  # k wrong doors first
    T, one = lose[-1], sum(lose) * w / w
    fs = min(L, N) + (K - 1)  # sigma: the true door; the test: no sign after the first try; e = 0, p = 0
    return T, one, fs
print("doors: K, L: T, one, fs, one/fs   (N = 1000)")
for K in (2, 3, 5, 10, 30):
    for L in (0, 5, 20):
        T, o, f = doors(K, L, 1000); print(K, L, ":", T, float(o), f, round(float(o / f), 2))

# 2. The same, but the first practice of a life or of a new start costs L in every world, before anything shows.
print("a cost L at the first practice, whatever is done: one, fs (K = 10)")
for L in (0, 5, 20):
    K = 10; print(L, sum(L + k for k in range(K)), L + (K - 1) * (L + 1))

# 3. Two worlds, a noisy sign. Gamble: loss 0 if right, b if wrong; the sign is good with chance g if right, 1 - g if wrong. Hold: loss a if right, 0 if wrong; shows nothing.
def noisy(w, a, b, g, N):
    @lru_cache(None)
    def best(n, u, d):  # weights of the two worlds after u good and d bad signs; returns believed loss and its two parts
        if n == 0: return (0., 0., 0.)
        x, y = w * g**u * (1 - g)**d, (1 - w) * (1 - g)**u * g**d
        h = n * a * x  # hold to the end: nothing is learnt, so holding now is holding for ever
        p, q = best(n - 1, u + 1, d), best(n - 1, u, d + 1)
        t = b * y + p[0] + q[0]
        return (h, h, 0.) if h <= t else (t, p[1] + q[1], b * y + p[2] + q[2])
    tot, tr, ot = best(N, 0, 0); T = tr / w; one = tot / w
    r = (float('inf'), None)
    for k in range(1, 40):  # gamble until bad - good = k
        for hold in (0, 1):
            # dist over d-u, not stopped
            pt, po = {0: 1.}, {0: 1.}; p = 0.; st = 0.
            for n in range(N):
                st += b * sum(po.values())
                nt, no = {}, {}
                for s, m in pt.items():
                    nt[s - 1] = nt.get(s - 1, 0) + m * g; nt[s + 1] = nt.get(s + 1, 0) + m * (1 - g)
                for s, m in po.items():
                    no[s - 1] = no.get(s - 1, 0) + m * (1 - g); no[s + 1] = no.get(s + 1, 0) + m * g
                p += nt.pop(k, 0); no.pop(k, 0); pt, po = nt, no
            if p < 1: r = min(r, ((1 - w) * st / w / (1 - p), k))
    return T, one, r[0], r[1]
print("two worlds, noisy sign: w a b g N: T, one, fs, test")
for g in (.7, .9):
    for w in (.5, .2, .05, .01):
        for a, b in ((1, 1), (1, .2)):
            T, o, f, k = noisy(w, a, b, g, 200); print(g, w, a, b, ": %.2f %.2f %.2f k=%d one/fs %.2f" % (T, o, f, k, o / f))

# 4. Gamble.sharp and Gamble.spoilt. In Lean the outcome is Unit: nothing is ever seen. Here also with the world seen after the gamble, and with a button (e = 0).
def game(w, a, b, c, N, seen, button):
    @lru_cache(None)
    def best(n, tried, known):  # tried since the last button; known: None, or the world
        if n == 0: return F(0)
        W = [(w, 1), (1 - w, 0)] if known is None else [(F(1), known)]
        out = []
        for back in ((False, True) if button else (False,)):
            t0 = tried and not back
            for i in (False, True):
                loss = sum(m * ((0 if t0 else b if i else a) if th else (b if i else 0) + (c if i or t0 else 0)) for m, th in W)
                t1 = t0 or i
                if known is None and seen and i: loss += sum(m * best(n - 1, t1, th) for m, th in W)
                else: loss += best(n - 1, t1, known)
                out.append(loss)
        return min(out)
    return best(N, False, None)
print("sharp (b = N w a, c = 0) and spoilt (b = 0, w a = (1 - w) c): least believed loss of any plan / loss of holding")
for w in (F(1, 2), F(1, 10)):
    for N in (3, 10):
        a = F(1); r = []
        for seen in (False, True):
            for button in (False, True):
                r.append((seen, button, float(game(w, a, N * w * a, F(0), N, seen, button) / (N * w * a)), float(game(w, a, F(0), w * a / (1 - w), N, seen, button) / (N * w * a))))
        print("w", w, "N", N, r)
