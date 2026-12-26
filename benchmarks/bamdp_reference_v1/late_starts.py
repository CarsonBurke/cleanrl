"""Least price when the belief about good courses mixes start times. Same worlds as evidence.py: K = 34 skills, one good, L = 20, a = .5, share uniform beforehand.

Truth: a good skill shows N(0, 1), as a dud does, in its first M practices and N(mu, 1) after them, mu^2 / 2 = I nats per practice from then on. It comes good at practice L whatever M is.
Belief: M = m with weight w_m, m = 0 to L - 1, tail(n) = w_n + w_(n+1) + ... State of one skill: practices done n, S = its odds of "good and started", and o tail(n) = its odds of "good and silent so far", with o its odds before its own practices. Price by dynamic programming on (n, ln S, ln o).
Beliefs: steady (M = 0 for certain), known (the true M for certain), two (half on 0, half on L / 2), free (tail(m) = 1 / (m + 1)), even (w_m = 1 / L).

Forecasts, written first. Never trying loses 250 at N = 500 and 1,000 at N = 2,000.
 1 M = 0, N = 500, I = 1: steady 71, free, two and even 80 to 110. Cheap, since the rule goes over all skills once before it goes deeper into any that is silent.
 2 M = 10, N = 500, I = 1: steady about 280, missed in 9 of 10 lives; free about 270, missed in half; known about 240.
 3 M = 10, N = 2,000, I = 1: steady 850 and missed in 8 of 10; free, two and even below 350 and missed in less than 1 of 10.
 4 M drawn at 0 or 10, N = 500: the gain of the mixture over steady is below 20 in the mean; N = 2,000: more than 200.
 5 no belief is best at every M: free loses less than even at M = 0 and more at M = 10, by less than 1.3 times either way.
 6 practices per dud in a world without a good skill grow with N like the n at which tail(n) falls below a constant over N: at N = 500 less than L / 2 for free, at N = 2,000 more than 3 L / 4.

Written after the first run (jobs 47379, 47380), before the second. free gave duds 3.5 and 7.5 practices at I = 3 and N = 500, 2,000: sqrt(15) = 3.9 and sqrt(60) = 7.8. So it is not the tail that counts but its slope: waiting for one more
start pays while o w_n a N > d - a. Then the least weight that keeps the rule patient is flat: w_m = c = (d - a) K / (a N) for each start m that is to be waited for, and the rest on m = 0. c is 1/15 at N = 500 and 1/60 at N = 2,000.
flat1, flat2: weight 1 c or 2 c on each start m >= 1, up to 19 at N = 2,000 and up to 5 at N = 500, the rest on 0.
 7 N = 2,000, flat2: within 15 of known at M = 0 for I = 1 and 3; at M = 10 and 15 about 350, missed in less than 1 life of 20, as even does, which pays 300 more at M = 0. flat1 misses in a quarter to three quarters.
 8 N = 500, flat2: finds M = 5 in most lives, loses 150 to 200 there at I = 1 (steady about 280), and is within 15 of known at M = 0.
"""
import math
import sys

import numpy as np

from evidence import A, K, XS, hw, hx, logodds

L, RUNS = 20, 600
Y = np.linspace(-20, 14, 341)
OS = np.linspace(-9, 9, 19)


def belief(name, M):
    w = np.zeros(L)
    if name == "steady":
        w[0] = 1
    elif name == "known":
        w[M] = 1
    elif name == "two":
        w[0] = w[L // 2] = 0.5
    elif name[:4] == "flat":
        N = int(sys.argv[1])
        w[1 : (L if N == 2000 else 6)] = float(name[4:]) * (1 - A) * (K - 1) / (A * N)
        w[0] = 1 - w.sum()
    elif name == "even":
        w[:] = 1 / L
    else:
        t = 1 / (np.arange(L) + 1.0)
        w[:] = np.append(t[:-1] - t[1:], t[-1])
    return w


def prices(N, I, w):
    """Price at (practices done, ln S, ln o), capped at the last x."""
    b, mu = N / (N + 1), math.sqrt(2 * I)
    tail = np.append(np.cumsum(w[::-1])[::-1], 0.0)
    out = np.full((L, len(Y), len(OS)), XS[-1])
    done = np.zeros_like(out, bool)
    S = np.exp(Y)[:, None]
    o = np.exp(OS)[None]
    for k, x in enumerate(XS):
        q = (S + o * tail[L - 1]) / (1 + S + o * tail[L - 1])
        V = np.minimum(0, q * (-x - N * x) + (1 - q) * (1 - x))
        for n in range(L - 1, -1, -1):
            if n < L - 1:
                on = S + o * w[n]  # started by now
                pr = on / (1 + S + o * tail[n])
                nxt = np.empty_like(V)
                for c in range(len(OS)):
                    ly = np.log(on[:, c])[:, None]
                    nxt[:, c] = pr[:, c] * (np.interp(ly + mu * hx + I, Y, V[:, c]) @ hw) + (1 - pr[:, c]) * (np.interp(ly + mu * hx - I, Y, V[:, c]) @ hw)
                V = np.minimum(0, 1 - x + b * nxt)
            hit = (V < -1e-9) & ~done[n]
            out[n][hit] = x
            done[n] |= hit
    return out


def look(tab, n, y, lo):
    """Between the grid points, in ln S and ln o."""
    a = np.clip((y - Y[0]) / (Y[1] - Y[0]), 0, len(Y) - 1.001)
    c = np.clip((lo - OS[0]) / (OS[1] - OS[0]), 0, len(OS) - 1.001)
    i, j = a.astype(int), c.astype(int)
    f, g = a - i, c - j
    return (tab[n, i, j] * (1 - f) + tab[n, i + 1, j] * f) * (1 - g) + (tab[n, i, j + 1] * (1 - f) + tab[n, i + 1, j + 1] * f) * g


def live(N, I, w, tab, M, rng, good=1):
    mu = math.sqrt(2 * I)
    tail = np.append(np.cumsum(w[::-1])[::-1], 0.0)
    ww = np.append(w, 0.0)
    kind = np.zeros((RUNS, K), bool)
    if good:
        kind[np.arange(RUNS), rng.integers(K, size=RUNS)] = True
    n, U = np.zeros((RUNS, K), int), np.zeros((RUNS, K))
    dead = np.zeros((RUNS, K), bool)
    loss, found, stopped, rows = np.zeros(RUNS), np.zeros(RUNS, bool), np.zeros(RUNS, bool), np.arange(RUNS)

    def odds(r):
        llr = np.where(dead[r], -30, np.log(np.maximum(U[r] + tail[n[r]], 1e-13)))
        return logodds(llr) - llr

    lo = odds(rows)
    for t in range(N):
        act = ~found & ~stopped
        if not act.any():
            break
        p = look(tab, np.minimum(n, L - 1), np.log(np.maximum(U, 1e-13)) + lo, lo)
        p[dead] = 1.0
        j = p.argmin(1)
        go = act & (p[rows, j] < A)
        new = act & ~go
        stopped |= new
        loss[new] += (N - t) * A
        r, c = rows[go], j[go]
        if not len(r):
            continue
        k, m = kind[r, c], n[r, c]
        s = rng.standard_normal(len(r)) + mu * (k & (m >= M))
        U[r, c] = np.minimum((U[r, c] + ww[m]) * np.exp(mu * s - I), 1e12)
        n[r, c] += 1
        end = n[r, c] >= L
        loss[r] += 1.0 - (k & end)
        found[r[k & end]] = True
        dead[r[~k & end], c[~k & end]] = True
        lo[r] = odds(r)
    duds = np.where(kind, 0, n).sum(1) / (K - good)
    return loss.mean() - (0 if good else A * N), loss.std() / RUNS**0.5, (~found).mean(), duds.mean()


if __name__ == "__main__":
    N = int(sys.argv[1])
    rng = np.random.default_rng(1)
    for I in (0.3, 1.0, 3.0):
        fixed = {b: prices(N, I, belief(b, 0)) for b in (("steady", "flat1", "flat2") if len(sys.argv) > 2 else ("steady", "two", "free", "even"))}
        late = prices(N, I, belief("known", L // 2))
        for M in ((0, 5, 10, 15) if len(sys.argv) > 2 else (0, 10, 15)):
            row = []
            for b in ("known", *fixed):
                if b == "known":
                    if M in (5, 15):
                        continue
                    tab = late if M else fixed["steady"]
                else:
                    tab = fixed[b]
                m, e, miss, d = live(N, I, belief(b, M), tab, M, rng)
                row.append(f"{b} {m:4.0f}+-{e:2.0f} miss {miss:.2f}")
            print(f"N {N} I {I} start {M:2}: " + " | ".join(row), flush=True)
        print(f"N {N} I {I} no good skill, practices per dud: " + " | ".join(f"{b} {live(N, I, belief(b, 0), tab, 0, rng, 0)[3]:.1f}" for b, tab in fixed.items()), flush=True)
