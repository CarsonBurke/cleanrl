"""Least price when the belief about how a good skill grows is wrong. Uses the price table of evidence.py.

K = 34 skills, one good, N = 500, L = 20, a steady skill loses a = .5. Truth: a practice of a dud shows N(0, 1), of a good skill N(mu, 1), I = mu^2 / 2 nats per practice. The belief takes the growth of a good skill to be c mu.
Mean evidence for "dud" per practice: c^2 I on a true dud, c (c - 2) I on a true good skill. So to believe in too much growth (c > 2) makes good skills look like duds.
Late starters: a good skill shows N(0, 1) in its first m practices, and the belief (c = 1) does not know it.
Forecasts, written first (never trying loses 250, right laws lose 144 and 71 at I = .3 and 1):
 1 c = 2: about 200 at I = .3 and at 1, the good skill is missed in more than half of the lives. c = 4: about 250, missed in more than 9 of 10.
 2 c = 1/2: 220 and 150; c = 1/4: 290 and 230. Missed in no more than a third of the lives; the loss is that of duds.
 3 late by m = 5, 10, 15: missed in .35, .6, .8 at I = .3 and .75, .95, 1 at I = 1.
 4 a sequential test for each skill in turn whose good law is a mixture over m = 0 to 19 finds late starters in most lives at I = 1, for about twice the loss of the test that knows m = 0 when m is 0.
 5 a dud that shows what a good skill shows (true drift mu): it is built in full. Known by the sign of the evidence; checked with all 34 duds like that.
"""
import math

import numpy as np

from evidence import A, GRID, K, logodds, prices

N, L, RUNS = 500, 20, 600


def life(c, I, rng, table, late=0, good=1, dud_mu=0.0):
    mu, mb = math.sqrt(2 * I), c * math.sqrt(2 * I)
    kind = np.zeros((RUNS, K), bool)
    for r in range(RUNS):
        kind[r, rng.choice(K, good, replace=False)] = True
    n, llr = np.zeros((RUNS, K), int), np.zeros((RUNS, K))
    loss, found, stopped, rows = np.zeros(RUNS), np.zeros(RUNS, bool), np.zeros(RUNS, bool), np.arange(RUNS)
    lo = logodds(llr)
    for t in range(N):
        act = ~found & ~stopped
        if not act.any():
            break
        g = np.clip((lo - GRID[0]) / (GRID[1] - GRID[0]), 0, len(GRID) - 1.001)
        i = g.astype(int)
        f = g - i
        m = np.minimum(n, L - 1)
        p = table[m, i] * (1 - f) + table[m, i + 1] * f
        p[n >= L] = 1.0
        j = p.argmin(1)
        go = act & (p[rows, j] < A)
        new = act & ~go
        stopped |= new
        loss[new] += (N - t) * A
        r, k = rows[go], j[go]
        s = kind[r, k]
        drift = np.where(s, mu * (n[r, k] >= late), dud_mu * mu)
        n[r, k] += 1
        llr[r, k] += mb * (rng.standard_normal(len(r)) + drift) - mb * mb / 2
        arrive = s & (n[r, k] >= L)
        loss[r] += 1.0 - arrive
        found[r[arrive]] = True
        dead = ~s & (n[r, k] >= L)
        llr[r[dead], k[dead]] = -30
        lo[r] = logodds(llr[r])
    duds = np.where(kind, 0, n).sum(1) / (K - good)
    return f"loss {(loss - (0 if good else A * N)).mean():4.0f} +- {loss.std()/RUNS**.5:2.0f}, per dud {duds.mean():4.1f}, " + (f"missed {(~found).mean():.2f}" if good else "")


def tests(I, late, rng, mix, level):
    """Plain rule, skill after skill. `mix`: the good law is an even mixture over starts 0 .. L - 1; else start 0."""
    mu = math.sqrt(2 * I)
    starts = np.arange(L) if mix else np.array([0])
    out, miss = [], 0
    for _ in range(RUNS):
        place, t, total, ok = rng.integers(K), 0, 0.0, False
        for k in range(K):
            w = np.zeros(len(starts))
            for q in range(L):
                if t == N:
                    break
                t += 1
                if k == place and q == L - 1:
                    ok = True
                    break
                total += 1
                y = rng.standard_normal() + mu * (k == place and q >= late)
                w += np.where(q >= starts, mu * y - I, 0)
                if np.log(np.exp(w).mean()) < -level:
                    break
            if ok or t == N:
                break
        miss += not ok
        out.append(total + (0 if ok else (N - t) * A))
    return np.mean(out), miss / RUNS


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    for I in (0.3, 1.0):
        right = prices(L, N, I)
        for c in (0.25, 0.5, 1, 2, 4):
            print(f"I {I} growth believed {c:4} times: evidence for dud per practice {c*c*I:+.3f} on duds, {c*(c-2)*I:+.3f} on the good one: " + life(c, I, rng, right if c == 1 else prices(L, N, c * c * I)), flush=True)
        for m in (5, 10, 15):
            print(f"I {I} starts after {m}: evidence against it by then {m*I:.1f}: " + life(1, I, rng, right, late=m), flush=True)
        print(f"I {I} 34 duds that show growth: " + life(1, I, rng, right, good=0, dud_mu=1.0), flush=True)
        for m in (0, 5, 10):
            row = []
            for mix in (False, True):
                best = min((tests(I, m, rng, mix, lv) + (lv,) for lv in (0.25, 0.5, 1, 2, 3)), key=lambda z: z[0])
                row.append(f"{'mixture' if mix else 'start 0'}: loss {best[0]:.0f}, missed {best[1]:.2f}, level {best[2]}")
            print(f"I {I} plain test, true start {m}: " + " | ".join(row), flush=True)
    for s, o in ((o, o) for o in (1 / 33, 1.0, 33.0)):
        d = max(0, math.log(o * (A * N * math.exp(-L / N) / L) - o)) if o * (A * N * math.exp(-L / N) / L) - o > 1 else 0
        print(f"odds {o:.2f}: held for sure up to {d:.1f} nats against it, lost for sure above {max(0, math.log(max(1, A*(N+1)*o/(1-A)))):.1f}")
