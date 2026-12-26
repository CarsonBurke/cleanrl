"""Least price when every practice of a skill gives evidence on whether it will come good.

K = 34 skills and a steady one that loses a = .5. A good skill loses 1 in L - 1 practices and nothing from the L-th on; a dud loses 1 for ever. Each practice shows a draw from N(0, 1) for a dud, N(mu, 1) for a good
skill, mu^2 / 2 = I nats per practice. The share of good skills is uniform beforehand and learned with everything else. Prices by dynamic programming on a grid (practices done, log odds), lives simulated (seed 1).
Forecasts, written first:
 1 one good skill of 34, mean loss: searching beats never trying from I = .3 on for L = 20 at N = 500, from .1 at N = 1,000; for L = 50 from I = 1 at N = 500 and .3 at 1,000.
 2 practices per dud: about ln(a N / (1 - a)) / I at I = .3 or less if that is below L, and one to three at I = 3. Release at the chance (1 - a) / (a N), not at e L / (a N): the ratio of the two is about 100.
 3 the good skill is left for good in less than 1 life in 5 for I >= 1.
 1b (written after the first run, before the second) at N = 500 the two are level at I of about .05 for L = 20 and .12 for L = 50.
 4 a sequential test for each skill in turn, with the best of a few fixed levels, comes within 1.3 of least price.
"""
import math
import sys

import numpy as np

A, K = 0.5, 34
GRID = np.linspace(-14, 14, 561)
XS = np.concatenate([np.linspace(0.0, 0.1, 21)[1:], np.linspace(0.1, 0.62, 53)[1:]])
hx, hw = np.polynomial.hermite_e.hermegauss(21)
hw = hw / hw.sum()


def prices(L, N, I):
    """Price at (practices done, log odds), capped at the last x of the grid."""
    b, mu = N / (N + 1), math.sqrt(2 * I)
    q = 1 / (1 + np.exp(-GRID))
    up, down = GRID[:, None] + mu * hx + I, GRID[:, None] + mu * hx - I
    out = np.full((L, len(GRID)), XS[-1])
    done = np.zeros_like(out, bool)
    for x in XS:
        V = np.minimum(0, q * (-x - N * x) + (1 - q) * (1 - x))
        tab = [V]
        for _ in range(L - 1):
            nxt = q * (np.interp(up, GRID, V) @ hw) + (1 - q) * (np.interp(down, GRID, V) @ hw)
            V = np.minimum(0, 1 - x + b * nxt)
            tab.append(V)
        tab = np.array(tab[::-1])
        hit = (tab < -1e-9) & ~done
        out[hit] = x
        done |= hit
    return out


U, W = np.polynomial.legendre.leggauss(40)
U, W = (U + 1) / 2, W / 2


def logodds(llr):
    """Log odds of each skill given all (runs, K)."""
    lam = np.exp(np.clip(llr, -30, 30))
    each = U[None, None] * lam[:, :, None] + (1 - U[None, None])
    lw = np.log(each).sum(1) + np.log(W)
    w = np.exp(lw - lw.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    q = ((U * lam[:, :, None]) / each * w[:, None]).sum(2)
    q = np.clip(q, 1e-12, 1 - 1e-12)
    return np.log(q / (1 - q))


def life(L, N, I, good, runs, rng, table):
    """Loss over the floor, practices per dud, was the good one left for good, chance believed at release."""
    mu = math.sqrt(2 * I)
    kind = np.zeros((runs, K), bool)
    for r in range(runs):
        kind[r, rng.choice(K, good, replace=False)] = True
    n, llr = np.zeros((runs, K), int), np.zeros((runs, K))
    loss, found = np.zeros(runs), np.zeros(runs, bool)
    rows = np.arange(runs)
    lo = logodds(llr)
    stopped = np.zeros(runs, bool)
    left = []
    for t in range(N):
        act = ~found & ~stopped
        if not act.any():
            break
        g = np.clip((lo - GRID[0]) / (GRID[1] - GRID[0]), 0, len(GRID) - 1.001)
        i = g.astype(int)
        f = g - i
        m = np.minimum(n, L - 1)
        p = table[m, i] * (1 - f) + table[m, i + 1] * f
        p[n >= L] = 1.0  # shown to be a dud
        j = p.argmin(1)
        go = act & (p[rows, j] < A)
        new = act & ~go
        if new.any():
            left += list(1 / (1 + np.exp(-lo[new].max(1))))
        stopped |= new  # nothing changes while the steady skill is lived by
        loss[new] += (N - t) * A
        r = rows[go]
        c = j[go]
        k = kind[r, c]
        n[r, c] += 1
        llr[r, c] += mu * (rng.standard_normal(len(r)) + mu * k) - I
        arrive = k & (n[r, c] >= L)
        loss[r] += 1.0 - arrive
        found[r[arrive]] = True
        dead = ~k & (n[r, c] >= L)
        llr[r[dead], c[dead]] = -30
        lo[r] = logodds(llr[r])
    floor = 0 if good else A * N
    duds = np.where(kind, 0, n).sum(1) / (K - good)
    return loss - floor, duds, ~found, np.array(left) if left else np.array([np.nan])


def tests(L, N, I, good, runs, rng, level):
    """Plain rule: skill after skill, dropped for good once its evidence is `level` nats against it, then the steady one."""
    mu, out = math.sqrt(2 * I), []
    for _ in range(runs):
        kind = np.zeros(K, bool)
        kind[rng.choice(K, good, replace=False)] = True
        t, total, ok = 0, 0.0, False
        for k in kind:
            s = 0.0
            for c in range(L):
                if t == N:
                    break
                t += 1
                if k and c == L - 1:
                    ok = True
                    break
                total += 1
                s += mu * (rng.standard_normal() + mu * k) - I
                if s < -level:
                    break
            if ok or t == N:
                break
        out.append(total + (0 if ok else (N - t) * A) - (0 if good else A * N))
    return np.mean(out)


def dud_cost(logA, I, L):
    """(ln A + m) / I_m with the best cap m, for this evidence; never more than L."""
    z = np.linspace(-8, 8, 4001)
    d = np.exp(-z * z / 2)
    d /= d.sum()
    step = I + math.sqrt(2 * I) * z
    best = L
    for m in np.linspace(0.05, 12, 240):
        im = (np.minimum(m, step) * d).sum()
        if im > 0:
            best = min(best, max(logA + m, 0) / im)
    return best


def bound(L, N, I, good, lo, hi):
    """What `told_apart` says for a world with `good` good skills (a = A, d = 1), with the best level C."""
    duds = min(L, dud_cost(math.log(max(1, A * (N + 1) * hi / (1 - A))), I, L))
    give = min(math.exp(L / N) * (L + min(L, dud_cost(math.log(c), I, L)) / lo) + A * N / c for c in np.exp(np.linspace(0, 9, 60)))
    return (K - good) * duds + good * (L + give), duds


def least(L, N, I):
    """What `no_better` says any agent loses in one of the worlds with at most one good skill."""
    lo, hi = 1e-6, A * N
    for _ in range(60):
        R = (lo + hi) / 2
        need = (1 - A) * K * min((L - 1) / 2, (math.log(A * N / (2 * R)) / 2 - math.exp(-1)) / I)
        lo, hi = (R, hi) if need > R else (lo, R)
    return lo


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    runs = 600
    for L in (20, 50):  # second run: from which I on does searching beat never trying?
        cross = {I: life(L, 500, I, 1, runs, rng, prices(L, 500, I))[0] for I in (0.02, 0.05, 0.1, 0.15, 0.2)}
        print(f"N 500 L {L}, 1 good, never trying 250: " + ", ".join(f"I {I}: {x.mean():.0f} +- {x.std()/runs**.5:.0f}" for I, x in cross.items()), flush=True)
    for N in (500, 1000):
        for L in (20, 50):
            print(f"== N {N} L {L}: never trying {A*N:.0f}; e L / (a N) = {math.e*L/(A*N):.3f}, (1 - a) / (a N + 1) = {(1-A)/(A*N+1):.4f}, ln of a N / (1 - a) {math.log(A*N/(1-A)):.1f}", flush=True)
            for I in (0.0001, 0.1, 0.3, 1.0, 3.0):
                tab = prices(L, N, I)
                row = []
                for good in (1, 3, 0):
                    x, d, miss, left = life(L, N, I, good, runs, rng, tab)
                    row.append(f"good {good}: loss {x.mean():5.0f} +- {x.std()/runs**.5:3.0f}, per dud {d.mean():4.1f}, missed {miss.mean():.2f}, best chance at the end {np.nanmedian(left):.3f}")
                plain = {lv: tests(L, N, I, 1, runs, rng, lv) for lv in (0.5, 1, 2, 3, 4)}
                b, dd = bound(L, N, I, 1, 1 / (K + 1), K + 1)
                b2, d2 = bound(L, N, I, 1, 1 / (K - 1), 1 / (K - 1))
                lv = min(plain, key=plain.get)
                print(f"  I {I:6}: " + " | ".join(row) + f"\n      plain tests, 1 good, level {lv}: {plain[lv]:.0f} (level 2: {plain[2]:.0f}); proved: at most {b:.0f} ({dd:.1f} per dud), with the chance 1 / K known {b2:.0f} ({d2:.1f} per dud); any agent at least {least(L, N, I):.0f}", flush=True)
