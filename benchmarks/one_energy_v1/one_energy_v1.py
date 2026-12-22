# /// script
# requires-python = ">=3.12"
# dependencies = ["numba", "numpy", "scipy"]
# ///
"""One energy, one set of connections, one blank life.

Energy  F(s, w) = -log p(outcomes, hidden causes s, weights w | acts).
  fast unknowns s : which hidden cause is active now   (belief b, changes every step)
  slow unknowns w : E[s,act,outcome], T[s,act,s'], pi  (changes over the life)
Learning is sampling both from exp(-F). Evidence counts are the precision of w, so they ARE the learning rate: no optimizer, no
learner above the learner. What is left at the top is a prior (sparse outcomes, causes tend to persist).
Forward through w : belief.   Backward through the same w : worth of each plan, a linear readout of belief (alpha vector).
Promise = max over plans. That max is convex in belief, which is exactly what gives information a price.
Exploration: each room is lived inside one draw of w, so untested causes are sometimes believed useful.

Told: the acts and outcomes, that felt pay is good, when a room starts and how long it lasts. Not told: rules, number of causes, what pays.
label: how causes of remembered rooms are inferred: draw (one draw of w) | expect (expected w) | told (true causes, a ceiling)
mode full | oneplan (promise is a single linear readout) | mean (no draw: posterior mean weights)
Related: BA-POMDP, infinite POMDP, posterior sampling RL, point-based value iteration.
"""
import sys
import time
from functools import lru_cache

import numba as nb
import numpy as np
from numba import njit, prange

MAXP = 90  # belief points / plans kept per number of steps left


@njit(cache=True)
def world_step(world, chain, K, a, g, h, lamp, perm):
    """0 sign (dark until `chain` lamps are lit in order) | 2 useless sign | 3 two half-signs. Returns outcome, pay, lamps lit."""
    if a < K:
        o = 1 if np.random.random() < (0.8 if a == g else 0.1) else 0
        return o, float(o), lamp
    if world == 3:
        return 2 + (h if a == K else (g - h) % K), 0.0, lamp
    if a == K:
        if lamp < chain:
            return 0, 0.0, lamp
        return 2 + (np.random.randint(K) if world == 2 else perm[g]), 0.0, lamp
    return 0, 0.0, lamp + 1 if lamp == a - K - 1 else lamp


@njit(cache=True)
def advance(b, E, T, a, o, out):
    """belief after act a shows o; returns chance of o"""
    S = len(b)
    out[:] = 0
    p = 0.0
    for s in range(S):
        c = b[s] * E[s, a, o]
        p += c
        for q in range(S):
            out[q] += c * T[s, a, q]
    if p > 0:
        out /= p
    return p


@njit(cache=True)
def points(E, T, pi, recA, recO, nrec):
    """beliefs worth planning for: certainty in each cause, those met in recent rooms, then a sweep outward from the start"""
    S, A, O = E.shape
    X = np.empty((MAXP, S))
    n = 0
    X[n] = pi
    n += 1
    for s in range(S):
        X[n] = 0
        X[n, s] = 1
        n += 1
    b2 = np.empty(S)
    for r in range(nrec):
        b = pi.copy()
        for t in range(recA.shape[1]):
            if advance(b, E, T, recA[r, t], recO[r, t], b2) <= 0:
                break
            b[:] = b2
            if n < MAXP and np.abs(X[:n] - b).sum(1).min() > 0.1:
                X[n] = b
                n += 1
    head = 0
    while head < n and n < MAXP:
        if head == 0 or head > S:  # certainties need no expansion
            for a in range(A):
                for o in range(O):
                    if n < MAXP and advance(X[head], E, T, a, o, b2) > 0.02:
                        far = True
                        for i in range(n):
                            if np.abs(X[i] - b2).sum() < 0.3:
                                far = False
                                break
                        if far:
                            X[n] = b2
                            n += 1
        head += 1
    return X[:n]


@njit(cache=True)
def backward(E, T, U, X, H, oneplan):
    """worth flows backward through the weights: plans[left][k] is linear in belief"""
    S, A, O = E.shape
    al = np.zeros((H + 1, MAXP, S))
    n = np.zeros(H + 1, np.int64)
    n[0] = 1
    r = np.zeros((A, S))
    ET = np.empty((A, O, S))
    for s in range(S):
        for a in range(A):
            for o in range(O):
                r[a, s] += E[s, a, o] * U[a, o]
                ET[a, o, s] = E[s, a, o]
    vec = np.empty(S)
    best = np.empty(S)
    w = np.empty(S)
    for left in range(1, H + 1):
        m = n[left - 1]
        h = np.empty((A, m, S))
        for a in range(A):
            h[a] = al[left - 1, :m] @ np.ascontiguousarray(T[:, a, :].T)
        c = 0
        for i in range(1 if oneplan else len(X)):
            b = X[i]
            bv = -1e18
            for a in range(A):
                vec[:] = r[a]
                for o in range(O):
                    p = 0.0
                    for s in range(S):
                        w[s] = b[s] * ET[a, o, s]
                        p += w[s]
                    if p < 1e-4:
                        w[:] = b  # practically never seen: any plan will do, take the one that suits b
                    kb = 0
                    kv = -1e18
                    for k in range(m):
                        v = 0.0
                        for s in range(S):
                            v += w[s] * h[a, k, s]
                        if v > kv:
                            kv = v
                            kb = k
                    for s in range(S):
                        vec[s] += ET[a, o, s] * h[a, kb, s]
                v = 0.0
                for s in range(S):
                    v += b[s] * vec[s]
                if v > bv:
                    bv = v
                    best[:] = vec
            new = True
            for k in range(c):
                if np.abs(al[left, k] - best).max() < 1e-6:
                    new = False
                    break
            if new:
                al[left, c] = best
                c += 1
        n[left] = c
    return al, n


@njit(cache=True)
def choose(b, E, T, U, al, n, left):
    """largest pay now + promise of the belief each outcome would leave"""
    S, A, O = E.shape
    b2 = np.empty(S)
    ba = 0
    bv = -1e18
    for a in range(A):
        q = 1e-9 * np.random.random()
        for o in range(O):
            p = advance(b, E, T, a, o, b2)
            if p > 1e-9:
                q += p * (U[a, o] + (al[left - 1, : n[left - 1]] @ b2).max())
        if q > bv:
            bv = q
            ba = a
    return ba


@njit(cache=True)
def pick(p):
    u = np.random.random() * p.sum()
    for i in range(len(p) - 1):
        u -= p[i]
        if u < 0:
            return i
    return len(p) - 1


@njit(cache=True)
def recall(As, Os, E, T, pi, path):
    """draw the hidden causes of one remembered room given the weights (forward, then hindsight backward)"""
    H = len(As)
    S = len(pi)
    c = np.empty((H, S))
    f = pi.copy()
    for t in range(H):
        c[t] = f * E[:, As[t], Os[t]] + 1e-300
        c[t] /= c[t].sum()
        f = c[t] @ np.ascontiguousarray(T[:, As[t], :])
    path[H - 1] = pick(c[H - 1])
    for t in range(H - 2, -1, -1):
        path[t] = pick(c[t] * T[:, As[t], path[t + 1]] + 1e-300)


@njit(cache=True)
def tally(sign, As, Os, path, nE, nT, npi):
    npi[path[0]] += sign
    for t in range(len(As)):
        nE[path[t], As[t], Os[t]] += sign
        if t + 1 < len(As):
            nT[path[t], As[t], path[t + 1]] += sign


@njit(cache=True)
def draw(c, mean):
    x = c.copy()
    if not mean:
        for i in range(len(c)):
            x[i] = np.random.gamma(c[i]) + 1e-12
    return x / x.sum()


@njit(cache=True)
def expect(nE, nT, npi, E, T, pi):
    for s in range(len(npi)):
        pi[s] = npi[s] / npi.sum()
        for a in range(nE.shape[1]):
            E[s, a] = nE[s, a] / nE[s, a].sum()
            T[s, a] = nT[s, a] / nT[s, a].sum()


@njit(cache=True)
def life(world, chain, K, H, rooms, S, e0, t0, stay, p0, replay, mode, label, seed):
    np.random.seed(seed)
    A = K + 1 + (1 if world == 3 else chain)
    O = 2 + K
    perm = np.random.permutation(K)
    nE = np.full((S, A, O), e0)
    nT = np.full((S, A, S), t0 / S)
    for s in range(S):
        nT[s, :, s] += stay
    npi = np.full(S, p0 / S)
    E = np.empty((S, A, O))
    T = np.empty((S, A, S))
    U = np.zeros((A, O))
    nU = np.zeros((A, O))
    mA = np.empty((rooms, H), np.int64)
    mO = np.empty((rooms, H), np.int64)
    mS = np.empty((rooms, H), np.int64)
    pay = np.zeros(rooms)
    read = np.zeros(rooms)
    b2 = np.empty(S)
    for r in range(rooms):
        for s in range(S):
            for a in range(A):
                E[s, a] = draw(nE[s, a], mode == 2)
                T[s, a] = draw(nT[s, a], mode == 2)
        pi = draw(npi, mode == 2)
        UD = U.copy()
        for a in range(A):
            for o in range(O):
                if nU[a, o] == 0:
                    UD[a, o] = max(0.0, 0.5 * np.random.normal())  # worth of a never-felt outcome is a guess
        nr = min(r, 2)
        X = points(E, T, pi, mA[r - nr : r], mO[r - nr : r], nr)
        al, n = backward(E, T, UD, X, H, mode == 1)
        g = np.random.randint(K)
        h = np.random.randint(K)
        lamp = 0
        b = pi.copy()
        for t in range(H):
            a = choose(b, E, T, UD, al, n, H - t)
            mS[r, t] = g + K * lamp
            o, y, lamp = world_step(world, chain, K, a, g, h, lamp, perm)
            pay[r] += y
            nU[a, o] += 1
            U[a, o] += (y - U[a, o]) / nU[a, o]
            if o >= 2:
                read[r] = 1
            mA[r, t] = a
            mO[r, t] = o
            if advance(b, E, T, a, o, b2) > 0:
                b[:] = b2
        if label == 1:  # causes judged by expected weights: an unused cause then fits anything a little, instead of one random thing
            expect(nE, nT, npi, E, T, pi)
        if label < 2:
            recall(mA[r], mO[r], E, T, pi, mS[r])
        tally(1, mA[r], mO[r], mS[r], nE, nT, npi)
        for _ in range(min(replay, r) if label < 2 else 0):  # old rooms are re-understood with today's weights
            i = np.random.randint(r + 1)
            tally(-1, mA[i], mO[i], mS[i], nE, nT, npi)
            if label == 1:
                expect(nE, nT, npi, E, T, pi)
            recall(mA[i], mO[i], E, T, pi, mS[i])
            tally(1, mA[i], mO[i], mS[i], nE, nT, npi)
    return pay, read


@njit(parallel=True, cache=True)
def many(L, off, world, chain, K, H, rooms, S, e0, t0, stay, p0, replay, mode, label):
    P = np.empty((L, rooms))
    D = np.empty((L, rooms))
    for i in prange(L):
        P[i], D[i] = life(world, chain, K, H, rooms, S, e0, t0, stay, p0, replay, mode, label, off + i)
    return P, D


def doors_only(K, H):
    """exact Bayes play of someone told the rules who uses only the doors"""

    @lru_cache(None)
    def V(s, n):
        if n == 0:
            return 0.0
        w = np.array([8.0**x * (2 / 9) ** y for x, y in s])
        w /= w.sum()
        top = 0.0
        for i in range(K):
            if i and s[i] == s[i - 1]:
                continue
            p = 0.1 + 0.7 * w[i]
            nx = [tuple(sorted(s[:i] + ((s[i][0] + d, s[i][1] + 1 - d),) + s[i + 1 :])) for d in (0, 1)]
            top = max(top, p * (1 + V(nx[1], n - 1)) + (1 - p) * V(nx[0], n - 1))
        return top

    return V(((0, 0),) * K, H)


if __name__ == "__main__":
    a = dict(x.split("=") for x in sys.argv[1:])
    f = lambda k, d: type(d)(a.get(k, d))
    nb.set_num_threads(min(f("threads", 4), nb.config.NUMBA_NUM_THREADS))
    world, chain, K, H, rooms, L, S = (f(k, d) for k, d in (("world", 0), ("chain", 1), ("K", 6), ("H", 12), ("rooms", 600), ("lives", 16), ("S", 16)))
    mode = f("mode", "full")
    t = time.time()
    P, D = many(L, f("seed", 0), world, chain, K, H, rooms, S, f("e0", 0.1), f("t0", 0.5), f("stay", 1.0), f("p0", 2.0), f("replay", 60), ["full", "oneplan", "mean"].index(mode), ["draw", "expect", "told"].index(f("label", "draw")))
    cuts = [c for c in (0, 30, 100, 200, 400, 600, 1000, 2000, 4000) if c < rooms] + [rooms]
    last = P[:, cuts[-2] :].mean(1)
    looks = 2 if world == 3 else 1 + chain
    informed = 0.0 if world == 2 else 0.8 * (H - looks)
    print(
        f"{a} | doors-only Bayes {doors_only(K, H):.2f}, informed {informed:.2f} |",
        " ".join(f"{x}-{y}:{P[:, x:y].mean():.2f}/{D[:, x:y].mean():.2f}" for x, y in zip(cuts[:-1], cuts[1:])),
        f"| last se {last.std(ddof=1) / L**0.5:.2f} worst life {last.min():.2f} | {time.time() - t:.0f}s DONE",
        flush=True,
    )
