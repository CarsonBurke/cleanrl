# /// script
# requires-python = ">=3.12"
# dependencies = ["numba", "numpy", "scipy"]
# ///
"""v2: same energy, same forward (belief) and backward (worth) passes as v1; the weights now share what they know.

v1 showed the bottleneck: told the hidden causes it nears the informed optimum, left to find them it fails.
Hidden cause = (what stays fixed in a room c) x (a stage m that the learner's own acts move).
  relevance : for each act, whether its outcome bears on c, on m, on both, on neither. Chosen by evidence.
  responses : every (act, c, m) cell answers with one of a few shared response types (popular types are likelier, new ones possible),
              so "this kind of thing pays 80% or 10%" is learned once and used for every untested cell.
All of it is sampled from exp(-F) with response weights integrated out; evidence counts are the only learning rate.
New assumption relative to v1: how acts move the stage does not depend on c.
"""
import sys
import time
from math import lgamma

import numba as nb
import numpy as np
from numba import njit, prange

from one_energy_v1 import advance, backward, choose, doors_only, draw, pick, points, world_step

R = 24  # most response types
Q = 24  # imagined fillings of untested cells when judging a cause


@njit(cache=True)
def fit(n, base, e0):
    """log evidence of outcome counts n for a response type that already holds counts `base`"""
    x = 0.0
    a = 0.0
    m = 0.0
    for o in range(len(n)):
        a += e0 + base[o]
        m += n[o]
        if n[o] > 0:
            x += lgamma(e0 + base[o] + n[o]) - lgamma(e0 + base[o])
    return x - lgamma(a + m) + lgamma(a)


@njit(cache=True)
def popularity(k, a, out):
    """chance that an untested cell of act a answers with each type; last entry = a type never met"""
    tot = 0.0
    for r in range(R):
        out[r] = 0
        for i in range(k.shape[0]):
            out[r] += k[i, r] > 0
        tot += out[r]
    ka = k[a].sum()
    for r in range(R):
        out[r] = (k[a, r] + out[r] / (tot + 1)) / (ka + 1)
    out[R] = 1 / (tot + 1) / (ka + 1)


@njit(cache=True)
def free_type(N):
    for r in range(R):
        if N[r].sum() == 0:
            return r
    return -1


@njit(cache=True)
def cell(n, dep, a, c, m, out):
    """counts of the cell that (a,c,m) belongs to, pooled over whatever a does not depend on"""
    out[:] = 0
    for i in range(n.shape[1]):
        if dep[a, 0] and i != c:
            continue
        for j in range(n.shape[2]):
            if dep[a, 1] and j != m:
                continue
            for o in range(len(out)):
                out[o] += n[a, i, j, o]


@njit(cache=True)
def retype(n, dep, typ, N, k, e0):
    """re-decide what each act depends on, then which response type each cell uses"""
    A, C, M, O = n.shape
    x = np.empty(O)
    pop = np.empty(R + 1)
    lp = np.empty(R + 1)
    none = np.zeros(O)
    for a in np.random.permutation(A):
        for c in range(C):  # take this act's cells out of the shared types
            for m in range(M):
                if typ[a, c, m] >= 0 and (c == 0 or dep[a, 0]) and (m == 0 or dep[a, 1]):
                    cell(n, dep, a, c, m, x)
                    N[typ[a, c, m]] -= x
        k[a] = 0
        N[:] = np.maximum(N, 0)
        popularity(k, a, pop)
        ev = np.empty(4)
        for q in range(4):
            dep[a, 0] = q & 1
            dep[a, 1] = q >> 1
            ev[q] = 0
            for c in range(C if dep[a, 0] else 1):
                for m in range(M if dep[a, 1] else 1):
                    cell(n, dep, a, c, m, x)
                    if x.sum() == 0:
                        continue
                    for r in range(R):
                        lp[r] = np.log(pop[r]) + fit(x, N[r], e0) if pop[r] > 0 else -1e300
                    lp[R] = np.log(pop[R]) + fit(x, none, e0)
                    z = lp.max()
                    ev[q] += z + np.log(np.exp(lp - z).sum())
        q = pick(np.exp(ev - ev.max()))
        dep[a, 0] = q & 1
        dep[a, 1] = q >> 1
        typ[a] = -1
        for c in range(C if dep[a, 0] else 1):
            for m in range(M if dep[a, 1] else 1):
                cell(n, dep, a, c, m, x)
                if x.sum() == 0:
                    continue
                popularity(k, a, pop)
                f = free_type(N)
                for r in range(R):
                    lp[r] = np.log(pop[r]) + fit(x, N[r], e0) if pop[r] > 0 else -1e300
                lp[R] = np.log(pop[R]) + fit(x, none, e0) if f >= 0 else -1e300
                r = pick(np.exp(lp - lp.max()))
                r = f if r == R else r
                for i in range(C):
                    for j in range(M):
                        if (i == c or not dep[a, 0]) and (j == m or not dep[a, 1]):
                            typ[a, i, j] = r
                N[r] += x
                k[a, r] += 1


@njit(cache=True)
def move(sign, As, Os, c, path, n, nT, nc, typ, N, k, dep):
    """add or remove one remembered room. Cells left without evidence forget their type."""
    nc[c] += sign
    x = np.empty(n.shape[3])
    for t in range(len(As)):
        a, m = As[t], path[t]
        r = typ[a, c, m]
        n[a, c, m, Os[t]] += sign
        N[r, Os[t]] += sign
        if t + 1 < len(As):
            nT[m, a, path[t + 1]] += sign
        if sign < 0:
            cell(n, dep, a, c, m, x)
            if x.sum() == 0:
                k[a, r] -= 1
                for i in range(n.shape[1]):
                    for j in range(n.shape[2]):
                        if (i == c or not dep[a, 0]) and (j == m or not dep[a, 1]):
                            typ[a, i, j] = -1


@njit(cache=True)
def understand(As, Os, n, nT, nc, typ, N, k, dep, e0, p0, path):
    """draw the fixed cause and the stages of one room, given everything else; fills untested cells it uses with a type"""
    A, C, M, O = n.shape
    H = len(As)
    T = np.empty((A, M, M))
    for a in range(A):
        for m in range(M):
            T[a, m] = nT[m, a] / nT[m, a].sum()
    phi = np.empty((R, O))
    for r in range(R):
        phi[r] = (N[r] + e0) / (N[r] + e0).sum()
    pops = np.empty((A, R + 1))
    met = np.zeros(A, np.bool_)
    for t in range(H):
        met[As[t]] = True
    for a in range(A):
        popularity(k, a, pops[a])
    blank = -1
    lw = np.full((C, Q), -1e300)
    pick_t = np.full((C, Q, A, M), -1, np.int64)
    pick_e = np.zeros((C, Q, A, M, O))
    f = np.empty(M)
    e0v = np.full(O, e0)
    for c in range(C):
        if nc[c] == 0:
            if blank >= 0:
                continue
            blank = c
        whole = True
        for a in range(A):
            for m in range(M):
                whole = whole and (not met[a] or typ[a, c, m] >= 0)
        qs = 1 if whole else Q
        prior = np.log((nc[c] if nc[c] > 0 else p0) / qs)
        for q in range(qs):
            for a in range(A):
                if not met[a]:
                    continue
                for m in range(M):
                    if typ[a, c, m] >= 0:
                        pick_e[c, q, a, m] = phi[typ[a, c, m]]
                    elif m > 0 and not dep[a, 1]:
                        pick_e[c, q, a, m] = pick_e[c, q, a, 0]
                        pick_t[c, q, a, m] = pick_t[c, q, a, 0]
                    else:
                        r = pick(pops[a])
                        pick_t[c, q, a, m] = r
                        pick_e[c, q, a, m] = phi[r] if r < R else draw(e0v, False)
            f[:] = 0
            f[0] = 1
            ll = 0.0
            for t in range(H):
                a = As[t]
                for m in range(M):
                    f[m] *= pick_e[c, q, a, m, Os[t]]
                z = f.sum() + 1e-300
                ll += np.log(z)
                f = (f / z) @ T[a]
            lw[c, q] = prior + ll
    i = pick(np.exp(lw - lw.max()).ravel())
    c, q = i // Q, i % Q
    g = np.empty((H, M))
    f[:] = 0
    f[0] = 1
    for t in range(H):
        for m in range(M):
            g[t, m] = f[m] * pick_e[c, q, As[t], m, Os[t]] + 1e-300
        g[t] /= g[t].sum()
        f = g[t] @ T[As[t]]
    path[H - 1] = pick(g[H - 1])
    for t in range(H - 2, -1, -1):
        path[t] = pick(g[t] * T[As[t], :, path[t + 1]] + 1e-300)
    for t in range(H):
        a, m = As[t], path[t]
        if typ[a, c, m] < 0:
            r = pick_t[c, q, a, m]
            if r == R:
                r = -1
                for s in range(R):  # a new type: first one neither filled nor just claimed
                    if N[s].sum() == 0 and k[:, s].sum() == 0:
                        r = s
                        break
                if r < 0:
                    r = int(np.argmax(pops[a][:R]))
            k[a, r] += 1
            for i in range(C):
                for j in range(M):
                    if (i == c or not dep[a, 0]) and (j == m or not dep[a, 1]):
                        typ[a, i, j] = r
    return c


@njit(cache=True)
def imagine(n, nT, nc, typ, N, k, dep, e0, p0, mean):
    """one draw of all weights, laid out for the forward and backward passes"""
    A, C, M, O = n.shape
    act = np.empty(C, np.int64)
    nact = 0
    blank = False
    for c in range(C):
        if nc[c] > 0 or not blank:
            blank = blank or nc[c] == 0
            act[nact] = c
            nact += 1
    S = nact * M
    E = np.empty((S, A, O))
    T = np.zeros((S, A, S))
    w = np.empty(nact)
    for i in range(nact):
        w[i] = nc[act[i]] if nc[act[i]] > 0 else p0
    w = draw(w, mean)
    pi = np.zeros(S)
    for i in range(nact):
        pi[i * M] = w[i]
    phi = np.empty((R, O))
    for r in range(R):
        phi[r] = draw(N[r] + e0, mean)
    e0v = np.full(O, e0)
    pop = np.empty(R + 1)
    for a in range(A):
        popularity(k, a, pop)
        for m in range(M):
            row = draw(nT[m, a], mean)
            for i in range(nact):
                T[i * M + m, a, i * M : (i + 1) * M] = row
        for i in range(nact):
            for m in range(M):
                if i > 0 and not dep[a, 0]:
                    E[i * M + m, a] = E[m, a]
                elif m > 0 and not dep[a, 1]:
                    E[i * M + m, a] = E[i * M, a]
                elif typ[a, act[i], m] >= 0:
                    E[i * M + m, a] = phi[typ[a, act[i], m]]
                elif mean:
                    E[i * M + m, a] = pop[R] / O
                    for r in range(R):
                        E[i * M + m, a] += pop[r] * phi[r]
                else:
                    r = pick(pop)
                    E[i * M + m, a] = phi[r] if r < R else draw(e0v, False)
    return E, T, pi


@njit(cache=True)
def life(world, chain, K, H, rooms, C, M, e0, t0, stay, p0, replay, mode, seed):
    np.random.seed(seed)
    A = K + 1 + (1 if world == 3 else chain)
    O = 2 + K
    perm = np.random.permutation(K)
    n = np.zeros((A, C, M, O))
    nT = np.full((M, A, M), t0 / M)
    for m in range(M):
        nT[m, :, m] += stay
    nc = np.zeros(C)
    typ = np.full((A, C, M), -1, np.int64)
    N = np.zeros((R, O))
    k = np.zeros((A, R))
    dep = np.zeros((A, 2), np.int64)
    U = np.zeros((A, O))
    nU = np.zeros((A, O))
    mA = np.empty((rooms, H), np.int64)
    mO = np.empty((rooms, H), np.int64)
    mS = np.empty((rooms, H), np.int64)
    mC = np.empty(rooms, np.int64)
    pay = np.zeros(rooms)
    read = np.zeros(rooms)
    for r in range(rooms):
        E, T, pi = imagine(n, nT, nc, typ, N, k, dep, e0, p0, mode == 2)
        UD = U.copy()
        for a in range(A):
            for o in range(O):
                if nU[a, o] == 0:
                    UD[a, o] = max(0.0, 0.5 * np.random.normal())
        nr = min(r, 2)
        X = points(E, T, pi, mA[r - nr : r], mO[r - nr : r], nr)
        al, na = backward(E, T, UD, X, H, mode == 1)
        g = np.random.randint(K)
        h = np.random.randint(K)
        lamp = 0
        b = pi.copy()
        b2 = np.empty(len(pi))
        for t in range(H):
            a = choose(b, E, T, UD, al, na, H - t)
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
        mC[r] = understand(mA[r], mO[r], n, nT, nc, typ, N, k, dep, e0, p0, mS[r])
        move(1, mA[r], mO[r], mC[r], mS[r], n, nT, nc, typ, N, k, dep)
        for _ in range(min(replay, r)):
            i = np.random.randint(r + 1)
            move(-1, mA[i], mO[i], mC[i], mS[i], n, nT, nc, typ, N, k, dep)
            mC[i] = understand(mA[i], mO[i], n, nT, nc, typ, N, k, dep, e0, p0, mS[i])
            move(1, mA[i], mO[i], mC[i], mS[i], n, nT, nc, typ, N, k, dep)
        retype(n, dep, typ, N, k, e0)
    return pay, read, nc, dep


@njit(parallel=True, cache=True)
def many(L, off, world, chain, K, H, rooms, C, M, e0, t0, stay, p0, replay, mode):
    P = np.empty((L, rooms))
    D = np.empty((L, rooms))
    Z = np.empty((L, C))
    G = np.empty((L, K + 1 + (1 if world == 3 else chain), 2), np.int64)
    for i in prange(L):
        P[i], D[i], Z[i], G[i] = life(world, chain, K, H, rooms, C, M, e0, t0, stay, p0, replay, mode, off + i)
    return P, D, Z, G


if __name__ == "__main__":
    a = dict(x.split("=") for x in sys.argv[1:])
    f = lambda k, d: type(d)(a.get(k, d))
    nb.set_num_threads(min(f("threads", 4), nb.config.NUMBA_NUM_THREADS))
    world, chain, K, H, rooms, L = (f(k, d) for k, d in (("world", 0), ("chain", 1), ("K", 6), ("H", 12), ("rooms", 300), ("lives", 16)))
    t = time.time()
    P, D, Z, G = many(L, f("seed", 0), world, chain, K, H, rooms, f("C", 12), f("M", 2), f("e0", 0.1), f("t0", 0.5), f("stay", 1.0), f("p0", 1.0), f("replay", 40), ["full", "oneplan", "mean"].index(f("mode", "full")))
    cuts = [c for c in (0, 10, 30, 100, 200, 300, 600, 1000, 2000) if c < rooms] + [rooms]
    last = P[:, cuts[-2] :].mean(1)
    informed = 0.0 if world == 2 else 0.8 * (H - (2 if world == 3 else 1 + chain))
    print(
        f"v2 {a} | doors-only Bayes {doors_only(K, H):.2f}, informed {informed:.2f} |",
        " ".join(f"{x}-{y}:{P[:, x:y].mean():.2f}/{D[:, x:y].mean():.2f}" for x, y in zip(cuts[:-1], cuts[1:])),
        f"| last se {last.std(ddof=1) / L**0.5:.2f} lives {np.sort(last).round(1).tolist()} | causes in use (>2% of rooms) {(Z > 0.02 * rooms).sum(1).mean():.1f}",
        f"| share of lives where act bears on (fixed cause, stage): {G.mean(0).round(1).tolist()} | {time.time() - t:.0f}s DONE",
        flush=True,
    )
