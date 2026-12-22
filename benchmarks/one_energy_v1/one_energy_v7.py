# /// script
# requires-python = ">=3.12"
# dependencies = ["numba", "numpy", "scipy"]
# ///
"""v7: v5 + two ways an act can answer: from a small shared set (doors), or with an answer of its own per case (signs, names).

Measured in v5: imagined worlds where the lit sign helps were rare, and even in those it separated only a case or two, because every
case drew its answer from the already popular ones. So reading it was optimal in almost no imagined world and was never priced.
own[a, m] = 1: act a, in stage m, tends to give each case its own answer. Prior one half, decided by evidence like all relevance.
(v6, a prior for listed-but-unmet outcomes, did not help and is not included.)
"""
import sys
import time
from math import lgamma

import numba as nb
import numpy as np
from numba import njit, prange

from one_energy_v1 import MAXP, doors_only, draw, pick, points, world_step

R = 24  # most response types
OWN_REUSE = 0.1  # how often an own-answer act still reuses a known type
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
def popularity(k, own, a, m, out):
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
    if own[a, m]:
        for r in range(R):
            out[r] *= OWN_REUSE
        out[R] = 1 - OWN_REUSE + OWN_REUSE * out[R]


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
        if dep[a, m] and i != c:
            continue
        for j in range(n.shape[2]):
            if dep[a, -1] and j != m:
                continue
            for o in range(len(out)):
                out[o] += n[a, i, j, o]


@njit(cache=True)
def retype(n, own, dep, typ, N, k, e0):
    """re-decide what each act depends on, then which response type each cell uses"""
    A, C, M, O = n.shape
    x = np.empty(O)
    pop = np.empty(R + 1)
    lp = np.empty(R + 1)
    none = np.zeros(O)
    for a in np.random.permutation(A):
        for c in range(C):  # take this act's cells out of the shared types
            for m in range(M):
                if typ[a, c, m] >= 0 and (c == 0 or dep[a, m]) and (m == 0 or dep[a, M]):
                    cell(n, dep, a, c, m, x)
                    N[typ[a, c, m]] -= x
        k[a] = 0
        N[:] = np.maximum(N, 0)
        ev = np.zeros((2, M, 2))  # [bears on stage?, stage, bears on fixed cause there?]
        eo = np.zeros((2, M, 2, 2))  # same, split by own answers or shared
        for q in range(8 * M):
            ds, dc, ow, m = q & 1, (q >> 1) & 1, (q >> 2) & 1, q >> 3
            own[a, m] = ow
            popularity(k, own, a, m, pop)
            if not ds and m > 0:
                continue
            dep[a, :] = dc
            dep[a, M] = ds
            for c in range(C if dc else 1):
                if True:
                    cell(n, dep, a, c, m, x)
                    if x.sum() == 0:
                        continue
                    for r in range(R):
                        lp[r] = np.log(pop[r]) + fit(x, N[r], e0) if pop[r] > 0 else -1e300
                    lp[R] = np.log(pop[R]) + fit(x, none, e0)
                    z = lp.max()
                    eo[ds, m, dc, ow] += z + np.log(np.exp(lp - z).sum())
        for ds in range(2):
            for m in range(M):
                for dc in range(2):
                    ev[ds, m, dc] = np.logaddexp(eo[ds, m, dc, 0], eo[ds, m, dc, 1])
        z0 = np.logaddexp(ev[0, 0, 0], ev[0, 0, 1])
        z1 = (1 - M) * np.log(2.0)  # each stage makes its own choice, prior one half each
        for m in range(M):
            z1 += np.logaddexp(ev[1, m, 0], ev[1, m, 1])
        dep[a, M] = np.random.random() < 1 / (1 + np.exp(min(500.0, z0 - z1)))
        same = np.random.random() < 1 / (1 + np.exp(min(500.0, ev[0, 0, 0] - ev[0, 0, 1])))
        for m in range(M):
            dep[a, m] = np.random.random() < 1 / (1 + np.exp(min(500.0, ev[1, m, 0] - ev[1, m, 1]))) if dep[a, M] else same
        u = np.random.random()
        for m in range(M):
            ds = dep[a, M]
            z = eo[ds, m * ds, dep[a, m]]
            u = np.random.random() if ds else u
            own[a, m] = u < 1 / (1 + np.exp(min(500.0, z[0] - z[1])))
        typ[a] = -1
        for m in range(M if dep[a, M] else 1):
            for c in range(C if dep[a, m] else 1):
                cell(n, dep, a, c, m, x)
                if x.sum() == 0:
                    continue
                popularity(k, own, a, m, pop)
                f = free_type(N)
                for r in range(R):
                    lp[r] = np.log(pop[r]) + fit(x, N[r], e0) if pop[r] > 0 else -1e300
                lp[R] = np.log(pop[R]) + fit(x, none, e0) if f >= 0 else -1e300
                r = pick(np.exp(lp - lp.max()))
                r = f if r == R else r
                for i in range(C):
                    for j in range(M):
                        if (i == c or not dep[a, m]) and (j == m or not dep[a, -1]):
                            typ[a, i, j] = r
                N[r] += x
                k[a, r] += 1


@njit(cache=True)
def move(sign, As, Os, c, path, n, nT, nc, typ, N, k, own, dep):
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
                        if (i == c or not dep[a, m]) and (j == m or not dep[a, -1]):
                            typ[a, i, j] = -1


@njit(cache=True)
def understand(As, Os, n, T, nc, typ, N, k, own, dep, e0, p0, path):
    """draw the fixed cause and the stages of one room, given everything else; fills untested cells it uses with a type"""
    A, C, M, O = n.shape
    H = len(As)
    phi = np.empty((R, O))
    for r in range(R):
        phi[r] = (N[r] + e0) / (N[r] + e0).sum()
    pops = np.empty((A, M, R + 1))
    met = np.zeros(A, np.bool_)
    for t in range(H):
        met[As[t]] = True
    for a in range(A):
        for m in range(M):
            popularity(k, own, a, m, pops[a, m])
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
                    elif m > 0 and not dep[a, -1]:
                        pick_e[c, q, a, m] = pick_e[c, q, a, 0]
                        pick_t[c, q, a, m] = pick_t[c, q, a, 0]
                    else:
                        r = pick(pops[a, m])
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
                    r = int(np.argmax(pops[a, m][:R]))
            k[a, r] += 1
            for i in range(C):
                for j in range(M):
                    if (i == c or not dep[a, m]) and (j == m or not dep[a, -1]):
                        typ[a, i, j] = r
    return c


@njit(cache=True)
def imagine(n, Tm, nc, typ, N, k, own, dep, e0, p0, mean):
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
        for m in range(M):
            row = Tm[a, m]
            for i in range(nact):
                T[i * M + m, a, i * M : (i + 1) * M] = row
        for i in range(nact):
            for m in range(M):
                if i > 0 and not dep[a, m]:
                    E[i * M + m, a] = E[m, a]
                elif m > 0 and not dep[a, -1]:
                    E[i * M + m, a] = E[i * M, a]
                elif typ[a, act[i], m] >= 0:
                    E[i * M + m, a] = phi[typ[a, act[i], m]]
                elif mean:
                    popularity(k, own, a, m, pop)
                    E[i * M + m, a] = pop[R] / O
                    for r in range(R):
                        E[i * M + m, a] += pop[r] * phi[r]
                else:
                    popularity(k, own, a, m, pop)
                    r = pick(pop)
                    E[i * M + m, a] = phi[r] if r < R else draw(e0v, False)
    return E, T, pi


@njit(cache=True)
def fill(n, typ, N, k, own, dep, e0):
    """a response for every cell, tested or not. Returns outcome chances and types (R = a type never met)"""
    A, C, M, O = n.shape
    e0v = np.full(O, e0)
    phi = np.empty((R, O))
    for r in range(R):
        phi[r] = draw(N[r] + e0, False)
    E = np.empty((A, C, M, O))
    ty = typ.copy()
    pop = np.empty(R + 1)
    for a in range(A):
        for c in range(C):
            for m in range(M):
                if c > 0 and not dep[a, m]:
                    E[a, c, m] = E[a, 0, m]
                    ty[a, c, m] = ty[a, 0, m]
                elif m > 0 and not dep[a, -1]:
                    E[a, c, m] = E[a, c, 0]
                    ty[a, c, m] = ty[a, c, 0]
                else:
                    if ty[a, c, m] < 0:
                        popularity(k, own, a, m, pop)
                        ty[a, c, m] = pick(pop)
                    E[a, c, m] = phi[ty[a, c, m]] if ty[a, c, m] < R else draw(e0v, False)
    return E, ty


@njit(cache=True)
def fits(E, T, mA, mO, mC, rooms, M):
    """log chance of all remembered rooms, summed over every stage path"""
    f = np.empty(M)
    g = np.empty(M)
    ll = 0.0
    for r in range(rooms):
        f[:] = 0
        f[0] = 1
        for t in range(mA.shape[1]):
            a = mA[r, t]
            z = 1e-300
            for m in range(M):
                f[m] *= E[a, mC[r], m, mO[r, t]]
                z += f[m]
            ll += np.log(z)
            for q in range(M):
                g[q] = 0
                for m in range(M):
                    g[q] += f[m] / z * T[a, m, q]
            f[:] = g
    return ll


@njit(cache=True)
def rethink(n, Tm, typ, N, k, own, dep, e0, t0, stay, mA, mO, mC, mS, rooms, tries):
    """re-decide what acts do to the stage, then re-trace every remembered room under the rules that survive"""
    A, C, M, O = n.shape
    H = mA.shape[1]
    E, ty = fill(n, typ, N, k, own, dep, e0)
    cur = fits(E, Tm, mA, mO, mC, rooms, M)
    old = np.empty(M)
    prior = np.empty(M)
    for _ in range(tries):
        a = np.random.randint(A)
        m = np.random.randint(M)
        old[:] = Tm[a, m]
        prior[:] = t0 / M
        prior[m] += stay
        Tm[a, m] = draw(prior, False)
        new = fits(E, Tm, mA, mO, mC, rooms, M)
        if np.log(np.random.random()) < new - cur:
            cur = new
        else:
            Tm[a, m] = old
    g = np.empty((H, M))
    f = np.empty(M)
    n[:] = 0
    for r in range(rooms):
        c = mC[r]
        f[:] = 0
        f[0] = 1
        for t in range(H):
            a = mA[r, t]
            for m in range(M):
                g[t, m] = f[m] * E[a, c, m, mO[r, t]] + 1e-300
            g[t] /= g[t].sum()
            for q in range(M):
                f[q] = 0
                for m in range(M):
                    f[q] += g[t, m] * Tm[a, m, q]
        mS[r, H - 1] = pick(g[H - 1])
        for t in range(H - 2, -1, -1):
            for m in range(M):
                f[m] = g[t, m] * Tm[mA[r, t], m, mS[r, t + 1]] + 1e-300
            mS[r, t] = pick(f)
        for t in range(H):
            n[mA[r, t], c, mS[r, t], mO[r, t]] += 1
    N[:] = 0
    k[:] = 0
    typ[:] = -1
    x = np.empty(O)
    for pas in range(2):  # known types first, then unmet types claim free slots
        for a in range(A):
            for m in range(M if dep[a, M] else 1):
                for c in range(C if dep[a, m] else 1):
                    if (ty[a, c, m] == R) != (pas == 1):
                        continue
                    cell(n, dep, a, c, m, x)
                    if x.sum() == 0:
                        continue
                    r = ty[a, c, m]
                    if r == R:
                        r = free_type(N)
                        if r < 0:
                            r = int(np.argmax(N.sum(1)))
                    for i in range(C):
                        for j in range(M):
                            if (i == c or not dep[a, m]) and (j == m or not dep[a, -1]):
                                typ[a, i, j] = r
                    N[r] += x
                    k[a, r] += 1


@njit(cache=True)
def plan(E, T, U, X, pi, H, oneplan):
    """backward pass of v1, keeping for every plan its act and which plan follows each outcome. Returns the graph and its root"""
    S, A, O = E.shape
    al = np.zeros((MAXP, S))
    act = np.zeros((H + 1, MAXP), np.int64)
    nxt = np.zeros((H + 1, MAXP, O), np.int64)
    m = 1
    TT = np.empty((A, S, S))
    r = np.zeros((A, S))
    ET = np.empty((A, O, S))
    for a in range(A):
        TT[a] = T[:, a].T
        for s in range(S):
            for o in range(O):
                ET[a, o, s] = E[s, a, o]
                r[a, s] += E[s, a, o] * U[a, o]
    vec = np.empty(S)
    best = np.empty(S)
    w = np.empty(S)
    ks = np.zeros(O, np.int64)
    kbest = np.zeros(O, np.int64)
    root = 0
    for left in range(1, H + 1):
        h = np.empty((A, m, S))
        for a in range(A):
            h[a] = al[:m] @ TT[a]
        new = np.empty((MAXP, S))
        c = 0
        for i in range(1 if oneplan or left == H else len(X)):
            b = X[i]
            bv = -1e18
            ba = 0
            for a in range(A):
                vec[:] = r[a]
                for o in range(O):
                    p = 0.0
                    for s in range(S):
                        w[s] = b[s] * ET[a, o, s]
                        p += w[s]
                    if p < 1e-4:
                        w[:] = b
                    kb = 0
                    kv = -1e18
                    for k in range(m):
                        v = 0.0
                        for s in range(S):
                            v += w[s] * h[a, k, s]
                        if v > kv:
                            kv = v
                            kb = k
                    ks[o] = kb
                    for s in range(S):
                        vec[s] += ET[a, o, s] * h[a, kb, s]
                v = 0.0
                for s in range(S):
                    v += b[s] * vec[s]
                if v > bv:
                    bv = v
                    ba = a
                    best[:] = vec
                    kbest[:] = ks
            fresh = True
            for k in range(c):
                if np.abs(new[k] - best).max() < 1e-6:
                    fresh = False
                    break
            if fresh:
                new[c] = best
                act[left, c] = ba
                nxt[left, c] = kbest
                c += 1
        al[:c] = new[:c]
        m = c
    return act, nxt, root


@njit(cache=True)
def worth(act, nxt, E, T, pi, U, M):
    """exact pay of a plan graph in a world it may not have been made for"""
    H = act.shape[0] - 1
    S, A, O = E.shape
    use = np.zeros((H + 1, MAXP), np.bool_)
    use[H, 0] = True
    for left in range(H, 1, -1):
        for k in range(MAXP):
            if use[left, k]:
                for o in range(O):
                    use[left - 1, nxt[left, k, o]] = True
    v = np.zeros((MAXP, S))
    for left in range(1, H + 1):
        v2 = np.zeros((MAXP, S))
        for k in range(MAXP):
            if not use[left, k]:
                continue
            a = act[left, k]
            for s in range(S):
                lo = s // M * M
                x = 0.0
                for o in range(O):
                    y = U[a, o]
                    if left > 1:
                        z = nxt[left, k, o]
                        for q in range(lo, lo + M):
                            y += T[s, a, q] * v[z, q]
                    x += E[s, a, o] * y
                v2[k, s] = x
        v = v2
    return (v[0] * pi).sum()


@njit(cache=True)
def logfit(As, Os, E, T, pi, M):
    """log chance of one room in one world"""
    f = pi.copy()
    g = np.empty(len(pi))
    ll = 0.0
    for t in range(len(As)):
        a = As[t]
        z = 1e-300
        for s in range(len(f)):
            f[s] *= E[s, a, Os[t]]
            z += f[s]
        ll += np.log(z)
        g[:] = 0
        for s in range(len(f)):
            if f[s] > 0:
                for q in range(s // M * M, s // M * M + M):
                    g[q] += f[s] / z * T[s, a, q]
        f[:] = g
    return ll


@njit(cache=True)
def price(acts, nxts, Es, Ts, pis, w, V, M, sims):
    """expected gain in pay per later room from having lived one room under each plan"""
    J = len(w)
    H = acts[0].shape[0] - 1
    now = int(np.argmax(V @ w))
    gain = np.zeros(J)
    As = np.empty(H, np.int64)
    Os = np.empty(H, np.int64)
    p = np.empty(J)
    for i in range(J):
        for j in range(J):
            if w[j] < 1e-3:
                continue
            for _ in range(sims):
                s = pick(pis[j])
                k = 0
                for t in range(H):
                    a = acts[i][H - t, k]
                    o = pick(Es[j][s, a])
                    As[t] = a
                    Os[t] = o
                    k = nxts[i][H - t, k, o]
                    s = pick(Ts[j][s, a])
                for l in range(J):
                    p[l] = np.log(w[l] + 1e-300) + logfit(As, Os, Es[l], Ts[l], pis[l], M)
                p = np.exp(p - p.max())
                p /= p.sum()
                q = V @ p
                gain[i] += w[j] / sims * (q.max() - q[now])
    return gain, now


@njit(cache=True)
def life(world, chain, K, H, rooms, C, M, e0, t0, stay, p0, replay, mode, dreams, sims, far, seed):
    np.random.seed(seed)
    A = K + 1 + (1 if world == 3 else chain)
    O = 2 + K
    perm = np.random.permutation(K)
    n = np.zeros((A, C, M, O))
    nT = np.full((M, A, M), t0 / M)
    for m in range(M):
        nT[m, :, m] += stay
    Tm = np.empty((A, M, M))
    for a in range(A):
        for m in range(M):
            Tm[a, m] = draw(nT[m, a], False)
    nc = np.zeros(C)
    typ = np.full((A, C, M), -1, np.int64)
    N = np.zeros((R, O))
    k = np.zeros((A, R))
    dep = np.zeros((A, M + 1), np.int64)
    own = np.zeros((A, M), np.int64)
    U = np.zeros((A, O))
    nU = np.zeros((A, O))
    mA = np.empty((rooms, H), np.int64)
    mO = np.empty((rooms, H), np.int64)
    mS = np.empty((rooms, H), np.int64)
    mC = np.empty(rooms, np.int64)
    pay = np.zeros(rooms)
    read = np.zeros(rooms)
    Es = [np.empty((0, 0, 0)) for _ in range(0)]
    Ts = [np.empty((0, 0, 0)) for _ in range(0)]
    pis = [np.empty(0) for _ in range(0)]
    Us = [np.empty((0, 0)) for _ in range(0)]
    acts = [np.empty((0, 0), np.int64) for _ in range(0)]
    nxts = [np.empty((0, 0, 0), np.int64) for _ in range(0)]
    w = np.full(dreams, 1 / dreams)
    lw = np.empty(dreams)
    V = np.empty((dreams, dreams))
    tested = np.zeros(rooms)
    for r in range(rooms):
        nr = min(r, 2)
        for z in range(dreams if r == 0 else 1):
            retype(n, own, dep, typ, N, k, e0)
            rethink(n, Tm, typ, N, k, own, dep, e0, t0, stay, mA, mO, mC, mS, r, 2 * A)
            E1, T1, pi1 = imagine(n, Tm, nc, typ, N, k, own, dep, e0, p0, False)
            U1 = U.copy()
            for a in range(A):
                for o in range(O):
                    if nU[a, o] == 0:
                        U1[a, o] = max(0.0, 0.5 * np.random.normal())
            X = points(E1, T1, pi1, mA[r - nr : r], mO[r - nr : r], nr)
            ac, nx, _ = plan(E1, T1, U1, X, pi1, H, mode == 1)
            if len(Es) < dreams:
                Es.append(E1); Ts.append(T1); pis.append(pi1); Us.append(U1); acts.append(ac); nxts.append(nx)
            else:
                i = int(np.argmin(w))
                Es[i], Ts[i], pis[i], Us[i], acts[i], nxts[i] = E1, T1, pi1, U1, ac, nx
                w[i] = 1 / dreams
                w /= w.sum()
        for j in range(dreams):
            for a in range(A):
                for o in range(O):
                    if nU[a, o] > 0:
                        Us[j][a, o] = U[a, o]
            for i in range(dreams):
                V[i, j] = worth(acts[i], nxts[i], Es[j], Ts[j], pis[j], Us[j], M)
        gain, now = price(acts, nxts, Es, Ts, pis, w, V, M, sims)
        me = int(np.argmax(V @ w + far * (rooms - 1 - r) * gain))
        tested[r] = me != now
        node = 0
        g = np.random.randint(K)
        h = np.random.randint(K)
        lamp = 0
        for t in range(H):
            a = acts[me][H - t, node]
            o, y, lamp = world_step(world, chain, K, a, g, h, lamp, perm)
            pay[r] += y
            nU[a, o] += 1
            U[a, o] += (y - U[a, o]) / nU[a, o]
            if o >= 2:
                read[r] = 1
            mA[r, t] = a
            mO[r, t] = o
            node = nxts[me][H - t, node, o]
        for j in range(dreams):
            lw[j] = np.log(w[j] + 1e-300) + logfit(mA[r], mO[r], Es[j], Ts[j], pis[j], M)
        w = np.exp(lw - lw.max())
        w /= w.sum()
        mC[r] = understand(mA[r], mO[r], n, Tm, nc, typ, N, k, own, dep, e0, p0, mS[r])
        move(1, mA[r], mO[r], mC[r], mS[r], n, nT, nc, typ, N, k, own, dep)
        for _ in range(min(replay, r)):
            i = np.random.randint(r + 1)
            move(-1, mA[i], mO[i], mC[i], mS[i], n, nT, nc, typ, N, k, own, dep)
            mC[i] = understand(mA[i], mO[i], n, Tm, nc, typ, N, k, own, dep, e0, p0, mS[i])
            move(1, mA[i], mO[i], mC[i], mS[i], n, nT, nc, typ, N, k, own, dep)
    return pay, read, nc, dep, tested


@njit(parallel=True, cache=True)
def many(L, off, world, chain, K, H, rooms, C, M, e0, t0, stay, p0, replay, mode, dreams, sims, far):
    P = np.empty((L, rooms))
    D = np.empty((L, rooms))
    Z = np.empty((L, C))
    B = np.empty((L, rooms))
    G = np.empty((L, K + 1 + (1 if world == 3 else chain), M + 1), np.int64)
    for i in prange(L):
        P[i], D[i], Z[i], G[i], B[i] = life(world, chain, K, H, rooms, C, M, e0, t0, stay, p0, replay, mode, dreams, sims, far, off + i)
    return P, D, Z, G, B


if __name__ == "__main__":
    a = dict(x.split("=") for x in sys.argv[1:])
    f = lambda k, d: type(d)(a.get(k, d))
    nb.set_num_threads(min(f("threads", 4), nb.config.NUMBA_NUM_THREADS))
    world, chain, K, H, rooms, L = (f(k, d) for k, d in (("world", 0), ("chain", 1), ("K", 6), ("H", 12), ("rooms", 300), ("lives", 16)))
    t = time.time()
    P, D, Z, G, B = many(L, f("seed", 0), world, chain, K, H, rooms, f("C", 12), f("M", 2), f("e0", 0.1), f("t0", 1.0), f("stay", 0.5), f("p0", 1.0), f("replay", 40), ["full", "oneplan", "mean"].index(f("mode", "full")), f("dreams", 12), f("sims", 2), f("life", 1))
    cuts = [c for c in (0, 10, 30, 100, 200, 300, 600, 1000, 2000) if c < rooms] + [rooms]
    last = P[:, cuts[-2] :].mean(1)
    informed = 0.0 if world == 2 else 0.8 * (H - (2 if world == 3 else 1 + chain))
    print(
        f"v7 {a} | doors-only Bayes {doors_only(K, H):.2f}, informed {informed:.2f} |",
        "pay/reads/rooms lived to learn",
        " ".join(f"{x}-{y}:{P[:, x:y].mean():.2f}/{D[:, x:y].mean():.2f}/{B[:, x:y].mean():.2f}" for x, y in zip(cuts[:-1], cuts[1:])),
        f"| last se {last.std(ddof=1) / L**0.5:.2f} lives {np.sort(last).round(1).tolist()} | causes in use (>2% of rooms) {(Z > 0.02 * rooms).sum(1).mean():.1f}",
        f"| share of lives where act bears on (fixed cause in each stage.., stage): {G.mean(0).round(1).tolist()} | {time.time() - t:.0f}s DONE",
        flush=True,
    )
