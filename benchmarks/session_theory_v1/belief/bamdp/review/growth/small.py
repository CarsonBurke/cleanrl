"""Small worlds, everything exact but `law` (simulated). usage: g++ -O2 -o OPT opt.cpp; small.py OPT"""
import sys, subprocess, numpy as np
from functools import lru_cache
OPT = sys.argv[1]; rng = np.random.default_rng(1)

def world(p, shape, taus, bad=(.0, .15, .3), J=None):
    """types: weight, true pays; good ends at 1. step: nothing before tau. rise: (j/tau)^2."""
    out = []
    for good in (True, False):
        for tau in taus:
            for c in ((1.,) if good else bad):
                w = (p if good else (1 - p) / len(bad)) / len(taus)
                j = np.arange(tau + 1)
                x = (j >= tau).astype(float) if shape == 'step' else np.minimum(1, j / tau) ** 2
                out.append((w, c * x))
    return out

def optimum(W, N, M, grain):
    s = [f"{N} {M} {len(W)}"]
    for w, r in W:
        s.append(f"{w} {len(r)} " + " ".join(str(int(round(x / grain))) for x in r) + " " + " ".join(f"{x:.12g}" for x in r))
    o = subprocess.run([OPT], input="\n".join(s), capture_output=True, text=True).stdout.split()
    return float(o[0]), float(o[1])

def cum(W, N): return [np.concatenate([[0], np.cumsum(r[np.minimum(np.arange(N), len(r) - 1)])]) for _, r in W]
def at(r, j): return r[min(j, len(r) - 1)]

def see(x, grain): return int(round(x / grain))

def tries(W, N, m, n, grain):
    C = cum(W, N); w = np.array([a for a, _ in W]); end = np.array([see(at(r, n - 1), grain) for _, r in W])
    v = m * sum(a * c[n] for a, c in zip(w, C)); L = N - m * n
    for e in np.unique(end):
        i = end == e; P = w[end <= e].sum() ** m - w[end < e].sum() ** m
        v += P * sum(w[k] * (C[k][n + L] - C[k][n]) for k in np.where(i)[0]) / w[i].sum()
    return v / N

def seq(W, N, n, g, grain, look=0, thr=0.):
    """tries of n acts one after the other; the first whose n-th act pays at least g is kept for good. With `look`: dropped after `look` acts if the last of them paid less than thr.
    Settles on the best way that was seen through once that promises more. Sees pay rounded to `grain`, as the optimum does; remembers only the last pay of the best."""
    C = cum(W, N); end = [see(at(r, n - 1), grain) for _, r in W]
    grp = {e: [k for k in range(len(W)) if end[k] == e] for e in set(end)}
    @lru_cache(None)
    def keep(t, e):
        s = sum(W[k][0] for k in grp[e]); return sum(W[k][0] * (C[k][n + t] - C[k][n]) for k in grp[e]) / s
    if True: C = cum(W, N + n)
    @lru_cache(None)
    def V(t, best):
        v0 = 0. if best is None else keep(t, best)
        if t < n: return v0
        v = 0.
        for k, (w, r) in enumerate(W):
            if look and see(at(r, look - 1), grain) < see(thr, grain): v += w * (C[k][look] + V(t - look, best)); continue
            if end[k] >= see(g, grain): v += w * C[k][t]; continue
            v += w * (C[k][n] + V(t - n, end[k] if best is None else max(best, end[k])))
        return max(v, v0)
    return V(N, None) / N

def law(W, N, L=20000, back=.5):
    w = np.array([a for a, _ in W]); J = max(len(r) for _, r in W); R = np.array([np.concatenate([r, np.full(J - len(r), r[-1])]) for _, r in W])
    dr = lambda: rng.choice(len(W), L, p=w / w.sum())
    k = dr(); j = np.zeros(L, int); bk = dr(); bj = np.zeros(L, int); bl = np.full(L, -1.); tot = np.zeros(L)
    for t in range(N):
        ret = (rng.random(L) < back) & (bl >= 0)
        x = R[bk, np.minimum(bj, J - 1)]; tot += np.where(ret, x, 0); bl = np.where(ret, np.maximum(bl, x), bl); bj += ret
        a = ~ret; drop = a & (rng.random(L) >= j / (j + 1)) & (j > 0); k = np.where(drop, dr(), k); j[drop] = 0
        x = R[k, np.minimum(j, J - 1)]; tot += np.where(a, x, 0); j += a; u = a & (x > bl); bk[u] = k[u]; bj[u] = j[u]; bl[u] = x[u]
    return tot.mean() / N

if __name__ == '__main__':
    sys.setrecursionlimit(10000)
    print("share of a life of pay 1. opt M: exact optimum keeping up to M unfinished ways. b: share of the life spent before it settles, in the mean")
    for shape, bad, grain in (('step', (0.,), .05), ('step', (0., .15, .3), .05), ('rise', (0., .15, .3), .05), ('rise', (0., .15, .3), 1e-7)):
        for N, taus, p in ((60, (4,), .1), (60, (2, 4, 6), .1), (60, (4, 8, 12), .1), (60, (2, 4, 6), .03), (100, (4, 6, 8), .03), (60, (4, 8, 12), .3)):
            W = world(p, shape, taus, bad); J = max(taus) + 2
            o = [optimum(W, N, M, grain) for M in (1, 2, 3)]
            T = {(m, n): tries(W, N, m, n, grain) for n in range(1, N + 1) for m in range(1, N // n + 1)}
            bt = max(T, key=T.get); hb = max((T[N // (2 * n), n], n) for n in range(1, N // 2 + 1))
            gs = (.35, .5, .9) if shape == 'step' else (.05, .1, .2, .35, .5, .9)
            S = max((seq(W, N, n, g, grain), n, g) for n in range(1, J) for g in gs)
            E = max((seq(W, N, n, g, grain, k, h), n, g, k, h) for n in range(2, J) for g in gs for k in range(1, n) for h in (.01, .03, .06, .1, .2, .35)) if shape == 'rise' else None
            top = max(o[2][0], o[0][0]); assert max(T.values()) <= top + 1e-4 and S[0] <= top + 1e-4 and (not E or E[0] <= top + 1e-4), (o, T[bt], S, E)
            print(f"{shape} bad {bad} seen to {grain} N={N} tau={taus} p={p}: opt {o[0][0]:.3f} {o[1][0]:.3f} {o[2][0]:.3f} b={o[2][1]:.2f} | tries best {T[bt]:.3f} m,n={bt} b={bt[0]*bt[1]/N:.2f} | half {hb[0]:.3f} n={hb[1]} | law {law(W, N):.3f}"
                  f" | keep the first that pays g {S[0]:.3f} n,g={S[1:]}" + (f" | with an early look {E[0]:.3f} n,g,look,thr={E[1:]}" if E else ""), flush=True)
