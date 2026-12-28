"""Astra's two exact splits of what a life loses, and the matching floor, checked by exact sums on random bodies."""
import numpy as np
rng = np.random.default_rng(1); e1 = e2 = e3 = 0.
for _ in range(300):
    n, m, H = int(rng.integers(3, 6)), 3, int(rng.integers(3, 9)); i = np.arange(n)
    P = rng.dirichlet(np.ones(n)*.5, (m, n)); r = rng.normal(size=(m, n))
    Vs = [np.zeros(n)]; Qs = [None]
    for h in range(H): Qs.append(r+P@Vs[-1]); Vs.append(Qs[-1].max(0))
    Qh = [None]+[rng.normal(size=(m, n))*h for h in range(1, H+1)]          # any critic at all
    Vh = [np.zeros(n)]+[Qh[h].max(0)+rng.normal(size=n)*.3 for h in range(1, H+1)]  # its level need not be its best act
    T = [None]+[r+P@Vh[h-1] for h in range(1, H+1)]
    Tt = [None]+[t+rng.normal(size=(m, n)) for t in T[1:]]                   # any one-row read
    R = [None]+[Qh[h]-Tt[h] for h in range(1, H+1)]; L = [None]+[Tt[h]-T[h] for h in range(1, H+1)]
    best = [None]+[Qs[h].argmax(0) for h in range(1, H+1)]; act = [None]+[rng.integers(m, size=n) for _ in range(H)]
    g = lambda h, u: Vh[h]-Qh[h][u, i]; D = lambda h: Vh[h]-Vs[h]
    c = np.r_[0, rng.normal(size=H)]; cov = rng.random((H+1, n)) < .7
    # 1: one wrong turn, expanded along the best course until the edge of what is covered
    b, a = best[H], act[H]
    for x in range(n):
        v = g(H, a)[x]-g(H, b)[x]+R[H][a[x], x]-R[H][b[x], x]+L[H][a[x], x]-L[H][b[x], x]
        nu = P[a[x], x]-P[b[x], x]
        for j in range(H-1, 0, -1):
            u = best[j]; v += ((D(j)-c[j])*nu)[~cov[j]].sum()
            nu = nu*cov[j]; v += nu@(R[j][u, i]-(c[j]-c[j-1])+g(j, u)+L[j][u, i]); nu = nu@P[u, i]
        e1 = max(e1, abs(v-(Vs[H][x]-Qs[H][a[x], x])))
    # 2: whole life from the first wrong turn, one other landing only
    G = [np.zeros(n)]                                                         # true worth of the acts really taken
    S = [np.zeros(n)]                                                         # sum of (d+g) along the lived suffix
    for h in range(1, H+1):
        u = act[h]; G.append(r[u, i]+P[u, i]@G[-1])
        S.append(Vh[h]-r[u, i]-P[u, i]@Vh[h-1]+P[u, i]@S[-1])
    d = Qh[H][a, i]-r[a, i]-P[a, i]@Vh[H-1]
    v = g(H, a)-g(H, b)+d-R[H][b, i]-L[H][b, i]+P[a, i]@S[H-1]+P[b, i]@(Vs[H-1]-Vh[H-1])
    e2 = max(e2, abs(v-(Vs[H]-G[H])).max())
    dp, dm = rng.exponential(1, 2); u = np.linspace(0, 1, 200001)
    e3 = max(e3, abs(np.maximum(dp*(1-u), dm*u).min()-dp*dm/(dp+dm)))
print(f"split of one wrong turn {e1:.1e}; split of a whole life {e2:.1e}; floor on a grid {e3:.1e}")
