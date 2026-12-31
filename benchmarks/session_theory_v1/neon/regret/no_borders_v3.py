"""One life with no task borders: a fast hidden part that drifts and a slow shared part.

y_t = x_t.(L g_t) + sqrt(r) noise, g_{t+1} = c g_t + sqrt(1-c^2) fresh, L (k x d) for life.
x_t ~ N(0, diag(s)), s_i ~ i^-a. c and r told; L and s not. One row at a time, nothing stored.
Belief: g ~ N(m, S) carried from row to row; L = M + E, E_i. ~ N(0, w_i Sig), as in
shared_plane_belief_v2.py. Row: S, m pass through the drift; variance of y = h'S h + r + v tr(Sig G),
h = M'x, v = sum w x^2, G = m m' + S after the row (4 passes); M, w, Sig by the same total-variance write.
Dropped: the correlation between g and E, which now lasts from row to row.
Compared, by squared error of the forecast of y_t (noise-free part) made before the row:
  told  - knows L, exact filter for g (the floor here);
  belief - the above;
  flat  - no shared part: exact filter on theta_t = L g_t itself as k drifting weights with prior
          (d/k) I per weight and the same c (the best for one who ignores that a plane is shared), k^2 memory.
Guess: belief comes down to told after order d k ln k / (1-c) rows or fewer; flat never does.

v3: v2's rule unchanged, asking whether spare columns (K > d) free the stuck lives of 552. Reason (555 and
PlaneSpare.lean): a second-order resting point of the mean objective with an unused column has no trap.
Prints median and worst life, and lives whose carried columns miss more than a tenth of the plane.
Guess: at c=0, d=1 a few of 40 lives stuck with K=1, none with K=2 or 4.
"""
import sys
import numpy as np

k, d, K, a, c, r = *map(int, sys.argv[1:4]), *map(float, sys.argv[4:7])
LIVES, ROWS = int(sys.argv[8]) if len(sys.argv) > 8 else 40, int(sys.argv[7])
rng = np.random.default_rng(1)
orth = lambda A: np.linalg.qr(A)[0]
T = lambda A: np.swapaxes(A, -1, -2)
tr = lambda A: np.trace(A, axis1=-2, axis2=-1)
s = np.arange(1, k + 1.0) ** -a
s *= k / s.sum()
U = orth(rng.standard_normal((LIVES, k, d)))
g = rng.standard_normal((LIVES, d))
M = orth(rng.standard_normal((LIVES, k, K))) * np.sqrt(K / k)
w, Sig = np.full((LIVES, k), (1 - K / k) / k), np.broadcast_to(np.eye(K), (LIVES, K, K)).copy()
eye = lambda n: np.broadcast_to(np.eye(n), (LIVES, n, n)).copy()
m, S, mt, St = np.zeros((LIVES, K)), eye(K), np.zeros((LIVES, d)), eye(d)
th, P = np.zeros((LIVES, k)), eye(k) * d / k
mv = lambda A, b: np.einsum("lij,lj->li", A, b)
dot = lambda p, q: (p * q).sum(-1)
out = lambda p, q: p[:, :, None] * q[:, None, :]
err, var = np.zeros((3, LIVES)), 0.
log, last, nxt = np.zeros(LIVES), None, 250
nll = lambda e, v: .5 * (np.log(v) + e * e / v)


def filt(m, S, h, y, r):
    Sh = mv(S, h)
    v = (dot(h, Sh) + r)[:, None]
    return m + Sh * (y[:, None] - dot(h, m)[:, None]) / v, S - out(Sh, Sh) / v[..., None]


for t in range(ROWS):
    x = rng.standard_normal((LIVES, k)) * np.sqrt(s)
    hU, h = np.einsum("lki,lk->li", U, x), np.einsum("lki,lk->li", M, x)
    aim = dot(hU, g)
    y = aim + np.sqrt(r) * rng.standard_normal(LIVES)
    err += np.stack([(dot(hU, mt) - aim) ** 2, (dot(h, m) - aim) ** 2, (dot(x, th) - aim) ** 2])
    var += (aim ** 2).mean()
    vb = dot(h, mv(S, h)) + dot(x * x, w) * tr(Sig @ (out(m, m) + S)) + r
    log += nll(y - dot(h, m), vb) - nll(y - dot(hU, mt), dot(hU, mv(St, hU)) + r)
    if t + 1 == nxt:
        if last is not None:
            g_ = (log - last) / np.log(2)
            miss = 1 - ((T(orth(M)) @ U) ** 2).sum((1, 2)) / d
            print(f"k={k} d={d} K={K} a={a:.0f} c={c} r={r} rows={nxt}: log excess {log.mean():.1f}+-"
                  f"{log.std()/LIVES**.5:.1f}; growth per ln n {g_.mean():.1f}+-{g_.std()/LIVES**.5:.1f} "
                  f"least {d*(k-d)/2:.0f}; median {np.median(log):.1f} worst {log.max():.1f}; stuck {(miss > .1).sum()} "
                  f"worst miss {miss.max():.4f}", flush=True)
        last, nxt = log.copy(), nxt * 2
    mt, St = filt(mt, St, hU, y, r)
    th, P = filt(th, P, x, y, r)
    v = dot(x * x, w)
    G = out(m, m) + S
    for _ in range(4):
        q = tr(Sig @ G)
        m1, S1 = filt(m, S, h, y, v * q + r)
        G = out(m1, m1) + S1
    V = 1 / (v * tr(Sig @ G) + r)
    step = out(w * x, mv(Sig, y[:, None] * m1 - mv(G, h)) * V[:, None])
    Sh, e = mv(S1, h), y - dot(h, m1)
    F = (e ** 2 + dot(h, Sh))[:, None, None] * G + 2 * out(Sh, Sh) - 2 * e[:, None, None] * (out(Sh, m1) + out(m1, Sh))
    SGS, SFS = Sig @ G @ Sig, Sig @ F @ Sig
    C = w[..., None, None] * Sig[:, None] + ((w * x) ** 2)[..., None, None] * (
        (V ** 2)[:, None, None] * SFS - V[:, None, None] * SGS)[:, None] - step[..., None] * step[..., None, :]
    M = M + step
    for _ in range(2):
        w = np.maximum((np.linalg.inv(Sig)[:, None] * C).sum((-1, -2)) / K, 1e-30)
        Sig = (C / w[..., None, None]).mean(1)
        e_, Q = np.linalg.eigh((Sig + T(Sig)) / 2)
        Sig = (Q * np.maximum(e_, 1e-12 * e_[:, -1:])[:, None]) @ T(Q)
    m, S = c * m1, c * c * S1 + (1 - c * c) * np.eye(K)
    mt, St = c * mt, c * c * St + (1 - c * c) * np.eye(d)
    th, P = c * th, c * c * P + (1 - c * c) * d / k * np.eye(k)
    g = c * g + np.sqrt(1 - c * c) * rng.standard_normal((LIVES, d))
