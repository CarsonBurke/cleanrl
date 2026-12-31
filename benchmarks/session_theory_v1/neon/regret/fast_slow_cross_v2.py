"""What does dropping the dependence between the fast and the slow belief cost? One shared line (d=1).

y_t = g_t x_t.l + sqrt(r) noise, g_{t+1} = c g_t + sqrt(1-c^2) fresh, |l| = 1 for life, x ~ N(0, I).
Belief: one Gaussian on (g, l), full covariance. Given g the row is linear in l, so the exact mean and
covariance of (g, x.l) after the row are 1-D integrals over g (grid); the rest of l follows by regression.
Two learners, same start, same rows, same exact moments, c and r told:
  joint   - keeps cov(g, l), k numbers;
  product - sets it to zero after every row. Nothing else differs.
Summed log-loss excess over a filter told l, at rows doubling; least growth per ln n, any learner: (k-1)/2.
v2: the honest start, mean zero (v1 broke the l -> -l symmetry with a random mean). Means then stay zero for
ever and what is learnt sits in the covariance; the line is read as its top eigenvector.
Guess: finds the line in every life (no v1-style stuck lives), but keeps paying a steady price per row,
since a Gaussian around zero cannot say "plus or minus l".
"""
import sys
import numpy as np

k, c, r, ROWS = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
LIVES, NAMES = 40, ("joint", "product")
rng = np.random.default_rng(1)
l = rng.standard_normal((LIVES, k))
l /= np.linalg.norm(l, axis=1, keepdims=True)
g = rng.standard_normal(LIVES)
start = rng.standard_normal((LIVES, k)) / np.sqrt(k)
mu = np.zeros((2, LIVES, k + 1))
P = np.zeros((2, LIVES, k + 1, k + 1))
P[..., 0, 0] = 1
P[..., range(1, k + 1), range(1, k + 1)] = 1 / k
mt, St = np.zeros(LIVES), np.ones(LIVES)
z = np.linspace(-8, 8, 321)
log, last, nxt = np.zeros((2, LIVES)), None, 250
nll = lambda e, v: .5 * (np.log(2 * np.pi * v) + e * e / v)

for t in range(ROWS):
    x = rng.standard_normal((LIVES, k))
    xl = (x * l).sum(1)
    y = g * xl + np.sqrt(r) * rng.standard_normal(LIVES)
    # joint law of (g, u = x.l) under each belief
    Pu = np.einsum("alij,lj->ali", P[..., 1:], x)
    mg, vg = mu[..., 0], P[..., 0, 0]
    a, b = np.einsum("alj,lj->al", mu[..., 1:], x), Pu[..., 0] / vg
    vu = np.einsum("alj,lj->al", Pu[..., 1:], x)
    s2 = np.maximum(vu - b * b * vg, 0)[..., None]
    dg = np.sqrt(vg)[..., None] * z
    G, A = mg[..., None] + dg, a[..., None] + b[..., None] * dg
    e, v = y[:, None] - G * A, G * G * s2 + r
    lw = -.5 * z * z - .5 * np.log(2 * np.pi) + np.log(z[1] - z[0]) - nll(e, v)
    top = lw.max(-1, keepdims=True)
    W = np.exp(lw - top)
    tot = W.sum(-1, keepdims=True)
    W /= tot
    vt = xl * xl * St + r
    log += -(top + np.log(tot))[..., 0] - nll(y - xl * mt, vt)
    # exact moments after the row
    ug, uv = A + G * s2 * e / v, s2 * r / v
    g1, u1 = (W * G).sum(-1), (W * ug).sum(-1)
    Dg, Du = G - g1[..., None], ug - u1[..., None]
    new = np.empty((2, LIVES, 2, 2))
    new[..., 0, 0] = (W * Dg * Dg).sum(-1)
    new[..., 0, 1] = new[..., 1, 0] = (W * Dg * Du).sum(-1)
    new[..., 1, 1] = (W * (Du * Du + uv)).sum(-1)
    old = np.stack([np.stack([vg, Pu[..., 0]], -1), np.stack([Pu[..., 0], vu], -1)], -2)
    B = np.stack([P[..., 0], Pu], -1) @ np.linalg.inv(old)
    mu = mu + np.einsum("alij,alj->ali", B, np.stack([g1 - mg, u1 - a], -1))
    P = P - B @ (old - new) @ np.swapaxes(B, -1, -2)
    P = (P + np.swapaxes(P, -1, -2)) / 2
    P[1, :, 0, 1:] = P[1, :, 1:, 0] = 0
    # drift
    mu[..., 0] *= c
    P[..., 0, :] *= c
    P[..., :, 0] *= c
    P[..., 0, 0] += 1 - c * c
    K = St * xl / vt
    mt, St = c * (mt + K * (y - xl * mt)), c * c * St * r / vt + 1 - c * c
    g = c * g + np.sqrt(1 - c * c) * rng.standard_normal(LIVES)
    if t + 1 == nxt:
        ev, Q = np.linalg.eigh(P[..., 1:, 1:])
        cos = np.abs((Q[..., -1] * l).sum(-1))
        for i, name in enumerate(NAMES):
            gr = np.zeros(LIVES) if last is None else (log[i] - last[i]) / (nxt / 2)
            print(f"k={k} c={c} r={r} rows={nxt} {name:7s} excess per row, last half {gr.mean():.4f}+-{gr.std()/LIVES**.5:.4f}; "
                  f"cos worst {cos[i].min():.4f} median {np.median(cos[i]):.4f}; top {ev[i, :, -1].mean():.3f} "
                  f"rest {ev[i, :, :-1].sum(-1).mean():.2e}; |mean| {np.abs(mu[i]).max():.1e}", flush=True)
        last, nxt = log.copy(), nxt * 2
