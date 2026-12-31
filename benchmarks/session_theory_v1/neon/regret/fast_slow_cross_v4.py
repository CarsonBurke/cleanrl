"""What does dropping the dependence between the fast and the slow belief cost? One shared line (d=1).

y_t = g_t x_t.l + sqrt(r) noise, g_{t+1} = c g_t + sqrt(1-c^2) fresh, |l| = 1 for life, x ~ N(0, I).
Belief: one Gaussian on (g, l), full covariance. Given g the row is linear in l, so the exact mean and
covariance of (g, x.l) after the row are 1-D integrals over g (grid); the rest of l follows by regression.
Two learners, same start, same rows, same exact moments, c and r told:
  joint   - keeps cov(g, l), k numbers;
  product - sets it to zero after every row. Nothing else differs.
Summed log-loss excess over a filter told l, at rows doubling; least growth per ln n, any learner: (k-1)/2.
v4: the last difference between v1 and 546, the write. Third learner "average": g and l held independent, and
each written against the other's average evidence (alternating to a fixed point): l sees precision E[g^2]/r along x
and slope E[g] y / r; g sees precision E[(x.l)^2]/r and slope x.E[l] y / r. No sampling, no grid, full covariance.
Its forecast is the same exact 1-D integral as the others. 200 lives.
Guess: no stuck lives at any c, and a wrong length held as sure, as every independent write here.
"""
import sys
import numpy as np

k, c, r, ROWS = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
SHAPE, START = sys.argv[5:7]
LIVES, NAMES = 200, ("joint", "product", "average")
rng = np.random.default_rng(1)
l = rng.standard_normal((LIVES, k))
l /= np.linalg.norm(l, axis=1, keepdims=True)
g = rng.standard_normal(LIVES)
start = rng.standard_normal((LIVES, k)) / np.sqrt(k)
mu = np.zeros((3, LIVES, k + 1))
if START == "one":
    start /= np.linalg.norm(start, axis=1, keepdims=True)
mu[..., 1:] = start * (1 if START == "one" else np.sqrt(.5))
P = np.zeros((3, LIVES, k + 1, k + 1))
P[..., 0, 0] = 1
P[..., range(1, k + 1), range(1, k + 1)] = (1 - 1 / k) / k if START == "one" else .5 / k
mt, St = np.zeros(LIVES), np.ones(LIVES)
z = np.linspace(-8, 8, 321)
log, last, nxt = np.zeros((3, LIVES)), None, 250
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
    # the averaged write (learner 2), from the same prior
    m0, v0, l0, Px, sx = mg[2], vg[2], a[2], Pu[2, :, 1:], vu[2]
    ga, va = m0, v0
    for _ in range(30):
        w2 = (ga * ga + va) / r
        ua = l0 + sx * (ga * y / r - w2 * l0) / (1 + w2 * sx)
        q2 = (ua * ua + sx / (1 + w2 * sx)) / r
        va = 1 / (1 / v0 + q2)
        ga = va * (m0 / v0 + ua * y / r)
    w2 = (ga * ga + va) / r
    gain = ((ga * y / r - w2 * l0) / (1 + w2 * sx))[:, None]
    ml = mu[2, :, 1:] + Px * gain
    Pl = P[2, :, 1:, 1:] - Px[..., None] * Px[:, None] * (w2 / (1 + w2 * sx))[:, None, None]
    # exact moments after the row
    ug, uv = A + G * s2 * e / v, s2 * r / v
    g1, u1 = (W * G).sum(-1), (W * ug).sum(-1)
    Dg, Du = G - g1[..., None], ug - u1[..., None]
    new = np.empty((3, LIVES, 2, 2))
    new[..., 0, 0] = (W * Dg * Dg).sum(-1)
    new[..., 0, 1] = new[..., 1, 0] = (W * Dg * Du).sum(-1)
    new[..., 1, 1] = (W * (Du * Du + uv)).sum(-1)
    old = np.stack([np.stack([vg, Pu[..., 0]], -1), np.stack([Pu[..., 0], vu], -1)], -2)
    B = np.stack([P[..., 0], Pu], -1) @ np.linalg.inv(old)
    mu = mu + np.einsum("alij,alj->ali", B, np.stack([g1 - mg, u1 - a], -1))
    P = P - B @ (old - new) @ np.swapaxes(B, -1, -2)
    P = (P + np.swapaxes(P, -1, -2)) / 2
    P[1, :, 0, 1:] = P[1, :, 1:, 0] = 0
    mu[2, :, 0], mu[2, :, 1:], P[2, :, 0, 0], P[2, :, 1:, 1:] = ga, ml, va, Pl
    P[2, :, 0, 1:] = P[2, :, 1:, 0] = 0
    if SHAPE == "each":
        link = P[..., 1:, 0]
        tie = link[..., None] * link[..., None, :] / P[..., 0, 0][..., None, None]
        P[..., 1:, 1:] = tie + (P[..., 1:, 1:] - tie) * np.eye(k)
    # drift
    mu[..., 0] *= c
    P[..., 0, :] *= c
    P[..., :, 0] *= c
    P[..., 0, 0] += 1 - c * c
    K = St * xl / vt
    mt, St = c * (mt + K * (y - xl * mt)), c * c * St * r / vt + 1 - c * c
    g = c * g + np.sqrt(1 - c * c) * rng.standard_normal(LIVES)
    if t + 1 == nxt:
        cos = np.abs((mu[..., 1:] * l).sum(-1)) / np.linalg.norm(mu[..., 1:], axis=-1)
        true = ((mu[..., 1:] * np.sign((mu[..., 1:] * l).sum(-1))[..., None] - l) ** 2).sum(-1)
        said = np.trace(P[..., 1:, 1:], axis1=-2, axis2=-1)
        for i, name in enumerate(NAMES):
            gr = np.zeros(LIVES) if last is None else (log[i] - last[i]) / np.log(2)
            print(f"{SHAPE} {START} k={k} c={c} r={r} rows={nxt} {name:7s} log excess mean {log[i].mean():.1f}+-{log[i].std()/LIVES**.5:.1f} "
                  f"median {np.median(log[i]):.1f} worst {log[i].max():.1f}; per ln n {gr.mean():.1f}+-{gr.std()/LIVES**.5:.1f} "
                  f"least {(k-1)/2}; stuck {(cos[i] < .9).sum()} worst cos {cos[i].min():.4f}; error true {true[i].mean():.2e} said {said[i].mean():.2e}", flush=True)
        last, nxt = log.copy(), nxt * 2
