"""Few rows against k unknowns: full belief, own-spread-only belief, and delta rules.

Fixed linear law y = w.x + noise, w ~ N(0, I), x ~ N(0, diag(s)), s_i ~ i^-a.
Prints the excess error at the next row over its value before any row.
The delta rule's rate is the best fixed one IN HINDSIGHT for each cell (favours it).
"""
import numpy as np

K, LIVES, ROWS = 100, 200, (10, 25, 50, 100, 200, 400)
RATES = np.array([.02, .05, .1, .2, .35, .5, .75, 1.0, 1.3])


def run(a, noise, rng):
    s = np.arange(1, K + 1.0) ** -a
    s /= s.sum()                       # signal variance one
    r = noise ** 2
    w = rng.standard_normal((LIVES, K))
    full, diag = np.zeros((LIVES, K)), np.zeros((LIVES, K))
    P = np.broadcast_to(np.eye(K), (LIVES, K, K)).copy()
    d = np.ones((LIVES, K))
    slope = np.zeros((len(RATES), LIVES, K))
    out = {}
    risk = lambda m: ((m - w) ** 2 * s).sum(-1).mean(-1)
    for n in range(1, max(ROWS) + 1):
        x = rng.standard_normal((LIVES, K)) * np.sqrt(s)
        y = (w * x).sum(1) + noise * rng.standard_normal(LIVES)
        g = np.einsum("lij,lj->li", P, x)
        v = (g * x).sum(1) + r + 1e-10
        full += g * ((y - (full * x).sum(1)) / v)[:, None]
        P -= g[:, :, None] * g[:, None, :] / v[:, None, None]
        g = d * x
        v = (g * x).sum(1) + r + 1e-10
        diag += g * ((y - (diag * x).sum(1)) / v)[:, None]
        d -= g * g / v[:, None]
        e = y - (slope * x).sum(-1)
        slope += RATES[:, None, None] * (e / ((x * x).sum(1) + r))[..., None] * x
        if n in ROWS:
            q = risk(slope)
            out[n] = risk(full), risk(diag), q.min(), RATES[q.argmin()]
    return out


rng = np.random.default_rng(1)
print(f"k={K} lives={LIVES}; columns: full belief, own spreads only, best delta rule (its rate)")
for a in (0., 1., 2.):
    for noise in (0., .1, 1.):
        for n, (f, g, q, c) in run(a, noise, rng).items():
            extra = f"  exact 1-n/k {max(0, 1-n/K):.3f} (1-1/k)^n {(1-1/K)**n:.3f}" if a == noise == 0 else ""
            print(f"a={a:.0f} noise={noise:.1f} n={n:3d}  {f:.4f}  {g:.4f}  {q:.4f} ({c}){extra}", flush=True)
