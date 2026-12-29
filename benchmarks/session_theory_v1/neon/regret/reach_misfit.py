"""Exact sums for items 120-121: levels V with cov tau^2 rho^|i-j|, pay r_t = V_t - V_{t+1} + x_t g_t, x_t = +-1.

1. A wrong length costs at most cosh^2(k h) of the right one's risk (k = nu + d/2 = 1 here), at any life length,
   for fresh effects, one shared effect, and levels at places off the lived course.
2. The one-number filter's evidence equals the dense one.
3. Weights that read x_t g_t from the whole tape die off as lam^|k|, with
   lam + 1/lam = (q(1+rho^2) + 2Q)/(q rho + Q), Q = tau^2(1-rho^2).
"""
import numpy as np

rng = np.random.default_rng(1)


def joint(n, ell, q, shared, x, off):
    """Covariance of (targets, rows): targets are the effects, then levels at the off-course points."""
    pts = np.concatenate([np.arange(n + 1.0), off])
    K = np.exp(-np.abs(pts[:, None] - pts[None]) / ell)
    D = np.zeros((n, len(pts)))
    D[np.arange(n), np.arange(n)] = 1
    D[np.arange(n), np.arange(n) + 1] = -1
    G = np.full((1, 1), q) if shared else q * np.eye(n)
    X = x[:, None] if shared else np.diag(x)
    P = np.zeros((len(off), len(pts)))
    P[np.arange(len(off)), n + 1 + np.arange(len(off))] = 1
    Czr = np.vstack([G @ X.T, P @ K @ D.T])
    Czz = np.block([[G, np.zeros((len(G), len(off)))], [np.zeros((len(off), len(G))), P @ K @ P.T]])
    return Czz, Czr, D @ K @ D.T + X @ G @ X.T


print("largest risk(wrong)/risk(right) over targets, true lengths 2,10,50 and q .01,.1,1,10")
for f in (0.5, 2.0, 4.0):
    out = []
    for n in (10, 100, 400):
        x, off, worst = rng.choice([-1.0, 1.0], n), np.array([0.5, n / 2 + 0.3, n + 5.0]), 0
        for ell in (2.0, 10.0, 50.0):
            for q in (0.01, 0.1, 1.0, 10.0):
                for sh in (False, True):
                    Czz, C, S = joint(n, ell, q, sh, x, off)
                    _, Cw, Sw = joint(n, ell * f, q, sh, x, off)
                    L, Lw = np.linalg.solve(S, C.T).T, np.linalg.solve(Sw, Cw.T).T
                    right = np.diag(Czz - L @ C.T)
                    wrong = right + np.einsum("ij,jk,ik->i", Lw - L, S, Lw - L)
                    worst = max(worst, (wrong / right).max())
        out.append(worst)
    print(f"length x{f}: turns 10/100/400:", np.round(out, 3), "bound", round(np.cosh(np.log(f)) ** 2, 3))

n, ell, q = 200, 10.0, 0.3
rho = np.exp(-1 / ell)
Q = 1 - rho**2
x = rng.choice([-1.0, 1.0], n)
S = joint(n, ell, q, False, x, np.zeros(0))[2]
r = np.linalg.cholesky(S) @ rng.standard_normal(n)
m, P, ev = 0.0, 1.0, 0.0
for t in range(n):
    e, s, J = r[t] - (1 - rho) * m, (1 - rho) ** 2 * P + Q + q, rho * (1 - rho) * P - Q
    ev -= 0.5 * (np.log(2 * np.pi * s) + e * e / s)
    m, P = rho * m + J * e / s, rho**2 * P + Q - J * J / s
print("evidence filter/dense:", ev, -0.5 * (np.linalg.slogdet(2 * np.pi * S)[1] + r @ np.linalg.solve(S, r)))

for ell, q in ((10.0, 0.01), (10.0, 0.3), (10.0, 10.0), (50.0, 0.3)):
    rho = np.exp(-1 / ell)
    Q = 1 - rho**2
    b = (q * (1 + rho**2) + 2 * Q) / (q * rho + Q)
    lam = (b - np.sqrt(b * b - 4)) / 2
    n = 801
    W = q * np.linalg.inv(joint(n, ell, q, False, np.ones(n), np.zeros(0))[2])[n // 2, n // 2 :]
    print(f"l={ell} q={q}: rho {rho:.4f} lam {lam:.4f} measured {W[6] / W[5]:.4f} weights 0..3 {np.round(W[:4], 4)}")
