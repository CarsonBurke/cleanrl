"""Slope error of a held way from one-turn misses, exactly, on random bodies with n places.
u - uhat = d_a[(r - rhat) + (P_a - Phat_a) h] + sum_j nu_j eps_{i+j},  eps = r_p + P_p h' - h,  nu_j = (d_a P_a) P_p^{j-1}.
And x+ = rho x + a, where an error in rho costs order k^2."""
import numpy as np
r = np.random.default_rng(1); gap = 0.
for _ in range(300):
    n, H = r.integers(3, 9), r.integers(2, 12)
    Pp, rp = r.dirichlet(np.full(n, .4), n), r.normal(size=n)
    dP = r.normal(size=n); dP -= dP.mean(); dPh = dP + (lambda z: z - z.mean())(r.normal(size=n) * .3)
    dr, drh = r.normal(size=2)
    U, h = np.zeros((H + 1, n)), np.r_[r.normal(size=(H, n)), np.zeros((1, n))]
    for j in range(H - 1, -1, -1): U[j] = rp + Pp @ U[j + 1]
    u, uh = dr + dP @ U[1], drh + dPh @ h[1]
    nu, tot = dP.copy(), (dr - drh) + (dP - dPh) @ h[1]
    for j in range(1, H): tot += nu @ (rp + Pp @ h[j + 1] - h[j]); nu = nu @ Pp
    gap = max(gap, abs(u - uh - tot))
print('identity gap', gap); assert gap < 1e-10
for k in (10, 100): rho = 1 - 1 / k; d = 1e-6; print('memory', k, 'slope 1/(1-rho)', round(1 / (1 - rho)), 'change per unit error of rho', round((1 / (1 - rho - d) - 1 / (1 - rho)) / d))
