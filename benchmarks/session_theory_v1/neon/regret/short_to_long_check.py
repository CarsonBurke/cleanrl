"""Item 44 in numbers. Increments u_t = D_{t+1} - D_t = sum_i c_i x_i^t with x_i in [0, 1].
(a) Astra: a signed mixture is read at length H from u_0..u_j by a fixed combination, error <= 2 C H exp(-j^2/H); noise in the reads is multiplied.
(b) lead: a positive mixture has u falling and u_{t+1}/u_t rising, so from the last two increments alone
    D_{j+1} + sum of u_j r^i  <=  D_H  <=  D_{j+1} + (H-j-1) u_j,   r = u_j/u_{j-1}."""
import numpy as np
from numpy.polynomial import chebyshev as ch, polynomial as po
from scipy.stats import binom

rng = np.random.default_rng(0)


def combo(H, j):
    """coefficients on u_0..u_j that stand in for the sum over t < H of x^t"""
    c = np.zeros(j + 1)
    for t in range(H):
        for l in range(-min(j, t), min(j, t) + 1): c[abs(l)] += binom.pmf(t + l, 2 * t, .5)
    p, out = ch.cheb2poly(c), np.zeros(1)
    for a in p[::-1]: out = po.polyadd(po.polymul(out, [-1, 2]), [a])
    return np.pad(out, (0, j + 1 - len(out)))


for H, j in ((20, 4), (20, 8), (100, 10), (100, 16)):
    w, t, worst, x = combo(H, j), np.arange(H)[:, None], 0., np.linspace(0, 1, 2001)
    err = np.abs((x ** t).sum(0) - w @ x ** np.arange(j + 1)[:, None]).max()     # the worst signed mixture is a single rate
    print(f"H {H:3d} from {j+1:2d} short lengths: worst error {err:8.3g} C, bound {2*H*np.exp(-j*j/H):8.3g} C, noise multiplied by up to {np.abs(w).sum():.3g}")
broke, widths = 0, []
for trial in range(20000):
    H, j, m = 100, int(rng.integers(1, 10)), int(rng.integers(1, 6))
    x, c = 1 - 10 ** rng.uniform(-3, 0, m), rng.exponential(size=m)
    u = (c[:, None] * x[:, None] ** np.arange(H)).sum(0); D, r = np.r_[0, np.cumsum(u)], u[j] / u[j - 1]
    lo, hi = D[j + 1] + (u[j] * r ** np.arange(1, H - j)).sum(), D[j + 1] + (H - j - 1) * u[j]
    broke += lo > D[H] + 1e-9 or hi < D[H] - 1e-9; widths.append((lo / D[H], hi / D[H]))
w = np.array(widths); print(f"positive mixtures: 20000 cases, broken {broke}; floor/truth median {np.median(w[:,0]):.2f}, 5th pct {np.quantile(w[:,0],.05):.2f}; ceiling/truth median {np.median(w[:,1]):.2f}, 95th pct {np.quantile(w[:,1],.95):.2f}")
