"""Does a birth claim about places never visited survive a fit on the places that were?

One place coordinate. Life is spent in [-1, 0]; pay there is 0. Birth claim k0: worth 1 near x = +1, never visited.
Fit = birth claim + least-change correction with a free level. Two critics: 12 smooth features (finite), and a
local field (Matern-3/2, range .3) whose features are never used up."""
import numpy as np

hope = lambda x: np.exp(-((x - 1) / .3) ** 2 / 2)
cen = np.linspace(-1.2, 1.2, 12)
fin = lambda x: np.exp(-((x[:, None] - cen) / .35) ** 2 / 2)
c = np.linalg.lstsq(fin(np.linspace(-1.2, 1.2, 400)), hope(np.linspace(-1.2, 1.2, 400)), rcond=None)[0]
k0 = lambda x: fin(x) @ c                       # the birth claim, stated inside the finite critic's own features
def mat(a, b):
    d = np.abs(a[:, None] - b) * 3 ** .5 / .3
    return (1 + d) * np.exp(-d)
z = np.array([1.]); rng = np.random.default_rng(0)
print(f"birth claim at the untried place {k0(z)[0]:.3f}, on lived places at most {abs(k0(np.linspace(-1, 0, 200))).max():.3f}")
for n in (3, 10, 30, 300, 3000):
    x = np.sort(rng.uniform(-1, 0, n)); y = -k0(x)             # pay 0 lived, so the correction must cancel k0 there
    X = fin(x); m = X.mean(0)
    w = np.linalg.pinv(X - m, rcond=1e-13) @ (y - y.mean())
    a = k0(z) + y.mean() + (fin(z) - m) @ w
    s = np.linalg.svd(X - m, compute_uv=False)
    one = np.ones(n); Ki = np.linalg.pinv(mat(x, x), rcond=1e-12); mu = one @ Ki @ y / (one @ Ki @ one)
    b = k0(z) + mu + mat(z, x) @ Ki @ (y - mu)
    # what an act taken from x=0 toward x=1 is claimed to gain
    print(f"rows {n:5d}: directions used {int((s > 1e-13 * s[0]).sum()):2d}/12 | claim left: finite critic {a[0]:7.4f}, local field {b[0]:7.4f}")
