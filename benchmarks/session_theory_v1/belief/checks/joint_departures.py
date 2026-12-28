"""Departures priced together: pay rows y = g + h_i - gam h_{i+1} + K e_i th.

Omega is the covariance of all but th. Checks, by outright Gaussian conditioning:
1. one departure among j rows has variance 1/(Omega^-1)_kk; closed forms for two level laws;
2. g unknown without bound, h a walk with steps s^2: only contrasts of e teach,
   precision K^2 sum (e_i - mean e)^2 / s^2, so a constant shift teaches nothing;
3. a moved place can undo the news while the resting tape is the same.
"""
import numpy as np

s2, w = 0.7, 3.0


def omega(n, rho, w, s2, gam=1.0):
    """h_0 = 0 known, h_{i+1} = rho h_i + step."""
    H = np.zeros((n + 1, n))
    for i in range(1, n + 1):
        H[i] = rho * H[i - 1]
        H[i, i - 1] += 1
    L = H[:n] - gam * H[1:]
    return w * np.ones((n, n)) + s2 * L @ L.T


for j in (1, 2, 5, 40):
    walk = 1 / np.linalg.inv(omega(j, 1.0, w, s2))[-1, -1]
    assert np.isclose(walk, s2 + 1 / (1 / w + (j - 1) / s2))
    for rho in (0.0, 0.6, 0.95):
        first = 1 / np.linalg.inv(omega(j, rho, 0.0, s2))[0, 0]
        assert np.isclose(first, s2 / (1 + (j - 1) * (1 - rho) ** 2))
n = 30
total = sum(1 / (s2 * (1 + 1 / (j - 1))) for j in range(2, n + 1))
assert np.isclose(total, (n - np.sum(1 / np.arange(1, n + 1))) / s2)

e = np.random.default_rng(1).normal(size=n)
O = omega(n, 1.0, 1e7, s2)
print("contrasts", e @ np.linalg.solve(O, e), ((e - e.mean()) ** 2).sum() / s2,
      " constant shift", np.ones(n) @ np.linalg.solve(O, np.ones(n)))
assert np.isclose(e @ np.linalg.solve(O, e), ((e - e.mean()) ** 2).sum() / s2, rtol=1e-4)

a, K = 1e-3, 1.5
for lam in (0.0, 1.0):
    v = np.array([a, lam * a])
    info = v @ np.linalg.solve(np.array([[1.0, 1], [1, 2]]), v)
    net = info / (2 * (1 + info)) - K * a * a / 2
    print("moved place", lam, "net gain / a^2", net / a**2)
