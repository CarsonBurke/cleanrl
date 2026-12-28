"""What one past row still adds, carried along later readings as one direction d.

With the row the covariance is P, without it P + dd'. Claim: after each later linear
Gaussian reading the covariance without the row is again P+ + d+ d+', where
d+ = (d - K y)/sqrt(1 + y'S^+ y), or 0 if y = A d leaves the range of S.
Compared with conditioning both covariances outright, noiseless exact repeats included.
Also shows that the share credited to a row and what is lost without it differ.
"""
import numpy as np

rng = np.random.default_rng(1)


def pinv(S, floor=1e-8):
    """Inverse on the range of S. The cut is absolute: S = 0 leaves only rounding."""
    lam, U = np.linalg.eigh((S + S.T) / 2)
    keep = lam > floor
    return (U[:, keep] / lam[keep]) @ U[:, keep].T


def cond(P, A, R):
    S = A @ P @ A.T + R
    K = P @ A.T @ pinv(S)
    return P - K @ A @ P, S, K


def step(P, d, A, R):
    Pn, S, K = cond(P, A, R)
    y = A @ d
    Si = pinv(S)
    if np.linalg.norm(y - S @ Si @ y) > 1e-6:
        return Pn, np.zeros_like(d)
    return Pn, (d - K @ y) / np.sqrt(1 + y @ Si @ y)


worst = 0.0
for trial in range(300):
    n = 6
    L = rng.normal(size=(n, n))
    P0 = L @ L.T
    a = rng.normal(size=(1, n))
    noise = 0.0 if trial % 2 else 0.3
    P, S, _ = cond(P0, a, np.array([[noise]]))
    d = (P0 @ a.T)[:, 0] / np.sqrt(S[0, 0])
    Q = P0
    assert np.allclose(P + np.outer(d, d), Q)
    for t in range(5):
        k = rng.integers(1, 3)
        A = rng.normal(size=(k, n))
        R = np.eye(k) * rng.choice([0.0, 0.5])
        if trial % 3 == 0 and t == 2:  # the same row again
            A, R = a, np.array([[noise]])
        P, d = step(P, d, A, R)
        Q, _, _ = cond(Q, A, R)
        gap = np.abs(P + np.outer(d, d) - Q).max()
        assert np.isfinite(gap)
        worst = max(worst, gap)
print("carried direction against outright conditioning, worst gap", worst)

# the same exact fact told now and again one turn later, used only after that
P0 = np.eye(1)
a = np.ones((1, 1))
P, S, _ = cond(P0, a, np.zeros((1, 1)))
d = (P0 @ a.T)[:, 0] / np.sqrt(S[0, 0])
_, dn = step(P, d, a, np.zeros((1, 1)))
print("share of the first telling", float(d @ d), " lost without it", float(dn @ dn))
assert worst < 1e-6 and dn @ dn < 1e-12
