"""More exact rows, a worse claim and a smaller stated width. m places in a ring.

Either act moves on one place. The told way takes B, worth H_i; the lived walk took A,
worth H_i + Z_i. Rows y_i = H_i - gam H_{i+1} + Z_i, exact. Truth H = 0, Z = delta.
Belief: all H_i, Z_i independent, sds s and tau. Claim: mean of H, times (1 - gam) a turn.
Then: adding one U to every H and -(1 - gam)U to every Z changes no row.
"""
import numpy as np

m, gam, s, tau, delta = 60, 0.99, 10.0, 0.05, 0.1
L = np.zeros((m, 2 * m))
for i in range(m):
    L[i, i] += 1
    L[i, (i + 1) % m] -= gam
    L[i, m + i] = 1
P = np.diag(np.r_[np.full(m, s**2), np.full(m, tau**2)])
a = np.r_[np.full(m, 1 / m), np.zeros(m)]
truth = np.r_[np.zeros(m), np.full(m, delta)]
means, sds = [], []
for n in range(1, m + 1):
    X = L[:n]
    lam = np.linalg.solve(X @ P @ X.T, X @ P @ a)
    means.append(lam @ X @ truth)
    sds.append(np.sqrt(a @ P @ a - lam @ X @ P @ a))
means, sds = (1 - gam) * np.array(means), (1 - gam) * np.array(sds)
for n in (1, 10, 30, 59, 60):
    print(f"{n:3d} rows: claim a turn {means[n-1]:+.4f} (true 0)  own sd {sds[n-1]:.5f}")
assert (np.diff(np.abs(means)) > 0).all() and (np.diff(sds) < 0).all()
d = (1 - gam) ** 2 * s**2 + tau**2
assert np.isclose(means[-1], (1 - gam) ** 2 * s**2 * delta / d)
assert np.isclose(sds[-1], (1 - gam) * s * tau / np.sqrt(m * d))
null = np.r_[np.ones(m), np.full(m, -(1 - gam))]
print("unseen direction, largest change of any row", np.abs(L @ null).max(), " change of the claim a turn", (1 - gam) * a @ null)
