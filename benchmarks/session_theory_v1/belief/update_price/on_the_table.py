"""Gain already on the table against gain opened by one more row (Astra's identity), exact sums.

Worth of a change d: g'd - d'Hd/2, with (g, H) unknown and Y the next row, on finite laws.  For ANY
write U(Y): E gain = m'K^-1 m/2 + N - E|U - d_Y|^2_{K_Y}/2, N = E|E[g - H d0 | Y]|^2_{K_Y^-1}/2.
"""
import numpy as np

rng = np.random.default_rng(1)
worst = 0.
for _ in range(500):
    n, ny, k = 3, 4, 12
    g = rng.normal(size=(k, n))
    A = rng.normal(size=(k, n, n))
    H = A @ A.transpose(0, 2, 1) + .3 * np.eye(n)
    p = rng.dirichlet(np.ones(k * ny)).reshape(k, ny)          # joint law of body and row
    m, K = np.einsum("ky,ki->i", p, g), np.einsum("ky,kij->ij", p, H)
    d0 = np.linalg.solve(K, m)
    U = rng.normal(size=(ny, n))                               # any write at all
    gain = sum(p[i, y] * (g[i] @ U[y] - U[y] @ H[i] @ U[y] / 2) for i in range(k) for y in range(ny))
    N = miss = 0.
    for y in range(ny):
        q = p[:, y] / p[:, y].sum()
        mY, KY = q @ g, np.einsum("k,kij->ij", q, H)
        news = mY - KY @ d0
        N += p[:, y].sum() * news @ np.linalg.solve(KY, news) / 2
        e = U[y] - np.linalg.solve(KY, mY)
        miss += p[:, y].sum() * e @ KY @ e / 2
    worst = max(worst, abs(gain - (m @ d0 / 2 + N - miss)))
print(f"500 random laws, arbitrary writes: largest gap {worst:.1e}")
assert worst < 1e-9
