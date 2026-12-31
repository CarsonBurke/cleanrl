"""Is stale evidence why the full belief of settle_full_v1 is sure while wrong? Diagnosis only: it stores every row.

Same world, prior and start. At each mark all rows so far are read again at the current mean until it settles
(damped Gauss-Newton on the exact log posterior), then the Gaussian there is taken. Fresh rows score the true miss
of the noise-free output against the claimed one. If stale evidence is the cause: true near claimed, both small.
If this too is sure and wrong, the cause is a bad peak of the posterior, and no bookkeeping of old rows cures it.
Guess: true within 2 times of claimed at 4,500 and 13,500 rows in most lives.
"""
import sys
import numpy as np

r, life = float(sys.argv[1]), int(sys.argv[2])
LIVES, k, h, o, ROWS = 20, 20, 16, 4, 13500
rng = np.random.default_rng(1)
B, A = rng.standard_normal((LIVES, h, k)) / np.sqrt(k) * 1.5, rng.standard_normal((LIVES, o, h)) / np.sqrt(h)
v1, v2 = 1.5 ** 2 / k, 1 / h
B0, A0 = rng.standard_normal((LIVES, h, k)) * np.sqrt(v1 / 2), rng.standard_normal((LIVES, o, h)) * np.sqrt(v2 / 2)
B, A, n1 = B[life], A[life], h * k
th0 = np.concatenate([B0[life].ravel(), A0[life].ravel()])
pr = 1 / np.concatenate([np.full(n1, v1 / 2), np.full(o * h, v2 / 2)])
own = np.random.default_rng([1, life])
truth = lambda x: np.tanh(x @ B.T) @ A.T
X = own.standard_normal((ROWS, k))
Y = truth(X) + np.sqrt(r) * own.standard_normal((ROWS, o))
Xt = own.standard_normal((2000, k))
out = lambda t, x: np.tanh(x @ t[:n1].reshape(h, k).T) @ t[n1:].reshape(o, h).T


def jac(t, x):
    W1, W2 = t[:n1].reshape(h, k), t[n1:].reshape(o, h)
    a = np.tanh(x @ W1.T)
    J1 = ((1 - a * a)[:, None] * W2)[..., None] * x[:, None, None]
    return np.concatenate([J1.reshape(len(x), o, n1), (np.eye(o)[None, :, :, None] * a[:, None, None]).reshape(len(x), o, -1)], 2)


def normal(t, n):
    H, g = np.diag(pr).copy(), -pr * (t - th0)
    for i in range(0, n, 1500):
        J = jac(t, X[i:min(i + 1500, n)]).reshape(-1, len(t))
        H += J.T @ J / r
        g += J.T @ (Y[i:min(i + 1500, n)] - out(t, X[i:min(i + 1500, n)])).ravel() / r
    return H, g


loss = lambda t, n: ((Y[:n] - out(t, X[:n])) ** 2).sum() / (2 * r) + (pr * (t - th0) ** 2).sum() / 2
t = th0
for n in (500, 1500, 4500, 13500):
    lam, L, used = 1e-2, loss(t, n), 0
    for it in range(60):
        H, g = normal(t, n)
        used += 1
        while True:
            c = t + np.linalg.solve(H + lam * np.diag(np.diag(H)), g)
            Lc = loss(c, n)
            if Lc < L or lam > 1e8:
                break
            lam *= 5
        gain, t, L, lam = L - Lc, c, Lc, lam / 5
        if gain < .01:
            break
    H, _ = normal(t, n)
    Jt = jac(t, Xt)
    said = np.einsum("noi,ij,noj->", Jt, np.linalg.inv(H), Jt) / len(Xt)
    true = ((out(t, Xt) - truth(Xt)) ** 2).sum(-1).mean()
    fit = ((Y[:n] - out(t, X[:n])) ** 2).mean() / r
    print(f"r={r} life={life} rows={n}: true {true:.5f} claimed {said:.5f} ratio {true / said:.2f}; "
          f"misses on seen rows / noise {fit:.3f}; readings {used}", flush=True)
