"""The past, read through the present net. Same rows as reread_v1 and moving_costs_v1.

What n past rows say about theta is sum |y - f(theta; x)|^2 / 2r. If the belief's mean m already says what they said,
that is n E_x |f(m; x) - f(theta; x)|^2 / 2r plus a constant, whose curvature is n E_x[J(m)'J(m)] / r with J taken
NOW, never the sum of slopes taken at old places. So the record is m, the count n and the law of the inputs; nothing
read at an old place is kept. A row then moves m by (prior + n E_x[J'J] / r)^-1 J'(y - f) / r.
Known: this is on-line natural gradient with gain 1/n, efficient once near the truth (Amari 1998). What it drops: it
trusts m to be a fair account of the past, also early, when m is not.
E_x is over 400 fixed fresh inputs, renewed in the slopes every 10 rows (this test only: principle, not cost).
Guess: true miss within 3 times of reading everything again at 13,500 rows (.0029 at r=.1, .00028 at r=.01),
claimed within 2 times of true; worse than the carried belief before 500 rows.
"""
import sys
import numpy as np

r, life, mode = float(sys.argv[1]), int(sys.argv[2]), "present"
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
Xe = own.standard_normal((400, k))
out = lambda t, x: np.tanh(x @ t[:n1].reshape(h, k).T) @ t[n1:].reshape(o, h).T


def jac(t, x):
    W1, W2 = t[:n1].reshape(h, k), t[n1:].reshape(o, h)
    a = np.tanh(x @ W1.T)
    J1 = ((1 - a * a)[:, None] * W2)[..., None] * x[:, None, None]
    return np.concatenate([J1.reshape(len(x), o, n1), (np.eye(o)[None, :, :, None] * a[:, None, None]).reshape(len(x), o, -1)], 2)


def line(c, t, x):  # f(c) + J(c)(t - c), without building J
    W1, W2, D1, D2 = c[:n1].reshape(h, k), c[n1:].reshape(o, h), (t - c)[:n1].reshape(h, k), (t - c)[n1:].reshape(o, h)
    a = np.tanh(x @ W1.T)
    return a @ (W2 + D2).T + ((1 - a * a) * (x @ D1.T)) @ W2.T


m, tot, part, prev = th0.copy(), 0., 0., 0
for t in range(1, ROWS + 1):
    x, y = X[t - 1:t], Y[t - 1]
    if t % 10 == 1 or t < 100:
        Je = jac(m, Xe).reshape(-1, len(m))
        F = Je.T @ Je / (len(Xe) * r)
        P = np.linalg.inv(np.diag(pr) + (t + 4 * (t >= 100)) * F)
    f, J = out(m, x)[0], jac(m, x)[0]
    miss = ((f - truth(x)[0]) ** 2).sum()
    tot, part = tot + miss, part + miss
    m = m + P @ (J.T @ (y - f)) / r
    if t in (500, 1500, 4500, 13500):
        Jt = jac(m, Xt)
        said = np.einsum("noi,ij,noj->", Jt, P, Jt) / len(Xt)
        true = ((out(m, Xt) - truth(Xt)) ** 2).sum(-1).mean()
        print(f"r={r} life={life} {mode} rows={t}: now true {true:.5f} claimed {said:.5f}; mean since last mark "
              f"{part / (t - prev):.5f}; summed {tot:.0f}", flush=True)
        part, prev = 0., t
