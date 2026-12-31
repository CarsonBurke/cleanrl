"""Moving costs certainty (563): a fixed-size record that knows WHERE its evidence was read. Same rows as reread_v1.

Belief on all weights: prior times one Gaussian factor (D, b) from the rows so far. A row read at c speaks through
the line f(c) + J(c)(theta - c). If the belief now sits at m, that line misses the net at m by
  e(c, m; x) = f(c; x) + J(c; x)(m - c) - f(m; x),
so as evidence about the present net the row's noise is r + e^2, not r. When a write moves m to m', the factor is
scaled by (r + e^2(c, m)) / (r + e^2(c, m')). No move, no loss; moving back returns it. c is the mean place of
reading, per weight, weighted by evidence: one more copy of the net. No rate, no threshold.
e^2 is the mean over outputs and over 200 fixed fresh inputs (this first test only: it asks if the principle works
before paying for a cheap estimate). Full 384 x 384 record, so also a test of the principle, not of cost.
Modes: moving (above), never (scale 1 = the plain carried belief).
Guess: moving ends 2 to 5 times lower in miss than never and claims within 3 times of the truth, still 10 times or
more above reading everything again (.0029 at r=.1, .00028 at r=.01).
"""
import sys
import numpy as np

r, life, mode = float(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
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
Xe = own.standard_normal((200, k))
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


gap = lambda c, t: ((line(c, t, Xe) - out(t, Xe)) ** 2).mean()
P, m, c = np.diag(1 / pr), th0.copy(), th0.copy()
D, b, seen = np.zeros((len(pr),) * 2), np.zeros(len(pr)), np.zeros(len(pr))
tot = part = 0.
prev, kept, marks = 0, 1., {500, 1500, 4500, 13500}
for t in range(1, ROWS + 1):
    x, y = X[t - 1:t], Y[t - 1]
    f, J = out(m, x)[0], jac(m, x)[0]
    miss = ((f - truth(x)[0]) ** 2).sum()
    tot, part = tot + miss, part + miss
    old = gap(c, m) if mode == "moving" else 0.
    D += J.T @ J / r
    b += J.T @ (y - f + J @ m) / r
    new = np.linalg.solve(np.diag(pr) + D, pr * th0 + b)
    if mode == "moving":
        # the present row is read at m, the rest at c: the move is charged to the record as a whole
        scale = (r + old) / (r + gap(c, new))
        D, b, seen, kept = D * scale, b * scale, seen * scale, kept * scale
        new = np.linalg.solve(np.diag(pr) + D, pr * th0 + b)
        j = (J ** 2).sum(0) / r * scale
        c = np.where(seen + j > 0, (seen * c + j * m) / np.maximum(seen + j, 1e-300), m)
        seen = seen + j
    m = new
    if t in marks:
        Jt = jac(m, Xt)
        said = np.einsum("noi,ij,noj->", Jt, np.linalg.inv(np.diag(pr) + D), Jt) / len(Xt)
        true = ((out(m, Xt) - truth(Xt)) ** 2).sum(-1).mean()
        print(f"r={r} life={life} {mode} rows={t}: now true {true:.5f} claimed {said:.5f}; mean since last mark "
              f"{part / (t - prev):.5f}; summed {tot:.0f}; first rows' weight {kept:.2e}; slope miss {gap(c, m):.1e}", flush=True)
        part, prev = 0., t
