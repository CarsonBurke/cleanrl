"""The whole derivative of the one objective, from one real landing (ONE_LIFE_BOUNDED_LOSS.md).
theta ~ N(m,C) in 3D, two-number landing Y = f(a) + A(a)(theta-m) + noise; F any smooth function of
(a, Y, M, P). Mean of the one-row statistic against a finite difference of J(a) on common draws, and
against the statistic without its learning parts."""
import numpy as np
r = np.random.default_rng(0); n = 1_000_000; s2 = .09
m = np.array([.3, -.2, .5]); R = r.normal(size=(3, 3)); C = R @ R.T / 3 + .2 * np.eye(3); w = r.normal(size=3)
f = lambda a: np.array([np.sin(a), a * a / 2]); fd = lambda a: np.array([np.cos(a), a])
A = lambda a: np.array([[np.cos(a), np.sin(a), .5 * a], [a, 1., -np.sin(2 * a)]])
Ad = lambda a: np.array([[-np.sin(a), np.cos(a), .5], [1., 0., -2 * np.cos(2 * a)]])
G = np.array([[.5, .2, -.1], [.3, -.4, .6]])
def parts(a):
    S = A(a) @ C @ A(a).T + s2 * np.eye(2); K = C @ A(a).T @ np.linalg.inv(S); return S, K, K @ S @ K.T
def F(a, Y, M, P): return -a * a / 2 + np.cos(Y[:, 0]) + Y[:, 0] * Y[:, 1] / 3 + np.einsum("ni,ij,nj->n", Y, G, M) + np.sin(M @ w) + (M ** 2).sum(1) * np.trace(P) / 4 - w @ P @ w / 5
xi = r.normal(size=(n, 2))
def J(a): S, K, T = parts(a); e = xi @ np.linalg.cholesky(S).T; return F(a, f(a) + e, m + e @ K.T, C - T)
for a in (-.6, .4, 1.1):
    S, K, T = parts(a); h = 1e-5; Sd, Kd, Td = [(p - q) / (2 * h) for p, q in zip(parts(a + h), parts(a - h))]
    Sx = Ad(a) @ C @ A(a).T; assert np.allclose(Sd, Sx + Sx.T, atol=1e-8)
    e = xi @ np.linalg.cholesky(S).T; Y, M, P = f(a) + e, m + e @ K.T, C - T
    FY = np.stack([-np.sin(Y[:, 0]) + Y[:, 1] / 3, Y[:, 0] / 3], 1) + M @ G.T; FM = Y @ G + np.cos(M @ w)[:, None] * w + M * np.trace(P) / 2
    u = e @ np.linalg.inv(S) @ Sd / 2; near = -a + FY @ fd(a)
    learn = (u * FY).sum(1) + ((e @ Kd.T + u @ K.T) * FM).sum(1) - ((M ** 2).sum(1) * np.trace(Td) / 4 - w @ Td @ w / 5)
    d = .001; fin = (J(a + d) - J(a - d)) / (2 * d); q = near + learn; se = ((q - fin).std()) / n ** .5
    print(f"a {a:+.1f}: finite difference {fin.mean():+.4f}, one-row statistic {q.mean():+.4f} (difference {(q - fin).mean():+.4f} +- {se:.4f}); first two parts only {near.mean():+.4f}")
    assert abs((q - fin).mean()) < 4 * se + 1e-4
    lift = fd(a) + (M - m) @ Ad(a).T; write = e @ np.linalg.inv(S) @ Ad(a) @ (C - T)      # the referee's form
    q2 = -a + (lift * FY).sum(1) + (write * FM).sum(1) - ((M ** 2).sum(1) * np.trace(Td) / 4 - w @ Td @ w / 5); se = (q2 - fin).std() / n ** .5
    print(f"        second form {q2.mean():+.4f} (difference {(q2 - fin).mean():+.4f} +- {se:.4f}); spread {q.std():.2f} against {q2.std():.2f}"); assert abs((q2 - fin).mean()) < 4 * se + 1e-4
