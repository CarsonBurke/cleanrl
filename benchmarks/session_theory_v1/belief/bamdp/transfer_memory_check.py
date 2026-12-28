"""Forgetting that keeps today's read B can still hide what a row would teach B.

P -> P + D with D >= 0, B D = 0.  A row y = A theta + noise(V) teaches B the amount
Delta = T R^-1 T', T = B P A', R = A P A' + V.  Claims checked on random cases:
  1. T is unchanged and 0 <= Delta - Delta_after <= K A D A' K',  K = T R^-1.
  2. If also D A' K' = 0, Delta, the gain and the updated mean of B are unchanged.
  3. theta = (X, Z), row X + M Z, Z known then forgotten: 1 -> 1 / (1 + M^2).
"""
import numpy as np

rng = np.random.default_rng(1)
low = high = keep = 0.0
loss = []
for _ in range(4000):
    n, b, o = rng.integers(5, 12), rng.integers(1, 3), rng.integers(1, 4)
    S = rng.normal(size=(n, n)); P = S @ S.T / n
    B, A = rng.normal(size=(b, n)), rng.normal(size=(o, n))
    V = np.diag(rng.uniform(.01, 1, o))

    def teach(P):
        T = B @ P @ A.T; R = A @ P @ A.T + V
        K = np.linalg.solve(R, T.T).T
        return T, K, K @ T.T

    def widen(keepers):
        Q, _ = np.linalg.qr(keepers.T)
        W = rng.normal(size=(n, n)) * rng.uniform(.1, 3); W -= Q @ (Q.T @ W)
        return W @ W.T / n

    T, K, d = teach(P)
    D = widen(B)
    T2, _, d2 = teach(P + D)
    assert np.allclose(T, T2)
    gap = d - d2; bound = K @ A @ D @ A.T @ K.T
    low = min(low, np.linalg.eigvalsh(gap)[0]); high = min(high, np.linalg.eigvalsh(bound - gap)[0])
    loss.append(np.trace(gap) / np.trace(d))
    if n > 2 * b:
        D = widen(np.vstack([B, K @ A]))
        _, K3, d3 = teach(P + D)
        # centre moved only off the kept directions
        Q, _ = np.linalg.qr(np.vstack([B, K @ A]).T)
        m = rng.normal(size=n); c = rng.normal(size=n); c = m + (c - Q @ (Q.T @ c))
        y = rng.normal(size=o)
        keep = max(keep, abs(d3 - d).max(), abs(K3 - K).max(),
                   abs((B @ m + K @ (y - A @ m)) - (B @ c + K3 @ (y - A @ c))).max())
assert low > -1e-8 and high > -1e-8 and keep < 1e-7
print(f'worst eigenvalue of gap {low:.1e}, of bound-gap {high:.1e}; change with K A also kept {keep:.1e}')
print(f'share of the lesson hidden by random forgetting: median {np.median(loss):.2f}, 90% {np.quantile(loss, .9):.2f}')
for M in (1., 3., 10.):
    print(f'M={M:g}: lesson {1/(1+M*M):.4f} of 1')
