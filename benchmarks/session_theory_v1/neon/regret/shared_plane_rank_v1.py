"""Carrying K directions when only d are shared, d not told (follows shared_plane_honest_v2.py).

g ~ N(0, A) in the frame of V. 'learnt': A = later-half mean of the posterior second moment
m m' + S of past tasks (start I). 'flat': A = I times its mean trace, the cost of not learning it.
Write as before with this prior: V += X^+ (y m' - H (m m' + S)) / (|m|^2 + tr S), K+1 rows a task;
V made orthonormal by the nearest frame, so A keeps its meaning. D from misses as before.
Excess: squared miss on row d+1 from the first d rows, zero for a learner told the plane.
Guess: learnt weights of unused directions fall with D and the excess levels off; flat grows for ever.
"""
import sys
import numpy as np

k, d, K, how, LIVES = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], 50
MAX = int(8 * K * k * np.log(k))
rng = np.random.default_rng(1)
T = lambda A: np.swapaxes(A, -1, -2)


def frame(A):
    a, _, b = np.linalg.svd(A, full_matrices=False)
    return a @ b


U = frame(rng.standard_normal((LIVES, k, d)))
V = frame(rng.standard_normal((LIVES, k, K)))
cum = np.zeros((MAX + 1, LIVES))
cumA = np.zeros((MAX + 1, LIVES, K, K), np.float64)
eye = np.eye(K)
excess, worst = np.zeros(LIVES), 0.


def coef(X, y, D, A):
    H = X @ V * np.sqrt(1 - D)
    n = D * (y ** 2).mean(1, keepdims=True)
    G = A @ T(H) @ np.linalg.inv(H @ A @ T(H) + n * np.eye(X.shape[1]))   # prior form, A may be singular
    return H, A - G @ H @ A, G @ y


for t in range(MAX):
    X = rng.standard_normal((LIVES, K + 1, k))
    y = X @ (U @ rng.standard_normal((LIVES, d, 1)))
    h = t // 2
    D = (cum[t] - cum[h]) / (t - h) if t else np.ones(LIVES)
    D = np.clip(D, 1e-13, 1 - K / k)[:, None, None]
    A = (cumA[t] - cumA[h]) / (t - h) if t else np.broadcast_to(eye, (LIVES, K, K))
    if how == "flat":
        A = eye * np.trace(A, axis1=1, axis2=2)[:, None, None] / K
    _, _, m = coef(X[:, :d], y[:, :d], D, A)
    miss = (y[:, d] - (X[:, d:d + 1] @ V * np.sqrt(1 - D) @ m)[:, 0])[:, 0] ** 2
    excess += miss
    worst = max(worst, miss.max())
    off = np.linalg.qr(X @ V, mode="complete")[0][:, :, K:]
    cum[t + 1] = cum[t] + ((T(off) @ y) ** 2).sum((1, 2)) / (y ** 2).mean((1, 2))
    H, S, m = coef(X, y, D, A)
    M = m @ T(m) + S
    cumA[t + 1] = cumA[t] + M
    V = frame(V * np.sqrt(1 - D) + np.linalg.pinv(X) @ (y @ T(m) - H @ M)
              / np.trace(M, axis1=1, axis2=2)[:, None, None])
    if (t + 1) % (MAX // 6) == 0:
        w = np.median(np.linalg.eigvalsh(A)[:, ::-1], 0)
        left = d - ((T(V) @ U) ** 2).sum((1, 2))
        print(f"k={k} d={d} K={K} {how} tasks={t+1}: excess {excess.mean():.4g}+-{excess.std()/LIVES**.5:.2g} "
              f"worst {worst:.2g} left {np.median(left):.0e} max {left.max():.0e} weights "
              + " ".join(f"{q:.1g}" for q in w), flush=True)
