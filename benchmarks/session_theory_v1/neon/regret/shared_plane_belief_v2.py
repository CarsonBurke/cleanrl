"""The belief of shared_plane_belief_v1.py with uneven inputs and noisy targets.

y = X L g + sqrt(r) noise, g ~ N(0, I_K), rows x ~ N(0, diag(s)), s_i ~ i^-a (NOT told; r is told).
Belief: L = M + E, E_i. independent N(0, w_i Sig): per input (w, k numbers) and per direction
(Sig, K x K). Memory k K + k + K^2. No window, no rate, no reading.
Task, V = (q X diag(w) X' + r I)^-1, q = tr(Sig G) at the posterior N(m, S) of g, G = m m' + S:
  M   += diag(w) X' V (y m' - X M G) Sig
  C_i  = w_i Sig - w_i^2 (X'V X)_ii Sig G Sig + spread over g of the step of row i   (exact 4th moments)
  then the nearest w_i Sig to all C_i in relative entropy (two alternating passes).
'one' keeps w equal (v1's belief) for comparison.
Excess: squared miss on row d+1 from the first d rows, minus that of a learner told the plane.
Guess: 'one' falsely sure at a = 2; 'each' levels off everywhere, noise included.
"""
import sys
import numpy as np

k, d, K, a, r, how = *map(int, sys.argv[1:4]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
LIVES, MAX = 60, int(12 * d * k * np.log(k))
rng = np.random.default_rng(1)
T = lambda A: np.swapaxes(A, -1, -2)
tr = lambda A: np.trace(A, axis1=-2, axis2=-1)
orth = lambda A: np.linalg.qr(A)[0]
s = np.arange(1, k + 1.0) ** -a
s *= k / s.sum()
U = orth(rng.standard_normal((LIVES, k, d)))
M = orth(rng.standard_normal((LIVES, k, K))) * np.sqrt(K / k)
Sig = np.broadcast_to(np.eye(K), (LIVES, K, K)).copy()
w = np.full((LIVES, k), (1 - K / k) / k)
excess, worst = np.zeros(LIVES), 0.


def weights(X, y):
    H, C = X @ M, (X * w[:, None]) @ T(X)
    q, I = tr(Sig)[:, None, None], np.eye(X.shape[1])
    for _ in range(4):
        A = np.linalg.inv(H @ T(H) + q * C + r * I)
        m, S = T(H) @ A @ y, np.eye(K) - T(H) @ A @ H
        q = np.maximum(tr(Sig @ (m @ T(m) + S)), 1e-30)[:, None, None]
    return H, np.linalg.inv(q * C + r * I), m, S


for t in range(MAX):
    X = rng.standard_normal((LIVES, K + 1, k)) * np.sqrt(s)
    XU = X @ U
    clean = XU @ rng.standard_normal((LIVES, d, 1))
    y = clean + np.sqrt(r) * rng.standard_normal(clean.shape)
    m = weights(X[:, :d], y[:, :d])[2]
    aim = clean[:, d, 0]
    miss = (aim - (X[:, d:d + 1] @ M @ m)[:, 0, 0]) ** 2
    Z = XU[:, :d]
    told = (XU[:, d:d + 1] @ T(Z) @ np.linalg.solve(Z @ T(Z) + r * np.eye(d), y[:, :d]))[:, 0, 0] if r else aim
    gain = miss - (aim - told) ** 2
    excess += gain
    worst = max(worst, gain.max())
    H, V, m, S = weights(X, y)
    G = m @ T(m) + S
    u = V @ X                                              # columns u_i
    step = w[..., None] * (T(u) @ (y @ T(m) - H @ G)) @ Sig
    h, c = T(u) @ H, (T(u) @ (y - H @ m))[..., 0]          # rows h_i, scalars c_i
    hS, mm = h @ S, m[:, None, :, 0]
    cross = hS[..., None] * mm[:, :, None, :]
    F = (c ** 2 + (hS * h).sum(-1))[..., None, None] * G[:, None] + 2 * hS[..., None] * hS[..., None, :] \
        - 2 * c[..., None, None] * (cross + T(cross))
    Sg = Sig[:, None]
    lost = ((u * X).sum(1) * w ** 2)[..., None, None] * (Sig @ G @ Sig)[:, None]
    C = w[..., None, None] * Sg - lost + (w ** 2)[..., None, None] * (Sg @ F @ Sg) - step[..., None] * step[..., None, :]
    M = M + step
    if how == "one":
        Sig = C.mean(1) / w[:, :1, None]
    else:
        for _ in range(2):
            w = np.maximum((np.linalg.inv(Sig)[:, None] * C).sum((-1, -2)) / K, 1e-30)
            Sig = (C / w[..., None, None]).mean(1)
            e, Q = np.linalg.eigh((Sig + T(Sig)) / 2)
            Sig = (Q * np.maximum(e, 1e-12 * e[:, -1:])[:, None]) @ T(Q)
    e, Q = np.linalg.eigh((Sig + T(Sig)) / 2)
    Sig = (Q * np.maximum(e, 1e-12 * np.maximum(e[:, -1:], 1e-15))[:, None]) @ T(Q)
    if (t + 1) % (MAX // 6) == 0:
        Us = np.sqrt(s)[:, None] * U                       # plane as the inputs see it
        P = orth(np.sqrt(s)[:, None] * M)
        left = (Us ** 2).sum((1, 2)) - ((T(P) @ Us) ** 2).sum((1, 2))
        print(f"k={k} d={d} K={K} a={a:.0f} r={r} {how} tasks={t+1}: excess {excess.mean():.4g}+-"
              f"{excess.std()/LIVES**.5:.2g} med {np.median(excess):.4g} worst {worst:.2g}; left {np.median(left):.0e} "
              f"max {left.max():.0e}; believed {np.median((w*s).sum(1)*tr(Sig)):.0e}", flush=True)
