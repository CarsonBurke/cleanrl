"""One belief for several shared directions: how unsure it is about EACH direction. No noise.

y = X L g, g ~ N(0, I_K). Belief: L = M + E, rows of E independent N(0, Sig), Sig K x K.
Memory k K + K^2. Nothing else: no window, no reading, no rate. K may exceed the true d.
Task with rows X (R = K+1), W = (X X')^-1:
  g:   y | g ~ N(X M g, (g'Sig g) X X'); posterior N(m, S) with g'Sig g at its posterior mean q
       (fixed point, 4 passes);  G = m m' + S,  q = tr(Sig G).
  M:   given g, M += X^+ (y - X M g) g'Sig/q; averaged over g: X^+ (y m' - X M G) Sig / q.
  Sig: total variance = what is left when g is known, Sig - (R/k) Sig G Sig/q,
       plus the spread of the M step over the posterior of g, per input coordinate (Gaussian
       fourth moments, closed form).
Approximations: M and Sig kept as a matrix normal (each input coordinate alike), g'Sig g at its mean.
Start: M a random frame times sqrt(K/k), Sig the rest of a unit column (M = 0 would never move).
Compare shared_plane_honest_v2.py / shared_plane_rank_v1.py, same tasks and excess.
Guess: far fewer lives stuck than rank_v1, lower excess than misses at K = d.
"""
import sys
import numpy as np

k, d, K, LIVES = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), 100
MAX = int(12 * d * k * np.log(k))
rng = np.random.default_rng(1)
T = lambda A: np.swapaxes(A, -1, -2)
tr = lambda A: np.trace(A, axis1=1, axis2=2)[:, None, None]
orth = lambda A: np.linalg.qr(A)[0]
U = orth(rng.standard_normal((LIVES, k, d)))
M = orth(rng.standard_normal((LIVES, k, K))) * np.sqrt(K / k)
Sig = np.broadcast_to(np.eye(K) * (1 - K / k) / k, (LIVES, K, K)).copy()
excess, worst, hit = np.zeros(LIVES), 0., np.full(LIVES, np.inf)


def weights(X, y):
    H, C = X @ M, X @ T(X)
    q = tr(Sig)
    for _ in range(4):
        A = np.linalg.inv(H @ T(H) + q * C)
        m, S = T(H) @ A @ y, np.eye(K) - T(H) @ A @ H
        q = np.maximum(tr(Sig @ (m @ T(m) + S)), 1e-30)
    return H, C, m, S, q


for t in range(MAX):
    X = rng.standard_normal((LIVES, K + 1, k))
    y = X @ (U @ rng.standard_normal((LIVES, d, 1)))
    m = weights(X[:, :d], y[:, :d])[2]
    miss = (y[:, d:d + 1] - X[:, d:d + 1] @ M @ m)[:, 0, 0] ** 2
    excess += miss
    worst = max(worst, miss.max())
    H, C, m, S, q = weights(X, y)
    G, W = m @ T(m) + S, np.linalg.inv(C)
    e = y - H @ m
    A = y @ T(m) - H @ G
    step = T(X) @ W @ A @ Sig / q
    B, b, c = T(H) @ W @ H, T(H) @ W @ e, T(e) @ W @ e
    F = (c + tr(B @ S)) * G + 2 * S @ B @ S - 2 * (S @ b @ T(m) + m @ T(b) @ S)
    M = M + step
    Sig = Sig - (K + 1) / k * Sig @ G @ Sig / q + (Sig @ F @ Sig / q ** 2 - T(step) @ step) / k
    Sig = (Sig + T(Sig)) / 2
    w, Z = np.linalg.eigh(Sig)
    Sig = (Z * np.maximum(w, 1e-30)[:, None]) @ T(Z)
    if (t + 1) % (MAX // 6) == 0 or t % 10 == 0:
        P = orth(M)
        left = d - ((T(P) @ U) ** 2).sum((1, 2))
        hit = np.where((left < .01) & np.isinf(hit), t + 1, hit)
    if (t + 1) % (MAX // 6) == 0:
        sv = np.median(np.linalg.svd(M)[1], 0)
        print(f"k={k} d={d} K={K} tasks={t+1}: excess {excess.mean():.4g}+-{excess.std()/LIVES**.5:.2g} med "
              f"{np.median(excess):.4g} worst {worst:.2g}; left {np.median(left):.0e}, over .5 in {(left>.5).sum()}; "
              f"spread k tr Sig {np.median(k*tr(Sig)):.0e}; sizes " + " ".join(f"{q:.1g}" for q in sv)
              + f"; found by {np.quantile(hit, .5, method='nearest'):.0f}", flush=True)
