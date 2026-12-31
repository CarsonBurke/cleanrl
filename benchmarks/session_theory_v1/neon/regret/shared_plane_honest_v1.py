"""Honest write for d shared directions (follows shared_plane_check_v1.py). No noise.

Belief: true plane = V sqrt(1-D) + even spread off V of share D. Task y = X U g, d+1 rows.
Given g, the least change of V that fits the rows is X^+ (y - X V g) g'/|g|^2.
g is not known: average over its posterior given the rows and the belief,
  g ~ N(m, S), S = (I + H'H/n)^-1, H = X V sqrt(1-D), n = D d (what the spread adds to each y),
  V += X^+ (y m' - H (m m' + S)) / (|m|^2 + tr S), then make V orthonormal.
D -> 0: the full correction. D near 1: a small step along the mean slope.
D: 'told' uses the true leftover (mechanism test only). 'misses' reads it from the life: the squared
miss of the last row, forecast from the others, over its expected size at D=1; mean over the later
half of life (window chosen, as in 534).
Guess: told finds every plane in order d k ln k tasks; misses somewhat slower.
"""
import sys
import numpy as np

k, d, how, LIVES = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], 100
MAX = int(25 * d * k * np.log(k))
rng = np.random.default_rng(1)
orth = lambda A: np.linalg.qr(A)[0]
T = lambda A: np.swapaxes(A, -1, -2)
U = orth(rng.standard_normal((LIVES, k, d)))
V = orth(rng.standard_normal((LIVES, k, d)))
hit = np.full(LIVES, np.inf)
cum = np.zeros((MAX + 1, LIVES))
eye = np.eye(d)
excess = np.zeros(LIVES)


def coef(X, y, V, D):
    H = X @ V * np.sqrt(1 - D)
    S = np.linalg.inv(eye + T(H) @ H / (D * d))
    return H, S, S @ (T(H) @ y) / (D * d)


for t in range(MAX):
    X = rng.standard_normal((LIVES, d + 1, k))
    y = X @ (U @ rng.standard_normal((LIVES, d, 1)))
    left = d - ((T(V) @ U) ** 2).sum((1, 2))
    if how == "told":
        D = left / d
    else:
        D = (cum[t] - cum[t // 2]) / (t - t // 2) if t else np.ones(LIVES)
    D = np.clip(D, 1e-13, 1 - d / k)[:, None, None]
    # Forecast of the last row from the first d: the excess, and the reading.
    H, S, m = coef(X[:, :-1], y[:, :-1], V, D)
    h = X[:, -1:] @ V * np.sqrt(1 - D)
    miss = (y[:, -1:] - h @ m)[:, 0, 0] ** 2
    excess += miss
    H, S, m = coef(X, y, V, D)
    # Reading: what the rows' residual says D is, given the posterior of g (its expected square).
    res = ((y - H @ m) ** 2).sum((1, 2)) + np.trace(H @ S @ T(H), axis1=1, axis2=2)
    gg = (m ** 2).sum((1, 2)) + np.trace(S, axis1=1, axis2=2)
    cum[t + 1] = cum[t] + res / (gg * (d + 1))
    step = np.linalg.pinv(X) @ (y @ T(m) - H @ (m @ T(m) + S)) / gg[:, None, None]
    V = orth(V * np.sqrt(1 - D) + step)
    left = d - ((T(V) @ U) ** 2).sum((1, 2))
    hit = np.where((left < .01) & np.isinf(hit), t + 1, hit)
    if np.isfinite(hit).all():
        break
n = d * k * np.log(k)
q = np.quantile(hit, (.1, .5, .9, 1.), method="nearest")
print(f"k={k} d={d} {how}: not found {np.isinf(hit).sum()}/{LIVES} in {t+1}; tasks 10/50/90/100% {q}; "
      f"/(d k ln k) median {q[1]/n:.2f} worst {q[3]/n:.2f}; median left {np.median(left):.1e}; "
      f"excess median {np.median(excess):.0f} mean {excess.mean():.3g}", flush=True)
