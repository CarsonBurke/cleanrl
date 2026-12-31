"""Honest write for d shared directions (follows shared_plane_check_v1.py). No noise.

Belief: true plane = V sqrt(1-D) + even spread off V of share D. Task y = X U g, d+1 rows.
Given g, the least change of V that fits the rows is X^+ (y - X V g) g'/|g|^2.
g is not known: average over its posterior given the rows and the belief,
  g ~ N(m, S), S = (I + H'H/n)^-1, H = X V sqrt(1-D), n = D |y|^2/rows (what the spread adds to each
  y; |y|^2/rows stands for |g|^2. v1 used its mean d and stalled at d = 1),
  V += X^+ (y m' - H (m m' + S)) / (|m|^2 + tr S), then make V orthonormal.
D -> 0: the full correction. D near 1: a small step along the mean slope.
D: 'told' uses the true leftover (mechanism test only). 'misses' reads it from the life:
the part of y that NO task weights inside the plane can explain, |y off span(X V)|^2 (one number for
d+1 rows, mean D |g|^2 whatever D is believed), over |y|^2/rows; mean over the later half of life
(window chosen, as in 534). Two earlier readings failed by confirming themselves: v1's held the
belief's own expected error; D miss^2/(predicted variance) used a forecast that D itself made bad
(k=20, d=1, 2, 4: not found in 100, 100, 79 of 100 lives).
Guess: told finds every plane in order d k ln k tasks; misses somewhat slower.
"""
import sys
import numpy as np

# Fourth argument 'on': keep going after every life has found the plane, to see whether the excess stops.
ON = len(sys.argv) > 4
worst = 0.
k, d, how, LIVES = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], 100
MAX = int(12 * d * k * np.log(k))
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
    n = D * (y ** 2).mean(1, keepdims=True)
    S = np.linalg.inv(eye + T(H) @ H / n)
    return H, S, S @ (T(H) @ y) / n, n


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
    H, S, m, n = coef(X[:, :-1], y[:, :-1], V, D)
    h = X[:, -1:] @ V * np.sqrt(1 - D)
    miss = (y[:, -1:] - h @ m)[:, 0, 0] ** 2
    excess += miss
    off = np.linalg.qr(X @ V, mode="complete")[0][:, :, d:]
    cum[t + 1] = cum[t] + ((T(off) @ y) ** 2).sum((1, 2)) / (y ** 2).mean((1, 2))
    H, S, m, n = coef(X, y, V, D)
    gg = (m ** 2).sum((1, 2)) + np.trace(S, axis1=1, axis2=2)
    step = np.linalg.pinv(X) @ (y @ T(m) - H @ (m @ T(m) + S)) / gg[:, None, None]
    V = orth(V * np.sqrt(1 - D) + step)
    left = d - ((T(V) @ U) ** 2).sum((1, 2))
    hit = np.where((left < .01) & np.isinf(hit), t + 1, hit)
    worst = max(worst, miss.max())
    if ON and (t + 1) % (MAX // 6) == 0:
        print(f"k={k} d={d} {how} tasks={t+1}: excess mean {excess.mean():.4g} +- {excess.std()/LIVES**.5:.2g}, "
              f"median {np.median(excess):.4g}, worst miss {worst:.3g}, median left {np.median(left):.0e}, "
              f"mean left {left.mean():.0e}", flush=True)
    if np.isfinite(hit).all() and not ON:
        break
n = d * k * np.log(k)
q = np.quantile(hit, (.1, .5, .9, 1.), method="nearest")
print(f"k={k} d={d} {how}: not found {np.isinf(hit).sum()}/{LIVES} in {t+1}; tasks 10/50/90/100% {q}; "
      f"/(d k ln k) median {q[1]/n:.2f} worst {q[3]/n:.2f}; median left {np.median(left):.1e}; "
      f"excess median {np.median(excess):.0f} mean {excess.mean():.3g}", flush=True)
