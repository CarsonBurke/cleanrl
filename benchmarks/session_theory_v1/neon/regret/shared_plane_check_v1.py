"""d shared directions, no noise: does the plain correction find the plane from a random start?

Task: weights U g (U a k x d plane for life, g fresh), d+1 rows. C = X'(null space of y'), k x d.
The true plane holds a direction (the task's own weight line) perpendicular to all of C.
near: take the unit s in the plane V with the least |Proj_C s| and replace it by its part off C.
Left = d - |V'U|^2 (0 when found, d at worst). Time = tasks until Left < .01.
Local law (Astra): factor 1 - 1/(d(k-d)) a task. Guess: time about d k ln k, no life stuck.
"""
import sys
import numpy as np

k, d, LIVES = int(sys.argv[1]), int(sys.argv[2]), 200
MAX = int(12 * d * k * np.log(k))
rng = np.random.default_rng(1)
orth = lambda A: np.linalg.qr(A)[0]
T = lambda A: np.swapaxes(A, -1, -2)
U = orth(rng.standard_normal((LIVES, k, d)))
V = orth(rng.standard_normal((LIVES, k, d)))
hit = np.full(LIVES, np.inf)
half = np.full(LIVES, np.inf)
for t in range(1, MAX + 1):
    X = rng.standard_normal((LIVES, d + 1, k))
    y = X @ (U @ rng.standard_normal((LIVES, d, 1)))
    null = np.linalg.qr(y, mode="complete")[0][:, :, 1:]
    Q = orth(T(X) @ null)
    W = np.linalg.svd(T(Q) @ V)[2]                 # rows: directions inside V, largest clash first
    V = V @ T(W)
    s = V[:, :, -1:]
    s = s - Q @ (T(Q) @ s)
    s /= np.linalg.norm(s, axis=1, keepdims=True)
    # The other d-1 stay; make the replaced one perpendicular to them (same plane).
    s = s - V[:, :, :-1] @ (T(V[:, :, :-1]) @ s)
    V = np.concatenate([V[:, :, :-1], s / np.linalg.norm(s, axis=1, keepdims=True)], 2)
    if t % 200 == 0:
        V = orth(V)
    left = d - ((T(V) @ U) ** 2).sum((1, 2))
    half = np.where((left < .5) & np.isinf(half), t, half)
    hit = np.where((left < .01) & np.isinf(hit), t, hit)
    if np.isfinite(hit).all():
        break
n = d * k * np.log(k)
q = np.quantile(hit, (.1, .5, .9, 1.), method="nearest")
print(f"k={k} d={d}: not found {np.isinf(hit).sum()}/{LIVES} in {t}; tasks 10/50/90/100% {q}; "
      f"median/(d k ln k) {q[1]/n:.2f}; worst {q[3]/n:.2f}; median to Left<.5 {np.median(half)/n:.2f}", flush=True)
