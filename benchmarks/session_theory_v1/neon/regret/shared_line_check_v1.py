"""Cheap carrying of what tasks share: one vector v against the full record. No noise.

Task j: weights g_j u (u one unknown unit line for life), two rows. Being told u, row 2 is exact,
so its squared miss is the whole excess. c = y1 x2 - y2 x1 is perpendicular to u.
full: best linear forecast from every constraint c so far (k^2 numbers); not Bayes, which
      also learns from the sizes of past targets.
one:  v only (k numbers), v -= c (c.v)/|c|^2. Forecast of row 2 from the belief
      cov = p v^v^' + r (I - v^v^')/(k-1), with r = |v|^2 - |v0|^2/k read off v's own length
      (the part of v along u never changes and is |v0|^2/k on average).
      FAILS: where v's true part along u is short, r hits 0 while v is still wrong.
kept: the same v and form, r from the law instead: the energy of v off u is expected to be
      e_t = (k-1)(1-1/(k-1))^t after t constraints; along v: 1 - e_t/|v|^2, at least the prior 1/k.
sure: the same v, treated as if it were the line (r = 0).
Guess before the run: full about k/2, one of order k ln k, sure unbounded in mean (ratio of normals).
"""
import sys
import numpy as np

k, LIVES = int(sys.argv[1]), 200
TASKS = 25 * k
rng = np.random.default_rng(1)
unit = lambda z: z / np.linalg.norm(z, axis=-1, keepdims=True)
dot = lambda a, b: (a * b).sum(-1)
u = unit(rng.standard_normal((LIVES, k)))
v = rng.standard_normal((LIVES, k))
v *= np.sqrt(k) / np.linalg.norm(v, axis=1, keepdims=True)      # |v0|^2/k = 1
Q = np.broadcast_to(np.eye(k), (LIVES, k, k)).copy()
tot = np.zeros((3, LIVES))
late = np.zeros(LIVES)
sure = np.zeros(LIVES)
marks = {k // 2, k, 2 * k, 5 * k, 10 * k, TASKS}
for t in range(1, TASKS + 1):
    g = rng.standard_normal(LIVES)
    x1, x2 = rng.standard_normal((2, LIVES, k))
    y1, y2 = g * dot(x1, u), g * dot(x2, u)
    if t < k:                                       # after k-1 constraints the record is exact
        q1 = np.einsum("lij,lj->li", Q, x1)
        tot[0] += (y2 - y1 * dot(q1, x2) / dot(q1, x1)) ** 2
    n2 = dot(v, v)
    h1, h2 = dot(x1, v) / np.sqrt(n2), dot(x2, v) / np.sqrt(n2)
    r = np.maximum(n2 - 1, 0) / (k - 1)
    cross = h1 * h2 + r * (dot(x1, x2) - h1 * h2)
    tot[1] += (y2 - y1 * cross / (h1 ** 2 + r * (dot(x1, x1) - h1 ** 2))) ** 2
    e = (k - 1) * (1 - 1 / (k - 1)) ** (t - 1)
    p = np.maximum(1 - e / n2, 1 / k)
    r = (1 - p) / (k - 1)
    cross = p * h1 * h2 + r * (dot(x1, x2) - h1 * h2)
    miss = (y2 - y1 * cross / (p * h1 ** 2 + r * (dot(x1, x1) - h1 ** 2))) ** 2
    tot[2] += miss
    late = np.maximum(late, miss)
    sure += np.minimum((y2 - y1 * h2 / h1) ** 2, 1e6)
    c = unit(y1[:, None] * x2 - y2[:, None] * x1)
    v -= c * dot(c, v)[:, None]
    if t < k:
        qc = np.einsum("lij,lj->li", Q, c)
        Q -= qc[:, :, None] * qc[:, None, :] / dot(qc, c)[:, None, None]
    if t in marks:
        off = np.median(1 - dot(unit(v), u) ** 2)
        a, b, d = tot.mean(1)
        se = tot[2].std() / LIVES ** .5
        print(f"k={k} tasks={t}: full {a:.1f}  kept {d:.1f}+-{se:.1f} (/k {d/k:.2f}, /(k ln k) "
              f"{d/k/np.log(k):.2f}, worst miss {late.max():.0f})  one {b:.3g}  sure {sure.mean():.2g}  "
              f"scalar-step floor {t*2*(k-1)/(3*k):.0f}  off-line {off:.0e}", flush=True)
