"""Shared line of 530 with nothing told: input sizes AND how unsure to be, both from the life itself.

Rows x ~ N(0, diag(s)), s_i ~ i^-a; y = g u.x, two rows a task, no noise. Carried: v, the running
sum of squared inputs per coordinate, and past readings. M = 1/(mean squared input so far).
Write: v -= M c (c.v)/(c.M c), c = y1 x2 - y2 x1. Reading and forecast in the metric of M^-1.
told: M = 1/s. life: M from inputs seen so far (the two rows shown included). none: M = 1.
Spread: mean reading over the later half of life (window chosen, 534).
Guess: life within 1.3 times told.
"""
import sys
import numpy as np

k, a, LIVES = int(sys.argv[1]), float(sys.argv[2]), 200
TASKS = 40 * k
rng = np.random.default_rng(1)
unit = lambda z: z / np.linalg.norm(z, axis=-1, keepdims=True)
dot = lambda p, q: (p * q).sum(-1)
s = np.arange(1, k + 1.0) ** -a
s *= k / s.sum()
u = unit(rng.standard_normal((LIVES, k)))
start = rng.standard_normal((LIVES, k))
names = ("none", "life", "told")
v = {n: start.copy() for n in names}
cum = {n: np.zeros((TASKS + 1, LIVES)) for n in names}
tot = {n: np.zeros(LIVES) for n in names}
worst = dict.fromkeys(names, 0.)
seen = np.zeros((LIVES, k))
marks = {k, 5 * k, 10 * k, TASKS}
for t in range(TASKS):
    g = rng.standard_normal(LIVES)
    x = rng.standard_normal((2, LIVES, k)) * np.sqrt(s)
    y1, y2 = g * dot(x[0], u), g * dot(x[1], u)
    seen += (x ** 2).sum(0)
    c0 = y1[:, None] * x[1] - y2[:, None] * x[0]
    for n in names:
        m = {"none": 1., "told": s ** -.5, "life": np.sqrt(2 * (t + 1) / seen)}[n]   # M^.5
        x1, x2, va, c = x[0] * m, x[1] * m, v[n] / m, unit(c0 * m)
        vh = unit(va)
        r = (cum[n][t] - cum[n][t // 2]) / (t - t // 2) if t else np.full(LIVES, 1 / k)
        r = np.clip(r, 0, 1 / k)
        p = 1 - (k - 1) * r
        h1, h2 = dot(x1, vh), dot(x2, vh)
        miss = (y2 - y1 * (p * h1 * h2 + r * (dot(x1, x2) - h1 * h2))
                / (p * h1 ** 2 + r * (dot(x1, x1) - h1 ** 2))) ** 2
        tot[n] += miss
        worst[n] = max(worst[n], miss.max())
        cum[n][t + 1] = cum[n][t] + dot(c, vh) ** 2
        v[n] = (va - c * dot(c, va)[:, None]) * m
    if t + 1 in marks:
        print(f"k={k} a={a:.0f} tasks={t+1}: " + "  ".join(
            f"{n} {tot[n].mean():.4g}+-{tot[n].std()/LIVES**.5:.2g} (worst {worst[n]:.2g}, off "
            f"{np.median(1-dot(unit(v[n]),u)**2):.0e})" for n in names), flush=True)
