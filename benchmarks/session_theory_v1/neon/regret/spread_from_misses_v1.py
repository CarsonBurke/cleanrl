"""Can the small belief of 530 learn how unsure to be from its own misses? No noise.

As shared_line_check_v1.py, but rows x ~ N(0, diag(s)), s_i ~ i^-a, so the count law can be wrong.
count:  r from e_t = (k-1)(1-1/(k-1))^t, right only for a = 0.
misses: r = mean of (c.v)^2/(|c|^2 |v|^2) over the later half of the tasks so far (CHOSEN window);
        each term has mean r if the leftover is evenly spread. Prior 1/k before any task.
all:    the same mean over every task so far (no window).
two:    r = t^2 M, M the second smallest reading ever (Astra; proved finite for every fixed
        positive spectrum, nothing chosen but the form). Guess: about 3x count at a=0, safe elsewhere.
Third argument q: v -= M c (c.v)/(c.M c) with M = S^-q (told S), done by the change of
coordinates x -> M^.5 x, u -> M^-.5 u, which leaves y, the misses and the loss as they are.
Guess: a=2, q=.5 many times below q=0; q=1 in between.
Guess: a=0 misses about 2x count; a>0 count ruinous, misses finite.
"""
import sys
import numpy as np

k, a, LIVES = int(sys.argv[1]), float(sys.argv[2]), 200
q = float(sys.argv[3]) if len(sys.argv) > 3 else 0.
TASKS = 100 * k
rng = np.random.default_rng(1)
unit = lambda z: z / np.linalg.norm(z, axis=-1, keepdims=True)
dot = lambda p, q: (p * q).sum(-1)
s = np.arange(1, k + 1.0) ** -a
s *= k / s.sum()
root = np.sqrt(s ** (1 - q))
u = unit(rng.standard_normal((LIVES, k))) * s ** (q / 2)
v = unit(rng.standard_normal((LIVES, k)) * s ** (q / 2)) * np.sqrt(k)
cum = np.zeros((TASKS + 1, LIVES))
names = ("count", "misses", "all", "two")
low = np.full((2, LIVES), np.inf)
tot, worst = np.zeros((4, LIVES)), np.zeros(4)
marks = {k, 5 * k, 10 * k, 25 * k, TASKS}
for t in range(TASKS):
    g = rng.standard_normal(LIVES)
    x1, x2 = rng.standard_normal((2, LIVES, k)) * root
    y1, y2 = g * dot(x1, u), g * dot(x2, u)
    n2 = dot(v, v)
    vh = v / np.sqrt(n2)[:, None]
    h1, h2 = dot(x1, vh), dot(x2, vh)
    rs = (np.minimum((k - 1) * (1 - 1 / (k - 1)) ** t / n2, 1 - 1 / k) / (k - 1),
          (cum[t] - cum[t // 2]) / (t - t // 2) if t else np.full(LIVES, 1 / k),
          cum[t] / t if t else np.full(LIVES, 1 / k),
          t ** 2 * low[1] if t > 1 else np.full(LIVES, 1 / k))
    for i, r in enumerate(rs):
        r = np.clip(r, 0, 1 / k)
        p = 1 - (k - 1) * r
        top = p * h1 * h2 + r * (dot(x1, x2) - h1 * h2)
        m = (y2 - y1 * top / (p * h1 ** 2 + r * (dot(x1, x1) - h1 ** 2))) ** 2
        tot[i] += m
        worst[i] = max(worst[i], m.max())
    c = unit(y1[:, None] * x2 - y2[:, None] * x1)
    z = dot(c, vh) ** 2
    cum[t + 1] = cum[t] + z
    low = np.sort(np.concatenate([low, z[None]]), 0)[:2]
    v -= c * dot(c, v)[:, None]
    if t + 1 in marks:
        off = np.median(1 - dot(unit(v), unit(u)) ** 2)
        print(f"k={k} a={a:.0f} q={q} tasks={t+1}: " + "  ".join(
            f"{n} {x.mean():.4g}+-{x.std()/LIVES**.5:.2g} (worst {w:.2g})" for n, x, w in zip(names, tot, worst))
            + f"  off-line {off:.0e}", flush=True)
