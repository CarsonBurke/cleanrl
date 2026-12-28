"""Two ways to make lived rows agree with the present critic, and what each gets wrong. Exact, small."""
import numpy as np

# 1. agreement solution, three-turn life (Astra): 3w - psi(4w) = r3
k = .2
psi = lambda l: np.where(abs(l) <= k, l * l / (2 * k), abs(l) - k / 2)
w = np.linspace(-1, 1, 2_000_001); f = 3 * w - psi(4 * w)
for r3 in (0., .05, .05625, .1):
    s = np.sign(f - r3); n = int(((s[1:] * s[:-1]) < 0).sum() + (s == 0).sum())
    print(f"last pay {r3}: solutions {n}" + (f" (closest miss {(r3 - f.max()):.4f})" if n == 0 else ""))

# 2. least total disagreement when an act brings NEWS: from s, chance p lands on a way G that pays 1 at its end,
# else on M that pays 0 at its end; each end is L turns off. One free number per place, so nothing is shared.
# Truth: worth 1 all along G, 0 all along M, p at s. The agreement solution gives exactly that.
# Rows weighted by how often they are lived.
for p in (.5, .02):
    for L in (1, 10, 100, 1000):
        n = 1 + 2 * L; rows, y, wt = [], [], []
        def row(plus, minus, pay, weight):
            r = np.zeros(n); r[plus] = 1
            if minus is not None: r[minus] = -1
            rows.append(r); y.append(pay); wt.append(weight)
        for side, (c, end) in enumerate(((p, 1.), (1 - p, 0.))):
            at = 1 + side * L
            row(0, at, 0, c)
            for j in range(L):
                row(at + j, at + j + 1 if j < L - 1 else None, end if j == L - 1 else 0, c)
        R, y, W = np.array(rows), np.array(y), np.array(wt)
        v = np.linalg.solve(R.T @ (W[:, None] * R), R.T @ (W * y))
        print(f"chance {p}, end {L:4d} turns on: both-sided fit gives s {v[0]:.4f}, jump in worth at the news {v[1]-v[1+L]:.4f} (truth 1)")
