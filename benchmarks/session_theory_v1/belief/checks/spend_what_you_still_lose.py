"""One shared context, d directions, precision B. A departure x along v costs x and gives B + x vv'; not knowing costs tr B^-1 a turn.
Rule (Astra): x = tr B^-1 along the least known direction. Claims: total <= 4 x best at every horizon and prior; ratio -> sqrt 2.
Best total bounded below by max(D + n R*, T) (proof's bounds); so the ratios printed are upper limits of the true ones."""
import numpy as np
r = np.random.default_rng(0); worst = 0.
def ratios(b0, N, marks):
    b = np.sort(b0).copy(); d = len(b); inv0 = np.array([np.sum(1 / b[i:]) for i in range(d)]); cT = np.cumsum(inv0); tot = 0.; out = []; top = 0.
    b0 = b.copy(); marks = set(marks); chk = set(np.unique(np.geomspace(1, N, 80).astype(int)))
    for n in range(1, N + 1):
        x = np.sum(1 / b); tot += 2 * x; b[np.argmin(b)] += x
        if n in chk or n in marks:
            s = n ** .5; low = max(np.maximum(s - b0, 0).sum() + n * np.sum(1 / np.maximum(s, b0)), cT[min(n, d) - 1]); q = tot / low; top = max(top, q)
            if n in marks: out.append(q)
    return out, top
for name, f in (('all alike', lambda d: np.ones(d)), ('nearly unknown', lambda d: np.full(d, 1e-3)), ('very uneven', lambda d: 10. ** r.uniform(-4, 3, d))):
    for d in (1, 6, 60):
        o, top = ratios(f(d), 100000, (10, 1000, 100000)); worst = max(worst, top)
        print(f'{name:15s} d {d:3d}: ratio at 10, 1k, 100k: ' + ', '.join(f'{q:.2f}' for q in o) + f' | worst at any horizon {top:.2f}')
for _ in range(300): worst = max(worst, ratios(10. ** r.uniform(-5, 4, r.integers(1, 40)), 1000, ())[1])
print(f'worst over all: {worst:.2f} (proved <= 4)'); assert worst <= 4 + 1e-9
