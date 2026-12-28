"""x+ = x + a, n turns, end pay b(x-1), b = +-1. Lived acts 1/n, way held 0, start 0: every lived pay is 0 and every held landing
is known exactly, yet the held way's worth at the start is -b. Then the reading |l z| <= sum |w| e + Lip(z) * W1(net mismatch),
on random smooth z, tapes and signed weights (places on a line, one age)."""
import numpy as np
n = 50; x = np.arange(n + 1) / n
for b in (1, -1):
    V = lambda i, y: b * (y - 1)                                   # true held worth: nothing moves, end pay at y
    assert np.allclose([V(i, x[i]) - V(i + 1, x[i]) for i in range(n)], 0) and V(n, x[n]) == 0
    print('b', b, 'all rows met; worth at the start', V(0, 0.), 'act slope', b, '| V = 0 meets them too')
def w1(pos, mass):                                                 # transport distance of a signed zero-mass measure on a line
    o = np.argsort(pos); return (abs(np.cumsum(mass[o])[:-1]) * np.diff(pos[o])).sum()
r = np.random.default_rng(1); worst = 0
for _ in range(2000):
    m = r.integers(3, 20); s, y = r.random(m), r.random(m); w = r.normal(size=m) * r.integers(0, 2, m)
    A, f, ph = r.normal(size=(3, 5)); f *= 3
    z = lambda u: (A * np.sin(np.multiply.outer(u, f) + ph)).sum(-1); lip = abs(A * f).sum()
    l = r.random(2); e = abs(z(s) - z(y))
    lhs = abs(z(l[0]) - z(l[1])); rhs = (abs(w) * e).sum() + lip * w1(np.r_[l, s, y], np.r_[1, -1, -w, w])
    worst = max(worst, lhs / rhs)
print('largest left/right', round(worst, 3)); assert worst <= 1 + 1e-9
