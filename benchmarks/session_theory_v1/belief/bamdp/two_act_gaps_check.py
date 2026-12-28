"""Exact, by enumeration (Astra's two statements).

1. L(b,c) = V_b - E_b[return of the plan that is best for c] is the sum, along that old plan under b, of
   Q_b(best act for b) - Q_b(best act for c).  Every term >= 0, so every cut of the sum is a lower bound.
2. Cutting instead the slope in the act of G = Cov(theta, return), keeping only pay + value of the landing, has no sign.
"""
import numpy as np
from functools import lru_cache

rng = np.random.default_rng(1)
low = np.inf
for _ in range(300):
    n, A, S, O, T = 3, 3, 2, 2, 4                       # bodies, acts, places, answers, turns
    pay = rng.normal(size=(T, S, A, n)); P = rng.dirichlet(np.ones(S * O), size=(S, A, n)).reshape(S, A, n, S, O)

    @lru_cache(None)
    def Q(t, s, b):
        q = pay[t, s] @ np.array(b)
        if t + 1 < T:
            for a in range(A):
                j = np.array(b)[:, None, None] * P[s, a]; w = j.sum(0)
                q[a] += sum(w[x, o] * Q(t + 1, x, tuple(j[:, x, o] / w[x, o])).max() for x in range(S) for o in range(O))
        return q

    def walk(t, s, b, c):                               # return of c's plan under b, gaps by turn
        q = Q(t, s, tuple(b)); a = Q(t, s, tuple(c)).argmax()
        ret = pay[t, s, a] @ b; gaps = np.zeros(T); gaps[t] = q.max() - q[a]
        if t + 1 < T:
            jb, jc = b[:, None, None] * P[s, a], c[:, None, None] * P[s, a]
            for x in range(S):
                for o in range(O):
                    w = jb[:, x, o].sum(); r, g = walk(t + 1, x, jb[:, x, o] / w, jc[:, x, o] / jc[:, x, o].sum()); ret += w * r; gaps += w * g
        return ret, gaps

    b, c = rng.dirichlet(np.ones(n), size=2); ret, gaps = walk(0, 0, b, c)
    assert abs(Q(0, 0, tuple(b)).max() - ret - gaps.sum()) < 1e-10; low = min(low, gaps.min())
assert low > -1e-12
print('1. the gaps sum to the loss in 300 random bodies, four turns; least gap', f'{low:.0e}')

def parts(m, c, a):
    p = np.array([1 - m, m]); th = np.array([0., 1.]); v = m * (1 - m); cov = lambda R: p @ ((th - m) * R)
    full = -(a - .5) ** 2 / 2 + a * c * th + (1 - a) * (c * th - (m - th) ** 2)     # reveal with chance a, d = E theta
    land = -(a - .5) ** 2 / 2 + a * c * th + (1 - a) * (c * m - v)                  # value of the landing only
    return cov(full), cov(land)
for m, c in ((.5, 5.), (.25, 0.), (.25, -3.)):
    a, h = .5 + m * (1 - m), 1e-5; d = (np.array(parts(m, c, a + h)) - parts(m, c, a - h)) / (2 * h)
    print(f'2. m={m}, c={c:g}: slope of G in the act {d[0]:+.4f}, landing part alone {d[1]:+.4f}')
