"""A small body in which the exact slope of WHOLE-LIFE pay, with an exact critic that reads the memory, points back to the poor way.

One place. Act a = clip(mu + .1 Z, -1, 1), pay 1{|a| >= .8} - .1 a^2. From mean 0 the learner acts until its first paying act, then holds that side's limit for good.
"""
from mpmath import mp, mpf, ncdf, npdf, quad, diff
mp.dps = 50
S = mpf(1) / 10
p = lambda m: ncdf((m - mpf(".8")) / S) + ncdf((-m - mpf(".8")) / S)
def c(m):  # mean of a^2, limits included
    lo, hi = (-1 - m) / S, (1 - m) / S
    pts = [lo] + [x for x in range(-14, 15, 2) if lo < x < hi] + [hi]
    return quad(lambda z: (m + S * z) ** 2 * npdf(z), pts) + ncdf(lo) + ncdf(-hi)
q = lambda m: p(m) - c(m) / 10
p2 = 2 * mpf(".8") * npdf(8) / S**3
c2 = 2 * quad(lambda z: z * z * npdf(z), range(-10, 11, 2))
q0, q1, p0 = q(mpf(0)), q(mpf(1)), p(mpf(0))
print(f"pay a turn: at 0 {float(q0):.4f}, at the limit {float(q1):.4f}; a paying act from 0: {float(p0):.2e} a turn")
print(f"p'' {float(p2):.3e}, c'' {float(c2):.6f}; by differences {float(diff(p, 0, 2)):.3e}, {float(diff(c, 0, 2, h=mpf('1e-8'))):.6f}")
for n in (100, 1000, 100000):
    r = 1 - p0                      # V_j = q0 + p0 (j-1) q1 + (1-p0) V_{j-1}
    j = n - 1
    miss = r**j
    V = q0 * (1 - miss) / p0 + q1 * (j - (1 - miss) / p0)
    D = j * q1 - V
    print(f"n {n:6d}: slope of life pay at 0 is 0 by symmetry, curve {float((1 + D) * p2 - c2 / 10):.6f}; learner earns {float(q0 + p0 * j * q1 + r * V):.1f}, one first act near the limit then the same learner {float(q1 + p(mpf(1)) * j * q1 + (1 - p(mpf(1))) * V):.1f}")
print(f"slope of pay at the limit {float(diff(q, 1, 1, direction=-1, h=mpf('1e-8'))):.3f}")
