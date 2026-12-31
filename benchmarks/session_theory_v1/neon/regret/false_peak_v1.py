"""Is there a false peak? One shared line, fast part redrawn every row (c=0): y | x ~ N(0, (x.l)^2 + r), |l|=1.

Mean log-likelihood per row of a candidate m at a right angle to l, |m| = L, x ~ N(0, I), as rows -> infinity.
Such an m is stationary when the length condition holds (all other directions vanish by symmetry).
Then the curvature towards l decides: negative = a false peak to escape from, positive = a saddle.
(and the curvature towards a third direction, same meaning.)  Exact 1-D integrals, u = x.m ~ N(0, L^2).
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

def E(f, L):
    p = lambda u: np.exp(-u * u / (2 * L * L)) / (L * np.sqrt(2 * np.pi))
    return 2 * quad(lambda u: f(u) * p(u), 0, 12 * L, points=[1e-3 * L, .01 * L, .05 * L, .2 * L, L], limit=400)[0]

def length(L, r):
    return E(lambda u: u * u * (-1 / (u * u + r) + (1 + r) / (u * u + r) ** 2), L)

def curv(L, r, z4):  # E z^2 = 1; E z^2 (x.l)^2 = z4: 3 towards l, 1 towards a third direction
    v = lambda u: u * u + r
    return E(lambda u: .5 * (-1 / v(u) + (z4 + r) / v(u) ** 2) + 2 * u * u * (.5 / v(u) ** 2 - (z4 + r) / v(u) ** 3), L)

for r in (1e-3, 1e-2, .1, .3, 1., 3., 10.):
    L = brentq(length, 1e-2, 1e3, args=(r,))
    gap = E(lambda u: -.5 * np.log(u * u + r) - .5, 1.) - E(lambda u: -.5 * np.log(u * u + r) - .5 * (1 + r) / (u * u + r), L)
    print(f"r={r:<6} length {L:.3f}  towards l {curv(L, r, 3):+.4f}  third {curv(L, r, 1):+.4f}  loss per row {gap:.3f}")
