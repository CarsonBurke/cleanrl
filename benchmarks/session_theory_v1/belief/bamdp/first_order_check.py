"""What first derivatives of return in the belief can and can't give (Astra's formulas), summed exactly.

Body theta on five points.  Turn 1: act a, pay -(a - .3)^2, answer y with P(y=1|theta,a) = sigmoid(a theta).
Turn 2: act d, pay 2 d theta - d^2.  f any function of theta; tilt the prior by 1 + e (f - E f).
1. G_t = Cov(f, return to come | history) obeys G_t = E[(M_t+1 - M_t)(r + V_t+1 - c) + G_t+1], M = E f, any c.
2. d2 V / d e2 = E sum over turns of (d a*/de) . (d G / d a) at the best rule, later learning included.
3. Two last tasks, 2 d theta - d^2 and theta^2: same G at the best act for f = theta, different curvature.
"""
import numpy as np
from scipy.optimize import minimize_scalar

th = np.array([-1.5, -.6, .2, .9, 2.]); p0 = np.array([.2, .25, .2, .2, .15])
rng = np.random.default_rng(1)
like = lambda a: np.stack([1 / (1 + np.exp(a * th)), 1 / (1 + np.exp(-a * th))])       # y, theta

def total(a, p):                       # best return from turn 1 with act a; p sums to 1
    j = like(a) * p; w = j.sum(1); m = j @ th / w
    return -(a - .3) ** 2 + w @ m ** 2

def best(p):
    grid = np.linspace(-4, 4, 801); a = grid[np.argmax([total(x, p) for x in grid])]
    return minimize_scalar(lambda x: -total(x, p), bounds=(a - .02, a + .02), method='bounded', options=dict(xatol=1e-13)).x

def acts(p):
    a = best(p); j = like(a) * p; return a, j @ th / j.sum(1)

def G1(a, d, f, p):                    # Cov(f, whole return) with the later rule d(y) held
    R = -(a - .3) ** 2 + (like(a) * (2 * d[:, None] * th - d[:, None] ** 2)).sum(0)
    return p @ ((f - p @ f) * R)

for _ in range(4):
    f = rng.normal(size=5); M0 = p0 @ f; a, d = acts(p0); tilt = lambda e: p0 * (1 + e * (f - M0))
    j = like(a) * p0; w = j.sum(1); post = j / w[:, None]; M1 = post @ f
    r2 = 2 * d[:, None] * th - d[:, None] ** 2; V2 = (post * r2).sum(1); G2 = (post * (f - M1[:, None]) * r2).sum(1)
    c = rng.normal() * 10
    rec = w @ ((M1 - M0) * (-(a - .3) ** 2 + V2 - c) + G2)
    assert abs(rec - G1(a, d, f, p0)) < 1e-12
    h = 1e-3; V = lambda e: total(best(tilt(e)), tilt(e))
    slope = (V(h) - V(-h)) / (2 * h); bend = (V(h) - 2 * V(0) + V(-h)) / h ** 2
    (ap, dp), (am, dm) = acts(tilt(h)), acts(tilt(-h)); da, dd = (ap - am) / (2 * h), (dp - dm) / (2 * h)
    dG1 = (G1(a + 1e-5, d, f, p0) - G1(a - 1e-5, d, f, p0)) / 2e-5
    dG2 = 2 * (post * (f - M1[:, None]) * th).sum(1)
    now, later = da * dG1, w @ (dd * dG2)
    assert abs(slope - rec) < 1e-4 * (1 + abs(rec)) and abs(bend - now - later) < 2e-3 * (1 + abs(bend))
    print(f'slope {slope:+.5f} = G {rec:+.5f};  bend {bend:.5f} = this turn {now:.5f} + later turn {later:.5f}')

for m, P in ((.7, .4), (-1.2, 2.)):    # Gaussian moments
    print(f'm={m}, P={P}: G for 2d theta-d^2 {2*m*P:+.3f}, for theta^2 {(m**3+3*m*P)-m*(m*m+P):+.3f};  bend {2*P*P:.3f} against 0')
