"""Astra's one stated birth law, checked: the closed-form worth against lived draws, and the body that breaks it. An example of a belief, not a model of HalfCheetah."""
import numpy as np
r = np.random.default_rng(0); k = .2; n = 6; M = 1_000_000
def moments(m0, d0, n):  # E(z/2 + z^2/16) after i readings, by draws (checks the closed form for z too)
    th = m0 + d0 * (r.random(M) - .5); lo = np.full(M, m0 - d0 / 2); hi = np.full(M, m0 + d0 / 2); out = []
    for i in range(n - 1):
        m, d = (lo + hi) / 2, hi - lo; z = m * m + d**3 / 48; out.append((z / 2 + z * z / 16).mean())
        Y = th + 2 * r.random(M) - 1; lo, hi = np.maximum(lo, Y - 1), np.minimum(hi, Y + 1)
        if i == 0: print("z", z.mean(), "drawn mean of the next midpoint squared", (((lo + hi) / 2)**2).mean())
    return out
x0 = .5; V = k / 2 * 3 * sum(moments(0., 2., n))
def live(extra, learns=True):
    th = 2 * r.random(M) - 1; lo, hi, x, pay = -np.ones(M), np.ones(M), np.full(M, x0), 0.
    for t in range(n):
        m, d = (lo + hi) / 2, hi - lo; z = m * m + (d**3 / 48 if learns else 0); u = m * np.sqrt(x); a = z / 4 if t < n - 1 else 0 * z
        Y = th + 2 * r.random(M) - 1; g = 1 + 3 * k * np.sqrt(x) * u
        pay = pay + g * Y + (np.maximum(4 * a - 1, 0) / 3)**2 * extra - k * 3 * (a * a + u * u) / 2
        lo, hi, x = np.maximum(lo, Y - 1), np.minimum(hi, Y + 1), (1 + a) / 2
    return pay.mean(), pay.std() / M**.5
print("claimed worth", V, "lived", live(0), "| not pricing later learning", live(0, False))
print("body with a new response at a = 1: lived", live(1), "against holding a = 1:", n * .9)
