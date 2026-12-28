"""Slope and bend of the pay along one change of the rule, read from one-turn misses (Astra), exact sums.

s, t: first and second log scores of the act taken.  U, W: conditional means, given the place, of the
sum of earlier s, and of its square plus the sum of earlier t; both pass forward one turn at a time.
For ANY level h and slope b (nought at the end), d = r + h' - h:
  J'  = E sum (s + U) d,      J'' = E sum [(s^2 + t + 2 U s + W) d + 2 (s + U)(b' - b)].
With wrong traces U^, W^ the bend is off by E sum [(W^ - W) E_i d + 2 (U^ - U) E_i(s d + b' - b)].
Random bodies with chance landings; the truth is by differences of exact pay.
"""
import numpy as np

rng = np.random.default_rng(1)
H, NS, NA = 5, 4, 3


def rule(z, l):
    e = np.exp(z[0] + l * z[1] + l * l * z[2])
    return e / e.sum(-1, keepdims=True)


def pay(z, r, T, start, l):
    V = np.zeros(NS)
    for h in reversed(range(H)):
        V = (rule(z, l)[h] * (r + T @ V)).sum(1)
    return start @ V


def read(z, r, T, start, h, b, dU=None, dW=None):
    """Slope, bend, and the bias the formula gives for traces off by dU, dW."""
    p = rule(z, 0.)
    mean = lambda x: (p * x).sum(-1, keepdims=True)
    s = z[1] - mean(z[1])
    t = 2 * (z[2] - mean(z[2])) - mean(s * s)
    o, U, W = start.copy(), np.zeros(NS), np.zeros(NS)
    J1 = J2 = off = 0.
    for i in range(H):
        P = p[i]
        d = r + T @ h[i + 1] - h[i][:, None]
        db = T @ b[i + 1] - b[i][:, None]
        u, w = (U + dU[i], W + dW[i]) if dU is not None else (U, W)
        J1 += o @ (P * (s[i] + u[:, None]) * d).sum(1)
        J2 += o @ (P * ((s[i] ** 2 + t[i] + 2 * u[:, None] * s[i] + w[:, None]) * d + 2 * (s[i] + u[:, None]) * db)).sum(1)
        off += o @ ((w - W) * (P * d).sum(1) + 2 * (u - U) * (P * (s[i] * d + db)).sum(1))
        f = o[:, None] * P
        n = np.einsum("sa,sax->x", f, T)
        U1 = np.einsum("sa,sax->x", f * (U[:, None] + s[i]), T) / n
        W = np.einsum("sa,sax->x", f * (W[:, None] + 2 * U[:, None] * s[i] + s[i] ** 2 + t[i]), T) / n
        o, U = n, U1
    return J1, J2, off


e1 = e2 = e3 = 0.
for _ in range(200):
    z = rng.normal(size=(3, H, NS, NA))
    r, T, start = rng.normal(size=(NS, NA)), rng.dirichlet(np.ones(NS), size=(NS, NA)), rng.dirichlet(np.ones(NS))
    h, b = rng.normal(size=(2, H + 1, NS)) * 2
    h[-1] = b[-1] = 0
    J1, J2, _ = read(z, r, T, start, h, b)
    k = 2e-3
    J = [pay(z, r, T, start, j * k) for j in (-2, -1, 0, 1, 2)]
    T1 = (J[0] - 8 * J[1] + 8 * J[3] - J[4]) / (12 * k)
    T2 = (-J[0] + 16 * J[1] - 30 * J[2] + 16 * J[3] - J[4]) / (12 * k * k)
    e1, e2 = max(e1, abs(J1 - T1)), max(e2, abs(J2 - T2))
    _, B2, off = read(z, r, T, start, h, b, *rng.normal(size=(2, H, NS)))
    e3 = max(e3, abs(B2 - J2 - off))
print(f"200 bodies, h and b at random: slope off by {e1:.0e}, bend by {e2:.0e} (differences), bias formula by {e3:.0e}")
assert e1 < 1e-7 and e2 < 1e-6 and e3 < 1e-11
