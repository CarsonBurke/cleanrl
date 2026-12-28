"""What of a law on one-step maps can a life grade? Two exact Gaussian cases.

1. Step X(a), covariance eta exp(-al|h|)/(2 al), read ever more densely on [0, 1]. The size of
   small changes eta is learnt; al is not: the KL between two al's stays bounded. Just past
   the edge the sd needs only eta, a fixed gap on it needs al.
2. F_c(a) = sqrt(1-c^2) sum c^j X(a-j), X smooth with links ending at .25. On a band of width
   .2 all c have the same law, yet F_c(1) = c F_c(0) + rest: even the sign is not graded.
"""
import numpy as np


def ou(x, al, eta=1.0):
    return eta * np.exp(-al * np.abs(x[:, None] - x[None])) / (2 * al)


def kl(A, B):
    n = len(A)
    return 0.5 * (np.trace(np.linalg.solve(B, A)) - n + np.linalg.slogdet(B)[1] - np.linalg.slogdet(A)[1])


for n in (20, 100, 500, 1500):
    x = np.linspace(0, 1, n)
    k_al, k_eta = kl(ou(x, 1.0), ou(x, 3.0)), kl(ou(x, 1.0), ou(x, 1.0, 1.3))
    print(f"{n:5d} rows: KL between al 1 and 3 {k_al:.4f}; between eta 1 and 1.3 {k_eta:.2f}")
var = lambda al, h: (1 - np.exp(-2 * al * h)) / (2 * al)
for h in (0.01, 0.1, 1.0):
    print(f"gap {h}: variance past the edge, al 1: {var(1,h):.4f}  al 3: {var(3,h):.4f}  eta h: {h:.4f}")


def k(h):  # bump * bump, zero beyond .25
    t = np.linspace(-0.125, 0.125, 4001)[1:-1]
    f = lambda t: np.where(np.abs(t) < 0.125, np.exp(-1 / np.maximum(1e-12, 1 - (t / 0.125) ** 2)), 0.0)
    return (f(t) * f(t - h)).sum() / (f(t) ** 2).sum()


def cov(h, c):
    return sum(c ** abs(m) * k(h - m) for m in range(-4, 5))


band = np.linspace(0, 0.2, 9)
worst = max(abs(cov(h, c) - k(h)) for h in band for c in (-0.9, 0.0, 0.9))
print("band, largest difference between laws", worst, "; link across 1:", [round(cov(1.0, c), 3) for c in (-0.9, 0.0, 0.9)])
assert worst < 1e-12 and np.isclose(cov(1.0, -0.9), -0.9)
