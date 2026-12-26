"""How small the misfit an act (share of H) must be for the bound of `one_life` to say anything: loss an act under `goal` H. No noise, no prior size, lam as given, L = 1."""
from math import log, sqrt, exp
def loss(z, p, lam, T, N):
    G = p * log(1 + N / (p * lam)); return min(T * G / c / N + 2 * z * sqrt(G * (exp(c) - 1) / c) + 2 * z for c in [.1 * i for i in range(1, 100)])
for T in (1, 10, 1000):
    for lam in (1., .01):
        out = []
        for goal in (1., .5, .25, .1):
            lo, hi = 0., 1.
            for _ in range(50): m = (lo + hi) / 2; lo, hi = (m, hi) if loss(m, 20, lam, T, 1e6) < goal else (lo, m)
            out.append(f'{goal}: {100 * lo:.2f}%')
        print(f'p 20, N 1e6, T {T}, lam {lam}:', ', '.join(out))
