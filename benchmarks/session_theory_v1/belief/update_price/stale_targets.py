"""One life, pay 1 a turn, nothing to choose: how much of the pay to come does each write claim?

Truth: worth with n turns left = n. The critic can state it exactly: worth = w x, x = n/N, w = N.
(a) one-row write: each row's target uses the critic of its own moment and is never looked at again.
(b) agreement write: the w for which every lived row agrees with the *present* critic, same rows, same prior.
Prior: w ~ 0 with precision q (row unit 1). Exact recursions, no randomness.
"""
import numpy as np

for N in (1_000, 100_000):
    for q in (1., 1 / N ** 2):
        w, A, Sxx, Sx = 0., q, q, 0.
        marks, out = {N // 100, N // 10, N // 2, N - 1}, []
        for t in range(N):
            n = N - t
            x, xn = n / N, (n - 1) / N
            y = 1 + w * xn
            A += x * x
            w += x * (y - x * w) / A
            Sxx += x * (x - xn); Sx += x
            if t in marks:
                out.append(f"turn {t:6d}: one-row {w/N:8.5f}, agreement {Sx/Sxx/N:7.4f}")
        print(f"life {N}, prior precision {q:g} | share of the true worth claimed | " + " | ".join(out))
