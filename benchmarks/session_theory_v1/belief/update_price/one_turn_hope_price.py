"""What a wrong one-turn chance costs in worth, on a supplied chain (Astra's identities, checked).

q_j: chance of a hit at link j given misses before it; a hit pays b a turn to the end.
"""
import math
import random
from fractions import Fraction as F

rng = random.Random(1)
fr = lambda: F(rng.randint(0, 20), 20)
for _ in range(500):
    n, b = rng.randint(1, 8), F(rng.randint(1, 9))
    q, qh = [fr() for _ in range(n)], [fr() for _ in range(n)]
    V, Vh = [F(0)] * (n + 1), [F(0)] * (n + 1)
    for j in reversed(range(n)):
        V[j] = q[j] * b * (n - j) + (1 - q[j]) * V[j + 1]
        Vh[j] = qh[j] * b * (n - j) + (1 - qh[j]) * Vh[j + 1]
    S, err, brier, crit, size = F(1), F(0), F(0), F(0), F(0)
    for j in range(n):
        D = b * (n - j) - Vh[j + 1]
        err += S * (qh[j] - q[j]) * D
        brier += S * (qh[j] - q[j]) ** 2
        size += S * D * D
        # A critic whose two branches are priced alike, one turn ahead: its squared miss is D^2 (qh-q)^2.
        mu0 = Vh[j + 1]
        assert (mu0 + qh[j] * D - (mu0 + q[j] * D)) ** 2 == D * D * (qh[j] - q[j]) ** 2
        # The target needs no added q; centring it by the hit keeps the mean and kills the spread.
        ys = [(q[j], mu0 + D + (q[j] - 1) * D), (1 - q[j], mu0 + q[j] * D)]
        assert ys[0][1] == ys[1][1] == mu0 + q[j] * D
        S *= 1 - q[j]
    assert err == Vh[0] - V[0] and err ** 2 <= brier * size
print("value error = sum S (qh-q) D, and squared error <= Brier excess x sum S D^2: exact on 500 chains")

# How little one-turn error buys a large value error: chance claimed .02, truly 0, 90 episodes left.
n, b, q = 90, 1.0, .02
V = 0.
for j in reversed(range(n)):
    V = q * b * (n - j) + (1 - q) * V
print(f"claimed .02, truth 0: worth overstated by {V:.1f} of {n * b:.0f}; excess Brier a turn {q * q:.4f}")
print(f"misses in a row before the log score reaches 20 to 1 against it: {math.log(20) / -math.log(1 - q):.0f}")

# Two bits, one pay a turn from the first hit.
for p in (F(1, 2), F(1, 10)):
    tied, sep = p * 2, p * 2 + (1 - p) * p
    print(f"p {p}: tied net, truly separate {tied - sep}; separate net, truly one {sep - tied}; extra Brier either way {(1 - p) * p * p}")
