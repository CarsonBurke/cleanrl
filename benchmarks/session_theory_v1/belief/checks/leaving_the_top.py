"""When does the objective itself leave the greedy act? One place, pay g + K th a - K a^2/2.

Latent (level g, top th), Gaussian. n later uses pay the best act under the memory.
News of one row, exact: F = v'Mv/(2S), M = P B P, S = R + v'Pv, v = (1, K a).
1. F against conditioning outright, random P, B, v, R.
2. Independent level: news minus cost bends up at a = 0 exactly when n (K C)^2 > S0,
   C the variance of the top, S0 that of the row at a = 0.
3. Level already known (S0 -> 0): the news of a vanishing departure does not vanish.
"""
import numpy as np

rng = np.random.default_rng(1)
gap = 0.0
for _ in range(500):
    L, D = rng.normal(size=(5, 5)), rng.normal(size=(2, 5))
    P, B, v, R = L @ L.T, D.T @ D, rng.normal(size=5), rng.uniform(0, 1)
    S = R + v @ P @ v
    after = P - np.outer(P @ v, P @ v) / S
    gap = max(gap, abs(np.trace((P - after) @ B) / 2 - v @ P @ B @ P @ v / (2 * S)))
print("closed form against conditioning, worst gap", gap)
assert gap < 1e-9


def net(a, K, C, S0, n):
    return n * K * (K * C * a) ** 2 / (2 * (S0 + K**2 * C * a**2)) - K * a**2 / 2


agree = 0
for _ in range(2000):
    K, C, S0 = np.exp(rng.normal(size=3))
    n = rng.integers(1, 200)
    margin = n * (K * C) ** 2 / S0
    if abs(np.log(margin)) < 0.02:
        agree += 1
        continue
    a = 1e-4 * np.sqrt(S0 / C) / K
    agree += (net(a, K, C, S0, n) > 0) == (margin > 1)
print("sign of the bend told by n (K C)^2 > S0:", agree, "of 2000")
assert agree == 2000
for S0 in (1e-2, 1e-4, 1e-8):
    a = 10 * np.sqrt(S0)
    print(f"level variance {S0:.0e}: departure {a:.0e} costs {a*a/2:.1e}, brings {net(a,1,1,S0,1)+a*a/2:.3f} a later use")
# Correlated example: slope rho(1-rho^2), bend (1-rho^2)(1-4rho^2)
for rho in (0.2, 0.7):
    F = lambda a: (rho + a) ** 2 / (2 * (1 + 2 * rho * a + a * a))
    h = 1e-4
    assert abs((F(h) - F(-h)) / (2 * h) - rho * (1 - rho**2)) < 1e-6
    assert abs((F(h) - 2 * F(0) + F(-h)) / h**2 - (1 - rho**2) * (1 - 4 * rho**2)) < 1e-5
print("correlated example agrees")
