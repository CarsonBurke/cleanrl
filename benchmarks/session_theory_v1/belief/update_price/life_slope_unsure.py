"""The body of life_slope_trap.py, but the agent does not know where paying acts begin: a threshold uniform on (m, 1), m the furthest act tried so far without pay.

Act a = clip(mu + .1 Z, -1, 1), first-turn pay 1{paid} - .1 a^2; D is what the rest of the life gains from having found a paying act now.
Belief-averaged worth of the mean: (1 + D) E(|a| - m)+ / (1 - m) - .1 E a^2 + what does not depend on mu when the furthest act is unchanged.
Printed: the smallest D at which its slope points outward. What a failure teaches is left out. A large D is not to be had when the agent goes on well: the same find can be made next turn (see SECOND_AGENT.md).
"""
import numpy as np
from scipy.stats import norm
from scipy.integrate import quad

S = .1
def dp(mu, m):
    P = norm.cdf
    return (P((1 - mu) / S) - P((m - mu) / S) - P((-m - mu) / S) + P((-1 - mu) / S)) / (1 - m)
def dc(mu):
    return 2 * quad(lambda z: (mu + S * z) * norm.pdf(z), max((-1 - mu) / S, -12), min((1 - mu) / S, 12))[0]
def p(mu, m):
    f = lambda z: max(abs(min(max(mu + S * z, -1), 1)) - m, 0) / (1 - m) * norm.pdf(z)
    return quad(f, -10, 10, limit=400, points=[x for x in ((m - mu) / S, (-m - mu) / S, (1 - mu) / S) if abs(x) < 10])[0]
print("untried m=0, mean 0: curve of the chance", 2 * norm.pdf(0) / S, "against a cost of .2")
for m in (0., .1, .2, .3, .4):
    row = []
    for mu in (.01, .05, .1, .2):
        h = 1e-4
        assert abs((p(mu + h, m) - p(mu - h, m)) / (2 * h) - dp(mu, m)) < 1e-3
        row.append(f"{max(.1 * dc(mu) / dp(mu, m) - 1, 0):9.3g}")
    print(f"furthest failed act {m:.1f}: D needed at mean .01/.05/.1/.2:", *row)
