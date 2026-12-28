"""Share of a birth hope left in the claim for STAYING in a well-lived way, solved up over h turns left.
p = share of the birth claim a single fit leaves at the next place there (0 = fully known)."""
import numpy as np

share = lambda p, h: 1 - (1 - p) * (1 - (1 - p) ** h) / (h * p)
for h in (1_000, 90_000):
    print(f"turns left {h:6d}: " + ", ".join(f"p={p:g}: {share(p, h):.3f}" for p in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)))
# recursion against closed form on a random substochastic law
rng = np.random.default_rng(0); P = rng.dirichlet(np.ones(6), 6) * rng.uniform(.9, 1, (6, 1)); d = np.zeros(6); one = np.ones(6)
for h in range(1, 201): d = h * (1 - P @ one) + P @ d
s, v = 0, one
for _ in range(200): v = P @ v; s = s + v
print("recursion vs closed form:", np.abs(d - (200 - s)).max())
