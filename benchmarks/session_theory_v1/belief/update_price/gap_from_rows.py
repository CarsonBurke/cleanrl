"""Can one life's rows teach the gap between two acts? Exact figures, illustrative laws.

(a) Random finite body: the pair recursion equals the difference of values.
(b) Rows noise needed for the new_ground.py example.
(c) Weight blow-up when pricing a shifted Gaussian act law from rows of another.
"""
import numpy as np

rng = np.random.default_rng(0)
nz, na, H = 7, 3, 12
K = rng.dirichlet(np.ones(nz), (nz, na)); r = rng.normal(size=(nz, na)); pi = rng.integers(na, size=nz)
V, D, i = np.zeros(nz), np.zeros((nz, nz)), np.arange(nz)
for _ in range(H):
    # product coupling of the two children: E D(z+, w+)
    D = r[i, pi][:, None] - r[i, pi][None] + K[i, pi] @ D @ K[i, pi].T
    V = r[i, pi] + K[i, pi] @ V
print("pair recursion minus value difference, largest:", np.abs(D - (V[:, None] - V[None])).max())

p, cost, n = 1 - .98 ** (1 / 1000), .61, 90_000
hit, left = 4 + 1 / 15, 172_467.1        # after a hit: ordinary pay; after a miss: the claim that remains
GU = hit * (n - 1) - left
sd, gap = np.sqrt(p * (1 - p)) * GU, p * GU - cost
print(f"gap {gap:.2f}, noise of one row's label {sd:.0f}, rows for one standard error {(sd / gap) ** 2:,.0f}, "
      f"for two {(2 * sd / gap) ** 2:,.0f}; the life has {n:,}")
for d in (.5, 1, 2, 3, 5):
    print(f"act law moved by {d} widths: mean squared weight {np.exp(d * d):.3g}")
