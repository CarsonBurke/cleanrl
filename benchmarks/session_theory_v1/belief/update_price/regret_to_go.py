"""Expected regret still to come, K_h = h E[best rate | memory] - V_h, in two bodies with the same mean best rate 1.
Threshold: theta uniform, fresh start x each turn, claim a = P(x <= theta), pay 1-(a-y)^2. Needle: pay 1 iff a = theta."""
import numpy as np

rng = np.random.default_rng(0)
lives, H = 40_000, 300
th = rng.random(lives); lo, hi = np.zeros(lives), np.ones(lives); loss = np.zeros((H, lives))
for j in range(H):
    x = rng.random(lives); a = np.clip((hi - x) / (hi - lo), 0, 1); y = x <= th
    loss[j] = (a - y) ** 2
    lo = np.where(y, np.maximum(lo, x), lo); hi = np.where(y, hi, np.minimum(hi, x))
K = loss.cumsum(0); harm = np.cumsum(1 / np.arange(1, H + 2))
for h in (1, 10, 100, 300):
    print(f"turns {h:3d}: threshold lived {K[h-1].mean():.4f} +- {K[h-1].std()/lives**.5:.4f}, formula {(harm[h]-1)/3:.4f}; needle {h}")
