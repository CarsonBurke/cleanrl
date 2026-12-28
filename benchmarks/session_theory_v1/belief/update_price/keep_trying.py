"""How long to keep trying when a success is worth 600 outlays at first (falling to 0 over 90 tries), under birth beliefs with the SAME first chance .02. q is fixed for life; a failure tells only that it failed."""
import numpy as np
g = 600 * (1 - np.arange(90) / 90)
def law(q, w):
    q, w = np.array(q, float), np.array(w, float); j = np.arange(90)[:, None]
    S = (w * (1 - q)**j).sum(1); return S, (w * q * (1 - q)**j).sum(1) / np.maximum(S, 1e-300)
def beta(a, b):
    p = a / (a + b + np.arange(90)); return np.concatenate([[1], np.cumprod(1 - p)[:-1]]), p
def tell(name, S, p):
    k = int((g * p > 1).argmin()); print(f"{name:36s} tries up to {k:2d}, mean {S[:k].sum():5.2f}, worth {(S * (g * p - 1))[:k].sum():6.1f} outlays, next chance after one failure {p[1]:.4f}")
    return k
tell("q = .02 for sure", *law([.02], [1])); tell("Beta(1, 49)", *beta(1, 49)); tell("Beta(.02, .98)", *beta(.02, .98))
tell("q = 1 with chance .02, else 0", *law([1 - 1e-12, 0], [.02, .98])); tell("q = .05 with chance .4, else 0", *law([.05, 0], [.4, .6]))
r = np.random.default_rng(0); ks = []
for _ in range(20000):  # any law on [0, .05] with mean .02
    q = r.random(4) * .05; w = r.dirichlet(np.full(4, .3)); m = w @ q
    q, w = (np.append(q, 0.), np.append(w * .02 / m, 1 - .02 / m)) if m >= .02 else (np.append(q, .05), np.append(w * .03 / (.05 - m), 1 - .03 / (.05 - m)))
    S, p = law(q, w); assert abs(p[0] - .02) < 1e-9; ks.append(int((g * p > 1).argmin()))
print("any belief with q at most .05 and first chance .02: tries from", min(ks), "to", max(ks))
