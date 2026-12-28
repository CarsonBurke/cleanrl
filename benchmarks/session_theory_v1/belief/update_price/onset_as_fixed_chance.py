"""Does 'each life has one fixed chance per opening' fit the onset counts?

Counts are failures before onset, from Neon's onset_hazard_audit.py (33 saved
lives, one birth seed, dependent settings). A descriptive fit, not a test of
cause: a rule that drifts, and openings that shorten, bend the curve as well.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln

DATA = {  # failures before onset, lives still without it after 100
    "20 turns >1.0": ([0] * 20 + [1] * 2 + [2, 3, 8, 19, 31, 70], 5),
    "20 turns >1.5": ([0] * 15 + [1] * 3 + [2] * 2 + [4] * 3 + [6, 15], 8),
    "50 turns >1.0": ([0] * 15 + [1] * 5 + [2] + [4] * 3 + [8], 8),
}
BINS = [(0, 0), (1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 99)]
for name, (k, cens) in DATA.items():
    k = np.array(k)
    def nll(x):
        a, b = np.exp(x)
        return -(betaln(a + 1, b + k) - betaln(a, b)).sum() - cens * (betaln(a, b + 100) - betaln(a, b))
    fit = min((minimize(nll, [i, j], method="Nelder-Mead") for i in (-2, 0) for j in (-2, 0, 2)), key=lambda r: r.fun)
    a, b = np.exp(fit.x)
    q = len(k) / (len(k) + k.sum() + 100 * cens)
    same = -(len(k) * np.log(q) + (k.sum() + 100 * cens) * np.log(1 - q))
    print(f"{name}: Beta({a:.2f}, {b:.2f}) nll {fit.fun:.1f}; one chance for all lives q={q:.4f} nll {same:.1f}")
    for lo, hi in BINS:
        risk = sum((k >= j).sum() + cens for j in range(lo, hi + 1))
        d = ((k >= lo) & (k <= hi)).sum()
        exp = sum(((k >= j).sum() + cens) * a / (a + b + j) for j in range(lo, hi + 1))
        print(f"   k {lo:2d}..{hi:2d}: seen {d:2d} of {risk:3d}   fit {exp:5.1f}")
    # chance of at least one onset in the last 50 openings for a life that failed 50
    print("   P(onset in openings 50..99 | none before):", round(1 - np.exp(betaln(a, b + 100) - betaln(a, b + 50)), 3))
