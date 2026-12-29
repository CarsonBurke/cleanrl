"""Check of item 180: one body theta in [0,1], the interval that holds it shrinks for ever, so no memory ever repeats.
Each question: cut T uniform in the interval, price z in {2,-2,-1/2}; act 1 pays z and shows the side H; the answer pays vH.
Critic: Q2 - a z = c1*a + c0*(1-a)*|X|, coefficients fitted to finished answers' worth on the acts really taken; blind: no |X|."""
import numpy as np


def life(M, blind, noise, n=40000, seed=1):
    r = np.random.default_rng(seed)
    th, lo, hi = r.random(n), np.zeros(n), np.ones(n)
    xy, xx = np.zeros(n), np.zeros(n)  # beta by regression of pay on v X'
    s1, k1, s0, k0 = (np.zeros(n) for _ in range(4))  # rows of act 1; rows of act 0
    reg, out = np.zeros(n), {}
    for m in range(1, M + 1):
        T, z = lo + (hi - lo) * r.random(n), r.choice([2., -2., -.5], n)
        H = np.where(th < T, 1, -1)
        X = 2 * (T - lo) / (hi - lo) - 1
        be = np.divide(xy, xx, out=np.zeros(n), where=xx > 0)
        c1 = be * (k1 > 0)
        c0 = be * np.divide(s0, k0, out=np.zeros(n), where=k0 > 0) if blind else be * (k0 > 0) * np.abs(X)
        a = z + c1 - c0 > 0
        reg += np.maximum(z + 1, np.abs(X)) - np.where(a, z + 1, np.abs(X))
        Xn = np.where(a, H, X); v = np.where(Xn >= 0, 1, -1); y = v * H + noise * r.standard_normal(n)
        # without noise the last pay settles beta at once (Y = beta v H); with noise regress on v H, H being public afterwards
        xy += y * v * H; xx += 1
        k1 += a; k0 += ~a; s0 += np.where(a, 0, np.abs(X))
        hi, lo = np.where(H > 0, T, hi), np.where(H > 0, lo, T)
        if m in (5, 10, 20, 40): out[m] = f"{reg.mean():.3f}±{reg.std() / n**.5:.3f}"
    return out, float(np.median(hi - lo))


for nz in (0., 1.):
    for b in (False, True):
        print(f"pay noise {nz} {'blind' if b else 'sees |X|'}:", *life(40, b, nz))
print("exact: sees -> 1/6 =", round(1 / 6, 3), "| blind at least M/24 =", [round(m / 24, 3) for m in (5, 10, 20, 40)])
