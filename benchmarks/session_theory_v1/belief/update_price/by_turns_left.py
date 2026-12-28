"""Worth by turns left, solved up from 0 on the lived rows with the present critic (Astra). Exact small checks."""
import numpy as np

# 1. News keeps its size by construction: the parent is fitted to its child, never the child to its parent.


# 2. One answer, but how big? One lived row x=1 -> x+=c with pay r, prior precision lam: w_h = (r + c w_{h-1})/(1+lam)
for c in (.9, 1., 1.05, 2.):
    w, r, lam, out = 0., .001, .01, []
    for h in range(1, 1001):
        w = (r + c * w) / (1 + lam)
        if h in (10, 100, 1000): out.append(f"h={h}: {w:.3g}")
    print(f"2. next feature {c} times this one, pay .001 a turn: " + ", ".join(out))

# 3. A fixed way of acting in a mixing body: worth is soon a straight line in turns left, so two heads do for all h.
rng = np.random.default_rng(0)
P = .9 * np.eye(30) + .1 * rng.dirichlet(np.ones(30) * .3, 30); r = rng.normal(size=30)
V = [np.zeros(30)]
for h in range(100_000): V.append(r + P @ V[-1])
V = np.array(V[::1])
rho = (V[-1] - V[-2]).mean(); q = V[-1] - 100_000 * rho
for h in (10, 50, 100, 1000, 50_000):
    print(f"3. turns left {h:6d}: largest miss of h*rho + q = {np.abs(V[h] - h*rho - q).max():.2e}")

# 4. Same, but the way of acting is chosen anew for each h (two acts): does the line survive?
P2 = .9 * np.eye(30) + .1 * rng.dirichlet(np.ones(30) * .3, 30); r2 = rng.normal(size=30)
v = np.zeros(30); W = [v]
for h in range(20_000): v = np.maximum(r + P @ v, r2 + P2 @ v); W.append(v)
rho = (W[-1] - W[-2]).mean(); q = W[-1] - 20_000 * rho
print("4. best act at each h: " + ", ".join(f"h={h}: miss {np.abs(W[h]-h*rho-q).max():.1e}" for h in (10, 50, 100, 1000)))
