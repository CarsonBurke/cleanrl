"""Exact mean and variance of the credit at long lifetimes by a two-moment recursion on counts, for learners that see only counts."""
import sys
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[2] / "regret_drop_v1"))
from exact import TwoUnknown, solve, thompson

def moments(H, pol, kind):
    """Var of the signal given the arm of life 0, averaged over arms, and the two arms' means.
    States [n1,s1,s2]; X[a] holds the first two moments of what is still to come after pulling a, before its outcome."""
    env = TwoUnknown(H); nxt = None
    for t in reversed(range(H)):
        mu = env.mu(t); out = []
        for a in (0, 1):
            m = mu[a]
            if t == H - 1:
                base1 = base2 = lambda o: 0 * m
            # branch over outcome, then over the next arm
            M1 = M2 = 0 * m
            for o in (0, 1):
                q = m if o else 1 - m
                ix = ((slice(1, None), slice(o, None if o else -1), slice(None, -1)) if a == 0 else
                      (slice(None, -1), slice(None, -1), slice(o, None if o else -1)))
                sh = lambda X: np.pad(X, ((0, 1),) * 3, mode="edge")[ix]
                r = float(o) if kind == "raw" else 0.0
                if t == H - 1:
                    M1 = M1 + q * r; M2 = M2 + q * r * r; continue
                mn = [sh(x) for x in env.mu(t + 1)]; p = sh(pol[t + 1]); w = H - t - 1
                for b in (0, 1):
                    pb = p if b == 0 else 1 - p
                    if kind == "raw": inc = r
                    elif kind == "realised": inc = w * (mn[b] - mn[a])
                    elif kind == "sumG": inc = mn[b]
                    x1, x2 = sh(nxt[b][0]), sh(nxt[b][1])
                    M1 = M1 + q * pb * (inc + x1); M2 = M2 + q * pb * (inc * inc + 2 * inc * x1 + x2)
            out.append((M1, M2))
        nxt = out
    z = (0, 0, 0); p0 = pol[0][z]
    add = {"raw": 0, "realised": H * .5, "sumG": .5}[kind]
    return [nxt[a][0][z] + add for a in (0, 1)], p0 * (nxt[0][1][z] - nxt[0][0][z] ** 2) + (1 - p0) * (nxt[1][1][z] - nxt[1][0][z] ** 2)

for H in (8, 20, 60):
    env = TwoUnknown(H); g = solve(env, "greedy")
    L = dict(greedy=g, optimal=solve(env, "optimal"), thompson=thompson(env), eps_greedy=[.1 * .5 + .9 * x for x in g])
    for k, pol in L.items():
        res = {s: moments(H, pol, s) for s in ("raw", "realised", "sumG")}
        print(f"H={H:<3} {k:<11} mean {res['raw'][0][0]:.6f} err {max(abs(res[s][0][0]-res['raw'][0][0]) for s in res):.0e}  Var raw {res['raw'][1]:8.3f}  credit {res['realised'][1]:8.3f}  sum of J {res['sumG'][1]:8.3f}")
