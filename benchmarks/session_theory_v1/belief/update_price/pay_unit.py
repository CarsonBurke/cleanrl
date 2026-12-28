"""What is the right unit for 'how much better could a new way be' (l)? Saved ep returns of stuck and level lives.

Pay may be rescaled and shifted (fixed life) without changing the problem, so the unit must be a spread, not a level.
within  : spread of pay from turn to turn inside the present way (last episode)
between : spread of episode pay over episodes since birth (each episode counted as one way: crude, and counts repeats)
Belief for the between unit: a new way is one more draw, scale and centre unknown (Student t, closed form).
Hope = E(new - now)+ per turn; price per turn = E(now - new)+. Descriptive only: exchangeable ways is a premise.
"""
import glob, os, sys
import numpy as np
import torch
from scipy.stats import t as T
sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import classify_life_end, short_life_name

SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
res = {}
for p in sorted(glob.glob("/var/tmp/oab/lead/one_life_*/life_rows.pt")):
    if any(k in p for k in SKIP): continue
    row = torch.load(p, map_location="cpu", weights_only=False)
    if len(row["S"]) < 80000: continue
    R = row["R"].numpy().reshape(-1)[:100000].reshape(-1, 1000); er = R.mean(1)
    c = classify_life_end(row["S"].numpy(), np.asarray(row["ep_returns"], float))
    for k in (5, 10, 20, 50, 90):
        x = er[:k]; now = x[-1]; m, s = x.mean(), x.std(ddof=1) * (1 + 1 / k) ** .5; nu = k - 1
        z = (now - m) / s
        up = s * (T.pdf(z, nu) * (nu + z * z) / (nu - 1) - z * T.sf(z, nu))   # E(new-now)+
        down = up + (now - m)
        chance = T.sf((5.83 - m) / s, nu)
        res.setdefault((c, k), []).append((now, R[k - 1].std(), x.std(ddof=1), chance, up * (len(er) - k - 1) / max(down, 1e-9)))
print("class     ep | pay now, within, between (per turn) | chance new way >= 5.83 | later gain / price of one episode")
for (c, k), v in sorted(res.items()):
    if c in ("on_back", "level"):
        v = np.array(v); q = np.median(v, 0)
        print(f"{c:8s} {k:3d} n={len(v):2d} | {q[0]:5.2f} {q[1]:5.2f} {q[2]:5.2f} | {q[3]:.2e} (min {v[:,3].min():.0e} max {v[:,3].max():.0e}) | {q[4]:7.1f} (min {v[:,4].min():.1f})")
