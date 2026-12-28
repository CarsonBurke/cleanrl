"""Would forgetting everything pay? A fresh life in the same body under the same setting stands in for a stuck life with its memory emptied at episode k:
sum of a life's first 100-k episodes less a stuck life's own last 100-k. Saved lives only; all share one birth seed, so lives of one setting are near copies."""
import sys, os, glob, torch, numpy as np
sys.path[:0] = ["/var/tmp/oab/neon", os.getcwd()]
from collections import defaultdict
from small_cases_vs_escape import LEAD, short_life_name, config_group, classify_life_end
skip = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
G = defaultdict(list)
for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
    b = os.path.basename(os.path.dirname(p))
    if any(t in b for t in skip): continue
    row = torch.load(p, map_location="cpu", weights_only=False)
    if len(row["S"]) < 80000: continue
    er = np.asarray(row["ep_returns"], float); n = short_life_name(b)
    G[config_group(n)].append((n, classify_life_end(row["S"].numpy(), er), er))
print("lives", sum(map(len, G.values())))
for g, L in sorted(G.items()):
    kinds = [k for _, k, _ in L]; out = {k: kinds.count(k) for k in sorted(set(kinds))}
    line = f"{g:28s} {out}"
    stuck = [er for _, k, er in L if k == "on_back"]
    if stuck:
        for k in (10, 50, 80):
            n = 100-k; f = np.mean([er[:n].sum() for _, _, er in L]); s = np.mean([er[-n:].sum() for er in stuck])
            line += f"  | from ep {k}: {f-s:+9,.0f}"
    print(line)
