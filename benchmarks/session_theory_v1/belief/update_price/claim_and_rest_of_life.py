"""How far does a life's average claimed pay rho, at each checkpoint, stand below what that same life went on to earn?

rho is the pay a turn the critic claims for the rule as it stands; it is not taught to count what the life will yet learn.
Shown in points an episode: 1000 rho; the mean return of all later episodes to the 100th; the next episode's return.  Saved rows only, no guess
fixed beforehand: written down after a first look.  Argument: natural or old.
"""
import sys

import numpy as np
import torch

HOME, EPS = "/var/tmp/oab/lead", (2, 5, 10, 15, 19, 29, 39, 49)
lives = torch.load(f"{HOME}/how_unsure/{sys.argv[1]}.pt", map_location="cpu", weights_only=False)["lives"]
load = lambda n, f: torch.load(f"{HOME}/{n}/{f}.pt", map_location="cpu", weights_only=False, mmap=True)
R = np.array([load(n, "life_rows")["R"].float().numpy().reshape(100, 1000).sum(1) for n in lives])
claim = np.array([[load(n, f"ckpt_ep{e:02d}")["rho"] * 1000 for e in EPS] for n in lives])
rest, then = np.array([[r[e + 1 :].mean() for e in EPS] for r in R]), np.array([[r[e + 1] for e in EPS] for r in R])
se = lambda x: x.std(0, ddof=1) / len(x) ** .5
print(f"{sys.argv[1]}, {len(lives)} lives, after episodes {EPS}; mean return: first 50 {R[:, :50].mean():.0f}, all 100 {R.mean():.0f}")
for name, x in (("claimed", claim), ("next episode", then), ("rest of life", rest), ("rest less claimed", rest - claim), ("its standard error", None)):
    print(f"  {name:18s}", " ".join(f"{v:6.0f}" for v in (se(rest - claim) if x is None else x.mean(0))))
print("  lives where the rest beats the claim:", (rest > claim).sum(0), f"| claimed less next, life means {(claim - then).mean():.0f} ± {se((claim - then).mean(1)):.0f}")
