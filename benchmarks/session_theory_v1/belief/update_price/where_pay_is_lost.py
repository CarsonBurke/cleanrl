"""Where do the saved lives lose their pay?  Returns of 100 episodes only; no fitting.

Against a yardstick M a turn-for-turn: loss = M*100 - sum of returns, split without remainder into
  before:  episodes before the life first runs (return >= 2000 in 3 episodes running),
  climb:   from there, M' - return, where M' is the life's own best mean of 10 episodes in a row,
  top:     from there, M - M'.
A life that never runs loses all of it "before".  Yardsticks: the best ten-episode mean in this set,
and 12,000 as a stand-in for a much better way.  Neither is the Bayes optimum.
"""
import glob
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path[:0] = [os.getcwd(), "/var/tmp/oab/neon"]
from small_cases_vs_escape import LEAD, config_group, short_life_name  # noqa: E402

SKIP = ("handover", "routes", "newborn", "fresh", "neural_v4", "v4_long", "v4_random", "v4_u2h1a1", "one_life_v6")
lives = []
for p in sorted(glob.glob(os.path.join(LEAD, "*", "life_rows.pt"))):
    bn = os.path.basename(os.path.dirname(p))
    if any(k in bn for k in SKIP):
        continue
    r = np.asarray(torch.load(p, map_location="cpu", weights_only=False, mmap=True)["ep_returns"], float)
    if len(r) >= 95:
        nm = short_life_name(bn)
        lives.append((config_group(nm), nm, r[:100]))
best10 = lambda r: np.convolve(r, np.ones(10) / 10, "valid").max()
top = max(best10(r) for _, _, r in lives)
print(f"{len(lives)} lives; best ten-episode mean {top:.0f}")


def split(r, M):
    ok = np.convolve(r >= 2000, np.ones(3), "valid") == 3
    k = int(ok.argmax()) if ok.any() else len(r)
    own = best10(r[k:]) if len(r) - k >= 10 else (r[k:].mean() if k < len(r) else M)
    parts = np.array([(M - r[:k]).sum(), (own - r[k:]).sum(), (M - own) * (len(r) - k)])
    assert abs(parts.sum() - (M - r).sum()) < 1e-6 * M * 100
    return k, own, parts


for M in (top, 12000.):
    by = defaultdict(list)
    for cfg, nm, r in lives:
        k, own, parts = split(r, M)
        by[cfg].append((k, own, r.sum(), *parts))
    print(f"\nyardstick {M:.0f} an episode, {M * 100 / 1e3:.0f}k a life.  Thousands of pay, mean over lives")
    print(f"{'setting':22s} n never  start   own top  life pay | before  climb    top")
    for cfg, v in sorted(by.items(), key=lambda kv: -np.mean([x[2] for x in kv[1]])):
        a = np.array(v)
        ran = a[:, 0] < 95
        print(f"{cfg:22s} {len(a)}  {int((~ran).sum())}   {np.median(a[:, 0]):5.0f}  {a[ran, 1].mean() if ran.any() else 0:8.0f}  {a[:, 2].mean() / 1e3:8.0f} | "
              + "  ".join(f"{x / 1e3:5.0f}" for x in a[:, 3:].mean(0)))
    a = np.array([x for v in by.values() for x in v])
    s = a[:, 3:].sum(0)
    print("all lives: share of loss before / climb / top:", " / ".join(f"{x:.0%}" for x in s / s.sum()),
          f"; lives that never run carry {a[a[:, 0] >= 95, 3:].sum() / s.sum():.0%}")

never = [c for c in {c for c, _, _ in lives} if all(split(r, top)[0] < 95 for cc, _, r in lives if cc == c)]
R = np.array([r for c, _, r in lives if c in never])
late = np.array([r for c, _, r in lives if c in never and split(r, top)[0] < 60])
print(f"\nsettings with no stuck life: {len(never)}, {len(R)} lives; of these {len(late)} run by episode 60")
print("mean return by ten episodes (those):", " ".join(f"{x:.0f}" for x in late.reshape(len(late), 10, 10).mean((0, 2))))
g = late[:, 90:].mean(1) - late[:, 70:80].mean(1)
print(f"gain from episodes 70-79 to 90-99: mean {g.mean():.0f}, sd between lives {g.std(ddof=1):.0f}, rising in {(g > 0).sum()}/{len(g)}")
x = np.arange(60)
res = late[:, 40:] - np.array([np.polyval(np.polyfit(x, r, 1), x) for r in late[:, 40:]])
print(f"spread of single episodes about each life's own line, last 60: sd {res.std():.0f}; worst tenth against its median {np.mean([np.median(r) - np.quantile(r, .1) for r in late[:, 40:]]):.0f}")
