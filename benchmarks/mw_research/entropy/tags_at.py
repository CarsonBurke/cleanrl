"""tags_at.py <glob> <tag,...> <steps,...> [--agents]: per-run tag means in +-window around each step (scripts/_runs)."""
import sys, glob
from pathlib import Path
sys.path.insert(0, "scripts")
import numpy as np
from _runs import load_scalars

pattern, tags = sys.argv[1], sys.argv[2].split(",")
steps = [float(s.replace("M", "e6").replace("k", "e3")) for s in sys.argv[3].split(",")]
win = 2e5
for d in sorted(glob.glob(f"runs/{pattern}")):
    s = load_scalars(Path(d), set(tags))
    print(d.split("__")[1])
    for tag in tags:
        if tag not in s:
            continue
        st, v = s[tag]
        vals = []
        for t in steps:
            m = (st > t - win) & (st <= t + win)
            vals.append(f"{v[m].mean():.4g}" if m.any() else "--")
        print(f"  {tag:34s} " + " ".join(f"{x:>9s}" for x in vals))
