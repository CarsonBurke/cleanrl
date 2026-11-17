"""Print selected scalar tags of runs at matched steps: dump_tags.py <pattern> <tag,...> <steps,...>."""
import glob, sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

pattern, tags, steps = sys.argv[1], sys.argv[2].split(","), [float(s.replace("M", "e6")) for s in sys.argv[3].split(",")]
for d in sorted(glob.glob(f"runs/HalfCheetah-v4__{pattern}__1__*")):
    e = EventAccumulator(d, size_guidance={"scalars": 0}); e.Reload()
    print(d.split("__")[1])
    for tag in tags:
        if tag not in e.Tags()["scalars"]:
            continue
        ev = e.Scalars(tag); s = np.array([x.step for x in ev]); v = np.array([x.value for x in ev])
        vals = []
        for t in steps:
            m = (s > t - 2.5e5) & (s <= t + 2.5e5)
            vals.append(f"{v[m].mean():.4g}" if m.any() else "--")
        print(f"  {tag:40s} " + " ".join(f"{x:>10s}" for x in vals))
