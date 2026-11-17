"""Print selected scalar tags of a run dir at a few step fractions: tags.py RUN_DIR tag1,tag2 [points]."""
import sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
run, tags = sys.argv[1], sys.argv[2].split(",")
points = int(sys.argv[3]) if len(sys.argv) > 3 else 6
acc = EventAccumulator(run, size_guidance={"scalars": 0}); acc.Reload()
have = set(acc.Tags()["scalars"])
for tag in tags:
    if tag not in have:
        print(tag, "MISSING"); continue
    ev = acc.Scalars(tag); s = np.array([e.step for e in ev]); v = np.array([e.value for e in ev])
    chunks = np.array_split(np.arange(len(v)), points)
    print(f"{tag:45s}", " ".join(f"{s[c[-1]]/1e6:.1f}M:{v[c].mean():.4g}" for c in chunks if len(c)))
