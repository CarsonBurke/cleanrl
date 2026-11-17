"""Max of tags per run: maxtags.py tag1,tag2 run_dir..."""
import sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
tags = sys.argv[1].split(",")
for run in sys.argv[2:]:
    acc = EventAccumulator(run, size_guidance={"scalars": 0}); acc.Reload(); have = set(acc.Tags()["scalars"])
    out = []
    for t in tags:
        if t in have:
            ev = acc.Scalars(t); v = np.array([e.value for e in ev]); i = v.argmax()
            out.append(f"{t.split('/')[-1]} max {v[i]:.3g}@{ev[i].step/1e6:.2f}M")
    print(run.split("__")[1], " | ".join(out))
