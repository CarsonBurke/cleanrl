"""Late-horizon stability of a 4-agent run: python late.py <run_prefix> [<run_prefix> ...].

Per agent, over [START, END) (default 8M-20M) in BIN-wide bins (default 0.5M) of median episodic return: the mean,
the worst bin, and the deepest drawdown (running peak minus later trough). Population rows average the agents.
"""
import glob
import os

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

START, END, BIN = (float(os.environ.get(k, d)) for k, d in (("START", 8e6), ("END", 20e6), ("BIN", 0.5e6)))
edges = np.arange(START, END + 1, BIN)


def binned(run):
    ea = EventAccumulator(run, size_guidance={"scalars": 0})
    ea.Reload()
    events = ea.Scalars("charts/episodic_return")
    s = np.array([e.step for e in events])
    v = np.array([e.value for e in events])
    return np.array([np.median(v[(s >= a) & (s < b)]) if ((s >= a) & (s < b)).any() else np.nan
                     for a, b in zip(edges[:-1], edges[1:])])


for prefix in os.sys.argv[1:]:
    rows = []
    for suffix in ("", "_a1", "_a2", "_a3"):
        runs = sorted(glob.glob(f"runs/HalfCheetah-v4__{prefix}{suffix}__1__*"))
        if not runs:
            continue
        b = binned(runs[-1])
        b = b[np.isfinite(b)]
        if not len(b):
            continue
        peak = np.maximum.accumulate(b)
        rows.append((b.mean(), b.min(), (peak - b).max(), len(b)))
    if rows:
        r = np.array(rows)
        print(f"{prefix:34s} bins {int(r[:, 3].min()):2d}  mean {r[:, 0].mean():6.0f}  worst-bin {r[:, 1].mean():6.0f}"
              f"  drawdown {r[:, 2].mean():6.0f}  per-agent drawdown " + "/".join(f"{x:.0f}" for x in r[:, 2]))
