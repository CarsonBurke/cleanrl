"""Per-arm, per-agent trajectories of return and the write's policy-space KL for the v12 trust-region arms."""
import glob
import sys

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ARMS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["kl0", "kl01", "kl003", "online01", "online03"]
EDGES = np.arange(0, 8.5e6, 1e6)


def binned(events, edges):
    steps = np.array([e.step for e in events]); values = np.array([e.value for e in events])
    return [values[(steps >= a) & (steps < b)].mean() if ((steps >= a) & (steps < b)).any() else np.nan
            for a, b in zip(edges[:-1], edges[1:])]


for arm in ARMS:
    prefix = f"runs/HalfCheetah-v4__mwdiag_trust_{arm}"
    for d in sorted(glob.glob(f"{prefix}__1__*") + glob.glob(f"{prefix}_a*__1__*")):
        ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
        tags = ea.Tags()["scalars"]
        name = d.split("__")[1]
        print(name)
        for tag in ("charts/episodic_return", "write/proposed_kl", "write/kl", "write/trust_active"):
            if tag in tags:
                print(f"  {tag:24s}", " ".join(f"{v:9.3g}" for v in binned(ea.Scalars(tag), EDGES)))
