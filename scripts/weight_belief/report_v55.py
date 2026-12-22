"""Compare live and erased lifetimes, and sigma within and across lifetimes.

python -m scripts.weight_belief.report_v55 v55_plain_mixed v55_scaled_mixed v53_adaptive_mixed
"""
import re
import sys
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TASKS = ("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4")

for pattern in sys.argv[1:]:
    for run in sorted(Path("runs").glob(f"*__{pattern}*")):
        events = EventAccumulator(str(run), size_guidance={"scalars": 0})
        events.Reload()
        tags = set(events.Tags()["scalars"])
        if "evolution/generation" not in tags:
            continue
        gen = events.Scalars("evolution/generation")[-1].value
        print(f"\n{run.name}  gen {gen:.0f}  SPS {events.Scalars('charts/SPS')[-1].value:.0f}")
        for task in TASKS:
            saved = sorted(int(m[1]) for f in run.glob(f"{task}_live_*.npy")
                           if (m := re.fullmatch(rf"{task}_live_(\d+)\.npy", f.name)))
            for g in saved[-4:]:
                live, erase = (np.load(run/f"{task}_{k}_{g}.npy") for k in ("live", "erase"))
                gap = (live[1:]-erase[1:]).mean(0)
                print(f"  {task:15} {g:5} live {live.mean(1).round().astype(int)} erased5 {erase[-1].mean():6.0f}"
                      f"  live-erased(2-5) {gap.mean():7.0f} ± {gap.std(ddof=1)/len(gap)**.5:.0f}")
            for tag in ("alpha_mean", "sigma/before_episode_1", "sigma/life_ratio", "writes/cosine_with_birth"):
                if f"{task}/{tag}" in tags:
                    v = np.array([e.value for e in events.Scalars(f"{task}/{tag}")])
                    parts = [c.mean() for c in np.array_split(v, min(6, len(v)))]
                    print(f"    {task[:6]} {tag:26}", " ".join(f"{c:.4g}" for c in parts))
