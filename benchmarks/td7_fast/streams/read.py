"""Pay per life step by quarter of the 200k steps, for every run of run.sh, and whether the two groups differ (exact permutation test on the means)."""

import glob
from itertools import combinations

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ENDS = (50000, 100000, 150000, 200000)


def runs(kind):
    out = []
    for stream in range(101, 109):
        folder = sorted(glob.glob(f"runs/HalfCheetah-v4__td7_streams_{kind}_{stream}__1__*"))[-1]
        log = EventAccumulator(folder, size_guidance={"scalars": 0})
        log.Reload()
        step, pay = np.array([(x.step, x.value) for x in log.Scalars("life/mixed_return")]).T
        estep, evals = np.array([(x.step, x.value) for x in log.Scalars("charts/episodic_return")]).T
        out.append([pay[(step >= a) & (step < b)].sum() / 1000 for a, b in zip((0, *ENDS), ENDS)] + [pay[step < ENDS[-1]].sum() / 1000, evals[estep >= 150000].mean()])
    return np.array(out)


old, new = runs("old"), runs("stack")
print("thousands of pay; mean and scatter (sd) of 8 runs; p: share of the 12,870 ways to split the 16 runs that part them at least this far")
for i, name in enumerate(["0-50k", "50-100k", "100-150k", "150-200k", "whole life", "evaluations from 150k"]):
    a, b = old[:, i], new[:, i]
    both, gap = np.concatenate([a, b]), abs(a.mean() - b.mean())
    p = np.mean([abs(both[list(c)].sum() / 8 - (both.sum() - both[list(c)].sum()) / 8) >= gap - 1e-9 for c in combinations(range(16), 8)])
    se = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 8)
    print(f"{name:22s} old {a.mean():8.1f} ({a.std(ddof=1):6.1f})  stack {b.mean():8.1f} ({b.std(ddof=1):6.1f})  stack - old {b.mean() - a.mean():+7.1f} +- {2.14 * se:.1f} ({(b.mean() / a.mean() - 1):+.1%})  p {p:.3f}")
print("whole life, old  ", *np.sort(old[:, 4]).round())
print("whole life, stack", *np.sort(new[:, 4]).round())
