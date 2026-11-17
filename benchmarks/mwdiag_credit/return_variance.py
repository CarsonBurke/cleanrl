"""Across-run / across-agent HalfCheetah return spread at matched steps (input to the ES SNR estimate).

For each group of runs that share an algorithm (repeats of one variant, or the agents of one population
run), report mean, across-run std of the windowed episodic return at each step, and the std of the
lifetime-mean return (mean of the curve up to that step), which is what a lifetime-mean objective sees.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from _runs import RETURN_TAG, load_scalars  # noqa: E402

ROOT = Path(__file__).resolve().parents[2] / "runs"
GROUPS = {
    "pcbatch_v1 x8 seeds": "HalfCheetah-v4__pcbatch_v1__*",
    "pcbatch_v1_off x8 seeds": "HalfCheetah-v4__pcbatch_v1_off__*",
    "pcbatch_v1_scalar x8 seeds": "HalfCheetah-v4__pcbatch_v1_scalar__*",
    "meta_writer_v3 4 agents": "HalfCheetah-v4__meta_writer_v3_*_",
}
STEPS = [250_000, 500_000, 1_000_000, 2_000_000, 4_000_000, 8_000_000]


def curve(run):
    s = load_scalars(run, {RETURN_TAG}).get(RETURN_TAG)
    return None if s is None or len(s[0]) < 20 else s


def at(steps, values, target, window=100_000):
    m = (steps > target - window) & (steps <= target + window)
    return values[m].mean() if m.sum() >= 3 and steps[-1] >= target - window else np.nan


def lifetime_mean(steps, values, target):
    if steps[-1] < target * 0.98:
        return np.nan
    grid = np.linspace(0, target, 200)
    return np.interp(grid, steps, values).mean()


runs_v3 = [p for p in ROOT.glob("HalfCheetah-v4__meta_writer_v3*__1__1793759365")]
for name, pattern in GROUPS.items():
    runs = runs_v3 if "v3" in name else sorted(ROOT.glob(pattern))
    curves = [c for c in map(curve, runs) if c is not None]
    print(f"{name}: {len(curves)} runs")
    for t in STEPS:
        r = np.array([at(*c, t) for c in curves]); r = r[np.isfinite(r)]
        lm = np.array([lifetime_mean(*c, t) for c in curves]); lm = lm[np.isfinite(lm)]
        if len(r) >= 3:
            print(f"  @{t/1e6:>5.2f}M n={len(r):2d} ret mean {r.mean():7.0f} std {r.std(ddof=1):6.0f}"
                  f" | lifetime-mean n={len(lm):2d} mean {lm.mean() if len(lm) else np.nan:7.0f}"
                  f" std {lm.std(ddof=1) if len(lm) > 1 else np.nan:6.0f}")
