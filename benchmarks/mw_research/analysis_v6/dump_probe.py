"""Dump all scalars of the v6 gradgae_n0 family to an npz for analysis."""
import sys
from pathlib import Path
sys.path.insert(0, "scripts")
import _runs
import numpy as np
out = {}
for suffix in ("", "_a1", "_a2", "_a3"):
    d = next(Path("runs").glob(f"HalfCheetah-v4__mwprobe_v6_gradgae_n0{suffix}__1__*"))
    s = _runs.load_scalars(d)
    key = suffix or "_a0"
    for tag, (steps, vals) in s.items():
        out[f"{key}|{tag}|s"] = steps
        out[f"{key}|{tag}|v"] = vals
np.savez("benchmarks/mw_research/analysis_v6/scalars_probe.npz", **out)
tags = sorted({k.split("|")[1] for k in out if k.startswith("_a0")})
print(len(tags)); print(tags)
print(sorted({k.split("|")[1] for k in out if k.startswith("_a2")}))
