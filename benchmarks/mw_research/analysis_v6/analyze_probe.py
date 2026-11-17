"""Tabulate probe_log.pt: per-agent columns over iterations [lo, hi]."""
import sys
import numpy as np
import torch
log = torch.load("benchmarks/mw_research/analysis_v6/probe_out/probe_log.pt", weights_only=False)
agent = int(sys.argv[1]); lo, hi = int(sys.argv[2]), int(sys.argv[3])
keys = sys.argv[4].split(",")
print("it   step    " + " ".join(f"{k[:11]:>11}" for k in keys))
for r in log:
    if not (lo <= r["iteration"] <= hi):
        continue
    rec = dict(r["agents"].get(agent, {}))
    rec.update({f"m_{k}": v for k, v in r.get("meta", {}).get(agent, {}).items()})
    vals = []
    for k in keys:
        v = rec.get(k, np.nan)
        vals.append(f"{float(np.max(np.abs(v)) if np.ndim(v) else v):11.4g}")
    print(f"{r['iteration']:3d} {r['step']/1e6:7.4f} " + " ".join(vals))
