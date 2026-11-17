"""Binned medians of chosen scalar tags for runs matching a pattern: python tags.py <pattern> [tag,tag,...]."""
import glob
import sys

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

DEFAULT = ["write/proposed_kl", "write/kl", "write/trust_scale", "write/narrow_angle", "write/wide_angle",
           "write/scalars_angle", "meta/narrow_log_kappa", "meta/wide_log_kappa", "meta/scalars_log_sigma",
           "policy/concentration", "write/head_span_gradient_fraction", "meta/grad_split_cosine"]
pattern = sys.argv[1]
tags = sys.argv[2].split(",") if len(sys.argv) > 2 else DEFAULT
d = sorted(glob.glob(f"runs/HalfCheetah-v4__{pattern}__1__*"))[-1]
ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
have = set(ea.Tags()["scalars"])
edges = np.arange(float(__import__("os").environ.get("START", 0)), float(__import__("os").environ.get("END", 8e6)) + 0.5e6, float(__import__("os").environ.get("BIN", 1e6)))
print(d, "bins (medians)")
for tag in tags:
    if tag in have:
        s = np.array([e.step for e in ea.Scalars(tag)]); v = np.array([e.value for e in ea.Scalars(tag)])
        row = [np.median(v[(s >= a) & (s < b)]) if ((s >= a) & (s < b)).any() else np.nan
               for a, b in zip(edges[:-1], edges[1:])]
        print(f"  {tag:36s}", " ".join(f"{x:9.3g}" for x in row))
