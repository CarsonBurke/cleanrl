"""What a meta-trained rule's controls do over training: step, noise, momentum, direct term, backprop fidelity."""
import glob
import sys

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = ["meta/narrow_log_step", "meta/wide_log_step", "meta/scalars_log_step", "meta/narrow_log_sigma",
        "meta/scalars_log_sigma", "meta/momentum", "meta/narrow_backprop_cosine", "meta/wide_backprop_cosine",
        "meta/scalars_backprop_cosine", "meta/credit_residual", "meta/scalars_angle", "meta/narrow_angle",
        "write/proposed_kl", "write/kl", "write/trust_scale", "meta/recompute_logp_error",
        "meta/agent_grad_norm_log10_median", "meta/agent_grad_norm_log10_range", "meta/grad_split_cosine"]
for pattern in sys.argv[1:]:
    d = sorted(glob.glob(f"runs/HalfCheetah-v4__{pattern}__1__*"))[-1]
    ea = EventAccumulator(d, size_guidance={"scalars": 0}); ea.Reload()
    have = set(ea.Tags()["scalars"])
    last = max(e.step for e in ea.Scalars("meta/momentum"))
    edges = np.linspace(0, last + 1, 6)
    print(pattern, f"to {last / 1e6:.2f}M; bins of {edges[1] / 1e6:.2f}M (medians)")
    for tag in TAGS:
        if tag in have:
            s = np.array([e.step for e in ea.Scalars(tag)]); v = np.array([e.value for e in ea.Scalars(tag)])
            row = [np.median(v[(s >= a) & (s < b)]) if ((s >= a) & (s < b)).any() else np.nan
                   for a, b in zip(edges[:-1], edges[1:])]
            print(f"  {tag:36s}", " ".join(f"{x:9.3g}" for x in row))
