"""Extra scalars of meta_target v7/v8 runs at fixed steps (mean of nearest 4 points)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts")
from _runs import find_runs, latest_per_variant, load_scalars  # noqa: E402
TAGS = ["update/kl_old_new", "meta/heldout_kl", "update/grad_norm", "update/distil_reduction", "rule/credit_rms",
        "rule/credit_mean", "rule/credit_advantage_corr", "rule/log_scale", "rule/log_step", "meta/grad_norm",
        "meta/outer_loss", "policy/entropy"]
STEPS = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "3e4,2e5,5e5,1e6,2e6,4e6").split(",")]
print(" " * 30, " ".join(f"{s / 1e6:9.2f}M" for s in STEPS))
for run in latest_per_variant(find_runs([Path("runs")], [sys.argv[1]])):
    scalars = load_scalars(run, set(TAGS))
    print(run.name)
    for tag in TAGS:
        if tag not in scalars:
            continue
        steps, values = scalars[tag]
        cells = []
        for s in STEPS:
            i = np.searchsorted(steps, s)
            cells.append(f"{np.mean(values[max(0, i - 3):i + 1]):10.4g}" if i < len(values) else "       nan")
        print(f"  {tag:28s}", " ".join(cells))
