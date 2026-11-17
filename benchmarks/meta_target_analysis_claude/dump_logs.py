"""Print selected scalar tags of the meta_target runs at a few steps (windowed means)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from _runs import load_scalars  # noqa: E402
import numpy as np  # noqa: E402

TAGS = ["charts/episodic_return", "rule/move_natural_pg_cosine", "rule/move_rms", "rule/log_step", "update/kl_old_new",
        "policy/entropy", "policy/concentration", "meta/grad_norm", "meta/outer_loss", "meta/bmg_distance",
        "target/kl_quadratic", "critic/explained_variance", "update/grad_norm", "update/distil_reduction"]
for run in sys.argv[1:]:
    data = load_scalars(Path(run))
    print("==", Path(run).name, sorted(t for t in data if t.startswith(("rule", "psi", "meta"))))
    for tag in TAGS:
        if tag not in data:
            continue
        steps, vals = data[tag]
        idx = np.linspace(0, len(steps) - 1, 8).astype(int)
        row = " ".join(f"{steps[i]/1e6:.2f}M:{np.mean(vals[max(0, i-3):i+4]):.3g}" for i in idx)
        print(f"  {tag:32s} {row}")
