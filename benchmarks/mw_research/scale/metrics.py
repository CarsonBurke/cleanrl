"""Print binned means of scalar tags for a run dir: metrics.py <run_dir> tag1,tag2 [bins]."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from _runs import load_scalars

run, tags = Path(sys.argv[1]), sys.argv[2].split(",")
bins = int(sys.argv[3]) if len(sys.argv) > 3 else 8
data = load_scalars(run, set(tags))
for tag in tags:
    if tag not in data:
        print(f"{tag}: missing"); continue
    steps, values = data[tag]
    edges = np.linspace(0, steps.max(), bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (steps > lo) & (steps <= hi)
        out.append(f"{np.mean(values[m]):.4g}" if m.any() else "-")
    print(f"{tag:42s} " + " ".join(out))
