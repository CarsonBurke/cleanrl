"""Max written KL (mean over agents per write), and max recompute error, for slot-0 run dirs matching a glob."""
import glob
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from _runs import load_scalars
for d in sorted(glob.glob(sys.argv[1])):
    if "_a" in Path(d).name.split("__")[1][-3:]:
        continue
    data = load_scalars(Path(d), {"write/kl", "meta/recompute_logp_error_max", "meta/recompute_rejected"})
    out = []
    for tag in ("write/kl", "meta/recompute_logp_error_max", "meta/recompute_rejected"):
        if tag in data:
            steps, values = data[tag]
            i = values.argmax()
            out.append(f"{tag.split('/')[-1]} max {values[i]:.3g} @{steps[i] / 1e6:.2f}M")
    print(Path(d).name.split("__")[1], " | ".join(out))
