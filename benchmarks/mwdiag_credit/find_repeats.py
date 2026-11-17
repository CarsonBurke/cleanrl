"""List HalfCheetah variants with >=4 runs (any seed) that each reached ~8M steps."""
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from _runs import RETURN_TAG, load_scalars  # noqa: E402
ROOT = Path(__file__).resolve().parents[2] / "runs"
groups = defaultdict(list)
for p in ROOT.glob("HalfCheetah-v4__*"):
    parts = p.name.split("__")
    if len(parts) == 4:
        groups[parts[1]].append(p)
for name, runs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    if len(runs) < 4:
        continue
    done = []
    for r in runs:
        s = load_scalars(r, {RETURN_TAG}).get(RETURN_TAG)
        if s is not None and len(s[0]) and s[0][-1] >= 7.5e6:
            done.append(r)
    if len(done) >= 4:
        print(len(done), name, sorted({d.name.split("__")[2] for d in done}))
