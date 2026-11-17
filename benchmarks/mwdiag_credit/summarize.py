"""Table of meta-training results (results/meta_*.json): mean +- sd over meta-seeds of the learned rule's J."""
import json, math, sys
from collections import defaultdict
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy import BASE, RANGE, basis, CENTERS  # noqa: E402
rows = defaultdict(list)
for p in sorted(Path(__file__).resolve().parent.glob("results/meta_*.json")):
    r = json.loads(p.read_text())
    key = ("D" if r.get("trunk_direction_only") else "") + f'{r["method"]:12s} K={r["K"]:<2d} lr={r["lr"]:<6} keys={r["keys"]}'
    s = torch.tensor(r["sched"]) @ basis(CENTERS).T  # control pre-activations at ages 0, 1/3, 2/3, 1
    sig = (BASE[1] + RANGE * torch.tanh(s[1])).exp(); eta = (BASE[0] + RANGE * torch.tanh(s[0])).exp()
    j_at = {c[0]: c[1] for c in r["curve"]}
    rows[key].append((r["J"], r["final"], sig.tolist(), eta.tolist(), j_at.get(500, float("nan")), j_at.get(1000, float("nan"))))
print("init: J=4.00 final=5.73 sigma=0.50 step=0.10 (all ages); oracle hand schedule ~7.0")
for key, v in rows.items():
    J = torch.tensor([x[0] for x in v]); F = torch.tensor([x[1] for x in v])
    sig = torch.tensor([x[2] for x in v]).mean(0); eta = torch.tensor([x[3] for x in v]).mean(0)
    j5 = torch.tensor([x[4] for x in v]).mean(); j10 = torch.tensor([x[5] for x in v]).mean()
    print(f"{key} n={len(v)} J={J.mean():.2f}±{J.std() if len(v) > 1 else 0:.2f} [{' '.join(f'{x:.2f}' for x in J)}] final={F.mean():.2f}"
          f" J@500={j5:.2f} J@1000={j10:.2f} sigma(age)={[round(x, 2) for x in sig.tolist()]} step(age)={[round(x, 3) for x in eta.tolist()]}")
