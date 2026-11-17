"""Population means of episodic return at matched steps: popmean.py <exp_name> [<exp_name> ...] [--at 1M,2M,4M].

Matches runs/HalfCheetah-v4__<exp>{,_a<k>}__1__<stamp> (latest stamp), windowed +-100k mean per agent, then the
mean over agents that reached the step; 'last' is each agent's last-20-episode mean (n = agents)."""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from _runs import load_scalars, parse_steps

args = sys.argv[1:]
at = parse_steps(args[args.index("--at") + 1]) if "--at" in args else parse_steps("1M,2M,3M,4M,6M,8M")
names = [a for i, a in enumerate(args) if a != "--at" and (i == 0 or args[i - 1] != "--at")]
runs = Path("runs")
for name in names:
    pattern = re.compile(rf"^HalfCheetah-v4__{re.escape(name)}(_a\d+)?__1__(\d+)$")
    found = {}
    for d in runs.iterdir():
        m = pattern.match(d.name)
        if m:
            key = m.group(1) or "_a0"
            if key not in found or d.name > found[key].name:
                found[key] = d
    cols, last, maxstep = {s: [] for s in at}, [], 0
    for d in found.values():
        data = load_scalars(d, {"charts/episodic_return"})
        if "charts/episodic_return" not in data:
            continue
        steps, values = data["charts/episodic_return"]
        maxstep = max(maxstep, steps.max())
        last.append(values[-20:].mean())
        for s in at:
            mask = np.abs(steps - s) <= 100_000
            if mask.any() and steps.max() >= s:
                cols[s].append(values[mask].mean())
    row = " ".join(f"@{s / 1e6:g}M {np.mean(v):6.0f}" if v else f"@{s / 1e6:g}M     --" for s, v in cols.items())
    print(f"{name:28s} n={len(last):2d} step {maxstep / 1e6:4.1f}M last20 {np.mean(last) if last else float('nan'):6.0f} | {row}")
