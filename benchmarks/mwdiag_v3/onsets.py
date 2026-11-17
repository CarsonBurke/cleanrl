"""Collapse onsets per agent: iterations where mean_reward falls below frac * trailing-window max (max >= floor),
re-armed after recovery above 0.8 * that max. Also the correlation of per-iteration reward changes across agents."""
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
import _runs  # noqa: E402
import numpy as np  # noqa: E402

frac, window, floor = 0.4, 20, 1.0
for base in sys.argv[1:]:
    env, name, seed, stamp = Path(base).name.split("__")
    dirs = [Path(base)] + sorted(Path("runs").glob(f"{env}__{name}_a*__{seed}__{stamp}"),
                                 key=lambda p: int(p.name.split("_a")[-1].split("__")[0]))
    series = [_runs.load_scalars(d, {"charts/mean_reward"})["charts/mean_reward"] for d in dirs]
    n = min(len(s[0]) for s in series)
    steps, R = series[0][0][:n], np.stack([s[1][:n] for s in series])
    print(f"== {name}: {len(dirs)} agents, last step {steps[-1]/1e6:.2f}M")
    for k, r in enumerate(R):
        onsets, armed = [], True
        for i in range(window, n):
            peak = r[i - window:i].max()
            if armed and peak >= floor and r[i] < frac * peak:
                onsets.append(steps[i] / 1e6); armed = False
            elif not armed and r[i] > 0.8 * r[i - window:i].max():
                armed = True
        print(f"  a{k}: " + " ".join(f"{o:.3f}" for o in onsets))
    d = np.diff(R, axis=1)
    c = np.corrcoef(d)
    print(f"  mean pairwise corr of per-iter reward change: {c[np.triu_indices(len(R), 1)].mean():.3f}")
    c = np.corrcoef(R)
    print(f"  mean pairwise corr of reward level: {c[np.triu_indices(len(R), 1)].mean():.3f}")
