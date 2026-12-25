"""Log loss of sd^2 = floor + slope * x^p for each uncertainty x, both numbers fitted on earlier t0 only. Reads calibrate_v2.json. Lower is better.
Rows sharing (t0, ahead) are one policy and t0 has 5 values, so differences are also given per held-out t0."""
import json
from pathlib import Path
import numpy as np
rows = json.loads(Path(__file__).with_name("calibrate_v2.json").read_text())["rows"]
grid = np.logspace(-3, 3, 121)
for kind in ("start", "path"):
    g = [x for x in rows if x["kind"] == kind]; t0 = np.array([x["t0"] for x in g]); truth = np.array([x["truth"] for x in g])
    for mean in ("last", "bayes", "lstd"):
        err = np.array([x[mean] for x in g]) - truth; res = {}
        for name, p in (("constant", 0), ("kl", 1), ("sd", 2), ("sd_ep", 2)):
            x = np.ones(len(g)) if name == "constant" else np.array([r[name] for r in g]) ** p; per = []
            for t in sorted(set(t0))[1:]:
                old, new = t0 < t, t0 == t; best = None
                for c in ([0.0] if name == "constant" else [0.0, *grid]):  # sd^2 = s (1 + c x / mean x); s in closed form
                    u = 1 + c * x / x[old].mean(); s = (err[old] ** 2 / u[old]).mean(); l = 0.5 * (np.log(s * u[old])).mean()
                    if best is None or l < best[0]: best = (l, s, u)
                v = best[1] * best[2][new]; per.append((0.5 * np.log(2 * np.pi * v) + err[new] ** 2 / (2 * v)).mean())
            res[name] = per
        print(f"{kind:5s} mean={mean:5s}", " ".join(f"{k}={np.mean(v):.2f}[{' '.join(f'{a:.2f}' for a in v)}]" for k, v in res.items()))
