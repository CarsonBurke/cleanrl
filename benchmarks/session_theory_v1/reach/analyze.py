"""Stream-corrected analysis of reach.py. Env i reuses training stream i % 16, whose normalizer differs, so raw
A/B correlation and top-k gains include stream quality. Everything here is relative to the SAME env's unperturbed return."""
import json
from pathlib import Path

import numpy as np

here = Path(__file__).parent
rng = np.random.default_rng(0)
for ckpt in ("middle", "final"):
    for arm in ("iid", "constant", "feature"):
        f = here / f"reach_{ckpt}_{arm}.json"
        if not f.exists():
            print(ckpt, arm, "missing"); continue
        d = json.loads(f.read_text())
        base = np.array(d["base"]).reshape(2, -1)
        n = base.shape[1]; stream = np.arange(n) % 16
        ref = np.array([base[:, stream == s].mean() for s in range(16)])[stream]
        print(f"\n{ckpt} {arm}: unperturbed {base.mean():.0f}\n  size  mean change  spread(sd)  median|change|  repeat corr [95%]      top10% on A, gain on B [95%]")
        for size, c in d["cells"].items():
            A, B = np.array(c["A"]) - ref, np.array(c["B"]) - ref
            # resample streams, then envs inside them
            corr, gain = [], []
            for _ in range(2000):
                i = np.concatenate([rng.choice(np.flatnonzero(stream == s), n // 16) for s in rng.integers(0, 16, 16)])
                corr.append(np.corrcoef(A[i], B[i])[0, 1]); gain.append(B[i][np.argsort(-A[i])[: n // 10]].mean())
            q = lambda v: "[%.2f, %.2f]" % tuple(np.nanpercentile(v, (2.5, 97.5)))  # noqa: E731
            print(f"{float(size):6.2f} {A.mean():12.0f} {A.std(ddof=1):11.0f} {np.median(abs(A - np.median(A))):15.0f}"
                  f" {np.corrcoef(A, B)[0, 1]:9.2f} {q(corr):15s} {B[np.argsort(-A)[: n // 10]].mean():9.0f} {q(gain)}")
