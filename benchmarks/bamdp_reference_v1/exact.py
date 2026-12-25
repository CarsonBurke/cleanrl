"""Recomputes the exact column of result_*.json with the corrected dynamic program in reference.py, and prints the comparison."""
import json
from pathlib import Path
import torch
from world import N, exact
here = Path(__file__).parent
values, clair = {}, {}
z = torch.linspace(-9, 9, 400001, dtype=torch.float64); w = torch.exp(-z * z / 2); w /= w.sum()
for mu in (-3.0, -2.0, -1.5, -1.0, -0.5, 0.0):
    values[mu] = exact(mu, 2.25, 0.3); clair[mu] = float((w * ((N - 3) * (mu + 1.5 * z) - 0.9).clamp_min(0)).sum())
for f in sorted(here.glob("result_*.json")):
    r = json.loads(f.read_text())
    for row in r["one_unknown"]:
        row["exact"] = values[row["prior_mean"]]; row["knows_the_answer"] = clair[row["prior_mean"]]
        print(f.stem, *(f"{k}={row[k]:.3f}" for k in ("prior_mean", "knows_the_answer", "exact", "learned", "learned_se", "learned_tried", "certain", "thompson")))
    print(f.stem, r["all_unknown"]); f.write_text(json.dumps(r, indent=1))
