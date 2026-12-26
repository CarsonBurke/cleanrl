"""Before any reading: is the solver right, and how near is "near enough"? usage (repo root): python benchmarks/whole_life_v1/loops_check.py"""

import sys

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/whole_life_v1"]
from loops import Graph, code_metric, life, raw_metric  # noqa: E402


def brute(cost, gain):
    """Largest ratio of a loop by bisection on Bellman-Ford over the whole matrix."""
    low, high = -30.0, 30.0
    while high - low > 1e-6:
        mid = (low + high) / 2
        v = np.zeros(len(cost))
        for _ in range(len(cost) + 1):
            new = np.maximum(v, (gain[:, None] - mid * cost + v[None]).max(1))
            grows = (new > v + 1e-12).any()
            v = new
            if not grows:
                break
        low, high = (mid, high) if grows else (low, mid)
    return low


rng = np.random.default_rng(0)
for trial in range(4):  # small records of a noisy walk in the plane: all joins against brute force
    here = torch.from_numpy(rng.normal(size=(1000, 2))).float().cuda()
    there = here + 0.3 * torch.from_numpy(rng.normal(size=(1000, 2))).float().cuda()
    pay = rng.normal(size=1000)
    g = Graph(here, there, pay, near=1000, widest=0.8)
    d = (torch.cdist(there, here) / g.unit).cpu().numpy()
    d[np.arange(999), np.arange(1, 1000)] = 0
    found = g.best(0.8, tol=1e-4, sweeps=40000)
    print("solver", round(found["rate"], 4), "bound", round(found["bound"], 4), "brute force", round(brute(np.where(d <= 0.8, 1 + d, 1e9), pay), 4), flush=True)

print("width of a join the critic cannot see: median change of the state reached when the action moves by the target noise (sd .2, cut at .5), in median lived steps")
for name in ("tape", "own", "p2"):
    x = {k: v[:26000] for k, v in life(name).items()}
    for kind, embed in (("raw", raw_metric(x["s"])), ("code", code_metric(name, 50000))):
        here, there, act = embed(x["s"]).double(), embed(x["z"]).double(), torch.from_numpy(x["act"]).cuda().double()
        base = torch.cat([here, act, torch.ones(len(act), 1, device="cuda")], 1)
        fit = torch.linalg.solve(base.T @ base + 1e-3 * torch.eye(base.shape[1], device="cuda"), base.T @ there)
        effect = fit[here.shape[1] : here.shape[1] + 6]
        noise = (0.2 * torch.randn(20000, 6, device="cuda", dtype=torch.double)).clamp(-0.5, 0.5)
        unit = (there - here).norm(dim=1).median()
        near = torch.cdist(there[::50], here).topk(2, largest=False).values[:, 1]  # nearest other start
        print(f"{name:5}{kind:5} width {((noise @ effect).norm(dim=1).median() / unit).item():.3f}   nearest other recorded start in the random phase, median {(near.median() / unit).item():.3f}", flush=True)
