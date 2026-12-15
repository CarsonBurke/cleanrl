"""Compare held-out rewards on shared lifetimes. Run via mlq."""

import json
from pathlib import Path

import torch

from .compete import NAMES, TASKS


def report():
    scores = {}
    for name in NAMES:
        runs = sorted(Path("runs").glob(f"Toy__write_arena_{name}__1__*/{name}/paired.pt"))
        if not runs:
            continue
        path = runs[-1]
        data = torch.load(path, map_location="cuda", weights_only=True)
        scores[name] = torch.stack([data[t][0] for t in TASKS])
        if name == "counterfactual" and "myopic_standard" in data:
            scores["within_run"] = torch.stack([data["myopic_" + t][0] for t in TASKS])
            print("same-model myopic", scores["within_run"].mean(1).tolist())
        d = json.loads(path.with_name("results.json").read_text())
        print(path.parent, *(f"{d['scores'][t]['net']:.5f}" for t in TASKS), f"{d['mean']:.5f}", d.get("recall", {}))
    # Prefer an intervention on exactly the same trained parameters.
    if "within_run" in scores:
        scores["myopic"] = scores["within_run"]
    for key in ("bellman", "attention", "myopic", "hybrid"):
        if key in scores and "counterfactual" in scores:
            diff = scores["counterfactual"] - scores[key]
            se = (diff.var(dim=1).sum() / diff.shape[1]).sqrt() / len(TASKS)
            print("counterfactual minus", key, diff.mean().item(), "paired SE", se.item())


if __name__ == "__main__":
    report()
