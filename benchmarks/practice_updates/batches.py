"""Frozen data with the batches of the fork test: wants drawn evenly (its arms a and d) or forward pitch only (b0 and b1). See the third test in RESULTS.md.

usage (repo root): python benchmarks/practice_updates/batches.py SEED [long]     long: even only, on to 160k updates
"""

import sys

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/practice_updates"]
from learn import FORK, OUT, WANT, life  # noqa: E402

SHARES = {"even": np.full(34, 1 / 34), "own": np.eye(34)[WANT]}


def main():
    seed = int(sys.argv[1])
    fork = torch.load(FORK, map_location="cpu", weights_only=False)
    g = life.agent()
    long = sys.argv[2:] == ["long"]
    for arm, share in {"evenlong": SHARES["even"]}.items() if long else SHARES.items():
        life.load(g, fork)
        g.set_allocation(share)
        torch.manual_seed(1000 + seed)
        step = 20 if long else 5
        for further in range(step, 161 if long else 41, step):
            g.train_burst(1000 * step)
            life.save(g, f"{OUT}{arm}_{seed}_{further}.pt")
            print(arm, further, flush=True)


if __name__ == "__main__":
    main()
