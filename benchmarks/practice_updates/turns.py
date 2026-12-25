"""Is it the first full turns of the body in the data that let forward pitch be learnt? See the second test in RESULTS.md.

usage (repo root): python benchmarks/practice_updates/turns.py SEED (add | drop)
"""

import sys

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/practice_updates"]
from learn import FORK, Probe, freedom, further, life, recorded, relearn, snapshot  # noqa: E402


def episodes(rows):
    """(episodes with a full forward turn, as many others lived after 75k without one)"""
    pitch = np.cumsum(rows[:, 57].reshape(100, 1000), 1) / (2 * np.pi)
    turned = np.flatnonzero(pitch.max(1) > 0.95)
    rest = np.setdiff1d(np.arange(75, 100), turned)
    return turned, np.sort(np.random.default_rng(1).choice(rest, len(turned), replace=False))


def kept_by(rows, arm):
    """Which rows are in the replay of ``arm``."""
    turned, others = episodes(rows)
    named = np.isin(np.arange(len(rows)) // 1000, turned if "turns" in arm else others)
    return (np.arange(len(rows)) < 75000) | named if arm.startswith("75k") else ~named


def main():
    seed, how = int(sys.argv[1]), sys.argv[2]
    rows = torch.load(FORK, map_location="cpu", weights_only=False)["storage"].numpy()
    print("episodes with a full turn, and the others", *episodes(rows), flush=True)
    _, _, shares = recorded()
    torch.manual_seed(seed)
    g = life.agent()
    start, probe, free = snapshot(g), Probe(g, rows), freedom(rows)
    if how == "add":
        state = relearn(g, start, rows[:75000], np.zeros(75000, bool), shares, free, seed, stops=(75,))[75]
        for arm in ("75kturns", "75kother"):
            life.load(g, state)
            for episode in np.unique(np.flatnonzero(kept_by(rows, arm)[75000:]) // 1000) + 75:
                g.staging_np[:1000], g.staged = rows[1000 * episode : 1000 * (episode + 1)], 1000
                g.flush()
            further(g, snapshot(g), arm, seed, 100, probe)
    else:
        for arm in ("noturns", "noother"):
            state = relearn(g, start, rows, ~kept_by(rows, arm), shares, free, seed, stops=(100,))[100]
            further(g, state, arm, seed, 100, probe)


if __name__ == "__main__":
    main()
