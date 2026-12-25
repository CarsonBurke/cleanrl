"""v8's learner on the frozen data of one relived life. No environment is touched. See RESULTS.md.

usage (repo root): python benchmarks/practice_updates/learn.py SEED [ARM ...]
"""

import copy
import glob
import json
import sys
import time

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/practice_price"]
import own_fork as life  # noqa: E402  (read-only: its learner, load and save)

FORK, OUT = "/var/tmp/infogain/own/fork.pt", "/var/tmp/practice_updates/"
FURTHER = (0, 10, 20, 25, 40, 50, 80, 100, 160)  # thousand updates after the data are frozen
RANDOM, WANT = 26, 1  # episodes of random acting; coordinate of forward pitch
KEEP = {"100k": 1.0, "half": 0.5, "quarter": 0.25, "none": 0.0}


def recorded():
    """The want lived at every step, as own_fork.past lays v8's schedule out, the stretch each step belongs to, and the shares by step."""
    run = glob.glob("runs/*practice_value_v8__1__*")[0]
    wants, stretch = np.zeros((life.START, 1 + life.C), np.float32), np.full(life.START, -1)
    wants[:, 0] = 1
    for i, row in enumerate(map(json.loads, open(run + "/stretches.jsonl"))):
        if row["step"] <= life.START:
            want = np.zeros(1 + life.C)
            want[0], want[1 + row["coord"]] = row["want"]
            wants[row["step"] - row["steps"] : row["step"]] = want / np.linalg.norm(want)
            stretch[row["step"] - row["steps"] : row["step"]] = i
    shares = {p["step"]: np.array(p["share"]) for p in map(json.loads, open(run + "/plan.jsonl"))}
    return wants, stretch, shares


def without(wants, stretch, keep, seed):
    """Rows that never enter the replay, so that about ``keep`` of forward pitch's own steps are left."""
    own = wants[:, 1 + WANT] > 0
    gone = np.zeros(len(own), bool)
    for i in np.random.default_rng(seed).permutation(np.unique(stretch[own])):
        if (own & ~gone).sum() <= keep * own.sum():
            break
        gone |= stretch == i
    return gone


def freedom(rows):
    """The trainer's measure of how free each want looks, from the random phase."""
    belief = life.T.PracticeBelief(life.C, 1)
    for episode in np.cumsum(rows[: 1000 * RANDOM, 56:73].reshape(RANDOM, 1000, 17), 1):  # displacement is all it reads
        for x in episode:
            belief.random_step(x, 0.0)
        belief.random_episode_end()
    return belief.free


def snapshot(g):
    return copy.deepcopy(life.dump(g))


def relearn(g, start, rows, gone, shares, free, seed, stops=()):
    """The life's own order of data and updates, without the acting. Returns the states at ``stops`` (thousand steps)."""
    life.load(g, start)
    torch.manual_seed(seed)
    kept = {}
    for episode in range(len(rows) // 1000):
        at = slice(1000 * episode, 1000 * (episode + 1))
        g.staging_np[:1000] = rows[at]
        g.staged = 1000
        g.flush()
        g.priority[at] *= torch.from_numpy(~gone[at]).cuda()
        if episode == RANDOM - 1:
            g.set_allocation(free / free.sum())
        if episode >= RANDOM:
            if at.stop - 1 in shares:
                g.set_allocation(shares[at.stop - 1])
            g.train_burst(1000)
        if episode + 1 in stops:
            kept[episode + 1] = snapshot(g)
    return kept


class Probe:
    """Error of the critic on fixed rows: some it trains on, some that the life only lived later."""

    def __init__(self, g, rows):
        rng = np.random.default_rng(0)
        self.batches = {"early": rows[rng.integers(0, 50000, 4096)], "late": rows[rng.integers(75000, 100000, 4096)]}
        self.batches = {name: torch.from_numpy(x).cuda() for name, x in self.batches.items()}
        self.draws = (torch.randn(4096, 6, device="cuda"), *(g._draw_wants(4096) for _ in range(3)))

    @torch.no_grad()
    def __call__(self, g):
        out = {name: g._critic_loss_fn(x, *self.draws, g.min_target, g.max_target)[1].mean().item() for name, x in self.batches.items()}
        return out | {"target": [round(g.min_target.item()), round(g.max_target.item())], "alpha": g.log_alpha.exp().item()}


def further(g, state, arm, seed, last, probe):
    life.load(g, state)
    torch.manual_seed(1000 + seed)
    began, done = time.time(), 0
    for stop in FURTHER:
        if stop > last:
            break
        g.train_burst(1000 * (stop - done))
        done = stop
        life.save(g, f"{OUT}{arm}_{seed}_{stop}.pt")
        print(json.dumps({"arm": arm, "seed": seed, "further": stop, **probe(g)}), flush=True)
    print(arm, "updates per second", round(1000 * done / (time.time() - began)), flush=True)


def main():
    seed, arms = int(sys.argv[1]), sys.argv[2:] or ["fork", "100k", "half", "quarter", "none"]
    fork = torch.load(FORK, map_location="cpu", weights_only=False)
    rows = fork["storage"].numpy()
    wants, stretch, shares = recorded()
    torch.manual_seed(seed)
    g = life.agent()
    start = snapshot(g)  # an untrained learner with an empty replay
    probe = Probe(g, rows)
    free = freedom(rows)
    for arm in arms:
        if arm == "fork":
            further(g, fork, arm, seed, 160, probe)
            continue
        gone = without(wants, stretch, KEEP[arm], seed)
        print(arm, "steps lived for forward pitch kept", int(((wants[:, 1 + WANT] > 0) & ~gone).sum()), "of", int((wants[:, 1 + WANT] > 0).sum()), flush=True)
        states = relearn(g, start, rows, gone, shares, free, seed, stops=(50, 75, 100) if arm == "100k" else (100,))
        for thousand, state in states.items():
            further(g, state, arm if thousand == 100 else f"{thousand}k", seed, 100 if thousand == 100 else 160, probe)
        del states


if __name__ == "__main__":
    main()
