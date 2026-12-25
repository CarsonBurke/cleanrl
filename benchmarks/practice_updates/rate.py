"""The fork test's arm b1 (half pay, half forward pitch lived; wants of the batches all forward pitch) at K updates per lived step. A labelled diagnostic, not a method. See the fourth test in RESULTS.md.

usage (repo root): python benchmarks/practice_updates/rate.py SEED K [again]     saves every 5k lived steps
again: the same seed once more; the GPU's rounding makes it another run
"""

import json
import sys
import time

import gymnasium as gym
import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/practice_updates"]
from learn import FORK, OUT, WANT, life  # noqa: E402

LIVED, CHANGE = 40, 0.01  # thousand steps; chance per step of a new draw, as in own_fork


def main():
    seed, rate, again = int(sys.argv[1]), int(sys.argv[2]), "b" * (sys.argv[3:] == ["again"])
    g = life.agent()
    torch.manual_seed(100 + seed)  # the seeds and the order of draws of own_fork.run
    life.load(g, torch.load(FORK, map_location="cpu", weights_only=False))
    g.set_allocation(np.eye(34)[WANT])
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=100 + seed)
    breaks, sense, rng = life.T.Breaks(env), life.T.make_sense(range(8)), np.random.default_rng(100 + seed)
    pay, pitch = np.eye(18, dtype=np.float32)[[0, 1 + WANT]]
    now, own, began, pays = None, 0, time.time(), []

    def want(t):
        nonlocal now, own
        if now is None or (t and rng.random() < CHANGE):
            now = pay
            if rng.random() >= 0.5:
                rng.choice(34)  # own_fork draws the want here
                now = pitch
        own += now is pitch
        return now

    for episode in range(1, LIVED + 1):
        seen, lived_pay = life.episode(env, breaks, g, sense, rng, want)
        pays.append(round(lived_pay))
        g.train_burst(1000 * rate)
        if episode % 5 == 0:
            life.save(g, f"{OUT}rate{rate}{again}_{seed}_{episode}.pt")
            print(json.dumps({"rate": rate, "lived": episode, "own": own, "pay": pays[-5:], "broke": len(seen) < 1001, "alpha": g.log_alpha.exp().item(), "seconds": round(time.time() - began)}), flush=True)


if __name__ == "__main__":
    main()
