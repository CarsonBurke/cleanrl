"""Forward pitch from the same 32 start states at every checkpoint, 1000 noiseless steps, and the pay self beside it.

usage (repo root): python benchmarks/practice_updates/starts.py FILE.pt ... -> FILE.starts.npy, (2 selves, 32 starts, 18: pay and change)
"""

import multiprocessing as mp
import os
import sys

import gymnasium as gym
import numpy as np

sys.path[:0] = [".", "benchmarks/practice_critic", "benchmarks/practice_updates"]
from measure import SELF, Selves  # noqa: E402

STARTS = 9000 + np.arange(32)  # the first 8 are those of the fork test


def measure(path):
    selves = Selves(path)
    envs = [gym.make("HalfCheetah-v4").unwrapped for _ in range(64)]
    raw = np.stack([env.reset(seed=int(STARTS[i % 32]))[0] for i, env in enumerate(envs)])
    want, out = np.repeat(SELF[[1, 0]], 32, 0), np.zeros((64, 18))
    for _ in range(1000):
        action, _ = selves.act(selves.sense(raw), want)
        for i, env in enumerate(envs):
            new, reward, *_ = env.step(action[i])
            out[i] += np.r_[reward, new - raw[i]]
            raw[i] = new
    np.save(path[:-3] + ".starts.npy", out.reshape(2, 32, 18))


if __name__ == "__main__":
    todo = [p for p in sys.argv[1:] if not os.path.exists(p[:-3] + ".starts.npy")]
    with mp.get_context("spawn").Pool(3, maxtasksperchild=4) as pool:
        for _ in pool.imap_unordered(measure, todo):
            pass
    print(len(todo), "done")
