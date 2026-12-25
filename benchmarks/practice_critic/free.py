"""How often does the freedom read from 26 episodes of random acting put pitch first? Twenty seeds of random acting, nothing is learned.

usage (repo root): python benchmarks/practice_critic/free.py
"""

import multiprocessing as mp

import numpy as np
from claims import random_phase

if __name__ == "__main__":
    with mp.Pool(6) as pool:
        for seed, (_, free) in enumerate(pool.imap(random_phase, range(1, 21)), 1):
            f = free[:17]
            order = np.argsort(-f)
            print(f"seed {seed:2}: pitch rank {1 + (f > f[1]).sum()} of 17, {f[1]:.3f}; first three", ", ".join(f"{i} {f[i]:.3f}" for i in order[:3]), flush=True)
