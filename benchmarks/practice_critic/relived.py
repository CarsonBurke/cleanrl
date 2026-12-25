"""States for the critics of v8's life relived by benchmarks/practice_price/own_fork.py: 2,000 drawn from what that life had lived by then.

usage (repo root): python benchmarks/practice_critic/relived.py DIR_OF_FORK OUT_DIR
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import torch

if __name__ == "__main__":
    source, out = map(Path, sys.argv[1:])
    kept = torch.load(source / "fork.pt", map_location="cpu", weights_only=False, mmap=True)["storage"][:, :25].numpy().astype(np.float64)
    raw = np.concatenate([np.arctan2(kept[:, :8], kept[:, 8:16]), kept[:, 16:]], 1)  # observed positions first, then the rest
    for thousand in (50, 75, 100):
        shutil.copy(source / f"past_{thousand}.pt", out / f"past_{thousand}000.pt")
        np.save(out / f"past_{thousand}000.states.npy", raw[np.random.default_rng(1).permutation(1000 * thousand)[:2000]])
