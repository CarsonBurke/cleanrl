"""Add paired short and native episode deltas from completed v26 scores."""
from pathlib import Path

import numpy as np
import tyro
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.writer_progress import log_progress


def main(folder: Path):
    scores = np.load(folder / "scores.npy")
    native = np.load(folder / "native_episodes.npz")
    if scores.shape[1:] != (5, 274) or native["returns"].shape != (5, len(native["steps"]), 16):
        raise ValueError("Unexpected v26 scores")
    with SummaryWriter(str(folder)) as log:
        for gen, rows in enumerate(scores, 1):
            log_progress(log, gen * 274 * 5 * 64, rows[:, 256:-2], skip_existing=True)
        for step, rows in zip(native["steps"], native["returns"].transpose(1, 0, 2), strict=True):
            log_progress(log, int(step), rows, native=True)
    print(f"Added {len(scores)} short and {len(native['steps'])} full checkpoints")


if __name__ == "__main__":
    tyro.cli(main)
