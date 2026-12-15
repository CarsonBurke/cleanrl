"""Intervene on V37 trained clocks at fixed genome and native starts.

Zeroing a clock's encoder row is equivalent to suppressing its input.
The last episode always has zero episode countdown. Thus that intervention
can affect the last return only via the state carried across resets.
"""
from functools import partial
from pathlib import Path
import sys

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_native_eval import evaluate_centers, prepare_evaluator
from cleanrl.weight_belief.evolved_writer_hc_v37 import ClockPopulation


@torch.no_grad()
def measure(folder):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    generations = (300, 325, 350, 375, 400)
    saved = [torch.load(folder / f"center_{g}.pt", weights_only=True) for g in generations]
    args = saved[0]["args"]
    assert args["visible"]
    bank = torch.stack([s["center"] for s in saved])
    labels = ("both", "episode_only", "step_only", "neither")
    copies = bank.repeat(len(labels), 1, 1)
    # 124 acting parameters followed by the 151 x 32 encoder.
    encoder = copies[:, :, 124:124+151*32].view(len(labels), len(bank), 151, 32)
    encoder[1, :, -1].zero_()
    encoder[2, :, -2].zero_()
    encoder[3, :, -2:].zero_()
    batch = copies.flatten(0, 1)
    evaluator = prepare_evaluator(args, len(batch), partial(ClockPopulation, visible=True))
    starts, returns = evaluate_centers(args, batch, evaluator)
    r = returns.reshape(5, len(labels), len(generations), -1)
    for j, mode in enumerate(labels):
        print(mode, "episode means", r[:, j].mean((1, 2)).round(1), "fifth by gen", r[-1,j].mean(1).round(1))
    np.savez(folder / "clock_probe.npz", starts=starts, returns=r, modes=labels, generations=generations)


if __name__ == "__main__":
    measure(Path(sys.argv[1]))
