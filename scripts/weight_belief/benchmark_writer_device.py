"""Measure complete lifetimes on identical starts, with native score transfer."""
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import tyro

from cleanrl.shared.fast_sphere import FastPopulation
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.standard_writer_rollouts import StandardRollouts
from cleanrl.shared.writer_torch_env import TorchRollouts
from cleanrl.weight_belief.evolved_writer_hc_v12 import reproduce
from cleanrl.weight_belief.evolved_writer_hc_v10 import episode_weights


@torch.no_grad()
def main(checkpoint: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    state = torch.load(checkpoint, weights_only=False, map_location="cuda")
    bank, center = reproduce(state["parents"]), state["center"]
    scores = {}
    for name in ("fp32", "native", "fp64", "resampled"):
        pop = FastPopulation(272)
        backend = (StandardRollouts(pop, 128, 8, 24, 1) if name in ("native", "resampled") else
                   TorchRollouts(pop, 128, 8, 1, torch.float32 if name == "fp32" else torch.float64))
        with closing(backend) as runner:
            torch.cuda.manual_seed(2 if name == "resampled" else 1)
            start = perf_counter()
            scores[name] = runner.run(bank, center)
            elapsed = perf_counter() - start
            print(name, round(elapsed, 4), round(1360000/elapsed), scores[name].mean(),
                  runner.timer.summary(), flush=True)
            torch.testing.assert_close(pop.w.flatten(1).norm(dim=1), pop.radius.flatten())
        # Compare survivor decisions as well as individual trajectory scores.
    fitness = {k: episode_weights() @ v[:, :256].reshape(5, 2, 128).mean(1) for k, v in scores.items()}
    for name in ("fp32", "fp64", "resampled"):
        ids = np.argsort(-fitness[name])[:32]
        ref = np.argsort(-fitness["native"])[:32]
        print(name, "selected in common", len(set(ids) & set(ref)), "native merit", fitness["native"][ids].mean(), "native avg", fitness["native"].mean(), "native top", fitness["native"][ref].mean())
        gap = scores[name] - scores["native"]
        print(name, "mean gap", gap.mean(), "MAE", abs(gap).mean(),
              "corr", np.corrcoef(scores[name].flatten(), scores["native"].flatten())[0,1])


if __name__ == "__main__":
    tyro.cli(main)
