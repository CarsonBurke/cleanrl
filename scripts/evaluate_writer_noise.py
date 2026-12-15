"""Switch off sampling in trained centers, preserving starts and all weights."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_native_eval import evaluate_centers, prepare_evaluator
from cleanrl.weight_belief.evolved_writer_hc_v42 import BetaPopulation
from cleanrl.weight_belief.evolved_writer_hc_v43 import PowerPopulation


class InstrumentedBeta(BetaPopulation):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.spread = self.w.new_zeros(len(self.w))

    def reset(self, genomes):
        super().reset(genomes)
        self.spread.zero_()

    def step(self, x):
        out = super().step(x)
        a, b = self.shapes.chunk(2, 1)
        self.spread.add_((4*a*b/((a+b).square()*(a+b+1))).mean(1))
        return out


@torch.no_grad()
def evaluate(folder, generations):
    records = [torch.load(folder/f"center_{g}.pt", weights_only=True) for g in generations]
    args = records[0]["args"]
    bank = torch.stack([r["center"] for r in records])
    for sample in (True, False):
        if records[0]["version"] == 42:
            factory = partial(InstrumentedBeta, sample_beta=sample, gaussian=args["gaussian"])
        else:
            factory = partial(PowerPopulation, power=sample, initial_cosine=args["initial_cosine"])
        evaluator = prepare_evaluator(args, len(bank), partial(factory, native=True, seed=args["seed"]))
        pop = evaluator[0]
        starts, returns = evaluate_centers(args, bank, evaluator)
        with np.load(folder/"native_episodes.npz") as data:
            np.testing.assert_array_equal(data["starts"], starts)
            if sample:
                np.testing.assert_allclose(returns, data["returns"][:, np.array(generations)//5-1], atol=.001)
        spread = (pop.spread.view(-1, 16).mean(1)/5005).sqrt().cpu().numpy()
        for j, gen in enumerate(generations):
            print(f"{folder.name} gen={gen} sample={sample} radius={pop.radius[16*j].item():.3f} "
                  f"rms={spread[j]:.4f} episodes={returns[:, j].mean(-1).round(1)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("generations", type=int, nargs="+")
    options = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    evaluate(options.folder, options.generations)
