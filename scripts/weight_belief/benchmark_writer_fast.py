"""Compare full v13 generations with the same bank, start schedule and steps.

Overlap changes the ordering of RNG requests. Compiled reductions can change
low bits. Test exact state/score parity separately for deterministic policies.
"""
from contextlib import closing
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import tyro

from cleanrl.shared.fast_sphere import FastPopulation
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.standard_writer_overlap import OverlapRollouts
from cleanrl.shared.standard_writer_rollouts import StandardRollouts
from cleanrl.weight_belief.evolved_writer_hc_v12 import Population, reproduce


@torch.no_grad()
def main(checkpoint: Path, repeat: int = 2):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    state = torch.load(checkpoint, weights_only=False, map_location="cuda")
    bank, center = reproduce(state["parents"]), state["center"]
    cases = [(Population, StandardRollouts, 8), (FastPopulation, StandardRollouts, 24),
             (FastPopulation, OverlapRollouts, 16), (FastPopulation, OverlapRollouts, 24)]
    times = {}
    for i in range(repeat):
        for cls, runner, threads in (cases if i%2 == 0 else reversed(cases)):
            label = f"{cls.__name__}/{runner.__name__}/{threads}"
            model = cls(272, action_head="tanh")
            with closing(runner(model, 128, 8, threads, 1)) as r:
                torch.cuda.manual_seed(1)
                start = perf_counter()
                scores = r.run(bank, center)
                elapsed = perf_counter() - start
                assert np.isfinite(scores).all()
                torch.testing.assert_close(model.w.flatten(1).norm(dim=1), model.radius.flatten())
                times.setdefault(label, []).append(elapsed)
                print(i, label, round(elapsed, 4), round(1360000 / elapsed),
                      {k: round(v["total_s"], 4) for k, v in r.timer.summary().items()}, flush=True)
    for name, samples in times.items():
        print(name, "mean", np.mean(samples), "SPS", round(1360000/np.mean(samples)))


if __name__ == "__main__":
    tyro.cli(main)
