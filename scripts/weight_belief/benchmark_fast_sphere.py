"""Alternate v12 and FastPopulation over paired v13 five-episode lifetimes."""

import argparse
from contextlib import closing
import time

import numpy as np
import torch

from cleanrl.shared.fast_sphere import FastPopulation
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.standard_writer_rollouts import EPISODES, HORIZON, StandardRollouts
from cleanrl.weight_belief.evolved_writer_hc_v12 import GENES, Population


@torch.no_grad()
def compare(n, pairs, threads):
    c, m = n * 8 // 17, n // 34
    assert 2 * (c + m) == n
    runs = [[], []]
    for pair in range(pairs):
        bank = torch.randn(c, GENES, device="cuda") * .15
        incumbent = bank[0].clone()
        start_rng = torch.cuda.get_rng_state()
        for i in (pair % 2, 1 - pair % 2):
            model = (Population, FastPopulation)[i](n, action_head="tanh")
            with closing(StandardRollouts(model, c, m, threads, 1)) as runner:
                torch.cuda.set_rng_state(start_rng)
                torch.cuda.synchronize()
                start = time.perf_counter()
                scores = runner.run(bank, incumbent)
                torch.cuda.synchronize()
                wall = time.perf_counter() - start
                assert np.isfinite(scores).all()
                torch.testing.assert_close(model.w.flatten(1).norm(dim=1), model.radius[:, 0], atol=0., rtol=1.e-5)
                totals = runner.timer.summary()
                control = totals["rollout"]["total_s"]
                env = totals["env"]["total_s"]
                runs[i].append([wall, control, env])
                print(n, pair, type(model).__name__, f"{wall=:.4f} {control=:.4f} {env=:.4f}", flush=True)
    avg = np.mean(runs, axis=1)
    print(n, "SPS", n * EPISODES * HORIZON / avg[:, 0],
          "control us", avg[:, 1] * 1.e6 / (EPISODES * (HORIZON + 1)),
          "speedups [wall, control, env]", avg[0] / avg[1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    for lanes in (136, 272):
        compare(lanes, args.pairs, args.threads)
