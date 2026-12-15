"""Measure complete short lifetimes with identical mutations and starting states."""
from contextlib import closing
from pathlib import Path
import sys
import time

import numpy as np
import torch

from cleanrl.shared.writer_fast_rollouts import FastRollouts
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.writer_short_rollouts import ShortRollouts
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation
from cleanrl.weight_belief.evolved_writer_hc_v27 import mirrored


@torch.no_grad()
def benchmark(path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    center = torch.load(path, weights_only=True)["center"]
    bank = mirrored(center, torch.randn(64, center.numel(), device="cuda"), .06)
    pop = SquaredPopulation(274)
    with (
        closing(ShortRollouts(pop, 128, 9, 1)) as original,
        closing(FastRollouts(pop, 128, 9, 1)) as fast,
    ):
        # Test both the original scratch layout and the local row storage.
        results = {}
        for seed in range(1, 11):
            scores = {}
            order = [("original", original), ("local", fast)]
            for name, runner in (order if seed % 2 else reversed(order)):
                runner.rng = np.random.default_rng(seed)
                start = time.perf_counter()
                scores[name] = runner.run(bank, center)
                elapsed = 1000 * (time.perf_counter() - start)
                results.setdefault(name, []).append(elapsed)
            np.testing.assert_array_equal(scores["original"], scores["local"])
        print("median ms", {k: round(np.median(v), 2) for k, v in results.items()})


if __name__ == "__main__":
    benchmark(Path(sys.argv[1]))
