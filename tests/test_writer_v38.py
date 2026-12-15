from contextlib import closing

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v38 import ClockPopulation, FixedCountRollouts


@torch.no_grad()
def test_five_episode_clock_schedule():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    schedule = np.random.default_rng(np.random.SeedSequence([1, 34]))
    pop = ClockPopulation(8, 4, 32, visible=True)
    bank = torch.zeros(2, pop.genes, device="cuda")
    with closing(FixedCountRollouts(pop, 2, 2, 1)) as runner:
        for _ in range(3):
            scores = runner.run(bank, bank[0])
            assert scores.shape == (5, 8)
            np.testing.assert_array_equal(pop.lengths, schedule.integers(40, 257, size=5))
            assert pop.episode == 5  # Parent reset initializes the counter to zero.
            assert pop.age.item() == pop.lengths[-1] + 1
            assert pop.last.item() == pop.lengths[-1] - 1
            assert not pop.clocks.any()
