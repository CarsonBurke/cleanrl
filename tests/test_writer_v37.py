from contextlib import closing

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v37 import ClockPopulation, ClockRollouts


@torch.no_grad()
def test_schedule_mapping_and_mask():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    visible, masked = [ClockPopulation(8, 4, 32, visible=v) for v in (True, False)]
    genomes = torch.randn(8, visible.genes, device="cuda") * .1
    x = torch.randn(8, 18, device="cuda")
    for lengths in ((1000,)*5, (40, 99, 256)):
        for p in (visible, masked):
            p.lengths = lengths
            p.reset(genomes)
        for i, length in enumerate(lengths):
            for p in (visible, masked):
                p.boundary()
            for j in (0, 1, length-1, length):
                for p in (visible, masked):
                    p.age.fill_(j)
                    p.step(x)
                expected = visible.clocks.new_tensor([1-i/(len(lengths)-1), max(0, 1-j/(length-1))])
                torch.testing.assert_close(visible.clocks, expected.expand_as(visible.clocks))
                assert not masked.clocks.any()
                if i == j == 0:
                    torch.testing.assert_close(visible.previous, masked.previous)
                    assert not torch.equal(visible.w, masked.w)


@torch.no_grad()
def test_graph_clocks_follow_actual_episode_lengths():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    p = ClockPopulation(8, 4, 32, visible=True)
    bank = torch.zeros(2, p.genes, device="cuda")
    with closing(ClockRollouts(p, 2, 2, 1)) as runner:
        scores = runner.run(bank, bank[0])
        np.testing.assert_array_equal(p.lengths, runner.lengths)
        assert p.age.item() == p.lengths[-1] + 1
        assert not p.clocks.any()
        assert len(scores) == p.episode == len(p.lengths)
