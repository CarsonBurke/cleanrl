import numpy as np
import torch

from cleanrl.weight_belief.evolved_writer_hc_v20 import (
    GENES, PAIRS, WRITABLE, estimate, mirrored, trial_fitness,
)


def test_mirrored_and_carry():
    torch.manual_seed(1)
    center = torch.randn(GENES, device="cuda")
    for carry in (True, False):
        noise = torch.randn(PAIRS, GENES - WRITABLE * carry, device="cuda")
        bank = mirrored(center, noise, .006, carry)
        plus, minus = bank.chunk(2)
        torch.testing.assert_close((plus + minus)*.5, center.expand_as(plus))
        if carry:
            assert torch.equal(bank[:, :WRITABLE], center[:WRITABLE].expand(len(bank), -1))
        direction = estimate(noise, plus[:, -1], minus[:, -1])
        assert direction[-1] > 0


def test_scoring_excludes_center_and_preserves_pair_order():
    scores = np.zeros((5, 4*PAIRS + 18))
    scores[:, 4*PAIRS:] = np.nan
    scores[:, :4*PAIRS] = np.tile(np.arange(2*PAIRS), 2)
    scores[:, 2*PAIRS:4*PAIRS] += 3
    a, b = trial_fitness(scores)
    np.testing.assert_allclose(a, np.arange(2*PAIRS))
    np.testing.assert_allclose(b, a + 3)
