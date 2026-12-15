import numpy as np
import torch

from cleanrl.weight_belief.evolved_writer_hc_v4 import GENES, reproduce, select


def test_only_winning_starting_genome_survives():
    torch.manual_seed(1)
    parent = torch.randn(GENES, device="cuda")
    bank = reproduce(parent, 3, .04)
    torch.testing.assert_close(bank[0, 0], parent)
    assert .038 < (bank.flatten(0, 1)[1:] - parent).std() < .042
    scores = np.zeros((4, 20))
    scores[:, 12:] = 1e6
    winner, _, index = select(bank, scores)
    assert index == 0
    torch.testing.assert_close(winner, parent)
    scores[0, 1] = 20
    scores[0, 4] = -20
    scores[3, 11] = 10
    winner, fitness, index = select(bank, scores)
    assert index == 5 and fitness[index] == 5
    torch.testing.assert_close(winner, bank[1, 2])
    bank.zero_()
    assert winner.count_nonzero()
