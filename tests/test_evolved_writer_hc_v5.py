import numpy as np
import torch

from cleanrl.weight_belief.evolved_writer_hc_v5 import COUNT, GENES, GROUPS, PARENTS, SCALES, TRAIN, reproduce, select


def test_only_initial_genomes_and_gaussian_mutations():
    torch.manual_seed(1)
    parents = torch.randn(GROUPS, PARENTS, GENES, device="cuda")
    bank = reproduce(parents).view(4, GROUPS, PARENTS, GENES)
    torch.testing.assert_close(bank[0], parents, atol=0, rtol=0)
    for child, scale in zip(bank[1:], SCALES):
        noise = (child - parents) / scale
        assert abs(noise.mean()) < .03 and abs(noise.std() - 1) < .03


def test_repeated_signed_selection_and_group_survival():
    bank = torch.randn(COUNT, GENES, device="cuda")
    scores = np.zeros((4, TRAIN+32))
    scores[:, TRAIN:] = 1e9
    scores[0, :COUNT] = 1000
    scores[1, COUNT:2*COUNT] = -1000
    scores[2, 2*COUNT:3*COUNT] = -np.arange(COUNT)
    scores[3, 3*COUNT:4*COUNT] = 2*np.arange(COUNT)
    parents, best, paired, selected = select(bank, scores)
    np.testing.assert_array_equal(paired.mean(0), np.arange(COUNT)/4)
    np.testing.assert_array_equal(selected, [[25, 24], [27, 26], [29, 28], [31, 30]])
    torch.testing.assert_close(parents, bank[selected])
    torch.testing.assert_close(best, bank[-1])
    bank.zero_()
    assert parents.count_nonzero() and best.count_nonzero()
