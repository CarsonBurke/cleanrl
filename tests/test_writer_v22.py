import numpy as np
import pytest
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v22 import CompactPopulation, WriterPopulation, inherit


@pytest.mark.parametrize("width,count", [(2, 4030), (4, 15996), (8, 63736)])
def test_width_and_inheritance(width, count):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    pop = CompactPopulation(18, width)
    assert pop.genes == count
    bank = torch.randn(8, count, device="cuda") * .1
    genomes = torch.cat((bank, bank, bank[:2]))
    pop.reset(genomes)
    x = torch.randn(18, 18, device="cuda")
    a = pop.step(x)["action"]
    if width == 8:
        reference = WriterPopulation(18)
        reference.reset(genomes)
        torch.testing.assert_close(a, reference.step(x)["action"])
        torch.testing.assert_close(pop.w, reference.w)
    assert a.shape == (18, 6)
    assert not torch.equal(pop.w, pop.initial)
    scores = np.tile(np.arange(18), (5, 1))
    p, _, idx, trial, start = inherit(bank, scores, pop.w, np.random.default_rng(1))
    assert torch.equal(start, bank[7])
    assert torch.equal(p[:, :pop.writable], pop.w[idx+8*trial].flatten(1))
    assert torch.equal(p[:, pop.writable:], bank[idx, pop.writable:])
    torch.testing.assert_close(pop.w.flatten(1).norm(dim=1), pop.radius.flatten())
