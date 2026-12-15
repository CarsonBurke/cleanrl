import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v23 import SquaredPopulation, inherit


def test_squared_writer_and_transmission():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    pop = SquaredPopulation(18)
    assert pop.genes == 8860
    bank = torch.randn(8, pop.genes, device="cuda") * .15
    genomes = torch.cat((bank, bank, bank[:2]))
    pop.reset(genomes)
    pop.previous.uniform_(-1, 1)
    x = torch.randn(18, 18, device="cuda")
    inputs = torch.cat((x[:, :17]*pop.units, pop.previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
    old = genomes[:, :124]
    policy = old.view(18, 31, 4)
    hid = torch.einsum("bi,bij->bj", inputs, policy[:, :25]).tanh()
    expected_action = torch.einsum("bi,bji->bj", hid, policy[:, 25:]).tanh()
    enc = genomes[:, 124:4892].reshape(18, 149, 32)
    out = genomes[:, 4892:].reshape(18, 32, 124)
    z = torch.einsum("bi,bij->bj", torch.cat((inputs, old), 1), enc)
    delta = torch.einsum("bi,bij->bj", z.clamp_min(0)**2, out)
    expected = torch.nn.functional.normalize(old + delta, dim=1) * old.norm(dim=1, keepdim=True)
    torch.testing.assert_close(pop.step(x)["action"], expected_action)
    torch.testing.assert_close(pop.w.flatten(1), expected)
    saved = pop.w.clone()
    pop.boundary()
    pop.enabled.zero_()
    pop.step(x)
    assert torch.equal(saved, pop.w)
    assert torch.equal(pop.encoder, enc) and torch.equal(pop.readout, out)
    scores = np.tile(np.arange(18), (5, 1))
    p, _, idx, trial, _ = inherit(bank, scores, pop.w, np.random.default_rng(1))
    assert torch.equal(p[:, :124], saved[idx + 8*trial].flatten(1))
    assert torch.equal(p[:, 124:], bank[idx, 124:])


def test_threshold_and_signed_outputs():
    pop = SquaredPopulation(2)
    genes = torch.zeros(2, pop.genes, device="cuda")
    genes[:, 2] = 1
    pop.reset(genes)
    pop.encoder[:, 23, 0] = 1
    pop.encoder[:, 24, 0] = -1
    pop.readout[:, 0, 0] = 1
    pop.readout[:, 0, 1] = -1
    x = torch.zeros(2, 18, device="cuda")
    x[1, -1] = 3
    pop.step(x)
    assert torch.equal(pop.w[0], pop.initial[0])
    torch.testing.assert_close(pop.w[1, 0, :3], x.new_tensor([4, -4, 1]) / (33 ** .5))
