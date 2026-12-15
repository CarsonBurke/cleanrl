import torch

from cleanrl.weight_belief.evolved_writer_hc_v26 import PAIRS, SquaredPopulation, mirrored


def test_mirror_only_evolved_parameters():
    pop = SquaredPopulation(2*PAIRS)
    center = torch.randn(pop.genes, device="cuda")
    for offset in (0, pop.writable):
        noise = torch.randn(PAIRS, pop.genes-offset, device="cuda")
        bank = mirrored(center, noise, .06)
        plus, minus = bank.chunk(2)
        torch.testing.assert_close((plus+minus)/2, center.expand_as(plus))
        torch.testing.assert_close((plus-minus)[:, offset:], .12*noise)
        pop.reset(bank)
        if offset:
            assert torch.equal(pop.w.flatten(1), center[:offset].expand(len(bank), -1))
        assert not torch.equal(pop.encoder[0], pop.encoder[PAIRS])
        assert not torch.equal(pop.readout[0], pop.readout[PAIRS])
