import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v17 import (
    FEATURES, GENES, INPUTS, WRITABLE, WriterPopulation, reproduce,
)


def test_every_output_and_inheritance():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    pop = WriterPopulation(4)
    genes = torch.randn(4, GENES, device="cuda") * 0.1
    inherited = genes.clone()
    pop.reset(genes)
    x = torch.randn(4, 18, device="cuda")
    pop.previous.uniform_(-1, 1)
    inputs = torch.cat((x[:, :17]*pop.units, pop.previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
    w = pop.initial
    h = torch.einsum("ni,nij->nj", inputs, w[:, :INPUTS]).tanh()
    a = torch.einsum("nj,nij->ni", h, w[:, INPUTS:]).tanh()
    head = genes[:, WRITABLE:].reshape(4, FEATURES, WRITABLE)
    delta = torch.einsum("ni,nij->nj", torch.cat((h, w.flatten(1)), 1), head)
    expected = torch.nn.functional.normalize(w.flatten(1) + delta, dim=1) * pop.radius.flatten(1)
    rng = torch.cuda.get_rng_state()
    torch.testing.assert_close(pop.step(x)["action"], a)
    torch.testing.assert_close(pop.w.flatten(1), expected)
    assert torch.equal(rng, torch.cuda.get_rng_state())
    saved = pop.w.clone()
    pop.boundary()
    assert torch.equal(pop.w, saved) and not pop.previous.any()
    pop.enabled.zero_()
    pop.step(x)
    assert torch.equal(pop.w, saved)
    assert torch.equal(pop.writer, head) and torch.equal(genes, inherited)
    children = reproduce(genes)
    assert torch.equal(children[:4], inherited)
    assert (children[4:, WRITABLE:] != inherited[:, WRITABLE:].repeat(3, 1)).any(1).all()


def test_all_coordinates_individually_addressable():
    pop = WriterPopulation(WRITABLE)
    genes = torch.zeros(WRITABLE, GENES, device="cuda")
    genes[:, :WRITABLE] = .1
    genes[:, WRITABLE:].view_as(pop.writer)[:, -1] = torch.eye(WRITABLE, device="cuda")
    pop.reset(genes)
    pop.step(torch.zeros(WRITABLE, 18, device="cuda"))
    assert torch.equal(pop.w.flatten(1).argmax(1), torch.arange(WRITABLE, device="cuda"))
