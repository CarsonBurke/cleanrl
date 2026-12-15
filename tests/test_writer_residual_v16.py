import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v16 import GENES, ResidualPopulation, retract


def test_retract_identity_cancellation_and_large_rewrite():
    w = torch.randn(4, 50, 25, device="cuda")
    radius = w.norm(dim=(1, 2), keepdim=True)
    delta = torch.stack((torch.zeros_like(w[0]), -w[1], -2*w[2], 100*w[0]))
    new = retract(w, delta, radius)
    assert torch.equal(new[:2], w[:2])
    torch.testing.assert_close(new[2], -w[2])
    torch.testing.assert_close(new[3], torch.nn.functional.normalize((w[3]+delta[3]).flatten(), dim=0).view_as(w[3])*radius[3])
    torch.testing.assert_close(new.norm(dim=(1, 2), keepdim=True), radius)


def test_exact_forward_and_write_without_rng():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    pop = ResidualPopulation(8)
    genes = torch.randn(8, GENES, device="cuda") * .15
    pop.reset(genes)
    pop.previous.uniform_(-1, 1)
    x = torch.randn(8, 18, device="cuda")
    inputs = torch.cat((x[:, :17] * pop.units, pop.previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
    a, b = pop.initial.chunk(2, 1)
    base = (inputs[:, None] @ a.mT).tanh()
    delta = (((inputs[:, None] + pop.initial) @ a.mT).tanh() - base) @ b.mT
    expected = torch.nn.functional.normalize((pop.initial + delta).flatten(1), dim=1) * genes.norm(dim=1, keepdim=True)
    state = torch.cuda.get_rng_state()
    action = pop.step(x)["action"]
    assert torch.equal(state, torch.cuda.get_rng_state())
    torch.testing.assert_close(action, (base @ b.mT)[:, 0, :6].tanh())
    torch.testing.assert_close(pop.w.flatten(1), expected)
    assert torch.equal(pop.previous, action)
    assert torch.equal(pop.initial.flatten(1), genes)
    saved = pop.w.clone()
    pop.boundary()
    assert not pop.previous.any()
    pop.enabled.zero_()
    pop.step(x)
    assert torch.equal(pop.w, saved)
