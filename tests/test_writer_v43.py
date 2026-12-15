import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v43 import PowerPopulation


def test_angular_law_and_scale():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    p = PowerPopulation(274, initial_cosine=.5)
    g = p.w.new_zeros(274, p.genes)
    g[:, 0] = 3
    p.reset(g)
    x = g.new_zeros(274, 18)
    samples = []
    for _ in range(256):
        p.w.copy_(p.initial)
        p.step(x)
        samples.append(p.w[256:].flatten(1).clone()/3)
    draws = torch.cat(samples)
    torch.testing.assert_close(draws.norm(dim=1), torch.ones_like(draws[:, 0]))
    assert abs(draws[:, 0].mean()-.5) < .004
    assert abs(draws[:, 0].var()-.75/247) < .0003
    assert draws[:, 1:].mean(0).abs().max() < .005
    assert torch.equal(p.w[0], p.w[127])
    assert not torch.equal(p.w[0], p.w[128])


def test_draw_only_affects_future_actions():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    p = PowerPopulation(16, native=True)
    control = PowerPopulation(16, native=True, power=False)
    g = (torch.randn(p.genes, device="cuda")*.1).repeat(16, 1)
    x = g.new_ones(16, 18)
    p.reset(g)
    control.reset(g)
    assert torch.equal(p.step(x)["action"], control.step(x)["action"])
    first = p.w.clone()
    assert not torch.equal(first[0], first[1])
    assert not torch.equal(p.step(x)["action"], control.step(x)["action"])
    p.reset(g)
    p.step(x)
    assert torch.equal(p.w, first)
    p.enabled.zero_()
    p.step(x)
    assert torch.equal(p.w, first)


def test_nonzero_head_reads_current_action_and_proposal():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    p = PowerPopulation(16, native=True, initial_cosine=.5)
    control = PowerPopulation(16, native=True, power=False)
    g = torch.randn(16, p.genes, device="cuda")*.1
    p.reset(g)
    control.reset(g)
    x = torch.randn(16, 18, device="cuda")
    action = control.step(x)["action"]
    features = torch.cat((x[:, :17]*p.units, action, x[:, 17:], torch.ones_like(x[:, :1]),
                          control.w.flatten(1)), dim=1)
    expected = 2*torch.sigmoid(-(features*p.head).sum(1))
    p.step(x)
    torch.testing.assert_close(p.spread, expected)
