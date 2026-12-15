from contextlib import closing

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v42 import BetaPopulation, VariableRollouts


@torch.no_grad()
def test_beta_draws_and_previous_action():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    p = BetaPopulation(274, gaussian=False)
    # A constant hidden activation drives deliberately asymmetric logits.
    g = p.w.new_zeros(274, p.genes)
    g[:, 24*4] = 1.
    logits = torch.linspace(-3, 4, 12, device="cuda")
    g[:, 104:152:4] = logits / torch.tanh(g.new_tensor(1.))
    p.reset(g)
    x = p.w.new_zeros(274, 18)
    values = []
    for _ in range(512):
        action = p.step(x)["action"]
        values.append(action[256:].clone())
    assert torch.equal(action[:128], action[:1].expand(128, -1))
    assert not torch.equal(action[0], action[128])
    assert torch.equal(action, p.previous)
    a, b = (1+torch.nn.functional.softplus(logits)).chunk(2)
    torch.testing.assert_close(p.shapes[0], torch.cat((a, b)))
    u = (torch.cat(values)+1)/2
    assert (u > 0).all() and (u < 1).all()
    torch.testing.assert_close(u.mean(0), a/(a+b), rtol=0, atol=.01)
    torch.testing.assert_close(u.var(0), a*b/((a+b)**2*(a+b+1)), rtol=0, atol=.004)
    assert torch.corrcoef(u.T).triu(1).abs().max() < .05


@torch.no_grad()
def test_mean_and_local_visibility():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    p = BetaPopulation(16, sample_beta=False, gaussian=False, native=True)
    g = torch.randn(16, p.genes, device="cuda")*.1
    p.reset(g)
    for _ in range(3):
        x = torch.randn(16, 18, device="cuda")
        inputs = torch.cat((x[:, :17]*p.units, p.previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
        h = (inputs[:, None] @ p.w[:, :25]).tanh()
        shapes = (1 + torch.nn.functional.softplus(h @ p.w[:, 26:].mT)).squeeze(1)
        a, b = shapes.chunk(2, 1)
        src = torch.cat((inputs[:, :, None].expand(-1, -1, 4), torch.zeros_like(h), h.expand(-1, 12, -1)), 1)
        dst = torch.cat((h.expand(-1, 26, -1), shapes[:, :, None].expand(-1, -1, 4)), 1)
        layer = torch.zeros_like(src)
        layer[:, 26:] = 1
        features = torch.stack((p.w, src, dst, layer), -1).flatten(1, 2)
        context = torch.cat((inputs, p.w.flatten(1)), 1)[:, None] @ p.encoder
        hidden = (context + features @ p.readout[:, :4]).relu().square()
        readout = g[:, p.split+128:].view(16, 32, 152)
        expected = (hidden*readout.mT).sum(-1)
        action = p.step(x)["action"]
        torch.testing.assert_close(action, 2*a/(a+b)-1, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(p.delta.flatten(1), expected, atol=2e-6, rtol=1e-5)


@torch.no_grad()
def test_paired_replay_and_native_reset():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    p = BetaPopulation(274)
    g = torch.randn(p.genes, device="cuda")*.1
    with closing(VariableRollouts(p, 128, 9, 1)) as runner:
        scores = runner.run(g.repeat(128, 1), g)
        np.testing.assert_array_equal(scores[:, 0], scores[:, 127])
        assert not np.array_equal(scores[:, 0], scores[:, 128])
    p = BetaPopulation(32, native=True)
    x = p.w.new_zeros(32, 18)
    results = []
    for _ in range(2):
        p.reset(g.repeat(32, 1))
        results.append(p.step(x)["action"].clone())
    assert torch.equal(*results)
    assert torch.equal(results[0][:16], results[0][16:])
    assert not torch.equal(p.step(x)["action"], results[0])
