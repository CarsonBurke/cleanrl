import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v16 import retract
from cleanrl.weight_belief.evolved_writer_hc_v35 import LocalPopulation


@torch.no_grad()
def test_shared_writer_matches_all_local_edges():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    n = 17
    p = LocalPopulation(n)
    assert p.genes == 5052
    p.reset(torch.randn(n, p.genes, device="cuda") * .08)
    for _ in range(4):
        x = torch.randn(n, 18, device="cuda")
        inp = torch.cat((x[:, :17]*p.units, p.previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
        h = (inp[:, None] @ p.w[:, :25]).tanh()
        a = (h @ p.w[:, 25:].mT).tanh().squeeze(1)
        src = torch.cat((inp[:, :, None].expand(-1, -1, 4), h.expand(-1, 6, -1)), 1)
        dst = torch.cat((h.expand(-1, 25, -1), a[:, :, None].expand(-1, -1, 4)), 1)
        tag = torch.zeros_like(src)
        tag[:, 25:] = 1
        local = torch.stack((p.w, src, dst, tag), -1).flatten(1, 2)
        context = torch.cat((inp, p.w.flatten(1)), 1)[:, None] @ p.encoder
        hidden = (context + local @ p.readout[:, :4]).relu().square()
        delta = (hidden @ p.readout[:, 4:, :].mT).view_as(p.w)
        new = retract(p.w, delta, p.radius)
        actual = p.step(x)["action"]
        torch.testing.assert_close(actual, a, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(p.delta, delta, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(p.w, new, rtol=1e-5, atol=1e-6)
