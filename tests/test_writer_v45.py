import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v45 import SelfPopulation


def test_snapshot_all_rows_and_recursive_rule():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    p = SelfPopulation(16, native=True)
    fixed = SelfPopulation(16, native=True, birth_rule=True)
    g = torch.randn(16, 160, device="cuda")*.15
    p.reset(g)
    fixed.reset(g)
    for t in range(4):
        x = torch.randn(16, 18, device="cuda")
        for m in (p, fixed):
            w = m.w.clone()
            rule = m.initial if m.birth_rule else w
            f = torch.cat((x[:, :8], .1*x[:, 8:17], m.previous, x[:, 17:], torch.ones_like(x[:, :1])), 1)
            h = (f[:, None] @ w[:, :25]).tanh()
            z = f[:, None] @ rule[:, :25]
            action = (h @ w[:, 32:38].mT).tanh()
            meta = z.tanh() @ rule[:, 38:].mT
            out = torch.cat((action, meta), 2)
            src = torch.cat((f[:, :, None].expand(-1, -1, 4), w.new_zeros(16, 7, 4), h.expand(-1, 8, -1)), 1)
            dst = torch.cat((h.expand(-1, 32, -1), out.mT.expand(-1, -1, 4)), 1)
            local = torch.cat((torch.stack((w,src,dst), -1).flatten(1,2), m.position.expand(16,-1,-1)), 2)
            delta = (z + local @ rule[:, 25:32]).tanh() @ rule[:, 38:39].mT
            spread = m.spread + 2*torch.sigmoid(-5.2933048247-meta[:,0,1])
            m.step(x)
            torch.testing.assert_close(m.previous, action[:,0])
            torch.testing.assert_close(m.delta.flatten(1), delta.squeeze(2))
            torch.testing.assert_close(m.spread, spread)
            torch.testing.assert_close(m.w.norm(dim=(1,2)), g.norm(dim=1))
            assert (m.delta.abs().sum(0)>0).all()
        if t == 0:
            assert torch.equal(p.w, fixed.w)
        else:
            assert not torch.equal(p.delta, fixed.delta)


def test_centers_and_paired_noise():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    p = SelfPopulation(274)
    g = torch.randn(1,160,device="cuda").expand(274,-1)*.15
    p.reset(g)
    p.step(g.new_ones(274,18))
    assert torch.equal(p.w[0], p.w[127])
    assert not torch.equal(p.w[0], p.w[128])
    axis = torch.nn.functional.normalize(g+p.delta.flatten(1))
    cosine = (axis*torch.nn.functional.normalize(p.w.flatten(1))).sum(1)
    assert (cosine>.97).all()
    old = p.w.clone()
    p.boundary()
    assert torch.equal(old,p.w)
    assert p.previous.count_nonzero()==0
