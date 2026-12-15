import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v48 import OptimizerBirth, founder


def test_first_reward_updates_previous_sample_and_boundary():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    p = OptimizerBirth(274)
    g = founder(1, p.w.device)
    p.reset(g.expand(274, -1))
    torch.testing.assert_close(p.rates[0],g.new_tensor([.002,.9,.05,0.]))
    x = g.new_zeros(274,18)
    p.step(x)
    torch.testing.assert_close(p.w, p.initial)
    assert torch.equal(p.trace[0], p.trace[127])
    assert not torch.equal(p.trace[0], p.trace[128])
    before = p.w.clone()
    trace = p.trace.clone()
    x[:64,17] = 1
    x[64:128,17] = -1
    p.step(x)
    update = before + p.radius*.002*x[:,17,None,None]*trace
    expected = p.radius*torch.nn.functional.normalize(update.flatten(1)).view_as(p.w)
    torch.testing.assert_close(p.w, expected)
    torch.testing.assert_close(p.baseline, x[:,17]*.05)
    old = p.w.clone()
    p.boundary()
    assert p.trace.count_nonzero()==0
    p.step(x)
    torch.testing.assert_close(p.w, old)


def test_seed_optimizer_aligns_to_hidden_tangent_preference():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    p = OptimizerBirth(1280)
    g = founder(1,p.w.device)
    p.reset(g.expand(len(p.w), -1))
    # Auxiliary reward measures a random target direction in parameter
    # space. Rewards arrive one call after the perturbations. No target
    # information enters the optimizer except through observed reward.
    p.rates[:, 1] = 0.
    x = g.new_zeros(len(p.w),18)
    p.step(x)
    sign = torch.arange(len(x), device=x.device)%2*2-1
    initial = p.w.clone()
    for _ in range(256):
        x[:,17] = sign*p.trace[:,32,0]*12.65
        p.step(x)
    diff = (p.w-initial)[:,32,0]*sign
    assert diff[256:].mean()>.04
    torch.testing.assert_close(p.w.flatten(1).norm(dim=1),p.radius.flatten())
