import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v44 import ActorBirth


def test_only_actor_inherited():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    p = ActorBirth(274)
    assert p.genes == p.writable == 124
    g = torch.randn(1, 124, device="cuda").expand(274, -1)*.15
    p.reset(g)
    for value in (p.encoder, p.readout, p.head):
        assert torch.equal(value[0], value[127])
        assert not torch.equal(value[0], value[128])
    writer = [v.clone() for v in (p.encoder, p.readout, p.head)]
    p.step(g.new_ones(274, 18))
    p.boundary()
    assert torch.equal(p.w[0], p.w[127])
    assert not torch.equal(p.w[0], p.w[128])
    for old, current in zip(writer, (p.encoder, p.readout, p.head)):
        assert torch.equal(old, current)
    p.reset(g)
    assert torch.equal(p.w.flatten(1), g)
    for old, current in zip(writer, (p.encoder, p.readout, p.head)):
        assert not torch.equal(old, current)


def test_native_writers_repeat_across_centers():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    p = ActorBirth(32, native=True)
    g = p.w.new_ones(32, 124)
    p.reset(g)
    old = p.encoder.clone()
    p.reset(g)
    assert torch.equal(p.encoder, old)
    assert torch.equal(old[:16], old[16:])
    assert not torch.equal(old[0], old[1])
