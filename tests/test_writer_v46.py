import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v45 import SelfPopulation
from cleanrl.weight_belief.evolved_writer_hc_v46 import TimescalePopulation


def test_scales_and_matched_initial_step():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    a = SelfPopulation(16, native=True)
    b = TimescalePopulation(16, write_scale=1, noise_rms=.1, native=True)
    c = TimescalePopulation(16, native=True)
    genome = torch.randn(16, 160, device="cuda")*.15
    x = genome.new_ones(16, 18)
    for p in (a, b, c):
        p.reset(genome)
        p.step(x)
    assert torch.equal(a.w, b.w)
    assert torch.equal(a.previous, c.previous)
    torch.testing.assert_close(c.delta, a.delta*.001)
    torch.testing.assert_close((2/c.spread-1)/(2/a.spread-1), torch.full_like(a.spread, 19999/199))
    torch.testing.assert_close(c.w.norm(dim=(1,2)), a.radius.flatten())
