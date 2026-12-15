import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v1 import GENES, Population
from cleanrl.weight_belief.evolved_writer_hc_v19 import StaticPopulation


def test_v19_matches_frozen_v1():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    n = 272
    old, new = Population(n), StaticPopulation(n)
    bank = torch.randn(n, GENES, device="cuda") * .15
    old.reset(bank)
    old.enabled.zero_()
    new.reset(bank[:, :108])
    for _ in range(5):
        x = torch.randn(n, 18, device="cuda")
        expected = old.step(x)["action"]
        x[:, -1].add_(10)
        torch.testing.assert_close(new.step(x)["action"], expected, rtol=1e-5, atol=1e-6)
        new.boundary()
    assert torch.equal(new.w.flatten(1), bank[:, :108])
