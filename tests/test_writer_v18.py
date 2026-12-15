import numpy as np
import torch

from cleanrl.weight_belief.evolved_writer_hc_v17 import GENES, WRITABLE, WriterPopulation
from cleanrl.weight_belief.evolved_writer_hc_v18 import inherit, reproduce


def test_inheritance_uses_winning_lanes_without_monitor_leak():
    n = 16
    bank = torch.randn(n, GENES, device="cuda")
    original = bank.clone()
    scores = np.tile(np.r_[np.arange(n), np.arange(n), 999, 999], (5, 1))
    pop = WriterPopulation(2*n+2)
    pop.w.copy_(torch.arange(2*n+2, device="cuda")[:, None, None])
    parents, _, idx, trials, winner = inherit(bank, scores, pop.w, np.random.default_rng([1, 18]))
    np.testing.assert_array_equal(idx, [15, 14, 13, 12])
    assert set(trials) <= {0, 1}
    assert torch.equal(bank, original) and torch.equal(winner, original[-1])
    expected = torch.as_tensor(idx + n*trials, device="cuda")[:, None].expand(-1, WRITABLE)
    assert torch.equal(parents[:, :WRITABLE], expected)
    assert torch.equal(parents[:, WRITABLE:], original[-4:].flip(0)[:, WRITABLE:])
    torch.manual_seed(1)
    children = reproduce(parents)
    torch.manual_seed(1)
    baseline = reproduce(original[-4:].flip(0))
    torch.testing.assert_close(children[:, :WRITABLE] - baseline[:, :WRITABLE],
                               (parents - original[-4:].flip(0))[:, :WRITABLE].repeat(4, 1))
    assert torch.equal(children[:, WRITABLE:], baseline[:, WRITABLE:])
