"""Credit assignment invariants on the nonlinear self-writer."""
import torch

from scripts.write_arena.credit_v2 import BLOCK, END, collect, gradient, initial, zero_tail
from scripts.write_arena.credit_v4 import corrected, probabilities


def test_two_adjoint_blocks_recover_full_bptt():
    torch.manual_seed(1)
    w = initial().detach()
    # Use a moderate sequence for the numerical identity. End at a block
    # boundary so the intermediate state is directly available.
    batch = collect(w, 32)
    baseline = torch.randn(END, device="cuda")
    for marginal in (True, False):
        target = gradient(batch, BLOCK, 40, zero_tail(batch), baseline, marginal)
        tail = gradient(batch, 24, 40, zero_tail(batch), baseline, marginal)
        composed = gradient(batch, BLOCK, 24, tail, baseline, marginal)
        torch.testing.assert_close(composed, target, rtol=5e-4, atol=2e-4)


def test_expected_residual_recovers_full_and_variance():
    torch.manual_seed(1)
    approx, full = torch.randn(2, 16, 5, device="cuda", dtype=torch.float64)
    p = probabilities(torch.arange(16, device="cuda"), .5)
    torch.testing.assert_close(p.mean(), p.new_tensor(.5))
    assert p.min() >= .01 and p.max() <= 1.
    # Enumerate the two outcomes of each lane's independent coin.
    yes = corrected(approx, full, p, torch.ones_like(p, dtype=torch.bool))
    no = corrected(approx, full[:0], p, torch.zeros_like(p, dtype=torch.bool))
    p = p[:, None]
    torch.testing.assert_close(p*yes + (1-p)*no, full)
    variance = p*(yes-full).square() + (1-p)*(no-full).square()
    torch.testing.assert_close(variance, (1/p-1)*(full-approx).square())
