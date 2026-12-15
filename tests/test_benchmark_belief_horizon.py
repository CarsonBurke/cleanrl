"""Exact timing and gradient checks for the finite hidden-sign decision chain."""
import pytest
import torch

from scripts.benchmark_belief_horizon import episodes, replay, sweep


@pytest.mark.parametrize("lag", [1, 8, 100])
def test_one_edge_per_sweep_and_exact_local_credit(lag):
    torch.manual_seed(1)
    model = replay(lag, True)
    p = torch.tensor([[.36, .97], [.5, .5], [.75, .99]], device="cuda", dtype=torch.float64)
    value = p.new_zeros((len(p), lag+1, 4))
    mass = torch.zeros_like(value)
    before = []
    for _ in range(lag + 1):
        value, mass, score = sweep(model, value, mass, p)
        before.append(score[:, 0])
    assert torch.stack(before).count_nonzero() == 0
    value, mass, score = sweep(model, value, mass, p)
    torch.testing.assert_close(mass.sum(-1), torch.ones_like(mass[..., 0]))
    # Differentiating the true closed-form expectation is only a test oracle.
    logits = p.logit().requires_grad_()
    write, adjust = logits.sigmoid().unbind(-1)
    expected = .5 + (write - .5) * (2*adjust - 1).pow(lag)
    oracle, = torch.autograd.grad(expected.sum(), logits)
    torch.testing.assert_close(score, oracle)
    torch.testing.assert_close((mass[:, 0] * value[:, 0]).sum(-1), expected.detach())


def test_first_write_and_every_toggle_affect_terminal_answer():
    torch.manual_seed(1)
    # Oracle, wrong write, one wrong toggle, two wrong toggles.
    p = torch.ones(4, 101, device="cuda")
    p[1, 0] = p[2, 57] = p[3, 1] = p[3, -1] = 0
    cue, _, memory, reward = episodes(100, p, 128)
    expected = p.new_tensor([1, 0, 0, 1], dtype=reward.dtype)
    torch.testing.assert_close(reward.mean(1), expected)
    assert ((cue.cumprod(-1)[3, :, 1:-1] != memory[3, :, 1:-1])).all()
