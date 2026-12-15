"""The whole within-lifetime model is writable, including its controllers."""
import pytest
import torch
from torch.nn import functional as F

from scripts.write_arena import self_v3, self_v4


@pytest.mark.parametrize("model", [self_v3, self_v4])
def test_whole_model_updates_and_uses_updates(model):
    torch.manual_seed(1)
    start = model.initial()
    w = start.expand(8, -1, -1)
    bits = torch.linspace(-1, 1, 8, device="cuda").sign()
    args = (bits,) if model is self_v3 else (bits, bits.roll(1))
    after = w + model.change(w, *args)
    assert torch.isfinite(after).all()
    assert (after != w).any(0).all()
    frozen = torch.cat((w[:, :model.D], after[:, model.D:]), 1)
    changed = model.change(after, *args)[:, model.BIAS]
    fixed = model.change(frozen, *args)[:, model.BIAS]
    assert (changed - fixed).norm() > 0
    changed.sum().backward()
    assert start.grad[:model.D].norm() > 0


def test_feedback_is_causal_and_hidden_bits_are_hidden():
    torch.manual_seed(1)
    model = self_v4
    start = model.initial()
    y, u = model.data(4)
    # Force the first skip. Its sign first affects feedback after scoring.
    u[:, 0] = 1.
    other = y.clone()
    other[:, 0] *= -1
    with torch.no_grad():
        first = model.rollout(start, y, u, 24)
        second = model.rollout(start, other, u, 24)
        torch.testing.assert_close(first[0][:, :1], second[0][:, :1])
        torch.testing.assert_close(first[2][:, :25], second[2][:, :25])


def test_td_credit_matches_settled_policy_gradient():
    torch.manual_seed(1)
    n, delay = self_v4.N, 24
    y, u = self_v4.data(16)
    logits = torch.randn_like(y, requires_grad=True)
    buy = (u < logits.sigmoid()).float()
    pred = torch.randn_like(y)
    values = torch.randn(16, n+delay, device="cuda")
    loss = self_v4.objective(pred, buy, logits, values, y, delay)
    actual, = torch.autograd.grad(loss, logits)
    rewards = F.pad(1-(pred-y).square(), (delay, 0)) - self_v4.COST*F.pad(buy, (0, delay))
    returns = torch.stack([rewards[:, i:].sum(1) for i in range(n)], 1)
    adv = returns - 8*values[:, :n]
    centered = (adv-adv.mean(0))*16/15
    torch.testing.assert_close(actual, (logits.sigmoid()-buy)*centered/y.numel())
