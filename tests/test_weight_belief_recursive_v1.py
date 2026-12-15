"""Independent validation only. Training never unrolls the writer graph."""
from itertools import product

import pytest
import torch

from scripts.weight_belief.recursive_v1 import bellman


@pytest.mark.parametrize("delay", [0, 1, 5])
def test_values_and_weight_credit_against_exact_unroll(delay):
    # Exhaustively average nuisance and keep the same observed sign across
    # both evaluated weights. A separate direction tests negative reliability.
    theta = torch.tensor([.87, .12, -.52], dtype=torch.double, device="cuda", requires_grad=True)
    a, d, b = theta.unbind()
    signs = theta.new_tensor(list(product((-1., 1.), repeat=delay)))
    hidden_mean = -.8
    w = b.expand(len(signs))
    tape = []
    for noise in signs.T:
        tape.append((w.detach(), noise))
        w = a*w + d*noise
    payoff = (2*hidden_mean*w - w.square()).mean()
    truth, = torch.autograd.grad(payoff, theta)
    with torch.no_grad():
        g, k, offset = bellman(a, d, theta.new_tensor([2*hidden_mean, -2.]), delay)
        value = offset[-1] + b*g[-1, 0] + .5 * k[-1] * b.square()
        torch.testing.assert_close(value, payoff)
        local = torch.zeros_like(theta)
        local[2] = g[-1, 0] + k[-1]*b
        for t, (state, noise) in enumerate(tape):
            remaining = delay - t - 1
            slope = g[remaining, 0] + k[remaining] * (a*state + d*noise)
            local[0] += (slope * state).mean()
            local[1] += (slope * noise).mean()
        torch.testing.assert_close(local, truth, atol=1e-12, rtol=1e-12)


def test_weight_intervention_holds_evidence_fixed():
    a = torch.tensor(1., device="cuda")
    g, k, _ = bellman(a, a*0, a.new_tensor([1.6, -1.6, -2.]), 128)
    # The identical current weight needs opposite updates for the two
    # evidence histories. No function of just that weight can do both.
    slope = g[-1] + k[-1]*.25
    torch.testing.assert_close(slope, a.new_tensor([1.1, -2.1]))
