"""Enumerate actual internal trajectories independently of the training simulator."""
import itertools

import pytest
import torch

from scripts.benchmark_marginal_memory_v1 import (
    FEE, HORIZONS, endpoint, expected, inverse, local_scores, moments,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
OPTIONS = dict(dtype=torch.float64, device="cuda")


@pytest.mark.parametrize("horizon", [1, 3, 7])
@pytest.mark.parametrize("p0", [.19, .5, .88])
def test_exact_law_scores_and_variance(horizon, p0):
    theta = torch.tensor(p0, **OPTIONS).logit().requires_grad_()
    p = theta.sigmoid()
    buy = .37
    rho = -.6
    h = torch.tensor(horizon, **OPTIONS)
    bits = torch.tensor(list(itertools.product([0, 1], repeat=horizon+1)), **OPTIONS)
    writes, target = bits[:, :-1], bits[:, -1]
    # Evolve an actual register instead of using a parity/count shortcut.
    register = torch.ones_like(target)
    for keep in writes.T:
        register = torch.where(keep.bool(), register, -register)
    hit = (register == 2 * target - 1).double()
    prob = torch.where(writes.bool(), p, 1-p).prod(-1) * (1 + rho*(2*target-1))/2
    value = (1-buy)*.5 + buy*(prob @ (hit - FEE))
    true_grad, = torch.autograd.grad(value, theta)
    torch.testing.assert_close(value, expected(p, buy, h, rho))
    torch.testing.assert_close(prob @ (register > 0).double(), endpoint(p, h))
    mean, vs, vm = moments(p, buy, h, rho)
    sampled, observed, _ = local_scores(p, h, writes.sum(1))
    torch.testing.assert_close(mean, true_grad)
    for score, variance in ((sampled, vs), (observed, vm)):
        g = score * (hit - .5)
        torch.testing.assert_close(buy * (prob @ g), true_grad)
        torch.testing.assert_close(buy * (prob @ g.square()) - true_grad.square(), variance)
    for mask in (register > 0, register < 0):
        torch.testing.assert_close(prob[mask] @ sampled[mask], prob[mask] @ observed[mask])
    assert vm <= vs + 1e-12


def test_endpoint_inverse_and_gradient_even_at_symmetric_start():
    q = torch.tensor([.01, .3, .5, .66, .99], **OPTIONS)[:, None]
    h = torch.tensor(HORIZONS, **OPTIONS)
    p = inverse(q, h)
    torch.testing.assert_close(endpoint(p, h), q.expand_as(p), rtol=1e-12, atol=1e-12)
    score_plus = local_scores(p, h, h)[2]
    score_minus = local_scores(p, h, h-1)[2]
    for rho in (-.8, 0., .8):
        direction = (q * score_plus - (1-q) * score_minus) * rho/2
        torch.testing.assert_close(direction, (rho*q*(1-q)).expand_as(p))
    assert (moments(p[2], .5, h, .8)[0][1:] == 0).all()
