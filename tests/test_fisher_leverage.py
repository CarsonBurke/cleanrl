"""Contracts of the Beta Fisher leverage: it is g^T F^{-1} g, and its mean is the parameter count."""
import pytest
import torch
from torch.distributions import Beta

from cleanrl.shared.fisher_leverage import beta_fisher_leverage

CONCENTRATIONS = [(1.0, 1.0), (1.3, 4.0), (6.0, 2.5), (40.0, 55.0), (300.0, 120.0)]


@pytest.mark.parametrize("alpha,beta", CONCENTRATIONS)
def test_leverage_matches_autograd_score_and_inverse_fisher(alpha, beta):
    concentration = torch.tensor([alpha, beta], dtype=torch.float64, requires_grad=True)
    x = torch.tensor([0.05, 0.3, 0.5, 0.8, 0.97], dtype=torch.float64)
    scores = torch.stack([torch.autograd.grad(Beta(*concentration).log_prob(v), concentration)[0] for v in x])
    trigamma = lambda value: torch.polygamma(1, torch.tensor(value, dtype=torch.float64))
    total = trigamma(alpha + beta)
    fisher = torch.stack([torch.stack([trigamma(alpha) - total, -total]),
                          torch.stack([-total, trigamma(beta) - total])])
    expected = torch.einsum("ni,ij,nj->n", scores, torch.linalg.inv(fisher), scores)
    got = beta_fisher_leverage(torch.full_like(x, alpha)[:, None], torch.full_like(x, beta)[:, None], x[:, None])
    torch.testing.assert_close(got, expected, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("alpha,beta", CONCENTRATIONS)
def test_mean_leverage_is_the_parameter_count(alpha, beta):
    act_dim, samples = 6, 400_000
    shape = (samples, act_dim)
    a = torch.full(shape, alpha, device="cuda")
    b = torch.full(shape, beta, device="cuda")
    torch.manual_seed(0)
    x = Beta(a.double(), b.double()).sample().clamp(1e-12, 1 - 1e-12).float()
    leverage = beta_fisher_leverage(a, b, x)
    assert leverage.dtype == torch.float64
    assert leverage.mean().item() == pytest.approx(2 * act_dim, rel=0.02)


def test_leverage_compiles_as_one_graph():
    a = 1.0 + torch.rand(128, 6, device="cuda") * 50
    b = 1.0 + torch.rand(128, 6, device="cuda") * 50
    x = torch.rand(128, 6, device="cuda").clamp(1e-6, 1 - 1e-6)
    compiled = torch.compile(beta_fisher_leverage, fullgraph=True, dynamic=False)
    torch.testing.assert_close(compiled(a, b, x), beta_fisher_leverage(a, b, x))
