"""Distribution and graph replay checks for Power Spherical writer samples."""

import numpy as np
import pytest
import torch

from cleanrl.shared.power_write import power_direction, sample_beta
from cleanrl.shared.rollout_graph import RolloutStepGraph
from cleanrl.shared.runtime import configure_runtime


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def test_beta_native_moments_and_support():
    alpha = torch.tensor([0.5, 1, 2, 4, 12, 20], device="cuda")
    beta = alpha.flip(0)
    draws = sample_beta(alpha.expand(65536, -1), beta.expand(65536, -1))
    assert ((draws > 0) & (draws < 1)).all()
    total = alpha + beta
    mean = alpha / total
    variance = mean * (1 - mean) / (total + 1)
    assert ((draws.mean(0) - mean).abs() < 6 * (variance / len(draws)).sqrt()).all()
    torch.testing.assert_close(draws.var(0), variance, atol=0, rtol=0.06)


@pytest.mark.parametrize("dim,kappa", [(2, 0.), (3, 4.), (17, 20.)])
def test_axial_beta_and_isotropic_tangent(dim, kappa):
    n = 65536
    basis = torch.eye(dim, device="cuda")
    axis = (basis[0] - basis[1]) / 2**0.5
    mu = (axis * 7).expand(n, -1)
    draws = power_direction(mu, torch.full((n, 1), kappa, device="cuda"))
    torch.testing.assert_close(draws.norm(dim=1), draws.new_ones(n), rtol=0, atol=1e-5)
    axial = draws @ axis
    tangent = draws @ ((basis[0] + basis[1]) / 2**0.5)
    h = (dim - 1) / 2
    total = kappa + 2 * h
    mean = kappa / total
    var = 4 * (h + kappa) * h / (total**2 * (total + 1))
    tangent_var = (1 - mean**2 - var) / (dim - 1)
    assert (axial.mean() - mean).abs() < 6 * (var / n)**0.5
    assert (axial.var() / var - 1).abs() < 0.04
    assert tangent.mean().abs() < 6 * (tangent_var / n)**0.5
    assert (tangent.var() / tangent_var - 1).abs() < 0.04


def test_high_concentrations_preserve_1250d_tangent_and_zero_fallback():
    n, dim = 2048, 1250
    mu = torch.zeros(n, dim, device="cuda")
    mu[1::2, 0] = -5
    kappa = torch.tensor([1e6, 1e6, 1e12, 1e12], device="cuda").repeat(n // 4, 1).reshape(-1, 1)
    draws = power_direction(mu, kappa)
    torch.testing.assert_close(draws.norm(dim=1), mu.new_ones(n), rtol=0, atol=2e-6)
    assert (draws[::2, 0] > 0.99).all() and (draws[1::2, 0] < -0.99).all()
    h = (dim - 1) / 2
    expected = 4 * (kappa + h) * h / ((kappa + 2 * h) * (kappa + 2 * h + 1))
    ratio = draws[:, 1:].square().sum(1, keepdim=True) / expected
    torch.testing.assert_close(ratio.view(-1, 4).mean(0), mu.new_ones(4), rtol=0.01, atol=0)


def test_graph_uses_fresh_reproducible_gamma_and_tangent_draws():
    n, dim = 272, 1250
    mu = torch.zeros(n, dim, device="cuda")
    mu[:, 0] = 2

    def sample(x):
        return {"action": sample_beta(1 + x[:, :6], 2 + x[:, :6]),
                "direction": power_direction(mu, x[:, :1])}

    graph = RolloutStepGraph(sample, 2, n, (6,), "cuda")
    inputs = np.ones((n, 6), dtype=np.float32)
    state = torch.cuda.get_rng_state()
    actions = [graph.step(inputs).copy() for _ in range(2)]
    draws = graph.outputs["direction"].clone()
    assert not np.array_equal(*actions)
    assert not torch.equal(draws[0, :, 0], draws[1, :, 0])
    assert not torch.equal(draws[0, :, 1:], draws[1, :, 1:])
    assert draws.isfinite().all()
    torch.cuda.set_rng_state(state)
    graph.reset()
    for expected in actions:
        np.testing.assert_array_equal(graph.step(inputs), expected)
    assert torch.equal(graph.outputs["direction"], draws)
    graph.step(inputs * 1e6)
    assert graph.outputs["direction"][0, :, 0].mean() > .99
