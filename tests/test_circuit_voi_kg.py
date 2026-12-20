"""Unit tests for exact KG, linear action basis, and Fisher-KL Beta logit calibration."""
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Beta, kl_divergence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research" / "circuit_equilibrium"))
sys.path.insert(0, str(ROOT))

from cleanrl.ppo_continuous_action_circuit_voi_v2 import (
    TangentCircuitExplorer,
    calibrate_beta_tilt_np,
    exact_correlated_kg as kg_v2,
)
from unified_v5 import exact_correlated_kg as kg_v5


def _mc_kg(mu, c, n_samples=200_000, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n_samples, generator=g, dtype=torch.float64)
    vals = mu.double()[..., :, None] + c.double()[..., :, None] * z
    return vals.amax(dim=-2).mean(dim=-1) - mu.double().amax(dim=-1)


def test_exact_kg_matches_monte_carlo_and_both_impls_agree():
    g = torch.Generator().manual_seed(42)
    mu = torch.randn(64, 8, generator=g, dtype=torch.float64)
    c = 0.7 * torch.randn(64, 8, generator=g, dtype=torch.float64)
    out_v5 = kg_v5(mu, c)
    out_v2 = kg_v2(mu, c)
    torch.testing.assert_close(out_v5, out_v2, rtol=1e-12, atol=1e-12)
    mc = _mc_kg(mu, c)
    assert float((out_v5 - mc).abs().max()) < 5e-3


def test_exact_kg_nontransitive_and_tie_edge_cases():
    for fn in (kg_v5, kg_v2):
        for dtype in (torch.float32, torch.float64):
            eps = 1e-7 if dtype == torch.float32 else 1e-13
            c1 = torch.tensor([[1.0, 1.0, 1.0, -1.0]], dtype=dtype)
            m1 = torch.tensor([[1.2 * eps, 0.6 * eps, 0.0, 0.0]], dtype=dtype)
            expected1 = 2.0 / math.sqrt(2.0 * math.pi)
            assert abs(float(fn(m1, c1)) - expected1) < 1e-5

            c2 = torch.tensor([[0.0, 0.7 * eps, 1.4 * eps]], dtype=dtype)
            m2 = torch.tensor([[-1.0, -1.0, -1.0]], dtype=dtype)
            assert float(fn(m2, c2)) < 1e-5

            c3 = torch.tensor([[0.5, 0.5, 0.5]], dtype=dtype)
            m3 = torch.tensor([[0.2, 0.2, 0.2]], dtype=dtype)
            assert float(fn(m3, c3)) == 0.0

            c4 = torch.zeros((4, 6), dtype=dtype)
            m4 = torch.randn((4, 6), dtype=dtype)
            assert float(fn(m4, c4).abs().max()) == 0.0

            c5 = torch.tensor([[-1.0, 0.0, 1.0]], dtype=dtype)
            m5 = torch.tensor([[0.0, -10.0, 0.0]], dtype=dtype)
            assert abs(float(fn(m5, c5)) - expected1) < 1e-5

            c6 = torch.tensor([[-1e-20, 0.0, 1e-20]], dtype=dtype)
            m6 = torch.tensor([[-100.0, 0.0, -100.0]], dtype=dtype)
            val6 = fn(m6, c6)
            assert torch.isfinite(val6).all() and float(val6) < 1e-12


def test_fisher_beta_tilt_matches_exact_kl_divergence():
    rng = np.random.default_rng(123)
    # Test both moderate and saturated bang-bang Beta regimes
    base_logits = rng.normal(0.0, 2.0, size=(32, 12)).astype(np.float32)
    raw_delta = rng.normal(0.0, 1.0, size=(32, 6)).astype(np.float32)
    target_kl = 0.02
    tilt = calibrate_beta_tilt_np(base_logits, raw_delta, target_kl=target_kl, max_logit=1.5)
    assert tilt.shape == (32, 6) and np.isfinite(tilt).all()

    la = torch.from_numpy(base_logits[:, :6])
    lb = torch.from_numpy(base_logits[:, 6:])
    t = torch.from_numpy(tilt)
    base_dist = Beta(torch.nn.functional.softplus(la) + 1.0, torch.nn.functional.softplus(lb) + 1.0)
    beh_dist = Beta(torch.nn.functional.softplus(la + t) + 1.0, torch.nn.functional.softplus(lb - t) + 1.0)
    exact_kl = kl_divergence(beh_dist, base_dist).sum(dim=1).numpy()
    # Second-order Fisher KL should track target_kl=0.02 closely across diverse Beta shapes
    assert 0.014 < float(exact_kl.mean()) < 0.028
    assert float(exact_kl.max()) < 0.05


def test_linear_action_basis_zero_mean_unit_norm():
    alpha = torch.full((40_000, 6), 3.0)
    beta = torch.full((40_000, 6), 5.0)
    samples = Beta(alpha, beta).sample()
    psi = TangentCircuitExplorer.linear_action_basis(samples, alpha, beta)
    assert psi.shape == (40_000, 6)
    assert float(psi.mean(0).abs().max()) < 0.02
    assert abs(float(psi.square().sum(1).mean()) - 1.0) < 0.05
