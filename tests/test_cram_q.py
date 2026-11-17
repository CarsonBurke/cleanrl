import itertools

import pytest
import torch

from cleanrl.shared.cram_q import ChunkEnergy, banded_pairs, colour_groups

DEVICE = torch.device("cuda")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _random_head(energy, n, scale=1.0, seed=0):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    return scale * torch.randn(n, energy.head_size, device=DEVICE, generator=g)


def _all_assignments(energy):
    grid = itertools.product(range(energy.bins), repeat=energy.cells)
    return torch.tensor(list(grid), device=DEVICE)


def test_pair_count_and_colouring():
    assert len(banded_pairs(4, 6)) == 4 * 15 + 3 * 36
    for horizon, dim in ((1, 6), (3, 2), (4, 6)):
        groups = colour_groups(horizon, dim)
        cells = sorted(c for g in groups for c in g)
        assert cells == list(range(horizon * dim))
        pairs = set(banded_pairs(horizon, dim))
        for g in groups:
            assert not any((a, b) in pairs for a in g for b in g if a < b)


def test_quadratic_form_and_bins():
    energy = ChunkEnergy(3, 2, 8, DEVICE)
    out = _random_head(energy, 5)
    value, unary, pair = energy.split(out)
    j = energy.coupling(pair)
    assert torch.equal(j, j.transpose(1, 2))
    idx = torch.randint(0, 8, (5, energy.cells), device=DEVICE)
    psi = energy.pair_table[idx].flatten(1)
    expected = value + (unary * energy.unary_table[idx]).sum((-1, -2)) + 0.5 * torch.einsum("na,nab,nb->n", psi, j, psi)
    torch.testing.assert_close(energy.q_value(value, unary, pair, idx), expected, rtol=1e-5, atol=1e-5)
    assert torch.equal(energy.bins_of(energy.centers), torch.arange(8, device=DEVICE))


def test_conditionals_match_single_cell_substitution():
    energy = ChunkEnergy(2, 3, 5, DEVICE)
    value, unary, pair = energy.split(_random_head(energy, 4, seed=1))
    j = energy.coupling(pair)
    idx = torch.randint(0, 5, (4, energy.cells), device=DEVICE)
    fields = energy.conditionals(unary, j, idx)
    for c in range(energy.cells):
        q = []
        for b in range(5):
            sub = idx.clone()
            sub[:, c] = b
            q.append(energy.q_value(value, unary, pair, sub))
        q = torch.stack(q, -1)
        torch.testing.assert_close(fields[:, c] - fields[:, c, :1], q - q[:, :1], rtol=1e-4, atol=1e-4)


def test_gibbs_samples_the_boltzmann_distribution():
    energy = ChunkEnergy(2, 2, 3, DEVICE)
    value, unary, pair = energy.split(_random_head(energy, 1, seed=2))
    states = _all_assignments(energy)
    q = energy.q_value(value.expand(len(states)), unary.expand(len(states), -1, -1), pair.expand(len(states), -1, -1, -1), states)
    tau = 0.7
    exact = torch.softmax(q / tau, 0)

    chains, sweeps = 200000, 40  # TV sampling-noise floor at this size is ~0.005
    j = energy.coupling(pair).expand(chains, -1, -1)
    idx = torch.zeros(chains, energy.cells, dtype=torch.long, device=DEVICE)
    gumbel = energy.gumbel_(torch.rand(sweeps, chains, energy.cells, energy.bins, device=DEVICE))
    out = energy.gibbs(unary.expand(chains, -1, -1), j, idx, torch.full((chains,), 1 / tau, device=DEVICE), gumbel, sweeps)
    code = (out * energy.bins ** torch.arange(energy.cells - 1, -1, -1, device=DEVICE)).sum(1)
    empirical = torch.bincount(code, minlength=len(states)).float() / chains
    assert 0.5 * (empirical - exact).abs().sum().item() < 0.008


def test_mean_field_lower_bounds_soft_value_and_is_exact_without_pairs():
    energy = ChunkEnergy(2, 2, 4, DEVICE)
    states = _all_assignments(energy)
    for scale, tau in ((0.5, 0.5), (1.5, 0.3)):
        out = _random_head(energy, 1, scale=scale, seed=3)
        for exact_case in (False, True):
            if exact_case:
                out = out.clone()
                out[:, 1 + energy.cells * 4 :] = 0
            value, unary, pair = energy.split(out)
            n = len(states)
            q = energy.q_value(value.expand(n), unary.expand(n, -1, -1), pair.expand(n, -1, -1, -1), states)
            soft = tau * torch.logsumexp(q / tau, 0)
            bound, marginals = energy.mean_field(value, unary, pair, energy.coupling(pair), torch.full((1,), 1 / tau, device=DEVICE), 6)
            assert bound.item() <= soft.item() + 1e-4
            torch.testing.assert_close(marginals.sum(-1), torch.ones_like(marginals.sum(-1)))
            if exact_case:
                assert abs(bound.item() - soft.item()) < 1e-4
