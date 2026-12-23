"""The direction probe's bookkeeping: projections keep inner products, history follows the basis, bins carry equal mass."""
import torch

from cleanrl.ppo_continuous_action_qsd_actor_direction_probe_v1 import DirectionBasis, mass_bins

DEVICE = torch.device("cuda")
SHAPES = [(8, 5), (8, 20), (4, 8)]


def random_parts():
    return [x for n_out, n_in in SHAPES for x in (torch.randn(n_out, n_in, device=DEVICE), torch.randn(n_out, device=DEVICE))]


def random_factors():
    square = lambda n: (lambda a: a @ a.mT)(torch.randn(n, 2 * n, device=DEVICE))  # noqa: E731
    return [(square(n_in + 1), square(n_out)) for n_out, n_in in SHAPES]


def dot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b))


def test_projection_and_history_follow_the_basis():
    torch.manual_seed(0)
    basis = DirectionBasis(SHAPES, 0.9, DEVICE)
    a, b = random_parts(), random_parts()
    basis.set_basis(random_factors())
    assert torch.allclose(dot(basis.project(a), basis.project(b)), dot(a, b), rtol=1e-3, atol=1e-3)
    basis.observe(basis.project(a))
    assert all(torch.allclose(x, torch.ones_like(x), atol=1e-3) for x in basis.agreement())
    basis.set_basis(random_factors())  # one observation: the mean is the gradient itself, in any basis
    norm = dot(a, a).sqrt()
    assert all(torch.allclose(m, c / norm, atol=1e-4) for m, c in zip(basis.mean, basis.project(a)))
    basis.observe(basis.project([-x for x in a]))
    assert all(x.max() < 0.01 for x in basis.agreement())  # flipped sign: little agreement


def test_mass_bins():
    torch.manual_seed(0)
    key, mass = torch.rand(100_000, device=DEVICE), torch.rand(100_000, device=DEVICE)
    index = mass_bins(key, mass, 5)
    total = torch.zeros(5, device=DEVICE).index_add_(0, index, mass)
    assert torch.allclose(total, total.mean().expand(5), rtol=1e-2)
    assert all(key[index == b].max() <= key[index == b + 1].min() for b in range(4))
