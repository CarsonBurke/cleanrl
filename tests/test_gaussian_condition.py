"""Bayesian conditioning and delayed payoff through the posterior."""
import torch

from cleanrl.shared.gaussian_condition import GaussianWeights
from scripts.benchmark_bayes_decision import objective, optimum


def tensor(value):
    return torch.tensor(value, device="cuda", dtype=torch.float64)


def test_single_batch_and_sequential_updates_agree():
    torch.manual_seed(1)
    x = torch.randn(3, 24, 6, dtype=torch.float64, device="cuda")
    y = torch.randn(3, 24, 4, dtype=torch.float64, device="cuda")
    prior = GaussianWeights(torch.zeros_like(x[:, :4].mT), torch.eye(6, device="cuda", dtype=x.dtype).expand(3, -1, -1))
    batch = prior.condition_batch(x, y, 0.3)
    state = prior
    total = 0.
    for row, observation in zip(x.unbind(1), y.unbind(1)):
        state, score = state.condition(row, observation, 0.3)
        total = total + score
    torch.testing.assert_close(state, batch)
    # Integrated evidence must be independent of the row order.
    reverse = prior
    other = 0.
    for row, observation in zip(x.flip(1).unbind(1), y.flip(1).unbind(1)):
        reverse, score = reverse.condition(row, observation, 0.3)
        other = other + score
    torch.testing.assert_close(other, total)
    torch.testing.assert_close(reverse, state)


def test_zero_information_and_unseen_direction():
    prior = GaussianWeights(tensor([[0.], [2.]]), tensor([[1., 0.], [0., 3.]]))
    unchanged, _ = prior.condition(tensor([0., 0.]), tensor([100.]), 1.)
    torch.testing.assert_close(unchanged, prior)
    posterior, _ = prior.condition(tensor([1., 0.]), tensor([4.]), 1.)
    torch.testing.assert_close(posterior.mean, tensor([[2.], [2.]]))
    torch.testing.assert_close(posterior.cov, tensor([[.5, 0.], [0., 3.]]))
    mean, variance = posterior.predict(tensor([1., 0.]), 1.)
    torch.testing.assert_close(mean, tensor([2.]))
    torch.testing.assert_close(variance, tensor(1.5))


def test_information_changes_the_decision_gradient():
    a = tensor([.2, .2]).requires_grad_()
    m, v, r, c = tensor([0., 2.]), tensor([1., 1.]), tensor([.25, .25]), tensor([.25, .25])
    discount = tensor([.99**100, .99**400])
    value = objective(a, m, v, r, c, discount, update=True)
    expected = -c * a.square() + discount * (m.square() + v - v * r / (v * a.square() + r))
    torch.testing.assert_close(value, expected)
    grad, = torch.autograd.grad(value.sum(), a)
    assert grad[0] > 0 and grad[1] < 0
    frozen = objective(a, m, v, r, c, discount, update=False)
    torch.testing.assert_close(torch.autograd.grad(frozen.sum(), a)[0], -2 * c * a)
    best = optimum(v, r, c, discount)
    assert best[0] > 0 and best[1] == 0
