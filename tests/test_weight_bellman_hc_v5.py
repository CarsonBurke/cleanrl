import pytest
import torch

from cleanrl.shared.weight_bellman import policy
from cleanrl.shared.weight_bellman_v5 import ScalarWeightBellman
from cleanrl.weight_belief.weight_bellman_hc_v5 import Args


@pytest.fixture
def data():
    torch.manual_seed(1)
    model = ScalarWeightBellman(3, 2, Args(num_envs=4, capacity=16), "cuda")
    s, a, r, nxt = [torch.randn(4, n, device="cuda") for n in (3, 2, 1, 3)]
    done = torch.tensor([False, True, False, True], device="cuda")
    return model, s, a, r.flatten(), nxt, done, torch.randn_like(model.w)


def test_recursive_target_equals_fixed_action_derivative(data):
    model, s, a, r, nxt, done, w = data
    _, value, slope = model._targets(s, a, r, nxt, done, w)
    assert not value.requires_grad and not slope.requires_grad
    w.requires_grad_()
    proposal, _ = model.target_writer(w, s, a, r, nxt)
    q1, q2, _ = model.target(nxt, proposal, policy(nxt, proposal))
    actual = r + model.args.gamma * (~done) * torch.minimum(q1, q2)
    torch.testing.assert_close(value, actual)
    torch.testing.assert_close(slope, torch.autograd.grad(actual.sum(), w)[0])


def test_derivative_loss_trains_both_critics(data):
    model, s, a, r, nxt, done, w = data
    _, value, slope = model._targets(s, a, r, nxt, done, w)
    _, loss, _, _ = model._losses(s, a, r, nxt, w, value, slope)
    loss.backward()
    for net in (model.critic.q1, model.critic.q2):
        assert net[0].weight.grad.norm() > 0
    assert all(p.grad is None for p in model.slow + list(model.writer.parameters()))


def test_total_slope_has_symmetric_jacobian(data):
    model, s, *_, w = data
    model.target.double()
    w = w.double().requires_grad_()
    s = s.double()
    q1, q2, _ = model.target(s, w, policy(s, w))
    g, = torch.autograd.grad(torch.minimum(q1, q2).sum(), w, create_graph=True)
    torch.testing.assert_close(g, model._continuation(s, w)[1])
    u, v = torch.randn_like(w), torch.randn_like(w)
    hu, = torch.autograd.grad(g, w, u, retain_graph=True)
    hv, = torch.autograd.grad(g, w, v)
    torch.testing.assert_close((hu * v).sum(), (hv * u).sum())
