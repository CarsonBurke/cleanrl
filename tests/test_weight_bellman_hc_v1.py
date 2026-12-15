"""CUDA checks for direct and recursive weight derivatives in the online learner."""
from types import SimpleNamespace

import pytest
import torch

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.weight_bellman import WeightBellman, direct_gradient, grade_target, policy


def test_policy_and_direct_gradient_include_bias_and_tanh():
    torch.manual_seed(1)
    obs = torch.randn(16, 17, device="cuda", dtype=torch.float64)
    w = torch.randn(16, 6, 18, device="cuda", dtype=obs.dtype, requires_grad=True)
    x = torch.cat((obs / (17 ** .5), torch.ones_like(obs[:, :1])), dim=1)
    action = torch.einsum("nai,ni->na", w, x).tanh()
    dqda = torch.randn_like(action)
    expected, = torch.autograd.grad(action, w, grad_outputs=dqda)
    torch.testing.assert_close(policy(obs, w.detach()), action.detach())
    torch.testing.assert_close(direct_gradient(obs, w.detach(), dqda), expected)


def test_recursive_credit_equals_full_discounted_derivative():
    """The action path belongs in dQ/da, leaving only retention at fixed action."""
    torch.manual_seed(1)
    gamma, horizon = 0.91, 5
    obs = torch.randn(horizon, 3, 4, device="cuda", dtype=torch.float64)
    retention = 0.5 + 0.45 * torch.rand(horizon, 3, 2, 1, device="cuda", dtype=obs.dtype)
    writer = torch.randn(horizon, 3, 2, 5, device="cuda", dtype=obs.dtype) * 0.2
    targets = torch.randn(horizon, 3, 2, device="cuda", dtype=obs.dtype)
    initial = torch.randn_like(writer[0], requires_grad=True)
    done = torch.zeros(horizon, 3, device="cuda", dtype=torch.bool)
    done[1, 0] = True
    done[3, 1] = True

    # Exact finite unroll for the oracle only. Each action also affects the
    # next write, so omitting that effect from the action gradient is detectable.
    weights, actions = [initial], []
    discount = obs.new_ones(3)
    total = obs.new_zeros(())
    for t in range(horizon):
        w = weights[t]
        action = ((w[..., :-1] * (obs[t, :, None, :] / 2)).sum(-1) + w[..., -1]).tanh()
        actions.append(action)
        total = total - (discount * (action - targets[t]).square().sum(1)).sum()
        weights.append(retention[t] * w + writer[t] * action.unsqueeze(-1))
        discount = discount * gamma * (~done[t])
    expected, *action_grads = torch.autograd.grad(total, [initial, *actions])

    tail = torch.zeros_like(initial)
    for t in reversed(range(1, horizon)):
        tail = grade_target(obs[t], weights[t].detach(), action_grads[t] / gamma**t,
                            tail, retention[t - 1], done[t - 1], gamma)
    direct = direct_gradient(obs[0], initial.detach(), action_grads[0])
    assert tail.norm() > 0
    torch.testing.assert_close(direct + tail, expected)


def test_boundary_masks_cut_nonzero_future_credit_per_lane():
    torch.manual_seed(1)
    obs = torch.randn(3, 4, device="cuda")
    w = torch.randn(3, 2, 5, device="cuda")
    dqda = torch.randn(3, 2, device="cuda")
    tail = torch.randn_like(w)
    retention = torch.rand(3, 2, 1, device="cuda")
    terminal = torch.tensor([False, True, False], device="cuda")
    actual = grade_target(obs, w, dqda, tail, retention, terminal, 0.99)
    expected = 0.99 * retention * (direct_gradient(obs, w, dqda) + tail)
    expected[1].zero_()
    torch.testing.assert_close(actual, expected)


def make_learner(recursive):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    args = SimpleNamespace(seed=1, num_envs=16, gamma=0.99, recursive=recursive, batch_size=32, capacity=128,
                           exploration=0.15, writer_lr=0.0003, critic_lr=0.0003, retention=0.94, tau=0.01)
    return WeightBellman(17, 6, args, "cuda")


@pytest.mark.parametrize("recursive", [False, True])
def test_online_weights_reset_and_remain_outside_optimizer_graph(recursive):
    learner = make_learner(recursive)
    assert learner.w.shape == (16, 6, 18)
    assert not learner.w.count_nonzero()
    optimized = [p for opt in learner.optimizers for group in opt.param_groups for p in group["params"]]
    assert optimized and all(p is not learner.w for p in optimized)
    before = torch.nn.utils.parameters_to_vector(optimized).detach()
    obs = torch.randn(16, 17, device="cuda")
    first, second = learner.act(obs), learner.act(obs)
    assert first.shape == (16, 6) and not torch.equal(first, second)
    assert first.isfinite().all() and first.abs().max() <= 1
    lanes = torch.arange(16, device="cuda")
    clear = torch.zeros_like(lanes, dtype=torch.bool)
    for step in range(5):
        terminated, truncated = (lanes == 0, lanes == 1) if step == 4 else (clear, clear)
        action = learner.act(obs).detach()
        reward = torch.randn(16, device="cuda")
        nxt = torch.randn_like(obs)
        learner.step(obs, action, reward, nxt, terminated, truncated)
        assert not learner.w.requires_grad and learner.w.grad_fn is None
        assert learner.w.isfinite().all()
        for value in vars(learner).values():
            if isinstance(value, torch.Tensor):
                assert value.grad_fn is None
        assert all(p.grad is None or p.grad.grad_fn is None for p in optimized)
        if step == 3:
            assert learner.w[:2].flatten(1).norm(dim=1).min() > 0
        obs = nxt
    assert not learner.w[:2].count_nonzero()
    assert learner.w[2:].flatten(1).norm(dim=1).min() > 0
    assert not torch.equal(before, torch.nn.utils.parameters_to_vector(optimized).detach())
