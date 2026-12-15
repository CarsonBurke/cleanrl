"""CUDA contracts for direct PPO writes and rollout-level optimizer credit."""
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

from cleanrl.ppo_continuous_action_verified_writer_v1 import Agent
from cleanrl.shared.direct_writer import DirectWriter, propose
from cleanrl.shared.runtime import configure_runtime


def make_writer(*, learn=True, control=True):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    env = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1, 1, (6,)),
        single_observation_space=gym.spaces.Box(-10, 10, (17,)),
    )
    agent = Agent(env).cuda()
    agent.normalize_matrices()
    args = SimpleNamespace(seed=1, learning_rate=0.0024, lifetime_writes=2, learn_rule=learn, use_control=control)
    return agent, DirectWriter(agent, args, "cuda")


def snapshot(module):
    return torch.nn.utils.parameters_to_vector(module.parameters()).detach().clone()


def write(agent, direct, steps=3):
    # Every PPO minibatch supplies fresh gradients, but only observe ends a rollout.
    for _ in range(steps):
        for p in agent.parameters():
            p.grad = torch.randn_like(p)
        direct.step()


def test_direct_writes_cover_both_networks_and_preserve_unit_axes():
    agent, direct = make_writer()
    before = {name: p.detach().clone() for name, p in agent.named_parameters()}
    direct.observe(torch.tensor(1.0, device="cuda"))
    write(agent, direct)
    for name, p in agent.named_parameters():
        assert p.is_leaf and p.grad_fn is None and p.isfinite().all(), name
        assert not torch.equal(p, before[name]), name
    applied = snapshot(agent)
    agent.normalize_matrices()
    torch.testing.assert_close(snapshot(agent), applied, rtol=1e-5, atol=1e-7)


def test_rule_changes_actual_writes_with_identical_gradients_and_noise():
    def run(shift):
        agent, direct = make_writer()
        with torch.no_grad():
            direct.rule.add_(shift)
        before = snapshot(agent)
        direct.observe(torch.tensor(0.25, device="cuda"))
        write(agent, direct)
        return before, snapshot(agent)

    initial, baseline = run(0.0)
    matched, changed = run(0.5)
    assert torch.equal(initial, matched)
    assert not torch.allclose(baseline, changed)


def test_rule_and_control_train_at_rollout_boundary_only():
    agent, direct = make_writer()
    rule = direct.rule.detach().clone()
    critic = snapshot(direct.critic)
    for reward in (0.25, -1.5):
        direct.observe(torch.tensor(reward, device="cuda"))
        write(agent, direct)
        assert torch.equal(direct.rule, rule)
        assert torch.equal(snapshot(direct.critic), critic)
    applied = snapshot(agent)
    direct.observe(torch.tensor(3.0, device="cuda"))
    assert torch.equal(snapshot(agent), applied)
    assert direct.rule.isfinite().all() and not torch.equal(direct.rule, rule)
    updated = snapshot(direct.critic)
    assert updated.isfinite().all() and not torch.equal(updated, critic)

    # The boundary observation also starts the next block. Final flush grades
    # its single completed rollout without applying another PPO update.
    rule = direct.rule.detach().clone()
    write(agent, direct)
    applied = snapshot(agent)
    with torch.no_grad():
        metrics = direct.observe(torch.tensor(-2.0, device="cuda"), final=True)
    assert metrics["direct/writes"] == 1
    assert direct.pending is None and not direct.history
    assert not torch.equal(direct.rule, rule)
    assert torch.equal(snapshot(agent), applied)


def test_frozen_rule_executes_writes_without_learning():
    agent, direct = make_writer(learn=False)
    rule = direct.rule.detach().clone()
    before = snapshot(agent)
    for reward in (0.0, 0.5):
        direct.observe(torch.tensor(reward, device="cuda"))
        write(agent, direct)
    direct.observe(torch.tensor(2.0, device="cuda"), final=True)
    assert torch.equal(direct.rule, rule)
    assert not torch.equal(snapshot(agent), before)


def test_no_lifetime_autograd_through_rewards_or_ppo_writes():
    agent, direct = make_writer()
    rewards = torch.tensor([0.5, -0.75, 1.5], device="cuda", requires_grad=True)
    for i in range(2):
        direct.observe(rewards[i])
        write(agent, direct)
        assert all(t.grad_fn is None for t in direct.capture_tensors())
        assert all(t.grad_fn is None for row in direct.history for t in row)
    direct.observe(rewards[2], final=True)
    assert rewards.grad is None
    assert direct.rule.grad_fn is None
    assert all(p.is_leaf and p.grad_fn is None for p in agent.parameters())


@pytest.mark.parametrize("control", [False, True])
def test_first_write_replay_and_terminal_gradient_before_critic_fit(control):
    agent, direct = make_writer(control=control)
    rule = direct.rule.detach().clone().requires_grad_()
    terminal = torch.tensor(2.75, device="cuda")
    expected = torch.zeros_like(rule)
    for i, reward in enumerate((0.25, -0.5)):
        direct.lr.fill_(direct.initial_lr / (i + 1))
        before = torch.tensor(reward, device="cuda")
        direct.observe(before)
        _, noise, lr = direct.pending
        write(agent, direct, steps=1)
        actual = snapshot(agent)
        features = direct.features.clone()
        # Compute one independent contribution using the pre-fit critic and
        # the actual first write, before further epochs change the learner.
        proposal = direct.normalize(propose(features, rule + direct.sigma * noise, lr))
        torch.testing.assert_close(proposal, actual)
        score = noise / direct.sigma
        advantage = terminal - before
        if control:
            prediction = direct.critic(features, proposal, lr)
            path, = torch.autograd.grad(prediction, rule)
            expected += path + (advantage - prediction.detach()) * score
        else:
            expected += advantage * score
        write(agent, direct, steps=2)
        assert torch.equal(direct.proposed, actual)
        assert torch.equal(direct.features, features)

    with torch.no_grad():
        metrics = direct.observe(terminal, final=True)
    assert metrics["direct/writes"] == 2
    assert metrics["direct/replay_error"] < 1e-6
    torch.testing.assert_close(metrics["direct/gradient"], expected.norm())
    # Adam stores the negated gradient for ascent. Its first moment exposes
    # the full vector, including magnitude lost in the first normalized step.
    beta1 = direct.outer.param_groups[0]["betas"][0]
    moment = direct.outer.state[direct.rule]["exp_avg"]
    torch.testing.assert_close(moment, -(1 - beta1) * expected, rtol=2e-5, atol=2e-5)
