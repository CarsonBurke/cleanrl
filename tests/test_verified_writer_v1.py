"""Contracts for terminal verification of stochastic optimizer writes."""
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

from cleanrl.ppo_continuous_action_verified_writer_v1 import (
    Agent, Args, LifetimeWriter, Verification, sample_write, write_group,
)
from cleanrl.shared.runtime import configure_runtime


def test_gaussian_score_matches_log_density_of_observed_squashed_action():
    torch.manual_seed(1)
    rule = torch.randn(13, 3, dtype=torch.double, device="cuda", requires_grad=True)
    features = torch.randn(4, 13, dtype=torch.double, device="cuda") / 4
    noise = torch.randn(4, 3, dtype=torch.double, device="cuda")
    action, score, mean = sample_write(rule, features, noise, .25)
    observed = action.detach()
    logp = torch.distributions.Normal(mean, .25).log_prob(observed.atanh()) - (1 - observed.square()).log()
    torch.testing.assert_close(score, torch.autograd.grad(logp.sum(), rule)[0])


@pytest.mark.parametrize("learn", [True, False])
@pytest.mark.parametrize("length", [1, 6, 8])
def test_terminal_score_with_causal_baselines(learn, length):
    torch.manual_seed(1)
    args = Args(learn_rule=learn, lifetime_writes=8)
    rule = torch.zeros(13, 3, device="cuda")
    verify = Verification(rule, args)
    rewards = torch.randn(length + 1, device="cuda")
    scores = torch.randn(length, 13, 3, device="cuda")
    assert verify.observe(rewards[0]) == {}
    for i in range(length):
        verify.record(rewards[i], scores[i])
        assert not rule.count_nonzero()
        torch.testing.assert_close(verify.trace, scores[:i+1].sum(0))
        metrics = verify.observe(rewards[i+1], final=length < 8 and i+1 == length)
        if i+1 != length:
            assert "verification/terminal_reward" not in metrics
            assert not rule.count_nonzero()
    expected = ((rewards[-1] - rewards[:-1])[:, None, None] * scores).sum(0)
    assert metrics["verification/writes"] == length
    torch.testing.assert_close(metrics["verification/gradient_norm"], expected.norm())
    torch.testing.assert_close(metrics["verification/movement"], rule.norm())
    if learn:
        torch.testing.assert_close(rule, args.writer_lr * expected / (expected.abs() + 1e-8))
    else:
        assert not rule.count_nonzero()
    assert not verify.trace.count_nonzero() and not verify.gradient.count_nonzero()
    assert verify.observe(rewards[-1], final=True) == {}


def test_actual_write_and_retained_moments_precede_verification():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    env = SimpleNamespace(single_action_space=gym.spaces.Box(-1, 1, (6,)),
                          single_observation_space=gym.spaces.Box(-10, 10, (17,)))
    agent = Agent(env).cuda()
    agent.normalize_matrices()
    args = Args(lifetime_writes=1)
    writer = LifetimeWriter(agent, args, "cuda")
    optimizer = torch.optim.Adam(agent.parameters(), lr=.002, fused=True)
    before = writer.snapshot()
    for p in agent.parameters():
        p.grad = torch.randn_like(p)
    optimizer.step()
    agent.normalize_matrices()
    proposals = writer.snapshot()
    moments = [[writer.flatten(optimizer.state[p][key] for p in group) for key in ("exp_avg", "exp_avg_sq")]
               for group in writer.groups]
    state = writer.rng.get_state()
    latent = torch.randn(4, 3, device="cuda", generator=writer.rng) * args.writer_sigma
    writer.rng.set_state(state)
    zero = torch.zeros(6, device="cuda")
    writer.step(before, optimizer, zero[0], zero[0], zero)
    for i, group in enumerate(writer.groups):
        expected, memory = write_group(before[i], proposals[i], *moments[i], latent[i].tanh())
        for p, target in zip(group, writer.normalized(group, expected)):
            torch.testing.assert_close(p, target)
        torch.testing.assert_close(writer.flatten(optimizer.state[p]["exp_avg"] for p in group), memory)
    assert not writer.rule.count_nonzero()
    applied = writer.snapshot()
    writer.verification.observe(zero[0] + 1, final=True)
    assert writer.rule.count_nonzero()
    torch.testing.assert_close(writer.snapshot(), applied)
