"""Temporal and causal contracts of the optimizer acting across rollouts."""

from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

from cleanrl.ppo_continuous_action_lifetime_writer_v2 import (
    Agent,
    LifetimeWriter,
    advance_trace,
    lifetime_error,
)
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_writer(decay=1.0):
    env = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1, 1, (2,)),
        single_observation_space=gym.spaces.Box(-10, 10, (5,)),
    )
    args = SimpleNamespace(lifetime_discount=0.997, credit_decay=decay, learn_rule=True, seed=1, compile=True)
    agent = Agent(env).cuda()
    writer = LifetimeWriter(agent, args, "cuda")
    return agent, writer


def test_delayed_terminal_feedback_reaches_first_decision():
    # Isolate the first score. There is no feedback for 300 learning steps.
    for decay in (1.0, 0.0):
        _, writer = make_writer(decay)
        writer.previous_reward = writer.rule.new_zeros(())
        first = torch.randn_like(writer.trace)
        trace = advance_trace(writer.trace, first, writer.gamma, decay)
        empty = torch.zeros_like(trace)
        for _ in range(300):
            trace = advance_trace(trace, empty, writer.gamma, decay)
        writer.trace = trace
        writer.finish(writer.rule.new_tensor(1.0))
        expected = 0.002 * first * (writer.gamma * decay) ** 300
        torch.testing.assert_close(writer.rule[:, :4], expected, atol=1e-7, rtol=1e-5)


def test_unscaled_credit_matches_explicit_discounted_future_improvements():
    # Arbitrary changing predictions cancel in the raw eligibility-weighted
    # errors at lambda=1. The learned plasticity multiplier is separate.
    gamma = 0.997
    rewards = torch.randn(64, device="cuda", dtype=torch.float64)
    values = torch.randn_like(rewards)
    values[-1] = 0
    scores = torch.randn(63, 7, device="cuda", dtype=torch.float64)
    errors = lifetime_error(rewards[1:], rewards[:-1], values[1:], values[:-1], gamma)
    total = trace = torch.zeros_like(scores[0])
    for score, error in zip(scores, errors):
        trace = advance_trace(trace, score, gamma, 1.0)
        total = total + error * trace
    indices = torch.arange(63, device="cuda", dtype=torch.float64)
    lag = indices[None, :] - indices[:, None]
    explicit = (gamma ** lag).triu() @ rewards.diff() - values[:-1]
    torch.testing.assert_close(total, scores.T @ explicit)


def test_online_write_order_and_in_place_optimizer_storage():
    agent, writer = make_writer()
    optimizer = torch.optim.Adam(agent.parameters(), lr=0.002, fused=True)
    parameters = [p for group in writer.groups for p in group]
    assert len(parameters) == len(set(parameters)) == len(list(agent.parameters()))
    before = writer.snapshot()
    for p in parameters:
        p.grad = torch.randn_like(p)
    optimizer.step()
    proposal = writer.snapshot()
    moments = [optimizer.state[p]["exp_avg"] for p in parameters]
    saved = [m.clone() for m in moments]
    pointers = [p.data_ptr() for p in parameters + moments]
    metrics = torch.zeros(6, device="cuda")
    zero = metrics[0]
    writer.step(before, optimizer, zero, zero, metrics)
    assert not writer.rule.any()  # no reward yet for the first sampled write
    for new, old in zip(writer.snapshot(), proposal):
        assert not torch.equal(new, old)
    assert all(not torch.equal(m, old) for m, old in zip(moments, saved))
    assert pointers == [p.data_ptr() for p in parameters + moments]
    first_score = writer.trace.clone()
    before = writer.snapshot()
    optimizer.step()
    writer.step(before, optimizer, zero + 1, zero, metrics)
    assert torch.equal(writer.rule[:, :4].sign(), first_score.sign())
    assert writer.rule[:, 4].norm() > 0
    assert writer.credit(zero + 1, zero + 2) == 2 * writer.gamma
