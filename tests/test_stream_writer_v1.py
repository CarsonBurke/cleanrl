"""GPU contracts for causal, per-transition optimizer writes and their traces."""
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch
from torch.nn import functional as F

from cleanrl.ppo_continuous_action_mediated_writer_v1 import Agent
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.stream_writer import StreamWriter, project


def make_writer(*, learn=True):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    env = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1, 1, (6,)),
        single_observation_space=gym.spaces.Box(-10, 10, (17,)),
    )
    agent = Agent(env).cuda()
    agent.normalize_matrices()
    args = SimpleNamespace(learn_rule=learn, num_envs=16, gamma=0.99)
    return agent, StreamWriter(agent, args, "cuda")


def transition():
    obs, successor = torch.randn(2, 16, 17, device="cuda")
    native = torch.rand(16, 6, device="cuda") * 0.98 + 0.01
    reward = torch.randn(16, device="cuda")
    lanes = torch.arange(16, device="cuda")
    return obs, native, reward, successor, lanes == 0, lanes == 1


def snapshot(agent):
    return torch.nn.utils.parameters_to_vector(agent.parameters()).detach()


@pytest.mark.parametrize("axis", [0, 1])
def test_projection_propagates_each_trace_through_normalization(axis):
    torch.manual_seed(1)
    matrix = torch.randn(7, 13, device="cuda", dtype=torch.float64)
    trace = torch.randn(7, 13, 8, device="cuda", dtype=matrix.dtype)
    trace[..., 0] = matrix  # A pure change in length must disappear.

    def normalize(x):
        return F.normalize(x, dim=axis)

    expected = torch.stack([
        torch.autograd.functional.jvp(normalize, matrix, tangent)[1] for tangent in trace.unbind(-1)
    ], dim=-1)
    normalized, projected = project(matrix.clone(), trace.clone(), axis)
    torch.testing.assert_close(normalized, normalize(matrix))
    torch.testing.assert_close(projected, expected)
    torch.testing.assert_close(projected[..., 0], torch.zeros_like(matrix), rtol=0, atol=1e-12)


def test_all_parameters_written_and_matrix_axes_preserved():
    agent, writer = make_writer()
    before = {name: p.detach().clone() for name, p in agent.named_parameters()}
    writer.step(*transition())
    for name, p in agent.named_parameters():
        assert torch.isfinite(p).all(), name
        assert not torch.equal(p, before[name]), name
    applied = snapshot(agent)
    agent.normalize_matrices()
    torch.testing.assert_close(snapshot(agent), applied, rtol=1e-5, atol=1e-7)


def test_frozen_and_learning_rules_match_until_credit_is_available():
    agent, writer = make_writer()
    control, frozen = make_writer(learn=False)
    initial = frozen.rule.detach().clone()
    assert torch.equal(writer.rule, initial)
    for step in range(1, 6):
        batch = transition()
        previous = writer.rule.detach().clone()
        writer.step(*batch)
        frozen.step(*batch)
        assert torch.equal(frozen.rule, initial)
        assert torch.isfinite(writer.rule).all()
        assert writer.metrics[-1] == frozen.metrics[-1] == step
        if step == 1:
            assert torch.equal(writer.rule, initial)
            assert torch.equal(snapshot(agent), snapshot(control))
        else:
            assert not torch.equal(writer.rule, previous)
    assert not torch.equal(snapshot(agent), snapshot(control))


def test_stream_state_does_not_retain_lifetime_autograd():
    agent, writer = make_writer()

    def check(value):
        if isinstance(value, torch.Tensor):
            assert value.grad_fn is None
        elif isinstance(value, dict):
            for item in value.values():
                check(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                check(item)

    for _ in range(4):
        writer.step(*transition())
        check(vars(writer))
        for p in agent.parameters():
            assert p.is_leaf
            check(p.grad)
