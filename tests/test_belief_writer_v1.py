"""Compare the parallel writer to a literal differentiable weight trajectory."""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch

from cleanrl.ppo_continuous_action_belief_writer_v1 import Agent, FastAffine, WeightHistory
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def runtime():
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def test_episode_gradient_and_host_snapshot():
    writer = FastAffine(5, 2).cuda()
    history = WeightHistory(3, 5, 2)
    host = writer.host_snapshot()
    rng = np.random.default_rng(1)
    states = rng.normal(size=(101, 3, 5)).astype(np.float32)
    gain = bias = torch.zeros(3, 5, device="cuda")
    packed, expected = [], []
    for t, (obs, successor) in enumerate(zip(states, states[1:])):
        packed.append(history.pack(obs))
        state = torch.as_tensor(obs, device="cuda")
        expected.append(torch.cat((state, gain * state + bias), dim=1))
        action = rng.uniform(-1, 1, size=(3, 2)).astype(np.float32)
        reward = rng.normal(size=3).astype(np.float32)
        history.write(obs, action, reward, successor)
        outcome = torch.tanh(torch.as_tensor(reward[:, None], device="cuda") / 5)
        a = torch.as_tensor(action, device="cuda")
        change = torch.as_tensor(successor, device="cuda") - state
        phi = torch.cat((change.tanh(), a, outcome * a, outcome), dim=1)
        gain = gain + (writer.gain(phi) - gain) / 4
        bias = bias + (writer.bias(phi) - bias) / 64
        terms = np.array([t == 20, False, False])
        truncs = np.array([False, t == 36, False])
        history.reset(terms, truncs)
        keep = torch.as_tensor(~(terms | truncs), device="cuda")[:, None]
        gain, bias = gain * keep, bias * keep

    rows = np.concatenate(packed)
    actual = writer(torch.as_tensor(rows, device="cuda"))
    reference = torch.cat(expected)
    torch.testing.assert_close(actual, reference)
    torch.testing.assert_close(actual, torch.as_tensor(host(rows), device="cuda"))
    upstream = torch.randn_like(reference)
    params = tuple(writer.parameters())
    for got, want in zip(torch.autograd.grad(actual, params, upstream), torch.autograd.grad(reference, params, upstream)):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_both_heads_train_the_same_writer():
    env = SimpleNamespace(
        single_action_space=gym.spaces.Box(-1, 1, (2,)),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (5,)),
    )
    agent = Agent(env).cuda()
    packed = torch.randn(32, *WeightHistory(32, 5, 2).shape, device="cuda")
    alpha, beta, value = agent.get_policy_and_value(packed)
    torch.testing.assert_close(value, agent.get_value(packed))
    for loss in ((alpha / (alpha + beta)).mean(), value.square().mean()):
        grads = torch.autograd.grad(loss, tuple(agent.writer.parameters()), retain_graph=True)
        for grad in grads:
            assert torch.isfinite(grad).all() and grad.norm() > 0
