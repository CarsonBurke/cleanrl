"""Upstream initializer fidelity and isolation from v2's weights/learning rule."""

from dataclasses import asdict
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from cleanrl import ppo_continuous_action_sepclip_enn_free_bandwidth_v2 as v2
from cleanrl import ppo_continuous_action_sepclip_enn_author_init_v3 as v3

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def configure():
    v3.configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent(module):
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
        single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32),
    )
    torch.manual_seed(1)
    agent = module.Agent(envs).to(DEVICE)
    agent.initialize_matrices()
    return agent


def test_author_coefficients_phase_and_near_linear_response():
    activation = v3.DCTActivation(3).to(DEVICE)
    # marcmartinezgost/enn@2adbc06, helloenn.ipynb ENN.__init__.
    expected = (2 / 512) * torch.tensor(
        [-207.6068, -23.1526, -8.3292, -4.2629, -2.5883, -1.5147], device=DEVICE)
    torch.testing.assert_close(activation.coefficients, expected.repeat(3, 1), atol=0, rtol=0)
    inputs = torch.linspace(-0.8, 0.8, 257, device=DEVICE)[:, None].repeat(1, 3)
    q = torch.arange(2, 13, 2, device=DEVICE)
    scaled = ((inputs[..., None] + 1) / 2) * 512
    literal = (expected * torch.cos((torch.pi / (2 * 512)) * (q - 1) * (2 * scaled - 1))).sum(-1)
    torch.testing.assert_close(activation(inputs), literal, atol=2e-6, rtol=2e-5)
    reference = v2.DCTActivation(3).to(DEVICE)
    error = (activation(inputs) - inputs).square().mean().sqrt()
    reference_error = (reference(inputs) - inputs).square().mean().sqrt()
    assert error < 0.01
    assert error < reference_error / 5
    activation(inputs).square().mean().backward()
    assert (activation.coefficients.grad.abs().sum(0) > 0).all()


def test_only_initial_activation_coefficients_differ_from_v2():
    reference, agent = make_agent(v2), make_agent(v3)
    for name, value in agent.state_dict().items():
        if name.endswith("activation.coefficients"):
            assert not torch.equal(value, reference.state_dict()[name])
        else:
            torch.testing.assert_close(value, reference.state_dict()[name], atol=0, rtol=0)
    reference_args, args = asdict(v2.Args()), asdict(v3.Args())
    reference_args.pop("exp_name")
    args.pop("exp_name")
    assert args == reference_args


def test_compiled_ppo_gradients_free_bandwidth_and_host_parity():
    agent = make_agent(v3)
    args = v3.Args()
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
    observations = torch.randn(64, 17, device=DEVICE)
    native = torch.rand(64, 6, device=DEVICE) * 0.98 + 0.01
    with torch.no_grad():
        alpha, beta, values = agent.get_policy_and_value(observations)
        old_logprobs = agent.action_logprob(alpha, beta, native)
        advantages = torch.randn(64, device=DEVICE)
        returns = values.flatten() + advantages

    def loss_fn():
        return v3.ppo_loss(agent, observations, native, old_logprobs, advantages, returns, values.flatten(), args)

    eager_loss, eager_metrics = loss_fn()
    eager_loss.backward()
    eager_gradients = {name: p.grad.clone() for name, p in agent.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    compiled = torch.compile(loss_fn, fullgraph=True, mode="reduce-overhead")
    loss, metrics = compiled()
    torch.testing.assert_close(loss, eager_loss)
    torch.testing.assert_close(metrics, eager_metrics, atol=5e-6, rtol=5e-5)
    assert metrics[4].abs() < 1e-6
    loss.backward()
    for name, p in agent.named_parameters():
        assert torch.isfinite(p.grad).all(), name
        torch.testing.assert_close(p.grad, eager_gradients[name], atol=3e-5, rtol=3e-3)
        if "coefficients" in name:
            assert (p.grad.abs().sum(0) > 0).all()
    for trunk in (agent.actor, agent.critic):
        nn.utils.clip_grad_norm_(trunk.parameters(), args.max_grad_norm, foreach=True)
    optimizer.step()
    before = {name: p.clone() for name, p in agent.named_parameters() if "projection.weight" in name}
    agent.normalize_matrices()
    for name, value in before.items():
        torch.testing.assert_close(dict(agent.named_parameters())[name], value, atol=0, rtol=0)
    mirror = v3.ResidualHostMirror(agent.actor, 16)
    with torch.no_grad():
        expected = agent.actor(observations[:16]).cpu().numpy()
    np.testing.assert_allclose(mirror(observations[:16].cpu().numpy().copy()), expected, atol=1e-5, rtol=1e-4)
