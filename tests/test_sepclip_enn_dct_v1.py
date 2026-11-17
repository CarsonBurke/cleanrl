"""ENN equation, geometry, rollout and compiled learner contracts; run through mlq."""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn

from cleanrl import ppo_continuous_action_sepclip_enn_dct_v1 as enn
from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def configure():
    enn.configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent():
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
        single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32),
    )
    with torch.device(DEVICE):
        agent = enn.Agent(envs)
    agent.normalize_matrices()
    return agent


def test_equation_phase_per_neuron_and_period():
    activation = enn.DCTActivation(3).to(DEVICE)
    with torch.no_grad():
        activation.coefficients.normal_()
    z = torch.randn(13, 3, device=DEVICE)
    q = torch.arange(1, 7, device=DEVICE)
    scaled_z = (512 / 2) * (z + 1)
    literal_basis = torch.cos(torch.pi * (2 * q - 1) * (2 * scaled_z[..., None] - 1) / (2 * 512))
    expected = (literal_basis * activation.coefficients).sum(-1)
    torch.testing.assert_close(activation(z), expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(activation(z + 4), activation(z), atol=5e-5, rtol=5e-5)
    before = activation(z).clone()
    with torch.no_grad():
        activation.coefficients[1, 3] += 0.25
    after = activation(z)
    torch.testing.assert_close(before[:, [0, 2]], after[:, [0, 2]], atol=0, rtol=0)
    torch.testing.assert_close(after[:, 1] - before[:, 1], 0.25 * literal_basis[:, 1, 3], atol=3e-6, rtol=3e-5)


def test_input_and_coefficient_gradients():
    activation = enn.DCTActivation(4).to(DEVICE).double()
    z = torch.randn(7, 4, dtype=torch.float64, device=DEVICE, requires_grad=True)
    coefficients = torch.randn(4, 6, dtype=torch.float64, device=DEVICE, requires_grad=True)

    def function(inputs, weights):
        return (activation.basis(inputs) * weights).sum(-1)

    assert torch.autograd.gradcheck(function, (z, coefficients), eps=1e-6, atol=1e-5)
    value = function(z, coefficients)
    dz, dc = torch.autograd.grad(value.sum(), (z, coefficients))
    phase = (z[..., None] + 1 - 1 / 512) * activation.frequencies
    torch.testing.assert_close(dz, -(phase.sin() * coefficients * activation.frequencies).sum(-1))
    torch.testing.assert_close(dc, activation.basis(z).sum(0))
    activation(z).square().sum().backward()
    assert (activation.coefficients.grad.abs().sum(0) > 0).all()
    assert (z.grad.abs().sum(0) > 0).all()


def test_parameter_matching_retraction_and_control_settings():
    agent = make_agent()
    with torch.no_grad():
        for trunk in (agent.actor, agent.critic):
            for stage in (trunk.first, trunk.second):
                stage[0].activation.coefficients.normal_()
                stage[0].projection.bias.normal_()
    preserved = {name: p.clone() for name, p in agent.named_parameters() if "coefficients" in name or "bias" in name}
    agent.normalize_matrices()
    for name, p in agent.named_parameters():
        if name in preserved:
            torch.testing.assert_close(p, preserved[name], atol=0, rtol=0)
    for trunk in (agent.actor, agent.critic):
        for stage in (trunk.first, trunk.second):
            torch.testing.assert_close(stage[0].projection.weight.norm(dim=1), torch.ones(stage[0].hidden_dim, device=DEVICE))
            torch.testing.assert_close(stage[0].down.weight.norm(dim=0), torch.ones(stage[0].hidden_dim, device=DEVICE))
        assert (trunk.first[0].hidden_dim, trunk.second[0].hidden_dim) == (48, 61)
        assert sum(p.numel() for stage in (trunk.first, trunk.second) for p in stage.parameters()) == 12459
    args = enn.validate_args(enn.Args())
    reference = control.Args(norm_adv=False, clip_vloss=False, clip_coef_upper=0.2)
    for name in ("learning_rate", "num_envs", "num_steps", "gamma", "gae_lambda", "update_epochs",
                 "num_minibatches", "norm_adv", "clip_vloss", "clip_coef", "clip_coef_upper",
                 "vf_coef", "ent_coef", "max_grad_norm", "anneal_lr"):
        assert getattr(args, name) == getattr(reference, name)


def test_host_mirror_refresh_buffer_reuse_and_beta_likelihood():
    agent = make_agent()
    mirror = enn.ResidualHostMirror(agent.actor, 16)
    observations = np.random.default_rng(1).normal(size=(16, 17)).astype(np.float32)
    device_obs = torch.as_tensor(observations, device=DEVICE)

    def compare():
        output = mirror(observations)
        with torch.no_grad():
            expected = agent.actor(device_obs).cpu().numpy()
        np.testing.assert_allclose(output, expected, atol=8e-6, rtol=8e-5)
        return output

    output = compare()
    pointer = output.ctypes.data
    before = output.copy()
    with torch.no_grad():
        for stage in (agent.actor.first, agent.actor.second):
            stage[0].activation.coefficients.add_(0.03 * torch.randn_like(stage[0].activation.coefficients))
            stage[0].projection.bias.add_(0.1)
        agent.actor.readout_gain.mul_(1.2)
    np.testing.assert_array_equal(mirror(observations), before)
    mirror.refresh()
    after = compare()
    assert after.ctypes.data == pointer
    assert not np.allclose(after, before)
    sampler = enn.make_beta_sampler(16, 6, -np.ones(6, np.float32), np.ones(6, np.float32))
    native, physical = sampler(after, np.random.default_rng(3))
    assert np.isfinite(physical).all() and (np.abs(physical) <= 1).all()
    with torch.no_grad():
        device_logits = agent.actor(device_obs)
        host_alpha, host_beta = (torch.nn.functional.softplus(torch.as_tensor(after.copy(), device=DEVICE)) + 1).chunk(2, -1)
        alpha, beta = (torch.nn.functional.softplus(device_logits) + 1).chunk(2, -1)
        actions = torch.as_tensor(native.copy(), device=DEVICE)
        torch.testing.assert_close(agent.action_logprob(host_alpha, host_beta, actions), agent.action_logprob(alpha, beta, actions), atol=8e-5, rtol=8e-5)

    # Exercise all frequencies at learned amplitudes and the full observation range.
    with torch.no_grad():
        for stage in (agent.actor.first, agent.actor.second):
            stage[0].activation.coefficients.normal_()
    mirror.refresh()
    extreme = np.random.default_rng(9).uniform(-10, 10, (16, 17)).astype(np.float32)
    with torch.no_grad():
        expected = agent.actor(torch.as_tensor(extreme, device=DEVICE)).cpu().numpy()
    np.testing.assert_allclose(mirror(extreme), expected, atol=1e-4, rtol=5e-4)


def test_compiled_ppo_gradients_and_first_ratio():
    agent = make_agent()
    args = enn.Args()
    observations = torch.randn(64, 17, device=DEVICE)
    native = torch.rand(64, 6, device=DEVICE) * 0.98 + 0.01
    with torch.no_grad():
        alpha, beta, old_values = agent.get_policy_and_value(observations)
        old_logprobs = agent.action_logprob(alpha, beta, native)
    advantages = torch.randn(64, device=DEVICE)
    returns = old_values.flatten() + advantages

    def loss_fn(obs, actions, old_log, adv, targets, old_v):
        return enn.ppo_loss(agent, obs, actions, old_log, adv, targets, old_v, args)

    inputs = (observations, native, old_logprobs, advantages, returns, old_values.flatten())
    loss, metrics = loss_fn(*inputs)
    loss.backward()
    eager = {name: p.grad.clone() for name, p in agent.named_parameters()}
    agent.zero_grad(set_to_none=True)
    compiled = torch.compile(loss_fn, mode="reduce-overhead", fullgraph=True)
    compiled_loss, compiled_metrics = compiled(*inputs)
    torch.testing.assert_close(compiled_loss, loss)
    torch.testing.assert_close(compiled_metrics, metrics, atol=5e-6, rtol=5e-5)
    assert compiled_metrics[4].abs() < 1e-6
    compiled_loss.backward()
    for name, p in agent.named_parameters():
        assert torch.isfinite(p.grad).all(), name
        torch.testing.assert_close(p.grad, eager[name], atol=3e-5, rtol=3e-3)
        if "coefficients" in name:
            assert (p.grad.abs().sum(0) > 0).all(), name
    for trunk in (agent.actor, agent.critic):
        assert nn.utils.clip_grad_norm_(trunk.parameters(), args.max_grad_norm, foreach=True).isfinite()

