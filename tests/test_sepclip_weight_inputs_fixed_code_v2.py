"""Frozen-context causal control: initialization, gradients and compiled PPO.

Run these CUDA contracts through mlq; no environment training is performed.
"""

import io
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from cleanrl.weight_aware import ppo_continuous_action_sepclip_weight_inputs_fixed_code_v2 as fixed
from cleanrl.weight_aware import ppo_continuous_action_sepclip_weight_inputs_v1 as dynamic


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def configure():
    fixed.configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent(module=fixed, mode="fixed", *, normalize=True, freeze=True):
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
        single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32),
    )
    torch.manual_seed(1)
    agent = module.Agent(envs, weight_input_mode=mode).to(DEVICE)
    if normalize:
        agent.normalize_matrices()
    if module is fixed and freeze:
        agent.freeze_initial_weight_codes()
    return agent


def test_initial_parameters_codes_forward_and_settings_match_v1():
    agent = make_agent()
    reference = make_agent(dynamic, "detached")
    reference_rng = torch.get_rng_state().clone()
    attached = make_agent(dynamic, "attached")
    torch.testing.assert_close(torch.get_rng_state(), reference_rng, atol=0, rtol=0)
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(agent.state_dict()[name], value, atol=0, rtol=0)
    assert set(agent.state_dict()) - set(reference.state_dict()) == {
        "actor.fixed_weight_code", "critic.fixed_weight_code",
    }
    for trunk in (agent.actor, agent.critic):
        flat = torch.cat([parameter.detach().flatten() for parameter in trunk.parameters()])
        expected = F.layer_norm(F.linear(flat, trunk.weight_projection), (64,))
        torch.testing.assert_close(trunk.fixed_weight_code, expected, atol=0, rtol=0)
        assert not trunk.fixed_weight_code.requires_grad
        assert trunk.fixed_weight_code.grad_fn is None
    observations = torch.randn(47, 17, device=DEVICE)
    with torch.no_grad():
        for name in ("actor", "critic"):
            output = getattr(agent, name)(observations)
            torch.testing.assert_close(output, getattr(reference, name)(observations), atol=0, rtol=0)
            torch.testing.assert_close(output, getattr(attached, name)(observations), atol=0, rtol=0)
    args = fixed.validate_args(fixed.Args())
    assert args.weight_input_mode == "fixed"
    reference_args = dynamic.Args()
    for name in ("learning_rate", "num_envs", "num_steps", "update_epochs", "num_minibatches", "gamma",
                 "gae_lambda", "norm_adv", "clip_vloss", "clip_coef", "clip_coef_upper", "ent_coef",
                 "vf_coef", "max_grad_norm", "anneal_lr"):
        assert getattr(args, name) == getattr(reference_args, name), name


def test_initial_parameter_and_observation_gradients_match_detached():
    models = [make_agent(), make_agent(dynamic, "detached"), make_agent(dynamic, "attached")]
    observations = torch.randn(31, 17, device=DEVICE)
    actor_target = torch.randn(31, 12, device=DEVICE)
    critic_target = torch.randn(31, 1, device=DEVICE)
    derivatives = []
    for agent in models:
        x = observations.detach().clone().requires_grad_()
        loss = (agent.actor(x) * actor_target).sum() + (agent.critic(x) * critic_target).sum()
        derivatives.append(torch.autograd.grad(loss, (x, *agent.parameters())))
    for actual, expected in zip(derivatives[0], derivatives[1]):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(derivatives[0][0], derivatives[2][0], atol=0, rtol=0)
    # At identical initial forwards, attached differs only through read inputs.
    assert any(not torch.equal(detached, attached)
               for detached, attached in zip(derivatives[1][1:], derivatives[2][1:]))
    for name, derivative in zip(dict(models[0].named_parameters()), derivatives[0][1:]):
        if "weight_reader" in name:
            assert derivative.norm() > 0, name


def test_code_stays_fixed_reader_learns_and_checkpoint_restores_context():
    agent = make_agent()
    saved_codes = {name: trunk.fixed_weight_code.clone()
                   for name, trunk in (("actor", agent.actor), ("critic", agent.critic))}
    saved_modulation = {name: getattr(agent, name).weight_modulation().detach().clone() for name in saved_codes}
    with torch.no_grad():
        for name, trunk in (("actor", agent.actor), ("critic", agent.critic)):
            for parameter_name, parameter in trunk.named_parameters():
                if "weight_reader" not in parameter_name:
                    parameter.add_(.02 * torch.randn_like(parameter))
            trunk.weight_projection.zero_()
            torch.testing.assert_close(trunk.fixed_weight_code, saved_codes[name], atol=0, rtol=0)
            torch.testing.assert_close(trunk.weight_modulation(), saved_modulation[name], atol=0, rtol=0)
            trunk.weight_reader.weight.add_(.01 * torch.randn_like(trunk.weight_reader.weight))
            expected = F.linear(saved_codes[name], trunk.weight_reader.weight).view(2, 64)
            torch.testing.assert_close(trunk.weight_modulation(), expected, atol=0, rtol=0)
            assert not torch.equal(trunk.weight_modulation(), saved_modulation[name])
    buffer = io.BytesIO()
    torch.save(agent.state_dict(), buffer)
    buffer.seek(0)
    restored = make_agent(freeze=False)
    assert torch.isnan(restored.actor.fixed_weight_code).all()
    restored.load_state_dict(torch.load(buffer, map_location=DEVICE, weights_only=True))
    for name, value in agent.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, atol=0, rtol=0)
    observations = torch.randn(37, 17, device=DEVICE)
    for name in saved_codes:
        torch.testing.assert_close(getattr(restored, name).fixed_weight_code, saved_codes[name], atol=0, rtol=0)
        with torch.no_grad():
            torch.testing.assert_close(getattr(restored, name)(observations), getattr(agent, name)(observations),
                                       atol=0, rtol=0)


def test_compiled_ppo_update_keeps_code_fixed_and_updates_reader():
    agent = make_agent(normalize=False, freeze=False)
    retract = torch.compile(agent.normalize_matrices, fullgraph=True, options={"triton.cudagraphs": False})
    retract()
    agent.freeze_initial_weight_codes()
    codes = {name: trunk.fixed_weight_code.clone()
             for name, trunk in (("actor", agent.actor), ("critic", agent.critic))}
    readers = {name: trunk.weight_reader.weight.detach().clone()
               for name, trunk in (("actor", agent.actor), ("critic", agent.critic))}
    args = fixed.Args()
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
    observations = torch.randn(128, 17, device=DEVICE)
    native = torch.rand(128, 6, device=DEVICE) * .98 + .01
    with torch.no_grad():
        alpha, beta, values = agent.get_policy_and_value(observations)
        old_logprob = agent.action_logprob(alpha, beta, native).clone()
        advantages = torch.randn(128, device=DEVICE)
        returns = values.flatten() + advantages
        values = values.flatten().clone()

    def loss_fn():
        return fixed.ppo_loss(agent, observations, native, old_logprob, advantages, returns, values, args)

    eager_loss, eager_metrics = loss_fn()
    eager_loss.backward()
    eager_gradients = {name: parameter.grad.clone() for name, parameter in agent.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    compiled_loss = torch.compile(loss_fn, fullgraph=True, mode="reduce-overhead")
    torch.compiler.cudagraph_mark_step_begin()
    loss, metrics = compiled_loss()
    torch.testing.assert_close(loss, eager_loss)
    torch.testing.assert_close(metrics, eager_metrics, atol=5e-6, rtol=5e-5)
    assert metrics[4].abs() < 1e-6
    loss.backward()
    for name, parameter in agent.named_parameters():
        assert torch.isfinite(parameter.grad).all(), name
        torch.testing.assert_close(parameter.grad, eager_gradients[name], atol=3e-5, rtol=3e-3)
    for trunk in (agent.actor, agent.critic):
        nn.utils.clip_grad_norm_(trunk.parameters(), args.max_grad_norm, foreach=True)
    optimizer.step()
    updated_readers = {name: trunk.weight_reader.weight.detach().clone()
                       for name, trunk in (("actor", agent.actor), ("critic", agent.critic))}
    retract()
    for name, trunk in (("actor", agent.actor), ("critic", agent.critic)):
        torch.testing.assert_close(trunk.fixed_weight_code, codes[name], atol=0, rtol=0)
        torch.testing.assert_close(trunk.weight_reader.weight, updated_readers[name], atol=0, rtol=0)
        assert not torch.equal(trunk.weight_reader.weight, readers[name])
        for stage in (trunk.first, trunk.second):
            branch = stage[0]
            for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                norms = weight.norm(dim=dim)
                torch.testing.assert_close(norms, torch.ones_like(norms), atol=2e-6, rtol=2e-6)
        norms = trunk.head[0].weight.norm(dim=1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=2e-6, rtol=2e-6)
        reader_state = optimizer.state[trunk.weight_reader.weight]
        assert torch.isfinite(reader_state["exp_avg"]).all()
        assert torch.isfinite(reader_state["exp_avg_sq"]).all()
