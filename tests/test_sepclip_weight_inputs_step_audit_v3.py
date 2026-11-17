"""Actual-step counterfactuals must explain PPO updates without changing them.

CUDA contracts only; submit through mlq. No environment training is performed.
"""

import random
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Beta, kl_divergence

from cleanrl.weight_aware import ppo_continuous_action_sepclip_weight_inputs_step_audit_v3 as audit
from cleanrl.weight_aware import ppo_continuous_action_sepclip_weight_inputs_v1 as original


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def configure():
    audit.configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent(module=audit, mode="attached"):
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
        single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32),
    )
    torch.manual_seed(1)
    agent = module.Agent(envs, weight_input_mode=mode).to(DEVICE)
    agent.normalize_matrices()
    return agent


def make_batch(agent):
    observations = torch.randn(64, 17, device=DEVICE)
    native = torch.rand(64, 6, device=DEVICE) * .98 + .01
    with torch.no_grad():
        alpha, beta, values = agent.get_policy_and_value(observations)
        old_logprob = agent.action_logprob(alpha, beta, native).clone()
        advantages = torch.randn(64, device=DEVICE)
        returns = values.flatten() + advantages
        values = values.flatten().clone()
    return observations, native, old_logprob, advantages, returns, values


def codes(agent):
    with torch.no_grad():
        return agent.actor.weight_code().clone(), agent.critic.weight_code().clone()


def update(agent, optimizer, batch, args, module=audit, *, capture_adam_codes=False):
    optimizer.zero_grad(set_to_none=True)
    loss, _ = module.ppo_loss(agent, *batch, args)
    loss.backward()
    for trunk in (agent.actor, agent.critic):
        nn.utils.clip_grad_norm_(trunk.parameters(), args.max_grad_norm, foreach=True)
    optimizer.step()
    adam_codes = codes(agent) if capture_adam_codes else None
    agent.normalize_matrices()
    return adam_codes


def test_current_code_counterfactual_matches_original_forward_and_training_gradients():
    for mode in ("attached", "detached"):
        agent, reference = make_agent(mode=mode), make_agent(original, mode)
        for name, value in reference.state_dict().items():
            torch.testing.assert_close(agent.state_dict()[name], value, atol=0, rtol=0)
        args = audit.Args(weight_input_mode=mode)
        reference_args = original.Args(weight_input_mode=mode)
        batch = make_batch(agent)
        actor_code, critic_code = codes(agent)
        with torch.no_grad():
            actual_loss, actual_metrics = audit.ppo_loss(agent, *batch, args)
            reference_loss, reference_metrics = original.ppo_loss(reference, *batch, reference_args)
            code_loss, code_metrics = audit.ppo_loss_with_codes(agent, *batch, args, actor_code, critic_code)
        torch.testing.assert_close(actual_loss, reference_loss, atol=0, rtol=0)
        torch.testing.assert_close(actual_metrics, reference_metrics, atol=0, rtol=0)
        torch.testing.assert_close(code_loss, actual_loss, atol=0, rtol=0)
        torch.testing.assert_close(code_metrics, actual_metrics, atol=0, rtol=0)
        for model, module, config in ((agent, audit, args), (reference, original, reference_args)):
            module.ppo_loss(model, *batch, config)[0].backward()
        for (name, parameter), (_, expected) in zip(agent.named_parameters(), reference.named_parameters()):
            torch.testing.assert_close(parameter.grad, expected.grad, atol=0, rtol=0, msg=name)


def test_old_codes_use_current_reader_connections():
    agent = make_agent()
    batch = make_batch(agent)
    actor_code, critic_code = codes(agent)
    with torch.no_grad():
        old_actor_modulation = agent.actor.weight_modulation().clone()
        old_critic_modulation = agent.critic.weight_modulation().clone()
        for trunk in (agent.actor, agent.critic):
            trunk.weight_reader.weight.add_(.04 * torch.randn_like(trunk.weight_reader.weight))
            trunk.first[0].gate.weight.add_(.01 * torch.randn_like(trunk.first[0].gate.weight))
    agent.normalize_matrices()
    observations = batch[0]
    with torch.no_grad():
        alpha, beta, value = agent.get_policy_and_value_with_codes(observations, actor_code, critic_code)
        actor_modulation = agent.actor.weight_reader(actor_code).view(2, 64)
        critic_modulation = agent.critic.weight_reader(critic_code).view(2, 64)
        expected_alpha, expected_beta = (F.softplus(agent.actor.forward_with_modulation(observations, actor_modulation)) + 1).chunk(2, -1)
        expected_value = agent.critic.forward_with_modulation(observations, critic_modulation)
        torch.testing.assert_close(alpha, expected_alpha, atol=0, rtol=0)
        torch.testing.assert_close(beta, expected_beta, atol=0, rtol=0)
        torch.testing.assert_close(value, expected_value, atol=0, rtol=0)
        stale_logits = agent.actor.forward_with_modulation(observations, old_actor_modulation)
        stale_alpha, stale_beta = (F.softplus(stale_logits) + 1).chunk(2, -1)
        stale_value = agent.critic.forward_with_modulation(observations, old_critic_modulation)
        assert not torch.allclose(alpha, stale_alpha)
        assert not torch.allclose(beta, stale_beta)
        assert not torch.allclose(value, stale_value)


def test_actual_step_decomposition_and_compiled_diagnostics_agree():
    agent = make_agent()
    args = audit.Args()
    batch = make_batch(agent)
    before_codes = codes(agent)
    with torch.no_grad():
        pre_metrics = audit.ppo_loss(agent, *batch, args)[1].clone()
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
    adam_codes = update(agent, optimizer, batch, args, capture_adam_codes=True)

    def diagnostics():
        return audit.audit_optimizer_step(agent, *batch, args, *before_codes, pre_metrics, *adam_codes)

    actual = diagnostics()
    assert actual.shape == (len(audit.AUDIT_METRIC_NAMES),)
    assert not actual.requires_grad
    assert torch.isfinite(actual).all()
    index = audit.AUDIT_INDEX
    with torch.no_grad():
        post_metrics = audit.ppo_loss(agent, *batch, args)[1]
        old_code_metrics = audit.ppo_loss_with_codes(agent, *batch, args, *before_codes)[1]
        adam_code_metrics = audit.ppo_loss_with_codes(agent, *batch, args, *adam_codes)[1]
        alpha, beta, _ = agent.get_policy_and_value(batch[0])
        direct_alpha, direct_beta, _ = agent.get_policy_and_value_with_codes(batch[0], *before_codes)
        expected_kl = kl_divergence(Beta(direct_alpha.double(), direct_beta.double()),
                                    Beta(alpha.double(), beta.double())).sum(-1).mean().float()
    for prefix, metric in (("pg", 0), ("v", 1)):
        torch.testing.assert_close(actual[index[f"pre_{prefix}_loss"]], pre_metrics[metric], atol=0, rtol=0)
        torch.testing.assert_close(actual[index[f"post_{prefix}_loss"]], post_metrics[metric], atol=0, rtol=0)
        torch.testing.assert_close(actual[index[f"old_code_{prefix}_loss"]], old_code_metrics[metric], atol=0, rtol=0)
        direct = actual[index[f"{prefix}_direct_gain"]]
        context = actual[index[f"{prefix}_context_cost"]]
        gain = actual[index[f"{prefix}_actual_gain"]]
        torch.testing.assert_close(direct, pre_metrics[metric] - old_code_metrics[metric], atol=0, rtol=0)
        torch.testing.assert_close(context, post_metrics[metric] - old_code_metrics[metric], atol=0, rtol=0)
        torch.testing.assert_close(gain, pre_metrics[metric] - post_metrics[metric], atol=0, rtol=0)
        torch.testing.assert_close(gain, direct - context, atol=2e-7, rtol=2e-5)
        adam_cost = actual[index[f"{prefix}_context_adam_cost"]]
        retraction_cost = actual[index[f"{prefix}_context_retraction_cost"]]
        torch.testing.assert_close(adam_cost, adam_code_metrics[metric] - old_code_metrics[metric], atol=0, rtol=0)
        torch.testing.assert_close(retraction_cost, post_metrics[metric] - adam_code_metrics[metric], atol=0, rtol=0)
        torch.testing.assert_close(context, adam_cost + retraction_cost, atol=2e-7, rtol=2e-5)
    torch.testing.assert_close(actual[index["context_beta_kl"]], expected_kl, atol=1e-10, rtol=1e-5)
    assert actual[index["context_beta_kl"]] >= -1e-10
    compiled = torch.compile(diagnostics, fullgraph=True, options={"triton.cudagraphs": False})
    compiled_actual = compiled()
    assert not compiled_actual.requires_grad
    assert torch.isfinite(compiled_actual).all()
    torch.testing.assert_close(compiled_actual, actual, atol=1e-5, rtol=1e-3)


def test_diagnostics_preserve_rng_parameters_gradients_and_subsequent_adam_update():
    agent, reference = make_agent(mode="detached"), make_agent(original, "detached")
    args = audit.Args(weight_input_mode="detached")
    reference_args = original.Args(weight_input_mode="detached")
    batch = make_batch(agent)
    before_codes = codes(agent)
    with torch.no_grad():
        pre_metrics = audit.ppo_loss(agent, *batch, args)[1].clone()
    optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
    reference_optimizer = torch.optim.Adam(reference.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
    update(agent, optimizer, batch, args)
    update(reference, reference_optimizer, batch, reference_args, module=original)
    parameters = {name: parameter.detach().clone() for name, parameter in agent.named_parameters()}
    gradients = {name: parameter.grad.clone() for name, parameter in agent.named_parameters()}
    gradient_addresses = {name: parameter.grad.data_ptr() for name, parameter in agent.named_parameters()}
    buffers = {name: value.clone() for name, value in agent.named_buffers()}
    cpu_rng, gpu_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
    numpy_rng, python_rng = np.random.get_state(), random.getstate()
    diagnostic = audit.audit_optimizer_step(agent, *batch, args, *before_codes, pre_metrics)
    assert not diagnostic.requires_grad
    assert torch.isfinite(diagnostic).all()
    torch.testing.assert_close(torch.get_rng_state(), cpu_rng, atol=0, rtol=0)
    torch.testing.assert_close(torch.cuda.get_rng_state(), gpu_rng, atol=0, rtol=0)
    after_numpy_rng = np.random.get_state()
    assert numpy_rng[0] == after_numpy_rng[0]
    np.testing.assert_array_equal(numpy_rng[1], after_numpy_rng[1])
    assert numpy_rng[2:] == after_numpy_rng[2:]
    assert random.getstate() == python_rng
    for name, parameter in agent.named_parameters():
        torch.testing.assert_close(parameter, parameters[name], atol=0, rtol=0)
        torch.testing.assert_close(parameter.grad, gradients[name], atol=0, rtol=0)
        assert parameter.grad.data_ptr() == gradient_addresses[name]
    for name, value in agent.named_buffers():
        torch.testing.assert_close(value, buffers[name], atol=0, rtol=0)
    # The diagnostic call cannot perturb the next training update or Adam state.
    update(agent, optimizer, batch, args)
    update(reference, reference_optimizer, batch, reference_args, module=original)
    for (name, parameter), (_, expected) in zip(agent.named_parameters(), reference.named_parameters()):
        torch.testing.assert_close(parameter, expected, atol=0, rtol=0, msg=name)
        for key, value in optimizer.state[parameter].items():
            torch.testing.assert_close(value, reference_optimizer.state[expected][key], atol=0, rtol=0)
