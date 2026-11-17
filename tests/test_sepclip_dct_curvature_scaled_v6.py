"""CUDA contracts for v6's changed spectral parameterization; run via mlq."""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn
from torch.distributions import Beta, kl_divergence

from cleanrl import ppo_continuous_action_sepclip_dct_glu_residual_v5 as v5
from cleanrl import ppo_continuous_action_sepclip_dct_curvature_scaled_v6 as v6
from cleanrl.shared.rollout_transfer import RolloutTransfer


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def configure():
    v6.configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent(module, *, normalize=True, learn_dct=True):
    envs = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
                           single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32))
    torch.manual_seed(1)
    agent = module.Agent(envs, learn_dct=learn_dct).to(DEVICE)
    if normalize:
        agent.initialize_matrices()
    return agent


def activations(agent):
    return [stage[0].activation for stage in (agent.actor.first, agent.actor.second)]


def test_initial_control_and_physical_adam_step_match_declared_scaling():
    reference = make_agent(v5, normalize=False)
    reference_rng = torch.get_rng_state().clone()
    agent = make_agent(v6, normalize=False)
    torch.testing.assert_close(torch.get_rng_state(), reference_rng, atol=0, rtol=0)
    for model in (reference, agent):
        torch.compile(model.initialize_matrices, fullgraph=True, options={"triton.cudagraphs": False})()
    reference_state = reference.state_dict()
    state = agent.state_dict()
    for name, value in reference_state.items():
        if name.endswith("activation.coefficients"):
            torch.testing.assert_close(state[name.replace("coefficients", "spectral_weights")], value, atol=0, rtol=0)
        else:
            torch.testing.assert_close(state[name], value, atol=0, rtol=0)
    additions = set(state) - set(reference_state)
    assert all(name.startswith("actor.") and (name.endswith("spectral_weights") or name.endswith("coefficient_scale")) for name in additions)
    observations = torch.randn(64, 17, device=DEVICE)
    with torch.no_grad():
        torch.testing.assert_close(agent.actor(observations), reference.actor(observations), atol=0, rtol=0)
        torch.testing.assert_close(agent.critic(observations), reference.critic(observations), atol=0, rtol=0)

    activation = v6.DCTCapResidual(2).to(DEVICE)
    harmonics = 2 * torch.arange(6, device=DEVICE) + 1
    scale = harmonics.float().square().reciprocal()
    torch.testing.assert_close(activation.coefficient_scale.reshape(-1), scale, atol=0, rtol=0)
    assert isinstance(activation.spectral_weights, nn.Parameter)
    assert "coefficients" not in dict(activation.named_parameters())
    assert not activation.coefficients.is_leaf
    raw_gradient = torch.tensor([.1, -.1, .1, -.1, .1, -.1], device=DEVICE).repeat(2, 1)
    # Both gradient-dominated and epsilon-dominated Adam regimes matter.
    raw_gradient[1].mul_(1e-5)
    (activation.coefficients * raw_gradient).sum().backward()
    expected_leaf_gradient = raw_gradient * scale
    torch.testing.assert_close(activation.spectral_weights.grad, expected_leaf_gradient, atol=0, rtol=0)
    lr, eps = .0024, 1e-5
    optimizer = torch.optim.Adam(activation.parameters(), lr=lr, eps=eps, fused=True)
    optimizer.step()
    # First-step Adam bias corrections cancel. Include epsilon explicitly:
    # physical delta = -lr*s*(s*g)/(abs(s*g)+eps), not exactly -lr*s*sign(g).
    gradient64, scale64 = expected_leaf_gradient.double(), scale.double()
    expected_physical_step = -lr * scale64 * gradient64 / (gradient64.abs() + eps)
    torch.testing.assert_close(activation.coefficients.double(), expected_physical_step, atol=2e-12, rtol=3e-6)
    unscaled = v5.DCTCapResidual(2).to(DEVICE)
    (unscaled.coefficients * raw_gradient).sum().backward()
    torch.optim.Adam(unscaled.parameters(), lr=lr, eps=eps, fused=True).step()
    physical_gradient64 = raw_gradient.double()
    expected_ratio = scale64 * (physical_gradient64.abs() + eps) / (physical_gradient64.abs() + eps / scale64)
    torch.testing.assert_close(activation.coefficients.double() / unscaled.coefficients.double(), expected_ratio, atol=2e-9, rtol=4e-6)
    assert torch.count_nonzero(activation.coefficients) == activation.coefficients.numel()


def test_effective_coefficients_refresh_host_and_survive_staging_reuse():
    reference, agent = make_agent(v5), make_agent(v6)
    mirror = v6.ResidualHostMirror(agent.actor, 16)
    rng = np.random.default_rng(3)
    observations = rng.normal(size=(16, 17)).astype(np.float32)
    before = mirror(observations).copy()
    with torch.no_grad():
        for old, new in zip(activations(reference), activations(agent)):
            physical = torch.randn_like(new.spectral_weights) * .2
            new.spectral_weights.copy_(physical / new.coefficient_scale)
            old.coefficients.copy_(new.coefficients)
            # The property must derive the current leaf, not cache its zero init.
            torch.testing.assert_close(new.coefficients, new.spectral_weights * new.coefficient_scale, atol=0, rtol=0)
    np.testing.assert_array_equal(mirror(observations), before)
    mirror.refresh()
    reference_mirror = v5.ResidualHostMirror(reference.actor, 16)
    after = mirror(observations)
    assert not np.allclose(after, before)
    np.testing.assert_array_equal(after, reference_mirror(observations))
    native_sampler = v6.make_beta_sampler(16, 6, -np.ones(6, np.float32), np.ones(6, np.float32))
    transfer = RolloutTransfer(2, 16, (17,), DEVICE, fields={"observations": (17,), "native_actions": (6,)})
    saved_obs, saved_native = [], []
    try:
        for step, magnitude in enumerate((1., 10.)):
            obs = (rng.normal(size=(16, 17)) * magnitude).astype(np.float32)
            logits = mirror(obs)
            with torch.no_grad():
                a, b = (torch.nn.functional.softplus(agent.actor(torch.as_tensor(obs, device=DEVICE))) + 1).chunk(2, -1)
                ha, hb = (torch.nn.functional.softplus(torch.as_tensor(logits.copy(), device=DEVICE)) + 1).chunk(2, -1)
                exact_kl = kl_divergence(Beta(ha.double(), hb.double()), Beta(a.double(), b.double())).sum(-1)
                assert exact_kl.abs().max() < 1e-8
            native, physical = native_sampler(logits, rng)
            np.testing.assert_array_equal(physical, -1 + 2 * native)
            saved_obs.append(obs.copy())
            saved_native.append(native.copy())
            transfer.push(step, np.zeros(16, np.float32), np.zeros(16, bool), np.zeros(16, bool), observations=obs, native_actions=native)
            obs.fill(99)
            native_sampler(mirror(observations), rng)
        batch = transfer.upload()
        torch.testing.assert_close(batch.fields["observations"], torch.as_tensor(np.stack(saved_obs), device=DEVICE), atol=0, rtol=0)
        torch.testing.assert_close(batch.fields["native_actions"], torch.as_tensor(np.stack(saved_native), device=DEVICE), atol=0, rtol=0)
    finally:
        transfer.close()


def test_compiled_ppo_uses_leaf_gradients_preserves_retraction_and_freezing():
    for learn_dct in (True, False):
        agent = make_agent(v6, learn_dct=learn_dct)
        args = v6.Args(learn_dct=learn_dct)
        optimizer = v6.make_optimizer(agent, args)
        leaves = [activation.spectral_weights for activation in activations(agent)]
        registered = [p for group in optimizer.param_groups for p in group["params"]]
        assert len(registered) == len(set(map(id, registered)))
        assert all(any(p is leaf for p in registered) for leaf in leaves)
        assert all(leaf.requires_grad == learn_dct for leaf in leaves)
        observations = torch.randn(128, 17, device=DEVICE)
        native = torch.rand(128, 6, device=DEVICE) * .98 + .01
        with torch.no_grad():
            a, b, values = agent.get_policy_and_value(observations)
            logprob = agent.action_logprob(a, b, native)
            advantages = torch.randn(128, device=DEVICE)
            returns = values.flatten() + advantages
            values = values.flatten().clone()

        def loss_fn():
            return v6.ppo_loss(agent, observations, native, logprob, advantages, returns, values, args)

        eager_loss, eager_metrics = loss_fn()
        eager_loss.backward()
        eager_gradients = {name: p.grad.clone() for name, p in agent.named_parameters() if p.requires_grad}
        optimizer.zero_grad(set_to_none=True)
        compiled_loss = torch.compile(loss_fn, fullgraph=True, mode="reduce-overhead")
        torch.compiler.cudagraph_mark_step_begin()
        loss, metrics = compiled_loss()
        torch.testing.assert_close(loss, eager_loss)
        torch.testing.assert_close(metrics, eager_metrics, atol=5e-6, rtol=5e-5)
        assert metrics[4].abs() < 1e-6
        loss.backward()
        for name, p in agent.named_parameters():
            if p.requires_grad:
                assert torch.isfinite(p.grad).all(), name
                torch.testing.assert_close(p.grad, eager_gradients[name], atol=3e-5, rtol=3e-3)
            else:
                assert p.grad is None
        for leaf in leaves:
            if learn_dct:
                assert (leaf.grad.abs().sum(0) > 0).all()
        for trunk in (agent.actor, agent.critic):
            nn.utils.clip_grad_norm_(trunk.parameters(), args.max_grad_norm, foreach=True)
        optimizer.step()
        saved = [(activation.spectral_weights.detach().clone(), activation.coefficients.detach().clone()) for activation in activations(agent)]
        torch.compile(agent.normalize_matrices, fullgraph=True, options={"triton.cudagraphs": False})()
        for activation, (leaf, physical) in zip(activations(agent), saved):
            torch.testing.assert_close(activation.spectral_weights, leaf, atol=0, rtol=0)
            torch.testing.assert_close(activation.coefficients, physical, atol=0, rtol=0)
            assert bool(torch.count_nonzero(leaf)) == learn_dct
            assert (activation.spectral_weights in optimizer.state) == learn_dct
        for trunk in (agent.actor, agent.critic):
            for stage in (trunk.first, trunk.second):
                branch = stage[0]
                for weight, axis in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                    torch.testing.assert_close(weight.norm(dim=axis), torch.ones(weight.shape[1 - axis], device=DEVICE), atol=2e-6, rtol=2e-6)
