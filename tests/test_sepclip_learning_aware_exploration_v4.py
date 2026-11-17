"""Credit paths and conditioning contracts for learning-aware exploration.

CUDA diagnostics only: execute through mlq, never as environment smoke runs.
"""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

from cleanrl.shared.ppo_loop import TruncationBootstrapCache
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.weight_aware import ppo_continuous_action_sepclip_learning_aware_exploration_v4 as candidate


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def configure():
    candidate.configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent(args=None):
    args = candidate.Args() if args is None else args
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
        single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32),
    )
    torch.manual_seed(1)
    agent = candidate.Agent(envs, latent_dim=args.latent_dim, latent_scale=args.latent_scale).to(DEVICE)
    agent.normalize_matrices()
    agent.initialize_contexts()
    return agent


def body_parameters(agent):
    return tuple(agent.actor.parameters()) + tuple(agent.critic.parameters())


def outer_parameters(agent):
    return tuple(agent.explorer.parameters()) + tuple(agent.critic_explorer.parameters())


def make_batch(agent):
    observations = torch.randn(64, 17, device=DEVICE)
    latents = torch.randn(64, agent.rollout_latent_dim, device=DEVICE)
    native = torch.rand(64, 6, device=DEVICE) * .98 + .01
    with torch.no_grad():
        alpha, beta, values = agent.get_policy_and_value(observations, latents)
        old_logprob = agent.action_logprob(alpha, beta, native).clone()
        advantages = torch.randn(64, device=DEVICE)
        returns = values.flatten() + advantages
        values = values.flatten().clone()
    return observations, native, old_logprob, advantages, returns, values, latents


def inner_loss(agent, batch, args):
    return candidate.ppo_loss(agent, *batch[:-1], args, batch[-1])


def test_gaussian_meta_score_total_derivative_and_finite_difference():
    agent = make_agent().double()
    explorer = agent.explorer
    with torch.no_grad():
        explorer.head.weight.normal_(std=.025)
        explorer.head.bias.normal_(std=.03)
    context = explorer.context(agent.actor)
    assert not context.requires_grad
    latent = torch.tensor([-.6, .2, .9, -.1], dtype=torch.float64, device=DEVICE)
    fresh_return = torch.tensor(1250., dtype=torch.float64, device=DEVICE)
    baseline = torch.tensor(1000., dtype=torch.float64, device=DEVICE)
    loss, metrics = candidate.meta_loss(explorer, context, latent, fresh_return, baseline, 1000)
    distribution = explorer.distribution(context)
    closed_logprob = (-.5 * ((latent - distribution.loc) / distribution.scale).square()
                      - distribution.scale.log() - .5 * np.log(2 * np.pi)).sum()
    torch.testing.assert_close(explorer.log_prob(context, latent), closed_logprob, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(loss, -.25 * closed_logprob, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(metrics[:2], torch.tensor([250., .25], dtype=torch.float64, device=DEVICE))
    params = tuple(explorer.parameters())
    gradients = torch.autograd.grad(loss, (*params, *agent.actor.parameters()), allow_unused=True)
    assert all(gradient is None for gradient in gradients[len(params):])
    actual = torch.cat([gradient.flatten() for gradient in gradients[:len(params)]])

    dlogp_dloc = ((latent - distribution.loc) / distribution.scale.square()).detach()
    dlogp_dlogscale = (((latent - distribution.loc) / distribution.scale).square() - 1).detach()
    score_surrogate = (distribution.loc * dlogp_dloc + distribution.scale.log() * dlogp_dlogscale).sum()
    analytic = torch.cat([gradient.flatten() for gradient in torch.autograd.grad(-.25 * score_surrogate, params)])
    torch.testing.assert_close(actual, analytic, atol=2e-12, rtol=2e-11)

    # Remove only the observed-self edge, keeping the ordinary head trainable.
    own_values = torch.cat([parameter.detach().flatten() for parameter in params])
    detached_code = F.layer_norm(context + F.linear(own_values, explorer.self_projection), (64,))
    loc, logscale = explorer.head(detached_code).chunk(2, -1)
    direct_loss = -.25 * Normal(loc, logscale.exp()).log_prob(latent).sum()
    direct = torch.cat([gradient.flatten() for gradient in torch.autograd.grad(direct_loss, params)])
    extra = actual - direct
    assert extra.norm() > 1e-7
    direction = extra / extra.norm()
    pieces = direction.split([parameter.numel() for parameter in params])
    original = [parameter.detach().clone() for parameter in params]
    evaluations = []
    with torch.no_grad():
        for sign in (1., -1.):
            for parameter, initial, perturbation in zip(params, original, pieces):
                parameter.copy_(initial + sign * 1e-5 * perturbation.view_as(parameter))
            evaluations.append(candidate.meta_loss(explorer, context, latent, fresh_return, baseline, 1000)[0])
        for parameter, initial in zip(params, original):
            parameter.copy_(initial)
    finite_difference = (evaluations[0] - evaluations[1]) / 2e-5
    torch.testing.assert_close(finite_difference, (actual * direction).sum(), atol=2e-7, rtol=2e-5)

    # Deterministic expectation check: for R(z)=sum(z^2), E[R] is known.
    # Eight Hermite nodes per coordinate integrate the Gaussian score times
    # this reward exactly, including any attached self-reading parameter path.
    quadrature_explorer = candidate.WeightAwareExplorer(7, latent_dim=2).to(DEVICE).double()
    with torch.no_grad():
        quadrature_explorer.head.weight.normal_(std=.035)
        quadrature_explorer.head.bias.normal_(std=.025)
    quadrature_context = torch.linspace(-.4, .7, 64, dtype=torch.float64, device=DEVICE)
    quadrature_distribution = quadrature_explorer.distribution(quadrature_context)
    nodes, weights = np.polynomial.hermite.hermgauss(8)
    node_grid = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), -1).reshape(-1, 2)
    weight_grid = (weights[:, None] * weights[None, :] / np.pi).reshape(-1)
    samples = (quadrature_distribution.loc.detach()
               + np.sqrt(2.) * quadrature_distribution.scale.detach()
               * torch.as_tensor(node_grid, device=DEVICE))
    rewards = samples.square().sum(-1).detach()
    fixed_baseline = rewards.new_tensor(13.)
    weighted_losses = torch.stack([
        candidate.meta_loss(quadrature_explorer, quadrature_context, sample, reward, fixed_baseline, 1000)[0]
        for sample, reward in zip(samples, rewards)
    ])
    estimated_objective = -1000 * (torch.as_tensor(weight_grid, device=DEVICE) * weighted_losses).sum()
    exact_objective = (quadrature_distribution.loc.square() + quadrature_distribution.scale.square()).sum()
    quadrature_params = tuple(quadrature_explorer.parameters())
    estimated_gradients = torch.autograd.grad(estimated_objective, quadrature_params)
    exact_gradients = torch.autograd.grad(exact_objective, quadrature_params)
    for estimated, exact in zip(estimated_gradients, exact_gradients):
        torch.testing.assert_close(estimated, exact, atol=2e-10, rtol=2e-9)


def test_saved_body_context_survives_updates_and_initial_context_is_fixed():
    agent = make_agent()
    for explorer, body in ((agent.explorer, agent.actor), (agent.critic_explorer, agent.critic)):
        with torch.no_grad():
            explorer.head.weight.normal_(std=.03)
        saved = explorer.context(body)
        initial = explorer.context(body, initial=True)
        retained = saved.clone()
        latent = torch.tensor([.3, -.7, .1, .5], device=DEVICE)
        before_score = explorer.log_prob(saved, latent).detach().clone()
        with torch.no_grad():
            for parameter in body.parameters():
                parameter.add_(.03 * torch.randn_like(parameter))
        changed = explorer.context(body)
        assert not changed.requires_grad
        assert changed.grad_fn is None
        assert not torch.allclose(changed, saved)
        torch.testing.assert_close(saved, retained, atol=0, rtol=0)
        torch.testing.assert_close(explorer.context(body, initial=True), initial, atol=0, rtol=0)
        torch.testing.assert_close(explorer.log_prob(saved, latent), before_score, atol=0, rtol=0)
        saved.add_(1.)
        torch.testing.assert_close(explorer.context(body, initial=True), initial, atol=0, rtol=0)
        assert not torch.equal(explorer.context(body), saved)


def test_inner_outer_credit_separation_and_critic_latent_effect():
    agent = make_agent()
    args = candidate.Args()
    inner_optimizer, outer_optimizer = candidate.make_optimizers(agent, args)
    inner_ids = {id(parameter) for group in inner_optimizer.param_groups for parameter in group["params"]}
    outer_ids = {id(parameter) for group in outer_optimizer.param_groups for parameter in group["params"]}
    assert inner_ids == set(map(id, body_parameters(agent)))
    assert outer_ids == set(map(id, outer_parameters(agent)))
    assert inner_ids.isdisjoint(outer_ids)
    batch = make_batch(agent)
    loss, metrics = inner_loss(agent, batch, args)
    derivatives = torch.autograd.grad(loss, (*body_parameters(agent), *outer_parameters(agent)), allow_unused=True)
    assert all(gradient is not None for gradient in derivatives[:len(body_parameters(agent))])
    assert all(gradient is None for gradient in derivatives[len(body_parameters(agent)):])
    assert torch.isfinite(metrics).all()
    observations = batch[0]
    zero = torch.zeros_like(batch[-1])
    with torch.no_grad():
        saved_conditional = tuple(value.clone() for value in agent.get_policy_and_value(observations, batch[-1]))
        saved_assessment = tuple(value.clone() for value in agent.get_policy_and_value(observations, zero))
        for parameter in outer_parameters(agent):
            parameter.add_(.1 * torch.randn_like(parameter))
        for actual, expected in zip(agent.get_policy_and_value(observations, batch[-1]), saved_conditional):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for actual, expected in zip(agent.get_policy_and_value(observations, zero), saved_assessment):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    context = agent.explorer.context(agent.actor).requires_grad_()
    critic_context = agent.critic_explorer.context(agent.critic).requires_grad_()
    latent = torch.tensor([.2, -.4, .7, -.1], device=DEVICE, requires_grad=True)
    critic_latent = torch.tensor([-.3, .6, .2, -.8], device=DEVICE, requires_grad=True)
    feedback = agent.actor.head[0].weight.square().sum() + agent.critic.head[0].weight.square().sum() + 1250
    baseline = feedback * 0 + 1000
    outer_loss = candidate.meta_loss(agent.explorer, context, latent, feedback, baseline, 1000)[0]
    outer_loss = outer_loss + candidate.meta_loss(agent.critic_explorer, critic_context, critic_latent, feedback, baseline, 1000)[0]
    qparams = outer_parameters(agent)
    blocked = (*body_parameters(agent), context, critic_context, latent, critic_latent, feedback, baseline)
    gradients = torch.autograd.grad(outer_loss, (*qparams, *blocked), allow_unused=True)
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients[:len(qparams)])
    assert all(gradient is None for gradient in gradients[len(qparams):])

    changed_critic = zero.clone()
    changed_critic[:, 4:] = torch.tensor([.6, -.4, .3, .2], device=DEVICE)
    with torch.no_grad():
        alpha, beta, base_value = agent.get_policy_and_value(observations, zero)
        changed_alpha, changed_beta, changed_value = agent.get_policy_and_value(observations, changed_critic)
        torch.testing.assert_close(alpha, changed_alpha, atol=0, rtol=0)
        torch.testing.assert_close(beta, changed_beta, atol=0, rtol=0)
        assert not torch.allclose(base_value, changed_value)
        # Actual GAE receives the changed baseline even though actor stats agree.
        gae = candidate.get_gae_fn(compiled=False)
        rewards = torch.ones(2, 32, device=DEVICE)
        zeros = torch.zeros_like(rewards)
        tail = torch.zeros(32, device=DEVICE)
        advantage, _ = gae(rewards, base_value.view(2, 32), zeros, zeros, zeros, tail, .99, .95)
        changed_advantage, _ = gae(rewards, changed_value.view(2, 32), zeros, zeros, zeros, tail, .99, .95)
        assert not torch.allclose(advantage, changed_advantage)


def test_full_latent_host_likelihood_staging_and_conditional_bootstraps():
    agent = make_agent()
    mirror = candidate.ResidualHostMirror(agent.actor, 16)
    sampler = candidate.make_beta_sampler(16, 6, -np.ones(6, np.float32), np.ones(6, np.float32))
    transfer = RolloutTransfer(2, 16, (17,), DEVICE,
                               fields={"observations": (17,), "native_actions": (6,), "latents": (8,)})
    cache = TruncationBootstrapCache(2, 16, (25,))
    rng = np.random.default_rng(9)
    staged_obs, staged_native, staged_latents = [], [], []
    expected_bootstrap = torch.zeros(2, 16, device=DEVICE)
    try:
        output_address = None
        for step in range(2):
            latent = torch.tensor([.3, -.6, .8, -.2, -.7, .1, .5, -.3], device=DEVICE) * (step + 1)
            if step:
                with torch.no_grad():
                    agent.actor.weight_reader.weight.add_(.01 * torch.randn_like(agent.actor.weight_reader.weight))
                agent.normalize_matrices()
            mirror.refresh(latent)
            observations = (rng.normal(size=(16, 17)) * (step + 1)).astype(np.float32)
            logits = mirror(observations)
            if output_address is None:
                output_address = logits.ctypes.data
            assert logits.ctypes.data == output_address
            obs = torch.as_tensor(observations, device=DEVICE)
            latents = latent.expand(16, -1).clone()
            with torch.no_grad():
                alpha, beta, expected_value = agent.get_policy_and_value(obs, latents)
                host_alpha, host_beta = (F.softplus(torch.as_tensor(logits.copy(), device=DEVICE)) + 1).chunk(2, -1)
                torch.testing.assert_close(host_alpha, alpha, atol=1e-5, rtol=3e-5)
                torch.testing.assert_close(host_beta, beta, atol=1e-5, rtol=3e-5)
                augmented = torch.cat((obs, latents), -1)
                torch.testing.assert_close(agent.get_value(augmented), expected_value, atol=0, rtol=0)
            native, physical = sampler(logits, rng)
            np.testing.assert_allclose(physical, -1 + 2 * native, atol=0, rtol=0)
            with torch.no_grad():
                action = torch.as_tensor(native.copy(), device=DEVICE)
                torch.testing.assert_close(agent.action_logprob(host_alpha, host_beta, action),
                                           agent.action_logprob(alpha, beta, action), atol=1e-4, rtol=1e-4)
            latent_rows = latents.cpu().numpy().copy()
            staged_obs.append(observations.copy())
            staged_native.append(native.copy())
            staged_latents.append(latent_rows.copy())
            truncated = np.zeros(16, bool)
            truncated[[step, step + 4]] = True
            cache.push_normalized(step, truncated, augmented.cpu().numpy())
            # Resolve now: the critic changes before the next stored transition.
            with torch.no_grad():
                expected_bootstrap[step, truncated] = agent.get_value(augmented[truncated]).flatten()
            transfer.push(step, np.zeros(16, np.float32), np.zeros(16, bool), truncated,
                          observations=observations, native_actions=native, latents=latent_rows)
            observations.fill(99)
            latent_rows.fill(99)
            sampler(mirror(staged_obs[-1]), rng)
        uploaded = transfer.upload()
        for name, expected in (("observations", staged_obs), ("native_actions", staged_native), ("latents", staged_latents)):
            torch.testing.assert_close(uploaded.fields[name], torch.as_tensor(np.stack(expected), device=DEVICE), atol=0, rtol=0)
        # Re-evaluate saved conditional states with the current critic, exactly as
        # rollout-tail and truncation bootstrap evaluation do during training.
        with torch.no_grad():
            bootstrap = cache.resolve(agent.get_value, DEVICE)
            for step in range(2):
                selected = np.zeros(16, bool)
                selected[[step, step + 4]] = True
                aug = torch.cat((torch.as_tensor(staged_obs[step], device=DEVICE),
                                 torch.as_tensor(staged_latents[step], device=DEVICE)), -1)
                expected_bootstrap[step, selected] = agent.critic_value(aug[selected, :17], aug[selected, 17:]).flatten()
            torch.testing.assert_close(bootstrap, expected_bootstrap, atol=1e-6, rtol=1e-6)
    finally:
        transfer.close()


def test_compiled_inner_and_meta_gradients_and_optimizer_separation():
    agent = make_agent()
    args = candidate.Args()
    inner_optimizer, outer_optimizer = candidate.make_optimizers(agent, args)
    with torch.no_grad():
        agent.explorer.head.weight.normal_(std=.02)
        agent.critic_explorer.head.weight.normal_(std=.02)
    batch = make_batch(agent)

    def loss_fn():
        return inner_loss(agent, batch, args)

    eager_loss, eager_metrics = loss_fn()
    eager_loss.backward()
    body_grads = [parameter.grad.clone() for parameter in body_parameters(agent)]
    assert all(parameter.grad is None for parameter in outer_parameters(agent))
    inner_optimizer.zero_grad(set_to_none=True)
    compiled_inner = torch.compile(loss_fn, fullgraph=True, mode="reduce-overhead")
    torch.compiler.cudagraph_mark_step_begin()
    loss, metrics = compiled_inner()
    torch.testing.assert_close(loss, eager_loss)
    torch.testing.assert_close(metrics, eager_metrics, atol=5e-6, rtol=5e-5)
    assert metrics[4].abs() < 1e-6
    loss.backward()
    for parameter, expected in zip(body_parameters(agent), body_grads):
        torch.testing.assert_close(parameter.grad, expected, atol=3e-5, rtol=3e-3)
    qbefore = [parameter.detach().clone() for parameter in outer_parameters(agent)]
    for trunk in (agent.actor, agent.critic):
        nn.utils.clip_grad_norm_(trunk.parameters(), args.max_grad_norm, foreach=True)
    inner_optimizer.step()
    agent.normalize_matrices()
    for parameter, expected in zip(outer_parameters(agent), qbefore):
        torch.testing.assert_close(parameter, expected, atol=0, rtol=0)
    inner_optimizer.zero_grad(set_to_none=True)
    contexts = (agent.explorer.context(agent.actor), agent.critic_explorer.context(agent.critic))
    latents = (torch.tensor([.4, -.7, .2, .5], device=DEVICE), torch.tensor([-.3, .9, -.2, .6], device=DEVICE))
    fresh, baseline = torch.tensor(1250., device=DEVICE), torch.tensor(1000., device=DEVICE)

    def outer_loss_fn():
        loss_actor, metrics_actor = candidate.meta_loss(agent.explorer, contexts[0], latents[0], fresh, baseline, 1000)
        loss_critic, metrics_critic = candidate.meta_loss(agent.critic_explorer, contexts[1], latents[1], fresh, baseline, 1000)
        return loss_actor + loss_critic, torch.stack((metrics_actor, metrics_critic))

    eager_outer, eager_outer_metrics = outer_loss_fn()
    eager_outer.backward()
    meta_grads = [parameter.grad.clone() for parameter in outer_parameters(agent)]
    outer_optimizer.zero_grad(set_to_none=True)
    compiled_outer = torch.compile(outer_loss_fn, fullgraph=True, mode="reduce-overhead")
    torch.compiler.cudagraph_mark_step_begin()
    meta_value, meta_metrics = compiled_outer()
    torch.testing.assert_close(meta_value, eager_outer)
    torch.testing.assert_close(meta_metrics, eager_outer_metrics, atol=5e-6, rtol=5e-5)
    meta_value.backward()
    for parameter, expected in zip(outer_parameters(agent), meta_grads):
        assert torch.isfinite(parameter.grad).all()
        torch.testing.assert_close(parameter.grad, expected, atol=3e-6, rtol=3e-4)
    assert all(parameter.grad is None for parameter in body_parameters(agent))
    before_body = [parameter.detach().clone() for parameter in body_parameters(agent)]
    outer_optimizer.step()
    for parameter, expected in zip(body_parameters(agent), before_body):
        torch.testing.assert_close(parameter, expected, atol=0, rtol=0)
    assert any(not torch.equal(parameter, before) for parameter, before in zip(outer_parameters(agent), qbefore))


def test_meta_control_initialization_random_stream_basis_and_full_budget_match():
    enabled, frozen = candidate.Args(), candidate.Args(meta_enabled=False)
    agent, control = make_agent(enabled), make_agent(frozen)
    for name, value in agent.state_dict().items():
        torch.testing.assert_close(control.state_dict()[name], value, atol=0, rtol=0)
    candidate.make_optimizers(control, frozen)
    assert all(parameter.requires_grad for parameter in outer_parameters(control))
    for trunk in (agent.actor, agent.critic):
        assert "latent_basis" in dict(trunk.named_buffers())
        assert "latent_basis" not in dict(trunk.named_parameters())
        gram = trunk.latent_basis.T @ trunk.latent_basis
        torch.testing.assert_close(gram, torch.eye(4, device=DEVICE) * enabled.latent_scale ** 2,
                                   atol=2e-7, rtol=2e-6)
    cpu_rng, gpu_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
    generator_a = torch.Generator(device=DEVICE).manual_seed(91)
    generator_b = torch.Generator(device=DEVICE).manual_seed(91)
    for explorer, other, body, other_body in ((agent.explorer, control.explorer, agent.actor, control.actor),
                                             (agent.critic_explorer, control.critic_explorer, agent.critic, control.critic)):
        context, other_context = explorer.context(body), other.context(other_body)
        torch.testing.assert_close(context, explorer.context(body, initial=True), atol=0, rtol=0)
        distribution = explorer.distribution(context)
        torch.testing.assert_close(distribution.loc, torch.zeros(4, device=DEVICE), atol=0, rtol=0)
        torch.testing.assert_close(distribution.scale, torch.ones(4, device=DEVICE), atol=0, rtol=0)
        latent, other_latent = explorer.sample(context, generator_a), other.sample(other_context, generator_b)
        assert not latent.requires_grad
        torch.testing.assert_close(latent, other_latent, atol=0, rtol=0)
    torch.testing.assert_close(torch.get_rng_state(), cpu_rng, atol=0, rtol=0)
    torch.testing.assert_close(torch.cuda.get_rng_state(), gpu_rng, atol=0, rtol=0)
    assert candidate.plan_budget(enabled, 1000) == (16000, 246, 7998464)
