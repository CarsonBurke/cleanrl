"""Natural outer credit: unbiased null, full self-Jacobian and isolated updates.

CUDA mathematical contracts only. Run through mlq; no environment smoke runs.
"""

from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from cleanrl.weight_aware import ppo_continuous_action_sepclip_learning_aware_exploration_v4 as original
from cleanrl.weight_aware import ppo_continuous_action_sepclip_learning_aware_natural_score_v6 as candidate


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def configure():
    candidate.configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent(module=candidate):
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
        single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32),
    )
    torch.manual_seed(1)
    agent = module.Agent(envs).to(DEVICE)
    agent.normalize_matrices()
    agent.initialize_contexts()
    return agent


def body_parameters(agent):
    return tuple(agent.actor.parameters()) + tuple(agent.critic.parameters())


def q_parameters(agent):
    return tuple(agent.explorer.parameters()) + tuple(agent.critic_explorer.parameters())


def flatten(values):
    return torch.cat([value.reshape(-1) for value in values])


def full_jacobian(explorer, context):
    """Independent reverse-mode rows, rather than the production jacrev lift."""
    outputs = explorer(context.detach())
    parameters = tuple(explorer.parameters())
    return torch.stack([flatten(torch.autograd.grad(output, parameters, retain_graph=True)) for output in outputs])


def clip_rows(rows):
    """The production clip_grad_norm_ coefficient, evaluated for each outcome."""
    coefficient = (.5 / (rows.norm(dim=-1) + 1e-6)).clamp(max=1.)
    return rows * coefficient[:, None]


def quadrature():
    nodes, weights = np.polynomial.hermite.hermgauss(8)
    grid = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), -1).reshape(-1, 2)
    products = (weights[:, None] * weights[None, :] / np.pi).reshape(-1)
    return (torch.as_tensor(np.sqrt(2.) * grid, device=DEVICE),
            torch.as_tensor(products, device=DEVICE))


def test_v4_initialization_conditional_gradients_inner_adam_and_raw_meta_are_preserved():
    agent, reference = make_agent(), make_agent(original)
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(agent.state_dict()[name], value, atol=0, rtol=0)
    args, reference_args = candidate.Args(), original.Args()
    inner, outer = candidate.make_optimizers(agent, args)
    reference_inner, _ = original.make_optimizers(reference, reference_args)
    assert isinstance(inner, torch.optim.Adam)
    assert isinstance(outer, torch.optim.SGD)
    assert outer.defaults["lr"] == .1 == args.meta_learning_rate
    assert outer.defaults["momentum"] == outer.defaults["weight_decay"] == 0
    assert not outer.defaults["nesterov"]
    assert {id(parameter) for group in inner.param_groups for parameter in group["params"]} == set(map(id, body_parameters(agent)))
    assert {id(parameter) for group in outer.param_groups for parameter in group["params"]} == set(map(id, q_parameters(agent)))
    assert set(map(id, body_parameters(agent))).isdisjoint(map(id, q_parameters(agent)))
    observations = torch.randn(64, 17, device=DEVICE)
    native = torch.rand(64, 6, device=DEVICE) * .98 + .01
    advantages = torch.randn(64, device=DEVICE)
    for latents in (torch.randn(64, 8, device=DEVICE), torch.zeros(64, 8, device=DEVICE)):
        with torch.no_grad():
            alpha, beta, values = reference.get_policy_and_value(observations, latents)
            old_logprob = reference.action_logprob(alpha, beta, native).clone()
            returns = values.flatten() + advantages
            old_values = values.flatten().clone()
        metrics = []
        for model, module, config, optimizer in ((agent, candidate, args, inner),
                                                  (reference, original, reference_args, reference_inner)):
            optimizer.zero_grad(set_to_none=True)
            loss, logged = module.ppo_loss(model, observations, native, old_logprob, advantages,
                                           returns, old_values, config, latents)
            loss.backward()
            metrics.append(logged)
            assert all(parameter.grad is None for parameter in q_parameters(model))
        torch.testing.assert_close(metrics[0], metrics[1], atol=0, rtol=0)
        for parameter, expected in zip(body_parameters(agent), body_parameters(reference)):
            torch.testing.assert_close(parameter.grad, expected.grad, atol=0, rtol=0)
        for model, optimizer in ((agent, inner), (reference, reference_inner)):
            for trunk in (model.actor, model.critic):
                nn.utils.clip_grad_norm_(trunk.parameters(), .5, foreach=True)
            optimizer.step()
            model.normalize_matrices()
        for parameter, expected in zip(body_parameters(agent), body_parameters(reference)):
            torch.testing.assert_close(parameter, expected, atol=0, rtol=0)
            for key, value in inner.state[parameter].items():
                torch.testing.assert_close(value, reference_inner.state[expected][key], atol=0, rtol=0)
    context = agent.explorer.context(agent.actor)
    latent = torch.tensor([.3, -.2, .8, -.4], device=DEVICE)
    feedback, baseline = torch.tensor(1200., device=DEVICE), torch.tensor(1000., device=DEVICE)
    loss, metrics = candidate.meta_loss(agent.explorer, context, latent, feedback, baseline, 1000)
    old_loss, old_metrics = original.meta_loss(reference.explorer, context, latent, feedback, baseline, 1000)
    torch.testing.assert_close(loss, old_loss, atol=0, rtol=0)
    torch.testing.assert_close(metrics, old_metrics, atol=0, rtol=0)


def test_lift_is_full_self_jacobian_minimum_norm_and_stops_exogenous_gradients():
    body = nn.Linear(3, 2).to(DEVICE).double()
    explorer = candidate.WeightAwareExplorer(sum(parameter.numel() for parameter in body.parameters())).to(DEVICE).double()
    with torch.no_grad():
        explorer.head.weight.normal_(std=.025)
        explorer.head.bias.normal_(std=.03)
    context = explorer.context(body).requires_grad_()
    latent = torch.tensor([.4, -.7, .9, -.2], dtype=torch.float64, device=DEVICE, requires_grad=True)
    feedback = body.weight.square().sum() + 1200
    baseline = feedback * 0 + 1000
    gradients, metrics = candidate.natural_meta_gradients(explorer, context, latent, feedback, baseline, 1000)
    assert all(not gradient.requires_grad and gradient.grad_fn is None for gradient in gradients)
    assert all(parameter.grad is None for parameter in body.parameters())
    assert context.grad is latent.grad is None
    jacobian = full_jacobian(explorer, context)
    output = explorer(context.detach()).detach()
    location, logscale = output.chunk(2)
    epsilon = (latent.detach() - location) / logscale.exp()
    advantage = (feedback.detach() - baseline.detach()) / 1000
    desired = -advantage * torch.cat((latent.detach() - location, .5 * (epsilon.square() - 1)))
    flat = flatten(gradients)
    torch.testing.assert_close(jacobian @ flat, desired, atol=2e-11, rtol=2e-10)
    torch.testing.assert_close(flat, torch.linalg.pinv(jacobian) @ desired, atol=2e-11, rtol=2e-10)
    assert metrics[0] == 0
    assert metrics[1] < 1e-10
    torch.testing.assert_close(metrics[2], desired.norm())
    torch.testing.assert_close(metrics[4], flat.norm())

    parameters = tuple(explorer.parameters())
    own = flatten([parameter.detach() for parameter in parameters])
    detached_code = F.layer_norm(context.detach() + F.linear(own, explorer.self_projection), (64,))
    detached_output = explorer.head(detached_code)
    direct_jacobian = torch.stack([flatten(torch.autograd.grad(value, parameters, retain_graph=True))
                                   for value in detached_output])
    difference = jacobian - direct_jacobian
    assert difference.norm() > 1e-6
    direction = difference[0] / difference[0].norm()
    original_parameters = [parameter.detach().clone() for parameter in parameters]
    pieces = direction.split([parameter.numel() for parameter in parameters])
    evaluations = []
    with torch.no_grad():
        for sign in (1., -1.):
            for parameter, initial, piece in zip(parameters, original_parameters, pieces):
                parameter.copy_(initial + sign * 1e-5 * piece.view_as(parameter))
            evaluations.append(explorer(context.detach()).clone())
        for parameter, initial in zip(parameters, original_parameters):
            parameter.copy_(initial)
    torch.testing.assert_close((evaluations[0] - evaluations[1]) / 2e-5,
                               jacobian @ direction, atol=2e-7, rtol=2e-5)


def test_quadrature_clipped_constant_null_and_quadratic_reward_natural_credit():
    explorer = candidate.WeightAwareExplorer(7, latent_dim=2).to(DEVICE).double()
    context = torch.linspace(-.4, .7, 64, dtype=torch.float64, device=DEVICE)
    epsilon, weights = quadrature()
    jacobian = full_jacobian(explorer, context).detach()
    lift = torch.linalg.pinv(jacobian)
    desired = -.0486 * torch.cat((epsilon, .5 * (epsilon.square() - 1)), dim=-1)
    natural_rows = desired @ lift.T
    raw_rows = (-.0486 * torch.cat((epsilon, epsilon.square() - 1), dim=-1)) @ jacobian
    # This is the production 0.5 clip, not an unclipped null claimed for a
    # clipped optimizer. The natural lift keeps these production-scale outcomes
    # below the threshold; ordinary parameter scores cross it asymmetrically.
    assert natural_rows.norm(dim=-1).max() < .5
    assert raw_rows.norm(dim=-1).max() > .5
    expected_natural = (weights[:, None] * clip_rows(natural_rows)).sum(0)
    torch.testing.assert_close(expected_natural, torch.zeros_like(expected_natural), atol=2e-12, rtol=0)
    raw_descent = -jacobian @ (weights[:, None] * clip_rows(raw_rows)).sum(0)
    assert raw_descent[2:].mean() < -1e-3
    baseline = torch.tensor(13., dtype=torch.float64, device=DEVICE)
    feedback = baseline + 48.6
    for row in (0, 27, 63):
        actual, metrics = candidate.natural_meta_gradients(explorer, context, epsilon[row], feedback, baseline, 1000)
        torch.testing.assert_close(flatten(actual), natural_rows[row], atol=2e-12, rtol=2e-11)
        assert metrics[0] == 0
        assert metrics[1] < 1e-10

    # A nonzero mean, nonunit scale and attached self-path test useful credit.
    with torch.no_grad():
        explorer.head.weight.normal_(std=.02)
        explorer.head.bias.copy_(torch.tensor([.3, -.4, -.2, .15], dtype=torch.float64, device=DEVICE))
    jacobian = full_jacobian(explorer, context).detach()
    lift = torch.linalg.pinv(jacobian)
    location, logscale = explorer(context).detach().chunk(2)
    scale = logscale.exp()
    samples = location + scale * epsilon
    rewards = samples.square().sum(-1)
    advantage = (rewards - 7.) / 1000
    desired = -advantage[:, None] * torch.cat((samples - location, .5 * (epsilon.square() - 1)), dim=-1)
    rows = desired @ lift.T
    assert rows.norm(dim=-1).max() < .5
    expected = (weights[:, None] * clip_rows(rows)).sum(0)
    exact_functional_gradient = -torch.cat((2 * location * scale.square(), scale.square())) / 1000
    torch.testing.assert_close(jacobian @ expected, exact_functional_gradient, atol=2e-11, rtol=2e-9)
    torch.testing.assert_close(expected, lift @ exact_functional_gradient, atol=2e-11, rtol=2e-9)
    for row in (0, 27, 63):
        actual, _ = candidate.natural_meta_gradients(explorer, context, samples[row], rewards[row], rewards.new_tensor(7.), 1000)
        torch.testing.assert_close(flatten(actual), rows[row], atol=2e-12, rtol=2e-10)


def test_compiled_natural_gradients_and_outer_sgd_update_only_explorers():
    agent = make_agent()
    args = candidate.Args()
    _, optimizer = candidate.make_optimizers(agent, args)
    assert args.meta_learning_rate == .1
    contexts = (agent.explorer.context(agent.actor), agent.critic_explorer.context(agent.critic))
    latents = (torch.tensor([.5, -.8, .3, -.2], device=DEVICE), torch.tensor([-.4, .7, -.1, .9], device=DEVICE))
    with torch.no_grad():
        agent.explorer.head.weight.normal_(std=.02)
        agent.critic_explorer.head.weight.normal_(std=.02)
    feedback, baseline = torch.tensor(1250., device=DEVICE), torch.tensor(1000., device=DEVICE)

    def gradient_fn():
        actor, actor_metrics = candidate.natural_meta_gradients(agent.explorer, contexts[0], latents[0], feedback, baseline, 1000)
        critic, critic_metrics = candidate.natural_meta_gradients(agent.critic_explorer, contexts[1], latents[1], feedback, baseline, 1000)
        return actor, critic, torch.stack((actor_metrics, critic_metrics))

    eager_actor, eager_critic, eager_metrics = gradient_fn()
    compiled = torch.compile(gradient_fn, fullgraph=True, options={"triton.cudagraphs": False})
    actor, critic, metrics = compiled()
    for actual, expected in zip((*actor, *critic), (*eager_actor, *eager_critic)):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=3e-4)
    torch.testing.assert_close(metrics, eager_metrics, atol=2e-6, rtol=3e-4)
    assert (metrics[:, 0] == 0).all()
    assert (metrics[:, 1] < 1e-8).all()
    before_body = [parameter.detach().clone() for parameter in body_parameters(agent)]
    before_q = [parameter.detach().clone() for parameter in q_parameters(agent)]
    for explorer, gradients in ((agent.explorer, actor), (agent.critic_explorer, critic)):
        for parameter, gradient in zip(explorer.parameters(), gradients):
            parameter.grad = gradient.detach().clone()
        nn.utils.clip_grad_norm_(explorer.parameters(), .5, foreach=True)
    clipped_gradients = [parameter.grad.clone() for parameter in q_parameters(agent)]
    optimizer.step()
    assert not optimizer.state
    for parameter, expected in zip(body_parameters(agent), before_body):
        torch.testing.assert_close(parameter, expected, atol=0, rtol=0)
        assert parameter.grad is None
    for parameter, initial, gradient in zip(q_parameters(agent), before_q, clipped_gradients):
        torch.testing.assert_close(parameter, initial - .1 * gradient, atol=2e-7, rtol=2e-6)
    assert any(not torch.equal(parameter, initial) for parameter, initial in zip(q_parameters(agent), before_q))


def test_natural_helper_preserves_saved_context_rng_gradients_and_atomic_checkpoint(tmp_path, monkeypatch):
    body = nn.Linear(3, 2).to(DEVICE)
    explorer = candidate.WeightAwareExplorer(sum(parameter.numel() for parameter in body.parameters())).to(DEVICE)
    explorer.set_initial_context(body)
    with torch.no_grad():
        explorer.head.weight.normal_(std=.02)
    context = explorer.context(body)
    latent = torch.tensor([.5, -.3, .8, -.6], device=DEVICE)
    feedback, baseline = torch.tensor(1200., device=DEVICE), torch.tensor(1000., device=DEVICE)
    expected, _ = candidate.natural_meta_gradients(explorer, context, latent, feedback, baseline, 1000)
    for parameter in explorer.parameters():
        parameter.grad = torch.full_like(parameter, .123)
    parameters = [parameter.detach().clone() for parameter in explorer.parameters()]
    gradients = [parameter.grad.clone() for parameter in explorer.parameters()]
    addresses = [parameter.grad.data_ptr() for parameter in explorer.parameters()]
    saved_context = context.clone()
    cpu_rng, gpu_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
    with torch.no_grad():
        for parameter in body.parameters():
            parameter.add_(.03)
    actual, _ = candidate.natural_meta_gradients(explorer, context, latent, feedback, baseline, 1000)
    for value, original_value in zip(actual, expected):
        torch.testing.assert_close(value, original_value, atol=0, rtol=0)
    torch.testing.assert_close(context, saved_context, atol=0, rtol=0)
    assert not torch.equal(explorer.context(body), context)
    for parameter, initial, gradient, address in zip(explorer.parameters(), parameters, gradients, addresses):
        torch.testing.assert_close(parameter, initial, atol=0, rtol=0)
        torch.testing.assert_close(parameter.grad, gradient, atol=0, rtol=0)
        assert parameter.grad.data_ptr() == address
    checkpoint = tmp_path / "checkpoint.pt"
    candidate.atomic_torch_save({"round": 7, "explorer": explorer.state_dict()}, checkpoint)
    assert torch.load(checkpoint, map_location=DEVICE, weights_only=True)["round"] == 7
    real_save = torch.save

    def interrupted_save(payload, path):
        Path(path).write_bytes(b"incomplete checkpoint")
        raise RuntimeError("interrupted save")

    monkeypatch.setattr(candidate.torch, "save", interrupted_save)
    with pytest.raises(RuntimeError, match="interrupted save"):
        candidate.atomic_torch_save({"round": 8}, checkpoint)
    assert torch.load(checkpoint, map_location=DEVICE, weights_only=True)["round"] == 7
    monkeypatch.setattr(candidate.torch, "save", real_save)
    candidate.atomic_torch_save({"round": 9}, checkpoint)
    assert torch.load(checkpoint, map_location=DEVICE, weights_only=True)["round"] == 9
    assert not checkpoint.with_name(checkpoint.name + ".tmp").exists()
    torch.testing.assert_close(torch.get_rng_state(), cpu_rng, atol=0, rtol=0)
    torch.testing.assert_close(torch.cuda.get_rng_state(), gpu_rng, atol=0, rtol=0)
    assert candidate.plan_budget(candidate.Args(), 1000) == (16000, 246, 7998464)
