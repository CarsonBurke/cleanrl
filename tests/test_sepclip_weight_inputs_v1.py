"""Own-weight inputs: total derivatives, matched ablations and rollout contracts.

These CUDA contracts run through mlq; they do not launch environment training.
"""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control
from cleanrl.shared.rollout_transfer import RolloutTransfer
from cleanrl.weight_aware import ppo_continuous_action_sepclip_weight_inputs_v1 as candidate


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def configure():
    candidate.configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent(mode="attached", module=candidate, *, normalize=True):
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
        single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32),
    )
    torch.manual_seed(1)
    kwargs = {"weight_input_mode": mode} if module is candidate else {}
    agent = module.Agent(envs, **kwargs).to(DEVICE)
    if normalize:
        agent.normalize_matrices()
    return agent


def assert_geometry(agent):
    for trunk in (agent.actor, agent.critic):
        for stage in (trunk.first, trunk.second):
            branch = stage[0]
            assert branch.hidden_dim == 43
            for weight, dim in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                norms = weight.norm(dim=dim)
                torch.testing.assert_close(norms, torch.ones_like(norms), atol=2e-6, rtol=2e-6)
        norms = trunk.head[0].weight.norm(dim=1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=2e-6, rtol=2e-6)


def test_common_control_weights_rng_and_matched_settings():
    reference = make_agent(module=control, normalize=False)
    reference_rng = torch.get_rng_state().clone()
    attached = make_agent(normalize=False)
    torch.testing.assert_close(torch.get_rng_state(), reference_rng, atol=0, rtol=0)
    detached = make_agent("detached", normalize=False)
    torch.testing.assert_close(torch.get_rng_state(), reference_rng, atol=0, rtol=0)
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(attached.state_dict()[name], value, atol=0, rtol=0)
    for name, value in attached.state_dict().items():
        torch.testing.assert_close(detached.state_dict()[name], value, atol=0, rtol=0)
    reference_args = control.Args(norm_adv=False, clip_vloss=False, clip_coef_upper=.2)
    args = candidate.validate_args(candidate.Args())
    for name in ("learning_rate", "num_envs", "num_steps", "update_epochs", "num_minibatches", "gamma",
                 "gae_lambda", "norm_adv", "clip_vloss", "clip_coef", "clip_coef_upper", "ent_coef",
                 "vf_coef", "max_grad_norm", "anneal_lr"):
        assert getattr(args, name) == getattr(reference_args, name), name

    # Zero modulation must recover the control's exact residual computation.
    reference.normalize_matrices()
    attached.normalize_matrices()
    observations = torch.randn(47, 17, device=DEVICE)
    for name in ("actor", "critic"):
        trunk, base = getattr(attached, name), getattr(reference, name)
        with torch.no_grad():
            torch.testing.assert_close(trunk.forward_with_modulation(observations, torch.zeros(2, 64, device=DEVICE)),
                                       base(observations), atol=0, rtol=0)
    assert_geometry(attached)


@pytest.mark.parametrize("network", ("actor", "critic"))
def test_all_own_parameters_are_read_and_modes_have_identical_forward(network):
    attached, detached = make_agent(), make_agent("detached")
    trunk = getattr(attached, network)
    params = tuple(trunk.parameters())
    flat = torch.cat([parameter.reshape(-1) for parameter in params])
    assert trunk.weight_projection.shape == (64, flat.numel())
    assert any(parameter is trunk.weight_reader.weight for parameter in params)
    expected = trunk.weight_reader(F.layer_norm(F.linear(flat, trunk.weight_projection), (64,))).view(2, 64)
    torch.testing.assert_close(trunk.weight_modulation(), expected, atol=0, rtol=0)
    observations = torch.randn(53, 17, device=DEVICE)
    for _ in range(2):
        with torch.no_grad():
            torch.testing.assert_close(attached.actor(observations), detached.actor(observations), atol=0, rtol=0)
            torch.testing.assert_close(attached.critic(observations), detached.critic(observations), atol=0, rtol=0)
            # Both models observe the same updated values, including the reader.
            for parameter, other in zip(attached.parameters(), detached.parameters()):
                delta = .01 * torch.randn_like(parameter)
                parameter.add_(delta)
                other.add_(delta)
    attached.normalize_matrices()
    detached.normalize_matrices()
    torch.testing.assert_close(attached.get_value(observations), detached.get_value(observations), atol=0, rtol=0)


@pytest.mark.parametrize("network", ("actor", "critic"))
def test_attached_total_derivative_and_detached_reader_gradient(network):
    attached, detached = make_agent().double(), make_agent("detached").double()
    trunk, detached_trunk = getattr(attached, network), getattr(detached, network)
    # A nontrivial learned reader makes the observed-weight contribution clear.
    with torch.no_grad():
        trunk.weight_reader.weight.mul_(15.)
    detached.load_state_dict(attached.state_dict())
    x = torch.randn(23, 17, dtype=torch.float64, device=DEVICE, requires_grad=True)
    xd = x.detach().clone().requires_grad_()
    target = torch.randn(23, trunk.head[0].out_features, dtype=torch.float64, device=DEVICE)
    params, detached_params = tuple(trunk.parameters()), tuple(detached_trunk.parameters())
    modulation = trunk.weight_modulation()
    loss = (trunk.forward_with_modulation(x, modulation) * target).sum()
    dmodulation = torch.autograd.grad(loss, modulation, retain_graph=True)[0].detach()
    gradients = torch.autograd.grad(loss, (x, *params))
    detached_loss = (detached_trunk(xd) * target).sum()
    detached_gradients = torch.autograd.grad(detached_loss, (xd, *detached_params))
    torch.testing.assert_close(gradients[0], detached_gradients[0], atol=1e-12, rtol=1e-12)

    # Hold reader connections fixed to isolate the path through observed values.
    flat = torch.cat([parameter.detach().flatten() for parameter in params]).requires_grad_()
    code = F.layer_norm(F.linear(flat, trunk.weight_projection), (64,))
    read_modulation = F.linear(code, trunk.weight_reader.weight.detach()).view(2, 64)
    observed_gradient = torch.autograd.grad((read_modulation * dmodulation).sum(), flat)[0]
    total = torch.cat([gradient.flatten() for gradient in gradients[1:]])
    direct = torch.cat([gradient.flatten() for gradient in detached_gradients[1:]])
    torch.testing.assert_close(total, direct + observed_gradient, atol=2e-10, rtol=2e-9)
    assert observed_gradient.norm() > 1e-5
    assert detached_trunk.weight_reader.weight.requires_grad
    reader_index = next(i for i, parameter in enumerate(detached_params) if parameter is detached_trunk.weight_reader.weight)
    assert detached_gradients[reader_index + 1].norm() > 1e-5

    # Finite differences include changes in the observed values automatically.
    # Move along the extra gradient so detachment cannot pass by coincidence.
    direction = observed_gradient / observed_gradient.norm()
    original = [parameter.detach().clone() for parameter in params]
    perturbations = direction.split([parameter.numel() for parameter in params])
    epsilon = 1e-5
    evaluations = []
    with torch.no_grad():
        for sign in (1., -1.):
            for parameter, initial, perturbation in zip(params, original, perturbations):
                parameter.copy_(initial + sign * epsilon * perturbation.view_as(parameter))
            evaluations.append((trunk(x.detach()) * target).sum())
        for parameter, initial in zip(params, original):
            parameter.copy_(initial)
    finite_difference = (evaluations[0] - evaluations[1]) / (2 * epsilon)
    torch.testing.assert_close(finite_difference, (total * direction).sum(), atol=2e-6, rtol=2e-5)
    assert ((total - direct) * direction).sum() > 1e-5


def test_host_refresh_beta_likelihood_and_rollout_staging():
    agent = make_agent()
    mirror = candidate.ResidualHostMirror(agent.actor, 16)
    rng = np.random.default_rng(3)
    observations = rng.normal(size=(16, 17)).astype(np.float32)
    before = mirror(observations).copy()
    output_address = mirror(observations).ctypes.data
    with torch.no_grad():
        agent.actor.weight_reader.weight.normal_(std=.05)
        agent.actor.first[0].gate.weight.add_(.03 * torch.randn_like(agent.actor.first[0].gate.weight))
        agent.actor.head[0].bias.add_(.2)
    agent.normalize_matrices()
    np.testing.assert_array_equal(mirror(observations), before)
    mirror.refresh()
    assert not np.allclose(mirror(observations), before)
    sampler = candidate.make_beta_sampler(16, 6, -np.ones(6, np.float32), np.ones(6, np.float32))
    transfer = RolloutTransfer(2, 16, (17,), DEVICE, fields={"observations": (17,), "native_actions": (6,)})
    expected_observations, expected_native = [], []
    try:
        for step, scale in enumerate((1., 10.)):
            obs = (rng.normal(size=(16, 17)) * scale).astype(np.float32)
            logits = mirror(obs)
            assert logits.ctypes.data == output_address
            with torch.no_grad():
                expected = agent.actor(torch.as_tensor(obs, device=DEVICE))
                host_a, host_b = (F.softplus(torch.as_tensor(logits.copy(), device=DEVICE)) + 1).chunk(2, -1)
                alpha, beta = (F.softplus(expected) + 1).chunk(2, -1)
            np.testing.assert_allclose(logits, expected.cpu().numpy(), atol=2e-5, rtol=3e-4)
            native, physical = sampler(logits, rng)
            np.testing.assert_allclose(physical, -1 + 2 * native, atol=0, rtol=0)
            with torch.no_grad():
                actions = torch.as_tensor(native.copy(), device=DEVICE)
                host_logprob = agent.action_logprob(host_a, host_b, actions)
                device_logprob = agent.action_logprob(alpha, beta, actions)
                torch.testing.assert_close(host_logprob, device_logprob, atol=1e-4, rtol=1e-4)
            expected_observations.append(obs.copy())
            expected_native.append(native.copy())
            transfer.push(step, np.zeros(16, np.float32), np.zeros(16, bool), np.zeros(16, bool),
                          observations=obs, native_actions=native)
            obs.fill(99)
            sampler(mirror(observations), rng)
        uploaded = transfer.upload()
        torch.testing.assert_close(uploaded.fields["observations"], torch.as_tensor(np.stack(expected_observations), device=DEVICE), atol=0, rtol=0)
        torch.testing.assert_close(uploaded.fields["native_actions"], torch.as_tensor(np.stack(expected_native), device=DEVICE), atol=0, rtol=0)
    finally:
        transfer.close()


@pytest.mark.parametrize("mode", ("attached", "detached"))
def test_compiled_ppo_backward_optimizer_and_retraction(mode):
    agent = make_agent(mode)
    args = candidate.Args(weight_input_mode=mode)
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
        return candidate.ppo_loss(agent, observations, native, old_logprob, advantages, returns, values, args)

    eager_loss, eager_metrics = loss_fn()
    eager_loss.backward()
    eager_gradients = {name: parameter.grad.clone() for name, parameter in agent.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    compiled_loss = torch.compile(loss_fn, fullgraph=True, mode="reduce-overhead")
    retract = torch.compile(agent.normalize_matrices, fullgraph=True, options={"triton.cudagraphs": False})
    initial_readers = {name: parameter.detach().clone() for name, parameter in agent.named_parameters() if "weight_reader" in name}
    for update in range(2):
        torch.compiler.cudagraph_mark_step_begin()
        loss, metrics = compiled_loss()
        assert torch.isfinite(loss)
        assert torch.isfinite(metrics).all()
        if update == 0:
            torch.testing.assert_close(loss, eager_loss)
            torch.testing.assert_close(metrics, eager_metrics, atol=5e-6, rtol=5e-5)
            assert metrics[4].abs() < 1e-6
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for name, parameter in agent.named_parameters():
            assert torch.isfinite(parameter.grad).all(), name
            if update == 0:
                torch.testing.assert_close(parameter.grad, eager_gradients[name], atol=3e-5, rtol=3e-3)
        for trunk in (agent.actor, agent.critic):
            nn.utils.clip_grad_norm_(trunk.parameters(), args.max_grad_norm, foreach=True)
        optimizer.step()
        unconstrained = {name: parameter.detach().clone() for name, parameter in agent.named_parameters()
                         if "weight_reader" in name or name.endswith("bias") or name.endswith("readout_gain")}
        retract()
        assert_geometry(agent)
        for name, value in unconstrained.items():
            torch.testing.assert_close(dict(agent.named_parameters())[name], value, atol=0, rtol=0)
    for name, initial in initial_readers.items():
        parameter = dict(agent.named_parameters())[name]
        assert (parameter - initial).abs().sum() > 0
        assert torch.isfinite(optimizer.state[parameter]["exp_avg"]).all()
        assert torch.isfinite(optimizer.state[parameter]["exp_avg_sq"]).all()
