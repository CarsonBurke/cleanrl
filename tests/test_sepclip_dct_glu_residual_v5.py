"""Control initialization, learned host policy and compiled DCT-GLU contracts.

These are CUDA diagnostics, submitted through mlq; they do not train an env.
"""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch import nn
from torch.distributions import Beta, kl_divergence

from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control
from cleanrl import ppo_continuous_action_sepclip_dct_glu_residual_v5 as candidate
from cleanrl.shared.rollout_transfer import RolloutTransfer


pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]
DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def configure():
    candidate.configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)


def make_agent(module, *, normalize=True, **kwargs):
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float64),
        single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32),
    )
    torch.manual_seed(1)
    agent = module.Agent(envs, **kwargs).to(DEVICE)
    if normalize:
        agent.normalize_matrices()
    return agent


def coefficient_parameters(agent):
    return {name: p for name, p in agent.named_parameters() if name.endswith("activation.coefficients")}


def assert_geometry(agent):
    for trunk in (agent.actor, agent.critic):
        for stage in (trunk.first, trunk.second):
            branch = stage[0]
            assert branch.hidden_dim == 43
            for weight, axis in ((branch.gate.weight, 1), (branch.up.weight, 1), (branch.down.weight, 0)):
                norm = weight.norm(dim=axis)
                torch.testing.assert_close(norm, torch.ones_like(norm), atol=2e-6, rtol=2e-6)
        norm = trunk.head[0].weight.norm(dim=1)
        torch.testing.assert_close(norm, torch.ones_like(norm), atol=2e-6, rtol=2e-6)


def test_bounded_cap_coordinate_basis_and_learned_correction():
    activation = candidate.DCTCapResidual(3).to(DEVICE)
    expected_frequencies = (2 * torch.arange(6, device=DEVICE) + 1) * (np.pi / 2)
    torch.testing.assert_close(activation.frequencies, expected_frequencies, atol=0, rtol=0)
    coordinates = torch.linspace(-.999, .999, 65, device=DEVICE)[:, None].expand(-1, 3)
    expected_basis = torch.cos((coordinates[..., None] + 1) * expected_frequencies)
    torch.testing.assert_close(activation.basis(coordinates), expected_basis, atol=0, rtol=0)
    with torch.no_grad():
        activation.coefficients.normal_(std=.2)
    expected = (expected_basis * activation.coefficients).sum(-1)
    torch.testing.assert_close(activation(coordinates), expected, atol=0, rtol=0)
    branch = candidate.DCTGLUBranch(17, 64).to(DEVICE)
    with torch.no_grad():
        branch.activation.coefficients.normal_(std=.2)
    x = torch.randn(41, 17, device=DEVICE)
    gate, up = branch.gate(x), branch.up(x)
    cap = 4 * torch.tanh(gate / 4) + branch.activation(torch.tanh(gate / 4))
    product = (cap * torch.sigmoid(gate)) * (25 * torch.tanh(up / 25))
    # The production implementation uses separate down projections to keep
    # theta=0 exactly equal to control, rather than changing fused arithmetic.
    torch.testing.assert_close(branch(x), branch.down(product), atol=3e-7, rtol=2e-5)


def test_rng_common_weights_and_zero_residual_preserve_control():
    reference = make_agent(control, normalize=False)
    reference_rng = torch.get_rng_state().clone()
    agent = make_agent(candidate, normalize=False)
    torch.testing.assert_close(torch.get_rng_state(), reference_rng, atol=0, rtol=0)
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(agent.state_dict()[name], value, atol=0, rtol=0)
    # Production initializes through compiled retraction. Match both raw seeds
    # and this numerical path, rather than substituting eager normalization.
    initialize_reference = torch.compile(reference.normalize_matrices, fullgraph=True, options={"triton.cudagraphs": False})
    initialize_candidate = torch.compile(agent.initialize_matrices, fullgraph=True, options={"triton.cudagraphs": False})
    initialize_reference()
    initialize_candidate()
    reference_state, state = reference.state_dict(), agent.state_dict()
    for name, value in reference_state.items():
        torch.testing.assert_close(state[name], value, atol=0, rtol=0)
    additions = set(state) - set(reference_state)
    assert additions
    assert all(name.startswith("actor.") and ".activation." in name for name in additions)
    coefficients = coefficient_parameters(agent)
    assert len(coefficients) == 2
    assert all(torch.count_nonzero(value) == 0 for value in coefficients.values())
    assert_geometry(agent)
    assert candidate.Args().learning_rate == .0024
    assert candidate.Args().actor_lr_scale == 1.
    optimizer = candidate.make_optimizer(agent, candidate.Args())
    flat = [p for group in optimizer.param_groups for p in group["params"]]
    assert len(flat) == len(set(map(id, flat))) == len(list(agent.parameters()))
    assert set(map(id, flat)) == set(map(id, agent.parameters()))
    assert all(group["lr"] == .0024 for group in optimizer.param_groups)

    observations = torch.randn(128, 17, device=DEVICE)
    with torch.no_grad():
        for name in ("actor", "critic"):
            torch.testing.assert_close(getattr(agent, name)(observations), getattr(reference, name)(observations), atol=0, rtol=0)
    host_observations = observations[:16].cpu().numpy().copy()
    baseline_mirror = control.ResidualHostMirror(reference.actor, 16)
    mirror = candidate.ResidualHostMirror(agent.actor, 16)
    np.testing.assert_array_equal(mirror(host_observations), baseline_mirror(host_observations))


def test_zero_residual_preserves_raw_gradients_and_all_modes_learn():
    reference, agent = make_agent(control), make_agent(candidate)
    observations = torch.randn(128, 17, device=DEVICE)
    inputs = [observations.clone().requires_grad_() for _ in range(2)]
    target = torch.randn(128, 12, device=DEVICE)
    for model, x in zip((reference, agent), inputs):
        # An independent readout target prevents zero-gradient symmetry at theta=0.
        (model.actor(x) * target).mean().backward()
    torch.testing.assert_close(inputs[0].grad, inputs[1].grad, atol=2e-7, rtol=2e-5)
    ref_parameters = dict(reference.named_parameters())
    for name, p in agent.named_parameters():
        if name in ref_parameters:
            ref_gradient = ref_parameters[name].grad
            if ref_gradient is None:
                assert p.grad is None
            else:
                torch.testing.assert_close(p.grad, ref_gradient, atol=3e-7, rtol=3e-5)
        else:
            assert name in coefficient_parameters(agent)
            assert torch.isfinite(p.grad).all()
            assert (p.grad.abs().sum(0) > 0).all(), name


def test_learned_host_refresh_likelihood_and_permanent_buffer_staging():
    agent = make_agent(candidate)
    mirror = candidate.ResidualHostMirror(agent.actor, 16)
    rng = np.random.default_rng(7)
    observations = rng.normal(size=(16, 17)).astype(np.float32)
    before = mirror(observations).copy()
    with torch.no_grad():
        for p in coefficient_parameters(agent).values():
            p.normal_(std=.3)
        agent.actor.first[0].gate.weight.mul_(1.1)
        agent.actor.second[0].up.weight.mul_(.9)
        agent.actor.readout_gain.mul_(1.2)
    np.testing.assert_array_equal(mirror(observations), before)
    mirror.refresh()
    output = mirror(observations)
    output_address = output.ctypes.data
    assert not np.allclose(output, before)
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
                host_a, host_b = (torch.nn.functional.softplus(torch.as_tensor(logits.copy(), device=DEVICE)) + 1).chunk(2, -1)
                a, b = (torch.nn.functional.softplus(expected) + 1).chunk(2, -1)
                exact_kl = kl_divergence(Beta(host_a.double(), host_b.double()), Beta(a.double(), b.double())).sum(-1)
            np.testing.assert_allclose(logits, expected.cpu().numpy(), atol=3e-5, rtol=3e-4)
            assert exact_kl.abs().max() < 1e-8
            native, physical = sampler(logits, rng)
            np.testing.assert_allclose(physical, -1 + 2 * native, atol=0, rtol=0)
            with torch.no_grad():
                actions = torch.as_tensor(native.copy(), device=DEVICE)
                torch.testing.assert_close(agent.action_logprob(host_a, host_b, actions), agent.action_logprob(a, b, actions), atol=2e-4, rtol=2e-4)
            expected_observations.append(obs.copy())
            expected_native.append(native.copy())
            transfer.push(step, np.zeros(16, np.float32), np.zeros(16, bool), np.zeros(16, bool), observations=obs, native_actions=native)
            obs.fill(99)
            sampler(mirror(observations), rng)
        uploaded = transfer.upload()
        torch.testing.assert_close(uploaded.fields["observations"], torch.as_tensor(np.stack(expected_observations), device=DEVICE), atol=0, rtol=0)
        torch.testing.assert_close(uploaded.fields["native_actions"], torch.as_tensor(np.stack(expected_native), device=DEVICE), atol=0, rtol=0)
    finally:
        transfer.close()


def test_compiled_ppo_backward_optimizer_and_retraction():
    agent = make_agent(candidate)
    args = candidate.Args()
    optimizer = candidate.make_optimizer(agent, args)
    observations = torch.randn(128, 17, device=DEVICE)
    native = torch.rand(128, 6, device=DEVICE) * .98 + .01
    with torch.no_grad():
        alpha, beta, values = agent.get_policy_and_value(observations)
        old_logprob = agent.action_logprob(alpha, beta, native)
        advantages = torch.randn(128, device=DEVICE)
        returns = values.flatten() + advantages
        values = values.flatten().clone()

    def loss_fn():
        return candidate.ppo_loss(agent, observations, native, old_logprob, advantages, returns, values, args)

    eager_loss, eager_metrics = loss_fn()
    eager_loss.backward()
    eager_gradients = {name: p.grad.clone() for name, p in agent.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    compiled_loss = torch.compile(loss_fn, fullgraph=True, mode="reduce-overhead")
    retract = torch.compile(agent.normalize_matrices, fullgraph=True, options={"triton.cudagraphs": False})
    initial_coefficients = {name: p.detach().clone() for name, p in coefficient_parameters(agent).items()}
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
        for name, p in agent.named_parameters():
            assert torch.isfinite(p.grad).all(), name
            if update == 0:
                torch.testing.assert_close(p.grad, eager_gradients[name], atol=3e-5, rtol=3e-3)
        for trunk in (agent.actor, agent.critic):
            nn.utils.clip_grad_norm_(trunk.parameters(), args.max_grad_norm, foreach=True)
        optimizer.step()
        before_retraction = {name: p.detach().clone() for name, p in agent.named_parameters() if "activation.coefficients" in name or name.endswith("bias") or name.endswith("readout_gain")}
        retract()
        assert_geometry(agent)
        for name, value in before_retraction.items():
            torch.testing.assert_close(dict(agent.named_parameters())[name], value, atol=0, rtol=0)
    for name, p in coefficient_parameters(agent).items():
        assert (p - initial_coefficients[name]).abs().sum() > 0
        assert torch.isfinite(optimizer.state[p]["exp_avg"]).all()
        assert torch.isfinite(optimizer.state[p]["exp_avg_sq"]).all()


def test_frozen_correction_compiled_updates_and_adam_match_control():
    reference = make_agent(control)
    agent = make_agent(candidate, learn_dct=False)
    args = candidate.Args(learn_dct=False)
    reference_args = control.Args(norm_adv=False, clip_vloss=False, clip_coef_upper=.2)
    optimizer = candidate.make_optimizer(agent, args)
    reference_optimizer = torch.optim.Adam(reference.parameters(), lr=.0024, eps=1e-5, fused=True)
    observations = torch.randn(128, 17, device=DEVICE)
    native = torch.rand(128, 6, device=DEVICE) * .98 + .01
    with torch.no_grad():
        a, b, values = reference.get_policy_and_value(observations)
        old_logprob = reference.action_logprob(a, b, native)
        advantages = torch.randn(128, device=DEVICE)
        returns = values.flatten() + advantages
        values = values.flatten().clone()

    def reference_loss():
        return control.ppo_loss(reference, observations, native, old_logprob, advantages, returns, values, reference_args)[0]

    def candidate_loss():
        return candidate.ppo_loss(agent, observations, native, old_logprob, advantages, returns, values, args)[0]

    losses = [torch.compile(fn, fullgraph=True, mode="reduce-overhead") for fn in (reference_loss, candidate_loss)]
    for _ in range(2):
        for model, opt, loss_fn in zip((reference, agent), (reference_optimizer, optimizer), losses):
            torch.compiler.cudagraph_mark_step_begin()
            opt.zero_grad(set_to_none=True)
            loss_fn().backward()
            for trunk in (model.actor, model.critic):
                nn.utils.clip_grad_norm_(trunk.parameters(), .5, foreach=True)
            opt.step()
            model.normalize_matrices()
        parameters = dict(agent.named_parameters())
        for name, p in reference.named_parameters():
            matched = parameters[name]
            torch.testing.assert_close(matched, p, atol=5e-7, rtol=3e-6)
            for key, value in reference_optimizer.state[p].items():
                torch.testing.assert_close(optimizer.state[matched][key], value, atol=3e-7, rtol=3e-5)
        for p in coefficient_parameters(agent).values():
            assert not p.requires_grad
            assert p.grad is None
            assert p not in optimizer.state
            assert torch.count_nonzero(p) == 0
