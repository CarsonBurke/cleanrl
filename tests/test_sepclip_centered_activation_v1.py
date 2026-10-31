"""Contracts of the Eq. 9 SiTU-GLU shift: function, gradients, mirror and control parity."""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.nn import functional as F

from cleanrl import ppo_continuous_action_sepclip_centered_activation_v1 as centered
from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control
from cleanrl.shared.host_actor import situ_glu
from cleanrl.shared.host_graph import make_host_mirror
from cleanrl.shared.rollout_graph import graph_compile

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

OBS_DIM, ACT_DIM, NUM_ENVS = 17, 6, 16
DEVICE = torch.device("cuda")


def envs():
    return SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float64),
        single_action_space=gym.spaces.Box(-1.0, 1.0, (ACT_DIM,), np.float32),
    )


def agent_pair(seed=1):
    torch.manual_seed(seed)
    variant = centered.Agent(envs()).to(DEVICE)
    torch.manual_seed(seed)
    reference = control.Agent(envs()).to(DEVICE)
    return variant, reference


def observations(rows=NUM_ENVS, seed=2):
    return np.random.default_rng(seed).normal(size=(rows, OBS_DIM)).astype(np.float32)


def biased_weights(agent, seed=3):
    """Align gate with up so that both stages carry a real across-neuron mean."""
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    with torch.no_grad():
        for parameter in agent.parameters():
            parameter.add_(0.05 * torch.randn(parameter.shape, device=DEVICE, generator=generator))
        for stage in (agent.actor.first[0], agent.actor.second[0], agent.critic.first[0], agent.critic.second[0]):
            stage.gate.weight.copy_(0.5 * (stage.gate.weight + stage.up.weight))
            stage.up.weight.copy_(stage.gate.weight)
    agent.normalize_matrices()


@pytest.fixture(autouse=True)
def seeded():
    torch.manual_seed(0)


def test_shift_matches_equation_nine_per_sample_not_per_batch():
    branch = centered.CenteredSiTUGLUBranch(5, 64).to(DEVICE).double()
    inputs = torch.randn(9, 5, device=DEVICE, dtype=torch.float64)
    activation = situ_glu(branch.gate(inputs), branch.up(inputs))
    expected = (activation - activation.mean(dim=1, keepdim=True)) @ branch.down.weight.T
    assert torch.allclose(branch(inputs), expected, atol=1e-12)

    # Hand-computed row: [1, 2, 6] -> [-2, -1, 3]; the other row must not matter.
    branch.activation = lambda x: x
    branch.down = torch.nn.Identity()
    values = torch.tensor([[1.0, 2.0, 6.0], [100.0, 300.0, 800.0]], device=DEVICE)
    assert branch(values)[0].tolist() == [-2.0, -1.0, 3.0]
    assert branch(values[:1])[0].tolist() == [-2.0, -1.0, 3.0]
    assert torch.allclose(branch(values).sum(dim=1), torch.zeros(2, device=DEVICE))


def test_branch_gradients_match_finite_differences_and_analytic_form():
    branch = centered.CenteredSiTUGLUBranch(5, 7).to(DEVICE).double()
    inputs = torch.randn(4, 5, device=DEVICE, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(branch, (inputs,), eps=1e-6, atol=1e-5)

    def of_gate(gate_weight):
        gate = inputs.detach() @ gate_weight.T
        activation = situ_glu(gate, branch.up(inputs.detach()))
        return (activation - activation.mean(dim=1, keepdim=True)) @ branch.down.weight.T

    assert torch.autograd.gradcheck(of_gate, (branch.gate.weight.detach().requires_grad_(),), eps=1e-6, atol=1e-5)

    # The shift projects cotangents: d(c^T down(P a))/da = P down^T c, not down^T c.
    cotangent = torch.randn(4, 7, device=DEVICE, dtype=torch.float64)
    activation = branch.activation(inputs.detach()).detach().requires_grad_()
    shifted = (activation - activation.mean(dim=1, keepdim=True)) @ branch.down.weight.T
    gradient, = torch.autograd.grad((shifted * cotangent).sum(), activation)
    raw = cotangent @ branch.down.weight
    assert torch.allclose(gradient, raw - raw.mean(dim=1, keepdim=True))
    assert (gradient - raw).abs().max() > 1e-3
    branch.zero_grad()
    (branch(inputs.detach()) * cotangent).sum().backward()
    assert branch.down.weight.grad.sum(dim=1).abs().max() < 1e-10


def test_reparameterized_down_matrix_has_identical_value_and_gate_gradients():
    branch = centered.CenteredSiTUGLUBranch(5, 7).to(DEVICE).double()
    inputs = torch.randn(11, 5, device=DEVICE, dtype=torch.float64)
    weight = branch.down.weight
    projected = weight - weight.mean(dim=1, keepdim=True)
    direct = branch(inputs)
    assert torch.allclose(direct, branch.activation(inputs) @ projected.T, atol=1e-12)
    first, = torch.autograd.grad(direct.square().sum(), branch.gate.weight, retain_graph=True)
    second, = torch.autograd.grad((branch.activation(inputs) @ projected.T).square().sum(), branch.gate.weight)
    assert torch.allclose(first, second, atol=1e-10)


def test_compiled_actor_and_fused_mirror_are_the_same_function_through_updates():
    variant, reference = agent_pair()
    biased_weights(variant)
    reference.load_state_dict(variant.state_dict())
    obs = observations()
    tensor = torch.from_numpy(obs).to(DEVICE)
    compiled = torch.compile(variant.actor, fullgraph=True, dynamic=False)
    mirror = centered.ResidualHostMirror(variant.actor, NUM_ENVS)
    assert mirror.first.mirror.fused and mirror.second.mirror.fused
    assert mirror.head.fused
    uncentered = control.ResidualHostMirror(reference.actor, NUM_ENVS)

    def compare(tolerance=5e-5):
        with torch.no_grad():
            device_logits = compiled(tensor).cpu().numpy()
        host_logits = mirror(obs).copy()
        np.testing.assert_allclose(host_logits, device_logits, atol=tolerance, rtol=tolerance)
        return device_logits

    device_logits = compare()
    # Mutation guard: the tolerance must be able to see a mirror that forgot the shift.
    assert np.abs(uncentered(obs) - device_logits).max() > 200 * 5e-5

    optimizer = torch.optim.Adam(variant.parameters(), lr=1e-3)
    for _ in range(3):
        optimizer.zero_grad()
        variant.actor(tensor).square().sum().backward()
        optimizer.step()
        variant.normalize_matrices()
        stale = mirror(obs).copy()
        with torch.no_grad():
            assert np.abs(stale - variant.actor(tensor).cpu().numpy()).max() > 1e-3
        mirror.refresh()
        compare()


def test_uncentered_mirror_cannot_be_built_silently_from_the_centered_branch():
    variant, _ = agent_pair()
    with pytest.raises((TypeError, ValueError)):
        make_host_mirror(variant.actor.first, NUM_ENVS)


def test_compiled_loss_gradients_match_eager_and_reach_every_parameter():
    variant, _ = agent_pair()
    biased_weights(variant)
    args = SimpleNamespace(clip_coef=0.2, clip_coef_upper=0.2, norm_adv=False, clip_vloss=False, ent_coef=0.0, vf_coef=0.5)
    rows = 256
    obs = torch.from_numpy(observations(rows)).to(DEVICE)
    with torch.no_grad():
        alpha, beta, values = variant.get_policy_and_value(obs)
        native = torch.distributions.Beta(alpha, beta).sample()
        logprobs = variant.action_logprob(alpha, beta, native)
    advantages, returns = torch.randn(rows, device=DEVICE), torch.randn(rows, device=DEVICE)

    def loss(*inputs):
        return centered.ppo_loss(variant, *inputs, args)[0]

    inputs = (obs, native, logprobs + 0.05, advantages, returns, values.flatten())

    def gradients(function):
        variant.zero_grad()
        function(*inputs).backward()
        return {name: parameter.grad.clone() for name, parameter in variant.named_parameters()}

    eager = gradients(loss)
    production = torch.compile(loss, mode="reduce-overhead", fullgraph=True, dynamic=False)

    def marked(*arguments):
        torch.compiler.cudagraph_mark_step_begin()
        return production(*arguments)

    gradients(marked)
    compiled = gradients(marked)
    for name, gradient in eager.items():
        assert gradient.abs().max() > 0, name
        assert torch.allclose(gradient, compiled[name], rtol=5e-3, atol=1e-4), name
        if name.endswith("down.weight"):
            assert gradient.sum(dim=1).abs().max() < 2e-4 * max(gradient.abs().max().item(), 1.0), name


def test_control_parity_of_initial_weights_and_seeded_streams():
    variant, reference = agent_pair()
    variant_state, reference_state = variant.state_dict(), reference.state_dict()
    assert list(variant_state) == list(reference_state)
    for name in variant_state:
        assert torch.equal(variant_state[name], reference_state[name]), name

    before = {name: value.clone() for name, value in variant_state.items()}
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    mirror = centered.ResidualHostMirror(variant.actor, NUM_ENVS)
    mirror.refresh()
    assert torch.equal(cpu_rng, torch.get_rng_state())
    assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
    assert list(variant.state_dict()) == list(before)
    for name, value in variant.state_dict().items():
        assert torch.equal(value, before[name]), name
    # The shadow matrices stay outside everything the optimizer sees.
    assert not any(parameter is mirror.first.target or parameter is mirror.second.target
                   for parameter in variant.parameters())


def test_defaults_match_the_frozen_control():
    variant, reference = vars(centered.Args()), vars(control.Args())
    variant.pop("exp_name"), reference.pop("exp_name")
    assert variant == reference


def test_bias_statistics_compile_with_the_production_options():
    variant, _ = agent_pair()
    obs = torch.from_numpy(observations(512)).to(DEVICE)
    compiled = graph_compile(centered.activation_bias_statistics)
    with torch.no_grad():
        assert torch.allclose(compiled(variant.actor, obs), centered.activation_bias_statistics(variant.actor, obs),
                              rtol=1e-3, atol=1e-4)


def test_bias_statistics_report_uncentered_activation_of_the_real_forward():
    variant, _ = agent_pair()
    biased_weights(variant)
    obs = torch.from_numpy(observations(512)).to(DEVICE)
    trunk = variant.actor
    with torch.no_grad():
        statistics = dict(zip(centered.BIAS_METRICS, centered.activation_bias_statistics(trunk, obs)))
        activation = situ_glu(trunk.first[0].gate(obs), trunk.first[0].up(obs))
        sample_mean = activation.mean(dim=1)
        assert torch.isclose(statistics["first_mean"], sample_mean.mean())
        assert torch.isclose(statistics["first_energy"], sample_mean.square().mean() / activation.square().mean())
        # Gate and up were aligned, so bias exceeds the i.i.d. floor by construction.
        assert statistics["first_mean"] > 0.1
        assert statistics["first_energy"] > 3.0 / activation.shape[1]
        weight = trunk.first[0].down.weight
        effective = weight - weight.mean(dim=1, keepdim=True)
        assert torch.isclose(statistics["first_down_dc"], 1.0 - effective.square().sum() / weight.square().sum(), atol=1e-5)
        h = F.normalize(trunk.first(obs), p=2, dim=-1)
        stream = 8.0 * F.normalize(h + F.normalize(trunk.second(8.0 * h), p=2, dim=-1), p=2, dim=-1)
        assert torch.isclose(statistics["stream_mean"], stream.mean())
        second = situ_glu(trunk.second[0].gate(8.0 * h), trunk.second[0].up(8.0 * h))
        assert torch.isclose(statistics["second_mean"], second.mean())
        assert torch.isclose(statistics["second_energy"], second.mean(dim=1).square().mean() / second.square().mean())
        weight = trunk.second[0].down.weight
        effective = weight - weight.mean(dim=1, keepdim=True)
        assert torch.isclose(statistics["second_down_dc"], 1.0 - effective.square().sum() / weight.square().sum(), atol=1e-5)
        for stage, values in (("first", activation), ("second", second)):
            shifted = values - values.mean(dim=1, keepdim=True)
            assert torch.isclose(statistics[f"{stage}_sharpness"],
                                 torch.linalg.eigvalsh(values.T @ values / values.shape[0])[-1], rtol=1e-4)
            assert torch.isclose(statistics[f"{stage}_sharpness_centered"],
                                 torch.linalg.eigvalsh(shifted.T @ shifted / values.shape[0])[-1], rtol=1e-4)
            assert statistics[f"{stage}_sharpness_centered"] < statistics[f"{stage}_sharpness"]
