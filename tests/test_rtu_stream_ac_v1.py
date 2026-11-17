"""Contract tests for true-streaming stream AC(lambda)-RTU (docs/rtu-streaming-design-20261101.md).

The reference below is written independently of the implementation: complex128 recurrence, autograd
for everything that is not an RTRL trace, and Farr Alg. 2 spelled out line by line.
"""

import copy
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cleanrl.ppo_continuous_action_rtu_stream_ac_v1 import (
    Args, RTUNetwork, StreamActorCritic, layer_norm, layer_norm_vjp, mask_velocities, obgd_step,
)
from cleanrl.ppo_continuous_action_sepclip_rtu_rtrl_v4 import VelocityMask

OBS, ACT = 5, 2
DTYPE = torch.float64


def make_args(**overrides):
    values = dict(seed=3, rtu_units=4, rtu_input_dim=3, mlp_width=6, sparsity=0.0)
    values.update(overrides)
    return Args(**values)


def make_model(**overrides):
    return StreamActorCritic(OBS, ACT, make_args(**overrides), dtype=DTYPE)


def stage(model, transition=None, next_obs=None, noise=None, reward=0.0, terminated=0.0, done=0.0):
    zeros = torch.zeros(OBS, dtype=DTYPE)
    model.inputs.data[:OBS] = zeros if transition is None else transition
    model.inputs.data[OBS:2 * OBS] = zeros if next_obs is None else next_obs
    model.inputs.data[2 * OBS:2 * OBS + ACT] = torch.zeros(ACT, dtype=DTYPE) if noise is None else noise
    model.inputs.data[-3:] = torch.tensor([reward, terminated, done], dtype=DTYPE)


def observations(count, seed=0):
    return torch.randn(count, OBS, dtype=DTYPE, generator=torch.Generator().manual_seed(seed))


def noises(count, seed=1):
    return torch.randn(count, ACT, dtype=DTYPE, generator=torch.Generator().manual_seed(seed))


def blocks(network, theta):
    return {name: theta[start:end].view(shape) for name, start, end, shape in network.slices}


def reference_encode(p, obs):
    t = F.layer_norm(p["enc1_w"] @ obs + p["enc1_b"], (p["enc1_b"].shape[0],), eps=1e-5).tanh()
    return F.layer_norm(p["enc2_w"] @ t + p["enc2_b"], (p["enc2_b"].shape[0],), eps=1e-5).tanh()


def reference_head(p, h):
    state = torch.cat((h.real, h.imag))
    t = F.layer_norm(p["head_w"] @ state + p["head_b"], (p["head_b"].shape[0],), eps=1e-5).tanh()
    return p["out_w"] @ t + p["out_b"]


def eigenvalue(p):
    return torch.polar((-p["nu_log"].exp()).exp(), p["omega_log"].exp())


def complex_w(p):
    return torch.complex(p["w_re"], p["w_im"])


def reference_scan(p, sequence, previous=None):
    """Eq. 5 unrolled, differentiable in every parameter."""
    h = torch.zeros(p["nu_log"].shape, dtype=torch.complex128) if previous is None else previous
    for obs in sequence:
        h = eigenvalue(p) * h + complex_w(p).to(torch.complex128) @ reference_encode(p, obs).to(torch.complex128)
    return h


def theta_dict(network, theta=None):
    return {key: value.clone() for key, value in blocks(network, network.theta if theta is None else theta).items()}


def trainable(p):
    return {key: value.detach().clone().requires_grad_(True) for key, value in p.items()}


class ReferenceNetwork:
    """One network's Alg. 2 state, in complex form; S is an independent complex RTRL recursion."""

    def __init__(self, network, keep=1.0):
        self.p = theta_dict(network)
        self.names = [name for name, *_ in network.slices]
        self.keep = keep
        n, d = network.units, network.input_dim
        self.h = torch.zeros(n, dtype=torch.complex128)
        self.q = torch.zeros(n, d, dtype=torch.complex128)
        self.n = torch.zeros(n, dtype=torch.complex128)
        self.o = torch.zeros(n, dtype=torch.complex128)
        self.z = {name: torch.zeros_like(value) for name, value in self.p.items()}

    def advance(self, obs):
        lam = eigenvalue(self.p)
        x = reference_encode(self.p, obs).to(torch.complex128)
        previous = lam * self.h
        self.q = self.keep * lam[:, None] * self.q + x
        self.n = self.keep * lam * self.n - self.p["nu_log"].exp() * previous
        self.o = self.keep * lam * self.o + 1j * self.p["omega_log"].exp() * previous
        self.previous = self.h
        self.h = previous + complex_w(self.p) @ x
        self.obs = obs

    def output(self):
        return reference_head(self.p, self.h)

    def peek(self, obs):
        return reference_head(self.p, reference_scan(self.p, [obs], self.h))

    def gradient(self, scalar):
        """Autograd for head and encoder with h_{t-1} constant, RTRL for psi; scalar(p, h) is differentiated."""
        p = trainable(self.p)
        h = eigenvalue({k: v.detach() for k, v in p.items()}) * self.previous + complex_w(
            {k: v.detach() for k, v in p.items()}) @ reference_encode(p, self.obs).to(torch.complex128)
        leaf = torch.complex(h.real.detach(), h.imag.detach()).requires_grad_(True)
        grads = torch.autograd.grad(scalar(p, leaf), [p[k] for k in self.names if k != "unused"] + [leaf],
                                    allow_unused=True, retain_graph=True)
        result = {k: (torch.zeros_like(p[k]) if g is None else g) for k, g in zip(self.names, grads[:-1])}
        d_h = grads[-1]  # Conjugate-gradient convention: real part dRe, imaginary part dIm.
        g_re, g_im = d_h.real, d_h.imag
        result["w_re"] = g_re[:, None] * self.q.real + g_im[:, None] * self.q.imag
        result["w_im"] = -g_re[:, None] * self.q.imag + g_im[:, None] * self.q.real
        result["nu_log"] = g_re * self.n.real + g_im * self.n.imag
        result["omega_log"] = g_re * self.o.real + g_im * self.o.imag
        # Encoder credit: differentiate through x with the one-step Jacobian W.
        p_enc = trainable(self.p)
        h_enc = (eigenvalue(self.p) * self.previous
                 + complex_w(self.p) @ reference_encode(p_enc, self.obs).to(torch.complex128))
        inner = (g_re * h_enc.real + g_im * h_enc.imag).sum()
        for name in ("enc1_w", "enc1_b", "enc2_w", "enc2_b"):
            result[name] = torch.autograd.grad(inner, p_enc[name], retain_graph=True)[0]
        return result

    def update(self, gradient, delta, discount, alpha, kappa):
        l1 = 0.0
        for name in self.names:
            self.z[name] = discount * self.z[name] + gradient[name]
            l1 = l1 + self.z[name].abs().sum()
        effective = alpha * kappa * max(abs(delta), 1.0) * l1
        size = min(alpha / effective, alpha)
        for name in self.names:
            self.p[name] = self.p[name] + size * delta * self.z[name]
        return size


def actor_scalar(action):
    def scalar(p, h):
        mean, std = reference_head(p, h), p["log_std"].exp()
        return torch.distributions.Normal(mean, std).log_prob(action).sum()
    return scalar


def critic_scalar(p, h):
    return reference_head(p, h).sum()


def assert_network_matches(network, reference, tolerance=1e-10):
    for name, value in blocks(network, network.theta).items():
        torch.testing.assert_close(value, reference.p[name], atol=tolerance, rtol=tolerance, msg=f"theta {name}")
    for name, value in blocks(network, network.z).items():
        torch.testing.assert_close(value, reference.z[name], atol=tolerance, rtol=tolerance, msg=f"z {name}")


# 1. Algorithm order -------------------------------------------------------------------------------
def test_two_step_episode_matches_algorithm_2():
    args = make_args()
    model = StreamActorCritic(OBS, ACT, args, dtype=DTYPE)
    actor, critic = ReferenceNetwork(model.actor), ReferenceNetwork(model.critic)
    obs, noise = observations(3), noises(2)
    rewards = [0.7, -1.3]
    discount = args.gamma * args.trace_lambda

    stage(model, next_obs=obs[0], noise=noise[0])
    model.act()
    for t in range(2):
        # Advance on S_t, sample A_t under theta_t.
        actor.advance(obs[t])
        critic.advance(obs[t])
        mean, std = actor.output(), actor.p["log_std"].exp()
        action = mean + std * noise[t]
        torch.testing.assert_close(model.action.data, action, atol=1e-11, rtol=1e-11)
        # delta under w_t, peek from h_t on S_{t+1}.
        delta = (rewards[t] + args.gamma * critic.peek(obs[t + 1]) - critic.output()).item()
        # Gradients at theta_t.
        g_pi = actor.gradient(actor_scalar(action.detach()))
        g_pi["log_std"] = g_pi["log_std"] + args.ent_coef * math.copysign(1.0, delta)
        g_v = critic.gradient(critic_scalar)
        # Traces and steps; both networks use the same delta.
        actor.update(g_pi, delta, discount, args.alpha_pi, args.kappa_pi)
        critic.update(g_v, delta, discount, args.alpha_v, args.kappa_v)

        stage(model, transition=obs[t + 1], next_obs=obs[t + 1], noise=noise[(t + 1) % 2], reward=rewards[t])
        model.update()
        assert model.delta.item() == pytest.approx(delta, abs=1e-11)
        assert_network_matches(model.actor, actor)
        assert_network_matches(model.critic, critic)
        if t == 0:
            model.act()


def test_act_commits_state_under_the_parameters_the_update_produced():
    """The next step's h uses theta_{t+1}: h_{t+1} = Lambda(t+1) h_t + W(t+1) x(t+1), with the old h kept."""
    model = make_model()
    obs, noise = observations(2), noises(2)
    stage(model, next_obs=obs[0], noise=noise[0])
    model.act()
    previous = torch.complex(model.critic.h_re.data, model.critic.h_im.data).clone()
    stage(model, transition=obs[1], next_obs=obs[1], noise=noise[1], reward=2.0)
    model.update()
    p = theta_dict(model.critic)
    expected = eigenvalue(p) * previous + complex_w(p) @ reference_encode(p, obs[1]).to(torch.complex128)
    model.act()
    torch.testing.assert_close(torch.complex(model.critic.h_re.data, model.critic.h_im.data), expected)


# 2. ObGD ------------------------------------------------------------------------------------------
def obgd_case(z_value, delta, alpha=1.0, kappa=2.0):
    theta, z = torch.zeros(3, dtype=DTYPE), torch.zeros(3, dtype=DTYPE)
    gradient = torch.tensor(z_value, dtype=DTYPE)
    effective, size, step = obgd_step(theta, z, gradient, torch.tensor(delta, dtype=DTYPE), 0.5, alpha, kappa)
    return theta, effective.item(), size.item(), step.item()


def test_obgd_unclipped_branch_keeps_alpha():
    theta, effective, size, _ = obgd_case([0.05, -0.05, 0.1], 0.5, alpha=1.0, kappa=2.0)
    assert effective == pytest.approx(1.0 * 2.0 * 1.0 * 0.2)  # delta_bar is max(|delta|, 1) = 1.
    assert size == pytest.approx(1.0)
    torch.testing.assert_close(theta, torch.tensor([0.025, -0.025, 0.05], dtype=DTYPE))


def test_obgd_clipped_branch_divides_by_m_using_l1_not_l2():
    theta, effective, size, _ = obgd_case([3.0, -4.0, 0.0], 2.0, alpha=1.0, kappa=2.0)
    assert effective == pytest.approx(2.0 * 2.0 * 7.0)  # L1 = 7; L2 would be 5.
    assert size == pytest.approx(1.0 / 28.0)
    torch.testing.assert_close(theta, torch.tensor([3.0, -4.0, 0.0], dtype=DTYPE) * 2.0 / 28.0)


def test_obgd_small_alpha_uses_min_of_alpha_over_m_and_alpha():
    _, effective, size, _ = obgd_case([0.1, 0.0, 0.0], 1.0, alpha=0.5, kappa=2.0)
    assert effective == pytest.approx(0.1)
    assert size == pytest.approx(0.5)


@pytest.mark.parametrize("kappa", [1.0, 1.5, 3.0])
def test_obgd_l1_step_never_exceeds_one_over_kappa(kappa):
    generator = torch.Generator().manual_seed(0)
    for _ in range(300):
        theta, z = torch.zeros(50, dtype=DTYPE), torch.zeros(50, dtype=DTYPE)
        scale = 10.0 ** torch.empty(1).uniform_(-4, 4, generator=generator).item()
        gradient = scale * torch.randn(50, dtype=DTYPE, generator=generator)
        delta = (10.0 ** torch.empty(1).uniform_(-3, 3, generator=generator)).to(DTYPE) * torch.randn(
            1, dtype=DTYPE, generator=generator)
        _, _, step = obgd_step(theta, z, gradient, delta[0], 0.0, 1.0, kappa)
        assert theta.abs().sum().item() <= 1.0 / kappa + 1e-9
        assert step.item() == pytest.approx(theta.abs().sum().item())


# 3. Eligibility trace -----------------------------------------------------------------------------
def test_trace_recursion_matches_hand_values():
    theta, z = torch.zeros(1, dtype=DTYPE), torch.zeros(1, dtype=DTYPE)
    for gradient in (1.0, 2.0, -1.0):
        obgd_step(theta, z, torch.tensor([gradient], dtype=DTYPE), torch.tensor(0.0, dtype=DTYPE), 0.5, 1.0, 1.0)
    assert z.item() == pytest.approx(0.25 * 1.0 + 0.5 * 2.0 - 1.0)


def test_lambda_zero_reduces_to_one_step_gradient():
    model = make_model(trace_lambda=0.0)
    obs, noise = observations(3), noises(3)
    stage(model, next_obs=obs[0], noise=noise[0])
    model.act()
    stage(model, transition=obs[1], next_obs=obs[1], noise=noise[1], reward=1.0)
    model.step()
    gradient = model.critic.g.data.clone()
    stage(model, transition=obs[2], next_obs=obs[2], noise=noise[2], reward=1.0)
    model.update()
    torch.testing.assert_close(model.critic.z.data, gradient)


def test_small_alpha_total_update_matches_offline_lambda_return():
    """Linear value at frozen w: sum(delta_t z_t) = sum((G^lambda_t - v_t) x_t), exactly."""
    gamma, lam, steps = 0.9, 0.7, 40
    generator = torch.Generator().manual_seed(4)
    features = torch.randn(steps + 1, 6, dtype=DTYPE, generator=generator)
    features[steps] = 0.0  # Terminal.
    rewards = torch.randn(steps, dtype=DTYPE, generator=generator)
    w = torch.randn(6, dtype=DTYPE, generator=generator)
    values = features @ w
    online, z = torch.zeros(6, dtype=DTYPE), torch.zeros(6, dtype=DTYPE)
    for t in range(steps):
        delta = rewards[t] + gamma * values[t + 1] - values[t]
        # alpha/kappa small and M < 1 give a plain alpha * delta * z step, so online/alpha is the sum.
        alpha = 1e-9
        obgd_step(online, z, features[t], delta, gamma * lam, alpha, 1.0)
    online = online / 1e-9
    offline = torch.zeros(6, dtype=DTYPE)
    target = torch.tensor(0.0, dtype=DTYPE)
    for t in reversed(range(steps)):
        bootstrap = values[t + 1] if t + 1 < steps else torch.tensor(0.0, dtype=DTYPE)
        target = rewards[t] + gamma * ((1.0 - lam) * bootstrap + lam * target)
        offline += (target - values[t]) * features[t]
    torch.testing.assert_close(online, offline, atol=1e-9, rtol=1e-9)


# 4-6. RTRL and credit -----------------------------------------------------------------------------
def frozen_network(history="rtrl", **overrides):
    return make_model(history=history, **overrides).critic


def test_layer_norm_and_its_vjp_match_autograd():
    y = torch.randn(7, dtype=DTYPE, requires_grad=True)
    cotangent = torch.randn(7, dtype=DTYPE)
    out, centered, scale = layer_norm(y)
    torch.testing.assert_close(out, F.layer_norm(y, (7,), eps=1e-5))
    expected = torch.autograd.grad(out, y, cotangent)[0]
    torch.testing.assert_close(layer_norm_vjp(cotangent, centered.detach(), scale.detach()), expected)


@pytest.mark.parametrize("name", ["w_re", "w_im", "nu_log", "omega_log"])
def test_rtrl_sensitivities_match_finite_differences_through_time(name):
    network = frozen_network()
    sequence = observations(12)
    for obs in sequence:
        network.advance(obs)
    p = theta_dict(network)
    q = torch.complex(network.q_re.data, network.q_im.data)
    n = torch.complex(network.n_re.data, network.n_im.data)
    o = torch.complex(network.o_re.data, network.o_im.data)
    analytic = {"w_re": q, "w_im": 1j * q, "nu_log": n, "omega_log": o}[name]
    epsilon = 1e-6
    for index in np.ndindex(p[name].shape):
        up, down = copy.deepcopy(p), copy.deepcopy(p)
        up[name][index] += epsilon
        down[name][index] -= epsilon
        numeric = (reference_scan(up, sequence) - reference_scan(down, sequence)) / (2 * epsilon)
        unit = index[0]
        assert abs(numeric[unit] - analytic[index]) < 1e-6
        others = torch.cat((numeric[:unit], numeric[unit + 1:]))
        assert others.abs().max() < 1e-7  # Diagonal recurrence: other units do not depend on this entry.


def test_recurrent_credit_equals_full_history_gradient_per_block():
    network = frozen_network()
    sequence = observations(10)
    for obs in sequence:
        out, forward = network.advance(obs)
    network.credit(torch.ones(1, dtype=DTYPE), forward)
    g = blocks(network, network.g)
    p = trainable(theta_dict(network))
    # Encoder fixed: psi is all that may differ from the full-history derivative.
    frozen = {k: (v if k in {"w_re", "w_im", "nu_log", "omega_log"} else v.detach()) for k, v in p.items()}
    h = torch.zeros(network.units, dtype=torch.complex128)
    for obs in sequence:
        x = reference_encode({k: v.detach() for k, v in p.items()}, obs).to(torch.complex128)
        h = eigenvalue(frozen) * h + complex_w(frozen) @ x
    value = reference_head(frozen, h).sum()
    for name in ("w_re", "w_im", "nu_log", "omega_log"):
        torch.testing.assert_close(g[name], torch.autograd.grad(value, p[name], retain_graph=True)[0], rtol=1e-9, atol=1e-10)


def test_head_credit_equals_autograd():
    network = frozen_network()
    for obs in observations(4):
        out, forward = network.advance(obs)
    network.credit(torch.ones(1, dtype=DTYPE), forward)
    g = blocks(network, network.g)
    p = trainable(theta_dict(network))
    h = torch.complex(network.h_re.data, network.h_im.data)
    value = reference_head(p, h).sum()
    for name in ("head_w", "head_b", "out_w", "out_b"):
        torch.testing.assert_close(g[name], torch.autograd.grad(value, p[name], retain_graph=True)[0])


def test_encoder_credit_is_the_one_step_formula_and_differs_from_full_history(capsys):
    network = frozen_network()
    sequence = observations(10)
    for obs in sequence:
        out, forward = network.advance(obs)
    network.credit(torch.ones(1, dtype=DTYPE), forward)
    g = blocks(network, network.g)
    p = trainable(theta_dict(network))
    no_encoder = {k: v.detach() for k, v in p.items()}
    previous = reference_scan(no_encoder, sequence[:-1])
    one_step = eigenvalue(no_encoder) * previous + complex_w(no_encoder) @ reference_encode(p, sequence[-1]).to(torch.complex128)
    head_only = dict(no_encoder)
    one_step_value = reference_head(head_only, one_step).sum()
    full_value = reference_head(head_only, reference_scan(
        {**no_encoder, **{k: p[k] for k in ("enc1_w", "enc1_b", "enc2_w", "enc2_b")}}, sequence)).sum()
    gaps = []
    for name in ("enc1_w", "enc1_b", "enc2_w", "enc2_b"):
        torch.testing.assert_close(g[name], torch.autograd.grad(one_step_value, p[name], retain_graph=True)[0])
        full = torch.autograd.grad(full_value, p[name], retain_graph=True)[0]
        gaps.append(((g[name] - full).norm() / full.norm().clamp(min=1e-30)).item())
    with capsys.disabled():
        print(f"\nencoder one-step vs full-derivative relative gap per block: {[round(gap, 3) for gap in gaps]}")
    assert max(gaps) > 1e-3  # The approximation is real; it must not silently look exact here.


# 7. Resets ----------------------------------------------------------------------------------------
def started_model(steps=3, **overrides):
    model = make_model(**overrides)
    obs, noise = observations(steps + 1), noises(steps + 1)
    stage(model, next_obs=obs[0], noise=noise[0])
    model.act()
    for t in range(steps):
        stage(model, transition=obs[t + 1], next_obs=obs[t + 1], noise=noise[t + 1], reward=0.5)
        model.step()
    return model


def assert_cleared(model):
    for network in (model.actor, model.critic):
        for value in (network.z, network.h_re, network.h_im, *network.sensitivities()):
            assert value.abs().max().item() == 0.0


@pytest.mark.parametrize("terminated", [0.0, 1.0], ids=["truncation", "termination"])
def test_boundary_applies_the_update_then_clears_and_keeps_parameters(terminated):
    model = started_model()
    reference = copy.deepcopy(model)
    final, autoreset, noise = observations(2, seed=9)[0], observations(2, seed=9)[1], noises(1, seed=2)[0]
    expected_delta = (0.5 + (1.0 - terminated) * model.gamma * reference.critic.peek(final)[0] - reference.value[0]).item()
    z_before = model.critic.z.data.clone()
    expected_z = model.discount * z_before + model.critic.g.data
    effective = model.alpha_v * model.kappa_v * max(abs(expected_delta), 1.0) * expected_z.abs().sum()
    expected_theta = model.critic.theta.data + model.alpha_v / max(effective.item(), 1.0) * expected_delta * expected_z
    stage(model, transition=final, next_obs=autoreset, noise=noise, reward=0.5, terminated=terminated, done=1.0)
    model.update()
    assert model.delta.item() == pytest.approx(expected_delta, abs=1e-12)
    torch.testing.assert_close(model.critic.theta.data, expected_theta)
    assert_cleared(model)


def test_truncation_bootstraps_from_final_obs_not_autoreset_obs():
    outcomes = []
    final, autoreset = observations(2, seed=9)
    for transition in (final, autoreset):
        model = started_model()
        stage(model, transition=transition, next_obs=autoreset, reward=0.5, done=1.0)
        model.update()
        outcomes.append(model.delta.item())
    assert outcomes[0] != pytest.approx(outcomes[1], abs=1e-6)
    model = started_model()
    expected = (0.5 + model.gamma * model.critic.peek(final)[0] - model.value[0]).item()
    assert outcomes[0] == pytest.approx(expected, abs=1e-12)


def test_termination_does_not_bootstrap():
    final_a, final_b = observations(2, seed=9)
    outcomes = []
    for transition in (final_a, final_b):
        model = started_model()
        stage(model, transition=transition, reward=0.5, terminated=1.0, done=1.0)
        expected = 0.5 - model.value[0].item()
        model.update()
        outcomes.append(model.delta.item())
        assert outcomes[-1] == pytest.approx(expected, abs=1e-12)
    assert outcomes[0] == outcomes[1]


def test_no_boundary_does_not_clear():
    model = started_model()
    obs = observations(1, seed=5)[0]
    stage(model, transition=obs, next_obs=obs, reward=0.5)
    model.update()
    assert model.critic.h_re.abs().max() > 0
    assert model.critic.z.abs().max() > 0
    assert model.actor.q_re.abs().max() > 0


def test_first_step_after_reset_starts_from_zero():
    model = started_model()
    final, autoreset = observations(2, seed=9)
    noise = noises(1, seed=2)[0]
    stage(model, transition=final, next_obs=autoreset, noise=noise, reward=0.5, done=1.0)
    model.step()
    for network in (model.actor, model.critic):
        p = theta_dict(network)
        x = reference_encode(p, autoreset)
        torch.testing.assert_close(network.h_re.data, p["w_re"] @ x)
        torch.testing.assert_close(network.h_im.data, p["w_im"] @ x)
        torch.testing.assert_close(network.q_re.data, x.expand(network.units, -1))
        assert network.q_im.abs().max() == 0 and network.n_re.abs().max() == 0 and network.o_re.abs().max() == 0


# 8. Peek ------------------------------------------------------------------------------------------
def test_peek_commits_nothing_and_uses_current_weights():
    model = started_model()
    network = model.critic
    before = [value.data.clone() for value in (network.h_re, network.h_im, network.z, network.g, *network.sensitivities())]
    obs = observations(1, seed=7)[0]
    p = theta_dict(network)
    h = torch.complex(network.h_re.data, network.h_im.data)
    expected = reference_head(p, eigenvalue(p) * h + complex_w(p) @ reference_encode(p, obs).to(torch.complex128))
    torch.testing.assert_close(network.peek(obs), expected)
    for stored, value in zip(before, (network.h_re, network.h_im, network.z, network.g, *network.sensitivities())):
        assert torch.equal(stored, value.data)


# 9. Control ---------------------------------------------------------------------------------------
def test_rtrl_and_onestep_share_init_and_action_stream_until_first_differing_update():
    rtrl, onestep = make_model(history="rtrl"), make_model(history="onestep")
    assert torch.equal(rtrl.actor.theta.data, onestep.actor.theta.data)
    assert torch.equal(rtrl.critic.theta.data, onestep.critic.theta.data)
    obs, noise = observations(4), noises(4)
    for model in (rtrl, onestep):
        stage(model, next_obs=obs[0], noise=noise[0])
        model.act()
    assert torch.equal(rtrl.action.data, onestep.action.data)
    for model in (rtrl, onestep):
        stage(model, transition=obs[1], next_obs=obs[1], noise=noise[1], reward=1.0)
        model.step()
    # S_1 = I_1 in both; the first update matches, so A_2 matches, S_2 is the first difference.
    assert torch.equal(rtrl.actor.theta.data, onestep.actor.theta.data)
    assert torch.equal(rtrl.action.data, onestep.action.data)
    assert not torch.equal(rtrl.critic.g.data, onestep.critic.g.data)
    for model in (rtrl, onestep):
        stage(model, transition=obs[2], next_obs=obs[2], noise=noise[2], reward=1.0)
        model.step()
    assert not torch.equal(rtrl.action.data, onestep.action.data)


def test_onestep_sensitivity_is_the_instantaneous_jacobian():
    network = frozen_network(history="onestep")
    sequence = observations(5)
    for obs in sequence[:-1]:
        network.advance(obs)
    p = theta_dict(network)
    lam = eigenvalue(p)
    previous = lam * torch.complex(network.h_re.data, network.h_im.data)
    network.advance(sequence[-1])
    x = reference_encode(p, sequence[-1])
    torch.testing.assert_close(network.q_re.data, x.expand(network.units, -1))
    assert network.q_im.abs().max() == 0
    nu, omega = p["nu_log"].exp(), p["omega_log"].exp()
    torch.testing.assert_close(torch.complex(network.n_re.data, network.n_im.data), -nu * previous)
    torch.testing.assert_close(torch.complex(network.o_re.data, network.o_im.data), 1j * omega * previous)


# 10. Entropy sign ---------------------------------------------------------------------------------
def test_entropy_sign_enters_only_the_policy_log_std_trace():
    results = {}
    for reward in (1000.0, -1000.0):
        model = started_model()
        g_pi, g_v = model.actor.g.data.clone(), model.critic.g.data.clone()
        stage(model, reward=reward)
        model.update()
        results[reward] = (model.actor.g.data - g_pi, model.critic.g.data - g_v)
    start = model.log_std_start
    for reward, sign in ((1000.0, 1.0), (-1000.0, -1.0)):
        change_pi, change_v = results[reward]
        assert change_pi[:start].abs().max() == 0
        torch.testing.assert_close(change_pi[start:], torch.full((ACT,), sign * model.ent_coef, dtype=DTYPE))
        assert change_v.abs().max() == 0


# 11. Staleness ------------------------------------------------------------------------------------
def test_staleness_metric_is_zero_at_frozen_psi():
    model = make_model()
    sequence = observations(20)
    for obs in sequence:
        model.critic.advance(obs)
    state = model.critic.h_re.data.clone()
    assert model.staleness(model.critic, list(sequence)) < 1e-12
    torch.testing.assert_close(model.critic.h_re.data, state)  # The replay restores committed state.


def test_staleness_metric_detects_parameter_drift():
    model = make_model()
    sequence = observations(20)
    for index, obs in enumerate(sequence):
        model.critic.advance(obs)
        if index == 10:
            model.critic.theta.data.add_(0.01 * torch.ones_like(model.critic.theta.data))
    assert model.staleness(model.critic, list(sequence)) > 1e-4


# 12. Masking --------------------------------------------------------------------------------------
def test_masking_matches_v4_velocity_mask_across_resets():
    position_dims = 2
    generator = np.random.default_rng(0)
    mask = VelocityMask(position_dims, differences=False)
    for done in (False, True, False, True):
        final = generator.standard_normal((1, OBS), dtype=np.float32)
        autoreset = generator.standard_normal((1, OBS), dtype=np.float32) if done else final
        expected_next, expected_transition = autoreset.copy(), final.copy()
        if not done:
            expected_next = expected_transition
        mask.step(expected_next, expected_transition, np.array([done]))
        next_obs, transition = autoreset.copy(), final.copy()
        mask_velocities(next_obs, transition, position_dims)
        np.testing.assert_array_equal(next_obs, expected_next)
        np.testing.assert_array_equal(transition, expected_transition)


# Real environment boundary and backend parity -----------------------------------------------------
def test_native_env_truncation_supplies_a_distinct_final_observation():
    from cleanrl.shared.mujoco_env import make_mujoco_vector_env
    from cleanrl.shared.vector_norm import VectorObsNorm
    envs = make_mujoco_vector_env("HalfCheetah-v4", 1, num_threads=1)
    norm = VectorObsNorm(1, envs.single_observation_space.shape)
    envs.reset(seed=1)
    action = np.zeros((1, envs.single_action_space.shape[0]), dtype=np.float32)
    for step in range(1, 1001):
        raw, _, terms, truncs, infos = envs.step(action)
        next_obs, transition = norm.normalize_step(raw, terms, truncs, infos)
        if step < 1000:
            assert next_obs is transition and not truncs[0]
    assert truncs[0] and not terms[0]
    assert not np.array_equal(next_obs, transition)
    envs.close()


def replay(model, step_fn, obs, noise, rewards):
    model.inputs.data[:] = 0
    model.inputs.data[OBS:2 * OBS] = obs[0]
    model.inputs.data[2 * OBS:2 * OBS + ACT] = noise[0]
    model.act()
    actions = []
    for t in range(1, len(obs)):
        done = float(t % 40 == 0)
        model.inputs.data[:OBS] = obs[t]
        model.inputs.data[OBS:2 * OBS] = obs[(t + 1) % len(obs)] if done else obs[t]
        model.inputs.data[2 * OBS:2 * OBS + ACT] = noise[t]
        model.inputs.data[-3:] = torch.tensor([rewards[t], 0.0, done], device=model.inputs.device, dtype=DTYPE)
        step_fn()
        actions.append(model.action.data.clone())
    return torch.stack(actions)


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_compiled_step_matches_eager(device):
    """FP64, because rounding differences grow quickly under ObGD: FP32 eager and compiled runs part within 150 steps."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.set_num_threads(1)
    args = make_args(rtu_units=8, rtu_input_dim=4, mlp_width=16)
    eager = StreamActorCritic(OBS, ACT, args, dtype=DTYPE).to(device)
    graph = StreamActorCritic(OBS, ACT, args, dtype=DTYPE).to(device)
    generator = torch.Generator().manual_seed(11)
    obs = torch.randn(150, OBS, dtype=DTYPE, generator=generator).to(device)
    noise = torch.randn(150, ACT, dtype=DTYPE, generator=generator).to(device)
    rewards = torch.randn(150, generator=generator).tolist()
    expected = replay(eager, eager.step, obs, noise, rewards)
    compiled = torch.compile(graph.step, mode="reduce-overhead" if device == "cuda" else None)
    actual = replay(graph, compiled, obs, noise, rewards)
    gaps = (actual - expected).abs().amax(-1)
    with_capsys = [round(gaps[index].item(), 16) for index in (0, 10, 50, 100, 148)]
    print(f"{device} compiled-eager action gap at steps 1, 11, 51, 101, 149: {with_capsys}")
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(graph.critic.theta.data, eager.critic.theta.data, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(graph.actor.theta.data, eager.actor.theta.data, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(graph.actor.h_re.data, eager.actor.h_re.data, atol=1e-6, rtol=1e-6)
